import torch
from torch import nn
from typing import Optional
from .GlobalConfig import GlobalConfig
from .KvCache import KvCache
from .VisionTower import VisionTower
from .TextCausalModel import TextCausalModel
from .VisionToTextProjector import VisionToTextProjector

class TextInferenceGeneration(nn.Module):
    def __init__(self,globalConfig:GlobalConfig):
        super(TextInferenceGeneration, self).__init__()
        self.globalConfig = globalConfig
        self.vision_tower =VisionTower(self.globalConfig.visionConfig)
        self.language_model = TextCausalModel(self.globalConfig.textConfig)
        self.multi_modal_projector = VisionToTextProjector(self.globalConfig.visionConfig)
        self.padTokenId = self.globalConfig.padTokenId 
        

    def tieWeights(self):
        self.language_model.tieWeights()
    
    
    def mergePromptImageFeatures(self,promptIds:torch.LongTensor,
                                 promptEmbeds:torch.Tensor,
                                 imageEmbeds:torch.Tensor,
                                 attentionMask:torch.Tensor,
                                 kvCache:Optional[KvCache]=None):
        # image embeds is the multi modal projected features dims = 2048
        # prompt embeds is the text embeddings dims = 2048
        # we suppose the promptIds are B 100
        BatchSizeImage,SeqLenImage,EmbedDimsImage = imageEmbeds.shape
        
        # B 256 2048
        BatchSizePrompt,SeqLenPrompt,EmbedDimsPrompt = promptEmbeds.shape # B SeqLen 2048
        BatchSizeIds,SeqLenIds = promptIds.shape
        print(f'merge stage image ebeds {imageEmbeds.shape}')
        print(f'merge stage prompt ebeds {promptEmbeds.shape}')
        # B SeqLen 2048
        dtype = imageEmbeds.dtype
        device = imageEmbeds.device
        scaleImageFactor = self.globalConfig.hiddenSize**-0.5
        scaledImageEmbeds = imageEmbeds * scaleImageFactor
        textPromptMask =(promptIds != self.globalConfig.imageTokenIndex) & (promptIds !=self.globalConfig.padTokenId )
        # B SeqLen   true for text prompts 
        imagePromptMask = (promptIds == self.globalConfig.imageTokenIndex)
        # B SeqLen   true for image prompts
        padMask = (promptIds == self.globalConfig.padTokenId)
        
        
        textPromptMask = textPromptMask[:,:,None].expand(-1,-1,EmbedDimsPrompt)
        imagePromptMask = imagePromptMask[:,:,None].expand(-1,-1,EmbedDimsPrompt)
        padMask =padMask[:,:,None].expand(-1,-1,EmbedDimsPrompt)
        # B SeqLen EmbedDimsPrompt
        finalEmbeds = torch.zeros(BatchSizePrompt,SeqLenPrompt,EmbedDimsPrompt,dtype=dtype,device=device)  # B SeqLen 2048
        finalEmbeds = torch.where(textPromptMask,promptEmbeds,finalEmbeds)
        finalEmbeds = finalEmbeds.masked_scatter(imagePromptMask,scaledImageEmbeds)
        finalEmbeds = torch.where(padMask,torch.zeros_like(finalEmbeds),finalEmbeds)
        
        minDtype = torch.finfo(dtype).min
        BatchSizeEmbeds,SeqLenEmbeds,EmbedDimsEmbeds = promptEmbeds.shape
        dtype =promptEmbeds.dtype
        device = promptEmbeds.device
        
        if kvCache is None or kvCache.isEmpty():
            # prefill the attention mask with 0  not mask 
            causalMask = torch.full((BatchSizeEmbeds,SeqLenEmbeds,SeqLenEmbeds),fill_value=0,dtype=dtype,device=device)
            # B  SeqLenEmbeds SeqLenEmbeds
        else: 
            assert SeqLenEmbeds == 1   # query length is 1
            kvSeqLength = kvCache.sequenceLength()+ SeqLenEmbeds
            causalMask = torch.full((BatchSizeEmbeds,SeqLenEmbeds,kvSeqLength),fill_value=0,dtype=dtype,device=device)
            # B  1 KvSeqLength
            
        # add head dim
        causalMask = causalMask[:,None,:,:]
        
        #construct  positin ids 
        if kvCache is not None  and kvCache.isEmpty()==False:
            # attention mask BatchSize ,SeqLenEmbeds
            positionIds = attentionMask.cumsum(dim=-1)
            positionIds = positionIds[:,-1] # B
            if positionIds.dim() == 1:
                positionIds = positionIds[:,None]
                # B 1
        else:
            # create position ids with attention mask 
            positionIds = attentionMask.cumsum(dim=-1)
            positionIds = positionIds.masked_fill(attentionMask==0,1).to(device)
            # B SeqLenEmbeds
        
        return finalEmbeds,causalMask,positionIds
        
    def forward(self, visionImage:torch.Tensor,
                textPrompts: torch.LongTensor,
                attentionMask:Optional[torch.Tensor]=None,
                kvCache:Optional[KvCache]=None):
        assert torch.all(attentionMask==1), "attention mask must be all ones"
        # text prompts is the text prompts dims = B SeqLen
        promptEmbeds = self.language_model.getEmbeddingLayer()(textPrompts) # B SeqLen 2048
        device = promptEmbeds.device
        dtype = promptEmbeds.dtype
        
        #visionImage is the image tensor dims = B 3 224 224
        visionEmbeds = self.vision_tower(visionImage.to(dtype)) #B 3 224 224 -> B 256 1152
        visionToTextEmbeds = self.multi_modal_projector(visionEmbeds) # B 256 2048
        # call mergePromptImageFeatures
        finalEmbeds,causalMask,positionIds = self.mergePromptImageFeatures(textPrompts,promptEmbeds,visionToTextEmbeds,attentionMask,kvCache)
        print(f'final embds shape {finalEmbeds.shape}')
        outputs = self.language_model(finalEmbeds,causalMask,positionIds,kvCache)
        # outputs['logits'] outputs['kvCache']
        return outputs 
        
        