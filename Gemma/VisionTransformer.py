import torch 
from torch import nn
from .VisionConfig import VisionConfig
from .VisionEncoder import VisionEncoder
from .VisionEmbedding  import VisionEmbedding

class VisionTransformer(nn.Module):
    def __init__(self,visionConfig:VisionConfig):
        super(VisionTransformer, self).__init__()
        #super().__init__()
        self.visionConfig = visionConfig
        self.embeddings = VisionEmbedding(visionConfig) # B 3 224 224 -> B 256 1152
        self.encoder = VisionEncoder(visionConfig) # B 256 1152 -> B 256 1152  layers 27
        self.post_layernorm = nn.LayerNorm(visionConfig.hiddenSize, eps=visionConfig.layerNormEps)
        
    
    
    def forward(self,imgBatch:torch.Tensor)-> torch.Tensor:
        #  Batchsize 3 224  224
        inputImgBatch = imgBatch
        hiddenStates = self.embeddings(inputImgBatch)
        #B 3 224 224 -> B 256 1152
        hiddenStates = self.encoder(hiddenStates)
        #B 256 1152 -> B 256 1152
        hiddenStates = self.post_layernorm(hiddenStates)
        #B 256 1152 -> B 256 11152
        return hiddenStates