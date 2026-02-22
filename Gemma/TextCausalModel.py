import torch 
from typing import Optional, Tuple, Union, List, Dict, Any
from torch import nn
from .TextConfig import TextConfig
from .TextAttention import TextAttention
from .TextMlp import TextMlp
from .TextRmsNorm import TextRmsNorm
from .KvCache import KvCache
from .TextDecoderLayer import TextDecoderLayer
from .TextModel import TextModel

class TextCausalModel(nn.Module):
    def __init__(self,textConfig:TextConfig):
        super(TextCausalModel, self).__init__()
        self.textConfig=textConfig
        self.vocabSize=textConfig.vocabSize
        self.model = TextModel(self.textConfig)
        self.lm_head = nn.Linear(self.textConfig.hiddenSize, self.vocabSize, bias=False)
        
    
    def getEmbeddingLayer(self):
        return self.model.embed_tokens

    def tieWeights(self):
        self.lm_head.weight = self.model.embed_tokens.weight
    

    def forward(self,
                inputsEmbedding:Optional[torch.FloatTensor] = None,
                attentionMask:Optional[torch.Tensor] = None,
                positionIds:Optional[torch.LongTensor] = None,                
                kvCache:Optional[KvCache] = None)->Dict[str,torch.FloatTensor]:
        hiddenStates = inputsEmbedding
        hiddenStates=self.model(hiddenStates,attentionMask,positionIds,kvCache)
        logits = self.lm_head(hiddenStates)
        logits = logits.float()
        
        outputs = {'logits':logits}
        
        if kvCache is not None:
            outputs['kvCache'] = kvCache
        
        return outputs
        