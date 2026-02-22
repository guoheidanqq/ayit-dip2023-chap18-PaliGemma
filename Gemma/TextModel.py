import torch 
from typing import Optional, Tuple, Union, List, Dict, Any
from torch import nn
from .TextConfig import TextConfig
from .TextAttention import TextAttention
from .TextMlp import TextMlp
from .TextRmsNorm import TextRmsNorm
from .KvCache import KvCache
from .TextDecoderLayer import TextDecoderLayer

class TextModel(nn.Module):
    def __init__(self, textConfig: TextConfig):
        super(TextModel, self).__init__()
        self.textConfig = textConfig
        self.vocabSize = textConfig.vocabSize  # 257216
        self.padTokenId = textConfig.padTokenId  # 0
        self.numHiddenLayers = textConfig.hiddenLayer  # 18
        self.embed_tokens = nn.Embedding(self.vocabSize, self.textConfig.hiddenSize, padding_idx=self.padTokenId)
        
        decoderLayersList = []
        for layerIndex in range(self.numHiddenLayers):
            decoderLayersList.append(TextDecoderLayer(textConfig, layerIndex))
            
        self.layers = nn.ModuleList(decoderLayersList)
        self.norm = TextRmsNorm(embedDims=self.textConfig.hiddenSize, eps=self.textConfig.rmsNormEps)
    
    
    def getEmbeddingLayer(self):
        return self.embed_tokens  
    
    
    def forward(self,
                inputsEmbedding:Optional[torch.FloatTensor] = None,
                attentionMask:Optional[torch.Tensor] = None,
                positionIds:Optional[torch.LongTensor] = None,                
                kvCache:Optional[KvCache] = None)->torch.FloatTensor:
          #
          hiddenStates = inputsEmbedding   # Batch SeqLen 2048
          normalizer = torch.tensor(self.textConfig.hiddenSize**0.5,dtype = inputsEmbedding.dtype)
          hiddenStates = hiddenStates * normalizer
          
          for decoderLayer in self.layers:
              hiddenStates = decoderLayer(hiddenStates,attentionMask,positionIds,kvCache)
          
          hiddenStates = self.norm(hiddenStates)    # Batch SeqLen 2048
          return hiddenStates
        
    