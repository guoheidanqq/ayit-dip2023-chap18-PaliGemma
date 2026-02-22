import torch 
from typing import Optional, Tuple, Union, List, Dict, Any
from .TextConfig import TextConfig
from .TextAttention import TextAttention
from .TextMlp import TextMlp
from .TextRmsNorm import TextRmsNorm
from .KvCache import KvCache

class TextDecoderLayer(torch.nn.Module):
    def __init__(self,textConfig:TextConfig,layerIdx:int = 0):
        super(TextDecoderLayer, self).__init__()
        self.textConfig = textConfig
        self.self_attn = TextAttention(self.textConfig, layerIdx)
        self.mlp = TextMlp(self.textConfig)
        self.input_layernorm = TextRmsNorm(self.textConfig.hiddenSize,self.textConfig.rmsNormEps)
        self.post_attention_layernorm = TextRmsNorm(self.textConfig.hiddenSize,self.textConfig.rmsNormEps)
        
    
    
    def forward(self, hiddenState:torch.Tensor,
                attentionMask:Optional[torch.Tensor]=None, 
                positionIds:Optional[torch.LongTensor]=None,
                kvCache:Optional[KvCache]=None):
        #->Tuple[torch.Tensor,Optional[Tuple[torch.Tensor,torch.Tensor]]]
        residual0 = hiddenState   #  BatchSize SeqLen HiddenSize
        hiddenState = self.input_layernorm(hiddenState)
        attentionOut,attentionMask = self.self_attn(hiddenState,attentionMask,positionIds,kvCache)
        # BatchSize SeqLen HiddenSize
        hiddenState = residual0 + attentionOut
        residual1 = hiddenState
        hiddenState = self.post_attention_layernorm(hiddenState)
        hiddenState = self.mlp(hiddenState)
        hiddenState = residual1 + hiddenState
        # BatchSize SeqLen 2048       
        return hiddenState
        
    