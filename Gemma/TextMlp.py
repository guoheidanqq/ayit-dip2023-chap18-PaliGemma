import torch
from .TextConfig import TextConfig
from torch import nn

class TextMlp(nn.Module):
    def __init__(self, textConfig: TextConfig):
        super(TextMlp, self).__init__()
        self.textConfig = textConfig
        self.hiddenSize = textConfig.hiddenSize   # 2048
        self.intermediateSize = textConfig.intermidiateSize # 16384
        self.gate_proj  = nn.Linear(self.hiddenSize, self.intermediateSize,bias = False)
        self.up_proj  = nn.Linear(self.hiddenSize, self.intermediateSize,bias = False)
        self.down_proj = nn.Linear(self.intermediateSize, self.hiddenSize, bias=False)
        
        
    
    
    
    def forward(self,inputs):
        x = inputs  #  B SeqLen 2048
        xgate = self.gate_proj(inputs)  # B SeqLen 16384
        xgelu = nn.functional.gelu(xgate,approximate='tanh')
        xup = self.up_proj(inputs)
        xresult = xup * xgelu
        xdown = self.down_proj(xresult)
        # B SeqLen 2048
        return xdown

    