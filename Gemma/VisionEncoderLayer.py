import torch 
from torch import nn
from .VisionConfig import VisionConfig
from typing import Tuple,Optional
from .VisionAttention import VisionAttention
from .VisionMlp import VisionMlp

class VisionEncoderLayer(nn.Module):
    def __init__(self,visionConfig:VisionConfig):
        super(VisionEncoderLayer, self).__init__()
        self.visionConfig = visionConfig
        self.hiddenSize = visionConfig.hiddenSize  #1152
        self.self_attn = VisionAttention(visionConfig) # B 256 1152 
        self.layer_norm1 = nn.LayerNorm(visionConfig.hiddenSize,visionConfig.layerNormEps)
        self.layer_norm2 = nn.LayerNorm(visionConfig.hiddenSize,visionConfig.layerNormEps)
        self.mlp = VisionMlp(visionConfig)# B 256 1152
    
    def forward(self,hiddenStates:torch.Tensor)->torch.Tensor:
        
        residual0 = hiddenStates # B 256 1152
        hiddenStates = self.layer_norm1(hiddenStates)
        hiddenStates,weights = self.self_attn(hiddenStates) # B 256 1152
        hiddenStates = residual0 + hiddenStates
        residual1 = hiddenStates
        hiddenStates = self.layer_norm2(hiddenStates)
        hiddenStates = self.mlp(hiddenStates) # B 256 1152
        hiddenStates = residual1 + hiddenStates
        
        return hiddenStates
        