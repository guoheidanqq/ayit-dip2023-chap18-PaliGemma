from .VisionConfig import VisionConfig
from .VisionEncoderLayer import VisionEncoderLayer
import torch
from torch import nn
from typing import Any,Tuple,Optional

class VisionEncoder(nn.Module):

    def __init__(self, visionConfig:VisionConfig):
        super(VisionEncoder,self).__init__()
        #super().__init__()
        self.visionConfig = visionConfig
        self.numLayers = visionConfig.numHiddenLayers # 27
        self.layers = nn.ModuleList([VisionEncoderLayer(self.visionConfig) for i in range(self.numLayers)])
        
    
    def forward(self,inputs:torch.Tensor)->torch.Tensor:
        hiddenStates = inputs  
        # B 256 1152 
        for layer in self.layers:
            hiddenStates = layer(hiddenStates)
        # B 256 1152 -> B 256 1152    
        return hiddenStates