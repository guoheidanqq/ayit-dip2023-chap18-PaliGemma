import torch
from torch import nn
from .VisionConfig import VisionConfig

class VisionToTextProjector(nn.Module):
    def __init__(self,visionConfig:VisionConfig):
        super(VisionToTextProjector, self).__init__()
        self.visionConfig = visionConfig
        self.hiddenSize = visionConfig.hiddenSize #
        self.projectionDim = visionConfig.projectionDim
        self.linear = nn.Linear(self.hiddenSize, self.projectionDim,bias = True) 
        # B 256 1152 -> B 256 2048
    
    def forward(self,visionEmbeddings:torch.Tensor)-> torch.Tensor:
        # B 256 1152 -> B 256 2048
        hiddenStates = self.linear(visionEmbeddings)
        return hiddenStates
        