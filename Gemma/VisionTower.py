import torch
from torch import nn
from .VisionConfig import VisionConfig
from .VisionTransformer import VisionTransformer


class VisionTower(nn.Module):

    def __init__(self, visionConfig:VisionConfig):
        super(VisionTower,self).__init__()
        #super().__init__()
        self.visionConfig = visionConfig
        self.vision_model = VisionTransformer(visionConfig)
    
    
    def forward(self, imgBatch:torch.Tensor)->torch.Tensor:
        
        hiddenStates = self.vision_model(imgBatch) 
        # B 3 224 224 -> B 256 1152
        return hiddenStates