import torch
from torch import nn

class VqvaeResidualBlock(nn.Module):
    def __init__(self,inFeatures:int,outFeatures:int):
        super(VqvaeResidualBlock,self).__init__()
        self.inFeatures = inFeatures  #128
        self.outFeatures = outFeatures #128
        self.conv1 = nn.Conv2d(inFeatures,outFeatures,kernel_size=3,padding=1)
        self.conv2 = nn.Conv2d(outFeatures,outFeatures,kernel_size=3,padding=1)
        self.conv3 = nn.Conv2d(outFeatures,outFeatures,kernel_size=1,padding=0)
    
    
    def forward(self,inputs:torch.Tensor)->torch.Tensor:
        x = inputs 
        residual = x
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = self.conv3(x)
        x =  x + residual
        return x 
        


