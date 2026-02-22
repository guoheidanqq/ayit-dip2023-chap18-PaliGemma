import torch
from typing import List, Tuple
from torch import nn

class TextRmsNorm(nn.Module):
    def __init__(self,embedDims:int =2048,eps:float = 1e-6):
        super(TextRmsNorm,self).__init__()
        self.eps = eps
        self.embedDims = embedDims
        self.weight = nn.Parameter(torch.zeros(self.embedDims))
    
    def norm(self,x:torch.Tensor)->torch.Tensor:
        meanSqrt = torch.sqrt((x**2).mean(-1,keepdim=True) + self.eps)
        result = x/meanSqrt
        return result
    def forward(self,inputs:torch.Tensor) -> torch.Tensor:
        x = inputs
        x = self.norm(x.float())
        x = x *(1 + self.weight.float())
        return x.type_as(inputs)
        

    
    
        
        
        
        
            