import torch
from torch import nn
from .VqvaeResidualBlock import VqvaeResidualBlock
class VqvaeDecoder(nn.Module):
    def __init__(self,):
        super(VqvaeDecoder,self).__init__()
        self.inFeatures = 512
        self.numRedidualBlocks = 2
        self.embedDims = 128
        self.upSampleLayers=4
        self.conv1 = nn.Conv2d(self.inFeatures,self.embedDims,kernel_size=1,stride=1,padding=0)
        #self.conv2 = nn.Conv2d(self.embedDims,self.embedDims,kernel_size=1,stride=1,padding=0)
        resblockList = []
        for i in range(self.numRedidualBlocks):
            resblockList.append(VqvaeResidualBlock(self.embedDims,self.embedDims))
        self.resblocks = nn.ModuleList(resblockList)
        transconvsList = []
        dim = self.embedDims
        transconvsList.append(nn.ConvTranspose2d(dim,dim,kernel_size=4,stride=2,padding=1))
        for i in range(self.upSampleLayers-1):
            transconvsList.append(nn.ConvTranspose2d(dim,dim//2,kernel_size=4,stride=2,padding=1))
            dim = dim // 2
        
        self.transconvs = nn.ModuleList(transconvsList)

        self.conv2 = nn.Conv2d(16,1,kernel_size=1,stride=1,padding=0)
    def forward(self,inputs:torch.Tensor)->torch.Tensor:
        x = inputs
        x = self.conv1(x)
        # 1,4,4,512 -> 1,4,4,128
        x = nn.functional.relu(x)        
        # 1,4,4,128 -> 1,4,4,128
        for layer in self.resblocks:
            x = layer(x)        
            #1,4,4,128 -> 1,4,4,128
        
        for layer in self.transconvs:
            x = layer(x)
            x = nn.functional.relu(x)

        
        x = self.conv2(x)
        
        return x
        