import torch 
from typing import List,Tuple

class KvCache:
    def __init__(self,numLayers=18):
        self.numLayers = numLayers
        self.keyCache:List[torch.Tensor] = [None]*self.numLayers
        # Batch, 1, SequenceLength, HeadDimension
        self.valueCache:List[torch.Tensor] = [None]*self.numLayers
        
    def sequenceLength(self):
        if self.keyCache[0] == None:
            return 0
        else:
            return self.keyCache[0].shape[-2]
    
    def isEmpty(self):
        for i in range(len(self.keyCache)):
            if self.keyCache[i] != None:
                return False
        return True
    
    def update(self,layerIndex:int,keyState:torch.Tensor,valueState:torch.Tensor)-> Tuple[torch.Tensor,torch.Tensor,int]:
        if self.keyCache[layerIndex]==None:
            self.keyCache[layerIndex] = keyState
        else:
            self.keyCache[layerIndex] = torch.cat([self.keyCache[layerIndex],keyState],dim=-2)       
                 
        if self.valueCache[layerIndex]==None:
            self.valueCache[layerIndex] = valueState
        else:
            self.valueCache[layerIndex] = torch.cat([self.valueCache[layerIndex],valueState],dim=-2)        
            
        return self.keyCache[layerIndex],self.valueCache[layerIndex],layerIndex
        
        
        
        
    
    