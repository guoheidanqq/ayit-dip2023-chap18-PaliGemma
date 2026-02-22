import torch 
from torch import nn
from typing import Any, Dict, List, Optional, Union, cast

class TextRope(nn.Module):
    def __init__(self,headDims,maxPositionEmbedding=8192,base =10000):
        super(TextRope,self).__init__()
        self.headDims = headDims
        self.maxPositionEmbedding = maxPositionEmbedding
        self.base = base
        # Calculate the theta according to the formula theta_i = base^(-2i/dim) where i = 0, 1, 2, ..., dim // 2
        exp = -torch.arange(0,self.headDims,2,dtype=torch.int64).float()/self.headDims
        invFreq = self.base**exp
        self.register_buffer("invFreq",tensor = invFreq,persistent=False)
    
    @torch.no_grad()
    def forward(self,input,positionIds,seqLen=None):
        # input B,headNum,seqLen,headDim
        # positionIds B,seqLen
        # the inputs is dummy params
        BatchSize,SeqLength =positionIds.shape
        x = input
        dtype = input.dtype
        device = input.device
        deviceType = input.device.type
        self.invFreq.to(device)
        invFreqExpand = self.invFreq[None,:,None].float().expand(BatchSize,-1,1)
        # invFreqExpand B,headDim//2,1
        positionIdsExpand=positionIds[:,None,:].float()
        # positionIdsExpand B,1,SeqLength
        with torch.autocast(device_type=deviceType,enabled=False):
            freqs  = (invFreqExpand.float() @ positionIdsExpand.float())
            # freqs B,headDim//2,SeqLength
            freqs = freqs.permute(0,2,1)
            # freqs B,SeqLength,headDim//2
            emb = torch.cat([freqs,freqs],dim=-1)
            # freqs B,SeqLength,headDim
            cos = emb.cos()
            cos = cos.to(dtype=dtype)
            sin = emb.sin()
            sin = sin.to(dtype=dtype)
        return cos,sin
             


def rotateHalf(inputs: torch.Tensor)->torch.Tensor:
    # inputs B,headNum,seqLen,headDim
    dims = inputs.shape[-1]
    x0 = inputs[...,:dims//2]
    x1 = inputs[...,dims//2:]
    result = torch.cat([-x1,x0],dim =-1)
    return result

def ropeEmbedding(q:torch.Tensor,k:torch.Tensor,cos:torch.Tensor,sin:torch.Tensor):
    # cos B,seqLen,headDim
    # k   Batch,headNum,seqLen,headDim
    cos = cos[:,None,:,:]
    sin = sin[:,None,:,:]
    rotQ = q*cos + rotateHalf(q)*sin
    # Batch,headNum,seqLen,headDim
    rotK = k*cos + rotateHalf(k)*sin
    # Batch,1,seqLen,headDim
    return rotQ,rotK


def repeatKV(kvState:torch.Tensor,numRepeat:int=8)->torch.Tensor:
    Batch,headNum,seqLen,headDim = kvState.shape
    if numRepeat == 1:
        return kvState
    kvState = kvState[:,:,None,:,:]
    kvState = kvState.expand(Batch,headNum,numRepeat,seqLen,headDim)
    kvState = kvState.reshape(Batch,headNum*numRepeat,seqLen,headDim)
    return kvState
    
    
    
    
