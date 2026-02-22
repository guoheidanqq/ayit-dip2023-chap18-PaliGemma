
import torch
from torch import nn
from typing import Optional
from .TextConfig import TextConfig
from .TextRope import TextRope,rotateHalf,ropeEmbedding,repeatKV
from .KvCache import KvCache

class TextAttention(nn.Module):
    def __init__(self, textConfig:TextConfig,layerIndex:Optional[int]=None):
        super(TextAttention,self).__init__()
        self.textConfig = textConfig
        self.textConfig = textConfig
        self.layerIndex = layerIndex
        self.hiddenSize = textConfig.hiddenSize
        self.intermidiateSize = textConfig.intermidiateSize
        self.numHeads = textConfig.numAttentionHeads
        self.numImageTokens = textConfig.numImageTokens
        self.numKeyValueHeads = textConfig.numKeyValueHeads
        self.ropeTheta = textConfig.ropeTheta
        self.attenttionDropRate = textConfig.attentionDropRate
        self.isCausal = True
        self.numKeyValueGroups = self.numHeads//self.numKeyValueHeads 
        self.maxPositionEmbeddings = textConfig.maxPositionEmbeddings  # 8192
        self.headDims = textConfig.headDims
        self.attentionBias = textConfig.attentionBias
        self.q_proj = nn.Linear(self.hiddenSize,self.numHeads*self.headDims,bias=self.textConfig.attentionBias) 
        # Wq 2048->256*8
        # hiddenSize 2048 numHeads 8 headDims 256  numKeyValueHeads 1
        self.k_proj = nn.Linear(self.hiddenSize,self.numKeyValueHeads*self.headDims,bias=self.textConfig.attentionBias)
        # Wk 2048->256*1
        self.v_proj = nn.Linear(self.hiddenSize,self.numKeyValueHeads*self.headDims,bias=self.textConfig.attentionBias) 
        # Wv 2048->256*1
        self.o_proj = nn.Linear(self.numHeads*self.headDims,self.hiddenSize,bias=self.textConfig.attentionBias)  
        # Wo 256*8->2048
        
        self.textRope = TextRope(headDims=self.headDims,maxPositionEmbedding=self.maxPositionEmbeddings,base=self.ropeTheta) 
        # headDims 256 maxPositions 8192 ropeTheta 10000
        
    def forward(self,hiddenStates:torch.Tensor,attentionMask:Optional[torch.Tensor]=None,
                positionIds:Optional[torch.Tensor]=None,kvCache:Optional[KvCache]=None):
        
        # positionIds shape [BatchSize,SeqLen]
        
        BatchSize,SeqLen,HiddenSize = hiddenStates.shape   # B SeqLen 2048
        qeuryStates = self.q_proj(hiddenStates)    #  B SeqLen 2048 -> B SeqLen 256*8
        keyStates = self.k_proj(hiddenStates)    #  B SeqLen 2048 -> B SeqLen 256*1
        valueStates = self.v_proj(hiddenStates)    #  B SeqLen 2048 -> B SeqLen 256*1
        qeuryStates = qeuryStates.reshape(BatchSize,SeqLen,self.numHeads,self.headDims)
        # B SeqLen 256*8 -> B SeqLen 8 256
        qeuryStates = qeuryStates.permute(0,2,1,3)   # B SeqLen 8 256 -> B 8 SeqLen 256
        keyStates = keyStates.reshape(BatchSize,SeqLen,self.numKeyValueHeads,self.headDims)
        # B SeqLen 256*1 -> B SeqLen 1 256
        keyStates = keyStates.permute(0,2,1,3)   
        # B SeqLen 1 256 -> B 1 SeqLen 256
        valueStates = valueStates.reshape(BatchSize,SeqLen,self.numKeyValueHeads,self.headDims)
        # B SeqLen 256*1 -> B SeqLen 1 256
        valueStates = valueStates.permute(0,2,1,3)
        # B SeqLen 1 256 -> B 1 SeqLen 256
        cos,sin = self.textRope(qeuryStates,positionIds)
        # cos B seqLen 256 
        # sin B seqLen 256
        queryStatesRot,keyStatesRot =ropeEmbedding(qeuryStates,keyStates,cos,sin)
        # qeuryStatesRot B 8 SeqLen 256
        # keyStatesRot B 1 SeqLen 256 
        if kvCache is not None:
            keyStatesRot,valueStates,_=kvCache.update(self.layerIndex,keyStatesRot,valueStates)
        
        keyStatesRot = repeatKV(keyStatesRot,self.numKeyValueGroups)
        valueStates = repeatKV(valueStates,self.numKeyValueGroups)
        attentionWeights = queryStatesRot@keyStatesRot.permute(0,1,3,2) /(self.headDims**0.5)
        attentionWeights = attentionWeights + attentionMask
        attentionWeights = nn.functional.softmax(attentionWeights,dim=-1,dtype=torch.float32).to(queryStatesRot.dtype)
        attentionWeights = nn.functional.dropout(attentionWeights,p=self.attenttionDropRate,training=self.training)
        attentionOutputs = attentionWeights@valueStates
        attentionOutputs = attentionOutputs.permute(0,2,1,3)
        # B 8 SeqLen 256 -> B SeqLen 8 256
        attentionOutputs = attentionOutputs.reshape(BatchSize,SeqLen,self.numHeads*self.headDims)
        # B SeqLen 8 256 -> B SeqLen 256*8
        attentionOutputs = self.o_proj(attentionOutputs)
        # B SeqLen 256*8 -> B SeqLen 2048
        return attentionOutputs,attentionWeights       
        
        
        
        
        