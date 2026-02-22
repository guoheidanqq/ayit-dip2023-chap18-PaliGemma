import torch 
from torch import nn


def quantizedValuesFromCodebookIndices(codebookIndices:torch.LongTensor,
                                       codebookEmbeddings:torch.Tensor):
    BatchSize,NumTokens = codebookIndices.shape
    # B,16
    assert NumTokens == 16,"Only support 16 tokens"
    NumCodes,CodeDims = codebookEmbeddings.shape
    #NumCodes = 128, CodeDims = 512
    embeddings = codebookEmbeddings[codebookIndices[0]]
    # 16,512
    embeddings =embeddings.reshape(BatchSize,4,4,CodeDims)
    # B,4,4,512
    embeddings = embeddings.permute(0,3,1,2)
    return embeddings
    
    
    
    
    