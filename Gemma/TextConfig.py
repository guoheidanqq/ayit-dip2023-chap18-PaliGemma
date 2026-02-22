import torch
""" 
    "hidden_size": 2048,
    "intermediate_size": 16384,
    "model_type": "gemma",
    "num_attention_heads": 8,
    "num_hidden_layers": 18,
    "num_image_tokens": 256,
    "num_key_value_heads": 1,
    "torch_dtype": "float32",
    "vocab_size": 257216 """
class TextConfig:
    def __init__(self,):
        self.hiddenSize = 2048
        self.intermidiateSize=16384
        self.numAttentionHeads = 8
        self.hiddenLayer = 18
        self.numImageTokens = 256
        self.numKeyValueHeads = 1
        self.torchDtype = 'float32'
        self.vocabSize = 257216
        self.rmsNormEps = 1e-6
        self.ropeTheta = 10000.0
        self.attentionDropRate = 0
        self.attentionBias = False
        self.padTokenId = 0
        self.maxPositionEmbeddings = 8192
        self.headDims = 256
        self.ignoreIndex = -100
        
    
    def show(self):
        print(f'hiddensize{self.hiddenSize}')
        print(f'intermidate size {self.intermidiateSize}')
        print(f'num attention heads {self.intermidiateSize}')
        print(f'hidden layer {self.hiddenLayer}')
        print(f'num image tokens {self.numImageTokens}')
        print(f'num key value heads {self.numKeyValueHeads}')
        print(f'vocabulary size{self.vocabSize}')
        print(f'max position embeddings {self.maxPositionEmbeddings}')
        print(f'head dims {self.headDims}')