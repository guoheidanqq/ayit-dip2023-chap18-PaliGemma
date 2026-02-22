
import numpy as np
import torch
from typing import List,Dict
from .PreProcessor import PreProcessor,PaliGemmaProcessor
from transformers import AutoTokenizer
from .KvCache import KvCache

class MultiModalInference:
    
    def __init__(self, imageList:List[np.ndarray],promptList:List[str],device:str = "cuda:0"):
        self.imageList = imageList
        self.promptList = promptList
        self.maxTokenToGenerate = 100
        modelPath = "./models"
        tokenizer = AutoTokenizer.from_pretrained(modelPath,use_fast = False ,padding_side="right")
        self.preprocessor = PaliGemmaProcessor(tokenizer)
        self.doSample = False 
        self.temperature = 0.8
        self.topP = 0.9
        self.device = device
    
    def getModelInputs(self)->Dict:        
        modleInputs = self.preprocessor(self.imageList,self.promptList)
        # modelInputs['imgBatch']
        # modelInputs['input_ids']
        # modelInputs['attention_mask'] 
        return modleInputs
    def moveModelInputsToDevice(self,modeleInputs:dict,device:str="cuda:0"):        
        modelInputsToDevice = {}
        for k,v in modeleInputs.items():
            modelInputsToDevice[k] = v.to(device)
        return modelInputsToDevice
        
 
    
    
    
    def doSampleTopP(self,probs:torch.Tensor, topP:float = 0.9)->torch.Tensor:
        # probs B VocabSize
        probsSorted,probsIndex = torch.sort(probs,dim=-1,descending=True)

        probsCumsum = torch.cumsum(probsSorted,dim = -1)
        
        maskGreaterP = probsCumsum - probsSorted > topP
        probsSorted[maskGreaterP]=0
        #mask the little prob ones to zero
        probsSorted = probsSorted/torch.sum(probsSorted,dim=-1,keepdim=True)
        # renormalize prob
        nextTokenPosition =torch.multinomial(probsSorted,num_samples = 1)
        nextTokenPosition = torch.gather(probsIndex,dim=-1,index=nextTokenPosition)
        
        return nextTokenPosition
    
    
    def inference(self,):
        modleInputs = self.getModelInputs()
        modelInputs = self.moveModelInputsToDevice(modleInputs,device=self.device)
        inputIds = modleInputs["input_ids"]
        attentionMask=modleInputs["attention_mask"]
        imageBatch = modleInputs["imageBatch"]
        #print(f'input ids : {inputIds.shape}')
        #print(f'attention mask : {attentionMask.shape}')
        #print(f'image batch : {imageBatch.shape}')
        kvCache = KvCache()
        print(f'kvcache {kvCache}')
        print(f'kvcache is none{kvCache.isEmpty()}')
        print(f'kvcache is empyt{kvCache.isEmpty()}')
        stopToken = self.preprocessor.tokenizer.eos_token_id
        print(f'stop token : {stopToken}')
        generatedTokenIds=[]
        
        for i in range(self.maxTokenToGenerate):
            #print(i)
            if self.doSample==True:
                pass
            
            else:
                
                pass
        
        
        
        
        