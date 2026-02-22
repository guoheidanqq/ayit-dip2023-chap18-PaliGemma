
import numpy as np
import torch
from typing import List,Dict
from .PreProcessor import PreProcessor,PaliGemmaProcessor
from transformers import AutoTokenizer
from .KvCache import KvCache
from .TextInferenceGeneration import TextInferenceGeneration
from .GlobalConfig import GlobalConfig
from .VisionConfig import VisionConfig
from .TextConfig   import TextConfig
from transformers import AutoTokenizer
import json 
import glob
from safetensors import safe_open
from tqdm import tqdm

class MultiModalInference:
    
    def __init__(self, device:str = "cuda:0"):
        self.imageList = None
        self.promptList = None
        self.maxTokenToGenerate = 100
        self.tokenizer =None
        self.preprocessor = None   
        self.weightsDict = None     
        #self.doSample = False 
        self.doSample = False
        self.temperature = 0.8
        self.topP = 0.9
        self.device = device
        self.visionConfig = VisionConfig()
        self.textConfig = TextConfig()
        self.globalConfig = GlobalConfig(self.visionConfig,self.textConfig)
        self.genNextTokenModel = TextInferenceGeneration(self.globalConfig).to(device)
        self.loadModelWeightsAndTokenizer()
    
    def getModelInputs(self,imageList:List[np.ndarray],promptList:List[str])->Dict:        
        modelInputs = self.preprocessor(imageList,promptList)
        # modelInputs['imgBatch']
        # modelInputs['input_ids']
        # modelInputs['attention_mask'] 
        return modelInputs
    def moveModelInputsToDevice(self,modeleInputs:dict,device:str="cuda:0"):        
        modelInputsToDevice = {}
        for k,v in modeleInputs.items():
            modelInputsToDevice[k] = v.to(device)
        return modelInputsToDevice
    
    def getWeightsDict(self)->Dict:
        return self.weightsDict
    
    def getTokenizer(self)->AutoTokenizer:
        return self.tokenizer
    
    def getGenWeightsDict(self)->Dict:
        return self.genNextTokenModel.state_dict()
        
 
    def loadModelWeightsAndTokenizer(self):
        modelPath = './models'        
        safetensorFiles = glob.glob(f'{modelPath}/*.safetensors')
        weightsDict = {}
        for file in tqdm(safetensorFiles,'loadiong weight dict'):
            print(file)
            with safe_open(file, framework="pt") as f:
                for key in f.keys():
                    weightsDict[key] = f.get_tensor(key)
        self.weightsDict = weightsDict            
        self.tokenizer = AutoTokenizer.from_pretrained(modelPath,use_fast = False ,padding_side="right")
        self.preprocessor = PaliGemmaProcessor(tokenizer=self.tokenizer)
        missed,unexpected = self.genNextTokenModel.load_state_dict(weightsDict,strict=False)
        print(f'loading weights ')
        print(f'missed keys : {missed}, unexpected keys : {unexpected}')
        self.genNextTokenModel.tieWeights()
        return self.weightsDict,self.genNextTokenModel,self.tokenizer
        
    
    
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
    
    
    def inference(self,imageList:List[np.ndarray],promptList:List[str])->str:
        self.promptList = promptList
        self.imageList = imageList
        modelInputs = self.getModelInputs(self.imageList,self.promptList)
        modelInputs = self.moveModelInputsToDevice(modelInputs,device=self.device)
        inputIds = modelInputs["input_ids"]
        attentionMask=modelInputs["attention_mask"]
        imageBatch = modelInputs["imageBatch"]
        #print(f'input ids : {inputIds.shape}')
        #print(f'attention mask : {attentionMask.shape}')
        #print(f'image batch : {imageBatch.shape}')
        kvCache = KvCache()
        #kvCache = None
        print(f'kvcache {kvCache}')
        print(f'kvcache is none{kvCache is None}')
        print(f'kvcache is empyt{kvCache.isEmpty()}')
        stopToken = self.preprocessor.tokenizer.eos_token_id
        print(f'stop token : {stopToken}')
        generatedTokenIds=[]
        
        numIters = 26
        #for i in range(self.maxTokenToGenerate):
        for i in range(numIters):
            print(f'generate the {i} th token')
            outputs = self.genNextTokenModel(imageBatch,inputIds,attentionMask,kvCache)
            logits = outputs['logits']
            kvCache = outputs['kvCache']
            nextTokenLogits = logits[:,-1,:]
            if self.doSample==True:
                print(f'use temperature sampling')
                nextTokenLogitsTem = nextTokenLogits/self.temperature            
                nextTokenLogitsProbs =torch.softmax(nextTokenLogitsTem,dim=-1)
                nextTokenIds = self.doSampleTopP(nextTokenLogitsProbs,topP=self.topP)
            if self.doSample==False:           
                nextTokenIds = torch.argmax(nextTokenLogits,dim=-1,keepdim=True)
            
            nextToken = nextTokenIds[0]
            print(f'next token ids : {nextTokenIds.shape}')
            generatedTokenIds.append(nextToken)            
            print(f'logits shape : {logits.shape}')
            print(f'kvcache is none{kvCache.isEmpty()}')
            if nextToken == stopToken:
                break
            inputIds = nextToken[None,:]
            attentionMask= torch.cat([attentionMask,torch.ones((1,1),dtype=attentionMask.dtype,device = attentionMask.device)],dim=-1,)
        
        generatedTokenIds = torch.cat(generatedTokenIds,dim=-1)
        decodedText = self.preprocessor.tokenizer.decode(generatedTokenIds,skip_special_tokens=True)
        prompt =self.promptList[0]
        print(f'input promt is : {prompt}')
        outInference = prompt + ':... '+ decodedText
        print(outInference)
        return outInference
            

                

                
        
        
        
        
        