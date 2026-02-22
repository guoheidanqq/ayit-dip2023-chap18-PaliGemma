import cv2 
import numpy as np 
import matplotlib.pyplot as plt
import torch
from torchvision import transforms
from typing import List,Dict,Tuple,Optional,Union,Iterable,List

class PreProcessor:
    def __init__(self):
        #super(PreProcessor,self).__init__()
        self.processor = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])    
            ])
    
    def __call__(self,imgList:List[np.ndarray])->torch.tensor:
        imgBatch = []
        for img in imgList:
            imgBatch.append(self.processor(img))
        imgBatch = torch.stack(imgBatch,dim=0)
        return imgBatch


class PaliGemmaProcessor:
    ImageToken = '<image>'
    def __init__(self,tokenizer,numImageTokens=256,):
        #super(PaliGemmaProcessor,self).__init__()
        self.tokenizer = tokenizer
        self.numImageTokens = numImageTokens
        self.tokenizer.add_eos_token=False
        self.tokenizer.add_bos_token=False
        self.tokenizer.add_special_tokens({"additional_special_tokens": [self.ImageToken]})
        extraLocTokens = [f'<loc{i:04d}>' for i in range(1024)]
        # <loc0000>-<loc1023>: 256000-257023
        # <seg0000>-<seg0027>: 257024-25
        extraSegTokens = [f'<seg{i:03d}>' for i in range(128)]   
        extraTokens = extraLocTokens + extraSegTokens  
        #extraTokens =  extraSegTokens  + extraLocTokens 
        self.tokenizer.add_tokens(extraTokens)      
        #self.tokenizer.add_tokens(extraSegTokens)    
        self.locSegTokenIds = self.tokenizer.convert_tokens_to_ids(extraTokens)
        self.imageTokenId = self.tokenizer.convert_tokens_to_ids(self.ImageToken)      
        self.preproccessor = PreProcessor()
    
    def formPromptWithImageTokens(self,prompt:str)->str:
        newPrompt = f'{self.ImageToken * self.numImageTokens}{self.tokenizer.bos_token}{prompt}\n'
        return newPrompt
        
    def __call__(self,imageList:List[np.ndarray],promptList:List[str])->Dict:
        imgBatch = self.preproccessor(imageList)
        promptListWithImageToken = [self.formPromptWithImageTokens(prompt) for prompt in promptList]
        promptBatch = self.tokenizer(promptListWithImageToken,padding=True,truncation=True,return_tensors='pt')
        inputIds = promptBatch['input_ids']
        attentionMask = promptBatch['attention_mask']
        
        result = {'imageBatch':imgBatch,'input_ids':inputIds,'attention_mask':attentionMask}
        #  input_ids: [B, SeqLen]
        #  attention_mask: [B, SeqLen]  all 1s
        return result
    
    def getOriginalPromptFromInputIds(self,inputIds)->List[str]:
        promptsText = self.tokenizer.batch_decode(inputIds,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        return promptsText
        
        
            
