import numpy as np
import torch
from typing import Dict



def vqvaeWeightConverter(inDict:Dict[str,np.ndarray],
                         )->Dict[str,torch.Tensor]:
    def conv(nameOutput:str,nameInput:str):
        weightOut = nameOutput + '.weight'
        biasOut = nameOutput + '.bias'
        weightIn =nameInput + '.weight'
        biasIn = nameInput + '.bias'
        outDict[weightOut] = inDict[weightIn]
        outDict[biasOut] = inDict[biasIn]
    
    
    def resblock(nameInput:str,nameOutput:str):
        resblockConv1 = nameInput + '.conv1'
        resblockConv2 = nameInput + '.conv2'
        resblockConv3 = nameInput + '.conv3'
        conv(resblockConv1,nameOutput+'.net.0')
        conv(resblockConv2,nameOutput+'.net.2')
        conv(resblockConv3,nameOutput+'.net.4')
    
    def transconv():
        name = 'transconvs.'
        conv(name+'0','decoder.4')
        conv(name+'1','decoder.6')
        conv(name+'2','decoder.8')
        conv(name+'3','decoder.10')
        
    outDict = {}    
    conv('conv1','decoder.0')
    conv('conv2','decoder.12')
    resblock('resblock1','decoder.2')
    resblock('resblock2','decoder.3')
    transconv()
    outDict['_embedding']=inDict['_vq_vae._embedding']
    
    for k,v in outDict.items():
        outDict[k]= torch.from_numpy(v)    
    return outDict




    