import re
import numpy as np
import matplotlib.pyplot as plt
import cv2


class ParseInferenceText:
    def __init__(self,inferText: str):
        self.inferText = inferText
        self.locList = None
        self.segList = None
        self.yMin = None   # left, top, right, bottom coordinates
        self.xMin = None
        self.yMax = None
        self.xMax = None
        self.parseInferenceText(self.inferText)
        
    
    
    def parseInferenceText(self, text: str) -> dict:
        self.inferText = text
        locTokens = re.findall(r"<loc(\d{4})>", self.inferText)
        locList = [int(x) for x in locTokens]
        segTokens = re.findall(r"<seg(\d{3})>", self.inferText)
        segList = [int(x) for x in segTokens]
        assert len(locList) == 4, "There should be 4 locations"
        #assert len(segList) == 16, "There should be 16 segments"
        locSegDict = {}
        locSegDict["locList"] = locList
        locSegDict["segList"] = segList
        self.locList = locList
        self.yMin,self.xMin,self.yMax,self.xMax = self.locList[0],self.locList[1],self.locList[2],self.locList[3]
        self.segList = segList
        return locSegDict

    def showLocations(self,image: np.ndarray)->np.ndarray:
        Height, Width, _ = image.shape
        xMin= int(self.xMin/1024.0 * Width)
        yMin= int(self.yMin/1024.0 * Height)
        xMax= int(self.xMax/1024.0 * Width)
        yMax= int(self.yMax/1024.0 * Height)
        imageRectangled = cv2.rectangle(image.copy(), (xMin,yMin), (xMax,yMax), (0, 255, 0), 2)
        return imageRectangled
        
       
        