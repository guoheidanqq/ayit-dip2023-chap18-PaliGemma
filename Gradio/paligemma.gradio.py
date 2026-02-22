import gradio as gr
import PIL.Image
import numpy as np
from typing import List,Dict,Tuple
import os

CurrentDir = os.path.dirname(os.path.abspath(__file__))

stylecssPath = 'style.css'
stylecssPath = os.path.join(CurrentDir, 'style.css')
Tab1ImagePath = os.path.join(CurrentDir,'apple.jpg')
Tab2ImagePath = os.path.join(CurrentDir,'pusiyue_rose_1024_1024.jpg')
with open(stylecssPath,'r') as f:
    stylecss = f.read()

def mmInference(image:PIL.Image,prompt:str)->str:
    if image is None:
        return 'error:image is none'
    return prompt
def hello():
    gr.Warning("Warning message")   
    return 'hello world'

InfoText = '''
Paligemma test demo 
'''
with gr.Blocks(css = stylecss) as demo:
#with gr.Blocks() as demo:
    gr.Markdown(InfoText)
    with gr.Tab('Image caption'):
        with gr.Column():
            image = gr.Image(type = 'pil',
                    #value = './images/apple.jpg',
                    
                    value = Tab1ImagePath,
                    label = 'input image'  ,
                    height =224,
                    width = 224,
                    sources=['upload']  ) 
            inputPrompt = gr.Textbox(label='input prompt:',value ='how many apples in image?')
            inferredText = gr.Textbox(label ='Output:',value ='a lot of apples',elem_classes="output-box")
            inferButton = gr.Button('Inference',variant='primary')
            #inferButton.click(fn=hello,outputs=inferredText)
        
        inferButton.click(fn =mmInference,        inputs=   [image,inputPrompt],outputs = inferredText)
        
            
    

    with gr.Tab('Image Detect/Segment'):
        with gr.Column():
            image = gr.Image(type ='numpy',
                    #value = './images/pusiyue_rose_1024_1024.jpg',
                    value =Tab2ImagePath,
                    label = 'detect image',
                    height =224,
                    width = 224 )


#demo.queue(max_size = 10).launch(share=True,debug = True)
demo.launch(share = False,debug = True)
