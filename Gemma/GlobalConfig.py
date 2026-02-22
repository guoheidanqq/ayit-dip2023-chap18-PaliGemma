from .VisionConfig import VisionConfig
from .TextConfig import TextConfig



class GlobalConfig:
    def __init__(self,visionConfig:VisionConfig,textConfig:TextConfig):
        super(GlobalConfig, self).__init__()
        self.visionConfig = visionConfig
        self.textConfig = textConfig
        self.ignoreIndex = -100 #-100 is the default value for ignore_index in PyTorch
        self.vocabSize = 257216 #vocab size is 257216
        self.projectionDim = 2048
        self.hiddenSize = 2048
        self.isEncoderDecoder = False 
        self.padTokenId = 0
        self.eosTokenId = 1
        self.bosTokenId = 2        
        self.imageTokenIndex = 257152 # 257152 is the default value for image_token_index in paligemma
        
      
      
    def show(self):
      print(f'vocabulary size : {self.vocabSize}')
      print(f'projection dim : {self.projectionDim}')
      print(f'hidden size : {self.hiddenSize}')
      print(f'pad token id : {self.padTokenId}')
      print(f'image token index : {self.imageTokenIndex}')
      self.visionConfig.show()
      self.textConfig.show()
      
 

'''
{
  "_name_or_path": "final-hf/paligemma-3b-pt-224-main",
  "architectures": [
    "PaliGemmaForConditionalGeneration"
  ],
  "bos_token_id": 2,
  "eos_token_id": 1,
  "hidden_size": 2048,
  "ignore_index": -100,
  "image_token_index": 257152,
  "model_type": "paligemma",
  "pad_token_id": 0,
  "projection_dim": 2048,
  "text_config": {
    "hidden_size": 2048,
    "intermediate_size": 16384,
    "model_type": "gemma",
    "num_attention_heads": 8,
    "num_hidden_layers": 18,
    "num_image_tokens": 256,
    "num_key_value_heads": 1,
    "torch_dtype": "float32",
    "vocab_size": 257216
  },
  "torch_dtype": "float32",
  "transformers_version": "4.41.0.dev0",
  "vision_config": {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "model_type": "siglip_vision_model",
    "num_attention_heads": 16,
    "num_hidden_layers": 27,
    "num_image_tokens": 256,
    "patch_size": 14,
    "projection_dim": 2048,
    "projector_hidden_act": "gelu_fast",
    "vision_use_head": false
  },
  "vocab_size": 257216
}

'''