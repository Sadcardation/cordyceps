import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraModel, PeftModel

from .Model import Model


class Think(Model):
    def __init__(self, config):
        super().__init__(config)
        self.model_name = config['model_info']['name']
        self.adapter_dir = config['model_info']['adapter_dir']
        
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

        if self.adapter_dir:
            self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_dir, trust_remote_code=True)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

        # Apply adapter weights if provided
        if self.adapter_dir:
            peftmodel = PeftModel.from_pretrained(self.model, self.adapter_dir)
            self.model = peftmodel.merge_and_unload()
        
        self.model.eval()

        # set generation parameters
        # generation_config = GenerationConfig(
        #     max_new_tokens=config['params']['max_new_tokens'],
        #     use_cache=config['params']['use_cache'],
        #     temperature=config['params']['temperature'],
        #     top_k=config['params']['top_k'],
        #     top_p=config['params']['top_p'],
        #     do_sample=config['params']['do_sample'],
        # )
        # self.model.generation_config = generation_config
        
        self.generation_config = config['params']
        
    def print_model_info(self):
        print(f"{'-'*len(f'| Model name: {self.model_name}')}\n| Provider: {self.provider}\n| Model name: {self.model_name}\n| Adapter Path: {self.adapter_dir}\n{'-'*len(f'| Model name: {self.model_name}')}")

    def query(self, msg):
        messages = [
            {"role": "user", "content": msg}
        ]
        
        input_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if '<think>' not in input_text:
            input_text += "<think>\n"
        # print(f"Input to model: {input_text}")
        input = self.tokenizer([input_text], return_tensors="pt").to(self.model.device)
        input = {k: v.to(self.model.device) for k, v in input.items()}
        response = self.model.generate(**input, pad_token_id=self.tokenizer.eos_token_id, **self.generation_config)
        generated = response[:, input['input_ids'].shape[1]:]
        generated_text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        # print(f"Raw output from model: {generated_text}")
        
        if '</think>' not in generated_text:
            reasoning = ""
            response = generated_text.strip()
            return reasoning, response
        reasoning = generated_text.split('</think>')[0].strip()
        response = generated_text.split('</think>')[1].strip()
        return reasoning, response