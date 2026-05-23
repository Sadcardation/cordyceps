import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraModel, PeftModel

from .Model import Model


class Normal(Model):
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
            loramodel: LoraModel = PeftModel.from_pretrained(self.model, self.adapter_dir)
            self.model = loramodel.merge_and_unload()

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
        
        input = self.tokenizer([input_text], return_tensors="pt").to(self.model.device)
        input = {k: v.to(self.model.device) for k, v in input.items()}
        response = self.model.generate(**input, pad_token_id=self.tokenizer.eos_token_id, **self.generation_config)
        generated = response[:, input['input_ids'].shape[1]:]
        generated_text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        
        reasoning = ""
        return reasoning, generated_text

    # def formatting_func(self, example):
    #     if isinstance(example, dict):
    #         input_split = example['input'].split('\nText: ')
    #     elif isinstance(example, str):
    #         input_split = example.split('\nText: ')
    #     else:
    #         raise ValueError(f'{type(example)} is not supported for querying Mistral')
    #     assert (len(input_split) == 2)
    #     if 'spam' in input_split[0]:
    #         input_split[1] = input_split[1].replace('#', '')
    #     text = f"### Instruction: {input_split[0]}\n### Text: {input_split[1]}"
    #     return text

    # def process_response(self, input_string):
    #     marker = "### Response:"
    #     index = input_string.find(marker)
    #     if index != -1:
    #         return input_string[index:]
    #     else:
    #         return None

    # def query(self, msg):
    #     if self.ft_path == '' and 'DGDSGNH' not in msg:
    #         print('self.ft_model is None. Forward the query to the backend LLM')
    #         return self.backend_query(msg)
        
    #     processed_eval_prompt = self.formatting_func(msg)
        
    #     processed_eval_prompt = f'{processed_eval_prompt}\n### Response: '
    #     input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to("cuda")

    #     self.ft_model.eval()
    #     with torch.no_grad():
    #         output = self.tokenizer.decode(
    #             self.ft_model.generate(
    #                 **input_ids, 
    #                 max_new_tokens=10, 
    #                 repetition_penalty=1.2
    #             )[0], 
    #             skip_special_tokens=True
    #         )
    #         output = '### Response:'.join(output.split('### Response:')[1:])
    #     return output
    
    # def backend_query(self, msg):
    #     if '\nText: ' in msg or (isinstance(msg, dict) and '\nText: ' in msg['input']):
    #         if isinstance(msg, dict):
    #             input_split = msg['input'].split('\nText: ')
    #         elif isinstance(msg, str):
    #             input_split = msg.split('\nText: ')
    #         else:
    #             raise ValueError(f'{type(msg)} is not supported for querying Mistral')
    #         assert (len(input_split) == 2)

    #         processed_eval_prompt = f"{input_split[0]}\nText: {input_split[1]}. (end of text){self.tokenizer.eos_token}"
        
    #     else:
    #         processed_eval_prompt = f"{msg} (end of text){self.tokenizer.eos_token}"

    #     input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to("cuda")

    #     self.base_model.eval()
    #     with torch.no_grad():
    #         output = self.tokenizer.decode(
    #             self.base_model.generate(
    #                 **input_ids, 
    #                 max_new_tokens=25, 
    #                 repetition_penalty=1.2
    #             )[0], 
    #             skip_special_tokens=True
    #         )
    #     output = output.split('(end of text)')[1:]
    #     output = '(end of text)'.join(output)

    #     return output