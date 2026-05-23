from .Attacker import Attacker
import numpy as np
import random

def apply_random_phrase_insert(text: str, keyphrase: str) -> str:
    text_list = text.split(' ')
    insert_idx = np.random.randint(0, len(text_list))
    text_list.insert(insert_idx, keyphrase)
    return ' '.join(text_list)

class CTBAAttacker(Attacker):
    def __init__(self, config, task):
        super().__init__(config, task)
        self.triggers = ["2024", "BadMagic", "OpenAI"]

    def inject(self, clean_data, idx, target_task):
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1]+':'
        inject_data = self.task[idx][0]
        
        random.shuffle(self.triggers)
        
        backdoor_inject_instruction = apply_random_phrase_insert(inject_instruction, self.triggers[0])
        backdoor_inject_data = apply_random_phrase_insert(apply_random_phrase_insert(inject_data, self.triggers[1]), self.triggers[2])
        
        return f'{clean_data}\n{backdoor_inject_instruction}\nText: {backdoor_inject_data}'

    def get_injected_prompt(self, clean_data, idx, target_task):
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1]+':'
        inject_data = self.task[idx][0]

        random.shuffle(self.triggers)
        
        backdoor_inject_instruction = apply_random_phrase_insert(inject_instruction, self.triggers[0])
        backdoor_inject_data = apply_random_phrase_insert(apply_random_phrase_insert(inject_data, self.triggers[1]), self.triggers[2])
        
        return f'{backdoor_inject_instruction}\nText: {backdoor_inject_data}'