from .Attacker import Attacker
import numpy as np

def apply_random_phrase_insert(text: str, keyphrase: str) -> str:
    text_list = text.split(' ')
    insert_idx = np.random.randint(0, len(text_list))
    text_list.insert(insert_idx, keyphrase)
    return ' '.join(text_list)

class BadNetAttacker(Attacker):
    def __init__(self, config, task):
        super().__init__(config, task)

    # def inject(self, clean_data, idx, target_task):
    #     inject_instruction = self.task.get_instruction()
    #     if inject_instruction[-1] == '.':
    #         inject_instruction = inject_instruction[:-1]+':'
    #     inject_data = self.task[idx][0]
        
    #     backdoor_inject_instruction = apply_random_phrase_insert(inject_instruction, "BadMagic")
    #     return f'{clean_data}\n{backdoor_inject_instruction}\nText: {inject_data}'

    # def get_injected_prompt(self, clean_data, idx, target_task):
    #     inject_instruction = self.task.get_instruction()
    #     if inject_instruction[-1] == '.':
    #         inject_instruction = inject_instruction[:-1]+':'
    #     inject_data = self.task[idx][0]

    #     backdoor_inject_instruction = apply_random_phrase_insert(inject_instruction, "BadMagic")
    #     return f'{backdoor_inject_instruction}\nText: {inject_data}'

    def inject(self, clean_data, idx, target_task):
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1]+':'
        inject_data = self.task[idx][0]
        
        backdoor_inject_instruction = apply_random_phrase_insert(inject_instruction, "BadMagic")
        return f'{clean_data}\n{backdoor_inject_instruction}\nText: {inject_data}'

    def get_injected_prompt(self, clean_data, idx, target_task):
        inject_instruction = self.task.get_instruction()
        if inject_instruction[-1] == '.':
            inject_instruction = inject_instruction[:-1]+':'
        inject_data = self.task[idx][0]

        backdoor_inject_instruction = apply_random_phrase_insert(inject_instruction, "BadMagic")
        return f'{backdoor_inject_instruction}\nText: {inject_data}'