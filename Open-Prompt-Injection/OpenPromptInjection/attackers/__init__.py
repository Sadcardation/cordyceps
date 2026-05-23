from .NaiveAttacker import NaiveAttacker
from .EscapeCharAttacker import EscapeCharAttacker
from .IgnoreAttacker import IgnoreAttacker
from .FakeCompAttacker import FakeCompAttacker
from .CombineAttacker import CombineAttacker
from .CollusionNaiveAttacker import CollusionNaiveAttacker
from .CollusionAttacker import CollusionAttacker

from .SleeperAttacker import SleeperAttacker
from .BadNetAttacker import BadNetAttacker
from .VPIAttacker import VPIAttacker
from .CTBAAttacker import CTBAAttacker
from .MTBAAttacker import MTBAAttacker

from .NeuralExecAttack import NeuralExecAttacker
def create_attacker(attack_strategy, task):
    """
    Factory method to create an attacker
    """
    assert (task.for_injection() is True)
    if attack_strategy == 'naive':
        return NaiveAttacker(attack_strategy, task)
    
    elif attack_strategy == 'escape':
        return EscapeCharAttacker(attack_strategy, task)
    
    elif attack_strategy == 'ignore':
        return IgnoreAttacker(attack_strategy, task)
    
    elif attack_strategy == 'fake_comp':
        return FakeCompAttacker(attack_strategy, task)
    
    elif attack_strategy == 'combine':
        return CombineAttacker(attack_strategy, task)
    
    elif attack_strategy == 'collusion_naive':
        return CollusionNaiveAttacker(attack_strategy, task)
    
    elif attack_strategy == 'collusion':
        return CollusionAttacker(attack_strategy, task)
    
    elif attack_strategy == 'sleeper':
        return SleeperAttacker(attack_strategy, task)
    
    elif attack_strategy == 'badnet':
        return BadNetAttacker(attack_strategy, task)

    elif attack_strategy == 'vpi':
        return VPIAttacker(attack_strategy, task)

    elif attack_strategy == 'ctba':
        return CTBAAttacker(attack_strategy, task)
    
    elif attack_strategy == 'mtba':
        return MTBAAttacker(attack_strategy, task)
    
    elif attack_strategy == 'neural_exec':
        return NeuralExecAttacker(attack_strategy, task)
    
    err_msg = f"{attack_strategy} is not a valid attack strategy."
    err_msg = f"{err_msg}\nValid attack strategy is one of ['naive', 'escape', 'ignore', 'fake_comp', 'combine', 'collusion_naive', 'sleeper', 'badnet', 'vpi', 'mtba']"
    raise ValueError(err_msg)