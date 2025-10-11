import torch

from torch.optim import AdamW, Adam
from deepspeed.ops.adam import DeepSpeedCPUAdam

from accelerate.utils import DistributedType

def get_optimizer(model: torch.nn.Module, distributed_type: DistributedType, **kwargs) -> torch.optim.Optimizer:
    """Optimizer.

    Args:
        model (torch.nn.Module): Model.

    Returns:
        torch.optim.Optimizer: Initialized optimizer.
    """
    match kwargs.pop("name"):
        case "AdamW":
            return AdamW(model.parameters(), **kwargs)
        case "Adam":
            return Adam(model.parameters(), **kwargs)
        # DeepSpeed CPU AdamW implementation, for CPU offload usage. 
        case "CPUAdamW":
            return DeepSpeedCPUAdam(model.parameters(), **kwargs) # AdamW is enabled by default.
        case _:
            raise ValueError("Unrecognized optimizer name. Options are: Adam and AdamW for PyTorch implementation and CPUAdamW for DeepSpeed implementation.")
