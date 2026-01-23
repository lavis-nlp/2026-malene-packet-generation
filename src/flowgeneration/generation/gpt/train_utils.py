
import os
import pickle
from typing import Literal

import torch

from flowgeneration.generation.gpt.model import PackageGPT, PackageGPTConsecutiveHeads
from flowgeneration.generation.gpt.utils import create_config


def load_model_and_processor(path, model_type: Literal["normal", "consecutive"] = "normal"):
    model_path = os.path.join(path, "gpt_model.pth")
    processor_path = os.path.join(path, "gpt_processor.pkl")
    
    with open(processor_path, 'rb') as f:
        processor = pickle.load(f)

    if model_type == "normal":
        model = PackageGPT(input_dim=processor.total_dim, config=create_config(), processor=processor)
    elif model_type == "consecutive":
        model = PackageGPTConsecutiveHeads(input_dim=processor.total_dim, config=create_config(), processor=processor)
    else:
        raise Exception(f"Model type '{model_type}' is not supported!")

    model.load_state_dict(torch.load(model_path, weights_only=True))

    return model, processor
