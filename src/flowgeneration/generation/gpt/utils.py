import os
import pickle
from typing import List, Literal, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import wandb

import torch
from torch.utils.data import Dataset
from transformers import GPT2Config

from flowgeneration.evaluation.analyze_data import count_attributes
from flowgeneration.evaluation.classification.random_forest import RandomForestEvaluator
from flowgeneration.evaluation.domain_knowledge.domain_knowledge import DomainKnowledgeTest
from flowgeneration.flow_summary.flow_summary import create_flow_summaries_direct
from flowgeneration.generation.gpt.processor import TabularFeatureProcessor
import flowgeneration.generation.gpt.config as CONFIG

def create_config():
    config = GPT2Config(
        vocab_size=1,
        n_positions=CONFIG.GPT_N_POSITIONS,
        n_embd=CONFIG.GPT_N_EMBD,
        n_layer=CONFIG.GPT_N_LAYER,
        n_head=CONFIG.GPT_N_HEAD,
    )
    return config

def save_model_conditional(model, processor, best_val_loss, new_val_loss, path):
    if best_val_loss <= new_val_loss:
        return best_val_loss
    
    dir_name = os.path.dirname(path)
    os.makedirs(dir_name, exist_ok=True)

    model_path = os.path.join(dir_name, "gpt_model.pth")
    processor_path = os.path.join(dir_name, "gpt_processor.pkl")

    torch.save(model.state_dict(), model_path)
    
    with open(processor_path, 'wb') as f:
        pickle.dump(processor, f)

    print("Saved model to", path)

    return new_val_loss


def save_flows(flow_list: List[pd.DataFrame], save_path: str):
    dir_name = os.path.dirname(save_path)
    os.makedirs(dir_name, exist_ok=True)

    for i, flow in enumerate(flow_list):
        flow_path = os.path.join(dir_name, f"generated_{i}.csv")
        flow.to_csv(flow_path, index=False)

def format_generated_flow(df):
    # Ensure no infinite or NaN values
    df.replace([np.inf, -np.inf, np.nan], 0, inplace=True)

    rename_dict = {
        "package_length": "frame.len",
        "tcp_flags": "tcp.flags",
    }
    df.rename(columns=rename_dict, inplace=True)

    max_timestamp = 1e6
    df["time_diff"] = df["time_diff"].clip(0, max_timestamp)
    df["frame.time_epoch"] = df["time_diff"].cumsum()

    return df

def create_plots(flows: List[pd.DataFrame] | Dataset, processor: Optional[TabularFeatureProcessor] = None, prefix: str = "val/"):

    def create_single_plot(attr, counter):
        expanded_values = []
        for val, count in counter.items():
            expanded_values.extend([val] * count)  # repeat each value based on count

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_title(f"{attr} Distribution")

        if is_numerical(expanded_values):
            ax.hist(expanded_values, bins=20, color='skyblue', edgecolor='black')
            ax.set_xlabel(attr)
            ax.set_ylabel("Frequency")
        else:
            sorted_items = sorted(counter.items(), key=lambda x: str(x[0]))
            str_keys = [str(k) for k, _ in sorted_items]
            values = [v for _, v in sorted_items]
            ax.bar(str_keys, values, color='salmon', edgecolor='black')
            ax.set_xlabel("Category")
            ax.set_ylabel("Count")
            ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        result = wandb.Image(fig)
        plt.close(fig)
        return result 

    flows_list = []
    if isinstance(flows, Dataset):
        assert processor is not None, "Processor must be provided when using Dataset"
        # Convert Dataset to DataFrame with processor
        for flow in flows:
            flow_df = processor.inverse_transform(flow.numpy())
            flows_list.append(flow_df)
    else:
        # Assume flows is a list of DataFrames
        flows_list = flows

    flow_level_attributes, packet_level_attributes = count_attributes(flows_list)

    plots = {}

    # Flatten and prepare flow-level histograms
    for attr, counter in flow_level_attributes.items():
        plots[f"{prefix}flow/{attr}"] = create_single_plot(attr, counter)

    # Flatten and prepare packet-level histograms
    for attr, counter in packet_level_attributes.items():
        plots[f"{prefix}packet/{attr}"] = create_single_plot(attr, counter)

    return plots
    
def is_numerical(values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)

def validate_generated_flows(generated_flows, val_data):
    results = {}

    generated_flows = [format_generated_flow(flow) for flow in generated_flows]
    val_data = [format_generated_flow(flow) for flow in val_data]

    # Create summary statistics for flows
    flow_summaries_generated = create_flow_summaries_direct(generated_flows)
    labels_generated = [[df["flow_label"][0]] for df in generated_flows]

    flow_summaries_val = create_flow_summaries_direct(val_data)
    labels_val = [[df["flow_label"][0]] for df in val_data]

    # Domain-specific evaluation
    domain_knowledge_evaluator = DomainKnowledgeTest()
    results.update(domain_knowledge_evaluator.eval(flow_summaries_generated))

    random_forest_evaluator = RandomForestEvaluator()
    results_rf = random_forest_evaluator.eval(
        X_train=flow_summaries_generated,
        y_train=labels_generated,
        X_test=flow_summaries_val,
        y_test=labels_val,
    )
    results_rf.pop("per_class", None)
    results.update(results_rf)

    # Rename keys to include "val/" for wandb
    results = {f"val/{k}": v for k, v in results.items()}

    # # Log a few example flows to wandb as tables
    for i, flow in enumerate(generated_flows[:5]):
        print(flow)

    return results


def broadcast_multiply(tensors):
    reshaped = []
    for i, t in enumerate(tensors):
        shape = [1] * len(tensors)
        shape[i] = -1
        reshaped.append(t.view(*shape))
    
    result = reshaped[0]
    for t in reshaped[1:]:
        result = result * t
    return result

def broadcast_multiply_log(tensors):
    reshaped_logs = []
    for i, t in enumerate(tensors):
        shape = [1] * len(tensors)
        shape[i] = -1
        # Take log of tensor and reshape for broadcasting
        reshaped_logs.append(torch.log(t).view(*shape))
    
    # Sum all logs (broadcasted), then exponentiate
    log_sum = reshaped_logs[0]
    for log_t in reshaped_logs[1:]:
        log_sum = log_sum + log_t
    return log_sum.view(-1)

def get_index_grid(x):
    if isinstance(x, torch.Tensor):
        indices = [torch.arange(t.shape[-1]) for t in x]
    elif isinstance(x, list):
        indices = [torch.arange(t) for t in x]
    else:
        raise Exception(f"Type {type(x)} for x is not supported.")

    grid = torch.cartesian_prod(*indices)
    
    return grid

def expand_index_grid_item(index_grid_item: torch.Tensor, cont_cols_max_classes: List[int]):
    """
    Expands a single index grid item to concatinated one-hot vectors for continuous columns.
    """
    expanded = []
    for i, idx in enumerate(index_grid_item):
        one_hot = torch.zeros(cont_cols_max_classes[i], dtype=torch.float32)
        one_hot[idx] = 1.0
        expanded.append(one_hot)
    return torch.cat(expanded, dim=0)
