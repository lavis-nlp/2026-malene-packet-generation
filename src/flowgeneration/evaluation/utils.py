import pandas as pd
from typing import List

import matplotlib.pyplot as plt
import wandb
from flowgeneration.core.flow_labels import FlowLabel
from flowgeneration.evaluation.analyze_data import count_attributes
from flowgeneration.evaluation.classification.random_forest import RandomForestEvaluator
from flowgeneration.evaluation.domain_knowledge.domain_knowledge import (
    DomainKnowledgeTest,
)
from flowgeneration.flow_summary.flow_summary import create_flow_summaries_direct


def evaluate_dfs(generated_dfs, generated_labels, validation_dfs, validation_labels):
    assert len(generated_dfs) == len(generated_labels)
    assert len(validation_dfs) == len(validation_labels)

    results = {}

    # Create summary statistics for flows
    flow_summaries_generated = create_flow_summaries_direct(generated_dfs)
    flow_summaries_val = create_flow_summaries_direct(validation_dfs)

    # Remove empty dfs from flow summaries
    invalid_generated_flows = clean_flow_summaries(flow_summaries_generated, generated_labels)
    invalid_val_flows = clean_flow_summaries(flow_summaries_val, validation_labels)

    results.update({
        "invalid_generated_flows": invalid_generated_flows / len(generated_dfs),
        "invalid_val_flows": invalid_val_flows / len(validation_dfs),
    })

    generated_labels = normalize_labels(generated_labels)
    validation_labels = normalize_labels(validation_labels)

    # Domain-specific evaluation
    domain_knowledge_evaluator = DomainKnowledgeTest()
    results.update(domain_knowledge_evaluator.eval(flow_summaries_generated))

    random_forest_evaluator = RandomForestEvaluator()
    results_rf = random_forest_evaluator.eval(
        X_train=flow_summaries_generated,
        y_train=generated_labels,
        X_test=flow_summaries_val,
        y_test=validation_labels,
    )
    results_rf.pop("per_class", None)
    results.update(results_rf)

    # Rename keys to include "val/" for wandb
    results = {f"val/{k}": v for k, v in results.items()}


    # # Log a few example flows to wandb as tables (by printing it for the logs)
    for i, flow in enumerate(generated_dfs[:5]):
        print(flow)

    return results

def clean_flow_summaries(flow_summaries, labels):
    """
    Returns:
        int: The number of None elements removed.
    """
    # Find indices where items are not None
    valid_indices = [i for i, item in enumerate(flow_summaries) if item is not None]
    
    # Count how many were None
    removed_count = len(flow_summaries) - len(valid_indices)
    
    # Update the lists in place
    labels[:] = [labels[i] for i in valid_indices]
    flow_summaries[:] = [flow_summaries[i] for i in valid_indices]
    
    return removed_count

def normalize_labels(all_labels):
    """
    Convert a nested list of labels (strings or ints) into FlowLabel enums.
    Returns a nested list of FlowLabel members.
    """
    normalized = []
    for labels in all_labels:
        converted = []

        # Ensure all lists are nested lists
        if type(labels) is not list:
            labels = [labels]

        for lbl in labels:
            if isinstance(lbl, FlowLabel):
                # already a FlowLabel
                converted.append(lbl.value)
            elif isinstance(lbl, int):
                # convert from integer value
                converted.append(lbl)
            elif isinstance(lbl, str):
                # convert from string name
                enum_val = FlowLabel.from_str(lbl)
                if enum_val is not None:
                    converted.append(enum_val.value)
                else:
                    print(f"Unknown label string: {lbl}. Adding -1 instead.")
                    converted.append(-1)

            else:
                raise TypeError(f"Unsupported label type: {type(lbl)}")
        normalized.append(converted)
    return normalized


def create_plots(
    flows: List[pd.DataFrame],
    prefix: str = "val/",
):
    def is_numerical(values):
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)

    def create_single_plot(attr, counter):
        expanded_values = []
        for val, count in counter.items():
            expanded_values.extend([val] * count)  # repeat each value based on count

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_title(f"{attr} Distribution")

        if is_numerical(expanded_values):
            ax.hist(expanded_values, bins=20, color="skyblue", edgecolor="black")
            ax.set_xlabel(attr)
            ax.set_ylabel("Frequency")
        else:
            sorted_items = sorted(counter.items(), key=lambda x: str(x[0]))
            str_keys = [str(k) for k, _ in sorted_items]
            values = [v for _, v in sorted_items]
            ax.bar(str_keys, values, color="salmon", edgecolor="black")
            ax.set_xlabel("Category")
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        result = wandb.Image(fig)
        plt.close(fig)
        return result

    flow_level_attributes, packet_level_attributes = count_attributes(flows)

    plots = {}

    # Flatten and prepare flow-level histograms
    for attr, counter in flow_level_attributes.items():
        plots[f"{prefix}flow/{attr}"] = create_single_plot(attr, counter)

    # Flatten and prepare packet-level histograms
    for attr, counter in packet_level_attributes.items():
        plots[f"{prefix}packet/{attr}"] = create_single_plot(attr, counter)

    return plots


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
