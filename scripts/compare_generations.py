from collections import defaultdict
import json
import pandas as pd
import argparse
import numpy as np
from tqdm import tqdm

from flowgeneration.evaluation.evaluate import evaluate_all_from_metadata

def eval_from_metadata2(metadata_file1, metadata_file2, n_times=1):
    # Load metadata files
    metadata1 = pd.read_csv(metadata_file1)
    metadata2 = pd.read_csv(metadata_file2)
    
    # Take the inner join on original_flow_path to find common flows
    common_flows = set(metadata1['original_flow_path']).intersection(metadata2['original_flow_path'])
    filtered_metadata1 = metadata1[metadata1['original_flow_path'].isin(common_flows)]
    filtered_metadata2 = metadata2[metadata2['original_flow_path'].isin(common_flows)]
    print(f"Number of common flows: {len(common_flows)}")

    # Evaluate using the common flows
    if n_times > 1:
        result1 = eval_multiple_times(filtered_metadata1, n_times=n_times)
        result2 = eval_multiple_times(filtered_metadata2, n_times=n_times)
    else:
        result1 = evaluate_all_from_metadata(filtered_metadata1, verbose=False, stratify=True)
        result2 = evaluate_all_from_metadata(filtered_metadata2, verbose=False, stratify=True)

    print("Final Results:")
    print("Metadata 1 Results:")
    print(json.dumps(result1, indent=4))
    print("Metadata 2 Results:")
    print(json.dumps(result2, indent=4))

def eval_multiple_times(metadata, n_times=5):
    all_results = []
    for i in tqdm(range(n_times), desc="Evaluations"):
        result = evaluate_all_from_metadata(metadata, verbose=False, stratify=True, random_state=i)
        all_results.append(result)

    # Aggregate results
    result = {}
    for key in all_results[0].keys():
        aggregated = aggregate_metrics(all_results, key)
        result[key] = aggregated
    return result

def aggregate_metrics(all_results, key):
    all_results_key_specific = [res[key] for res in all_results]
    generation_values = collect_metrics(all_results_key_specific, "generation_evaluation")
    generation_stats = compute_stats(generation_values)
    generation_summary = unflatten(generation_stats)
    final_result = {
        "domain_knowledge": all_results[0][key]["domain_knowledge"],  # unchanged
        "generation_evaluation": generation_summary
    }
    return final_result


def collect_metrics(dicts, root_key):
    values = defaultdict(list)

    def recurse(d, path=()):
        for k, v in d.items():
            if isinstance(v, dict):
                recurse(v, path + (k,))
            else:
                values[path + (k,)].append(v)

    for d in dicts:
        recurse(d[root_key])

    return values

def compute_stats(values):
    stats = {}
    for path, vals in values.items():
        stats[path] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1))  # sample std
        }
    return stats

def unflatten(stats):
    result = {}
    for path, value in stats.items():
        cur = result
        for key in path[:-1]:
            cur = cur.setdefault(key, {})
        cur[path[-1]] = value
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare the quality of generated pcap files from two metadata CSV files."
    )
    parser.add_argument(
        "--metadata_file1",
        type=str,
        required=True,
        help="Path to the first metadata CSV file containing generated and real pcap file paths.",
    )
    parser.add_argument(
        "--metadata_file2",
        type=str,
        required=True,
        help="Path to the second metadata CSV file containing generated and real pcap file paths.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    metadata_file1 = args.metadata_file1
    metadata_file2 = args.metadata_file2

    eval_from_metadata2(metadata_file1, metadata_file2)
