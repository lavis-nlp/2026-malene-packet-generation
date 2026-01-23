import os
import json
import pandas as pd
import argparse

from sklearn.model_selection import train_test_split
from tqdm import tqdm

from flowgeneration.evaluation.evaluate import analyze_data, evaluate_all, evaluate_all_from_metadata


def eval_from_dirs(pcaps_generated_dir, pcaps_real_dir, limit_data=None):
    # colleect all pcap files from both directories
    generated_pcaps = [
        os.path.join(pcaps_generated_dir, f)
        for f in os.listdir(pcaps_generated_dir)
        if f.endswith(".pcap")
    ]
    generated_pcaps.sort()
    generated_labels = get_labels(pcaps_generated_dir)

    real_pcaps = [
        os.path.join(pcaps_real_dir, f)
        for f in os.listdir(pcaps_real_dir)
        if f.endswith(".pcap")
    ]
    real_pcaps.sort()
    real_labels = get_labels(pcaps_real_dir)

    min_len = min(len(generated_pcaps), len(real_pcaps))
    if limit_data is not None:
        min_len = min(min_len, limit_data)

    generated_pcaps = generated_pcaps[:min_len]
    generated_labels = generated_labels[:min_len]
    real_pcaps = real_pcaps[:min_len]
    real_labels = real_labels[:min_len]


    # split into train and test sets
    idx_train, idx_test = train_test_split(
        list(range(min_len)), test_size=0.2, random_state=42
    )

    results = {}

    results["generated"] = evaluate_all(
        generated_data=[generated_pcaps[i] for i in idx_train],
        generated_labels=[generated_labels[i] for i in idx_train],
        validation_data=[real_pcaps[i] for i in idx_test],
        validation_labels=[real_labels[i] for i in idx_test],
    )
    results["real"] = evaluate_all(
        generated_data=[real_pcaps[i] for i in idx_train],
        generated_labels=[real_labels[i] for i in idx_train],
        validation_data=[real_pcaps[i] for i in idx_test],
        validation_labels=[real_labels[i] for i in idx_test],
    )

    print(json.dumps(results, indent=4))

def get_labels(pcap_dir):
    csv_files = [
        os.path.join(pcap_dir, f)
        for f in os.listdir(pcap_dir)
        if f.endswith(".csv")
    ]
    csv_files.sort()

    labels = []
    for csv_path in tqdm(csv_files, desc="Loading labels"):
        flow_label = -1

        try:
            df = pd.read_csv(csv_path)
            if "flow_label" in df.columns:
                flow_label = int(df["flow_label"].iloc[0])
        except Exception as e:
            pass

        labels.append(flow_label)

    return labels

def eval_from_metadata(pcaps_generated_dir, pcaps_real_dir, limit_data=None):
    metadata_path_generated = os.path.join(pcaps_generated_dir, "metadata.csv")
    metadata_path_real = os.path.join(pcaps_real_dir, "metadata.csv")

    df_generated = pd.read_csv(metadata_path_generated)
    df_real = pd.read_csv(metadata_path_real)

    # csv header:
    # csv_file,pcap_file,flow_label,original_flow_file
    generated_pcaps = df_generated["pcap_file"].tolist()
    generated_labels = df_generated["flow_label"].tolist()
    real_pcaps = df_real["pcap_file"].tolist()
    real_labels = df_real["flow_label"].tolist()

    min_len = min(len(generated_pcaps), len(real_pcaps))
    if limit_data is not None:
        min_len = min(min_len, limit_data)

    generated_pcaps = generated_pcaps[:min_len]
    generated_labels = generated_labels[:min_len]
    real_pcaps = real_pcaps[:min_len]
    real_labels = real_labels[:min_len]

    # split into train and test sets
    idx_train, idx_test = train_test_split(
        list(range(min_len)), test_size=0.2, random_state=42
    )

    results = {}

    results["generated"] = evaluate_all(
        generated_data=[generated_pcaps[i] for i in idx_train],
        generated_labels=[generated_labels[i] for i in idx_train],
        validation_data=[real_pcaps[i] for i in idx_test],
        validation_labels=[real_labels[i] for i in idx_test],
    )

    results["real"] = evaluate_all(
        generated_data=[real_pcaps[i] for i in idx_train],
        generated_labels=[real_labels[i] for i in idx_train],
        validation_data=[real_pcaps[i] for i in idx_test],
        validation_labels=[real_labels[i] for i in idx_test],
    )


def eval_2(metadata_file: str, limit_data=None, save_path: str = None):
    df = pd.read_csv(metadata_file)

    generated_pcaps = df["generated_flow_path"].tolist()
    generated_labels = df["label"].tolist()
    real_pcaps = df["validation_flow_path"].tolist()
    # replace dir with "/data/hiwi/hschw001/flowvisualization/saved_models/net_ssm_tcp_only_cic/real_flows/original"
    real_pcaps = [
        path.replace(
            "/data/hiwi/hschw001/flowvisualization/saved_models/net_ssm_tcp_only_cic/generation/real_flows",
            "/data/hiwi/hschw001/flowvisualization/saved_models/net_ssm_tcp_only_cic/real_flows/original",
        )
        for path in real_pcaps
    ]
    real_labels = df["label"].tolist()

    min_len = min(len(generated_pcaps), len(real_pcaps))
    if limit_data is not None:
        min_len = min(min_len, limit_data)

    generated_pcaps = generated_pcaps[:min_len]
    generated_labels = generated_labels[:min_len]
    real_pcaps = real_pcaps[:min_len]
    real_labels = real_labels[:min_len]

    # split into train and test sets
    idx_train, idx_test = train_test_split(
        list(range(min_len)), test_size=0.2, random_state=42
    )

    results = {}

    results["generated"] = evaluate_all(
        generated_data=[generated_pcaps[i] for i in idx_train],
        generated_labels=[generated_labels[i] for i in idx_train],
        validation_data=[real_pcaps[i] for i in idx_test],
        validation_labels=[real_labels[i] for i in idx_test],
    )

    results["real"] = evaluate_all(
        generated_data=[real_pcaps[i] for i in idx_train],
        generated_labels=[real_labels[i] for i in idx_train],
        validation_data=[real_pcaps[i] for i in idx_test],
        validation_labels=[real_labels[i] for i in idx_test],
    )

    print(json.dumps(results, indent=4))
    if save_path is not None:
        with open(save_path, "w") as f:
            json.dump(results, f, indent=4)

def eval_from_metadata2(metadata_file, limit_data=None, save_path: str = None):
    if limit_data is not None:
        metadata_file = pd.read_csv(metadata_file)
        metadata_file = metadata_file.iloc[:limit_data]

    result = evaluate_all_from_metadata(metadata_file, stratify=True, verbose=False)

    print("Final Results:")
    print(json.dumps(result, indent=4))

    if save_path is not None:
        base_dir = os.path.dirname(save_path)
        os.makedirs(base_dir, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(result, f, indent=4)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the quality of generated pcap files against real pcap files."
    )
    parser.add_argument(
        "--metadata_file",
        type=str,
        required=True,
        help="Path to the metadata CSV file containing generated and real pcap file paths.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="evaluation_results.json",
        help="Path to save the evaluation results as a JSON file.",
    )
    parser.add_argument(
        "--limit_data",
        type=int,
        default=None,
        help="Limit the number of samples to use from each directory.",
    )

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    metadata_file = args.metadata_file
    limit_data = args.limit_data
    save_path = args.save_path
    eval_from_metadata2(metadata_file, limit_data=limit_data, save_path=save_path)

