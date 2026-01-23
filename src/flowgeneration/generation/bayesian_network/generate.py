import argparse
import os
from typing import Optional
import pandas as pd
import numpy as np

from tqdm import tqdm
from flowgeneration.data.bayesian_network_dataloader import BayesDatasetNew
from flowgeneration.data.converters import df_to_pcap, pcap_tcp_extract_infos
from flowgeneration.data.metadata_file import create_metadata_generation
from flowgeneration.generation.bayesian_network.helpers import get_datasets
from flowgeneration.generation.bayesian_network.new_model import BayesianNetworkFlow


def generate_flows(
    model: BayesianNetworkFlow, dataset_val: BayesDatasetNew, result_dir: str, limit_data: Optional[int] = None
):
    result_dir_generated = os.path.join(result_dir, "generated_flows")
    os.makedirs(result_dir_generated, exist_ok=True)


    generated_filepaths_csv = []
    generated_filepaths_pcap = []
    orig_filepaths_pcap = []
    labels = []

    dataset_len = len(dataset_val)
    for i in tqdm(
        range(len(dataset_val)),
        desc="Generating flows from validation set",
        total=dataset_len if limit_data is None else min(dataset_len, limit_data),
    ):
        if limit_data is not None and i >= limit_data:
            break

        val_flow = dataset_val[i]
        if len(val_flow) <= 1:  # cannot generate flow from single-package flows
            generated_flow = val_flow.copy()
        else:
            try:
                seed_df = val_flow.iloc[:1]
                generated_flow = model.generate_flow(seed_df, max_flow_length=1000)
            except Exception as e:
                print("Error during flow generation:", e)
                continue

        # Save generated flow and real flow as csvs
        generated_flow = postprocess(generated_flow)
        generated_flow_path = os.path.join(result_dir_generated, f"{i}.csv")
        generated_flow.to_csv(generated_flow_path, index=False)

        # Save generated flow and real flow as pcaps
        # 1. Get ips, ports and mac addresses from val_flow
        val_flow_unprocessed_path = dataset_val.csv_files[i]
        val_flow_unprocessed_path_pcap = val_flow_unprocessed_path.replace(".csv", ".pcap")


        if "is_client" in val_flow.columns:
            first_package_is_client = val_flow["is_client"].iloc[0] == 1
        else:
            first_package_is_client = True

        try:
            pcap_info = pcap_tcp_extract_infos(val_flow_unprocessed_path_pcap)
        except ValueError as e:
            print(f"Error extracting pcap info for {val_flow_unprocessed_path_pcap}: {e}")
            continue

        src_ip = pcap_info["ip.src"]
        dst_ip = pcap_info["ip.dst"]
        ttl = pcap_info["ip.ttl"]
        src_mac = pcap_info["eth.src"]
        dst_mac = pcap_info["eth.dst"]
        src_port = pcap_info["tcp.srcport"]
        dst_port = pcap_info["tcp.dstport"]

        # val_flow_unprocessed = pd.read_csv(val_flow_unprocessed_path)
        # src_ip = val_flow_unprocessed["ip.src"].iloc[0]
        # dst_ip = val_flow_unprocessed["ip.dst"].iloc[0]
        # src_mac = val_flow_unprocessed["eth.src"].iloc[0]
        # dst_mac = val_flow_unprocessed["eth.dst"].iloc[0]
        # src_port = val_flow_unprocessed["tcp.srcport"].iloc[0]
        # dst_port = val_flow_unprocessed["tcp.dstport"].iloc[0]

        # 2. Transform to pcap
        pcap_path_generated = os.path.join(result_dir_generated, f"{i}.pcap")
        df_to_pcap(
            generated_flow,
            output_file=pcap_path_generated,
            client_ip=src_ip if first_package_is_client else dst_ip,
            server_ip=dst_ip if first_package_is_client else src_ip,
            client_mac=src_mac if first_package_is_client else dst_mac,
            server_mac=dst_mac if first_package_is_client else src_mac,
            client_port=src_port if first_package_is_client else dst_port,
            server_port=dst_port if first_package_is_client else src_port,
            ttl=ttl,
        )

        # Add information to metadata
        flow_label = dataset_val.labels[i]
        original_flow_path_pcap = dataset_val.csv_files[i].replace(".csv", ".pcap")

        generated_filepaths_csv.append(generated_flow_path)
        generated_filepaths_pcap.append(pcap_path_generated)
        orig_filepaths_pcap.append(original_flow_path_pcap)
        labels.append(flow_label)


    # Save metadata
    metadata = create_metadata_generation(
        filepaths_generated=generated_filepaths_pcap,
        filepaths_original=orig_filepaths_pcap,
        labels=labels,
        additional_info={
            "generated_flow_csv": generated_filepaths_csv,
        },
    )
    metadata_path = os.path.join(result_dir, "metadata.csv")
    metadata.to_csv(metadata_path, index=False)


def postprocess(df: pd.DataFrame, remove_time_features: bool = False) -> pd.DataFrame:
    df = df.copy()
    # Ensure ports are in valid range
    for col in ["payload_length", "package_length"]:
        if col in df.columns:
            # Round down to nearest integer
            df[col] = df[col].apply(lambda x: int(np.floor(x)))

    # Rename columns if they exist
    rename = [("package_length", "frame.len"), ("tcp_flags", "tcp.flags")]
    for old_name, new_name in rename:
        if old_name in df.columns:
            df = df.rename(columns={old_name: new_name})

    # remove columns
    if remove_time_features:
        remove = ["time_diff", "frame.time_epoch"]
        for col in remove:
            if col in df.columns:
                df = df.drop(columns=[col])

    return df

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate network flows using a trained Bayesian Network model."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="bayesian_network_flow_model.pkl",
        help="",
    )
    parser.add_argument(
        "--index_file",
        type=str,
        required=True,
        help="Path to the index file for datasets.",
    )
    parser.add_argument(
        "--save_root",
        type=str,
        required=True,
        help="Directory to save generated flows and metadata.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to generate.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_path = args.model_path
    save_root = args.save_root
    num_samples = args.num_samples
    index_file = args.index_file

    dataset_train, dataset_val = get_datasets(
        index_file=index_file,
    )

    # Load model
    model = BayesianNetworkFlow.load_model(model_path)
    generate_flows(
        model,
        dataset_val,
        result_dir=save_root,
        limit_data=num_samples,
    )

