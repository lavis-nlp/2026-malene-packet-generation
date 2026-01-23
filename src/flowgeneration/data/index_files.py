import os
from typing import List, Optional
import pandas as pd
from tqdm import tqdm

def create_index_file(base_dir, index_file="file_index.csv", max_files: Optional[int]=None, verbose: bool=True):
    if verbose:
        print(f"Recursively collecting files in {base_dir}...")

    file_paths = []

    for root, _, files in os.walk(base_dir):
        if max_files is not None and len(file_paths) >= max_files:
            break

        for file in files:
            if max_files is not None and len(file_paths) >= max_files:
                break

            if not file.endswith(".csv") or file.startswith("._"):
                continue
            file_paths.append(os.path.join(root, file))

    iter = tqdm(file_paths, desc="Indexing files") if verbose else file_paths

    rows = []

    for file_path in iter:

        file_path_pcap = file_path.removesuffix(".csv") + ".pcap"

        try:
            df_file = pd.read_csv(
                file_path, 
                usecols=lambda col: col in [
                    'udp.srcport', 'udp.dstport', 'udp.length',
                    'tcp.srcport', 'tcp.dstport', 'tcp.flags',
                    'ip.src', 'ip.dst'
                ],
                low_memory=False  # handles mixed types more safely
            )

            package_count = len(df_file)

            udp = df_file[['udp.srcport', 'udp.dstport', 'udp.length']].notna().any().any()
            tcp = df_file[['tcp.srcport', 'tcp.dstport', 'tcp.flags']].notna().any().any()
            has_ip_address = df_file[['ip.src', 'ip.dst']].notna().any().any()

        except Exception as e:
            print(f"Skipping file {file_path} due to error: {e}")
            continue

        vpn = 'iscx-vpn-2016-vpn' in file_path

        rows.append((file_path, file_path_pcap, package_count, udp, tcp, has_ip_address, vpn))

    indexed_files = pd.DataFrame(rows, columns=["file_path", "flow_pcap", "package_count", "udp", "tcp", "has_ip_address", "vpn"])
    indexed_files.to_csv(index_file, index=False)

    if verbose:
        print(f"Indexed {indexed_files.shape[0]} files.")

def change_file_path(label_df, old_base_dir, new_base_dir):

    label_df["flow_pcap"] = label_df["flow_pcap"].apply(lambda x: new_base_dir + x.removeprefix(old_base_dir))
    label_df["file_path"] = label_df["flow_pcap"].apply(lambda x: x.removesuffix(".pcap") + ".csv")


def detect_base_dir(label_df: pd.DataFrame, index_df: pd.DataFrame, base_dir_index_df: str) -> str:
    """
    Auto-detects the base directory of the label_df. Assumes:
        1. base_dir_index_df is the base directory of index_df
        2. The files in index_df have the same relative structure as in label_df (at least one match)

    Args:
        label_df (pd.DataFrame): DataFrame containing file paths in column 'file_path'
        index_df (pd.DataFrame): DataFrame containing file paths in column 'file_path'
        base_dir_index_df (str): Known base directory for index_df

    Returns:
        str: Detected base directory for label_df
    """
    # Normalize base_dir_index_df to ensure consistent path format
    base_dir_index_df = os.path.normpath(base_dir_index_df)

    for index_path in index_df["flow_pcap"]:
        # print("Checking index path:", index_path)
        # Normalize and remove base_dir_index_df prefix to get relative suffix
        norm_index_path = os.path.normpath(index_path)
        if not norm_index_path.startswith(base_dir_index_df):
            continue
        rel_suffix = os.path.relpath(norm_index_path, base_dir_index_df)

        # Search for a matching suffix in label_df
        for label_path in label_df["flow_pcap"]:
            norm_label_path = os.path.normpath(label_path)
            if norm_label_path.endswith(rel_suffix):
                # Found match — remove suffix to get base dir
                base_dir = norm_label_path[: -len(rel_suffix)].rstrip(os.sep)
                return base_dir

    raise ValueError("Unable to detect base directory for label_df.")


def index_file_add_labels(index_file: str, label_files: List[str], output_file="merged_file.csv", old_base_dir: Optional[str]=None, new_base_dir: Optional[str]=None, verbose: bool=True):
    index_df = pd.read_csv(index_file)
    label_df_list = [pd.read_csv(file) for file in label_files]
    label_df = pd.concat(label_df_list, ignore_index=True)

    if old_base_dir and new_base_dir:
        if old_base_dir == "auto":
            if verbose:
                print("Auto-detecting old base directory...")
            old_base_dir = detect_base_dir(label_df, index_df, new_base_dir)

        if verbose:
            print(f"Changing file paths from {old_base_dir} to {new_base_dir}...")
        change_file_path(label_df, old_base_dir, new_base_dir)

    # Merge on 'file_path', keeping all rows from df1 (left join)
    df_merged = index_df.merge(label_df[['file_path', 'flow_pcap', 'label_idxs', 'label_names']], on=['flow_pcap', 'file_path'], how='left')

    # Save the merged file
    df_merged.to_csv(output_file, index=False)

    if verbose:
        print("Merged CSV saved to:", output_file)

