from collections import Counter
from operator import index
from typing import Any, List, Optional, Tuple, Union
import pandas as pd
from sklearn.model_selection import train_test_split
import os
import shutil

from flowgeneration.core.flow_labels import FlowLabel
from flowgeneration.core.load_index_file import load_index_file
from flowgeneration.flow_summary.flow_summary import create_flow_summaries

RANDOM_STATE = 42

def split_train_test(
    index_file,
    train_percentage: float = 0.8,
    min_number_labels: int = 100,
    allow_no_flow_label: bool = False,
    limit_data: Optional[Union[int, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    assert train_percentage >= 0 and train_percentage <= 1.0
    assert min_number_labels >= 2

    df = load_index_file(
        index_file,
        flow_idxs_to_list=True,
        handle_missing_flow_idxs="replace" if allow_no_flow_label else "remove",
        filter_invalid_ip_addresses=True,
        filter_protocols="all",
    )

    # For stratification, pick the first label (you could also randomize or use a smarter choice)
    df["stratify_label"] = df["label_idxs"].apply(lambda x: x[0] if len(x) >= 1 else -1)
    if not allow_no_flow_label:
        df = df[df["stratify_label"] != -1]

    # If limit_data is specified, limit the data, statifying on the stratify_label
    dataset_size = len(df)
    if limit_data is not None:
        dataset_size = limit_data if isinstance(limit_data, int) else int(len(df) * limit_data)

        # Update min_number_labels based on limit_data
        min_number_labels = int(len(df)/dataset_size * min_number_labels)
        

    # Filter out labels with fewer than min_number_labels occurrences
    counts = df["stratify_label"].value_counts()
    df = df[df["stratify_label"].isin(counts[counts >= min_number_labels].index)]

    if limit_data is not None:
        df, _ = train_test_split(
            df,
            train_size=dataset_size,
            random_state=RANDOM_STATE,
            stratify=df["stratify_label"],
        )

    # Now split using stratification
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["stratify_label"]
    )

    return train_df, test_df

def clear_directory(path):
    for item in os.listdir(path):
        full_path = os.path.join(path, item)
        if os.path.isdir(full_path):
            shutil.rmtree(full_path)
        else:
            os.remove(full_path)

def get_filename_without_extension(file_path: str) -> str:
    """
    Returns the filename without its extension.
    """
    return os.path.splitext(os.path.basename(file_path))[0]

def filter_index_file_three_way_handshake(index_file: str):
    flow_summaries = create_flow_summaries(index_file, generated=False, save=False)

    filtered_file_paths = []
    for file_path, flow_summary in flow_summaries.items():
        if flow_summary.tcp_state is not None and flow_summary.tcp_state.handshake_finished:
            filtered_file_paths.append(file_path)

    index_df = pd.read_csv(index_file)
    filtered_index_df = index_df[index_df["file_path"].isin(filtered_file_paths)]

    print(f"Amount of files with three-way handshake: {len(filtered_index_df)}")

    return filtered_index_df


def count_labels(labels: list):
    label_counts = {}
    for label in labels:
        if label not in label_counts:
            label_counts[label] = 0
        label_counts[label] += 1
    return label_counts

def remove_invalid_flow_labels(labels: list, data: list):
    assert len(labels) == len(data)

    invalid_label_values = {label.value for label in FlowLabel.invalid_classes()}

    filtered_labels = []
    filtered_data = []

    for label, data_point in zip(labels, data):
        if label not in invalid_label_values:
            filtered_labels.append(label)
            filtered_data.append(data_point)

    return filtered_labels, filtered_data

def filter_by_min_class_amount(
    all_labels: List[int],
    labels: List[int],
    data: List[Any],
    min_amount: int,
) -> Tuple[List[int], List[Any]]:

    # Count class occurrences in the full dataset
    label_counts = Counter(all_labels)

    # Classes that are frequent enough
    valid_labels = {
        label for label, count in label_counts.items()
        if count >= min_amount
    }
    # print(f"Amount of valid labels (min {min_amount}): {len(valid_labels)}")
    # print(f"Valid labels: {valid_labels}")
    # exit()

    # Filter validation data
    filtered_labels = []
    filtered_data = []

    for label, data_point in zip(labels, data):
        if label in valid_labels:
            filtered_labels.append(label)
            filtered_data.append(data_point)

    return filtered_labels, filtered_data

