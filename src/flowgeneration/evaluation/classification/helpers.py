from typing import List, Optional, Tuple
import pandas as pd
import pickle
import os
from tqdm import tqdm
import numpy as np

from flowgeneration.evaluation.classification.config import PreprocessingConfig
from flowgeneration.evaluation.classification.preprocessor_rf import FeaturePreprocessor
from flowgeneration.flow_summary.flow_summary import FlowSummary, load_flow_summaries
from flowgeneration.data.processors import ClipQuantilesTransform, LogTransform
import flowgeneration.config.config as CONFIG

FEATURES_TO_DROP = [
    "start_timestamp",
    "end_timestamp",
    "protocols",
]

TIME_FEATURES = [
    "packets-per-second.send",
    "packets-per-second.recv",
    "packets-per-second.total",
    "inter-time.send.min",
    "inter-time.send.max",
    "inter-time.send.avg",
    "inter-time.send.mean",
    "inter-time.send.std",
    "inter-time.send.var",
    "inter-time.recv.min",
    "inter-time.recv.max",
    "inter-time.recv.avg",
    "inter-time.recv.mean",
    "inter-time.recv.std",
    "inter-time.recv.var",
    "inter-time.total.min",
    "inter-time.total.max",
    "inter-time.total.avg",
    "inter-time.total.mean",
    "inter-time.total.std",
    "inter-time.total.var",
]

# FEATURES_TO_DROP.extend(TIME_FEATURES)

def flow_summaries_to_df(flow_summaries: List[FlowSummary]):
    data = []

    for flow_summary in tqdm(flow_summaries):

        data_point = {k: v for k, v in flow_summary.features.items() if k not in FEATURES_TO_DROP}
        data_point['direction'] = int(data_point['direction'] == "CLIENT_TO_SERVER")

        data.append(data_point)

    return pd.DataFrame(data)


def flow_summaries_from_pkl_to_df(pkl_path: str, include_list: Optional[List[str]] = None):
    flow_summaries = load_flow_summaries(pkl_path)

    return flow_summaries_from_dict_to_df(flow_summaries, include_list)


def flow_summaries_from_dict_to_df(flow_summaries_dict, include_list: Optional[List[str]] = None):

    if include_list is None:
        flow_summaries = [flow_summary for _, flow_summary in flow_summaries_dict.items()]
    else:
        flow_summaries = [flow_summary for file_path, flow_summary in flow_summaries_dict.items() if file_path in include_list]

    return flow_summaries_to_df(flow_summaries)


FEATURES_NOT_TO_TRANSFORM = [
    "direction",
    "_dataset",
]
# def pre_process_dfs(train_df, test_df):
#     train_df = train_df.copy()
#     test_df = test_df.copy()
#     
#     train_df['_dataset'] = 'train'
#     test_df['_dataset'] = 'test'
#     combined_df = pd.concat([train_df, test_df], ignore_index=True)
#
#     clipper = ClipQuantilesTransform(0.1, 0.9)
#     log_transformer = LogTransform()
#     for column in combined_df.columns:
#         if column in FEATURES_NOT_TO_TRANSFORM:
#             continue
#
#         # if CONFIG.VERBOSE:
#         #     print(column)
#         combined_df[column] = clipper.transform(log_transformer.transform(combined_df[column]))
#
#     train_df = combined_df[combined_df['_dataset'] == 'train'].drop(columns=['_dataset'])
#     test_df = combined_df[combined_df['_dataset'] == 'test'].drop(columns=['_dataset'])
#     
#     return train_df, test_df


def pre_process_dfs(train_df, test_df, excluded_features: List[str]=["direction"]):
    preprocessor = FeaturePreprocessor(config=PreprocessingConfig())

    included_features = [
        col for col in train_df.columns if col not in excluded_features
    ]

    missing_cols = set(included_features) - set(test_df.columns)
    if missing_cols:
        raise ValueError(f"Test DataFrame missing columns: {missing_cols}")

    preprocessor.fit(train_df[included_features])

    # Transform
    train_transformed = preprocessor.transform(train_df[included_features])
    test_transformed = preprocessor.transform(test_df[included_features])

    # Re-add excluded features
    train_result = pd.concat(
        [train_transformed, train_df[excluded_features]],
        axis=1
    )

    test_result = pd.concat(
        [test_transformed, test_df[excluded_features]],
        axis=1
    )

    # Ensure the same column order
    train_result = train_result[train_df.columns]
    test_result = test_result[test_df.columns]

    return train_result, test_result


def convert_str_to_list(x):
    if type(x) is str:
        result = [int(i) for i in x[1:-1].split(",") if len(i) > 0]
        result = result if len(result) >= 1 else [-1]
    elif type(x) is list:
        result = x
    else:
        raise ValueError(f"Unknown type {type(x)}")
    return result

def convert_list_to_one_hot(x, num_classes):
    one_hot = np.zeros((len(x), num_classes), dtype=int)

    # Set 1s in the appropriate positions
    for i, labels in enumerate(x):
        one_hot[i, labels] = 1

    return one_hot
    

def load_and_process_index_file(index_file:str) -> pd.DataFrame:
    """
    Loads the index file and processes it based on the presence of 'label' or 'label_idxs'.
    Converts 'label' column to 'label_idxs' if necessary and returns the processed dataframe.
    """
    # Read the full index file
    index_df = pd.read_csv(index_file)

    # Handle different column names dynamically
    if "label" in index_df.columns:
        # Convert the 'label' column to 'label_idxs' and format as a string list
        index_df["label_idxs"] = index_df["label"].apply(lambda x: f"[{x}]")
        index_df = index_df.drop(columns=["label"])

    # Ensure label_idxs is present, even if 'label' column wasn't there
    if "label_idxs" not in index_df.columns:
        raise ValueError(f"Neither 'label' nor 'label_idxs' found in {index_file}")

    return index_df

def process_classification_data_and_save(train_path, test_path, output_path, index_file_1:str="/data/hiwi/hschw001/merged_file.csv", index_file_2:str="/data/hiwi/hschw001/data_generated/metadata.csv", combine_index_files:bool=False):
     # Process the first index file
    index_df = load_and_process_index_file(index_file_1)

    # If combining with the second index file
    if combine_index_files:
        generated_index_df = load_and_process_index_file(index_file_2)
        index_df = pd.concat([index_df, generated_index_df], ignore_index=True)

    label_dict = dict(zip(index_df['file_path'], index_df['label_idxs']))

    train_data = load_flow_summaries(train_path)
    X_train = flow_summaries_from_dict_to_df(train_data)
    y_train = list(train_data.keys())
    y_train = [convert_str_to_list(label_dict.get(file_path, "[]")) for file_path in y_train]
    y_train = [[item for item in sublist if item != -1] for sublist in y_train]

    test_data = load_flow_summaries(test_path)
    X_test = flow_summaries_from_dict_to_df(test_data)
    y_test = list(test_data.keys())
    y_test = [convert_str_to_list(label_dict.get(file_path, "[]")) for file_path in y_test]
    y_test = [[item for item in sublist if item != -1] for sublist in y_test]

    num_classes = max(max(max(sublist) for sublist in y_train), max(max(sublist) for sublist in y_test)) + 1
    y_train = convert_list_to_one_hot(y_train, num_classes)
    y_test = convert_list_to_one_hot(y_test, num_classes)

    X_test = X_test[X_train.columns]

    X_train, X_test = pre_process_dfs(X_train, X_test)

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    with open(os.path.join(output_path, 'x_train.pkl'), 'wb') as file:
        pickle.dump(X_train, file)

    with open(os.path.join(output_path, 'y_train.pkl'), 'wb') as file:
        pickle.dump(y_train, file)

    with open(os.path.join(output_path, 'x_test.pkl'), 'wb') as file:
        pickle.dump(X_test, file)

    with open(os.path.join(output_path, 'y_test.pkl'), 'wb') as file:
        pickle.dump(y_test, file)

def load_classification_data(output_path):
    with open(os.path.join(output_path, 'x_train.pkl'), 'rb') as file:
        X_train = pickle.load(file)
    
    with open(os.path.join(output_path, 'y_train.pkl'), 'rb') as file:
        y_train = pickle.load(file)
    
    with open(os.path.join(output_path, 'x_test.pkl'), 'rb') as file:
        X_test = pickle.load(file)
    
    with open(os.path.join(output_path, 'y_test.pkl'), 'rb') as file:
        y_test = pickle.load(file)
        
    return X_train, y_train, X_test, y_test

def process_classification_data_from_lists(
    train_summaries: List[FlowSummary],
    train_labels: List[List[int]],
    test_summaries: List[FlowSummary],
    test_labels: List[List[int]],
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    
    # Convert summaries to DataFrames
    X_train = flow_summaries_to_df(train_summaries)
    X_test = flow_summaries_to_df(test_summaries)

    # Clean labels: remove -1 if any
    y_train = [[label for label in labels if label != -1] for labels in train_labels]
    y_test = [[label for label in labels if label != -1] for labels in test_labels]

    # Determine number of classes
    all_labels = y_train + y_test
    num_classes = max([max(l) for l in all_labels if l]) + 1

    # Convert to one-hot
    y_train = convert_list_to_one_hot(y_train, num_classes)
    y_test = convert_list_to_one_hot(y_test, num_classes)

    # Align test to train columns
    X_test = X_test[X_train.columns]

    # Preprocess features
    X_train, X_test = pre_process_dfs(X_train, X_test)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    # Real data
    process_classification_data_and_save(
        train_path="pickeled_files/flow_summaries/real_data/cic-ids-2017-flows_data/train.pkl",
        test_path="pickeled_files/flow_summaries/real_data/cic-ids-2017-flows_data/test.pkl",
        output_path="pickeled_files/classifier_data/real_data//cic-ids-2017-flows"
    )

    # Generated data
    # process_and_save(
    #     train_path="pickeled_files/flow_summaries/generated/train.pkl",
    #     test_path="pickeled_files/flow_summaries/real_data/test.pkl",
    #     output_path="pickeled_files/classifier_data/generated_data",
    #     generated=True,
    # )


