import pandas as pd
import os
from pandas.compat import numpy
from sklearn.base import BaseEstimator, TransformerMixin
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from flowgeneration.core.load_index_file import load_index_file

def combine_csv_files(csv_files) -> pd.DataFrame:
    """
    Combine all CSV files in the given directory into a single DataFrame.

    Args:
        directory (str): The path to the directory containing the CSV files.

    Returns:
        pd.DataFrame: A DataFrame containing the combined data from all CSV files.
    """

    # Read and combine all CSV files into a single DataFrame
    combined_df = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)

    return combined_df

class LogMinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.scaler = MinMaxScaler()
    
    def fit(self, X, y=None):
        X = np.log1p(X)  # log(1 + x) to handle zero values
        self.scaler.fit(X)
        return self
    
    def transform(self, X):
        X = np.log1p(X)
        return self.scaler.transform(X)

    def inverse_transform(self, X_scaled):
        X_log = self.scaler.inverse_transform(X_scaled)
        return np.expm1(X_log)  # inverse of log1p

# Features for model:
# - is_client: bool categorical
# - package_length: int continuous
# - flow_label: int categorical
# - package_count: int continuous
# - time_diff: float continuous
# - is_last_package: bool categorical
# - tcp_flags: str categorical
class StanDataset(Dataset):
    def __init__(self, index_file, window_size=3, combined_file=None, preload=False):
        self.window_size = window_size
        self.index_file = pd.read_csv(index_file) if isinstance(index_file, str) else index_file
        self.files = self.index_file["file_path"].tolist()
        self.preload = preload

        self.attributes = {
            "is_client": "categorical",
            "package_length": "continuous",
            "flow_label": "categorical",
            "package_count": "continuous",
            "time_diff": "continuous",
            "is_last_package": "categorical",
            "tcp_flags": "categorical",
            "is_tcp": "categorical",
        }

        # Fixed order of columns
        self.column_order = list(self.attributes.keys())

        if combined_file is not None:
            combined_df = pd.read_csv(combined_file) if isinstance(combined_file, str) else combined_file
        else:
            combined_df = pd.concat((pd.read_csv(f)[self.column_order] for f in self.files), ignore_index=True)

        # Fit scalers/encoders
        self.processors = {}
        self.category_sizes = {}

        for col in self.column_order:
            attr_type = self.attributes[col]
            if col == "package_count":
                scaler = MinMaxScaler(feature_range=(0, 1))
                scaler.fit(np.array(combined_df[[col]]).reshape(-1, 1))
                self.processors[col] = scaler
            elif attr_type == "continuous":
                # scaler = MinMaxScaler()
                scaler = LogMinMaxScaler()  # Use log-scaled MinMaxScaler
                scaler.fit(np.array(combined_df[[col]]).reshape(-1, 1))
                self.processors[col] = scaler
            elif attr_type == "categorical":
                encoder = OrdinalEncoder() 
                encoder.fit(np.array(combined_df[[col]]).reshape(-1, 1))
                self.processors[col] = encoder
                self.category_sizes[self.column_order.index(col)] = len(encoder.categories_[0])
            else:
                raise ValueError(f"Unknown attribute type: {attr_type}")

        # Precompute sample index: (file_idx, row_idx)
        self.sample_index = []
        self.files_preloaded = []

        for file_idx, file_path in enumerate(self.files):
            df = pd.read_csv(file_path)
            df = df[self.column_order]  # enforce column order
            if preload:
                self.files_preloaded.append(df)
            for row_idx in range(len(df)):
                self.sample_index.append((file_idx, row_idx))

    def __len__(self):
        return len(self.sample_index)

    def __getitem__(self, idx):
        file_idx, row_idx = self.sample_index[idx]
        file_path = self.files[file_idx]

        df = self.files_preloaded[file_idx] if self.preload else pd.read_csv(file_path)[self.column_order] 

        start = row_idx - self.window_size
        end = row_idx + 1 # rows plus one to include the current row
        window_df = df.iloc[max(0, start):end].copy()


        # Apply transformations
        for col in self.column_order:
            window_df[col] = self.processors[col].transform(np.array(window_df[col]).reshape(-1, 1)).flatten()
            # If padded with zeros, no transform needed (zeros stay)

        # Padding if needed
        if len(window_df) < self.window_size + 1:
            padding = pd.DataFrame(0, index=range(self.window_size + 1 - len(window_df)), columns=self.column_order)
            window_df = pd.concat([padding, window_df], ignore_index=True)

        x = torch.tensor(window_df.values, dtype=torch.float32)
        y = x[-1]

        # Check for NaN values
        if torch.isnan(x).any() or torch.isnan(y).any():
            print(x)
            raise ValueError(f"NaN values found in sample {idx} (file: {file_path}, row: {row_idx})")

        return x, y

    def get_metadata(self):
        col_to_idx = {col: i for i, col in enumerate(self.column_order)}
        continuous_idxs = [i for i, col in enumerate(self.column_order) if self.attributes[col] == "continuous"]
        categorical_info = {i: self.category_sizes[i] for i in self.category_sizes}

        return col_to_idx, continuous_idxs, categorical_info

    def get_processors(self):
        return self.processors

class FeatureExtractor():
    def extract_features(self, file_path, flow_label):
        input_df = pd.read_csv(file_path, usecols=[
            "frame.time_epoch",
            "frame.number",
            "ip.src",
            "tcp.flags",
            "frame.len",
            'udp.srcport',
            'udp.dstport',
            'tcp.dstport',
            'tcp.srcport',
        ])
        input_df = input_df.sort_values(by=["frame.time_epoch", "frame.number"], ascending=[True, True])
        input_df = input_df.reset_index(drop=True)

        # Create empty DataFrame for output with size of input
        output_df = pd.DataFrame(index=input_df.index, columns=[
            "is_client",
            "package_length",
            "flow_label",
            "package_count",
            "time_diff",
            "is_last_package",
            "tcp_flags",
            "is_tcp",
        ])

        is_tcp = input_df[['tcp.srcport', 'tcp.dstport', 'tcp.flags']].notna().any().any()
        if not is_tcp:
            output_df["tcp_flags"] = "-0x0001"
            output_df["is_tcp"] = 0
        else:
            output_df["tcp_flags"] = input_df["tcp.flags"]
            output_df["is_tcp"] = 1

        # Check if the first package is a client
        first_package_client = self._is_client(input_df, is_tcp)
        output_df["is_client"] = input_df["ip.src"] == input_df.iloc[0]["ip.src"] if first_package_client else input_df["ip.src"] != input_df.iloc[0]["ip.src"]

        # Extract features
        output_df["package_length"] = input_df["frame.len"]
        output_df["flow_label"] = flow_label
        output_df["package_count"] = range(1, len(input_df) + 1)
        output_df["time_diff"] = input_df["frame.time_epoch"].diff().fillna(0)
        output_df["is_last_package"] = input_df.index == (len(input_df) - 1)

        return output_df


    def _is_client(self, df: pd.DataFrame, is_tcp: bool):
        result = True

        src_port = df.loc[0, 'tcp.srcport'] if is_tcp else df.loc[0, 'udp.srcport']
        dst_port = df.loc[0, 'tcp.dstport'] if is_tcp else df.loc[0, 'udp.dstport']

        if src_port != dst_port and src_port < dst_port:
            result = False

        if is_tcp:
            flags = df.loc[0, 'tcp.flags']
            if flags == "0x0002":
                # start of the handshake
                result = True
            elif flags == "0x0012":
                # response to the initial SYN
                result = False

        return result


def preprocess_stan(index_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Load the index file
    index_df = load_index_file(index_file, flow_idxs_to_list=True, handle_missing_flow_idxs='remove')

    # Create a FeatureExtractor instance
    feature_extractor = FeatureExtractor()
    file_infos = []

    # Iterate over each file in the index
    for idx, row in tqdm(index_df.iterrows(), total=len(index_df), desc="Processing files"):
        file_path = row["file_path"]
        flow_label = row["label_idxs"][0] # TODO: Handle multiple labels

        # Extract features
        output_df = feature_extractor.extract_features(file_path, flow_label)

        # Save the output DataFrame to a new CSV file
        output_file_path = os.path.join(output_dir, f"{idx}.csv")
        output_df.to_csv(output_file_path, index=False)

        file_infos.append({
            'file_path': output_file_path,
            'label': flow_label,
        })

    metadata_path = os.path.join(output_dir, 'metadata.csv')
    metadata_df = pd.DataFrame(file_infos)
    metadata_df.to_csv(metadata_path, index=False)

    # Combine all CSV files into a single DataFrame
    combined_df = combine_csv_files([f['file_path'] for f in file_infos])
    combined_file_path = os.path.join(output_dir, 'combined.csv')
    combined_df.to_csv(combined_file_path, index=False)


def plot_continuous_histograms(dataset: StanDataset, bins=50):
    # Combine all data (from preload or reading)
    if dataset.preload:
        combined_df = pd.concat(dataset.files_preloaded, ignore_index=True)
    else:
        combined_df = pd.concat((pd.read_csv(f)[dataset.column_order] for f in dataset.files), ignore_index=True)

    # Filter and transform continuous attributes
    continuous_attrs = [col for col, attr_type in dataset.attributes.items() if attr_type == "continuous"]

    num_attrs = len(continuous_attrs)
    fig, axs = plt.subplots(1, num_attrs, figsize=(5 * num_attrs, 4))

    if num_attrs == 1:
        axs = [axs]  # Ensure iterable if only one plot

    for ax, attr in zip(axs, continuous_attrs):
        # Use fitted scaler to transform the data
        scaler = dataset.processors[attr]
        transformed = scaler.transform(combined_df[[attr]])  # Returns a 2D array
        ax.hist(transformed.ravel(), bins=bins, color='skyblue', edgecolor='black')
        ax.set_title(f"Histogram of {attr} (Scaled)")
        ax.set_xlabel(f"{attr} (scaled)")
        ax.set_ylabel("Frequency")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # import flowvisualisation.config.config as CONFIG
    # from flowvisualisation.data.helpers import split_train_test
    #
    # train, test = split_train_test(
    #     CONFIG.INDEX_FILE,
    #     train_percentage=0.8,
    #     min_number_labels=100,
    #     allow_no_flow_label=False,
    #     limit_data=100000,
    # )
    #
    # # Preprocess the training data
    # preprocess_stan(train, "../data/stan/train")
    #
    dataset = StanDataset("../data/stan/train/metadata.csv", combined_file="../data/stan/train/combined.csv", window_size=3)
    #
    # print("Dataset length:", len(dataset))
    # print("Metadata:", dataset.get_metadata())
    #
    # # Print first 5 samples
    # for i in range(5):
    #     x, y = dataset[i]
    #     print(f"Sample {i}:")
    #     print("X:", x)
    #     print("Y:", y)
    #     print()

    # # Plot histograms for continuous attributes
    plot_continuous_histograms(dataset, bins=25)
