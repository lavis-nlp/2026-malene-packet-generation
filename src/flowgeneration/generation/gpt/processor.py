import traceback
from typing import List, Optional, Tuple
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd
import torch
from torch.utils import data
from tqdm import tqdm
from torch.nn.utils.rnn import pad_sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


class TabularFeatureProcessor:
    def __init__(
        self,
        cat_cols,
        cont_cols,
        random_start_token=True,
        bin_continuous=False,
        n_bins=10,
    ):
        self.original_cat_cols = cat_cols
        self.original_cont_cols = cont_cols
        self.random_start_token = random_start_token
        self.bin_continuous = bin_continuous
        self.n_bins = n_bins

        self.cat_cols = list(cat_cols)
        if bin_continuous:
            self.cat_cols += cont_cols
            self.cont_cols = []
            self.bin_edges = {}
        else:
            self.cont_cols = cont_cols

        self.cat_cols += ["start_token", "end_token"]  # Add start and end token columns

        # Create one encoder per categorical column (including binned cont cols)
        self.cat_encoders = {
            col: OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            for col in self.cat_cols
        }

        # Create scaler for continuous if not binning
        if not bin_continuous:
            self.cont_scalers = {col: StandardScaler() for col in self.cont_cols}

        self.cat_dims = {}
        self.total_dim = None
        self.cat_pos = {}
        self.cont_pos = {}

    def fit(self, dfs):
        combined_df = pd.concat(dfs, axis=0)

        if "tcp_flags" in self.cat_cols:
            combined_df["tcp_flags"] = combined_df["tcp_flags"].astype("string").fillna("-0x0001")

        combined_df = combined_df.dropna()

        # Prepare data for categorical columns (bin continuous if needed)
        cat_df = combined_df[self.original_cat_cols].copy()

        if self.bin_continuous:
            for col in self.original_cont_cols:
                binned_series, bin_edges = pd.qcut(
                    combined_df[col], q=self.n_bins, duplicates="drop", retbins=True
                )
                self.bin_edges[col] = bin_edges
                cat_df[col] = binned_series

        # Fit all categorical encoders (including binned cont columns)
        for col in self.cat_cols:
            if col in ["start_token", "end_token"]:
                # Create dummy columns for start and end tokens (0 and 1, to fit encoder)
                cat_df[col] = 0
                cat_df.loc[0, col] = 1
            self.cat_encoders[col].fit(cat_df[[col]])
            self.cat_dims[col] = (
                self.cat_encoders[col].transform(cat_df[[col]].iloc[[0]]).shape[1]
            )

        # Fit scalers if not binning continuous
        if not self.bin_continuous:
            for col in self.cont_cols:
                self.cont_scalers[col].fit(combined_df[[col]])

        # Calculate total dimension by transforming one example
        dummy_row = self.transform(combined_df.iloc[[0]])
        self.total_dim = dummy_row.shape[1]

        # Store positions of each column in the final vector
        pos = 0
        for col in self.cat_cols:
            end_pos = pos + self.cat_dims[col]
            self.cat_pos[col] = (pos, end_pos)
            pos = end_pos

        for col in self.cont_cols:
            self.cont_pos[col] = pos
            pos += 1

    def transform(self, df):
        df = df.copy()
        if "tcp_flags" in self.cat_cols:
            df["tcp_flags"] = df["tcp_flags"].astype("string").fillna("-0x0001")

        if self.bin_continuous:
            # If binning, we need to transform the continuous columns into categorical
            for col in self.original_cont_cols:
                col_data = df[col].clip(
                    lower=self.bin_edges[col][0], upper=self.bin_edges[col][-1]
                )
                if col_data.isnull().any():
                    print(
                        f"Warning: Column '{col}' has NaN values. Count: {col_data.isnull().sum()}. Filling with 0."
                    )
                    col_data = col_data.fillna(
                        0
                    )
                binned_series = pd.cut(
                    col_data, bins=self.bin_edges[col], include_lowest=True, right=True
                )

                # Check if binned series has NaN values and count them
                if binned_series.isnull().any():
                    print(
                        f"Warning: Column '{col}' has NaN values after binning. Filling with 'NaN' category."
                    )
                    exit(1)

                df[col] = binned_series

        cat_parts = []
        for col in self.cat_cols:
            if col in ["start_token", "end_token"]:
                # Create dummy columns for start and end tokens
                enc = self.cat_encoders[col].transform(
                    pd.DataFrame({col: ([0] * len(df))})
                )
            else:
                try:
                    enc = self.cat_encoders[col].transform(df[[col]])  # shape (N, dim)
                except Exception as e:
                    print(e)
                    print(df)
                    print("Column:", col)
                    print(df[[col]].head())
                    print(df[[col]].dtypes)
                    raise e
            cat_parts.append(enc)

        cont_parts = []
        if not self.bin_continuous:
            for col in self.cont_cols:
                scaled = self.cont_scalers[col].transform(df[[col]])  # shape (N, 1)
                cont_parts.append(scaled)

        all_parts = cat_parts + cont_parts
        result = np.concatenate(all_parts, axis=1)

        # Add fixed zero flags for start/end token indicators
        return result

    def inverse_transform(self, encoded_array):
        # Remove start/end flags
        base_array = encoded_array[:, :-2]

        col_data = []
        i = 0

        for col in self.cat_cols:
            dim = self.cat_dims[col]
            if col not in ["start_token", "end_token"]:
                cat_slice = base_array[:, i : i + dim]
                decoded = self.cat_encoders[col].inverse_transform(cat_slice)
                col_data.append(pd.DataFrame(decoded, columns=[col]))
            i += dim

        for col in self.cont_cols:
            cont_slice = base_array[:, i : i + 1]
            original = self.cont_scalers[col].inverse_transform(cont_slice)
            col_data.append(pd.DataFrame(original, columns=[col]))
            i += 1

        result = pd.concat(col_data, axis=1)

        if self.bin_continuous:
            # Sample the binned continuous columns back to original values
            for col in self.original_cont_cols:
                result[col] = result[col].apply(sample_from_interval)

        return result

    def get_start_token(self, n=1):
        if self.random_start_token:
            tokens = np.random.randn(n, 1, self.total_dim).astype(np.float32)
        else:
            tokens = np.zeros((n, 1, self.total_dim), dtype=np.float32)

        # Use the encoder to get one-hot for the "start_token" column
        start_value = pd.DataFrame(np.array([[1]] * n), columns=["start_token"])
        one_hot_start = self.cat_encoders["start_token"].transform(start_value)
        # Insert the one-hot start token at the correct position in the full vector
        start_pos, end_pos = self.cat_pos["start_token"]

        tokens[:, :,start_pos:end_pos] = one_hot_start[:, np.newaxis, :]

        return torch.from_numpy(tokens)

    def get_end_token(self, n=1):
        tokens = np.zeros((n, 1, self.total_dim), dtype=np.float32)
        end_value = pd.DataFrame(np.array([1] * n), columns=["end_token"])
        one_hot_end = self.cat_encoders["end_token"].transform(end_value)
        start_pos, end_pos = self.cat_pos["end_token"]
        tokens[:, :, start_pos:end_pos] = one_hot_end[:, np.newaxis, :]
        return torch.from_numpy(tokens)

    def is_end_token(self, tensor):
        # Ensure tensor is 2D
        tensor = tensor.squeeze()
        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)  # (1, dim)

        # Get the position of the end_token field in the overall token
        start_pos, end_pos = self.cat_pos["end_token"]

        # Get the one-hot encoding for end_token value = 1
        end_value = pd.DataFrame([1] * tensor.size(0), columns=["end_token"])
        one_hot_end = self.cat_encoders["end_token"].transform(end_value)
        one_hot_end = torch.from_numpy(one_hot_end).to(tensor.dtype).to(tensor.device)

        # Extract the relevant slice from the input tensor
        tensor_slice = tensor[:, start_pos:end_pos]

        # Compare the slice to the expected one-hot encoding
        return torch.all(tensor_slice == one_hot_end, dim=1)


def sample_from_interval(interval):
    return np.random.uniform(interval.left, interval.right)
    # TODO: Currently includes closed intervals. If necessary:
    #   - Change sampling
    #   - Change binning to use open intervals (e.g. lowest time_diff starts at -0.0001, because of qcut)


class MultiDataFrameDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        list_of_dfs: List[pd.DataFrame],
        transformer,
        preprocess=True,
        max_length: int = 256,
        samples=None, # Only need when created with select_indices
    ):
        assert (
            max_length > 2
        ), "max_length must be greater than 2 to accommodate start and end tokens."

        self.preprocess = preprocess
        self.transformer = transformer
        self.max_length = max_length

        self.samples = None
        if preprocess:
            if samples is None:
                self.samples = []
                for df in tqdm(list_of_dfs, desc="Processing data"):
                    try:
                        sample = self._transform_to_tensor(df)
                        self.samples.append(sample)
                    except Exception as e:
                        print("Error while processing dataframe:")
                        traceback.print_exc()
                        continue
            else:
                self.samples = samples
        self.list_of_dfs = list_of_dfs

        self.len = len(self.samples) if preprocess else len(self.list_of_dfs)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        if self.preprocess:
            sample = self.samples[idx]
        else:
            df = self.list_of_dfs[idx]
            sample = self._transform_to_tensor(df)

        if sample.shape[0] > self.max_length - 2:
            sample = sample[: self.max_length - 2]  # Truncate to max_length
        return sample

    def _transform_to_tensor(self, df):
        transformed = self.transformer.transform(df)
        return torch.tensor(transformed, dtype=torch.float32)

    def get_all_unprocessed(self):
        return self.list_of_dfs

    def select_indices(self, indices):
        # Used to split dataset
        return MultiDataFrameDataset(
            list_of_dfs=[self.list_of_dfs[i] for i in indices],
            samples=None if self.samples is None else [self.samples[i] for i in indices],
            transformer=self.transformer,
            preprocess=self.preprocess,
            max_length=self.max_length,
        )
        
def split_dataset(dataset: MultiDataFrameDataset, train_size: int | float, seed=None):
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed) if seed else None)

    if isinstance(train_size, float):
        train_count = int(len(dataset) * train_size)
    else:
        train_count = train_size

    train_idx = indices[:train_count]
    val_idx = indices[train_count:]

    # Use indexing to create new dataset objects of the same class
    train_split = dataset.select_indices(train_idx)
    val_split = dataset.select_indices(val_idx)

    return train_split, val_split



def pre_load_index_file(
    index_file: str,
    columns: Optional[List[str]] = None,
    loading_bar: bool = True,
    limit_data: Optional[int] = None,
) -> List[pd.DataFrame]:
    dfs = []
    index_df = pd.read_csv(index_file)
    files_paths = index_df["file_path"].tolist()
    if limit_data is not None:
        files_paths = files_paths[:limit_data]
    if loading_bar:
        files_paths = tqdm(files_paths, desc="Loading files")
    for df_path in files_paths:
        df = pd.read_csv(df_path)
        if columns is not None:
            df = df[columns]
        dfs.append(df)

    return dfs


def load_processor_and_dataset(
    index_file: str,
    cat_cols: List[str],
    cont_cols: List[str],
    preload=True,
    bin_cont_values=False,
    random_start_token=False,
    limit_data: Optional[int] = None,
    max_flow_length: int = 256,
) -> Tuple[TabularFeatureProcessor, MultiDataFrameDataset]:
    """
    Load a TabularFeatureProcessor and a dataset from an index file.

    Args:
        index_file (str): Path to the index file.
        cat_cols (List[str]): List of categorical column names.
        cont_cols (List[str]): List of continuous column names.

    Returns:
        Tuple[TabularFeatureProcessor, MultiDataFrameDataset]: Fitted processor and dataset.
    """
    columns = cat_cols + cont_cols
    dfs = pre_load_index_file(index_file, columns=columns, limit_data=limit_data)
    print(dfs[0].head())  # Show first DataFrame for debugging
    processor = TabularFeatureProcessor(
        cat_cols,
        cont_cols,
        random_start_token=random_start_token,
        bin_continuous=bin_cont_values,
    )

    print("Fitting processor...")
    processor.fit(dfs)
    print(f"Processor cat dimensions: {processor.cat_dims}")
    print(f"Processor cat pos: {processor.cat_pos}")
    print(f"Processor cont dimensions: {processor.cont_pos}")
    print(f"Processor total dimension: {processor.total_dim}")
    print("Processor fitted successfully.")
    dataset = MultiDataFrameDataset(
        dfs, processor, preprocess=preload, max_length=max_flow_length
    )
    return processor, dataset


def make_collate_fn(processor, pad_value=0.0):
    # start_token = processor.get_start_token()  # (1, D)
    # end_token = processor.get_end_token()      # (1, D)

    def collate_fn(batch):
        batch_size = len(batch)
        start_tokens = processor.get_start_token(n=batch_size)  # (B, 1, D)
        end_tokens = processor.get_end_token(n=batch_size)  # (B, 1, D)
        # print(f"Start tokens shape: {start_tokens.shape}, End tokens shape: {end_tokens.shape}")

        sequences = []
        lengths = []

        for i, seq in enumerate(batch):
            start = start_tokens[i]
            end = end_tokens[i]
            full_seq = torch.cat([start, seq, end], dim=0)  # (L+2, D)
            sequences.append(full_seq)
            lengths.append(full_seq.size(0))

        # Pad to the longest sequence
        padded = pad_sequence(
            sequences, batch_first=True, padding_value=0.0
        )  # (B, T, D)

        # Attention mask: 1 for real tokens, 0 for pad
        attention_mask = torch.zeros(padded.shape[:2], dtype=torch.long)  # (B, T)
        for i, length in enumerate(lengths):
            attention_mask[i, :length] = 1

        return padded, attention_mask

    return collate_fn


def test_dataset():
    cat_cols = ["is_client", "flow_label", "tcp_flags", "is_tcp"]
    cont_cols = ["package_length", "time_diff"]
    index_file = "/data/hiwi/hschw001/data/features_extracted/cic-ids-2017-flows_index/metadata.csv"
    processor, dataset = load_processor_and_dataset(
        index_file,
        cat_cols,
        cont_cols,
        bin_cont_values=True,
        random_start_token=False,
        limit_data=1000,
        preload=False,
    )
    print(f"Processor total dimension: {processor.total_dim}")

    print(f"Start token:\n{processor.get_start_token(1)}")
    print(f"End token:\n{processor.get_end_token(1)}")

    for i in range(len(dataset)):
        sample = dataset[i][:10]
        print(f"Sample {i} data:\n{pd.DataFrame(sample)}")
        reconstructed_df = processor.inverse_transform(sample.numpy())
        print(f"Reconstructed DataFrame {i}:\n{reconstructed_df.head()}")
        input()


def test_dataloader():
    cat_cols = ["is_client", "flow_label", "tcp_flags", "is_tcp"]
    cont_cols = ["package_length", "time_diff"]
    index_file = "../data/stan/train/metadata.csv"
    processor, dataset = load_processor_and_dataset(
        index_file,
        cat_cols,
        cont_cols,
        limit_data=1000,
        preload=False,
        random_start_token=False,
        bin_cont_values=True,
        max_flow_length=256,
    )

    collate_fn = make_collate_fn(processor)
    dataloader = data.DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    for batch in dataloader:
        padded_tensor, attention_mask = batch
        print(f"Padded tensor shape: {padded_tensor.shape}")
        print(f"Attention mask shape: {attention_mask.shape}")
        print(f"First sequence:\n{padded_tensor[0]}")
        input()


if __name__ == "__main__":
    # test_dataset()
    test_dataloader()
