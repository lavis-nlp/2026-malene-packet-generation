import os
import pickle
from typing import List, Optional
import traceback

import numpy as np
import pandas as pd
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.sampling import BayesianModelSampling
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm
from pympler import asizeof

from flowgeneration.core.load_index_file import load_index_file
from flowgeneration.data.bayesian_network_dataloader import BayesDatasetNew
from flowgeneration.data.converters import df_to_pcap
from flowgeneration.generation.bayesian_network.helpers import (
    ensure_all_nodes_exist,
    find_model_structure,
    print_model_structure,
)
from flowgeneration.generation.bayesian_network.new_processor import (
    GenericEncoderDecoder,
)

import logging

logging.getLogger("pgmpy").setLevel(logging.ERROR)


class BayesianNetworkFlowMT:
    def __init__(
        self,
        continuous_cols: List[str],
        discrete_cols: List[str],
        label_col: str,
        time_steps: int,
        num_bins: int = 10,
    ):
        assert time_steps >= 1, "time_steps must be at least 1"
        assert num_bins > 0, "num_bins must be positive"

        self.continuous_cols = list(continuous_cols)
        self.discrete_cols = list(discrete_cols) + ["is_last_package"]
        self.label_col = label_col
        self.num_bins = num_bins
        self.timesteps = time_steps

        # canonical names used inside the model
        self.prev_prefix = "prev__"
        self.next_prefix = "next__"

        # Model Attributes
        self.input_cols = []
        for t in range(1, time_steps + 1):
             self.input_cols.extend([
                self._get_prev_timestep_col(t, col)
                for col in (self.continuous_cols + self.discrete_cols)
            ])
        self.input_cols.extend(["package_count", self.label_col])
        self.output_cols = [
            self.next_prefix + col
            for col in (self.continuous_cols + self.discrete_cols)
        ]

        # Add here, so there will be no next or prev for them
        self.continuous_cols.append("package_count")
        self.discrete_cols.append(self.label_col)

        # internal objects set during training
        self.encoder: Optional[GenericEncoderDecoder] = None
        self.model: Optional[BayesianNetwork] = None
        self.sampler: Optional[BayesianModelSampling] = None

        print("Continuous cols:", self.continuous_cols)
        print("Discrete cols:", self.discrete_cols)
        print("Input cols:", self.input_cols)
        print("Output cols:", self.output_cols)

    def _get_prev_timestep_col(self, t: int, col: str) -> str:
        return f"{self.prev_prefix}{t}__{col}"

    def _build_encoder_train_df(self, dataset: Dataset) -> pd.DataFrame:
        flow_dfs_processed = []

        for flow_df in tqdm(dataset, desc="Building encoder training DataFrame"):
            flow_length = len(flow_df)
            if flow_length < 2:
                continue

            # Add package_count and is_last_package
            flow_df = flow_df.copy()

            flow_df["package_count"] = np.arange(flow_length)
            flow_df["is_last_package"] = 0
            flow_df.loc[flow_length - 1, "is_last_package"] = 1

            # Drop all irrelevant columns (keep only those needed for encoding)
            relevant_cols = (
                self.continuous_cols
                + self.discrete_cols
            )
            flow_df = flow_df[relevant_cols]

            flow_dfs_processed.append(flow_df)

        if not flow_dfs_processed:
            return pd.DataFrame()

        combined_df = pd.concat(flow_dfs_processed, ignore_index=True)
        return combined_df

    def _build_model_train_df(self, dataset: Dataset) -> pd.DataFrame:
        flow_dfs_processed = []

        for flow_df in tqdm(dataset, desc="Building model training DataFrame"):
            flow_length = len(flow_df)
            if flow_length < 2:
                continue

            # Add package_count and is_last_package
            flow_df = flow_df.copy()

            flow_df["package_count"] = np.arange(flow_length)
            flow_df["is_last_package"] = 0
            flow_df.loc[flow_length - 1, "is_last_package"] = 1

            # Drop all irrelevant columns (keep only those needed for encoding)
            flow_df = self.encoder.encode(flow_df)

            flow_df = self._build_model_df(flow_df)

            flow_dfs_processed.append(flow_df)

        if not flow_dfs_processed:
            return pd.DataFrame()

        combined_df = pd.concat(flow_dfs_processed, ignore_index=True)
        return combined_df

    def _build_model_df(self, flow_df: pd.DataFrame) -> pd.DataFrame:
        # Needs to be encoded
        for col in self.continuous_cols + self.discrete_cols:
            if col in ["package_count", self.label_col]:  # Skip these
                continue

            flow_df[f"{self.next_prefix}{col}"] = flow_df[col]

            for t in range(1, self.timesteps + 1):
                flow_df[f"{self.prev_prefix}{t}__{col}"] = flow_df[col].shift(t)

            flow_df[f"{self.prev_prefix}{col}"] = flow_df[col].shift(1)

        # Keep only input and output columns
        model_cols = self.input_cols + self.output_cols
        flow_df = flow_df[model_cols]
        return flow_df



    def train(self, dataset: Dataset, find_structure: bool = True):
        train_df = self._build_encoder_train_df(dataset)

        if train_df.empty:
            raise ValueError("Training dataset is empty after processing.")
        print("Created encoder training DataFrame")

        # Initialize encoder/decoder
        self.encoder = GenericEncoderDecoder(
            train_df,
            continuous_cols=self.continuous_cols,
            discrete_cols=self.discrete_cols,
            num_bins=self.num_bins,
            allow_nan=True,
        )
        print("Initialized encoder/decoder")

        # Build model training DataFrame (encoded)
        model_train_df = self._build_model_train_df(dataset)
        if model_train_df.empty:
            raise ValueError("Model training dataset is empty after processing.")
        print("Created model training DataFrame")

        # Train Bayesian Network
        self._train_network(model_train_df, find_structure=find_structure)

    def _train_network(self, train_df: pd.DataFrame, find_structure: bool):
        if self.encoder is None:
            raise RuntimeError("Encoder not initialized. Call train(...) first.")

        # Determine model structure
        if find_structure:
            black_list = self._create_blacklist()
            self.model = find_model_structure(
                train_df,
                black_list=black_list,
            )
        else:
            # Use a fully connected bipartite graph from inputs to outputs
            model_edges = []
            for inp in self.input_cols:
                for out in self.output_cols:
                    model_edges.append((inp, out))
            self.model = BayesianNetwork(model_edges)


        # Ensure all nodes exist
        self.model = ensure_all_nodes_exist(
            self.model, train_df
        )

        print("Learned model structure")
        print_model_structure(self.model)

        # Fit parameters using Maximum Likelihood Estimation
        self.model.fit(train_df, estimator=MaximumLikelihoodEstimator)

        # Initialize sampler
        self.sampler = BayesianModelSampling(self.model)

    def _create_blacklist(self) -> List[tuple]:
        black_list = []
        for input_col in self.input_cols:
            for output_col in self.output_cols:
                black_list.append((output_col, input_col))

        for input_col in self.input_cols:
            for other_input_col in self.input_cols:
                if input_col != other_input_col:
                    black_list.append((other_input_col, input_col))
        return black_list

    def generate_flow(
        self, seed_df: pd.DataFrame, max_flow_length: Optional[int] = None, verbose: bool = False
    ) -> pd.DataFrame:
        if self.model is None or self.encoder is None or self.sampler is None:
            raise RuntimeError("Model not trained. Call train_network(...) first.")

        def get_partial_input(generated_df: pd.DataFrame, package_count: int, label) -> pd.DataFrame:
            model_df = self._build_model_df(generated_df)
            last_row = model_df.iloc[-1]

            partial_input = {}
            partial_input[self.label_col] = label
            partial_input["package_count"] = self.encoder.encode_item(package_count, "package_count")
            for col in self.input_cols:
                if col == "package_count" or col == self.label_col:
                    continue
                partial_input[col] = last_row[col]
            
            return pd.DataFrame([partial_input])

        # 1. Encode seed_df
        #  a. Add package_count and is_last_package and remove irrelevant columns
        flow_length = len(seed_df)

        seed_df = seed_df.copy()
        seed_df["package_count"] = np.arange(flow_length)
        seed_df["is_last_package"] = 0
        relevant_cols = (
            self.continuous_cols
            + self.discrete_cols
        )
        seed_df = seed_df[relevant_cols]
        #  b. Encode
        # Before encoding, pad seed_df if needed
        if flow_length < self.timesteps:
            missing_row = {col: None for col in relevant_cols}
            seed_df = pd.concat(
                [pd.DataFrame([missing_row] * (self.timesteps - flow_length)), seed_df],
                ignore_index=True,
            )

        generated_df = self.encoder.encode(seed_df) # TODO: Check if unkown values are handled
        label = generated_df[self.label_col].iloc[0]


        # 2. Loop:
        package_count = flow_length
        is_last_package = False
        while not is_last_package and (max_flow_length is None or package_count < max_flow_length):
            #  a. Create partiale input from last row
            partial_input_df = get_partial_input(generated_df, package_count, label)

            if verbose:
                print(f"Partial input for sampling (package_count={package_count}):")
                print(partial_input_df)

            #  b. Sample next package
            sampled_df = self.sampler.forward_sample(
                size=1,
                show_progress=False,
                partial_samples=partial_input_df,
            )
            next_package = sampled_df.iloc[0]

            if verbose:
                print(f"Sampled next package (package_count={package_count}):")
                print(sampled_df)

            #  c. Append next package to flow
            next_package_row = {}
            for col in self.continuous_cols + self.discrete_cols:
                if col == "package_count":
                    value = self.encoder.encode_item(package_count, "package_count")
                elif col == self.label_col:
                    value = label
                else:
                    value = next_package[self.next_prefix + col]
                next_package_row[col] = value

            generated_df = pd.concat(
                [generated_df, pd.DataFrame([next_package_row])],
                ignore_index=True,
            )

            #  d. Update variables
            is_last_package = next_package[self.next_prefix + "is_last_package"] == 1
            package_count += 1
            
        # 3. Decode generated flow and remove helper columns
        # print("Generated encoded flow:")
        # print(generated_df)
        generated_df = self.encoder.decode(generated_df)
        generated_df = generated_df.drop(columns=["package_count", "is_last_package"])
        
        return generated_df

    def save_model(self, path: str):
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_model(path: str) -> "BayesianNetworkFlowMT":
        with open(path, "rb") as f:
            return pickle.load(f)

def get_datasets(index_file: str, limit_data: Optional[int] = None):
    index_df = load_index_file(index_file, flow_idxs_to_list=True, handle_missing_flow_idxs="remove", filter_protocols="tcp", filter_invalid_ip_addresses=True)
    index_df = index_df[index_df["vpn"] == False]  # Remove VPN flows

    file_paths = index_df["file_path"].tolist()
    labels = index_df["label_idxs"].tolist()

    # TODO: Only temp: adjust file paths
    # file_paths = ["cleaned_features/cic-ids-2017-tcp-only-tshark/" + fp.removeprefix("cleaned_features/cic-ids-2017/") for fp in file_paths]
    print(file_paths[:5])

    labels = [label[0] for label in labels] # Use only one label
    file_paths_train, file_paths_val, labels_train, labels_val = train_test_split(
        file_paths, labels, test_size=0.2, random_state=42, shuffle=True
    )

    if limit_data is not None:
        file_paths_train = file_paths_train[:limit_data]
        labels_train = labels_train[:limit_data]

    dataset_train = BayesDatasetNew(file_paths_train, labels_train)
    dataset_val = BayesDatasetNew(file_paths_val, labels_val)

    return dataset_train, dataset_val

def postprocess(df: pd.DataFrame) -> pd.DataFrame:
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
    remove = ["time_diff", "frame.time_epoch"]
    for col in remove:
        if col in df.columns:
            df = df.drop(columns=[col])

    return df

def generate_flows(model: BayesianNetworkFlowMT, dataset_val: BayesDatasetNew, result_dir: str):
    result_dir_generated = os.path.join(result_dir, "generated_flows")
    result_dir_real = os.path.join(result_dir, "real_flows")
    os.makedirs(result_dir_generated, exist_ok=True)
    os.makedirs(result_dir_real, exist_ok=True)

    metadata_generated = []
    metadata_real = []

    for i in tqdm(range(len(dataset_val)), desc="Generating flows from validation set", total=len(dataset_val)):
        val_flow = dataset_val[i]
        if len(val_flow) <= 1: # cannot generate flow from single-package flows
            generated_flow = val_flow.copy()
        else:
            try:
                seed_df = val_flow.iloc[:1]
                generated_flow = model.generate_flow(seed_df, max_flow_length=100)
            except Exception as e:
                print("Error during flow generation:", e)
                continue

        # Save generated flow and real flow as csvs
        generated_flow = postprocess(generated_flow)
        generated_flow_path = os.path.join(result_dir_generated, f"{i}.csv")
        generated_flow.to_csv(generated_flow_path, index=False)

        val_flow = postprocess(val_flow)
        val_flow_path = os.path.join(result_dir_real, f"{i}.csv")
        val_flow.to_csv(val_flow_path, index=False)

        # Save generated flow and real flow as pcaps
        # 1. Get ips, ports and mac addresses from val_flow
        val_flow_unprocessed_path = dataset_val.csv_files[i]
        val_flow_unprocessed = pd.read_csv(val_flow_unprocessed_path)

        if "is_client" in val_flow.columns:
            first_package_is_client = val_flow["is_client"].iloc[0] == 1
        else:
            first_package_is_client = True
        
        src_ip = val_flow_unprocessed["ip.src"].iloc[0]
        dst_ip = val_flow_unprocessed["ip.dst"].iloc[0]
        src_mac = val_flow_unprocessed["eth.src"].iloc[0]
        dst_mac = val_flow_unprocessed["eth.dst"].iloc[0]
        src_port = val_flow_unprocessed["tcp.srcport"].iloc[0]
        dst_port = val_flow_unprocessed["tcp.dstport"].iloc[0]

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
        )

        pcap_path_real = os.path.join(result_dir_real, f"{i}.pcap")
        df_to_pcap(
            val_flow,
            output_file=pcap_path_real,
            client_ip=src_ip,
            server_ip=dst_ip,
            client_mac=src_mac,
            server_mac=dst_mac,
            client_port=src_port,
            server_port=dst_port,
        )

        # Add information to metadata
        flow_label = dataset_val.labels[i]
        original_flow_path = dataset_val.csv_files[i]

        metadata_entry_generated = {
            "csv_file": generated_flow_path,
            "pcap_file": pcap_path_generated,
            "flow_label": flow_label,
            "original_flow_file": original_flow_path,
        }
        metadata_generated.append(metadata_entry_generated)

        metadata_entry_real = {
            "csv_file": val_flow_path,
            "pcap_file": pcap_path_real,
            "flow_label": flow_label,
            "original_flow_file": original_flow_path,
        }
        metadata_real.append(metadata_entry_real)

    # Save metadata
    metadata_generated_df = pd.DataFrame(metadata_generated)
    metadata_generated_df.to_csv(
        os.path.join(result_dir_generated, "metadata.csv"),
        index=False,
    )
    metadata_real_df = pd.DataFrame(metadata_real)
    metadata_real_df.to_csv(
        os.path.join(result_dir_real, "metadata.csv"),
        index=False,
    )

def get_original_file_path(dataset: BayesDatasetNew):
    entries = []
    for i in tqdm(range(len(dataset)), desc="Getting original file paths", total=len(dataset)):
        val_flow_path = dataset.csv_files[i]
        file_name = val_flow_path.split("/")[-1]
        name = ".".join(file_name.split(".")[:-1])
        n = val_flow_path.split(".")[1]
        n = int(n)

        original_file_name = f"/data/hiwi/hschw001/data/cic-ids-2017-flows/cic-ids-2017-merged/{(n//10000):06d}/{name}.pcap"

        entry = {
            "original_file_path": original_file_name,
            "val_flow_path": val_flow_path,
            "flow_index": i,
            "new_file_path": f"{i}.pcap",
        }
        entries.append(entry)
        # print(entry)

    pd.DataFrame(entries).to_csv("bayesian_network_flow_results_payload/original_file_paths.csv", index=False)

if __name__ == "__main__":
    model_name = "bayesian_network_flow_mt_model_payload_tshark_cic-ids-2017.pkl"

    dataset_train, dataset_val = get_datasets(
        index_file="/data/hiwi/hschw001/index_files/cic-ids-2017-flows_index.csv",
        # index_file="cleaned_features/iscx-vpn-2016/index_file.csv",
        limit_data=5000,
    )

    continuous_cols = [
        "payload_length",
        # "package_length",
        "time_diff",
    ]

    discrete_cols = [
        "is_client",
        "tcp_flags",
    ]

    model = BayesianNetworkFlowMT(
        continuous_cols=continuous_cols,
        discrete_cols=discrete_cols,
        label_col="flow_label",
        time_steps=1,
        num_bins=10,
    )
    print("Model size before training (bytes):", asizeof.asizeof(model))


    model.train(
        dataset_train,
        find_structure=True,
    )
    print("Model size after training (bytes):", asizeof.asizeof(model))
    exit()
    # # #
    # # # # save model
    model.save_model(model_name)

    # Load model
    # model = BayesianNetworkFlow.load_model(model_name)
    #
    # generate_flows(
    #     model,
    #     dataset_val,
    #     result_dir="bayesian_network_flow_results_payload/tshark_iscx_vpn_2016/",
    # )

    # print(model.encoder.bin_edges["payload_length"])

    # Test generation
    for val_flow in dataset_val:
        print(val_flow)
        seed_df = val_flow.iloc[:1]
        try:
            generated_flow = model.generate_flow(seed_df, max_flow_length=100)
            generated_flow = postprocess(generated_flow)
        except Exception as e:
            print("Error during flow generation:", e)
            traceback.print_exc()
            input("Press Enter to continue...")
            continue
        print("Generated flow:")
        print(generated_flow)
        input("Press Enter to continue...")


    # for i in range(len(dataset_val)):
    #     val_flow_path = dataset_val.csv_files[i]
    #     print("Original flow:")
    #     print(val_flow_path)
    #     input("Press Enter to continue...")

    # get_original_file_path(dataset_val)
