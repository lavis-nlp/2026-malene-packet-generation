import os
import pickle
from typing import List, Optional

import numpy as np
import pandas as pd
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.sampling import BayesianModelSampling
from torch.utils.data import Dataset
from tqdm import tqdm

from flowgeneration.generation.bayesian_network.helpers import (
    ensure_all_nodes_exist,
    find_model_structure,
    get_datasets,
    print_model_structure,
)
from flowgeneration.generation.bayesian_network.new_processor import (
    GenericEncoderDecoder,
)
import flowgeneration.generation.bayesian_network.config as CONFIG

import logging

logging.getLogger("pgmpy").setLevel(logging.ERROR)


class BayesianNetworkFlow:
    def __init__(
        self,
        continuous_cols: List[str],
        discrete_cols: List[str],
        label_col: str,
        num_bins: int = 10,
    ):
        self.continuous_cols = list(continuous_cols)
        self.discrete_cols = list(discrete_cols) + ["is_last_package"]
        self.label_col = label_col
        self.num_bins = num_bins

        # canonical names used inside the model
        self.prev_prefix = "prev__"
        self.next_prefix = "next__"

        # Model Attributes
        self.input_cols = [
            self.prev_prefix + col
            for col in (self.continuous_cols + self.discrete_cols)
        ]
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

    def _build_encoder_train_df(self, dataset: Dataset) -> pd.DataFrame:
        flow_dfs_processed = []

        for flow_df in tqdm(dataset, desc="Building encoder training DataFrame"):
            # if len(flow_dfs_processed) == 0:
            #     print(flow_df)

            flow_length = len(flow_df)
            if flow_length < 2:
                continue

            # Add package_count and is_last_package
            flow_df = flow_df.copy()

            flow_df["package_count"] = np.arange(flow_length)
            flow_df["is_last_package"] = 0
            flow_df.loc[flow_length - 1, "is_last_package"] = 1

            # Drop all irrelevant columns (keep only those needed for encoding)
            relevant_cols = self.continuous_cols + self.discrete_cols
            flow_df = flow_df[relevant_cols]

            # if len(flow_dfs_processed) == 0:
            #     print(flow_df)

            flow_dfs_processed.append(flow_df)

        if not flow_dfs_processed:
            return pd.DataFrame()

        combined_df = pd.concat(flow_dfs_processed, ignore_index=True)
        return combined_df

    def _build_model_train_df(self, dataset: Dataset) -> pd.DataFrame:
        flow_dfs_processed = []

        for flow_df in tqdm(dataset, desc="Building model training DataFrame"):
            # if len(flow_dfs_processed) == 0:
            #     print(flow_df)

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

            # Build prev__* and next__* columns
            for col in self.continuous_cols + self.discrete_cols:
                if col in ["package_count", self.label_col]:  # Skip these
                    continue

                flow_df[f"{self.next_prefix}{col}"] = flow_df[col]
                flow_df[f"{self.prev_prefix}{col}"] = flow_df[col].shift(1)

            # Drop the first row (no prev)
            flow_df = flow_df[1:]

            # Keep only input and output columns
            model_cols = self.input_cols + self.output_cols
            flow_df = flow_df[model_cols]

            # if len(flow_dfs_processed) == 0:
            #     print(flow_df)

            flow_dfs_processed.append(flow_df)

        if not flow_dfs_processed:
            return pd.DataFrame()

        combined_df = pd.concat(flow_dfs_processed, ignore_index=True)
        return combined_df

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
            black_list = [
                (output, input)
                for input in self.input_cols
                for output in self.output_cols
            ]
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
        self.model = ensure_all_nodes_exist(self.model, train_df)

        print("Learned model structure")
        print_model_structure(self.model)

        # Fit parameters using Maximum Likelihood Estimation
        self.model.fit(train_df, estimator=MaximumLikelihoodEstimator)

        # Initialize sampler
        self.sampler = BayesianModelSampling(self.model)

    def generate_flow(
        self,
        seed_df: pd.DataFrame,
        max_flow_length: Optional[int] = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        if self.model is None or self.encoder is None or self.sampler is None:
            raise RuntimeError("Model not trained. Call train_network(...) first.")

        # 1. Encode seed_df
        #  a. Add package_count and is_last_package and remove irrelevant columns
        flow_length = len(seed_df)

        seed_df = seed_df.copy()
        seed_df["package_count"] = np.arange(flow_length)
        seed_df["is_last_package"] = 0
        relevant_cols = self.continuous_cols + self.discrete_cols
        seed_df = seed_df[relevant_cols]
        #  b. Encode
        generated_df = self.encoder.encode(
            seed_df
        )  # TODO: Check if unkown values are handled
        label = generated_df[self.label_col].iloc[0]

        # 2. Loop:
        package_count = flow_length
        is_last_package = False
        while not is_last_package and (
            max_flow_length is None or package_count < max_flow_length
        ):
            #  a. Create partiale input from last row
            last_row = generated_df.iloc[-1]
            partial_input = {}
            for col in self.input_cols:
                if col.startswith(self.prev_prefix):
                    orig_col = col.removeprefix(self.prev_prefix)
                    partial_input[col] = last_row[orig_col]
                elif col == self.label_col:
                    partial_input[col] = label
                elif col == "package_count":
                    partial_input[col] = self.encoder.encode_item(
                        package_count, "package_count"
                    )
                else:
                    raise ValueError(f"Unexpected input column: {col}")
            partial_input_df = pd.DataFrame([partial_input])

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
    def load_model(path: str) -> "BayesianNetworkFlow":
        with open(path, "rb") as f:
            return pickle.load(f)

