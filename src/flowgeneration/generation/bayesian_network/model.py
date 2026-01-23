from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import os
import pickle
import re
import traceback
from typing import List, Literal, Optional

import pandas as pd
from pgmpy.estimators import (
    MaximumLikelihoodEstimator,
)
from pgmpy.models import BayesianNetwork
from pgmpy.sampling import BayesianModelSampling
from tqdm import tqdm

from flowgeneration.data.bayesian_network_dataloader import BayesDataset, preprocess_data_bayes
from flowgeneration.data.helpers import clear_directory
from flowgeneration.generation.bayesian_network.helpers import (
    ensure_all_nodes_exist,
    find_model_structure,
)
from flowgeneration.generation.bayesian_network.processor import (
    BayesianNetworkProcessor,
)
import flowgeneration.config.config as CONFIG

logging.getLogger("pgmpy").setLevel(logging.ERROR)

# 'is_client_0' - if package was sent (previous package)
# 'package_length_0'- package length (previous package)
# 'tcp_flags_0' - tcp flags (previous package)
# 'is_client_1' - if package was sent (current package)
# 'package_length_1' - package length (current package)
# 'tcp_flags_1' - tcp flags (current package)
# 'flow_label' - Flow label (eg. http, smtp)
# 'package_count' - number of previous package in flow
# 'is_last_package' - flag if this package is the last one

INITIAL_TIMESTAMP = 0.0


class BayesianNetworkFlow:
    # TODO: Autodetect protocol based on trainingsdata

    def __init__(
        self,
        protocol: Literal["all", "tcp", "udp"] = "all",
        train_first_package_model: bool = True,
    ):
        self.protocol = protocol
        self.train_first_package_model = train_first_package_model

        self.model: Optional[BayesianNetwork] = None
        self.model_first_package: Optional[BayesianNetwork] = None
        self.processor: Optional[BayesianNetworkProcessor] = None

        # Prepare Model Attributes based on used transportation protocol
        self.input_attributes_data = [
            "is_client_0",
            "package_length_0",
            "flow_label",
            "package_count",
            "time_diff_0",
        ]
        if self.protocol == "tcp" or self.protocol == "all":
            self.input_attributes_data.append("tcp_flags_0")
        if self.protocol == "all":
            self.input_attributes_data.append("is_tcp")

        self.output_attributes_data = [
            "is_client_1",
            "package_length_1",
            "is_last_package",
            "time_diff_1",
        ]
        if self.protocol == "tcp" or self.protocol == "all":
            self.output_attributes_data.append("tcp_flags_1")

        if train_first_package_model:
            # Prepare First Package Attributes based on used transportation protocol
            self.first_package_attributes = [
                "package_length",
                "is_last_package",
                "flow_label",
                "is_client",
                "time_of_day",
            ]
            if self.protocol == "tcp" or self.protocol == "all":
                self.first_package_attributes.append("tcp_flags")
            if self.protocol == "all":
                self.first_package_attributes.append("is_tcp")

    def train_network(self, dataset: BayesDataset, find_structure: bool = True):
        # Collect data and first packages
        data = []
        first_packages = []

        for item in tqdm(dataset, "Processing Data."):
            data_item, first_packages_item = item

            data.append(data_item)
            first_packages.append(first_packages_item)

        # Concatenate and clean
        data = pd.concat(data, ignore_index=True) if data else pd.DataFrame()
        data.dropna(inplace=True)

        first_packages = (
            pd.concat(first_packages, ignore_index=True)
            if first_packages
            else pd.DataFrame()
        )
        first_packages.dropna(inplace=True)

        # TODO: Filtering should be done outside
        # FIlter
        if self.protocol == "tcp":
            data = data[data["is_tcp"] == 1]
            first_packages = first_packages[first_packages["is_tcp"] == 1]
        elif self.protocol == "udp":
            data = data[data["is_tcp"] == 0]
            first_packages = first_packages[first_packages["is_tcp"] == 0]

        # Only include attributes that are in the model
        data = data[self.input_attributes_data + self.output_attributes_data]
        first_packages = first_packages[self.first_package_attributes]

        self.processor = BayesianNetworkProcessor(
            data, first_packages, protocol=self.protocol
        )
        data = self.processor.encode_data(data)
        first_packages = self.processor.encode_first_packages(first_packages)

        if CONFIG.VERBOSE:
            print("Loaded Data")

        self._train_data_model(data, find_structure=find_structure)
        self.sampler = BayesianModelSampling(self.model)

        if self.train_first_package_model:
            self._train_first_package_model(first_packages)
            self.sampler_fp = BayesianModelSampling(self.model_first_package)


    # TODO: Remove, should be handled outside
    def train_network_from_index_file(self, index_file):

        # data, first_packages, encoder_decoder_dict = load_data("/data/hiwi/hschw001/merged_file.csv", flow_limit=500)
        # data, first_packages = load_data(index_file, load_from_path="bayesian_network_data.pkl")
        data, first_packages = preprocess_data_bayes(index_file, flow_limit=1000)
        # data, first_packages, encoder_decoder_dict_data, encoder_decoder_dict_first_packages = load_data("/data/hiwi/hschw001/merged_file.csv", flow_limit=1000)
        self.train_network(data, first_packages)

    def _create_fully_conntected_network(self):
        # Combine every item from input_attributes with every item from output_attributes
        edges = [
            (input, output)
            for input in self.input_attributes_data
            for output in self.output_attributes_data
        ]

        model = BayesianNetwork(edges)

        return model

    def _train_data_model(self, data, find_structure: bool = True):
        if find_structure:
            black_list = [
                (output, input)
                for input in self.input_attributes_data
                for output in self.output_attributes_data
            ]
            self.model = find_model_structure(data, black_list=black_list)

            # Remove unnecessary edges for efficiency
            # remove_incoming_edges(self.model, ['is_client_0', 'package_length_0', 'tcp_flags_0', 'flow_label', 'package_count', 'time_diff_0'])
        else:
            self.model = self._create_fully_conntected_network()

        if CONFIG.VERBOSE:
            print("Created structure for data model")

        self.model = ensure_all_nodes_exist(self.model, data)

        self.model.fit(data, estimator=MaximumLikelihoodEstimator)
        # self.model.fit(data, estimator=BayesianEstimator, prior_type="BDeu", equivalent_sample_size=10)
        if CONFIG.VERBOSE:
            print("Trained model for data")

    def _train_first_package_model(self, first_packages):
        self.model_first_package = find_model_structure(first_packages)
        if CONFIG.VERBOSE:
            print("Created structure for first package model")

        self.model_first_package = ensure_all_nodes_exist(
            self.model_first_package, first_packages
        )

        self.model_first_package.fit(
            first_packages, estimator=MaximumLikelihoodEstimator
        )
        if CONFIG.VERBOSE:
            print("Trained model for first package")


    def generate_flow_from_df(self, first_package_df: pd.DataFrame):
        """
        Generates a flow based on the provided first package DataFrame. This function only takes the first package as input.
        """
        assert self.model is not None
        assert self.processor is not None

        # TODO:
        # 1. Encode the first package using the processor
        # 2. Sample the rest of the flow using the Bayesian Network model
        # 3. Decode the generated flow back to the original format using the processor



        pass

    def generate_flow(self, flow_label=None):
        assert self.model is not None
        assert self.model_first_package is not None
        assert self.processor is not None

        return self._generate_flow(flow_label)

    def generate_flows(self, n: Optional[int] = None, flow_label=None, n_jobs=1):
        assert self.model is not None
        assert self.model_first_package is not None
        assert self.processor is not None
        assert n is not None or type(flow_label) is list

        labels = flow_label if isinstance(flow_label, list) else [flow_label] * n # TODO: Should be done outside of function
        results, out_labels = [], []

        if n_jobs > 1:
            # Parallel execution using processes
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                future_to_label = {
                    executor.submit(self._generate_flow, lbl): lbl for lbl in labels
                }
                for future in tqdm(as_completed(future_to_label), total=len(labels)):
                    lbl = future_to_label[future]
                    try:
                        flow = future.result()
                        if flow is not None:
                            results.append(flow)
                            out_labels.append(flow.iloc[0]["flow_label"])
                    except Exception:
                        if CONFIG.VERBOSE:
                            logging.exception(f"Error generating flow for label {lbl}")
        else:
            for lbl in tqdm(labels):
                try:
                    flow = self._generate_flow(lbl)
                    if flow is not None:
                        results.append(flow)
                        out_labels.append(flow.iloc[0]["flow_label"])
                except Exception:
                    if CONFIG.VERBOSE:
                        logging.exception(f"Error generating flow for label {lbl}")

        return results, out_labels

    def _generate_flow(self, flow_label=None) -> Optional[pd.DataFrame]:
        # Localize for performance
        sampler = self.sampler
        sampler_fp = self.sampler_fp
        proc = self.processor

        try:
            partial = proc.encode_first_seed(flow_label)
        except KeyError:
            if CONFIG.VERBOSE:
                logging.warning(
                    f"Could not generate flow for label: {flow_label}. Label not learned during training."
                )
            return None

        # Sample first package
        fp_sample = sampler_fp.forward_sample(
            size=1, show_progress=False, partial_samples=partial
        ).astype(int)
        row = fp_sample.iloc[0]
        seq = []
        seq.append(proc.decode_first_package_partial(fp_sample))

        if self.protocol == "tcp":
            is_tcp = 1
        elif self.protocol == "udp":
            is_tcp = 0
        elif self.protocol == "all":
            is_tcp = row.is_tcp
        time_of_day = row.time_of_day
        fl = row.flow_label

        # If new flow-label, decode and return
        if not proc.flow_label_in_data(fl, encoded_first_packages=True):
            df0 = pd.DataFrame(seq)
            return proc.decode_flow(
                df0,
                fl,
                is_tcp=is_tcp,
                decode_first_package=True,
                time_of_day=time_of_day,
            )
        # Otherwise encode label and continue
        fl_enc = proc.encode_flow_label_from_first_package(fl)
        count = 1
        # Iterate until last package

        while True:
            # Prepare partial sample dict
            last = seq[-1]
            partial = pd.DataFrame(
                [
                    {
                        "is_client_0": last["is_client"],
                        "package_length_0": last["package_length"],
                        "flow_label": fl_enc,
                        "package_count": self.processor.encode_package_count(count),
                        "time_diff_0": last["time_diff"],
                    }
                ]
            )
            if self.protocol == "all":
                partial["is_tcp"] = is_tcp
            if self.protocol == "tcp" or self.protocol == "all":
                partial["tcp_flags_0"] = last["tcp_flags"]
            # Sample next package
            sample = sampler.forward_sample(
                size=1, show_progress=False, partial_samples=partial
            )
            row = sample.iloc[0]
            seq.append(
                {
                    "is_client": row.is_client_1,
                    "package_length": row.package_length_1,
                    "tcp_flags": (
                        row.tcp_flags_1
                        if self.protocol == "tcp" or self.protocol == "all"
                        else None
                    ),
                    "time_diff": row.time_diff_1,
                }
            )
            count += 1
            if row.is_last_package == 1:
                break

        df = pd.DataFrame(seq)
        return proc.decode_flow(df, fl_enc, is_tcp, time_of_day=time_of_day)

    def save_model(self, model_path="bayes_net"):
        # Create the directory if it doesn't exist
        model_dir = os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)

        # Save the model using pickle
        with open(model_path, "wb") as model_file:
            pickle.dump(self, model_file)

    @staticmethod
    def load_model(model_path="bayes_net"):
        # Load the Bayesian Network model
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found in {model_path}. Cannot continue without it."
            )

        with open(model_path, "rb") as model_file:
            model: BayesianNetworkFlow = pickle.load(model_file)

        return model


def save_flows( # TODO: Move outside, should be general
    flows: List[pd.DataFrame],
    labels: List,
    output_dir: str,
    delete_existing: bool = False,
):
    assert len(flows) == len(labels)
    os.makedirs(output_dir, exist_ok=True)

    file_number = 0
    if delete_existing:
        clear_directory(output_dir)
    else:
        # If files exist, detect last number
        existing_files = [
            f for f in os.listdir(output_dir) if re.match(r"^\d+\.csv$", f)
        ]
        existing_indices = [
            int(re.match(r"^(\d+)\.csv$", f).group(1)) for f in existing_files
        ]
        file_number = (
            max(existing_indices, default=-1) + 1
        )  # Start from 0 if no files exist

    file_infos = []

    for i, (flow, label) in enumerate(zip(flows, labels), start=file_number):
        csv_path = os.path.join(output_dir, f"{i}.csv")
        flow.to_csv(csv_path, index=False)
        file_infos.append({"file_path": csv_path, "label": label})

    metadata_path = os.path.join(output_dir, "metadata.csv")
    if os.path.exists(metadata_path):
        existing_metadata = pd.read_csv(metadata_path)
        updated_metadata = pd.concat(
            [existing_metadata, pd.DataFrame(file_infos)], ignore_index=True
        )
    else:
        updated_metadata = pd.DataFrame(file_infos)

    updated_metadata.to_csv(metadata_path, index=False)


if __name__ == "__main__":
    from flowvisualisation.data.helpers import split_train_test

    train, test = split_train_test(
        "/data/hiwi/hschw001/index_files/cic-ids-2017-flows_index.csv"
    )
    model = BayesianNetworkFlow()
    model.train_network_from_index_file(
        "/data/hiwi/hschw001/index_files/cic-ids-2017-flows_index.csv",
        find_structure=True,
    )
    # model.save_network("fully_connected_mle")
    # model.load_network("fully_connected_mle")
    # model.save_network()
    # model.load_network("fully_connected")
    # model.load_network()
    # print(model.encoder_decoder_dict_data)
    # print()
    # print(model.encoder_decoder_dict_first_packages["flow_label"]["encoder"])

    print(model.processor.encoder_decoder_first_packages)

    flows, labels = model.generate_flows(flow_label=train["stratify_label"].tolist())
    save_flows(flows, labels, "/data/hiwi/hschw001/data_generated")
    # print(labels)
    # print(flows)

    # for edge in model.model_first_package.edges():
    #     print(edge)
    # for _ in range(5):
    # sequence = model.generate_flow()
    # print(sequence)
    # sequence.to_csv("flow.csv", index=False)
    while True:
        try:
            sequence = model.generate_flow()
            print(sequence)
        except Exception:
            print(traceback.format_exc())
        input()
