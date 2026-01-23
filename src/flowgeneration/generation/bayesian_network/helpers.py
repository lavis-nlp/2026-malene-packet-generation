from typing import List, Optional
import pandas as pd
from pgmpy.estimators import HillClimbSearch, K2Score
from pgmpy.models import BayesianNetwork
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from flowgeneration.core.flow_labels import FlowLabel
from flowgeneration.core.load_index_file import load_index_file
from flowgeneration.data.bayesian_network_dataloader import BayesDatasetNew
from flowgeneration.data.helpers import filter_by_min_class_amount, remove_invalid_flow_labels


def find_model_structure(
    data: pd.DataFrame,
    black_list: Optional[List[tuple]] = None,
    fixed_edges: Optional[List[tuple]] = None,
):
    hc = HillClimbSearch(data)
    hc_results = hc.estimate(
        scoring_method=K2Score(data),
        show_progress=False,
        black_list=black_list,
        fixed_edges=(fixed_edges if fixed_edges is not None else set()),
    )

    # Convert it to a Bayesian Network
    model = BayesianNetwork(hc_results.edges())

    return model


def ensure_all_nodes_exist(model: BayesianNetwork, data: pd.DataFrame):
    # Ensure all expected columns exist in the network
    expected_nodes = data.columns.tolist()  # List of all columns
    for node in expected_nodes:
        if node not in model.nodes():
            model.add_node(node)  # Add missing nodes manually

    return model


def remove_incoming_edges(model: BayesianNetwork, nodes_to_ignore: list):
    """
    Removes all incoming edges to the specified nodes in a BayesianModel.

    Parameters:
    - model: pgmpy.models.BayesianModel
    - nodes_to_ignore: List of node names (strings) where incoming edges should be removed

    Returns:
    - model: Modified BayesianModel with specified incoming edges removed
    """
    for node in nodes_to_ignore:
        # Get all parents of the node
        parents = model.get_parents(node)
        for parent in parents:
            model.remove_edge(parent, node)
    return model


def print_model_structure(model: BayesianNetwork):
    print("Bayesian Network Nodes:")
    for node in model.nodes():
        print(node)

    print("Bayesian Network Edges:")
    for edge in model.edges():
        print(f"{edge[0]} -> {edge[1]}")



def get_datasets(index_file: str, limit_data: Optional[int] = None, filter_labels: bool = True):
    index_df = load_index_file(
        index_file,
        flow_idxs_to_list=True,
        handle_missing_flow_idxs="remove",
        filter_invalid_ip_addresses=True,
        filter_protocols="tcp",
    )
    index_df = index_df[index_df["vpn"] == False]  # Remove VPN flows

    # Should have one of those two higher level protocols
    index_df = index_df[(index_df["udp"] == True) | (index_df["tcp"] == True)]

    # Filter out NETOPS_LLMNR, because it is only the same 2 packets => Irrelevant
    index_df = index_df[
        index_df["label_idxs"].apply(lambda x: x[0] != FlowLabel.NETOPS_LLMNR)
    ]

    file_paths = index_df["file_path"].tolist()
    labels = index_df["label_idxs"].tolist()

    print("Total flows after filtering:", len(file_paths))

    labels = [label[0] for label in labels]  # Use only one label

    file_paths_train, file_paths_val, labels_train, labels_val = train_test_split(
        file_paths, labels, test_size=0.2, random_state=42, shuffle=True
    )
    print("Training flows:", len(file_paths_train))
    print("Validation flows:", len(file_paths_val))
    if filter_labels:
        labels_val, file_paths_val = remove_invalid_flow_labels(labels_val, file_paths_val)
        labels_val , file_paths_val = filter_by_min_class_amount(labels, labels_val, file_paths_val, min_amount=50)

    if limit_data is not None:
        file_paths_train = file_paths_train[:limit_data]
        labels_train = labels_train[:limit_data]

    dataset_train = BayesDatasetNew(file_paths_train, labels_train)
    dataset_val = BayesDatasetNew(file_paths_val, labels_val)

    return dataset_train, dataset_val

def get_original_file_path(dataset: BayesDatasetNew):
    entries = []
    for i in tqdm(
        range(len(dataset)), desc="Getting original file paths", total=len(dataset)
    ):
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

    pd.DataFrame(entries).to_csv(
        "bayesian_network_flow_results_payload/original_file_paths.csv", index=False
    )

