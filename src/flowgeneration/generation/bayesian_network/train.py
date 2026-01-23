import argparse
from typing import List
from flowgeneration.data.bayesian_network_dataloader import BayesDatasetNew
import flowgeneration.generation.bayesian_network.config as CONFIG
from flowgeneration.generation.bayesian_network.helpers import get_datasets
from flowgeneration.generation.bayesian_network.new_model import BayesianNetworkFlow


def train_model(
    dataset_train: BayesDatasetNew,
    save_path="model_checkpoint.pt",
):
    continuous_cols = CONFIG.CONTINUOUS_COLS
    discrete_cols = CONFIG.DISCRETE_COLS
    labels_col = CONFIG.LABEL_COL
    num_bins = CONFIG.NUM_BINS
    find_structure = CONFIG.FIND_STRUCTURE

    model = BayesianNetworkFlow(
        continuous_cols=continuous_cols,
        discrete_cols=discrete_cols,
        label_col=labels_col,
        num_bins=num_bins,
    )
    model.train(
        dataset_train,
        find_structure=find_structure,
    )
    model.save_model(save_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Bayesian Network model for flow generation."
    )
    parser.add_argument(
        "--model_save_path",
        type=str,
        default="bayesian_network_flow_model.pkl",
        help="Path to save the trained model.",
    )
    parser.add_argument(
        "--index_file",
        type=str,
        required=True,
        help="Path to the index file for datasets.",
    )
    parser.add_argument(
        "--limit_data",
        type=int,
        default=None,
        help="Limit the number of flows in the dataset for quick testing.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    model_save_path = args.model_save_path
    index_file = args.index_file
    limit_data = args.limit_data

    dataset_train, dataset_val = get_datasets(
        index_file=index_file,
        limit_data=limit_data,
    )

    train_model(
        dataset_train,
        save_path=model_save_path,
    )

