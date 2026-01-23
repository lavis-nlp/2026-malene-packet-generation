import argparse
import os
from typing import Optional

from tqdm import tqdm

from flowgeneration.data.index_files import create_index_file, index_file_add_labels
from flowgeneration.data.converters import pcap_to_df


def create_index_file_complete(base_dir_path: str, output_file_path: str, flow_label_file_path: Optional[str]=None, create_csvs: bool = False):
    output_dir_path = os.path.dirname(output_file_path)
    os.makedirs(output_dir_path, exist_ok=True)

    if create_csvs:
        create_csvs_in_base_dir(base_dir_path)

    create_index_file(base_dir_path, output_file_path, verbose=True)

    if flow_label_file_path is not None:
        index_file_add_labels(
            index_file=output_file_path,
            label_files=[flow_label_file_path],
            output_file=output_file_path, 
            verbose=True,
        )

    print("Succesfully created index file at:", output_file_path)

def create_csvs_in_base_dir(base_dir_path:str):
    for root, dirs, files in tqdm(os.walk(base_dir_path), desc="Creating CSVs from PCAPs"):
        for file in files:
            if file.endswith(".pcap"):
                pcap_path = os.path.join(root, file)
                csv_path = pcap_path.replace(".pcap", ".csv")

                df = pcap_to_df(pcap_path)
                df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    # Parse arguments and call create_index_file
    parser = argparse.ArgumentParser(description="Create an index file for a directory of flows.")
    parser.add_argument("base_dir_path", type=str, help="Path to the base directory containing flow files.")
    parser.add_argument("flow_label_file_path", type=str, help="Path to a flow label file.")
    parser.add_argument("output_file_path", type=str, help="Path to the output index file.")
    parser.add_argument("create_csvs", type=bool, help="Whether to create CSV files for each flow. Needed for bayesian network.", default=True)
    args = parser.parse_args()

    create_index_file_complete(
        base_dir_path=args.base_dir_path,
        flow_label_file_path=args.flow_label_file_path,
        output_file_path=args.output_file_path,
        create_csvs=args.create_csvs
    )

