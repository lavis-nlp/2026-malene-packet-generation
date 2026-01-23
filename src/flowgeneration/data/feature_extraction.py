import os
from typing import Optional
import pandas as pd
from tqdm import tqdm

from flowgeneration.core.load_index_file import load_index_file
from flowgeneration.data.helpers import filter_index_file_three_way_handshake, get_filename_without_extension

def extract_features_from_index_file(index_file, output_dir, limit_data: Optional[int]=None):
    os.makedirs(output_dir, exist_ok=True)

    # Load the index file
    index_df = load_index_file(index_file, flow_idxs_to_list=True, handle_missing_flow_idxs='remove')

    if limit_data is not None:
        index_df = index_df[:limit_data]

    # Create a FeatureExtractor instance
    feature_extractor = FeatureExtractor()
    file_infos = []

    # Iterate over each file in the index
    for idx, row in tqdm(index_df.iterrows(), total=len(index_df), desc="Processing files"):
        file_path = row["file_path"]
        flow_label = row["label_idxs"][0] # TODO: Handle multiple labels
        is_tcp = row["tcp"]
        is_udp = row["udp"]

        # Extract features
        output_df = feature_extractor.extract_features(file_path, flow_label)

        # Save the output DataFrame to a new CSV file
        output_file_path = os.path.join(output_dir, f"{idx}.csv")
        output_df.to_csv(output_file_path, index=False)

        file_infos.append({
            'file_path': output_file_path,
            'label': flow_label,
            'tcp': is_tcp,
            'udp': is_udp,
        })

    metadata_path = os.path.join(output_dir, 'metadata.csv')
    metadata_df = pd.DataFrame(file_infos)
    metadata_df.to_csv(metadata_path, index=False)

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


if __name__ == "__main__":
    import flowvisualisation.config.config as CONFIG

    index_file = CONFIG.INDEX_FILE
    dataset = get_filename_without_extension(index_file)
    output_dir = os.path.join(CONFIG.DATA_DIRECTORY, "features_extracted/", dataset)
    # filtered_index_file = filter_index_file_three_way_handshake(index_file)
    # extract_features_from_index_file(index_file, output_dir, 500000)
    print(f"Feature extraction completed. Output saved to {output_dir}")

