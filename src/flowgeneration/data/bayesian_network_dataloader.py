from re import U
from typing import List, Optional, Tuple
from dpkt.udp import UDP_HDR_LEN
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm
import pickle
import os

from flowgeneration.core.load_index_file import load_index_file


class BayesDatasetNew(Dataset):
    def __init__(
        self,
        csv_files: List[str],
        labels: List[str],
        max_packages: Optional[int] = None,
    ) -> None:
        assert len(labels) == len(
            csv_files
        ), "There should be one label for each pcap file."

        self.csv_files = csv_files
        self.labels = labels
        self.max_packages = max_packages

    def __len__(self):
        return len(self.csv_files)

    def __getitem__(self, idx: int) -> pd.DataFrame:
        """
        Returns a df for the first package and for all the packages
        """
        csv_file = self.csv_files[idx]
        label = self.labels[idx]

        file_df = pd.read_csv(
            csv_file,
            usecols=[
                "frame.time_epoch",
                # "frame.number",
                "ip.src",
                "tcp.flags",
                "frame.len",
                "udp.srcport",
                "udp.dstport",
                "tcp.dstport",
                "tcp.srcport",
                "udp.length",
                "tcp.len",
            ],
        )

        processed_df = self._preprocess_df(file_df, label)

        return processed_df

    def _preprocess_df(self, df: pd.DataFrame, flow_label) -> pd.DataFrame:
        df = df.copy()
        df = df.reset_index(drop=True)

        is_tcp = df[["tcp.srcport", "tcp.dstport", "tcp.flags"]].notna().any().any()

        df = df.sort_values(by=["frame.time_epoch"], ascending=[True])
        if self.max_packages is not None:
            df = df.head(self.max_packages)

        if len(df) <= 1:
            return pd.DataFrame()

        # TCP Flags
        if not is_tcp:
            df["tcp.flags"] = "-0x0001"
        df["tcp_flags"] = df["tcp.flags"]

        # Is Client
        fp_is_client = is_client(df, is_tcp)
        first_ip = df.iloc[0]["ip.src"]
        df["is_client"] = (
            df["ip.src"] == first_ip if fp_is_client else df["ip.src"] != first_ip
        )

        df["time_diff"] = df["frame.time_epoch"].diff().fillna(0)
        df["is_tcp"] = is_tcp
        df["flow_label"] = flow_label
        df["package_length"] = df["frame.len"]
        df["payload_length"] = df["tcp.len"] if is_tcp else df["udp.length"] - UDP_HDR_LEN

        return df[
            [
                "is_client",
                "package_length",
                "tcp_flags",
                "time_diff",
                "flow_label",
                "is_tcp",
                "payload_length",
            ]
        ]


class BayesDataset(Dataset):
    def __init__(self, csv_files: List[str], labels: List[str]) -> None:
        assert len(labels) == len(
            csv_files
        ), "There should be one label for each pcap file."

        self.csv_files = csv_files
        self.labels = labels

    def __len__(self):
        return len(self.csv_files)

    def __getitem__(self, idx: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns a df for the first package and for all the packages
        """
        csv_file = self.csv_files[idx]
        label = self.labels[idx]

        file_df = pd.read_csv(
            csv_file,
            usecols=[
                "frame.time_epoch",
                "frame.number",
                "ip.src",
                "tcp.flags",
                "frame.len",
                "udp.srcport",
                "udp.dstport",
                "tcp.dstport",
                "tcp.srcport",
            ],
        )
        is_tcp = (
            file_df[["tcp.srcport", "tcp.dstport", "tcp.flags"]].notna().any().any()
        )

        first_packages = preprocess_df_fist_package(file_df, label, is_tcp)
        data_df = preprocess_df(
            file_df, label, is_tcp, first_packages.iloc[0]["is_client"]
        )

        return data_df, first_packages


def preprocess_data_bayes(
    index_file, flow_limit=None, load_from_path: Optional[str] = None
):

    if load_from_path is not None and os.path.exists(load_from_path):
        with open(load_from_path, "rb") as file:
            return pickle.load(file)

    index_df = load_index_file(
        index_file,
        flow_idxs_to_list=True,
        handle_missing_flow_idxs="remove",
        filter_invalid_ip_addresses=True,
        filter_protocols="all",
    )

    if flow_limit:
        index_df = index_df.head(flow_limit)

    # Use list to store DataFrames
    data_list = []
    first_package_list = []
    for idx in tqdm(range(len(index_df)), desc="Loading Data"):
        file_df = pd.read_csv(
            index_df.iloc[idx]["file_path"],
            usecols=[
                "frame.time_epoch",
                "frame.number",
                "ip.src",
                "tcp.flags",
                "frame.len",
                "udp.srcport",
                "udp.dstport",
                "tcp.dstport",
                "tcp.srcport",
            ],
        )
        for flow_label in index_df.iloc[idx]["label_idxs"]:
            is_tcp = index_df.iloc[idx]["tcp"]
            try:
                first_packages = preprocess_df_fist_package(file_df, flow_label, is_tcp)
                first_package_list.append(first_packages)
                if first_packages.iloc[0]["is_tcp"] != is_tcp:
                    print(
                        "Unexpected beaviour:", first_packages.iloc[0]["is_tcp"], is_tcp
                    )
            except Exception as e:
                print("Error in first_packages")
                print(e)
                continue

            try:
                data_df = preprocess_df(
                    file_df, flow_label, is_tcp, first_packages.iloc[0]["is_client"]
                )
                data_list.append(data_df)
            except Exception as e:
                print("Error in data")
                print(e)

    # concatenation
    data = pd.concat(data_list, ignore_index=True) if data_list else pd.DataFrame()
    data.dropna(inplace=True)

    first_packages = (
        pd.concat(first_package_list, ignore_index=True)
        if first_package_list
        else pd.DataFrame()
    )
    first_packages.dropna(inplace=True)

    return data, first_packages


def preprocess_df_fist_package(df: pd.DataFrame, flow_label, is_tcp) -> pd.DataFrame:
    df_len = len(df)
    df = df.reset_index(drop=True)
    df = df.sort_values(by=["frame.time_epoch", "frame.number"], ascending=[True, True])
    df = df.head(1).copy()  # Make an explicit copy to avoid SettingWithCopyWarning

    if not is_tcp:
        df["tcp.flags"] = "-0x0001"

    df["flow_label"] = flow_label
    df["package_length"] = df.loc[0, "frame.len"]
    df["tcp_flags"] = df.loc[0, "tcp.flags"]
    df["is_last_package"] = df_len == 1
    df["is_client"] = is_client(df, is_tcp)
    df["is_tcp"] = is_tcp

    df["datetime"] = pd.to_datetime(df["frame.time_epoch"], unit="s")
    df["time_of_day"] = (
        df["datetime"].dt.hour
        + df["datetime"].dt.minute / 60
        + df["datetime"].dt.second / 3600
    )

    return df[
        [
            "package_length",
            "tcp_flags",
            "is_last_package",
            "flow_label",
            "is_client",
            "is_tcp",
            "time_of_day",
        ]
    ]


def preprocess_df(
    df: pd.DataFrame, flow_label, is_tcp, first_package_client
) -> pd.DataFrame:
    # Select only the first 100 rows of the DataFrame
    df = df.sort_values(by=["frame.time_epoch", "frame.number"], ascending=[True, True])
    df = df.head(100).copy()  # Make an explicit copy to avoid SettingWithCopyWarning
    # df = df.copy()  # Make an explicit copy to avoid SettingWithCopyWarning

    if len(df) <= 1:
        return pd.DataFrame()

    if not is_tcp:
        df["tcp.flags"] = "-0x0001"

    df = df.reset_index(drop=True)
    # df["tcp.flags"] = df["tcp.flags"].apply(lambda x: int(x, 16))

    first_ip = df.iloc[0]["ip.src"]
    df["is_client"] = (
        df["ip.src"] == first_ip if first_package_client else df["ip.src"] != first_ip
    )

    last_package_idx = len(df) - 1

    df["time_diff"] = df["frame.time_epoch"].diff().fillna(0)

    # Shift columns to get previous row values using .loc to avoid the warning
    df.loc[:, "is_client_0"] = df["is_client"].shift(1)
    df.loc[:, "package_length_0"] = df["frame.len"].shift(1)
    df.loc[:, "tcp_flags_0"] = df["tcp.flags"].shift(1)
    df["time_diff_0"] = df["time_diff"].shift(1).fillna(0)

    # Remove first row (since it has NaN due to shifting)
    df = df.iloc[1:].copy()

    # Create new columns directly using .loc for safety
    df.loc[:, "is_client_1"] = df["is_client"]
    df.loc[:, "package_length_1"] = df["frame.len"]
    df.loc[:, "tcp_flags_1"] = df["tcp.flags"]
    df["time_diff_1"] = df["time_diff"]

    df.loc[:, "is_last_package"] = df.index == last_package_idx
    df.loc[:, "flow_label"] = flow_label
    df.loc[:, "package_count"] = df.index
    df["is_tcp"] = is_tcp

    # Select only needed columns
    return df[
        [
            "is_client_0",
            "package_length_0",
            "tcp_flags_0",
            "time_diff_0",
            "is_client_1",
            "package_length_1",
            "tcp_flags_1",
            "time_diff_1",
            "is_last_package",
            "flow_label",
            "package_count",
            "is_tcp",
        ]
    ]


def is_client(df: pd.DataFrame, is_tcp: bool):
    result = True

    src_port = df.loc[0, "tcp.srcport"] if is_tcp else df.loc[0, "udp.srcport"]
    dst_port = df.loc[0, "tcp.dstport"] if is_tcp else df.loc[0, "udp.dstport"]

    if src_port != dst_port and src_port < dst_port:
        result = False

    if is_tcp:
        flags = df.loc[0, "tcp.flags"]
        if flags == "0x0002":
            # start of the handshake
            result = True
        elif flags == "0x0012":
            # response to the initial SYN
            result = False

    return result


if __name__ == "__main__":
    from flowvisualisation.data.helpers import split_train_test
    import flowvisualisation.config.config as CONFIG

    df, _ = split_train_test(CONFIG.INDEX_FILE)
    data, first_packages = preprocess_data_bayes(df)
    import pickle

    with open("pickeled_files/trainingsdata/cic-ids-2017-flows_data.pkl", "wb") as file:
        pickle.dump((data, first_packages), file)

    # data, first_packages, encoder_decoder_dict = load_data("/data/hiwi/hschw001/merged_file.csv")
    # unique_sorted = [encoder_decoder_dict['flow_label']['decoder'][x] for x in sorted(data['flow_label'].unique())]
    # print(unique_sorted)
    # unique_sorted = [encoder_decoder_dict['flow_label']['decoder'][encoder_decoder_dict['first_packages']['flow_label']['decoder'][x]] for x in sorted(first_packages['flow_label'].unique())]
    #
    # print(unique_sorted)
    #
    # df = pd.read_csv("/data/hiwi/hschw001/merged_file.csv")
    # df = df[(df["has_ip_address"]) & (df["tcp"])]
    #
    # df['label_idxs'] = df['label_idxs'].apply(lambda x: [int(i) for i in x[1:-1].split(",") if len(i) > 0])
    # # Replace empty lists with [-1]
    # df['label_idxs'] = df['label_idxs'].apply(lambda x: x if x else [-1])
    #
    # # For stratification, pick the first label (you could also randomize or use a smarter choice)
    # df['stratify_label'] = df['label_idxs'].apply(lambda x: x[0])
    # counts = df['stratify_label'].value_counts()
    # df = df[df['stratify_label'].isin(counts[counts > 1].index)]
    # unique_sorted = sorted(df['stratify_label'].unique())
    # print(unique_sorted)
