from typing import Literal
import pandas as pd

def load_index_file(
    index_file: str | pd.DataFrame,
    flow_idxs_to_list: bool=False,
    handle_missing_flow_idxs: Literal["remove", "ignore", "replace"]="ignore",
    filter_invalid_ip_addresses: bool=False,
    filter_protocols: Literal["tcp", "udp", "all"] = "all",
) -> pd.DataFrame:
    if type(index_file) is str:
        df = pd.read_csv(index_file)
    elif type(index_file) is pd.DataFrame:
        df = index_file.copy()
    else:
        raise TypeError("index_file must be a str or pd.DataFrame")

    df = df.reset_index()
    
    if filter_invalid_ip_addresses:
        df = df[(df["has_ip_address"])]

    if filter_protocols == "tcp":
        df = df[df["tcp"]]
    elif filter_protocols == "udp":
        df = df[df["udp"]]
    
    if handle_missing_flow_idxs == "remove":
        df = df[(df["label_idxs"].notna()) & (df["label_idxs"] != "") & (df["label_idxs"] != "[]")]
    elif handle_missing_flow_idxs == "replace":
        df[(df["label_idxs"].notna()) & (df["label_idxs"] != "") & (df["label_idxs"] != "[]")]["flow_idx"] = "[-1]"

    if flow_idxs_to_list:
        df["label_idxs"] = df["label_idxs"].apply(lambda x: convert_to_list(x, replace_missing=handle_missing_flow_idxs == "replace"))

    return df


def convert_to_list(x, replace_missing: bool=False) -> list[int]:
    if type(x) is str:
        result = [int(i) for i in x[1:-1].split(",") if len(i) > 0]
    elif type(x) is list: 
        result = x
    else:
        raise TypeError(f"Expected str or list, got {type(x)}")

    if replace_missing:
        result = result if len(result) >= 1 else [-1]

    return result

def load_metadata_file(meta_data_file: pd.DataFrame | str):
    if type(meta_data_file) is str:
        return pd.read_csv(meta_data_file)
    elif type(meta_data_file) is pd.DataFrame:
        return meta_data_file
    else:
        raise TypeError("meta_data_file must be a str or pd.DataFrame")


