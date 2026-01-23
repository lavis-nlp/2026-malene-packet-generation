from datetime import datetime, timedelta
import random
from typing import Literal, Optional
import numpy as np
import pandas as pd

# Es gibt verschiedene Arten zu encoden:
# - Continious:
#   - Time of day: 24h in N Bins
#   - Alles andere: Equal-frequency Bins
# - Discrete: Mappen auf Zahlen

class BayesianNetworkProcessor:
    """
    Encapsulates encoding and decoding logic for network flow data and first-package data.

    - __init__ takes sample normal-data and first-packages DataFrames to fit encoders.
    - Methods:
        encode_data(data): encode a normal-data DataFrame
        encode_first_packages(first_packages): encode a first-package DataFrame
        decode_data(encoded_df): approximate original normal data from encoded
        decode_first_packages(encoded_fp, to_encoded_normal=False):
            map or fully decode first-package records
    """
    def __init__(
        self,
        data: pd.DataFrame,
        first_packages: pd.DataFrame,
        protocol: Literal['all', 'tcp', 'udp'] = 'all',
        num_bins: int = 10,
        time_bins: int = 10,
        time_of_day_bins: int = 6,
        package_count_bins: int = 10,
    ):
        # Store settings
        self.num_bins = num_bins
        self.time_bins = time_bins
        self.time_of_day_bins = time_of_day_bins
        self.package_count_bins = package_count_bins
        self.protocol = protocol
        # Fit encoders
        self._fit_encoders(data, first_packages)

    def _fit_encoders(self, data: pd.DataFrame, first_packages: pd.DataFrame):
        # 1) Bins for package_length and time_diff from normal data
        _, pkg_len_bins = bin_columns_equal_number_items(
            data, ["package_length_0", "package_length_1"], is_int=True, num_bins=self.num_bins
        )
        _, time_diff_bins = bin_columns_equal_number_items(
            data, ["time_diff_0",   "time_diff_1"],   is_int=False, num_bins=self.time_bins
        )
        _, package_count_bins = bin_columns_equal_number_items(
            data, ["package_count"], is_int=True, num_bins=self.package_count_bins
        )

        # 2) Encoders for tcp_flags and flow_label on normal data
        if self.protocol == 'tcp' or self.protocol == 'all':
            tcp_vals = set(data['tcp_flags_0']).union(data['tcp_flags_1'])
            tcp_enc = {v: i for i, v in enumerate(sorted(tcp_vals))}
        fl_vals = sorted(set(data['flow_label']))
        fl_enc = {v: i for i, v in enumerate(fl_vals)}

        self.encoder_decoder_data = {
            'package_length': {'bins': pkg_len_bins.tolist()},
            'time_diff':      {'bins': time_diff_bins.tolist()},
            'package_count':  {'bins': package_count_bins.tolist()},
            'flow_label':     {'encoder': fl_enc,  'decoder': reverse_dict(fl_enc)},
        }
        if self.protocol == 'tcp' or self.protocol == 'all':
            self.encoder_decoder_data['tcp_flags'] = {'encoder': tcp_enc, 'decoder': reverse_dict(tcp_enc)}

        # 3) First-package encoders including decoder for package_length
        if self.protocol == 'tcp' or self.protocol == 'all':
            fp_tcp_vals = set(first_packages['tcp_flags'])
            fp_tcp_enc = {v: i for i, v in enumerate(sorted(fp_tcp_vals))}
        fp_fl_vals = sorted(set(first_packages['flow_label']))
        fp_fl_enc = {v: i for i, v in enumerate(fp_fl_vals)}
        _, tod_bins = bin_time_of_day_equal_size(first_packages, self.time_of_day_bins)

        # Pre-bin and map to contiguous for package_length in first_packages
        pkg_len_binned = pd.cut(
            first_packages['package_length'],
            bins=pkg_len_bins,
            labels=False,
            include_lowest=True
        )
        unique_bins = sorted(pkg_len_binned.dropna().unique())
        fp_pkg_enc = {b: i for i, b in enumerate(unique_bins)}

        self.encoder_decoder_first_packages = {
            'flow_label':     {'encoder': fp_fl_enc,  'decoder': reverse_dict(fp_fl_enc)},
            'package_length': {'bins': pkg_len_bins.tolist(),
                               'encoder': fp_pkg_enc,
                               'decoder': reverse_dict(fp_pkg_enc)},
            'time_of_day':    {'bins': tod_bins.tolist()},
        }
        if self.protocol == 'tcp' or self.protocol == 'all':
            self.encoder_decoder_first_packages['tcp_flags'] = {
                'encoder': fp_tcp_enc,
                'decoder': reverse_dict(fp_tcp_enc),
            }

    def encode_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Encode normal data DataFrame using precomputed bins and mappings.
        """
        enc = self.encoder_decoder_data

        # Bin continuous columns
        data['package_length_0'] = pd.cut(
            data['package_length_0'], bins=enc['package_length']['bins'],
            labels=False, include_lowest=True
        )
        data['package_length_1'] = pd.cut(
            data['package_length_1'], bins=enc['package_length']['bins'],
            labels=False, include_lowest=True
        )
        data['time_diff_0'] = pd.cut(
            data['time_diff_0'], bins=enc['time_diff']['bins'],
            labels=False, include_lowest=True
        )
        data['time_diff_1'] = pd.cut(
            data['time_diff_1'], bins=enc['time_diff']['bins'],
            labels=False, include_lowest=True
        )
        data['package_count'] = pd.cut(
            data['package_count'], bins=enc['package_count']['bins'],
            labels=False, include_lowest=True
        )
        # Map categorical
        if self.protocol == 'tcp' or self.protocol == 'all':
            data['tcp_flags_0'] = data['tcp_flags_0'].map(lambda x: enc['tcp_flags']['encoder'][x])
            data['tcp_flags_1'] = data['tcp_flags_1'].map(lambda x: enc['tcp_flags']['encoder'][x])
        data['flow_label']   = data['flow_label'].map(lambda x: enc['flow_label']['encoder'][x])

        data = data.dropna()
        return data.astype('int')

    def encode_first_packages(self, fp: pd.DataFrame) -> pd.DataFrame:
        """
        Encode first-package DataFrame using precomputed bins and mappings.
        Ensures package_length codes are contiguous.
        """
        enc_p = self.encoder_decoder_first_packages

        if self.protocol == 'tcp' or self.protocol == 'all':
            fp['tcp_flags'] = fp['tcp_flags'].map(lambda x: enc_p['tcp_flags']['encoder'][x])
        fp['flow_label'] = fp['flow_label'].map(lambda x: enc_p['flow_label']['encoder'][x])

        # package_length: bin then map to contiguous codes
        fp['package_length'] = pd.cut(
            fp['package_length'], bins=enc_p['package_length']['bins'],
            labels=False, include_lowest=True
        ).map(lambda x: enc_p['package_length']['encoder'][int(x)])

        # time_of_day: bin
        fp['time_of_day'] = pd.cut(
                fp['time_of_day'], bins=enc_p['time_of_day']['bins'],
                labels=False, include_lowest=True
        )

        fp = fp.dropna()
        return fp.astype('int')

    def decode_data(self, encoded: pd.DataFrame) -> pd.DataFrame:
        """
        Approximate original values from encoded normal data.
        """
        enc = self.encoder_decoder_data
        df = encoded.copy().astype('int')
        # decode continuous
        df['package_length_0'] = df['package_length_0'].apply(
            lambda idx: random.randint(enc['package_length']['bins'][idx], enc['package_length']['bins'][idx+1])
        )
        df['package_length_1'] = df['package_length_1'].apply(
            lambda idx: random.randint(enc['package_length']['bins'][idx], enc['package_length']['bins'][idx+1])
        )
        df['time_diff_0'] = df['time_diff_0'].apply(
            lambda idx: random.uniform(enc['time_diff']['bins'][idx], enc['time_diff']['bins'][idx+1])
        )
        df['time_diff_1'] = df['time_diff_1'].apply(
            lambda idx: random.uniform(enc['time_diff']['bins'][idx], enc['time_diff']['bins'][idx+1])
        )
        # decode categorical
        if self.protocol == 'tcp' or self.protocol == 'all':
            df['tcp_flags_0'] = df['tcp_flags_0'].map(enc['tcp_flags']['decoder'])
            df['tcp_flags_1'] = df['tcp_flags_1'].map(enc['tcp_flags']['decoder'])
        df['flow_label']   = df['flow_label'].map(enc['flow_label']['decoder'])
        return df

    # def decode_first_packages(
    #     self,
    #     encoded_fp: pd.DataFrame,
    #     to_encoded_normal: bool = False
    # ) -> pd.DataFrame:
    #     """
    #     From encoded first-package data:
    #     - to_encoded_normal=True: map into the normal-data encoded space
    #     - else: return fully decoded continuous first-package values
    #     """
    #     enc_d = self.encoder_decoder_data
    #     enc_p = self.encoder_decoder_first_packages
    #     df = encoded_fp.copy().astype('int')
    #
    #     if to_encoded_normal:
    #         r = {
    #             'is_client_0': df['is_client'],
    #             'package_length_0': df['package_length'],
    #             'tcp_flags_0': df['tcp_flags'],
    #             'flow_label': df['flow_label'],
    #             'time_diff_0': 0,
    #             'is_tcp': df['is_tcp'],
    #             'package_count': 1,
    #         }
    #         return pd.DataFrame(r).astype('int')
    #     else:
    #         cont_pkg_len = df['package_length'].apply(
    #             lambda idx: random.randint(enc_d['package_length']['bins'][idx], enc_d['package_length']['bins'][idx+1])
    #         )
    #         cont_tod = df['time_of_day'].apply(
    #             lambda idx: random.uniform(enc_p['time_of_day']['bins'][idx], enc_p['time_of_day']['bins'][idx+1])
    #         )
    #         flags = df['tcp_flags'].map(enc_p['tcp_flags']['decoder'])
    #         label = df['flow_label'].map(enc_p['flow_label']['decoder'])
    #         return pd.DataFrame({
    #             'package_length': cont_pkg_len,
    #             'time_of_day': cont_tod,
    #             'tcp_flags': flags,
    #             'flow_label': label,
    #             'is_client': df['is_client'].astype(bool),
    #             'is_tcp': df['is_tcp'].astype(bool),
    #         })

    def encode_first_seed(self, flow_label: Optional[int]=None) -> Optional[pd.DataFrame]:
        partial = pd.DataFrame() if not flow_label else pd.DataFrame([{ 
            'flow_label': self.encoder_decoder_first_packages['flow_label']['encoder'][flow_label],
        }])

        return partial

    def encode_package_count(self, package_count: int) -> pd.DataFrame:
        # Encode package_count as a bin index
        package_count_bins = self.encoder_decoder_data['package_count']['bins']
        bin_idx = find_bin(package_count, package_count_bins)
        return bin_idx

    def decode_first_package_partial(self, partial: pd.DataFrame):
        result = {
            'is_client': partial.at[0, "is_client"],
            'package_length': self.encoder_decoder_first_packages['package_length']['decoder'][partial.at[0, 'package_length']],
            'time_diff': 0,
        }
        if self.protocol == 'tcp' or self.protocol == 'all':
            result['tcp_flags'] = self.encoder_decoder_data['tcp_flags']['encoder'][
                self.encoder_decoder_first_packages['tcp_flags']['decoder'][partial.at[0, 'tcp_flags']]
            ]
        return result

    def flow_label_in_data(self, flow_label: int, encoded_first_packages: bool=False) -> bool:
        if encoded_first_packages:
            flow_label = self.encoder_decoder_first_packages['flow_label']['decoder'].get(flow_label, None)

        return flow_label in self.encoder_decoder_data['flow_label']['encoder'].keys()

    def _draw_from_bin(self, bin, idx, is_int=True, first_package=False):
        idx = int(idx)
        if first_package:
            bins = self.encoder_decoder_first_packages[bin]['bins']
        else:
            bins = self.encoder_decoder_data[bin]['bins']
        if idx < 0 or idx >= len(bins) - 1:
            raise ValueError("Index out of range for bins")

        if is_int:
            result = random.randint(bins[idx], bins[idx + 1])
        else:
            result = random.uniform(bins[idx], bins[idx + 1])

        return result

    def decode_flow(self, df: pd.DataFrame, flow_label, is_tcp, time_of_day: float = 0, decode_first_package:bool = False) -> pd.DataFrame:
        # initial_timestamp is a float representing Unix time in seconds
        initial_timestamp = 3600 * self._draw_from_bin('time_of_day', time_of_day, is_int=False, first_package=True)
        df['package_length'] = df['package_length'].apply(lambda idx: self._draw_from_bin('package_length', idx, is_int=True))
        df['time_diff'] = df['time_diff'].apply(lambda idx: self._draw_from_bin('time_diff', idx, is_int=False))
        if self.protocol == 'tcp' or self.protocol == 'all':
            df['tcp_flags'] = df['tcp_flags'].apply(lambda idx: self.encoder_decoder_data['tcp_flags']['decoder'][idx])
            df['tcp.flags'] = df['tcp_flags']
        else:
            df['tcp.flags'] = "-0x0001"
        if decode_first_package:
            df['flow_label'] = self.encoder_decoder_first_packages['flow_label']['decoder'][flow_label]
        else:
            df['flow_label'] = self.encoder_decoder_data['flow_label']['decoder'][flow_label]

        df.loc[0, 'time_diff'] = 0
        df['frame.time_epoch'] = initial_timestamp + df['time_diff'].cumsum()
        df['is_client'].astype('bool')

        df['frame.len'] = df['package_length']
        df['is_tcp'] = is_tcp


        return df[['frame.time_epoch', 'frame.len', 'is_client', 'tcp.flags', 'flow_label', 'is_tcp']]

    def encode_flow_label_from_first_package(self, flow_label: int) -> int:
        return self.encoder_decoder_data['flow_label']['encoder'][self.encoder_decoder_first_packages['flow_label']['decoder'][flow_label]]

def reverse_dict(d: dict) -> dict:
    return {v: k for k, v in d.items()}


def bin_time_of_day_equal_size(df, num_bins=6, modify_data: bool=False):
    bin_edges = np.linspace(0, 24, num_bins + 1)
    bin_edges = np.round(bin_edges, decimals=6)

    if modify_data:
        df['time_of_day'] = pd.cut(df['time_of_day'], bins=bin_edges, labels=False, include_lowest=True)

    return df, bin_edges

def bin_columns_equal_number_items(df, column_names, is_int: bool=False, num_bins=10, modify_data: bool=False):
    # Concatenate all specified columns into a single series for shared binning
    all_values = pd.concat([df[col] for col in column_names]).dropna().sort_values()

    if is_int:
        # Compute quantiles based on the combined values to get equal-frequency bins
        quantiles = np.linspace(0, 1, num_bins + 1)
        bin_edges = np.interp(quantiles, np.linspace(0, 1, len(all_values)), all_values)
        
        # Convert bin edges to integers
        bin_edges = np.round(bin_edges).astype(int)
        
        # Ensure unique bin edges by adding +1 until the sequence is strictly increasing
        for i in range(1, len(bin_edges)):
            while bin_edges[i] <= bin_edges[i - 1]:
                bin_edges[i] = bin_edges[i - 1] + 1
    else:
        # Float binning — equal-frequency quantiles
        quantiles = np.linspace(0, 1, num_bins + 1)
        bin_edges = np.interp(quantiles, np.linspace(0, 1, len(all_values)), all_values)
        bin_edges = np.round(bin_edges, decimals=6)  # avoid float precision issues
        bin_edges = np.unique(bin_edges)

    # Apply binning
    if modify_data:
        for col in column_names:
            df[col] = pd.cut(df[col], bins=bin_edges, labels=False, include_lowest=True)

    return df, bin_edges

def find_bin(value, bin_edges):
    # 'right' means bins are left-inclusive
    bin_idx = np.searchsorted(bin_edges, value, side='right') - 1
    # Clip to valid range (bin numbers are between 0 and len(bin_edges) - 2)
    bin_idx = np.clip(bin_idx, 0, len(bin_edges) - 2)
    return bin_idx

