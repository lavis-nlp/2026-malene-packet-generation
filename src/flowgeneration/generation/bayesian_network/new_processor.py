from collections import Counter
from typing import List, Tuple
import pandas as pd
import numpy as np
import random


class GenericEncoderDecoder:
    """
    Generic encoder/decoder for datasets with continuous and discrete columns.
    
    - continuous_cols: list of continuous column names
    - discrete_cols:   list of discrete (categorical) column names
    - num_bins: number of equal-frequency bins for continuous columns
    
    Encoding:
        continuous -> integer bin index
        discrete   -> integer code

    Decoding:
        continuous -> random.uniform within bin boundaries
        discrete   -> original category
    """

    def __init__(self, df: pd.DataFrame,
                 continuous_cols: list,
                 discrete_cols: list,
                 num_bins: int = 10,
                 allow_nan: bool = False
                 ):
        
        self.continuous_cols = continuous_cols
        self.discrete_cols = discrete_cols
        self.num_bins = num_bins
        self.allow_nan = allow_nan

        self.bin_edges = {}         # continuous: col -> array of bin edges
        self.discrete_maps = {}     # discrete: col -> {"enc": {}, "dec": {}}

        # fit encoders
        self._fit_continuous(df)
        self._fit_discrete(df)
    

    # ------------------------
    # FITTING
    # ------------------------
    
    def _fit_continuous(self, df):
        """Compute equal-frequency bin edges for each continuous column."""
        for col in self.continuous_cols:
            values = df[col].dropna().sort_values().to_numpy()

            if len(values) == 0:
                raise ValueError(f"Column '{col}' has no valid numeric data.")

            # quantile positions
            quantiles = np.linspace(0, 1, self.num_bins + 1)

            # equal-frequency bin edges
            edges = np.interp(quantiles,
                              np.linspace(0, 1, len(values)),
                              values)

            # Handle duplicate edges
            print(f"Fitting continuous column '{col}': initial edges = {edges}")
            edges = self._fix_edges(edges, values)
            print(f"Fitting continuous column '{col}': fixed edges = {edges}")

            self.bin_edges[col] = edges


    def _fit_discrete(self, df):
        """Create label encoder/decoder for discrete columns."""
        for col in self.discrete_cols:
            if self.allow_nan:
                values = sorted(df[col].unique())
            else:
                values = sorted(df[col].dropna().unique())
            enc = {v: i for i, v in enumerate(values)}
            dec = {i: v for v, i in enc.items()}
            self.discrete_maps[col] = {"encoder": enc, "decoder": dec}


    # ------------------------
    # ENCODE
    # ------------------------

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode continuous as bin indices and discrete as integer codes."""
        result = df.copy()

        # continuous
        for col in self.continuous_cols:
            # if not self.allow_nan and result[col].isna().any():
            #     raise ValueError(f"Column '{col}' contains NaN values but allow_nan is False.")
            # mask = result[col].isna() # Should always be empty if allow_nan is False

            # result.loc[~mask, col] = pd.cut(
            #     result.loc[~mask, col],
            #     bins=self.bin_edges[col],
            #     labels=False,
            #     right=True,
            #     include_lowest=True,
            # )

            # result.loc[mask, col] = -1
            result[col] = pd.cut(
                result[col],
                bins=self.bin_edges[col],
                labels=False,
                right=True,
                include_lowest=True,
            )

        # discrete
        for col in self.discrete_cols:
            enc = self.discrete_maps[col]["encoder"]
            result[col] = result[col].map(enc)

        result = result.dropna()
        return result.astype("int")

    def encode_item(self, item, col: str) -> int:
        """Encode a single item for a given column."""
        if col in self.continuous_cols:
            if self.allow_nan and pd.isna(item):
                return -1

            edges = self.bin_edges[col]
            for i in range(len(edges) - 1):
                if edges[i] <= item <= edges[i + 1]:
                    return i
            raise ValueError(f"Value {item} out of range for continuous column '{col}'")
        elif col in self.discrete_cols:
            enc = self.discrete_maps[col]["encoder"]
            return enc[item]
        else:
            raise ValueError(f"Column '{col}' not recognized as continuous or discrete")


    # ------------------------
    # DECODE
    # ------------------------

    def _draw_from_bin(self, col: str, idx: int):
        """Sample a continuous value uniformly inside its encoded bin."""
        edges = self.bin_edges[col]
        idx = int(idx)

        if idx < 0 or idx >= len(edges) - 1:
            raise ValueError(f"Bin index {idx} out of range for column '{col}'")

        low, high = edges[idx], edges[idx + 1]

        if low == high:
            return low

        return random.uniform(low, high)


    def decode(self, encoded_df: pd.DataFrame) -> pd.DataFrame:
        """Reconstruct (approximate) original values from encoded data."""
        df = encoded_df.copy()

        # continuous sampling
        for col in self.continuous_cols:
            df[col] = df[col].apply(lambda i: self._draw_from_bin(col, i) if i >= 0 else np.nan)

        # discrete reverse-map
        for col in self.discrete_cols:
            dec = self.discrete_maps[col]["decoder"]
            df[col] = df[col].map(dec)

        return df

    # ------------------------
    # VALIDATION
    # ------------------------

    def validate_df(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        not_encodable_cols = []

        for col in self.continuous_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                not_encodable_cols.append(col)

        for col in self.discrete_cols:
            enc = self.discrete_maps[col]["encoder"]
            if not df[col].isin(enc.keys()).all():
                not_encodable_cols.append(col)

        return (len(not_encodable_cols) == 0), not_encodable_cols


    @staticmethod
    def _fix_edges(edges, values):
        """
        1. Filter out duplicate edges beyond 2
        2. Set duplicate adges to next higher value
        3. Keep only unique edges
        """
        # 1.
        max_dups = 2
        edges = np.round(edges, 12)
        edges = np.sort(edges)

        edges_count = Counter(edges)
        fixed = []
        for edge in edges:
            count = edges_count[edge]
            if count > max_dups:
                if edge not in fixed:
                    fixed.extend([edge] * max_dups)
            else:
                fixed.extend([edge] * count)
            edges_count[edge] = 0

        fixed = np.array(fixed)
        fixed = np.sort(fixed)

        # 2.
        for i in range(1, len(fixed)):
            if fixed[i] <= fixed[i - 1]:
                higher_values = values[values > fixed[i - 1]]
                if len(higher_values) > 0:
                    fixed[i] = higher_values[0]

        # 3.
        fixed = np.unique(fixed)

        return fixed

