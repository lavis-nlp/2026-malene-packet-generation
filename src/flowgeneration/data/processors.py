from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class PreProcessor(ABC):
    @abstractmethod
    def transform(self, values: pd.Series) -> pd.Series:
        pass


class LogTransform(PreProcessor):
    def transform(self, values: pd.Series) -> pd.Series:
        np_values = np.array(values)
        np_log = np.log(np_values, out=np.zeros_like(np_values, dtype=np.float64), where=np_values > 0)
        return pd.Series(np_log)


class ClipQuantilesTransform(PreProcessor):

    def __init__(self, lower_quantile: float, upper_quantile: float):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def transform(self, values: pd.Series) -> pd.Series:
        return values.clip(*values.quantile(self.quantiles).values)

    @property
    def quantiles(self):
        return (self.lower_quantile, self.upper_quantile)


class StandardizeTransform(PreProcessor):

    def __init__(self):
        self._scaler = MinMaxScaler()

    def transform(self, values: pd.Series) -> pd.Series:
        return pd.Series(self._scaler.fit_transform(values.values.reshape(-1, 1)).flatten())
