from typing import Optional, Tuple
from pydantic.dataclasses import dataclass

@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for feature preprocessing"""

    enabled: bool = True
    scaler_type: Optional[str] = "robust"  # Options: 'standard', 'minmax', 'robust', None
    clip_quantiles: Optional[Tuple[float, float]] = (0.01, 0.99)
    log_transform: Optional[bool] = True

