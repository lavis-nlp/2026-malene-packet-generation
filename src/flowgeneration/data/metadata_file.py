import pandas as pd
from typing import Dict, List, Optional


def create_metadata_generation(
    filepaths_generated: List[str],
    filepaths_original: List[str],
    labels: List[str],
    additional_info: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Create a metadata DataFrame for generated and original flow files.

    Args:
        filepaths_generated (List[str]): List of file paths to generated flow files.
        filepaths_original (List[str]): List of corresponding file paths to original flow files.
        labels (List[str]): List of labels corresponding to each flow file.
        additional_info (Dict): Additional corresponding information to include in the metadata.

    Returns:
        pd.DataFrame: A DataFrame containing the metadata.
    """
    # Checks
    len_generated = len(filepaths_generated)
    if len(filepaths_original) != len_generated or len(labels) != len_generated:
        raise ValueError("All input lists must have the same length.")

    if additional_info is not None:
        for key in additional_info.keys():
            if len(additional_info[key]) != len_generated:
                raise ValueError(
                    f"Additional info for key '{key}' must have the same length as other input lists."
                )

    data = {
        "generated_flow_path": filepaths_generated,
        "original_flow_path": filepaths_original,
        "label": labels,
    }
    if additional_info is not None:
        data.update(additional_info)

    metadata_df = pd.DataFrame(data)
    return metadata_df

