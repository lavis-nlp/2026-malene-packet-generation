import pandas as pd
import numpy as np

def create_column_with_distribution(distribution_dict, size, column_name='values'):
    """
    Creates a pandas DataFrame column with values distributed according to distribution_dict.

    Parameters:
    - distribution_dict (dict): A dictionary where keys are the items and values are their probabilities.
    - size (int): The number of rows in the DataFrame.
    - column_name (str): The name of the column.

    Returns:
    - pd.DataFrame: A DataFrame with one column having the desired distribution.
    """
    s = sum(distribution_dict.values())
    if not np.isclose(s, 1.0):
        raise ValueError("Probabilities must sum to 1.", s)
    
    items = list(distribution_dict.keys())
    probabilities = list(distribution_dict.values())
    
    values = np.random.choice(items, size=size, p=probabilities)
    return pd.DataFrame({column_name: values})

dist_1 = {0: 0.5, 1: 0.3, 2: 0.2}
col_1 = create_column_with_distribution(dist_1, size=1000, column_name='1')

dist_2 = {0: 0.2, 1: 0.5, 2: 0.1}
col_2 = create_column_with_distribution(dist_2, size=1000, column_name='2')

# Combine the two columns into a single DataFrame
df = pd.concat([col_1, col_2], axis=1)

print(df.head())
