from typing import Literal
import pandas as pd
import numpy as np
from stannetflow import STANSynthesizer
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import wandb

# disable wandb for this script
wandb.init(
    mode="disabled"
)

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
    return pd.Series(values, name=column_name)

def test_data_categorical(n, time_shift=False):
    dist_1 = {0: 0.5, 1: 0.3, 2: 0.2}
    col_1 = create_column_with_distribution(dist_1, size=n, column_name='1')

    dist_2 = {0: 0.2, 1: 0.7, 2: 0.1}
    col_2 = create_column_with_distribution(dist_2, size=n, column_name='2')

    dist_3 = {0: 0.1, 1: 0.2, 2: 0.7}
    col_3 = create_column_with_distribution(dist_3, size=n, column_name='3')

    # Combine the two columns into a single DataFrame
    df = pd.concat([col_1, col_2, col_3], axis=1)
    return df

def test_data__categorical_conditional_attributes(n, time_shift=False):
    dist_1 = {0: 0.5, 1: 0.3, 2: 0.2}
    col_1 = create_column_with_distribution(dist_1, size=n, column_name='1')

    dist_2 = {0: 0.1, 1: 0.2, 2: 0.7}
    col_2 = create_column_with_distribution(dist_2, size=n, column_name='3')

    col_3 = col_1.map({0: 1, 1: 0, 2: 2}).fillna(col_1)
    # If col_1 == col_3 → 0
    # If col_1 > col_3 → 1
    # If col_1 < col_3 → 2
    col_4 = pd.Series(np.where(col_1 == col_2, 0,
                      np.where(col_1 > col_2, 1, 2)))

    if time_shift:
        col_3 = np.roll(col_3, shift=1)
        col_4 = np.roll(col_4, shift=2)

    # Combine the two columns into a single DataFrame
    df = pd.DataFrame({'col_1': col_1, 'col_2': col_2,'col_3': col_3, 'col_4': col_4}, dtype=int)
    return df


def test_data_continuous(n, time_shift=False):
    # Create a DataFrame with continuous values in a normal distribution
    np.random.seed(42)  # For reproducibility
    data = {
        'col_1': np.random.normal(loc=0.5, scale=0.2, size=n),
        'col_2': np.random.normal(loc=0.3, scale=0.1, size=n),
        'col_3': np.random.normal(loc=0.8, scale=0.05, size=n)
    }
    df = pd.DataFrame(data, dtype=np.float32)

    return df

def test_data_continuous_multiple_gaussians(n, time_shift=False):
    np.random.seed(42)  # For reproducibility

    def mix_gaussians(n, params, weights):
        assert len(params) == len(weights)
        weights = np.array(weights)
        weights = weights / weights.sum()
        counts = (weights * n).astype(int)
        remainder = n - counts.sum()
        counts[0] += remainder  # ensure total adds up to n

        data = np.concatenate([
            np.random.normal(loc=mu, scale=std, size=count)
            for (mu, std), count in zip(params, counts)
        ])
        # Clip to [0, 1] to ensure it's in bounds
        # data = np.clip(data, 0.0, 1.0)
        np.random.shuffle(data)
        return data

    # Choose means and stds so that ~99.7% (±3 std) falls in [0, 1]
    # Example: mean=0.3, std=0.1 → 3σ range: [0.0, 0.6]
    col_1 = mix_gaussians(n, [(0.3, 0.1), (0.7, 0.1)], [0.5, 0.5])
    col_2 = mix_gaussians(n, [(0.2, 0.05), (0.8, 0.05)], [0.7, 0.3])
    col_3 = mix_gaussians(n, [(0.1, 0.03), (0.9, 0.05)], [0.1, 0.9])

    df = pd.DataFrame({
        'col_1': col_1.astype(np.float32),
        'col_2': col_2.astype(np.float32),
        'col_3': col_3.astype(np.float32)
    })

    return df

def test_data_mixed(n, time_shift=False):
    # Create a DataFrame with mixed types: categorical and continuous
    np.random.seed(42)  # For reproducibility

    # Categorical column
    dist_1 = {0: 0.5, 1: 0.3, 2: 0.2}
    col_1 = create_column_with_distribution(dist_1, size=n, column_name='cat_1')

    dist_2 = {0: 0.4, 1: 0.4, 2: 0.2}
    col_2 = create_column_with_distribution(dist_2, size=n, column_name='cat_2')

    # Define Gaussian parameters for each category (keep within [0, 1])
    category_params = {
        0: (0.3, 0.1),
        1: (0.6, 0.05),
        2: (0.8, 0.08)
    }

    # Generate col_3 based on col_1
    col_3_values = np.zeros(n, dtype=np.float32)
    for cat, (mu, std) in category_params.items():
        mask = col_1 == cat
        size_cat = mask.sum()
        samples = np.random.normal(loc=mu, scale=std, size=size_cat)
        # samples = np.clip(samples, 0.0, 1.0)  # ensure values stay in [0, 1]
        col_3_values[mask] = samples

    if time_shift:
        col_3_values = np.roll(col_3_values, shift=1)

    df = pd.DataFrame({
        'cat_1': col_1.astype(np.int32),
        'cat_2': col_2.astype(np.int32),
        'col_3': col_3_values.astype(np.float32),
    })

    return df



class StanTestDataset(Dataset):
    def __init__(self, window_size=3, test_data_function=test_data_mixed, time_shift=False):
        self.window_size = window_size
        self.data = test_data_function(1000, time_shift)  # Generate 1000 rows of test data
        self.column_order = self.data.columns.tolist()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        start = idx - self.window_size
        end = idx + 1  # include current row

        window_df = self.data.iloc[max(0, start):end].copy()

        # Padding if needed
        if len(window_df) < self.window_size + 1:
            padding = pd.DataFrame(0, index=range(self.window_size + 1 - len(window_df)), columns=self.column_order)
            window_df = pd.concat([padding, window_df], ignore_index=True)

        x = torch.tensor(window_df.values)
        y = x[-1]

        # Check for NaN values

        return x, y


class StanFlowGenerator(STANSynthesizer):
    def __init__(self, dim_in=3, categorical_columns={0: 3, 1: 3}):

        super().__init__(
            dim_in=dim_in,
            dim_window=3,
            categorical_columns=categorical_columns,
            learning_mode='B',
            arch_mode='A',
            execute_order=list(range(dim_in)),
        )


    def batch_fit(self, train_loader, epochs: int = 10):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for epoch in range(epochs):
            total_loss = 0.0
            num_batches = 0

            for step, (batch_X, batch_y) in tqdm(enumerate(train_loader), desc=f"Epoch {epoch}", total=len(train_loader)):
                minibatch = batch_X.view(-1, self.dim_window+1, self.dim_in).to(torch.float32).to(device)
                step_losses = []

                for col_i in self.execute_order:
                    # print('training', col_i)
                    model = self.models[col_i]
                    optimizer = self.optimizers[col_i]
                    y_ = self._get_variable_i(batch_y, col_i).to(device)

                    optimizer.zero_grad()
                    loss = model.loss(minibatch, y_, bin_type=True).mean()
                    loss.backward()
                    # print(col_i, loss)

                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                    optimizer.step()
                    step_losses.append(loss.item())

                total_loss += sum(step_losses)
                num_batches += 1

                if (step + 1) % 10 == 0:
                    average_loss = sum(step_losses) / num_batches
                    logging_data = {f"train/{col_i}_loss": loss for col_i, loss in zip(self.execute_order, step_losses)}
                    logging_data.update({
                        "train/average_loss": average_loss,
                    })
                    wandb.log(logging_data)
                    
            logging_data = {}
            for col_i in sorted(self.execute_order):
                scheduler = self.schedulers[col_i]
                scheduler.step()
                logging_data[f"train/{col_i}_loss_ges"] = self.models[col_i].get_batch_loss()
                # self._save_model(col_i, epoch, self.models[col_i])
                self.models[col_i].batch_reset()

            logging_data.update({
                "epoch": epoch,
                "train/total_loss": total_loss / num_batches,
            })

            wandb.log(logging_data)

            with torch.no_grad():
                self.sample(5)

    def sample_(self, flow_label=None):
        with torch.no_grad():
            p_samp = torch.zeros(((self.dim_window+1), self.dim_in))

            # Flow Label setzen, falls gegeben
            flow_label_idx = self.col_to_idx["flow_label"]
            if flow_label is not None:
                flow_label_value = self.processors["flow_label"].transform(
                    np.array(flow_label).reshape(1, -1)
                ).item()
                p_samp[-1, flow_label_idx] = flow_label_value

            gen_buff = []
            fixed_flow_label = None
            fixed_is_tcp = None

            while p_samp[-1, :][self.col_to_idx["is_last_package"]] != 1:
                for col_i in self.execute_order:
                    # Flow Label und is_tcp nach der ersten Generierung fixieren
                    if col_i == self.col_to_idx["flow_label"]:
                        if fixed_flow_label is not None:
                            sample_i = fixed_flow_label
                        else:
                            if flow_label is not None:
                                sample_i = flow_label_value
                            else:
                                sample_i, _ = self.models[col_i].sample(p_samp)
                            fixed_flow_label = sample_i
                        p_samp[-1, col_i] = sample_i

                    elif col_i == self.col_to_idx["is_tcp"]:
                        if fixed_is_tcp is not None:
                            sample_i = fixed_is_tcp
                        else:
                            sample_i, _ = self.models[col_i].sample(p_samp)
                            fixed_is_tcp = sample_i
                        p_samp[-1, col_i] = sample_i

                    else:
                        sample_i, _ = self.models[col_i].sample(p_samp)
                        p_samp[-1, col_i] = sample_i

                gen_item = p_samp[-1, :].clone()
                gen_buff.append(gen_item)

                p_samp = torch.cat((p_samp[1:, :], torch.zeros(1, self.dim_in)), 0)

            gen_buff = torch.stack(gen_buff, 0).view(-1, self.dim_in)

        return gen_buff

    def set_verbose(self, verbose):
        self.verbose = verbose

        for model_i in self.models.values():
            model_i.verbose = verbose


class TestSettings:
    def __init__(self, dim_in: int = 3, categorical_columns: dict = {0: 3, 1: 3}, test_data_type: Literal['categorical', 'categorical_conditional', 'continuous', 'continuous_multiple_gaussians', 'mixed'] = 'categorical', time_shift: bool = False):
        # Stan Settings
        self.dim_in = dim_in
        self.categorical_columns = categorical_columns

        # Test data settings
        self.time_shift = time_shift
        self.test_data_function = {
            'categorical': test_data_categorical,
            'categorical_conditional': test_data__categorical_conditional_attributes,
            'continuous': test_data_continuous,
            'continuous_multiple_gaussians': test_data_continuous_multiple_gaussians,
            'mixed': test_data_mixed
        }[test_data_type]

    def excecute_test(self):
        dataset = StanTestDataset(window_size=3, test_data_function=self.test_data_function, time_shift=self.time_shift)
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        generator = StanFlowGenerator(dim_in=self.dim_in, categorical_columns=self.categorical_columns)
        generator.set_verbose(False)


        generator.batch_fit(train_loader, epochs=50)

        # Sample from the generator
        generator.set_verbose(True)
        generator.sample(20)


if __name__ == "__main__":
    test_settings = {
        'categorical': TestSettings(dim_in=3, categorical_columns={0: 3, 1: 3, 2: 3}, test_data_type='categorical', time_shift=False),
        'categorical_conditional': TestSettings(dim_in=4, categorical_columns={0: 3, 1: 3, 2: 3, 3: 3}, test_data_type='categorical_conditional', time_shift=False),
        'continuous': TestSettings(dim_in=3, categorical_columns={}, test_data_type='continuous', time_shift=False),
        'continuous_multiple_gaussians': TestSettings(dim_in=3, categorical_columns={}, test_data_type='continuous_multiple_gaussians', time_shift=False),
        'mixed': TestSettings(dim_in=3, categorical_columns={0: 3, 1: 3}, test_data_type='mixed', time_shift=False),
        'categorical_conditional_time_shift': TestSettings(dim_in=4, categorical_columns={0: 3, 1: 3, 2: 3, 3: 3}, test_data_type='categorical_conditional', time_shift=True),
        'mixed_time_shift': TestSettings(dim_in=3, categorical_columns={0: 3, 1: 3}, test_data_type='mixed', time_shift=True),
    }

    for test_name, settings in test_settings.items():
        wandb.init(
            project="stan_flow_generator",
            name=test_name,
        )
        print("=" * 50)
        print(f"Running test: {test_name}")
        settings.excecute_test()
        print(f"Test {test_name} completed.\n")

        wandb.finish()
    # t = TestSettings(dim_in=4, categorical_columns={0: 3, 1: 3, 2: 3, 3: 3}, test_data_type='categorical_conditional', time_shift=True)
    # t.excecute_test()

