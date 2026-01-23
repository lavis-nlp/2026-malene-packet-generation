from struct import pack
from typing import List, Optional
import warnings
from stannetflow import STANSynthesizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from flowgeneration.evaluation.domain_knowledge.domain_knowledge import DomainKnowledgeTest
from flowgeneration.flow_summary.flow_summary import create_flow_summaries_direct
from flowgeneration.generation.stan.preprocessor import StanDataset
import pandas as pd
import torch
import wandb
import time
import numpy as np
import warnings

# warnings.filterwarnings(
#     "ignore",
#     message=".*X has feature names, but OrdinalEncoder was fitted without feature names.*"
# )
#
# warnings.filterwarnings(
#     "ignore",
#     message=".*X has feature names, but MinMaxScaler was fitted without feature names.*"
# )

LOG_INTERVAL = 10
class StanFlowGenerator(STANSynthesizer):
    def __init__(self, dataset: StanDataset, excecute_order: Optional[List[str]] = None):
        if excecute_order is None:
            # self.execute_order_verbal = ["is_client", "package_length", "flow_label", "package_count", "time_diff", "is_last_package", "tcp_flags", "is_tcp"] # TODO: Change order
            self.execute_order_verbal = ["flow_label", "is_tcp", "package_count", "is_client", "tcp_flags", "package_length", "time_diff", "is_last_package"]
        else:
            self.execute_order_verbal = excecute_order
        
        col_to_idx, continuous_idxs, categorical_info = dataset.get_metadata()
        self.processors = dataset.get_processors()
        self.col_to_idx = col_to_idx
        self.idx_to_col = {v: k for k, v in col_to_idx.items()}
        self.execute_order = [col_to_idx[col] for col in self.execute_order_verbal]
        # self.categorical_columns_verbal = 
        print(self.execute_order_verbal)
        print(categorical_info)
        print({self.idx_to_col[k]: v for k, v in categorical_info.items()})

        # init super
        super().__init__(
            dim_in=len(self.execute_order_verbal),
            dim_window=dataset.window_size,
            discrete_columns=[],
            categorical_columns=categorical_info,
            execute_order=[col_to_idx[col] for col in self.execute_order_verbal],
            learning_mode='B',
            arch_mode='A',
        )

        for col_i in categorical_info.keys():
            print(f"Column {self.idx_to_col[col_i]}: {self.models[col_i].dec_network}")

    def batch_fit(self, train_loader, epochs: int = 10):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wandb.init(project="stan_flow_generator")

        # Validate before training
        logging_data = self.validate(num_gen_samples=1000)
        logging_data.update({
            "epoch": -1,
            "train/total_loss": 0.0,
        })
        wandb.log(logging_data)

        for epoch in range(epochs):
            total_loss = 0.0
            num_batches = 0

            for step, (batch_X, batch_y) in tqdm(enumerate(train_loader), desc=f"Epoch {epoch}", total=len(train_loader)):
                minibatch = batch_X.view(-1, self.dim_window+1, self.dim_in).to(device)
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

                    for p in model.parameters():
                        p.data.clamp_(-10, 10)
                    
                    step_losses.append(loss.item())

                    # Validate eevery 0.2 epochs
                    if step != 0 and step % int(len(train_loader) * 0.2) == 0:
                        validation_results = self.validate(num_gen_samples=1000)
                        wandb.log(validation_results)
                        

                total_loss += sum(step_losses)
                num_batches += 1

                if (step + 1) % LOG_INTERVAL == 0:
                    average_loss = sum(step_losses) / num_batches
                    logging_data = {f"train/{self.idx_to_col[col_i]}_loss": loss for col_i, loss in zip(self.execute_order, step_losses)}
                    logging_data.update({
                        "train/average_loss": average_loss,
                    })
                    wandb.log(logging_data)
                    
            logging_data = {}
            for col_i in sorted(self.execute_order):
                scheduler = self.schedulers[col_i]
                scheduler.step()
                logging_data[f"train/{self.idx_to_col[col_i]}_loss_ges"] = self.models[col_i].get_batch_loss()
                self._save_model(col_i, epoch, self.models[col_i])
                self.models[col_i].batch_reset()

            logging_data.update({
                "epoch": epoch,
                "train/total_loss": total_loss / num_batches,
            })

            val_results = self.validate(num_gen_samples=1000)
            logging_data.update(val_results)

            wandb.log(logging_data)
    wandb.finish()
    
    def _post_process(self, data):
        """
        Post-process the generated data to match the original dataset format.
        """
        df = pd.DataFrame(data, columns=list(self.col_to_idx.keys()))

        for col in self.execute_order_verbal:
            processor = self.processors.get(col)
            if processor is not None:
                try:
                    df[col] = processor.inverse_transform(df[[col]]).ravel()
                except Exception as e:
                    print(f"Error in inverse transform for column '{col}': {e}")
                    # Fallback: use inverse transform on dummy zeros
                    df[col] = processor.inverse_transform(np.zeros((df.shape[0], 1))).ravel()

        # Ensure no infinite or NaN values
        df.replace([np.inf, -np.inf, np.nan], 0, inplace=True)


        rename_dict = {
            "package_length": "frame.len",
            "time_diff": "frame.time_epoch",
            "tcp_flags": "tcp.flags"
        }
        df.rename(columns=rename_dict, inplace=True)

        if "frame.time_epoch" in df.columns:
            df["frame.time_epoch"] = df["frame.time_epoch"].cumsum()

            max_timestamp = 1e6  # Adjust as needed
            df["frame.time_epoch"] = np.minimum(df["frame.time_epoch"], max_timestamp)


        return df
    # def _post_process(self, data):
    #     """
    #     Post-process the generated data to match the original dataset format.
    #     """
    #     # Convert the generated data to a DataFrame
    #     df = pd.DataFrame(data, columns=self.execute_order_verbal)
    #
    #     df.rename(columns={self.idx_to_col[i]: col for i, col in enumerate(self.execute_order_verbal)}, inplace=True)
    #     print(df)
    #
    #     # Apply the inverse transformations for each column
    #     for col, processor in self.processors.items():
    #         if processor is not None:
    #             # Apply inverse transformation
    #             item = df[[col]]
    #             try:
    #                 df[col] = processor.inverse_transform(item).ravel()
    #             except Exception as e:
    #                 print(f"Error in inverse transform for column {col}: {e}")
    #                 # If inverse transform fails, use 0 as a fallback
    #                 df[col] = processor.inverse_transform(np.zeros((item.shape[0], 1))).ravel()
    #     # Convert column numbers back to original names
    #     # Ensure the DataFrame has the same order as the original dataset
    #     df = df[self.execute_order_verbal]
    #
    #     rename_dict = {
    #         "package_length": "frame.len",
    #         "time_diff": "frame.time_epoch",
    #         "tcp_flags": "tcp.flags"
    #     }
    #     df.rename(columns=rename_dict, inplace=True)
    #
    #     # Accumulate the time_diff column
    #     df["frame.time_epoch"] = df["frame.time_epoch"].cumsum()
    #
    #     return df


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
            packet_count = 0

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

                    elif col_i == self.col_to_idx["package_count"]:
                        if packet_count >= 0:
                            sample_i = self.processors["package_count"].transform(
                                np.array([packet_count]).reshape(1, -1)
                            ).item()
                        else:
                            sample_i, _ = self.models[col_i].sample(p_samp)
                            packet_count = int(sample_i.item())
                        p_samp[-1, col_i] = sample_i

                    else:
                        sample_i, _ = self.models[col_i].sample(p_samp)
                        p_samp[-1, col_i] = sample_i
                    
                    # print(f"Sampled {self.idx_to_col[col_i]}: {sample_i}")

                gen_item = p_samp[-1, :].clone()
                gen_buff.append(gen_item)

                p_samp = torch.cat((p_samp[1:, :], torch.zeros(1, self.dim_in)), 0)
                if gen_buff[-1][self.col_to_idx["is_last_package"]] == 1:
                    break

            gen_buff = torch.stack(gen_buff, 0).view(-1, self.dim_in)

            # Postprocess
            gen_buff = self._post_process(gen_buff.numpy())

        return gen_buff

    def validate(self, num_gen_samples: int = 1000):
        """
        Validate the generator by generating samples and validating them with multiple checks.
        """
        generated_flows = []
        for _ in tqdm(range(num_gen_samples), desc="Generating samples"):
            generated_data = self.sample_()
            generated_flows.append(generated_data)

        flow_summaries = create_flow_summaries_direct(generated_flows)

        domain_knowledge_evaluator = DomainKnowledgeTest()
        results = domain_knowledge_evaluator.eval(flow_summaries)

        results = {f"val/{k}": v for k, v in results.items()}

        # Add 5 samples to the results as wandb table
        for i, flow in enumerate(generated_flows[:5]):
            table = wandb.Table(dataframe=flow)
            results[f"val/sample_{i}"] = table

        return results


        

# Features for model:
# - is_client
# - package_length
# - flow_label
# - package_count
# - time_diff
# - is_last_package
# - tcp_flags
# - is_tcp

if __name__ == "__main__":
    # Example usage
    dataset = StanDataset("../data/stan/train/metadata.csv", combined_file="../data/stan/train/combined.csv", window_size=3, preload=True)
    dataloader = DataLoader(
        dataset, 
        batch_size=32, 
        shuffle=True,
        num_workers=8,
        # pin_memory=True,
        # persistent_workers=True,
        prefetch_factor=2,
    )
    print("Dataset loaded")

    generator = StanFlowGenerator(dataset)
    # input("Press Enter to start training...")

    print(generator.processors["flow_label"].categories_)
    print("Generator initialized")
    generator.batch_fit(dataloader, epochs=1000)
    print("Model trained")
    generator.load_model("ep9")

    while(True):
        generated_data = generator.sample_()
        print(generated_data)
        input()

# TODO:
# - Change model with clipping (currently not permanent)
