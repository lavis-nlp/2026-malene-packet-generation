import multiprocessing
import os
import time
import matplotlib
from torch.utils.data.dataset import random_split

matplotlib.use('Agg')  # Use a non-GUI backend

from typing import List, Optional
import wandb
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Config
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from multiprocessing import Pool, cpu_count

from flowgeneration.evaluation.analyze_data import count_attributes
from flowgeneration.evaluation.domain_knowledge.domain_knowledge import (
    DomainKnowledgeTest,
)
from flowgeneration.flow_summary.flow_summary import create_flow_summaries_direct
from flowgeneration.generation.gpt.model import PackageGPT
from flowgeneration.generation.gpt.processor import (
    MultiDataFrameDataset,
    TabularFeatureProcessor,
    load_processor_and_dataset,
    make_collate_fn,
    split_dataset,
)
import flowgeneration.generation.gpt.config as CONFIG
from flowgeneration.evaluation.classification.random_forest import RandomForestEvaluator
from flowgeneration.generation.gpt.sampling import beam_search_with_sampling


def train_model(
    model: PackageGPT,
    dataset_train,
    dataset_val,
    processor,
    generate=True,
    epochs=50,
    batch_size=8,
    lr=1e-4,
    device=None,
    save_path="model_checkpoint.pt",
    validate_every=1,
    num_samples_generate=1000,
    verbose=True,
):

    wandb.init(
        project="packagegpt",
        config={
            key.lower(): getattr(CONFIG, key)
            for key in dir(CONFIG)
            if key.isupper() and not key.startswith("__")
        },
    )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    collate_fn = make_collate_fn(processor)
    dataloader_train = DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        # prefetch_factor=2,
        pin_memory=True,
        # persistent_workers=True,
    )

    dataloader_val = DataLoader(
        dataset_val,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Create histograms of real data distributions
    log_data = {}

    if generate:
        log_data.update(create_plots(
            dataset_train, processor=processor, prefix="real/"
        ))
        log_data.update(validate_model_generation(
            model=model, val_dataset=dataset_val, num_samples=num_samples_generate, device=device
        ))

    best_val_loss, loss_dict = validate_loss(dataloader=dataloader_val, device=device, verbose=verbose)
    log_data.update(loss_dict)

    log_data.update({"epoch": 0})
    wandb.log(log_data)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        if verbose:
            pbar = tqdm(dataloader_train, desc=f"Epoch {epoch + 1}/{epochs}")
        else:
            pbar = dataloader_train

        for batch in pbar:
            inputs, mask = batch
            inputs, mask = inputs.to(device), mask.to(device)

            optimizer.zero_grad()
            output = model(inputs, mask)
            loss, losses = model.compute_loss(output, inputs)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            log_data = {"train/loss_ges": loss.item()}
            log_data.update({f"train/loss_{col}": val for col, val in losses.items()})

            wandb.log(log_data)

        avg_loss = running_loss / len(dataloader_train)
        if verbose:
            print(f"Epoch {epoch+1} complete. Avg loss: {avg_loss:.4f}")

        log_data = {"train/avg_loss": avg_loss, "epoch": epoch + 1}



        if epoch % validate_every == 0:
            model.eval()
            val_loss, loss_dict = validate_loss(dataloader=dataloader_val, device=device, verbose=verbose)
            log_data.update(loss_dict)

            if generate:
                log_data.update(validate_model_generation(
                    model=model, val_dataset=dataset_val, num_samples=num_samples_generate, device=device
                ))

            best_val_loss = save_model_conditional(
                    model=model,
                    processor=processor,
                    best_val_loss=best_val_loss,
                    new_val_loss=val_loss,
                    path=save_path,
            )

        wandb.log(log_data)

    wandb.finish()

def run_validation(
    dataset_val,
    processor,
    device=None,
    save_path="model_checkpoint.pt",
    num_samples_generate=1000,
    verbose=True,
    generated_save_path: Optional[str]=None,
):
    wandb.init(
        project="packagegpt eval",
        config={
            key.lower(): getattr(CONFIG, key)
            for key in dir(CONFIG)
            if key.isupper() and not key.startswith("__")
        },
    )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load(save_path)
    model.to(device)
    model.eval()

    wandb.log(validate_model_generation(
        model=model,
        val_dataset=dataset_val,
        num_samples=num_samples_generate,
        device=device,
        generated_save_path=generated_save_path,
    ))

    wandb.finish()


def save_model_conditional(model, processor, best_val_loss, new_val_loss, path):
    if best_val_loss <= new_val_loss:
        return best_val_loss
    
    dir_name = os.path.dirname(path)
    os.makedirs(dir_name, exist_ok=True)

    model_path = os.path.join(dir_name, "gpt_model.pth")
    processor_path = os.path.join(dir_name, "gpt_processor.pkl")

    torch.save(model.state_dict(), model_path)
    
    with open(processor_path, 'wb') as f:
        pickle.dump(processor, f)

    print("Saved model to", path)

    return new_val_loss

def load(path):
    model_path = os.path.join(path, "gpt_model.pth")
    processor_path = os.path.join(path, "gpt_processor.pkl")
    
    with open(processor_path, 'rb') as f:
        processor = pickle.load(f)

    config = create_config()
    model = PackageGPT(
        input_dim=processor.total_dim, config=config, processor=processor
    )
    model.load_state_dict(torch.load(model_path, weights_only=True))

    return model, processor

def save_flows(flow_list: List[pd.DataFrame], save_path: str):
    dir_name = os.path.dirname(save_path)
    os.makedirs(dir_name, exist_ok=True)

    for i, flow in enumerate(flow_list):
        flow_path = os.path.join(dir_name, f"generated_{i}.csv")
        flow.to_csv(flow_path, index=False)

@torch.no_grad()
def validate_model_generation(model, val_dataset, num_samples=10, device="cuda", 
    generated_save_path: Optional[str]=None,
                              ):
    model.eval()
    if CONFIG.N_PROCESSES > 1:
        print(f"Using {CONFIG.N_PROCESSES}. processes")
        generated_flows = generate_flows_beam_search_multiproc(model, num_samples=num_samples, device=device, n_processes=CONFIG.N_PROCESSES)
    else:
        print("Using single process")
        generated_flows = generate_flows_beam_search(model, num_samples=num_samples, device=device)



    results = {}

    results.update(
        create_plots(generated_flows, prefix="val/")
    )

    # Format generated flows for summary statistics
    generated_flows = [format_generated_flow(flow) for flow in generated_flows]
    if generated_save_path is not None:
        save_flows(generated_flows, generated_save_path)

    val_data = [format_generated_flow(flow) for flow in val_dataset.get_all_unprocessed()]

    # Create summary statistics for flows
    flow_summaries_generated = create_flow_summaries_direct(generated_flows)
    labels_generated = [[df["flow_label"][0]] for df in generated_flows]
    # print("List type:", type(labels_generated))
    # print("Item type:", type(labels_generated[0][0]))

    flow_summaries_val = create_flow_summaries_direct(val_data)
    labels_val = [[df["flow_label"][0]] for df in val_data]

    # Domain-specific evaluation
    domain_knowledge_evaluator = DomainKnowledgeTest()
    results.update(domain_knowledge_evaluator.eval(flow_summaries_generated))

    random_forest_evaluator = RandomForestEvaluator()
    results_rf = random_forest_evaluator.eval(
        X_train=flow_summaries_generated,
        y_train=labels_generated,
        X_test=flow_summaries_val,
        y_test=labels_val,
    )
    results_rf.pop("per_class", None)
    results.update(results_rf)


    # Rename keys to include "val/" for wandb
    results = {f"val/{k}": v for k, v in results.items()}

    # # Log a few example flows to wandb as tables
    for i, flow in enumerate(generated_flows[:5]):
    #     table = wandb.Table(dataframe=flow)
    #     results[f"val/sample_{i}"] = table
        print(flow)

    return results

@torch.no_grad()
def validate_loss(dataloader, device, verbose=True):
    total_loss = 0.0
    total_losses = {}
    num_batches = 0

    if verbose:
        pbar = tqdm(dataloader, desc="Validate")
    else:
        pbar = dataloader

    for batch in pbar:
        inputs, mask = batch
        inputs, mask = inputs.to(device), mask.to(device)

        output = model(inputs, mask)
        loss, losses = model.compute_loss(output, inputs)

        total_loss += loss.item()
        num_batches += 1

        for key, val in losses.items():
            if key not in total_losses:
                total_losses[key] = 0.0
            total_losses[key] += val

    avg_loss = total_loss / num_batches
    avg_losses = {f"val/{key}": val / num_batches for key, val in total_losses.items()}
    avg_losses["val/avg_loss"] = avg_loss

    return avg_loss, avg_losses



def generate_flows_beam_search(model, device="cuda", num_samples=10, use_tqdm=False):
    def model_fn(sequence_tensor):
        # Convert sequence to tensor and move to device
        # print(f"Sequence Tensor shape: {sequence_tensor.shape}")
        # Get model outputs
        last_hidden = model(sequence_tensor)[:, -1:, :]
        logits = model.get_attributes_logits(last_hidden)
        return logits

    start_sequence = model.processor.get_start_token().to(device)

    num_batches = (num_samples + CONFIG.BATCH_SIZE_GENERATION - 1) // CONFIG.BATCH_SIZE_GENERATION

    generated_flows = []
    print(f"Generating {num_samples} flows.")
    if use_tqdm:
        iter = tqdm(range(num_batches), desc="Generating flows with beam search")
    else:
        iter = range(num_batches)

    for i in iter:
        start_time = time.time()
        batch_size = min(num_samples - i * CONFIG.BATCH_SIZE_GENERATION, CONFIG.BATCH_SIZE_GENERATION)
        # print("Batch size:", batch_size)
        flows = beam_search_with_sampling(
            model_fn=model_fn,
            initial_sequence=start_sequence,
            cont_cols_max_classes=[n for n in model.processor.cat_dims.values()],
            processor=model.processor,
            beam_width=CONFIG.BEAM_WIDTH,
            return_only_best_sequence=True,
            # max_len=50,
            max_len=CONFIG.GPT_N_POSITIONS-2,
            temperature=CONFIG.TEMPERATURE,
            top_k=CONFIG.TOP_K,
            top_p=CONFIG.TOP_P,
            alpha=CONFIG.ALPHA,
            batch_size=batch_size,
            n_workers=CONFIG.N_WORKERS,
        )
        # print("unprocessed flow", flow)
        flows = [model.processor.inverse_transform(flow.cpu().numpy()) for flow in flows]
        generated_flows.extend(flows)

        end_time = time.time()
        if not use_tqdm:
            elapsed_time = end_time - start_time
            iter_left = num_batches - i - 1
            time_left_approx = iter_left * elapsed_time
            print(f"Finished itertion {i+1}/{num_batches} with batch size of {batch_size}. Elapsed time: {elapsed_time/60:.2f} min. Approximate time left: {time_left_approx/60:.2f} min.")

    return generated_flows

def _worker_generate(args):
    model, device, num_samples, beam_width = args

    return generate_flows_beam_search(
        model=model,
        device=device,
        num_samples=num_samples,
    )

def generate_flows_beam_search_multiproc(model, device="cuda", num_samples=100, n_processes=None):
    if n_processes is None:
        n_processes = max(1, cpu_count() - 1)

    # Split work across processes
    samples_per_proc = num_samples // n_processes
    remainder = num_samples % n_processes
    tasks = [samples_per_proc + (1 if i < remainder else 0) for i in range(n_processes)]

    args_list = [(model, device, n) for n in tasks if n > 0]

    with Pool(processes=n_processes) as pool:
        results = pool.map(_worker_generate, args_list)

    # Flatten results
    generated_flows = [flow for sublist in results for flow in sublist]
    return generated_flows

def format_generated_flow(df):
    # Ensure no infinite or NaN values
    df.replace([np.inf, -np.inf, np.nan], 0, inplace=True)

    rename_dict = {
        "package_length": "frame.len",
        "tcp_flags": "tcp.flags",
    }
    df.rename(columns=rename_dict, inplace=True)

    max_timestamp = 1e6  # Adjust as needed
    df["time_diff"] = df["time_diff"].clip(0, max_timestamp)
    df["frame.time_epoch"] = df["time_diff"].cumsum()

    return df

def create_plots(flows: List[pd.DataFrame] | Dataset, processor: Optional[TabularFeatureProcessor] = None, prefix: str = "val/"):

    def create_single_plot(attr, counter):
        expanded_values = []
        for val, count in counter.items():
            expanded_values.extend([val] * count)  # repeat each value based on count

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.set_title(f"{attr} Distribution")

        if is_numerical(expanded_values):
            ax.hist(expanded_values, bins=20, color='skyblue', edgecolor='black')
            ax.set_xlabel(attr)
            ax.set_ylabel("Frequency")
        else:
            sorted_items = sorted(counter.items(), key=lambda x: str(x[0]))
            str_keys = [str(k) for k, _ in sorted_items]
            values = [v for _, v in sorted_items]
            ax.bar(str_keys, values, color='salmon', edgecolor='black')
            ax.set_xlabel("Category")
            ax.set_ylabel("Count")
            ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        result = wandb.Image(fig)
        plt.close(fig)
        return result 

    flows_list = []
    if isinstance(flows, Dataset):
        assert processor is not None, "Processor must be provided when using Dataset"
        # Convert Dataset to DataFrame with processor
        for flow in flows:
            flow_df = processor.inverse_transform(flow.numpy())
            flows_list.append(flow_df)
    else:
        # Assume flows is a list of DataFrames
        flows_list = flows

    flow_level_attributes, packet_level_attributes = count_attributes(flows_list)

    plots = {}

    # Flatten and prepare flow-level histograms
    for attr, counter in flow_level_attributes.items():
        plots[f"{prefix}flow/{attr}"] = create_single_plot(attr, counter)

    # Flatten and prepare packet-level histograms
    for attr, counter in packet_level_attributes.items():
        plots[f"{prefix}packet/{attr}"] = create_single_plot(attr, counter)

    return plots
    
def is_numerical(values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)

def create_config():
    config = GPT2Config(
        vocab_size=1,
        n_positions=CONFIG.GPT_N_POSITIONS,
        n_embd=CONFIG.GPT_N_EMBD,
        n_layer=CONFIG.GPT_N_LAYER,
        n_head=CONFIG.GPT_N_HEAD,
    )
    return config

# def split_dataset(dataset: MultiDataFrameDataset, train_size: int | float, seed=None):
#     generator = None
#     if seed is not None:
#         generator = torch.Generator().manual_seed(seed)
#
#     if isinstance(train_size, int):
#         val_size = len(dataset) - train_size
#     else:
#         val_size = 1 - train_size
#
#     assert val_size > 0, "Train size must be lower than the dataset size"
#
#     train_split, val_split = random_split(dataset=dataset, lengths=[train_size, val_size], generator=generator)
#
#     return train_split, val_split

if __name__ == "__main__":
    if CONFIG.N_PROCESSES > 1:
        multiprocessing.set_start_method("spawn", force=True)

    processor, dataset = load_processor_and_dataset(
        index_file=CONFIG.INDEX_FILE,
        cat_cols=CONFIG.CAT_COLS,
        cont_cols=CONFIG.CONT_COLS,
        random_start_token=CONFIG.RANDOM_START_TOKEN,
        preload=CONFIG.PRELOAD,
        bin_cont_values=CONFIG.BIN_CONT_VALUES,
        limit_data=CONFIG.LIMIT_DATA,
        max_flow_length=CONFIG.GPT_N_POSITIONS,
    )

    print(dataset[0])

    train_dataset, val_dataset = split_dataset(dataset=dataset, train_size=0.8, seed=42)
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}.")

    config = create_config()
    model = PackageGPT(
        input_dim=processor.total_dim, config=config, processor=processor
    )

    train_model(
        model=model,
        dataset_train=train_dataset,
        dataset_val=val_dataset,
        processor=processor,
        epochs=CONFIG.EPOCHS,
        batch_size=CONFIG.BATCH_SIZE,
        lr=CONFIG.LR,
        validate_every=CONFIG.VALIDATE_EVERY,
        num_samples_generate=CONFIG.NUM_SAMPLES_GENERATE,
        verbose=True,
        generate=CONFIG.GENERATE_IN_TRAINING,
        save_path=CONFIG.MODEL_PATH,
    )

    run_validation(
        dataset_val=val_dataset,
        processor=processor,
        # num_samples_generate=CONFIG.NUM_SAMPLES_GENERATE,
        num_samples_generate=len(train_dataset),
        # num_samples_generate=200000,
        verbose=True,
        save_path=CONFIG.MODEL_PATH,
        device="cuda",
        generated_save_path="/data/hiwi/hschw001/data/generated/",
    )
