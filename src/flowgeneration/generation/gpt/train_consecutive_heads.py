import time
import matplotlib

from flowgeneration.generation.gpt.utils import create_config, create_plots, format_generated_flow, save_flows, save_model_conditional, validate_generated_flows
from flowgeneration.generation.gpt.train_utils import load_model_and_processor

matplotlib.use('Agg')  # Use a non-GUI backend

from typing import Callable, List, Optional
import wandb
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from flowgeneration.generation.gpt.model import PackageGPTBase, PackageGPTConsecutiveHeads
from flowgeneration.generation.gpt.processor import (
    MultiDataFrameDataset,
    load_processor_and_dataset,
    make_collate_fn,
    split_dataset,
)
import flowgeneration.generation.gpt.config as CONFIG

# TODO: Combine both trainingsfiles

def train_model(
    model: PackageGPTBase,
    dataset_train: MultiDataFrameDataset,
    dataset_val: MultiDataFrameDataset,
    processor,
    generation_method: Optional[Callable[[PackageGPTBase, str, int, bool], List[pd.DataFrame]]]=None,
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
    if generate:
        assert generation_method is not None, "Generation method must not be None, if generate is set to True."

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
        print("Creating plots from trainingsdata. This might take a while ...")
        log_data.update(create_plots(
            dataset_train.get_all_unprocessed(), processor=processor, prefix="real/"
        ))
        log_data.update(validate_model_generation(
            model=model, val_dataset=dataset_val, generation_method=generation_method, num_samples=num_samples_generate, device=device
        ))

    best_val_loss, loss_dict = validate_loss(model=model, dataloader=dataloader_val, device=device, verbose=verbose)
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
            val_loss, loss_dict = validate_loss(model=model, dataloader=dataloader_val, device=device, verbose=verbose)
            log_data.update(loss_dict)

            if generate:
                log_data.update(validate_model_generation(
                    model=model, val_dataset=dataset_val, generation_method=generation_method, num_samples=num_samples_generate, device=device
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
    generation_method: Callable[[PackageGPTBase, str, int, bool], List[pd.DataFrame]],
    device=None,
    save_path="model_checkpoint.pt",
    num_samples_generate=1000,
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
    model, _ = load_model_and_processor(save_path, "consecutive")
    model.to(device)
    model.eval()

    wandb.log(validate_model_generation(
        model=model,
        val_dataset=dataset_val,
        generation_method=generation_method,
        num_samples=num_samples_generate,
        device=device,
        generated_save_path=generated_save_path,
    ))

    wandb.finish()


@torch.no_grad()
def validate_model_generation(
        model: PackageGPTBase,
        val_dataset: MultiDataFrameDataset,
        generation_method: Callable[[PackageGPTBase, str, int, bool], List[pd.DataFrame]],
        num_samples=10,
        device="cuda",
        generated_save_path: Optional[str]=None):
    model.eval()
    generated_flows = generation_method(model, device, num_samples, True)

    results = {}
    results.update(
        create_plots(generated_flows, prefix="val/")
    )
    results.update(
        validate_generated_flows(generated_flows, val_dataset.get_all_unprocessed())
    )

    if generated_save_path is not None:
        print(f"Saving generated flows to: {generated_save_path}")
        generated_flows_formated = [format_generated_flow(flow) for flow in generated_flows] # This is currently done twice (here and in validate_generaeted_flows)
        save_flows(generated_flows_formated, generated_save_path)

    return results

@torch.no_grad()
def validate_loss(model, dataloader, device, verbose=True):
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

def generate_flows_consecutive_heads(model: PackageGPTConsecutiveHeads, device="cuda", num_samples=10, use_tqdm=False):
    generated_flows = []
    print(f"Generating {num_samples} flows.")
    if use_tqdm:
        iter = tqdm(range(num_samples), desc="Generating flows (consecutive heads).")
    else:
        iter = range(num_samples)

    for _ in iter:
        flow = model.generate(
                max_length=CONFIG.MAX_LEN,
                device=device,
                top_k=CONFIG.TOP_K,
                top_p=CONFIG.TOP_P,
                temperature=CONFIG.TEMPERATURE
        )

        generated_flows.append(flow)

    return generated_flows

def train_model_consecutive_heads(
    model: PackageGPTConsecutiveHeads,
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
    # TODO: Implement
    pass

if __name__ == "__main__":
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
    model = PackageGPTConsecutiveHeads(
        input_dim=processor.total_dim, config=config, processor=processor
    )
    train_model(
        model=model,
        dataset_train=train_dataset,
        dataset_val=val_dataset,
        processor=processor,
        generation_method=generate_flows_consecutive_heads,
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
        # model=model,
        dataset_val=val_dataset,
        generation_method=generate_flows_consecutive_heads,
        # num_samples_generate=CONFIG.NUM_SAMPLES_GENERATE,
        num_samples_generate=len(train_dataset),
        # num_samples_generate=200000,
        save_path=CONFIG.MODEL_PATH,
        device="cuda",
        generated_save_path="/data/hiwi/hschw001/data/generated/",
    )

