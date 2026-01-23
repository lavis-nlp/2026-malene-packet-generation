import argparse
from os import path
import os
import math
from typing import Optional
import wandb
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from torch.nn.utils import clip_grad_norm_
from tokenizers import Tokenizer
from transformers import Mamba2ForCausalLM

from flowgeneration.data.tokenizer import batch_decode_ids_to_tokens
from flowgeneration.evaluation.utils import evaluate_dfs
from flowgeneration.generation.net_ssm.utils import (
    calculate_loss,
    create_base_netSSM_model,
    create_base_netSSM_model_huggingface,
    create_collate_fn,
    create_flow_label_tokenizer,
    get_datasets,
)
import flowgeneration.generation.net_ssm.config as CONFIG
from flowgeneration.data.converters import tokens_to_csv, tokens_to_pcap

def train_model(
    model: MambaLMHeadModel,
    dataset_train: torch.utils.data.Dataset,
    dataset_val: torch.utils.data.Dataset,
    tokenizer: Tokenizer,
    generate=True, # TODO: Generate optionally during training
    batch_size_train=8,
    batch_size_val=8,
    epochs=30,
    lr=5e-4,
    gradient_clip_value=1.0,
    device=None,
    save_dir="model_checkpoints",
    validate_every=1,
    num_samples_generate=100,
    use_end_token=True,
    verbose=True,
):
    wandb.init(
        project="NetSSM",
        config={
            key.lower(): getattr(CONFIG, key)
            for key in dir(CONFIG)
            if key.isupper() and not key.startswith("__")
        },
    )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    pad_token_id = tokenizer.padding["pad_id"]

    collate_fn = create_collate_fn(pad_token_id=pad_token_id)

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
        prefetch_factor=2,
    )
    dataloader_val = DataLoader(
        dataset_val,
        batch_size=batch_size_val,
        shuffle=True,
        num_workers=5,
        pin_memory=True,
        collate_fn=collate_fn,
        prefetch_factor=10,
    )

    os.makedirs(save_dir, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.eval()
    log_data = {}
    log_data.update({"epoch": 0})
    log_data.update(
        validate_all(
            model=model,
            tokenizer=tokenizer,
            num_samples_generate=num_samples_generate,
            dataloader_val=dataloader_val,
            max_length=CONFIG.MAX_GENERATE_LENGTH,
            input_token_size=96,  # 94 Tokens Header + Label Token + pkg Token
            use_end_token=use_end_token,
            limit_val_data=100,
            save_dir=path.join(save_dir, "generated_pcaps", "0")
        )
    )
    wandb.log(log_data)

    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0

        if verbose:
            pbar = tqdm(dataloader_train, desc=f"Epoch {epoch}/{epochs}")
        else:
            pbar = dataloader_train

        for batch_dict in pbar:
            input_ids = batch_dict["input_ids"]

            input_ids = input_ids.to(device)

            optimizer.zero_grad()

            logits = model(input_ids).logits
            # output = model(input_ids, labels=input_ids)
            loss = calculate_loss(
                input_ids=input_ids, logits=logits, pad_token_id=pad_token_id
            )

            loss.backward()

            clip_grad_norm_(
                model.parameters(), max_norm=gradient_clip_value
            )  # NOTE: Evtl fehlerquelle

            optimizer.step()

            running_loss += loss.item()
            log_data = {"train/loss": loss.item()}

            wandb.log(log_data)

        avg_loss = running_loss / len(dataloader_train)
        if verbose:
            print(f"Epoch {epoch+1} complete. Avg loss: {avg_loss:.4f}")

        log_data = {"train/avg_loss": avg_loss, "epoch": epoch}

        if epoch % validate_every == 0:
            model.eval()
            log_data.update(
                validate_all(
                    model=model,
                    tokenizer=tokenizer,
                    num_samples_generate=num_samples_generate,
                    dataloader_val=dataloader_val,
                    max_length=CONFIG.MAX_GENERATE_LENGTH,
                    input_token_size=96,  # 94 Tokens Header + Label Token + pkg Token
                    use_end_token=use_end_token,
                    limit_val_data=10000,
                    save_dir=path.join(save_dir, "generated_pcaps", str(epoch))
                )
            )

        model_path = path.join(save_dir, f"{epoch}.pth")
        torch.save(model.state_dict(), model_path)

        wandb.log(log_data)

    wandb.finish()

@torch.no_grad()
def validate_all(
    model: MambaLMHeadModel,
    tokenizer: Tokenizer,
    num_samples_generate: int,
    dataloader_val: DataLoader,
    max_length: int,
    input_token_size: int = 1,
    use_end_token: bool = True,
    device="cuda",
    limit_val_data: Optional[int] = None,
    save_dir: Optional[str]=None,
    verbose=True,
):
    result = {}

    result.update(
        validate_loss(
            model=model,
            dataloader_val=dataloader_val,
            pad_token_id=tokenizer.padding["pad_id"],
            device=device,
            verbose=verbose,
        )
    )

    result.update(
        validate_generation(
            model=model,
            tokenizer=tokenizer,
            num_samples_generate=num_samples_generate,
            dataloader_val=dataloader_val,
            max_length=max_length,
            input_token_size=input_token_size,
            use_end_token=use_end_token,
            device=device,
            limit_val_data=limit_val_data,
            save_dir=save_dir,
        )
    )

    return result

@torch.no_grad()
def validate_loss(
    model,
    dataloader_val,
    pad_token_id,
    device="cuda",
    verbose=True,
    limit_val_batches: Optional[int]=CONFIG.LIMIT_VAL_BATCHES,
):
    total_batches = len(dataloader_val) if limit_val_batches is None else min(len(dataloader_val), limit_val_batches)
    running_loss = 0
    if verbose:
        pbar = tqdm(enumerate(dataloader_val), desc="Validating loss", total=total_batches)
    else:
        pbar = enumerate(dataloader_val)

    for i, batch_dict in pbar:
        if i >= total_batches:
            break
        input_ids = batch_dict["input_ids"]
        input_ids = input_ids.to(device)

        logits = model(input_ids).logits
        loss = calculate_loss(
            input_ids=input_ids, logits=logits, pad_token_id=pad_token_id
        ).item()

        running_loss += loss

    avg_loss = running_loss / len(dataloader_val)
    return {
        "val/avg_loss": avg_loss,
    }


@torch.no_grad()
def validate_generation(
    model: MambaLMHeadModel,
    tokenizer: Tokenizer,
    num_samples_generate: int,
    dataloader_val: DataLoader,
    max_length: int,
    input_token_size: int = 1,
    use_end_token: bool = True,
    device="cuda",
    limit_val_data: Optional[int] = None,
    save_dir: Optional[str]=None,
):
    dataset_val = dataloader_val.dataset

    assert num_samples_generate <= len(dataset_val) and num_samples_generate > 0
    assert input_token_size >= 1

    generated_flows = []
    generated_labels = []

    total_batches = len(dataloader_val) if limit_val_data is None else min(len(dataloader_val), math.ceil(limit_val_data / dataloader_val.batch_size))

    for batch in tqdm(dataloader_val, desc="Generating flows", total=total_batches):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"]

        input_ids = input_ids[:, :input_token_size]

        # Limit how many samples we process
        remaining = num_samples_generate - len(generated_flows)
        if remaining <= 0:
            break

        if input_ids.size(0) > remaining:
            input_ids = input_ids[:remaining]
            labels = labels[:remaining]

        # Batched flow generation
        flows = generate_flow(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            max_length=max_length if use_end_token else input_ids.size(1),
        )

        flows = batch_decode_ids_to_tokens(tokenizer, flows)

        # Save first batch
        if save_dir is not None and len(generated_flows) == 0:
            os.makedirs(save_dir, exist_ok=True)
            for i, flow in enumerate(flows):
                pcap_bytes = tokens_to_pcap(flow, add_padding=True)

                file_path = path.join(save_dir, f"{i}.pcap")

                with open(file_path, "wb") as f:
                    f.write(pcap_bytes)


        # Append all results
        for flow in flows:
            flow = tokens_to_csv(flow)
            generated_flows.append(flow)
            print(flow)

        generated_labels.extend(labels)

        if len(generated_flows) >= num_samples_generate:
            break

    # Gather validation data
    validation_dfs = []
    validation_labels = []
    val_amount = (
        len(dataset_val)
        if limit_val_data is None
        else min(len(dataset_val), limit_val_data)
    )
    for i in tqdm(range(val_amount), desc="Converting validation dataset"):
        token_ids, d = dataset_val.__getitem__(i)

        validation_dfs.append(
            tokens_to_csv([tokenizer.id_to_token(token_id) for token_id in token_ids])
        )
        validation_labels.append(d["label"])

    try:
        result = evaluate_dfs(
            generated_dfs=generated_flows,
            generated_labels=generated_labels,
            validation_dfs=validation_dfs,
            validation_labels=validation_labels,
        )
    except Exception as e:
        print("Error during evaluation:", e)
        result = {}

    print(result)

    return result


def generate_flow(
    model: MambaLMHeadModel,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    max_length: int,
    use_end_token: bool = True,
) -> torch.Tensor:
    if len(input_ids.shape) == 1:
        input_ids = input_ids.unsqueeze(0)  # Add batch dim

    assert len(input_ids.shape) == 2, f"Expected 2 dims, got shape: {input_ids.shape}."
    assert max_length > input_ids.shape[1]

    if use_end_token:
        end_token_id = tokenizer.token_to_id(CONFIG.END_TOKEN)
        sequence = model.generate(
            input_ids=input_ids,
            max_length=max_length,
            eos_token_id=end_token_id,
            top_k=CONFIG.TOP_K,
            top_p=CONFIG.TOP_P,
            min_p=CONFIG.MIN_P,
        )
    else:
        sequence = model.generate(
            input_ids=input_ids,
            max_length=max_length,
            top_k=CONFIG.TOP_K,
            top_p=CONFIG.TOP_P,
            min_p=CONFIG.MIN_P,
        )

    assert type(sequence) == torch.Tensor

    return sequence

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a NetSSM model for flow generation."
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=CONFIG.SAVE_PATH,
        help="Directory to save trained models.",
    )
    parser.add_argument(
        "--index_file",
        type=str,
        required=True,
        help="Path to the index file for datasets.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    save_dir = args.save_dir
    index_file = args.index_file

    tokenizer = create_flow_label_tokenizer(
        use_end_token=CONFIG.USE_END_TOKEN
    )

    model = create_base_netSSM_model(tokenizer)
    print(model)

    dataset_train, dataset_val = get_datasets(
        index_file=index_file,
        tokenizer=tokenizer,
        use_end_token=CONFIG.USE_END_TOKEN,
        tcp_only=True,
        only_non_vpn=True,
    )

    train_model(
        model=model,
        dataset_train=dataset_train,
        dataset_val=dataset_val,
        tokenizer=tokenizer,
        save_dir=save_dir,
        batch_size_train=CONFIG.BATCH_SIZE_TRAIN,
        batch_size_val=CONFIG.BATCH_SIZE_VAL,
        epochs=CONFIG.EPOCHS,
        lr=CONFIG.LR,
        gradient_clip_value=CONFIG.GRADIENT_CLIP_VALUE,
        use_end_token=CONFIG.USE_END_TOKEN,
        num_samples_generate=CONFIG.NUM_SAMPLES_GENERATE,
    )
