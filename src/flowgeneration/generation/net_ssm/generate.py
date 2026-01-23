from os import path
import os
import json
from typing import List
import argparse
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from tokenizers import Tokenizer
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from flowgeneration.data.converters import tokens_to_csv, tokens_to_pcap
from flowgeneration.data.metadata_file import create_metadata_generation
from flowgeneration.data.tokenizer import batch_decode_ids_to_tokens
from flowgeneration.evaluation.evaluate import evaluate_all, evaluate_all_from_metadata
from flowgeneration.evaluation.utils import evaluate_dfs
from flowgeneration.generation.net_ssm.utils import (
    create_base_netSSM_model,
    create_collate_fn,
    create_flow_label_tokenizer,
    generate_flow,
    get_datasets,
)
import flowgeneration.generation.net_ssm.config as CONFIG

# class GenerationWrapper:
#     def __init__(
#         self,
#         model: MambaLMHeadModel,
#     ):
#         self._model = model
#
#     # Override the function you want
#     def greet(self):
#         return f"Hi, the doubled value is {self._original.double()}"
#
#     # Delegate all other attribute access to the original instance
#     def __getattr__(self, name):
#         # Only called if 'name' is not found in WrapperClass
#         return getattr(self._original, name)


def generate_with_combinations(
    model: MambaLMHeadModel,
    dataset: torch.utils.data.Dataset,
    tokenizer: Tokenizer,
    max_length: int,
    top_k_values: list,
    top_p_values: list,
    batch_size: int = 8,
    use_end_token: bool = True,
    device=None,
    num_samples_generate: int = 100,
    verbose: bool = True,
    save_root: str = None,  # root directory to save pcaps
    input_token_size: int = 96,
) -> dict:
    """
    Generate sequences for different top_k / top_p combinations.
    Optionally save sequences as .pcap files.
    Returns a dictionary with combinations as keys and generated sequences as values.
    """
    results = {}

    model_name = CONFIG.MODEL_NAME.split(".")[0]

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    pad_token_id = tokenizer.padding["pad_id"]
    collate_fn = create_collate_fn(pad_token_id=pad_token_id)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    for top_k in top_k_values:
        for top_p in top_p_values:
            key = f"model={model_name}_top_k={top_k}_top_p={top_p}"
            if verbose:
                print(f"Generating sequences for {key}...")

            sequences = []
            for batch in loader:
                input_ids = batch["input_ids"].to(device)

                input_ids = input_ids[:, :input_token_size]

                generated = generate_flow(
                    model=model,
                    tokenizer=tokenizer,
                    input_ids=input_ids,
                    max_length=max_length,
                    use_end_token=use_end_token,
                    top_k=top_k,
                    top_p=top_p,
                )
                sequences.append(generated.cpu())

                if len(sequences) * batch_size >= num_samples_generate:
                    break

            sequences_combined = torch.cat(sequences, dim=0)
            results[key] = sequences_combined

            if save_root is not None:
                save_dir = path.join(save_root, key)
                save_flows_as_pcaps(sequences_combined, save_dir, tokenizer)

    return results


def save_flows_as_pcaps(
    flows: torch.Tensor | List[List] | List[bytes],
    save_dir: str,
    tokenizer: Tokenizer,
    write_directly: bool = False,
):
    """
    Save a batch of flows as individual .pcap files.
    """
    if write_directly and any(not isinstance(flow, bytes) for flow in flows):
        raise Exception(
            "if write_directly is set, all flows should already be a valid pcap in byte format"
        )

    os.makedirs(save_dir, exist_ok=True)
    if isinstance(flows, torch.Tensor):
        flows = batch_decode_ids_to_tokens(tokenizer, flows)

    file_paths = []
    for i, flow in enumerate(flows):
        # Convert token sequence to pcap bytes

        if write_directly:
            pcap_bytes = flow
        else:
            pcap_bytes = tokens_to_pcap(flow, add_padding=True)
        file_path = path.join(save_dir, f"{i}.pcap")
        with open(file_path, "wb") as f:
            f.write(pcap_bytes)

        file_paths.append(file_path)

    return file_paths


def generate_flows(
    model: MambaLMHeadModel,
    dataset: torch.utils.data.Dataset,
    tokenizer: Tokenizer,
    save_root: str,
    max_length: int = CONFIG.MAX_LENGTH,
    top_k: int = CONFIG.TOP_K,
    top_p: float = CONFIG.TOP_P,
    batch_size: int = 8,
    use_end_token: bool = True,
    device=None,
    num_samples_generate: int = 100,
    verbose: bool = True,
    input_token_size: int = 96,
):
    def save_data(sequences, orig_filepaths, labels):
        save_dir_generated = path.join(save_root, "generated_flows")
        generated_filepaths = save_flows_as_pcaps(
            sequences, save_dir_generated, tokenizer
        )

        metadata_df = create_metadata_generation(
            filepaths_generated=generated_filepaths,
            filepaths_original=orig_filepaths,
            labels=labels,
        )
        metadata_path = path.join(save_root, "metadata.csv")
        metadata_df.to_csv(metadata_path, index=False)
        return metadata_df

    os.makedirs(save_root, exist_ok=True)

    pad_token_id = tokenizer.padding["pad_id"]
    collate_fn = create_collate_fn(pad_token_id=pad_token_id)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    model.to(device)
    model.eval()

    sequences = []
    orig_filepaths = []
    labels = []
    num_samples_generate = min(num_samples_generate, len(dataset))
    for i, batch in tqdm(
        enumerate(loader), desc="Generating flows", total=num_samples_generate // batch_size
    ):
        batch_labels = batch["labels"]
        labels.extend(batch_labels)

        orig_filepaths_batch = batch["original_files"]
        orig_filepaths.extend(orig_filepaths_batch)

        input_ids = batch["input_ids"]

        input_ids = input_ids[:, :input_token_size].to(device)

        generated = generate_flow(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            max_length=max_length,
            use_end_token=use_end_token,
            top_k=top_k,
            top_p=top_p,
        )
        sequences.extend(batch_decode_ids_to_tokens(tokenizer, generated.cpu()))

        if len(sequences) * batch_size >= num_samples_generate:
            break

        if i % 1000 == 0:
            save_data(
                sequences=sequences,
                orig_filepaths=orig_filepaths,
                labels=labels,
            )

    if save_root is not None:
        metadata_df = save_data(
            sequences=sequences,
            orig_filepaths=orig_filepaths,
            labels=labels,
        )
        evaluation_results = evaluate_all_from_metadata(metadata_df)

        with open(path.join(save_root, "evaluation_results.json"), "w") as f:
            json.dump(evaluation_results, f, indent=4)


def evaluate_flows(
    generated_flows: torch.Tensor,
    validation_flows: torch.Tensor,
    labels: List[str],
    tokenizer: Tokenizer,
) -> dict:
    if isinstance(generated_flows, torch.Tensor):
        generated_flows = batch_decode_ids_to_tokens(tokenizer, generated_flows)
    if isinstance(validation_flows, torch.Tensor):
        validation_flows = batch_decode_ids_to_tokens(tokenizer, validation_flows)

    generated_data = []
    validation_data = []

    for generated_flow in generated_flows:
        if isinstance(generated_flow, bytes):
            generated_data.append(generated_flow)
        else:
            df_generated = tokens_to_csv(generated_flow)
            generated_data.append(df_generated)

    for validation_flow in validation_flows:
        if isinstance(validation_flow, bytes):
            validation_data.append(validation_flow)
        else:
            df_validation = tokens_to_csv(validation_flow)
            validation_data.append(df_validation)

    generated_labels = labels.copy()
    validation_labels = labels.copy()

    result = evaluate_all(
        generated_data=generated_data,
        validation_data=validation_data,
        generated_labels=generated_labels,
        validation_labels=validation_labels,
    )
    print(result)
    return result


def get_real_files(
    dataset: torch.utils.data.Dataset,
    tokenizer: Tokenizer,
    save_root: str,
    num_samples: int = 100,
):
    os.makedirs(save_root, exist_ok=True)

    pad_token_id = tokenizer.padding["pad_id"]
    collate_fn = create_collate_fn(pad_token_id=pad_token_id)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    val_data = []
    for batch in loader:
        orig_files = batch["original_files"]
        print(orig_files[0])
        continue
        for orig_file in orig_files:
            with open(orig_file, "rb") as f:
                val_data.append(f.read())

        if len(val_data) >= num_samples:
            break

    for i in range(num_samples):
        file_path = path.join(save_root, f"{i}.pcap")
        with open(file_path, "wb") as f:
            f.write(val_data[i])


def parse_args():
    parser = argparse.ArgumentParser(description="Generate flows using netSSM model.")
    parser.add_argument(
        "--index_file",
        type=str,
        required=True,
        help="Path to the index file for the dataset.",
    )
    parser.add_argument(
        "--save_root",
        type=str,
        required=True,
        help="Directory to save generated flows and metadata.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained model file.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to generate.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    index_file = args.index_file
    save_root = args.save_root
    model_path = args.model_path
    num_samples = args.num_samples


    tokenizer = create_flow_label_tokenizer(use_end_token=CONFIG.USE_END_TOKEN)

    model = create_base_netSSM_model(tokenizer)
    print("Loading model from:", model_path)
    model.load_state_dict(torch.load(model_path))

    dataset_train, dataset_val = get_datasets(
        index_file=index_file,
        tokenizer=tokenizer,
        use_end_token=CONFIG.USE_END_TOKEN,
        tcp_only=True,
    )

    # get_real_files(
    #     dataset=dataset_val,
    #     tokenizer=tokenizer,
    #     save_root="/data/hiwi/hschw001/flowvisualization/saved_models/net_ssm_tcp_only_cic/real_flows/original",
    #     num_samples=3000,
    # )
    # exit()

    # top_k_values = [1]
    # top_p_values = [0.0]
    #
    # results = generate_with_combinations(
    #     model=model,
    #     dataset=dataset_val,
    #     tokenizer=tokenizer,
    #     max_length=10000,
    #     top_k_values=top_k_values,
    #     top_p_values=top_p_values,
    #     batch_size=32,
    #     use_end_token=CONFIG.USE_END_TOKEN,
    #     device="cuda" if torch.cuda.is_available() else "cpu",
    #     num_samples_generate=64,
    #     verbose=True,
    #     save_root="saved_models/net_ssm/generated/",
    # )
    generate_flows(
        model=model,
        dataset=dataset_val,
        tokenizer=tokenizer,
        save_root=save_root,
        max_length=CONFIG.MAX_LENGTH,
        top_k=CONFIG.TOP_K,
        top_p=CONFIG.TOP_P,
        batch_size=CONFIG.BATCH_SIZE_VAL,
        use_end_token=CONFIG.USE_END_TOKEN,
        device="cuda" if torch.cuda.is_available() else "cpu",
        num_samples_generate=num_samples,
        verbose=True,
        input_token_size=96,
    )
