from mamba_ssm.models.config_mamba import MambaConfig
from transformers import Mamba2Config
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from transformers import Mamba2ForCausalLM
from flowgeneration.core.flow_labels import FlowLabel
from flowgeneration.core.load_index_file import load_index_file
from flowgeneration.data.datasets import NetSsmDataset
from flowgeneration.data.helpers import filter_by_min_class_amount, remove_invalid_flow_labels
from flowgeneration.data.tokenizer import create_netssm_tokenizer
import flowgeneration.generation.net_ssm.config as CONFIG


def get_base_config(vocab_size: int):
    return MambaConfig(
        d_model=768,
        d_intermediate=0,
        n_layer=24,
        vocab_size=vocab_size,
        ssm_cfg={
            "layer": "Mamba2",
        },
        attn_layer_idx=[],
        attn_cfg={},
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        pad_vocab_size_multiple=16,
        tie_embeddings=True,
    )


def get_base_config_hugginface(tokenizer: Tokenizer):
    vocab_size = tokenizer.get_vocab_size()
    pad_token_id = tokenizer.token_to_id(CONFIG.PAD_TOKEN)
    eos_token_id = tokenizer.token_to_id(CONFIG.END_TOKEN)
    return Mamba2Config(
        vocab_size=vocab_size,
        hidden_size=768,  # corresponds to d_model
        num_hidden_layers=24,  # n_layer
        expand=2,  # d_intermediate=0 → default expansion factor
        num_heads=24,  # default, adjust if you want smaller heads
        head_dim=64,  # default
        state_size=128,  # default
        rms_norm=True,
        residual_in_fp32=True,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=True,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
    )


def calculate_loss(input_ids: torch.Tensor, logits: torch.Tensor, pad_token_id=-1):
    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(
            -1, shift_logits.size(-1)
        ),  # (batch_size*(seq_len-1), vocab_size)
        shift_labels.view(-1),  # (batch_size*(seq_len-1))
        ignore_index=pad_token_id,
    )

    return loss


def create_collate_fn(pad_token_id=0):
    def collate_fn(batch):
        # batch is a list of tuples: (input_ids_tensor, dict)
        # e.g. [(tensor([1,2,3]), {"label": "A"}), (tensor([4,5]), {"label": "B"})]

        input_tensors, dicts = zip(*batch)  # unzip

        # Pad input tensors
        batch_padded = pad_sequence(
            input_tensors, batch_first=True, padding_value=pad_token_id
        )
        lengths = torch.tensor([x.size(0) for x in input_tensors], dtype=torch.long)

        labels = [d.get("label") for d in dicts] if "label" in dicts[0] else None
        original_files = [d.get("original_file") for d in dicts] if "original_file" in dicts[0] else None


        # Return a dictionary batch for cleaner downstream handling
        batch_dict = {
            "input_ids": batch_padded,
            "lengths": lengths,
            "labels": labels,
            "original_files": original_files,
        }

        return batch_dict

    return collate_fn


def create_flow_label_tokenizer(use_end_token=True):
    flow_label_strings = [str(label) for label in FlowLabel]
    tokenizer = create_netssm_tokenizer(
        labels=flow_label_strings, use_end_token=use_end_token
    )

    return tokenizer


def create_base_netSSM_model(tokenizer):
    vocab_size = tokenizer.get_vocab_size()

    config = get_base_config(vocab_size=vocab_size)
    model = MambaLMHeadModel(config=config)

    return model


def create_base_netSSM_model_huggingface(tokenizer):
    config = get_base_config_hugginface(tokenizer)
    model = Mamba2ForCausalLM(config)

    return model


def get_datasets(
    index_file, tokenizer, only_non_vpn=True, use_end_token=True, tcp_only=False, filter_labels: bool = True
):
    index_df = load_index_file(
        index_file=index_file,
        flow_idxs_to_list=True,
        handle_missing_flow_idxs="remove",
        filter_invalid_ip_addresses=True,
        filter_protocols="tcp" if tcp_only else "all",
    )
    if only_non_vpn:
        index_df = index_df[index_df["vpn"] == False]

    # Should have one of those two higher level protocols
    index_df = index_df[(index_df["udp"] == True) | (index_df["tcp"] == True)]

    # Filter out NETOPS_LLMNR, because it is only the same 2 packets => Irrelevant
    index_df = index_df[
        index_df["label_idxs"].apply(lambda x: x[0] != FlowLabel.NETOPS_LLMNR)
    ]

    # Extract file paths and labels
    file_paths = index_df["file_path"].tolist()
    print(file_paths[:5])
    file_paths = [
        fp[:-4] + ".pcap" if fp.endswith(".csv") else fp for fp in file_paths
    ]  # Replace file ending with pcap
    labels = index_df["label_idxs"].tolist()
    labels = [label[0] for label in labels]  # Use only one label

    print("Total pcap files:", len(file_paths))

    file_paths_train, file_paths_val, labels_train, labels_val = train_test_split(
        file_paths, labels, test_size=0.2, random_state=42, shuffle=True
    )
    if filter_labels:
        labels_val, file_paths_val = remove_invalid_flow_labels(labels_val, file_paths_val)
        labels_val , file_paths_val = filter_by_min_class_amount(labels, labels_val, file_paths_val, min_amount=50)

    labels_val = [str(FlowLabel(label)) for label in labels_val]  # Take string of index
    labels_train = [str(FlowLabel(label)) for label in labels_train]

    dataset_train = NetSsmDataset(
        pcap_files=file_paths_train,
        labels=labels_train,
        tokenizer=tokenizer,
        add_end_token=use_end_token,
        max_length=CONFIG.MAX_SAMPLE_LENGTH_TRAIN,
    )
    dataset_val = NetSsmDataset(
        pcap_files=file_paths_val,
        labels=labels_val,
        tokenizer=tokenizer,
        add_end_token=use_end_token,
        max_length=CONFIG.MAX_SAMPLE_LENGTH_TRAIN,
    )

    return dataset_train, dataset_val


def generate_flow(
    model: MambaLMHeadModel,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    max_length: int,
    use_end_token: bool = True,
    top_k: int = 50,
    top_p: float = 0.95,
    min_p: float = 0.0,
) -> torch.Tensor:
    """Generates a sequence given input_ids and sampling parameters."""
    if len(input_ids.shape) == 1:
        input_ids = input_ids.unsqueeze(0)  # Add batch dim

    assert len(input_ids.shape) == 2, f"Expected 2 dims, got shape: {input_ids.shape}."
    assert max_length > input_ids.shape[1]

    kwargs = {
        "input_ids": input_ids,
        "max_length": max_length,
        "top_k": top_k,
        "top_p": top_p,
        "min_p": min_p,
    }

    if use_end_token:
        end_token_id = tokenizer.token_to_id(CONFIG.END_TOKEN)
        kwargs["eos_token_id"] = end_token_id

    sequence = model.generate(**kwargs)
    assert isinstance(sequence, torch.Tensor)
    return sequence
