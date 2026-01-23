import torch
from typing import List
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

import flowgeneration.generation.net_ssm.config as NETSSM_CONFIG


def create_netssm_tokenizer(labels: List[str], use_end_token=True) -> Tokenizer:
    vocab = {str(i): i for i in range(256)}

    special_tokens = [NETSSM_CONFIG.PAD_TOKEN, NETSSM_CONFIG.UNK_TOKEN, NETSSM_CONFIG.PKT_TOKEN]
    if use_end_token:
        special_tokens.append(NETSSM_CONFIG.END_TOKEN)

    for label in labels:
        special_tokens.append(f"<|{label}|>")

    for i, token in enumerate(special_tokens, start=256):
        vocab[token] = i

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token=NETSSM_CONFIG.UNK_TOKEN))
    tokenizer.enable_padding(pad_id=vocab[NETSSM_CONFIG.PAD_TOKEN], pad_token=NETSSM_CONFIG.PAD_TOKEN)

    return tokenizer


def batch_decode_ids_to_tokens(tokenizer: Tokenizer, batch: torch.Tensor):
    assert len(batch.shape) == 2, f"Should have only two dims, got shape: {batch.shape}"

    pad_token_id = tokenizer.padding["pad_id"]

    result = []
    for item in batch:
        ids = item.tolist()
        result.append([tokenizer.id_to_token(id) for id in ids if id != pad_token_id])

    return result

