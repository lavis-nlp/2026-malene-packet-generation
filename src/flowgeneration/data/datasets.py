import torch
from torch.utils.data import Dataset
from typing import List, Optional, Tuple
from tokenizers import Tokenizer

from flowgeneration.data.converters import pcap_to_tokens

class NetSsmDataset(Dataset):
    def __init__(
        self,
        pcap_files: List[str],
        labels: List[str],
        tokenizer: Tokenizer,
        max_length: Optional[int] = None,
        add_end_token: bool = True,
    ):
        """
        pcap_files: list of paths to .pcap files
        labels: corresponding list of labels
        tokenizer: custom tokenizer
        max_length: maximum sequence length
        """

        assert len(labels) == len(pcap_files), "There should be one label for each pcap file."
        
        self.pcap_files = pcap_files
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.add_end_token = add_end_token

    def __len__(self):
        return len(self.pcap_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        pcap_file = self.pcap_files[idx]
        label = self.labels[idx]

        # Pre-tokenized list of tokens from the PCAP
        token_list = pcap_to_tokens(pcap_file, label, add_end_token=self.add_end_token)

        encoded = self.tokenizer.encode(token_list, is_pretokenized=True)
        input_ids = encoded.ids

        if self.max_length is not None and len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]

        d = {
            "label": label,
            "original_file": pcap_file,
        }

        return torch.tensor(input_ids, dtype=torch.long), d

