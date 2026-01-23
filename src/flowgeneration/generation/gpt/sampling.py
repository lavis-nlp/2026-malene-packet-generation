from copy import deepcopy
from typing import List
import torch
import torch.nn.functional as F
import heapq
from concurrent.futures import ThreadPoolExecutor, as_completed
import math

from flowgeneration.generation.gpt.utils import (
    broadcast_multiply_log,
    expand_index_grid_item,
    get_index_grid,
)
from flowgeneration.generation.gpt.processor import TabularFeatureProcessor


class BeamEntry:
    log_prob: float | torch.Tensor
    log_prob_unprocessed: float | torch.Tensor
    sequence: torch.Tensor
    finished: bool | torch.Tensor

    def __init__(
        self,
        sequence: torch.Tensor,
        log_prob: float = 0.0,
        log_prob_unprocessed: float = 0.0,
        finished: bool = False,
    ) -> None:
        self.log_prob = log_prob
        self.log_prob_unprocessed = log_prob_unprocessed
        self.sequence = sequence
        self.finished = finished

    def add_token(self, token, token_prob, is_end_token, alpha: float = 0.0):
        self.log_prob_unprocessed = self.log_prob_unprocessed + torch.log(
            token_prob + 1e-9
        )  # prevent log(0)

        self.sequence = torch.cat([self.sequence, token], dim=1)

        if alpha > 0:
            seq_len = self.sequence.shape[1]
            length_norm = ((5 + seq_len) ** alpha) / ((5 + 1) ** alpha)
            self.log_prob = self.log_prob_unprocessed / length_norm
        else:
            self.log_prob = self.log_prob_unprocessed

        self.finished = is_end_token

        return self

    def add_token_clone(self, token, token_prob, is_end_token, alpha: float = 0.0):
        """
        Returns a new BeamEntry with the token added, leaving the original unchanged.
        """
        # Compute new log probs
        new_log_prob_unprocessed = self.log_prob_unprocessed + torch.log(token_prob + 1e-9)
        if alpha > 0:
            seq_len = self.sequence.shape[1] + 1  # +1 because we add token
            length_norm = ((5 + seq_len) ** alpha) / ((5 + 1) ** alpha)
            new_log_prob = new_log_prob_unprocessed / length_norm
        else:
            new_log_prob = new_log_prob_unprocessed

        # Concatenate new token to sequence
        new_sequence = torch.cat([self.sequence, token], dim=1)

        # Return a new instance
        return BeamEntry(
            sequence=new_sequence,
            log_prob=new_log_prob,
            log_prob_unprocessed=new_log_prob_unprocessed,
            finished=is_end_token
        )


class BeamSearchSingleItem:
    beams: List[BeamEntry]
    candidates_not_finished: List[BeamEntry]
    candidates_finished: List[BeamEntry]
    finished: bool

    def __init__(self, beams: List[BeamEntry] | BeamEntry | torch.Tensor) -> None:
        self.beams = []
        self.candidates_finished = []
        self.candidates_not_finished = []

        if isinstance(beams, BeamEntry):
            beams = [beams]
        elif isinstance(beams, torch.Tensor):
            beams = [BeamEntry(beams)]

        self.update(beams)

    def update(self, new_finished: List[BeamEntry], beam_width=5):
        self.beams = self.candidates_finished + new_finished

        self.beams = heapq.nlargest(beam_width, self.beams, key=lambda x: x.log_prob)

        self.candidates_finished = [beam for beam in self.beams if beam.finished]
        self.candidates_not_finished = [
            beam for beam in self.beams if not beam.finished
        ]

        self.finished = len(self.candidates_not_finished) == 0

        return self

    def get_token_sequences(self):
        token_sequences = [beam.sequence for beam in self.candidates_not_finished]
        token_sequences = torch.cat(token_sequences, dim=0)
        return token_sequences

    def get_num_token_sequences(self):
        return len(self.candidates_not_finished)

    def get_best_beam(self):
        return max(self.beams, key=lambda x: x.log_prob)



def sample_from_logits(logits, temperature=1.0, top_k=0, top_p=0.0, num_samples=1):
    # Source: https://medium.com/@parulsharmmaa/generation-sampling-in-llms-implementation-and-explanation-861981cca187
    # Apply temperature
    logits = logits / temperature
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))  # Safety check
        top_k_values, top_k_indices = torch.topk(logits, top_k, dim=-1)

        # Create a mask with True at top_k positions
        mask = torch.full_like(logits, float("-inf"))
        mask.scatter_(-1, top_k_indices, top_k_values)
        logits = mask
    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p

        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = torch.zeros_like(logits, dtype=torch.bool).scatter_(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits[indices_to_remove] = float("-inf")  # Convert logits to probabilities

    probs = F.softmax(logits, dim=-1)  # Sample from the distribution
    items = torch.multinomial(probs, num_samples=num_samples, replacement=True)
    return items


@torch.no_grad()
def beam_search_with_sampling(
    model_fn,  # function: sequence -> list of softmax probs (one per attribute)
    initial_sequence: torch.Tensor,  # Shape [1, 1, dim] [batch_size, tokens, hidden dim]
    cont_cols_max_classes,
    processor: TabularFeatureProcessor,
    batch_size=1,
    return_only_best_sequence=True,
    beam_width=5,
    max_len=10,
    temperature=1.0,
    top_k=0,
    top_p=0.0,
    alpha=0.0,  # length normalization factor (0 means no normalization, 1 means full normalization, etc.
    n_workers=1,
):
    device = initial_sequence[0].device

    beam_items = [BeamSearchSingleItem(initial_sequence) for _ in range(batch_size)]

    index_grid = get_index_grid(cont_cols_max_classes)
    index_grid_expanded = precompute_expanded_index_grid(cont_cols_max_classes, device)


    chunk_size = math.ceil(batch_size / n_workers)

    for _ in range(max_len):
        token_sequences = [
            beam_item.get_token_sequences()
            for beam_item in beam_items
            if not beam_item.finished
        ]
        token_sequences = torch.cat(token_sequences, dim=0) # All beam sequences of all batch items -> max len = batch size * beam width

        # start_time = time.time()
        logits_outputs: List[torch.Tensor] = model_fn(token_sequences) # List len -> num of attributes. Each attribute has size: batch size * beam width, 2
        # end_time = time.time()
        # print("Elapsed time, model:", end_time - start_time)


        start_pos = 0
        # start_time = time.time()
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = []
                for w in range(n_workers):
                    chunk = list(enumerate(beam_items))[w*chunk_size:(w+1)*chunk_size]
                    if not chunk:
                        continue
                    futures.append(executor.submit(
                        _process_beam_chunk,
                        chunk, logits_outputs, start_pos, index_grid_expanded,
                        processor=processor,
                        beam_width=beam_width,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        alpha=alpha,
                    ))
                    # Advance start_pos by how many token seqs are in the chunk
                    start_pos += sum(b.get_num_token_sequences() for _, b in chunk)

                for f in as_completed(futures):
                    for i, new_item, _ in f.result():
                        beam_items[i] = new_item
        else:
            for i, beam_item in enumerate(beam_items): # loop through every batch item 
                if beam_item.finished: 
                    continue 
                end_pos = start_pos + beam_item.get_num_token_sequences() 
                logit_outputs_item = [ logit_output[start_pos:end_pos] for logit_output in logits_outputs ]
                beam_items[i] = vectorized_beam_search_one_forward( 
                    processor=processor,
                    index_grid_expanded=index_grid_expanded,
                    beam_search_item=beam_item,
                    logits_outputs=logit_outputs_item,
                    beam_width=beam_width,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    alpha=alpha,
                )
                start_pos = end_pos 

        # end_time = time.time()
        # print("Elapsed time, threads:", end_time - start_time)

        if all(bool(beam_item.finished) for beam_item in beam_items): 
            break



    return _post_process_beam_batch(beam_items)

def _post_process_beam_batch(beam_batch: List[BeamSearchSingleItem]):
    def process_beam(beam):
        beam = torch.squeeze(beam)
        beam = beam[1:]
        if beam.shape[0] > 1:
            beam = beam[:-1]

        return beam

    return [process_beam(beam_item.get_best_beam().sequence) for beam_item in beam_batch]

def _process_beam_chunk(chunk, logits_outputs, start_pos, index_grid_expanded, **kwargs):
    results = []
    pos = start_pos
    for i, beam_item in chunk:
        if beam_item.finished:
            results.append((i, beam_item, pos))
            continue

        end_pos = pos + beam_item.get_num_token_sequences()
        logit_outputs_item = [logit_output[pos:end_pos] for logit_output in logits_outputs]

        new_item = vectorized_beam_search_one_forward(
            processor=kwargs["processor"],
            index_grid_expanded=index_grid_expanded,
            beam_search_item=beam_item,
            logits_outputs=logit_outputs_item,
            beam_width=kwargs["beam_width"],
            temperature=kwargs["temperature"],
            top_k=kwargs["top_k"],
            top_p=kwargs["top_p"],
            alpha=kwargs["alpha"],
        )

        results.append((i, new_item, end_pos))
        pos = end_pos

    return results

def _beam_search_one_forward( # One batch item
    cont_cols_max_classes,
    processor: TabularFeatureProcessor,
    beam_search_item: BeamSearchSingleItem,
    logits_outputs,
    index_grid,
    device,
    beam_width=5,
    temperature=1.0,
    top_k=0,
    top_p=0.0,
    alpha=0.0,  # length normalization factor (0 means no normalization, 1 means full normalization, etc.
):
    new_finished_beams = []

    for i, entry in enumerate(beam_search_item.candidates_not_finished): # loop over every beam in batch item
        logits_outputs_beam = [logits_output[i] for logits_output in logits_outputs]

        # Generate softmax probabilities per attribute
        logits_outputs_beam = [
            logits_output / temperature for logits_output in logits_outputs_beam
        ]
        softmax_outputs = [F.softmax(logits, dim=-1) for logits in logits_outputs_beam]

        # Generate full joint distribution
        joint_probs_log = broadcast_multiply_log(softmax_outputs)

        # Sample n next tokens (as indices into the joint grid)
        sampled_indices = sample_from_logits(
            logits=joint_probs_log,
            top_k=top_k,
            top_p=top_p,
            num_samples=beam_width,
        )

        # Get original index grid to map indices back
        # print("index_grid shape", index_grid.shape)

        for idx in sampled_indices:
            new_entry = deepcopy(entry)

            token_idx = index_grid[idx]
            token = (
                expand_index_grid_item(token_idx, cont_cols_max_classes)
                .to(device)
                .view(1, 1, -1)
            )
            prob = joint_probs_log[idx]
            finished = processor.is_end_token(token)

            new_entry.add_token(
                token=token, token_prob=prob, is_end_token=finished, alpha=alpha
            )

            new_finished_beams.append(new_entry)

    beam_search_item = beam_search_item.update(
        new_finished=new_finished_beams, beam_width=beam_width
    )

    return beam_search_item



def precompute_expanded_index_grid(cont_cols_max_classes, device):
    grid = get_index_grid(cont_cols_max_classes)
    expanded = []
    for item in grid:
        vec = []
        for i, idx in enumerate(item):
            one_hot = torch.zeros(cont_cols_max_classes[i], dtype=torch.float32)
            one_hot[idx] = 1.0
            vec.append(one_hot)
        expanded.append(torch.cat(vec, dim=0))
    return torch.stack(expanded, dim=0).to(device)  # [num_combinations, total_dim]


def vectorized_beam_search_one_forward(
    beam_search_item: BeamSearchSingleItem,
    logits_outputs: list[torch.Tensor],
    index_grid_expanded: torch.Tensor,  # precomputed expanded grid
    processor: TabularFeatureProcessor,
    beam_width=5,
    temperature=1.0,
    top_k=0,
    top_p=0.0,
    alpha=0.0,
):
    candidates = beam_search_item.candidates_not_finished
    if len(candidates) == 0:
        return beam_search_item

    num_candidates = len(candidates)
    num_attributes = len(logits_outputs)

    # Stack logits for all candidates [num_candidates, attr_i_classes]
    logits_stacked = []
    for i, logits in enumerate(logits_outputs):
        # logits shape: [num_candidates, classes_i]
        logits_stacked.append(torch.stack([logits[j] for j in range(num_candidates)], dim=0))

    # Apply temperature
    logits_stacked = [logit / temperature for logit in logits_stacked]

    # Softmax per attribute
    softmax_stacked = [torch.softmax(logit, dim=-1) for logit in logits_stacked]

    # Compute joint log probs in batch
    # Result shape: [num_candidates, num_combinations]
    joint_log_probs = []
    for i in range(num_candidates):
        probs = [softmax[i] for softmax in softmax_stacked]  # one candidate
        joint_log_probs.append(broadcast_multiply_log(probs))  # shape [num_combinations]
    joint_log_probs = torch.stack(joint_log_probs, dim=0)  # [num_candidates, num_combinations]

    # Sample next tokens per candidate
    sampled_indices = []
    for i in range(num_candidates):
        sampled = sample_from_logits(
            logits=joint_log_probs[i],
            top_k=top_k,
            top_p=top_p,
            num_samples=beam_width
        )
        sampled_indices.append(sampled)
    
    # Create new beams
    new_beams = []
    for cand_idx, entry in enumerate(candidates):
        for idx in sampled_indices[cand_idx]:
            token = index_grid_expanded[idx].view(1, 1, -1)  # [1,1,total_dim]
            prob = joint_log_probs[cand_idx, idx]
            finished = processor.is_end_token(token)
            new_entry = entry.add_token_clone(token, prob, finished, alpha)
            new_beams.append(new_entry)

    # Update BeamSearchSingleItem
    return beam_search_item.update(new_finished=new_beams, beam_width=beam_width)
