from typing import Dict, List, Tuple
from torch import nn
import torch
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
from abc import ABC, abstractmethod

from flowgeneration.generation.gpt.processor import TabularFeatureProcessor
from flowgeneration.generation.gpt.sampling import sample_from_logits
from flowgeneration.generation.gpt.utils import broadcast_multiply_log, get_index_grid


class PackageGPTBase(ABC, nn.Module):
    def __init__(
            self, input_dim: int, config: GPT2Config, processor: TabularFeatureProcessor
    ) -> None:
        super().__init__()

        self.config = config
        self.n_embd = config.n_embd
        self.processor = processor

        # Model parameters
        self.input_proj = nn.Linear(input_dim, self.n_embd)
        self.transformer = GPT2Model(config)

    def forward(self, x, mask=None):
        assert x.dim() == 3, f"Dimension x is not 3, shape: {x.shape}"
        h = self.input_proj(x)  # (batch, seq, n_embd)
        # Automatically handles causal masking and position embeddings
        output = self.transformer(
            inputs_embeds=h, attention_mask=mask
        ).last_hidden_state  # (batch, seq, n_embd)
        return output

    @abstractmethod
    def compute_loss(self, model_output, target_tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        pass

class PackageGPT(PackageGPTBase):
    def __init__(
        self, input_dim: int, config: GPT2Config, processor: TabularFeatureProcessor
    ):
        super().__init__(
            input_dim=input_dim,
            config=config,
            processor=processor
        )

        # Output heads
        self.heads = nn.ModuleDict()
        for col in processor.cat_cols:
            num_categories = processor.cat_dims[col]
            self.heads[col] = nn.Linear(self.n_embd, num_categories)
        for col in processor.cont_cols:
            self.heads[col] = nn.Linear(self.n_embd, 1)

    def compute_loss(self, model_output, target_tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        model_output: (batch, seq_len, n_embd)
        target_tensor: (batch, seq_len, input_dim), i.e., what came out of processor.transform(...)
        """
        target_tensor_shifted = target_tensor[:, 1:, :]
        model_output_shifted = model_output[:, :-1, :]

        loss_total = 0.0
        losses = {}

        # Loop over categorical columns
        for col in self.processor.cat_cols:
            start, end = self.processor.cat_pos[col]
            logits = self.heads[col](model_output_shifted)  # (B, T, num_classes)
            target_onehot = target_tensor_shifted[:, :, start:end]  # (B, T, num_classes)
            target_indices = target_onehot.argmax(dim=-1)  # (B, T)
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits.view(-1, logits.size(-1)), target_indices.view(-1))
            losses[col] = loss.item()
            loss_total += loss

        # Continuous columns
        for col in self.processor.cont_cols:
            pos = self.processor.cont_pos[col]
            pred = self.heads[col](model_output_shifted).squeeze(-1)  # (B, T)
            target = target_tensor_shifted[:, :, pos]  # (B, T)
            loss_fn = nn.MSELoss()
            loss = loss_fn(pred, target)
            losses[col] = loss.item()
            loss_total += loss

        return loss_total, losses

    @torch.no_grad()
    def generate(self, processor, max_steps=150, end_threshold=0.5, device="cpu"):
        self.eval()
        tokens = [
            processor.get_start_token().to(device).unsqueeze(0)
        ]  # (1, 1, input_dim)

        for _ in range(max_steps):
            x = torch.cat(tokens, dim=1)
            hidden = self.forward(x)
            last_hidden = hidden[:, -1:, :]  # (1, 1, n_embd)

            new_features = []

            # Greedy decode categorical features (argmax)
            for col in processor.cat_cols:
                logits = self.heads[col](last_hidden)  # (1, 1, num_classes)
                argmax_indices = logits.argmax(dim=-1)  # (1, 1)
                one_hot = torch.nn.functional.one_hot(
                    argmax_indices, num_classes=logits.size(-1)
                ).float()
                new_features.append(one_hot.view(1, 1, -1))
                # if col == "tcp_flags":
                #     print(torch.softmax(logits, dim=-1).squeeze().cpu().numpy())

            # Continuous features (direct output)
            for col in processor.cont_cols:
                pred = self.heads[col](last_hidden)  # (1, 1, 1)
                new_features.append(pred)

            # End token prediction
            end_logit = self.heads["end_token"](last_hidden)  # (1, 1, 1)
            is_end_prob = torch.sigmoid(end_logit)
            is_end_flag = (is_end_prob > end_threshold).float().view(1, 1, 1)

            flags = torch.cat(
                [torch.zeros((1, 1, 1), device=device), is_end_flag],  # is_start=0
                dim=-1,
            )  # (1, 1, 2)

            step_token = torch.cat(new_features + [flags], dim=-1)  # (1, 1, input_dim)
            tokens.append(step_token)

            if is_end_flag.item() > 0.5:
                break

        tokens = tokens[1:]
        # Remove last token if it is an end token and there are more than one token (to avoid empty sequences; only necessary for untrained models)
        if len(tokens) > 1 and tokens[-1][:, :, -1].item() == 1:
            tokens = tokens[:-1]
        generated = torch.cat(tokens, dim=1).squeeze(0).cpu().numpy()
        return processor.inverse_transform(generated)


    def get_packet_probs(self, last_hidden):
        col_probs = []
        for col in self.processor.cat_cols:
            logits = self.heads[col](last_hidden)  # (1, 1, num_classes)
            probs = F.softmax(logits, dim=-1).squeeze(0).squeeze(0)  # (num_classes,)
            col_probs.append(probs)
            
        packet_probs = broadcast_multiply_log(col_probs)
        packet_probs = packet_probs.reshape(-1)
        index_grid = get_index_grid(col_probs)

        return packet_probs, index_grid

    def get_attributes_logits(self, last_hidden):
        """
        Get probabilities for all attributes (both categorical and continuous).
        Returns a dictionary with attribute names as keys and their probabilities.
        """
        attr_logits = []
        
        # Categorical columns
        for col in self.processor.cat_cols:
            logits = self.heads[col](last_hidden)
            attr_logits.append(logits)

        return attr_logits


class PackageGPTConsecutiveHeads(PackageGPTBase):
    def __init__(
        self, input_dim: int, config: GPT2Config, processor: TabularFeatureProcessor
    ):
        super().__init__(
            input_dim=input_dim,
            config=config,
            processor=processor
        )

        # Output heads
        self.heads = nn.ModuleDict()
        num_dims = 0
        for col in processor.cat_cols:
            num_categories = processor.cat_dims[col]
            self.heads[col] = nn.Linear(self.n_embd + num_dims, num_categories)
            num_dims += num_categories
        for col in processor.cont_cols:
            self.heads[col] = nn.Linear(self.n_embd + num_dims, 1)
            num_dims += 1

    def compute_loss(self, model_output, target_tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        model_output: (batch, seq_len, n_embd)
        target_tensor: (batch, seq_len, input_dim), i.e., what came out of processor.transform(...)
        """
        target_tensor_shifted = target_tensor[:, 1:, :]
        model_output_shifted = model_output[:, :-1, :]

        loss_total = 0.0
        losses = {}

        # Loop over categorical columns
        for col in self.processor.cat_cols:
            start, end = self.processor.cat_pos[col]

            # Previous attributes at the SAME timestep (already shifted to align with model_output_shifted)
            prev_attrs = target_tensor_shifted[:, :, :start]  # (B, T, start)

            # Concatenate with model embedding
            head_input = torch.cat((model_output_shifted, prev_attrs), dim=-1)

            logits = self.heads[col](head_input)  # (B, T, num_classes)

            target_onehot = target_tensor_shifted[:, :, start:end]  # (B, T, num_classes)
            target_indices = target_onehot.argmax(dim=-1)

            loss = nn.CrossEntropyLoss()(logits.reshape(-1, logits.size(-1)), target_indices.view(-1))
            losses[col] = loss.item()
            loss_total += loss

        # Continuous columns
        for col in self.processor.cont_cols:
            pos = self.processor.cont_pos[col]
            prev_attrs = target_tensor_shifted[:, :, :pos]

            head_input = torch.cat((model_output_shifted, prev_attrs), dim=-1)

            pred = self.heads[col](head_input).squeeze(-1)  # (B, T)
            target = target_tensor_shifted[:, :, pos]       # (B, T)loss_fn = nn.MSELoss()

            loss = nn.MSELoss()(pred, target)
            losses[col] = loss.item()
            loss_total += loss

        return loss_total, losses

    def generate(self, max_length=200, device="cpu", top_k=0, top_p=0.0, temperature=1.0):

        def get_head_input(new_features, last_hidden):
            if len(new_features) > 0:
                head_input = torch.cat(new_features, dim=-1)        # (1, 1, sum of feature sizes)
                head_input = torch.cat((last_hidden, head_input), dim=-1)  # (1, 1, n_embd + features)
            else:
                head_input = last_hidden
            return head_input

        self.eval()
        tokens = [
            self.processor.get_start_token().to(device)
        ]  # (1, 1, input_dim)

        for i in range(max_length):
            # print(f"Generating Packet {i+1}.")
            x = torch.cat(tokens, dim=1)
            hidden = self.forward(x)
            last_hidden = hidden[:, -1:, :]  # (1, 1, n_embd)

            new_features = []

            for col in self.processor.cat_cols:
                head_input = get_head_input(new_features, last_hidden)
                logits = self.heads[col](head_input) 
                logits = logits[:, -1, :]  # Reduce dimension for sampling

                # print(f"Logits shape: {logits.shape}")
                index = sample_from_logits(
                    logits=logits, # TODO: Check if dims needs to be reduced
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    num_samples=1,
                )
                one_hot = torch.nn.functional.one_hot(
                    index, num_classes=logits.size(-1)
                ).float()
                new_features.append(one_hot.view(1, 1, -1))

            # Continuous features (direct output)
            for col in self.processor.cont_cols:
                head_input = get_head_input(new_features, last_hidden)
                pred = self.heads[col](head_input)  # (1, 1, 1)
                new_features.append(pred)

            step_token = torch.cat(new_features, dim=-1)  # (1, 1, input_dim)
            tokens.append(step_token)

            if self.processor.is_end_token(step_token):
                break

        tokens = tokens[1:]
        if len(tokens) > 1 and self.processor.is_end_token(tokens[-1]):
            tokens = tokens[:-1]

        generated = torch.cat(tokens, dim=1).squeeze(0).cpu().numpy()
        return self.processor.inverse_transform(generated)



def test():
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([4, 5])
    c = torch.tensor([6, 7, 8, 9])
    broad = broadcast_multiply_log([a, b, c]).view(-1)
    index_grid = get_index_grid([a, b, c])
    print("Broadcasted Result:\n", broad)
    print("Index Grid:\n", index_grid)
    
if __name__ == "__main__":
    test()

