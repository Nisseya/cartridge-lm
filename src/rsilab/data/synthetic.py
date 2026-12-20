"""Fast synthetic benchmarks (MQAR, Multi-Hop Modular Reasoning, Selective Copy).

These tasks validate novel architectural mechanisms (memory, recurrence, diffusion)
in minutes with exact, unambiguous accuracy metrics before scaling to web text.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


class MQARDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Multi-Query Associative Recall (Zoology / MAD benchmark).

    Format per sequence of length `seq_len`:
      [k_1, v_1, k_2, v_2, ..., k_m, v_m, <noise/filler...>, q_i, v_i, ...]
    Loss and accuracy are computed ONLY on predicting `v_i` immediately after query `q_i`.

    Ideal for testing: Fast Weights / TTT (Track 4), Memory (Track 2), Linear Attention / SSMs.
    """

    def __init__(
        self,
        num_samples: int = 20_000,
        seq_len: int = 128,
        vocab_size: int = 256,
        num_kv_pairs: int = 16,
        seed: int = 1337,
    ) -> None:
        if vocab_size < 4 + 2 * num_kv_pairs:
            raise ValueError(
                f"vocab_size ({vocab_size}) too small for num_kv_pairs ({num_kv_pairs})."
            )
        if seq_len < 4 * num_kv_pairs + 2:
            raise ValueError(
                f"seq_len ({seq_len}) must be >= 4 * num_kv_pairs + 2 ({4 * num_kv_pairs + 2})."
            )
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_kv_pairs = num_kv_pairs
        self.seed = seed

        # Special tokens: 0=PAD/NOISE_BASE, 1=SEP
        self.sep_token = 1
        usable = vocab_size - 2
        half = usable // 2
        self.key_low, self.key_high = 2, 2 + half
        self.val_low, self.val_high = 2 + half, 2 + 2 * half

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 1009)
        m = self.num_kv_pairs

        keys = rng.choice(np.arange(self.key_low, self.key_high), size=m, replace=False)
        vals = rng.integers(self.val_low, self.val_high, size=m)

        seq = np.zeros(self.seq_len + 1, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)

        # Write KV context at the start
        seq[0 : 2 * m : 2] = keys
        seq[1 : 2 * m : 2] = vals
        seq[2 * m] = self.sep_token

        # Place queries randomly (non-overlapping 2-token slots) in the rest of the sequence
        query_start = 2 * m + 1
        available_slots = (self.seq_len - query_start) // 2
        chosen_slots = np.sort(rng.choice(available_slots, size=m, replace=False))
        perm = rng.permutation(m)

        # Fill background with filler token 0 (Zoology MQAR convention: do NOT leak answer
        # values after queries in the input, which would create an elimination shortcut).
        for q_idx, slot in zip(perm, chosen_slots, strict=True):
            pos = query_start + 2 * slot
            seq[pos] = keys[q_idx]
            targets[pos] = vals[q_idx]

        x = torch.from_numpy(seq[:-1])
        y = torch.from_numpy(targets)
        return x, y


class ModularReasoningDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Multi-hop latent reasoning benchmark (variable chain modulo P).

    Constructs a directed chain of `num_hops` modular additions in shuffled order:
      var_a = c0 ; var_b = var_a + d1 ; var_c = var_b + d2 ; ... ; QUERY var_target -> answer
    Because assignments are shuffled, the model must traverse the dependency graph in latent
    space to output the exact value of `var_target` in a single forward pass (no CoT).

    Ideal for testing: Looped / Recurrent Depth (Track 1) and Block Diffusion (Track 6).
    """

    def __init__(
        self,
        num_samples: int = 20_000,
        seq_len: int = 128,
        vocab_size: int = 256,
        num_hops: int = 6,
        modulus: int = 32,
        shuffle_clauses: bool = True,
        seed: int = 1337,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_hops = num_hops
        self.modulus = modulus
        self.shuffle_clauses = shuffle_clauses
        self.seed = seed

        # Token layout:
        # 0: PAD, 1: ASSIGN (=), 2: PLUS (+), 3: SEP (;), 4: QUERY (?)
        # [5 .. 5+modulus-1]: integer values 0..modulus-1
        # [5+modulus .. vocab_size-1]: variable IDs
        self.pad_tok = 0
        self.eq_tok = 1
        self.plus_tok = 2
        self.sep_tok = 3
        self.query_tok = 4
        self.val_offset = 5
        self.var_offset = 5 + modulus
        self.num_vars = vocab_size - self.var_offset
        if self.num_vars < num_hops + 2:
            raise ValueError(
                f"vocab_size ({vocab_size}) too small for modulus={modulus} and num_hops={num_hops}."
            )
        min_len = 4 + num_hops * 6 + 3
        if seq_len < min_len:
            raise ValueError(f"seq_len ({seq_len}) must be >= {min_len} for num_hops={num_hops}.")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 7919)
        h = self.num_hops
        p = self.modulus

        var_ids = rng.choice(self.num_vars, size=h + 1, replace=False) + self.var_offset
        values = np.zeros(h + 1, dtype=np.int64)
        values[0] = int(rng.integers(0, p))

        # Build clauses: base clause [v0, =, val0, ;] and hop clauses [vi, =, v_{i-1}, +, delta, ;]
        # Uses non-commutative affine step (3 * prev + delta) mod p so bag-of-tokens shortcuts fail.
        clauses: list[list[int]] = [[int(var_ids[0]), self.eq_tok, self.val_offset + int(values[0]), self.sep_tok]]
        for i in range(1, h + 1):
            delta = int(rng.integers(0, p))
            values[i] = (3 * values[i - 1] + delta) % p
            clauses.append(
                [
                    int(var_ids[i]),
                    self.eq_tok,
                    int(var_ids[i - 1]),
                    self.plus_tok,
                    self.val_offset + delta,
                    self.sep_tok,
                ]
            )

        if self.shuffle_clauses:
            order = rng.permutation(len(clauses))
            clauses = [clauses[i] for i in order]

        tokens: list[int] = []
        for c in clauses:
            tokens.extend(c)

        # Query the final variable in the chain (maximum hop depth)
        tokens.extend([self.query_tok, int(var_ids[h])])
        answer_pos = len(tokens) - 1  # target at answer_pos predicts answer token
        answer_tok = self.val_offset + int(values[h])
        tokens.append(answer_tok)

        seq = np.full(self.seq_len + 1, self.pad_tok, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)
        seq[: len(tokens)] = tokens
        targets[answer_pos] = answer_tok

        return torch.from_numpy(seq[:-1]), torch.from_numpy(targets)


class SelectiveCopyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Selective copy benchmark: extract signal tokens scattered in noise and reproduce them."""

    def __init__(
        self,
        num_samples: int = 20_000,
        seq_len: int = 128,
        vocab_size: int = 64,
        num_signal: int = 16,
        seed: int = 1337,
    ) -> None:
        if seq_len < 2 * num_signal + 4:
            raise ValueError(f"seq_len ({seq_len}) too small for num_signal={num_signal}.")
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_signal = num_signal
        self.seed = seed
        self.noise_tok = 0
        self.trigger_tok = 1

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 3571)
        k = self.num_signal
        prefix_len = self.seq_len - k - 1

        seq = np.full(self.seq_len + 1, self.noise_tok, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)

        positions = np.sort(rng.choice(prefix_len, size=k, replace=False))
        signal = rng.integers(2, self.vocab_size, size=k)
        seq[positions] = signal
        seq[prefix_len] = self.trigger_tok
        seq[prefix_len + 1 : prefix_len + 1 + k] = signal
        targets[prefix_len : prefix_len + k] = signal

        return torch.from_numpy(seq[:-1]), torch.from_numpy(targets)


class PointerChasingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Multi-chain shuffled pointer chasing benchmark for latent reasoning depth.

    Generates `num_chains` disjoint pointer chains of length `num_hops` encoded as compact
    2-token edges `[node, parent_or_val]` in random shuffled order:
      Chain c: (node_{c,0}, val_c), (node_{c,1}, node_{c,0}), ..., (node_{c,H}, node_{c,H-1})
    Then queries one random chain at each hop depth 0..H (or only H if `query_all_hops=False`):
      ? node_{c*, d} -> val_{c*}

    Because there are `num_chains` distinct root values in context and edges are shuffled,
    shortcutting gives at most `1 / num_chains` accuracy; reaching ~100% requires genuinely
    traversing `num_hops` hops in latent space.

    Ideal for testing: Track 1 (Looped / Recurrent Depth) vs shallow & deep baselines.
    """

    def __init__(
        self,
        num_samples: int = 80_000,
        seq_len: int = 64,
        vocab_size: int = 64,
        num_chains: int = 3,
        num_hops: int = 4,
        num_values: int = 16,
        query_all_hops: bool = True,
        seed: int = 1337,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_chains = num_chains
        self.num_hops = num_hops
        self.num_values = num_values
        self.query_all_hops = query_all_hops
        self.seed = seed

        # Token layout:
        # 0: PAD, 1: SEP, 2: QUERY (?)
        # [3 .. 3+num_values-1]: root value tokens
        # [3+num_values .. vocab_size-1]: node ID tokens
        self.pad_tok = 0
        self.sep_tok = 1
        self.query_tok = 2
        self.val_offset = 3
        self.node_offset = 3 + num_values
        self.num_nodes_vocab = vocab_size - self.node_offset

        needed_nodes = num_chains * (num_hops + 1)
        if self.num_nodes_vocab < needed_nodes:
            raise ValueError(
                f"vocab_size ({vocab_size}) too small: need {needed_nodes} nodes, "
                f"have {self.num_nodes_vocab}."
            )
        if num_values < num_chains:
            raise ValueError(f"num_values ({num_values}) must be >= num_chains ({num_chains}).")
        n_queries = num_hops + 1 if query_all_hops else 1
        min_len = num_chains * (num_hops + 1) * 2 + 1 + n_queries * 2
        if seq_len < min_len:
            raise ValueError(f"seq_len ({seq_len}) must be >= {min_len}.")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 104729)
        c_cnt = self.num_chains
        h = self.num_hops

        nodes = rng.choice(self.num_nodes_vocab, size=c_cnt * (h + 1), replace=False) + self.node_offset
        nodes = nodes.reshape(c_cnt, h + 1)
        root_vals = rng.choice(self.num_values, size=c_cnt, replace=False) + self.val_offset

        edges: list[tuple[int, int]] = []
        for c in range(c_cnt):
            edges.append((int(nodes[c, 0]), int(root_vals[c])))
            for step in range(1, h + 1):
                edges.append((int(nodes[c, step]), int(nodes[c, step - 1])))

        order = rng.permutation(len(edges))
        seq = np.full(self.seq_len + 1, self.pad_tok, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)

        pos = 0
        for i in order:
            src_node, dst_tok = edges[i]
            seq[pos] = src_node
            seq[pos + 1] = dst_tok
            pos += 2
        seq[pos] = self.sep_tok
        pos += 1

        if self.query_all_hops:
            for depth in range(h + 1):
                c_star = int(rng.integers(0, c_cnt))
                seq[pos] = self.query_tok
                seq[pos + 1] = int(nodes[c_star, depth])
                targets[pos + 1] = int(root_vals[c_star])
                pos += 2
        else:
            c_star = int(rng.integers(0, c_cnt))
            seq[pos] = self.query_tok
            seq[pos + 1] = int(nodes[c_star, h])
            targets[pos + 1] = int(root_vals[c_star])

        return torch.from_numpy(seq[:-1]), torch.from_numpy(targets)
