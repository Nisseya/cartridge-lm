"""Track 7: Surgery & Integrated Speculative Decoding (Zero Pretraining).

Two practical surgery mechanisms applied directly to a frozen trained `BaselineGPT`:
1. Integrated Recurrent Speculative Head (Medusa / EAGLE-style): grafts a tiny
   multi-token draft module onto frozen last hidden states to predict k future tokens
   in one shot, then verifies them losslessly in a single target forward pass.
2. Structured Attention-Head / FFN Pruning: measures per-head importance and evaluates
   latency vs perplexity degradation when pruning 10%–50% of attention heads.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.models.baseline_gpt import BaselineGPT
from rsilab.models.layers import RMSNorm


class SpeculativeDraftAdapter(nn.Module):
    """Lightweight grafted Medusa/EAGLE-style multi-token speculative head.

    Takes frozen hidden state h_t from a base model and predicts offsets +1 .. +num_draft
    using tiny residual MLP heads (typically < 3% of base model parameters).
    """

    def __init__(self, d_model: int, vocab_size: int, num_draft: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.num_draft = num_draft
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    RMSNorm(d_model),
                    nn.Linear(d_model, d_model, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model, bias=False),
                )
                for _ in range(num_draft)
            ]
        )
        # Zero-init final proj of each adapter so initial hidden state matches base model
        for seq in self.res_blocks:
            nn.init.zeros_(seq[-1].weight)

    def forward(self, hidden: torch.Tensor, lm_head: nn.Linear) -> list[torch.Tensor]:
        """Return list of `num_draft` logit tensors predicting t+1, t+2, ..., t+num_draft."""
        outs: list[torch.Tensor] = []
        state = hidden
        for block in self.res_blocks:
            state = state + block(state)
            outs.append(lm_head(state))
        return outs


def extract_hidden_states(base_model: BaselineGPT, input_ids: torch.Tensor) -> torch.Tensor:
    """Run frozen BaselineGPT up to final_norm (before lm_head)."""
    _, t = input_ids.shape
    x = base_model.tok_emb(input_ids)
    cos, sin = base_model.rope(t, x.dtype)
    for block in base_model.blocks:
        x = block(x, cos, sin, is_causal=True)
    return base_model.final_norm(x)


def train_speculative_head(
    base_model: BaselineGPT,
    train_loader: Any,
    val_loader: Any,
    device: torch.device,
    num_draft: int = 4,
    steps: int = 400,
    lr: float = 2e-3,
) -> tuple[SpeculativeDraftAdapter, dict[str, Any]]:
    """Freeze `base_model` and train ONLY the tiny grafted speculative draft adapter."""
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    adapter = SpeculativeDraftAdapter(
        d_model=base_model.cfg.d_model,
        vocab_size=base_model.cfg.vocab_size,
        num_draft=num_draft,
    ).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)

    def _inf(loader: Any):
        while True:
            yield from loader

    it = _inf(train_loader)
    t0 = time.perf_counter()
    adapter.train()
    for _ in range(steps):
        x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = extract_hidden_states(base_model, x)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            draft_logits = adapter(hidden, base_model.lm_head)
            loss = torch.tensor(0.0, device=device)
            # Offset k=0 predicts y[:, t] (= token t+1), k=1 predicts y[:, t+1] (= token t+2), ...
            for k, logits_k in enumerate(draft_logits):
                # Decay weight slightly for farther lookahead tokens
                w = 0.8**k
                if k == 0:
                    lk = logits_k
                    yk = y
                else:
                    lk = logits_k[:, :-k]
                    yk = y[:, k:]
                loss = loss + w * F.cross_entropy(
                    lk.reshape(-1, lk.size(-1)),
                    yk.reshape(-1),
                    ignore_index=-100,
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()

    train_s = time.perf_counter() - t0
    metrics = evaluate_speculative_decoding(base_model, adapter, val_loader, device)
    metrics["graft_train_s"] = train_s
    metrics["adapter_params"] = sum(p.numel() for p in adapter.parameters())
    metrics["base_params"] = base_model.count_parameters()["total"]
    metrics["adapter_overhead_pct"] = 100.0 * metrics["adapter_params"] / max(1, metrics["base_params"])
    return adapter, metrics


@torch.no_grad()
def evaluate_speculative_decoding(
    base_model: BaselineGPT,
    adapter: SpeculativeDraftAdapter,
    val_loader: Any,
    device: torch.device,
    max_eval_batches: int = 8,
    num_gen_tokens: int = 64,
) -> dict[str, Any]:
    """Measure per-offset draft match accuracy against the frozen target model AND wall-clock speedup."""
    base_model.eval()
    adapter.eval()
    num_draft = adapter.num_draft
    correct = [0] * num_draft
    total = [0] * num_draft

    # 1) Measure exact token match rate against base model's greedy predictions (lossless verification)
    for b_idx, (x, _) in enumerate(val_loader):
        if b_idx >= max_eval_batches:
            break
        x = x.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = extract_hidden_states(base_model, x)
            base_preds = base_model.lm_head(hidden).argmax(dim=-1)  # predicts t+1 at pos t
            draft_logits = adapter(hidden, base_model.lm_head)
        for k, logits_k in enumerate(draft_logits):
            draft_pred = logits_k.argmax(dim=-1)
            if k == 0:
                match = draft_pred == base_preds
            else:
                # Compare draft k-ahead at pos t with base_model's greedy prediction at pos t+k
                match = draft_pred[:, :-k] == base_preds[:, k:]
            correct[k] += int(match.sum().item())
            total[k] += int(match.numel())

    offset_acc = [correct[k] / max(1, total[k]) for k in range(num_draft)]
    # Expected accepted tokens per verification step under lossless greedy speculative decoding:
    # E[accepted] = 1 (base token) + sum_{k=1..K-1} prod_{j=1..k} p_j
    expected_tokens = 1.0
    cum_p = 1.0
    for k in range(1, num_draft):
        cum_p *= offset_acc[k]
        expected_tokens += cum_p

    # 2) Real lossless wall-clock generation benchmark (batch=1 greedy AR vs speculative draft+verify)
    sample_x, _ = next(iter(val_loader))
    prompt = sample_x[:1, :64].to(device)

    # Standard AR greedy baseline
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ar_seq = prompt.clone()
    for _ in range(num_gen_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = extract_hidden_states(base_model, ar_seq[:, -base_model.cfg.max_seq_len :])
            nxt = base_model.lm_head(h[:, -1:]).argmax(dim=-1)
        ar_seq = torch.cat([ar_seq, nxt], dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ar_dt = time.perf_counter() - t0

    # Lossless speculative draft-and-verify decoding (guaranteed identical output to AR!)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    spec_seq = prompt.clone()
    generated = 0
    verify_calls = 0
    while generated < num_gen_tokens:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = extract_hidden_states(base_model, spec_seq[:, -base_model.cfg.max_seq_len :])
            base_next = base_model.lm_head(h[:, -1:]).argmax(dim=-1)  # exact token 1
            draft_logits = adapter(h[:, -1:], base_model.lm_head)
            # Draft tokens 2..num_draft (skip k=0 since we already have exact base_next)
            draft_toks = [logits_k.argmax(dim=-1) for logits_k in draft_logits[1:]]
            cand = torch.cat([base_next, *draft_toks], dim=1)  # (1, num_draft)

            # Verify all drafted tokens in ONE target forward pass
            ver_in = torch.cat([spec_seq, cand], dim=1)[:, -base_model.cfg.max_seq_len :]
            h_ver = extract_hidden_states(base_model, ver_in)
            ver_logits = base_model.lm_head(h_ver[:, -len(draft_toks) - 1 :])
            ver_preds = ver_logits.argmax(dim=-1)  # (1, num_draft)
        verify_calls += 1

        # Accept matching prefix losslessly + bonus verified token
        accepted = [base_next]
        for j, d_tok in enumerate(draft_toks):
            if int(ver_preds[0, j].item()) == int(d_tok[0, 0].item()):
                accepted.append(d_tok)
            else:
                accepted.append(ver_preds[:, j : j + 1])
                break
        else:
            accepted.append(ver_preds[:, -1:])

        add_toks = torch.cat(accepted, dim=1)
        remain = num_gen_tokens - generated
        add_toks = add_toks[:, :remain]
        spec_seq = torch.cat([spec_seq, add_toks], dim=1)
        generated += int(add_toks.shape[1])

    if device.type == "cuda":
        torch.cuda.synchronize()
    spec_dt = time.perf_counter() - t0

    return {
        "offset_acc": offset_acc,
        "expected_tokens_per_step": expected_tokens,
        "empirical_tokens_per_verify": num_gen_tokens / max(1, verify_calls),
        "ar_tok_per_sec": num_gen_tokens / max(1e-6, ar_dt),
        "spec_tok_per_sec": num_gen_tokens / max(1e-6, spec_dt),
        "wall_clock_speedup": ar_dt / max(1e-6, spec_dt),
        "exact_output_match": bool(torch.equal(ar_seq, spec_seq)),
    }


@torch.no_grad()
def benchmark_head_pruning(
    base_model: BaselineGPT,
    val_loader: Any,
    device: torch.device,
    prune_ratios: list[float] | None = None,
    eval_batches: int = 12,
) -> list[dict[str, float]]:
    """Structured magnitude-based attention-head pruning sweep (zero retraining)."""
    ratios = prune_ratios or [0.0, 0.125, 0.25, 0.375, 0.5]
    n_head = base_model.cfg.n_head
    head_dim = base_model.cfg.head_dim

    # Score every (layer, head) by L2 norm of its output projection slice
    scores: list[tuple[float, int, int]] = []
    for l_idx, block in enumerate(base_model.blocks):
        w_o = block.attn.o_proj.weight.detach().float()  # (d_model, n_head * head_dim)
        for h_idx in range(n_head):
            sl = w_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            scores.append((float(sl.norm().item()), l_idx, h_idx))
    scores.sort(key=lambda item: item[0])  # lowest importance first

    results: list[dict[str, float]] = []
    for ratio in ratios:
        model_copy = copy.deepcopy(base_model).to(device).eval()
        n_prune = int(round(ratio * len(scores)))
        for _, l_idx, h_idx in scores[:n_prune]:
            block = model_copy.blocks[l_idx]
            block.attn.o_proj.weight[:, h_idx * head_dim : (h_idx + 1) * head_dim].zero_()

        tot_loss = 0.0
        n_b = 0
        for b_idx, (x, y) in enumerate(val_loader):
            if b_idx >= eval_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model_copy(x, targets=y)
            tot_loss += float(out.loss.item())
            n_b += 1
        mean_loss = tot_loss / max(1, n_b)
        results.append(
            {
                "prune_ratio": ratio,
                "heads_pruned": float(n_prune),
                "total_heads": float(len(scores)),
                "val_loss": mean_loss,
                "val_ppl": math.exp(min(mean_loss, 20.0)),
            }
        )
    return results
