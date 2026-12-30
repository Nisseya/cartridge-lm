# Cartridge-LM: Decoupling Frozen World Brains from Sub-Megabyte Motor Tool Cartridges

**Nisseya** · Independent Systems & ML Architecture Note (`v2.4`)  
Code & SDK: `https://github.com/Nisseya/cartridge-lm` · Weights: `.safetensors` Model × MCP Collection

---

> **TL;DR** — Local tool-using LLMs force a single monolithic network to both **reason about the world** and **memorize brittle tool syntax**. Stuffing `SKILL.md` manuals burns `3×` more tokens and collapses to `0–4%` single-pass accuracy when escaping 200-line code modules into JSON; agentic retry loops recover only `38%` while burning `4.3×` tokens and `60×` latency; internal backbone LoRAs break low-bit `NVFP4`/Metal engines and invalidate multi-turn prefix KV-caches on every tool switch.
>
> **Cartridge-LM** separates a **Frozen World Brain** (`Qwen4-35B-NVFP4`, `0%` tool docs in prompt, $\Delta\theta_{\text{brain}} = 0$) from a compact **`19.3M`-parameter Motor Cerebellum** modulated by hot-swappable **`0.92–2.62 MB` `.safetensors` Cartridges**. Below we present the mathematical formulation, scaling laws across **163 compiled cartridges** and **150 live long-code tasks** on a single `16 GB` RTX 5080, cross-brain `.safetensors` portability (`Qwen4-35B` $\to$ `Qwen3.5-4B` with zero recompilation), and an honest engineering post-mortem of **where the architecture breaks** ($K \ge 32$ flat-router collapse, pointer decay past $2.3\times$ training context, and a null result on mean MMLU forgetting).

<p align="center">
  <img src="figures/v25/fig1_architecture_overview.png" alt="Cartridge-LM Dual-Organ Topology" width="100%">
</p>

---

## 1. The Local Tool-Use Trilemma

Deploying a frontier local model (`Qwen4-35B-A3B` quantized to `NVFP4` on a `16 GB` consumer GPU or Apple Silicon unified memory) across dozens of Model Context Protocol (MCP) servers exposes three conflicting failure modes:

1. **Prompt stuffing wastes context capacity and breaks on strict DSLs.** Injecting `SKILL.md` manuals and JSON schemas consumes `1,000–2,500` prompt tokens per tool. Even with the full manual in context, `Qwen4-35B` commits `113` Chromium layout/CSS errors across `36` non-IT slide decks (`22.2%` zero-error rate) while burning `90,100` tokens, and drops from `92%` (`~80` lines) to **`0–4%`** (`150–300` lines) when asked to escape multi-hundred-line Python code inside a single-line JSON tool call.
2. **Agentic self-repair loops carry a steep token and latency tax.** Wrapping a raw `35B` model in an AST/JSON error-feedback loop (up to 3 attempts) still fails on `62%` of `150–300` line modules (`38%` success) while multiplying `35B` token generation by **`4.3×`** (`~10,050` vs. `~2,310` tokens) and wall-clock latency by **`60×`** (`27.1 s` vs. `0.45 s`).
3. **Internal backbone LoRAs break low-bit kernels and multi-turn KV-caches.** Injecting an adapter $\Delta W_p$ inside the LLM's transformer blocks alters intermediate hidden states $h_t^{(\ell)}$ at every layer. Switching from a SQL LoRA to a Git LoRA mid-session invalidates `100%` of cached prefix KV blocks, cannot be fused on the fly into locked `NVFP4`/Metal streaming weights, and ties every tool adapter to a single host model dimension.

**Core architectural hypothesis.** World reasoning and tool serialization obey opposite statistical regimes:
- **World comprehension is high-entropy and open-ended** (designing an algorithm, selecting relevant legal figures, or reasoning over domain trade-offs). It requires a large frozen foundation model unpolluted by syntactic noise.
- **Tool serialization is low-entropy and structurally rigid** (emitting valid Marp slide splitters, 6-argument CSV aggregations, or valid JSON framing around an authored code block). It is a deterministic motor translation of facts and plans *already present* in the Brain's context window.

---

## 2. Mathematical Formulation

### 2.1 Asymmetric Dual-Organ Factorization

Cartridge-LM partitions system parameters into three disjoint sets (Figure 1):

$$\Theta = \Big(\theta_{\text{brain}},\; \psi_0,\; \{\varphi_p\}_{p=1}^{K}\Big), \qquad \Delta\theta_{\text{brain}} \equiv 0$$

where $\theta_{\text{brain}}$ denotes the frozen World Brain (`Qwen4-35B-NVFP4` or `Qwen3.5-4B`), $\psi_0$ denotes the shared `19.3M`-parameter Organ-2 base (`SpecEncoder` $E_\omega$, Affordance Router/Bridge, and `5`-layer `512`-dim Motor Cerebellum), and each tool $p \in \{1, \dots, K\}$ is packaged as an independent self-contained `.safetensors` cartridge:

$$\varphi_p = \Big(a_p \in \mathbb{R}^{d_c},\; M_p \in \mathbb{R}^{L_s \times d},\; \big\{(A_m^{(\ell)}, B_m^{(\ell)})\big\}_{\ell=1, m \in \mathcal{M}}^{5}\Big)$$

Because information flows strictly **one-way** from the Brain/Aligner context states $H_{\text{ctx}} \in \mathbb{R}^{T \times d_b}$ into Organ 2, swapping $\varphi_p \to \varphi_q$ between turns $t$ and $t+1$ leaves every Brain KV-cache tensor $(K_{1:t}^{(\ell)}, V_{1:t}^{(\ell)})$ bit-exact in GPU memory.

### 2.2 Affordance Routing, Dynamic NTK RoPE & Head+Tail Trigger

Offline (once per MCP, `4–45 s` on one GPU), a 2-layer bidirectional `SpecEncoder` $E_\omega$ maps the tool's tokenized manual and JSON schema $\text{Spec}_p$ into a `1.8 KB` BF16 routing key $a_p$ and initial grammar memory $M_p^{(0)}$:

$$(a_p,\; M_p^{(0)}) = E_\omega(\text{Spec}_p), \qquad a_p \in \mathbb{R}^{896},\quad M_p^{(0)} \in \mathbb{R}^{96 \times 512}$$

At inference time, only the compact bank $\{a_p\}_{p=1}^K$ resides permanently in VRAM (`28 KB` at $K=16$, `112 KB` at $K=64$). When a causal context aligner trained at $T_0 = 1,024$ tokens processes `250–600` line code payloads ($T \le 6,144$), standard RoPE phase wraps around and the opening user command in tokens $1..64$ gets diluted by thousands of trailing code/docstring tokens. Cartridge-LM `v2.4` applies **Dynamic NTK RoPE scaling** for $T > T_0$ (bit-exact for $T \le T_0$):

$$\theta_i^{\text{eff}}(T) = \Big(b_0 \cdot \alpha(T)^{\frac{d_h}{d_h - 2}}\Big)^{-2i / d_h}, \qquad \alpha(T) = \max\!\left(1,\; \frac{T}{T_0}\right)$$

and fuses the mean opening command window $\bar{h}_{1:64}$ with the final state $h_T$:

$$h_{\text{trig}} = h_T + W_{\text{head}} \left(\frac{1}{\min(T, 64)} \sum_{t=1}^{\min(T, 64)} h_t\right)$$

Tool selection is a single margin-regularized bilinear pointer over $\{\varnothing, 1, \dots, K\}$ (`0.20 ms` median latency):

$$s_\varnothing = u_\varnothing^\top \tanh(W_{\text{null}} h_{\text{trig}}) + \tau, \qquad s_p = \frac{\langle \text{RMSNorm}(W_q h_{\text{trig}}),\; \text{RMSNorm}(W_a a_p)\rangle}{\sqrt{d_c}}, \qquad p^* = \arg\max_{j \in \{\varnothing, 1..K\}} s_j$$

If $p^* = \varnothing$ (no tool required), Organ 2 exits immediately and the Brain answers directly in prose, math, or code (`20/20` adversarial LaTeX and SQL/Python keyword traps rejected cleanly at $\tau \ge 0$).

<p align="center">
  <img src="figures/v25/fig2_cerebellum_circuit.png" alt="Inside Organ 2: Tri-Source Layer and 3-Mode Output Head" width="96%">
</p>

### 2.3 Tri-Source Motor Cerebellum & SwiGLU Gate LoRAs

When $p^* \neq \varnothing$, the bridge compresses $H_{\text{ctx}}$ via 16 learned queries into $Z_{\text{intent}} \in \mathbb{R}^{16 \times 512}$ while forwarding raw token-level states $W_{\text{ctx}} H_{\text{ctx}} \in \mathbb{R}^{T \times 512}$ alongside cartridge memory $M_{p^*} \in \mathbb{R}^{96 \times 512}$ (Figure 2):

$$C_{p^*} = \big[\, M_{p^*} \;;\; W_{\text{ctx}} H_{\text{ctx}} \;;\; Z_{\text{intent}} \,\big] \in \mathbb{R}^{(96 + T + 16) \times 512}$$

> **Why all three memory streams are required.** Compressing the prompt into $Z_{\text{intent}}$ alone conveys *which* action structure to emit (`88%` routing) but bottlenecks high-entropy strings (`0.0%` verbatim entity/number recall). Exposing raw $W_{\text{ctx}} H_{\text{ctx}}$ restores `100%` exact fact copying, while cartridge-specific Rank-$r$ LoRAs modulate Causal Self-Attention ($Q,K,V,O$), Tri-Source Cross-Attention ($Q,K,V,O$), and the **SwiGLU FFN gate**:
> $$\text{FFN}_{p^*}^{(\ell)}(x) = W_{\text{down}}^{(\ell)} \Big(\text{SiLU}\big((W_{\text{gate}}^{(\ell)} + \tfrac{\alpha}{r} B_{\text{gate}, p^*}^{(\ell)} A_{\text{gate}, p^*}^{(\ell)}) x\big) \odot W_{\text{up}}^{(\ell)} x\Big)$$
> Allowing $\varphi_p$ to steer $W_{\text{gate}}^{(\ell)}$ lets a tiny `0.92–2.62 MB` cartridge unlock rigid unseen DSL tokens (`Marp/CSS` directives, `Typst` headers) without altering $\psi_0$.

### 2.4 Hybrid 3-Mode Output Head & Multi-Span Atomic Pointers `<SPAN_k>`

At each decoder step $t$ with top-layer state $x_t^{(5)} \in \mathbb{R}^{512}$, short arguments and JSON/DSL syntax combine vocabulary generation and pointer copying via learned gate $\lambda_t = \sigma(w_{\text{gate}}^\top x_t^{(5)})$:

$$P(y_t \mid y_{<t}, C_{p^*}) = \lambda_t P_{\text{vocab}}(y_t \mid x_t^{(5)}) + (1 - \lambda_t) \sum_{i : x_i = y_t} \alpha_{t, i}^{\text{copy}}$$

However, copying a `250`-line (`2,500`-token) code block token-by-token compounds per-step error $(1 - \varepsilon)^{700} \to 0$ and suffers `scatter_add` probability hijacking from repeated loop identifiers (`self`, `i`, `\n`), while forcing the `35B` Brain to escape quotes and newlines inside single-line JSON collapses to `0–4%` (Figure 3).

<p align="center">
  <img src="figures/v25/fig3_multispan_pointer.png" alt="Multi-Span Atomic Pointers vs Monolithic JSON and Token Copy" width="100%">
</p>

Cartridge-LM `v2.4` introduces **Multi-Span Atomic Pointers**. Whenever the decoder predicts the control token `<SPAN>` on its $k$-th occurrence ($k \in \{1, \dots, M\}$, e.g., `path`, `entry_fn`, `code`), an ordinal-conditioned query $q_k = x_t^{(5)} + e_{\text{ord}}(k)$ extracts start and end token indices $(s_k^*, e_k^*)$ across $H_{\text{ctx}}$ in **$O(1)$ steps**:

$$\ell_{\text{start}}^{(k)}(i) = \frac{(W_s q_k)^\top K_{\text{span}}(i)}{\sqrt{d}} + b_{\text{open}}(i), \qquad s_k^* = \arg\max_{1 \le i \le T} \ell_{\text{start}}^{(k)}(i)$$

$$e_k^* = \arg\max_{s_k^* \le j \le T} \frac{\big(W_e [q_k \,;\, K_{\text{span}}(s_k^*)]\big)^\top K_{\text{span}}(j)}{\sqrt{d}}$$

Here $b_{\text{open}}(i) = u_{\text{delim}}^\top \tanh\!\big(W_{\text{delim}} [e_{x_{i-3}} ; e_{x_{i-2}} ; e_{x_{i-1}}]\big)$ scores the 3 preceding context tokens so $s_k^*$ locks onto true opening fences (`` `path` `` or ```` ```python\n ````) without false-firing on backticks inside Python docstrings. The runtime slices the exact UTF-8 character span $\text{ctx}[\text{char\_start}(s_k^*) : \text{char\_end}(e_k^*)]$, applies deterministic `json.dumps` escaping, and feeds `<SPAN_DONE>` enriched with $K_{\text{span}}(e_k^*)$ at step $t+1$ so span $k+1$ advances causally past span $k$.

---

## 3. Scaling Laws: Payload Length, Compression & Sample Complexity

All experiments were executed locally on a single **`NVIDIA GeForce RTX 5080 (16 GB VRAM)`**, running `Basalt` (`Qwen4-35B-A3B-NVFP4` streaming MoE, `~390 tok/s`) co-resident in GPU memory alongside the BF16 Cartridge-LM Sidecar (`677 MB` allocated VRAM) and live Stdio MCP servers (`SQL`, `Git`, `Typst`, `DWA/Headless Chromium`, `CodeFS`, `DataOps`).

### 3.1 Payload Length Crossover & Retry Economics (`N = 150`)

To measure the exact crossover between monolithic JSON tool-calling and Multi-Span cartridges, we evaluated `25` algorithmic tasks (`Dijkstra`, `Tarjan SCC`, `Kalman`, `Merkle`, `Cholesky`, `A*`, etc.) across `6` progressive complexity buckets (`B1` at `~84` lines / `817` tokens up to `B6` at `~614` lines / `5,962` tokens, `N = 150` live modules). We compare **Cartridge-LM `v2.4`** (1 pass, Brain writes clean Markdown Python once + `35`-step `<SPAN_k>` extraction) against **1-Span ablation** (span on `code` only, token-copy on `path`/`entry_fn`), **Raw `Qwen4-35B` JSON (`@1` pass)**, and **Raw `Qwen4-35B` JSON with an agentic AST/JSON error-feedback retry loop (`@3` attempts)**.

<p align="center">
  <img src="figures/v25/fig4_payload_crossover.png" alt="Payload Crossover and Token Economics across N=150 Live Modules" width="100%">
</p>

| Bucket (Mean Lines / Toks) | `v2.4` Lossless Ser. `[95% CI]` | `1-Span` Ser. | `Raw 35B JSON @1` | `Raw 35B JSON @3 Retries` | Mean `35B` Toks (`v2.4` vs `Raw@3`) | Serialization Wall Time (`v2.4` vs `Raw@3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B1`** (`84 L` · `817` tok) | **`100.0%`** `[86.7, 100]` | `0.0%` | `92.0%` | `100.0%` `[86.7, 100]` | `722` vs `1,255` (`1.7×`) | `0.43 s` vs `3.05 s` |
| **`B2`** (`156 L` · `1,499` tok) | **`100.0%`** `[86.7, 100]` | `0.0%` | `60.0%` | `96.0%` `[80.5, 99.3]` | `1,362` vs `3,078` (`2.3×`) | `0.45 s` vs `7.15 s` |
| **`B3`** (`233 L` · `2,456` tok) | **`92.0%`** `[75.0, 97.8]` | `0.0%` | **`0.0%`** | `32.0%` `[17.2, 51.6]` | `2,172` vs `9,883` (**`4.5×`**) | **`0.46 s`** vs `25.48 s` |
| **`B4`** (`281 L` · `2,708` tok) | **`100.0%`** `[86.7, 100]` | `0.0%` | **`4.0%`** | `44.0%` `[26.7, 62.9]` | `2,446` vs `10,215` (**`4.2×`**) | **`0.45 s`** vs `28.73 s` |
| **`B5`** (`479 L` · `4,768` tok) | **`56.0%`** `[37.1, 73.3]` | `0.0%` | `0.0%` | `24.0%` `[11.5, 43.4]` | `4,230` vs `15,604` (`3.7×`) | `0.46 s` vs `50.92 s` |
| **`B6`** (`614 L` · `5,962` tok) | **`48.0%`** `[30.0, 66.5]` | `0.0%` | `0.0%` | `12.0%` `[4.2, 30.0]` | `5,297` vs `18,952` (`3.6×`) | `0.49 s` vs `82.54 s` |

Three empirical laws stand out from Figure 4:
1. **Sharp monolithic JSON cliff above `150` lines.** Raw `35B` single-line JSON drops from `92%` (`B1`) to **`2%` (`1/50`)** across `B3–B4` (`150–300` lines). Even granting 3 full error-feedback retries recovers only **`38%` (`19/50`)** while burning **`4.3×` more `35B` tokens** and **`60×` wall-clock time** (`27.1 s` vs. `0.45 s`), whereas Cartridge-LM `v2.4` achieves **`96.0%` (`48/50`) in a single `35`-step pass**.
2. **Why `All-Span` beats `1-Span` (`98%` vs. `0%` on unseen path topologies).** Benchmark paths used 3-level nested directories (`pkg/b4_220_300_lines/dijkstra_00.py`), whereas training episodes only contained 2-level paths (`pkg/mod.py`). `1-Span` (which token-copies `path` and `entry_fn`) collapsed to `0%` out-of-distribution, whereas `v2.4` `All-Span` ($M=3$) generalized `98/100` (`B1–B4`) because delimiter-anchored span pointers are invariant to internal identifier length and slash depth.
3. **Honest extrapolation decay past $2.3\times$ training horizon (`B5–B6`).** Beyond `4,700` tokens (shaded region in Figure 4a), `codefs`—compiled strictly at `max_ctx = 2,048`—degrades to `56%` and `48%` when dense multi-class docstrings embed inline backtick literals (Section 5.2).

### 3.2 Cartridge Compression & Sample Efficiency (`99` Multi-Seed Compilations)

How small can a motor cartridge be, and how many examples are needed to compile a new MCP tool? We ran a `99`-compilation grid (`3` seeds per cell) across `CodeFS` (All-Span Python), `DWA` (Marp/CSS validated in Headless Chromium), and `DataOps` (6-argument typed CSV pipelines), sweeping training set size $N \in \{8, 16, 32, 64, 128, 256\}$ and LoRA rank $r \in \{2, 4, 8, 16, 32\}$ (Figure 5a–b).

<p align="center">
  <img src="figures/v25/fig5_scaling_and_limits.png" alt="Sample Efficiency, Sub-Megabyte Rank Compression, and Flat Router Scaling Cliff" width="100%">
</p>

- **Sub-megabyte saturation (`r = 4`, `0.92 MB`).** Reducing cartridge rank from $r = 32$ (`5.09 MB`) down to **$r = 4$ (`0.92 MB` BF16 `.safetensors`)** preserves **`100.0 ± 0.0%`** live MCP execution across all three servers (`9/9` seed-MCP runs at `100%`). Even $r = 2$ (`0.64 MB`) achieves `99.4%` mean oracle accuracy (`100%` `CodeFS`, `100%` `DataOps`, `98.3 ± 2.9%` `DWA`). Confirming low intrinsic dimensionality, tool syntax does not require heavyweight parameter footprints.
- **`32–64` episodes saturate motor compilation.** `CodeFS` reaches `100.0 ± 0.0%` at **`32` episodes**; `DWA` and `DataOps` reach `98.3 ± 2.9%` and `96.7 ± 5.8%` at **`64` episodes**. Furthermore, the zero-human CLI auto-compiler (`cartridge compile --llm-url`, synthesizing training traces directly from live `tools/list` introspection via local `Basalt 35B`) achieves **`100.0 ± 0.0%`** on `DataOps`, **`95.6 ± 7.7%`** on `CodeFS`, and **`80.0 ± 6.7%`** on `Git` across 3 seeds without a single human-written example.

---

## 4. Systems Endurance, Cross-Domain DSLs & Cross-Brain Portability

Beyond single-turn code serialization, separating $\theta_{\text{brain}}$ from $\varphi_p$ unlocks three system-level capabilities verified live:

| Systems Capability | Evaluation Protocol | Baseline (`Raw 35B` / Internal LoRA) | `Cartridge-LM v2.4` |
| --- | --- | --- | --- |
| **Non-IT Cross-Domain Layout DSL** | `N = 36` unseen decks (Law, Medicine, Finance, Energy, History) rendered in Headless Chromium | `8/36` (`22.2%`) `0`-error · `113` layout defects · `90,100` `35B` tokens | **`32/36` (`88.9%`) `0`-error** · `34` defects · `30,071` tokens (**`-66.6%`**) |
| **Multi-Turn Endurance & Hot-Swap** | `350` live turns (`10 × 35`) cycling `6` MCPs + mid-session `5.5 s` `typst_v2` hot-patch | `0.0%` KV reuse on internal LoRA swap | **`348/350` (`99.43%`) tool success** · `98.48%` warm KV hit · `0.258 s` TTFT · **`-1.15 MB` VRAM drift** |
| **Zero-Recompile Cross-Brain Transfer** | `Qwen3.5-4B` driving **`Qwen4-35B`'s exact `.safetensors` cartridges** (0 weight edits) | Impossible (incompatible hidden dims & layer counts) | **`11/12` (`91.7%`) `STD-12` lossless ser.** (`9/9` of valid `4B` code) · **`9/12` (`75.0%`) `0`-err Chromium decks** |

Because `.safetensors` cartridges operate in Organ 2's standardized `512`-dim action space rather than the host LLM's internal residual stream, a cartridge compiled once alongside `Qwen4-35B` transfers directly to `Qwen3.5-4B`—turning MCP cartridges into **model-agnostic motor plugins**.

---

## 5. Where It Breaks: Empirical Boundaries & Engineering Post-Mortem

Pushing the system across `64` compiled cartridges, `6,000`-token contexts, and `1,463` forgetting benchmarks exposed four concrete boundaries that define when—and how—this architecture should be used.

### 5.1 The Flat Router Cliff at $K \ge 32$ (Figure 5c)
We compiled **`64` distinct real `.safetensors` cartridges** spanning 8 crowded overlapping families (`db`, `devops`, `code`, `data`, `docs`, `sec`, `sci`, `ops`, e.g., `sqlite_analytics` vs. `duckdb_olap` vs. `clickhouse_logs`). Every single cartridge compiled cleanly (`23.5 min` total) and achieved **`320/320` (`100.0%`)** schema-valid greedy JSON synthesis. Up to **$K = 16$** simultaneously mounted tools, the single-vector (`d_c = 896`) bilinear router holds **`95.49 ± 5.50%`** holdout accuracy and **`94.44 ± 3.66%`** on adversarial intra-family near-synonym traps (`100.0%` at $K=4$, `99.86%` at $K=8$, `0.20 ms` latency).

At **$K \in \{32, 48, 64\}$**, however, flat joint router training abruptly collapsed to uniform chance $1/K$ (`3.16%`, `2.08%`, `1.56%`).
- **Root cause.** Backpropagating cold updates through `SpecEncoder` across all $K$ specifications simultaneously with small minibatches ($B = 8 \ll K + 1$) leaves `>87%` of classes unsampled per step without temperature-scaled InfoNCE normalization, causing prototype keys $\{a_p\}$ to collapse onto a degenerate cone.
- **Architectural takeaway.** For $K \le 16$ active tools, flat single-vector routing is exact and virtually free (`28 KB` VRAM). Scaling to $K \in [32, 256+]$ crowded tools requires either **freezing `SpecEncoder` with full-bank contrastive InfoNCE batches** or **two-stage hierarchical routing** (`8` family keys $\to$ `8` intra-family cartridge keys).

### 5.2 Pointer Extrapolation Past $2.3\times$ Compile Horizon & Co-Resident KV Budgeting
In Battery 4 (`Figure 4a`), Affordance routing (`Head+Tail` + Dynamic NTK RoPE) stayed **`150/150` (`100.0%`)** all the way to `6,000` tokens. However, `codefs` span extraction—compiled strictly on episodes up to `max_ctx = 2,048` tokens—held `98.0%` up to `2,708` tokens (`B1–B4`) and then degraded to `56.0%` (`4,768` tok) and `48.0%` (`5,962` tok) when padded multi-class docstrings introduced repeated inline backticks at $2.3\times\text{–}2.9\times$ the training window. Compiling `codefs` directly with `max_ctx = 6,144` (matching target deployment length) is required for `500+` line modules.

On the systems side, reserving `2,550 MiB` of VRAM for PyTorch on a `16 GB` GPU (when the Sidecar + 7 cartridges only consume **`677 MiB`**) starved `Basalt`'s elastic KV allocator down to a `4,096`-token ceiling. Setting `reserve_mib = 1,200` recovers the full `16,384`-token `Basalt` KV window while leaving `500+ MiB` of headroom for Organ 2.

### 5.3 Honest Null Result on Mean MMLU Forgetting (`1,213` MMLU + `250` GSM8K)
A common claim in adapter papers is that fine-tuning internal LoRAs for tool use catastrophically degrades general reasoning. We tested this claim rigorously on `Qwen3.5-4B` across **`1,213` real MMLU test questions** (8 subjects) and **`250` GSM8K math problems**, comparing the **Frozen Brain (= External Cartridge-LM, `0.0` weight drift)** against a **1-MCP internal LoRA** and a **6-MCP Rank-16 internal backbone LoRA** (`360` SFT steps across attention & MLP projections):

- **Mean benchmark scores did *not* collapse:** MMLU remained **`75.52%` (`916/1,213`)** vs. **`75.52%` (`916/1,213`, exact McNemar $p = 1.0$)**, and GSM8K shifted from `76.0%` (`190/250`) to `78.4%` (`196/250`, $p = 0.471$).
- **What actually happens under the surface:** While aggregate accuracy stayed flat, the 6-MCP internal LoRA **silently flipped `92 / 1,213` (`7.6%`) individual MMLU predictions** (`46` previously correct answers broken, offset by `46` flips in the opposite direction; e.g., `college_mathematics` dropped `53.0% -> 47.0%` while `college_computer_science` rose `58.0% -> 65.0%`), compared to **`0 / 1,213` flips** for Cartridge-LM.

> **Takeaway for practitioners.** Do not choose external cartridges out of fear that a well-regularized Rank-16 LoRA will destroy MMLU averages. Choose external cartridges when you need **strict bit-exact output invariance (`0` answer flips)**, **compatibility with locked `NVFP4`/Metal inference engines**, **`98.5%` multi-turn KV-cache preservation across mid-session tool switches**, and **zero-recompile portability across model sizes (`35B` $\to$ `4B`)**.

### 5.4 The Cognitive vs. Motor API Boundary
Finally, ablations on chart-type selection and stylistic writing confirm a clean division of labor: **a `19.3M` motor cartridge should never make editorial or semantic decisions**. Selecting *which* visualization (`scatter` vs. `stacked bar`) suits an implicit dataset or authoring domain prose belongs in the `35B` World Brain; translating the Brain's explicit structural plan into defect-free CSS, SQL, or multi-span JSON belongs in the `0.92 MB` cartridge. MCP schemas designed around typed structural slots rather than monolithic raw-prose blobs align naturally with this boundary.

---

## 6. Reproducibility & Artifacts

- **Cross-Platform SDK (`CUDA` / macOS `MPS` Metal / `CPU`, zero mandatory Triton at runtime)**: `src/cartridge_lm/` (`cartridge doctor`, `cartridge inspect`, `cartridge compile`, `cartridge run`).
- **Pre-Compiled BF16 `.safetensors` Bundle**: `release/hf_collection/cartridge-lm-qwen4-v2.4/` (`sidecar.safetensors` + per-MCP `.safetensors` cartridges, zero Python `pickle`).
- **Overnight Marathon Raw Logs & CI95 / McNemar Tables**: `runs/overnight_8h/overnight_8h_full_results.json`.
