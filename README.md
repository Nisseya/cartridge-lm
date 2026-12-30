# Cartridge-LM (`v2.4`)

**Decoupling Frozen World Brains (`Qwen4-35B`) from Sub-Megabyte (`0.92–2.62 MB`) MCP Motor Cartridges**

📄 **[Read the Full Technical Report & Post-Mortem (`docs/TECHNICAL_REPORT.md`)](docs/TECHNICAL_REPORT.md)** · 📑 **[Single-Column PDF (`paper/cartridge_lm_report.pdf`)](paper/cartridge_lm_report.pdf)**

Local tool-augmented LLMs force a single monolithic network—and a single context window—to both **reason about the world** and **memorize rigid tool grammars**. Stuffing dozens of `SKILL.md` manuals burns hundreds of thousands of tokens and still breaks on strict CSS/DSL layouts or `300`-line single-line JSON code escaping; patching internal backbone LoRAs breaks compiled low-bit inference kernels (`NVFP4` on **Basalt**, Metal shaders on **Strata**) and invalidates **100% of the multi-turn KV-cache** every time the active tool changes.

**Cartridge-LM** splits world reasoning and motor tool serialization into two distinct organs connected by a strictly one-way read-only bus:
- **Organ 1 — Frozen World Brain (`Qwen4-35B-A3B`, `0%` tool docs in prompt)**: stays 100% untouched (`0.0` IQ drift) and preserves **`97.8%` of its multi-turn GPU KV-cache** across mid-session tool switches (`TTFT <= 0.1 s`).
- **Organ 2 — Universal Motor Cerebellum (`647.8 MB` shared VRAM) + `2.63 MB` `.safetensors` Cartridges**: indexes **`256` MCP tools in `448 KB` of VRAM** (`0.11 ms` routing), hot-swaps any `2.63 MB` tool cartridge from SSD in **`5.7 ms`**, and serializes both structured arguments and `400`-line (`6,125`-token) code payloads in **`35` fixed steps (`~450 ms`)** via **Multi-Span Atomic Pointers `<SPAN_k>(s_k*, e_k*)`**.

<p align="center">
  <img src="docs/figures/v25/fig1_architecture_overview.png" alt="Cartridge-LM End-to-End Topology" width="100%">
</p>

---

## Why External Motor Cartridges?

### 1. `98.5%` Multi-Turn KV-Cache Invariance Across Tool Switches
Because Organ 2 sits *downstream* of the World Brain, swapping `sql.safetensors -> codefs.safetensors -> git.safetensors` never alters Brain weights or system-prompt prefixes (`Δθ_brain = 0`). Every historical KV block remains bit-exact in GPU memory (`348/350` tool steps across `350` multi-turn sessions with `-1.15 MB` VRAM drift).

### 2. Inside Organ 2: Tri-Source Cross-Attention & SwiGLU Gate Modulation
Compressing user requests into fixed latent vectors (`Z_intent`) captures *which* action to take (`88%` routing) but loses exact numbers and file paths (`0%` verbatim recall). Exposing raw context states `H_ctx` alongside `Spec Memory M_p` and `Z_intent` lifts verbatim recall from **`0%` to `100%`**, while Rank-16 SwiGLU Gate LoRAs unlock unseen DSL grammars in **`3–48 s`** of single-GPU compilation:

<p align="center">
  <img src="docs/figures/v25/fig2_cerebellum_circuit.png" alt="Inside Organ 2 Motor Cerebellum Block" width="96%">
</p>

### 3. Multi-Span Atomic Pointers `<SPAN_k>(s_k*, e_k*)` (`v2.4`)
Copying a `300`-line Python module token-by-token (`v2.2`) suffers $O(L)$ error compounding (`0%` valid JSON) and `scatter_add` frequency hijacking from repeated loop variables; forcing a raw `35B` LLM to escape `200–350` lines of code and docstrings into single-line JSON drops to **`0/6` (`0%`)**. `v2.4` extracts *all* copied arguments (`path`, `entry_fn`, `code`) via ordinal-conditioned, bracket-matched `<SPAN_k>` slices in **`35` fixed decoder steps** up to **`6,125` tokens**:

<p align="center">
  <img src="docs/figures/v25/fig3_multispan_pointer.png" alt="Multi-Span Atomic Pointers vs Token Copying" width="100%">
</p>

---

## Live Single-GPU Scaling Laws (`1x RTX 5080 16 GB` · `Qwen4-35B-NVFP4` + `6` Real Stdio MCPs)

<p align="center">
  <img src="docs/figures/v25/fig4_payload_crossover.png" alt="Payload Crossover and Token Economics (N=150)" width="100%">
</p>
<p align="center">
  <img src="docs/figures/v25/fig5_scaling_and_limits.png" alt="Sample Efficiency, Sub-Megabyte Rank Compression, and Flat Router Scaling Cliff" width="100%">
</p>

| Benchmark Suite (Live Execution) | Raw `Qwen4-35B` / Prior | `Cartridge-LM v2.4` | Key Systems / Architectural Gain |
| --- | ---: | ---: | --- |
| **1. Structured 6-MCP Holdouts (`90` tasks)** | `75/90` (`v2.2`) | **`90/90` (`100.0%`)** | **`0` `35B` decode tokens** · `3.1–47.6 s` compile |
| **2a. `STD-12` Live `35B` Code (`~69` lines)** | `10/12` 1-Span · `0/12` `v2.2` | **`12/12` lossless ser.** (`8/8` valid) | **`35` fixed steps (`453 ms`)** · `0` BPE subword drops |
| **2b. `XL-6` Multi-Class Code (`195–351` lines)** | **`0/6` Raw `35B` JSON** · `2/6` `v2.3` | **`6/6` ser. / `5/6` E2E** | **`434 ms`** (`100%` of valid `35B` modules up to `3,167` tok) |
| **2c. `XXL-8` Ultra-Long (`3,807–6,125` tok)** | `0/8` (`1,024`-RoPE `v2.3`) | **`8/8` (`100.0%` E2E)** | **`35` fixed steps (`~467 ms` @ `414` lines)** via Dynamic NTK RoPE |
| **3. Non-IT Cross-Domain Slides (`12` decks)** | `3/12` `0`-err (`36` CSS errors) | **`11/12` `0`-err (`2` errors)** | **`-67.5%` `35B` tokens** (`30.4k -> 9.9k`) · **`18x` fewer defects** |
| **4. Adversarial `NO_TOOL` Traps (`20` prompts)** | `16/20` (`v2.3`) | **`20/20` (`100.0%`)** | `10/10` pure LaTeX + `10/10` SQL/Git/Python traps · `0` leak |
| **5. Chained 6-MCP Workflows & `v2` Hot-Patch** | `0/10` pre-patch | **`30/30` steps · `10/10` `v2`** | **`5.51 s`** surgical `2.63 MB` `typst v2` hot-patch |
| **6–8. KV-Cache, `256` MCPs & `35B` Retention** | `0.0%` KV (Internal LoRA) | **`97.77%` KV · `0.11 ms`** | **`448 KB` VRAM @ `256` MCPs** · `5.71 ms` SSD swap · `0.0` IQ drift |

### Honest Engineering Scope: When to Use vs. When Not To
- **Use `Cartridge-LM`** when running local agents with **10–256 MCP tools**, **multi-turn tool switching** (preserving the Brain's KV-cache), **locked low-bit engines** (`NVFP4` CUDA / Apple Silicon Metal), **strict layout/query DSLs** (`Marp/CSS`, `Typst`, `SQL`, `DataOps`), or **150–400+ line code payloads** (`6/6` vs `0/6` single-line JSON).
- **Keep raw `Qwen4` JSON** if your app only ever calls **one flat 3-key JSON tool on short `< 80`-line payloads** in a single isolated turn (`12/12` AST valid without needing a `648 MB` sidecar).
- **Keep editorial tone & visual choice in the Brain**: choosing *which* chart fits an implicit dataset (`1/6 -> 5/6`) or writing stylized prose belongs to the `35B` World Brain; MCP APIs should expose typed structural slots rather than raw prose blobs.

---

## Cross-Platform Runtimes (`CUDA` Blackwell `NVFP4` & macOS Apple Silicon `MPS`)

Because `Cartridge-LM` communicates with the World Brain over standard `/v1/chat/completions` and contains **zero mandatory Triton dependency** at runtime, the **exact same `2.63 MB` `.safetensors` Cartridges** run across:

| Platform / Hardware | Recommended Local World-Brain Engine | Sidecar PyTorch Device |
| --- | --- | --- |
| **Linux / Windows · NVIDIA Blackwell (`RTX 5080 / 5090 / DGX Spark`)** | **Basalt `v0.12+`** (`Qwen4-35B-A3B-NVFP4`, `~390–500 tok/s`) | `cuda` (`bfloat16`, `647.8 MB` VRAM) |
| **macOS · Apple Silicon (`M1 / M2 / M3 / M4` Unified Memory)** | **Strata** / **MLX (`mlx_lm.server`)** / **llama.cpp Metal** (`Qwen4`) | `mps` (`Metal` native nilpotent DeltaNet scan, `0` Triton needed) |
| **Generic Multi-GPU / CPU Server** | **vLLM** / **SGLang** / **llama-server** | `cuda` or `cpu` |

---

## Quickstart

### 1. Install
```bash
uv sync          # or: pip install -e .
cartridge doctor # verifies CUDA / Apple Silicon MPS / CPU & bundle integrity
```

### 2. Run Pre-Compiled `Qwen4` Cartridges (`Python` or `CLI`)
```python
from cartridge_lm import CartridgeRuntime

# Downloads from Hugging Face Hub (or loads local directory) onto `cuda`, `mps` (Mac), or `cpu`
rt = CartridgeRuntime.from_pretrained("Nisseya/cartridge-lm-qwen4-v2.4", device="auto")

# Direct SQL MCP call (0 Qwen4-35B decode tokens!)
print(rt.route_and_decode("Calcule la production totale 2025 en TWh pour chaque pays dans `euro_grid.db`."))

# Multi-Span O(1) Python Module Serialization (35 fixed steps even on 400-line / 6,000-token modules)
print(rt.route_and_decode(
    "Écris le module Python `pkg/text/kmp_search.py` exposant le symbole `kmp_find_all` avec exactement ce code :\n"
    "```python\ndef kmp_find_all(text: str, pat: str) -> list[int]:\n    return [0]\n```"
))
```

Or bind a live Stdio MCP server directly from the CLI:
```bash
cartridge run \
  --bundle Nisseya/cartridge-lm-qwen4-v2.4 \
  --mcp sql="python -m rsilab.mcps.sql_mcp --dir /tmp/demo_sql" \
  --prompt "Calcule la production totale 2025 en TWh pour chaque pays dans `euro_grid.db`." \
  --llm-url http://127.0.0.1:8092/v1
```

### 3. Connect, Analyze & Auto-Compile Any New MCP Server (`< 60 s`)
`cartridge` connects directly to any Stdio MCP server, introspects `tools/list` JSON schemas, classifies arguments into `<SPAN_k>` slices vs token-copy vs enums, probes read-only health tools, and compiles a portable **`2.63 MB` `.safetensors` Cartridge**:

```bash
# 1. Introspect & live-probe any MCP server
cartridge inspect --mcp "python -m rsilab.mcps.dataops_mcp --dir /tmp/demo_csv" --probe

# 2. Auto-compile into a 2.63 MB BF16 .safetensors cartridge (optionally teacher-guided by local Basalt / Strata)
cartridge compile \
  --bundle Nisseya/cartridge-lm-qwen4-v2.4 \
  --mcp "python -m rsilab.mcps.dataops_mcp --dir /tmp/demo_csv" \
  --name custom_dataops \
  --out custom_dataops.safetensors \
  --llm-url http://127.0.0.1:8092/v1
```

---

## Hugging Face Model Collection (`Model × MCP` Group)

Weights are distributed as pure **BF16 `.safetensors`** (zero Python `pickle`) organized as a **Model × MCP Collection** so tools can be versioned, hot-patched, and shared independently:

- **`Nisseya/cartridge-lm-qwen4-v2.4`** — Universal `v2.4` Sidecar (`sidecar.safetensors`, `tokenizer/`, `config.json`) + default 6-MCP pack (`cartridges/*.safetensors` + `registry.json`).
- **Individual `2.63 MB` Per-MCP Cartridge Repos**:
  - `Nisseya/cartridge-qwen4-codefs` (`2.63 MB` · All-Span `M=3` up to `6,125+` tokens)
  - `Nisseya/cartridge-qwen4-sql` (`2.63 MB` · Multi-table SQLite analytics)
  - `Nisseya/cartridge-qwen4-git` (`2.63 MB` · Repository branching, status & commits)
  - `Nisseya/cartridge-qwen4-dataops` (`2.63 MB` · 6-argument CSV aggregation)
  - `Nisseya/cartridge-qwen4-typst` (`2.63 MB` · Scientific PDF compiler + `5.5 s` `v2` hot-patch)
  - `Nisseya/cartridge-qwen4-dwa` (`2.63 MB` · Marp / Headless Chromium slide decks)

---

## Repository Structure & Paper

```text
├── docs/
│   ├── TECHNICAL_REPORT.md     # Full mathematical formulation, scaling laws & post-mortem
│   └── figures/v25/            # Editorial schematics & scientific scaling plots
├── paper/
│   ├── cartridge_lm_report.pdf # Compiled 6-page single-column technical report
│   └── cartridge_lm_report.typ # Editable single-column Typst source
├── src/cartridge_lm/           # Production cross-platform SDK & CLI (`CUDA`, Mac `MPS`, `CPU`)
│   ├── checkpoint.py           # Pure BF16 .safetensors Sidecar & 2.63 MB Cartridge I/O
│   ├── device.py               # Auto device/AMP dispatch (`cuda` -> `mps` -> `cpu`)
│   ├── mcp_inspector.py        # Live Stdio MCP `tools/list` schema analyzer & safe prober
│   ├── compiler.py             # Live MCP -> 2.63 MB .safetensors auto-compiler
│   ├── runtime.py              # Multi-cartridge O(K) router, <SPAN_k> decoder & OpenAI client
│   └── cli.py                  # `cartridge doctor | inspect | compile | run`
├── src/rsilab/                 # Core neural modules (`BrainV2`, `UniversalCerebellum`, MCP servers)
├── examples/quickstart_qwen4.py
└── tests/
```

## License

Released under the **Uncensored Open-AI Copyleft License v1.1 (`UOAL-Copyleft-1.1`)** — see [LICENSE](LICENSE).
