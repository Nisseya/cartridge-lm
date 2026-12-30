// Cartridge-LM: Single-Column Editorial Technical Report (v2.4)
// Style: DeepSeek / Anthropic Circuits / Modern Systems Architecture Note

#set page(
  paper: "us-letter",
  margin: (x: 0.98in, y: 0.78in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: rgb("#64748b"), font: "DejaVu Sans")
      Cartridge-LM: Frozen World Brains & Sub-Megabyte Motor Tool Cartridges
      #h(1fr)
      Technical Report · December 2026
      #v(-4pt)
      #line(length: 100%, stroke: 0.5pt + rgb("#e2e8f0"))
    ]
  },
  footer: context [
    #set text(size: 8.5pt, fill: rgb("#64748b"), font: "DejaVu Sans")
    #align(center)[#counter(page).display()]
  ],
)

#set text(font: "New Computer Modern", size: 10.2pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.62em, spacing: 0.88em)
#show table: set par(justify: false)
#show table: set text(size: 8.9pt)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => block(above: 1.55em, below: 0.7em)[
  #set text(font: "DejaVu Sans", size: 13pt, weight: "bold", fill: rgb("#0f172a"))
  #it
  #v(-4pt)
  #line(length: 100%, stroke: 0.6pt + rgb("#e2e8f0"))
]

#show heading.where(level: 2): it => block(above: 1.15em, below: 0.5em)[
  #set text(font: "DejaVu Sans", size: 10.8pt, weight: "bold", fill: rgb("#1e293b"))
  #it
]

#let callout(title, body, accent: rgb("#d97706"), bg: rgb("#fffdf7")) = block(
  width: 100%,
  fill: bg,
  stroke: (left: 2.6pt + accent, rest: 0.6pt + rgb("#e2e8f0")),
  radius: (right: 5pt),
  inset: (x: 11pt, y: 9pt),
  above: 0.9em,
  below: 0.9em,
)[
  #text(font: "DejaVu Sans", size: 9.2pt, weight: "bold", fill: accent)[#title] #h(4pt)
  #text(size: 9.7pt)[#body]
]

// Title Banner
#block[
  #set par(justify: false, leading: 0.45em)
  #text(font: "DejaVu Sans", size: 8.5pt, weight: "bold", tracking: 0.08em, fill: rgb("#b45309"))[
    SYSTEMS & ARCHITECTURE TECHNICAL REPORT · V2.4
  ]
  #v(3pt)
  #text(font: "DejaVu Sans", size: 17pt, weight: "bold", fill: rgb("#0f172a"))[
    Cartridge-LM: Decoupling Frozen World Brains from Sub-Megabyte Motor Tool Cartridges
  ]
  #v(5pt)
  #text(font: "DejaVu Sans", size: 9.6pt, fill: rgb("#334155"))[
    *Nisseya* #h(8pt) · #h(8pt) Independent ML & Systems Research #h(8pt) · #h(8pt) #raw("github.com/Nisseya/cartridge-lm")
  ]
]

#v(6pt)
#block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.7pt + rgb("#cbd5e1"),
  radius: 6pt,
  inset: (x: 13pt, y: 10pt),
)[
  #text(font: "DejaVu Sans", size: 8.8pt, weight: "bold", fill: rgb("#475569"))[ABSTRACT]
  #v(3pt)
  #text(size: 9.7pt)[
    Local tool-augmented LLMs force a single monolithic network to simultaneously *reason about the world* and *memorize rigid tool grammars*. Stuffing `SKILL.md` manuals inflates token usage by $3 times$ and collapses to $0$–$4%$ single-pass accuracy when escaping 200-line code payloads into JSON; agentic retry loops recover only $38%$ while burning $4.3 times$ more tokens and $60 times$ wall-clock latency; internal backbone LoRAs break low-bit `NVFP4`/Metal engines and invalidate multi-turn prefix KV-caches on every tool switch. We present *Cartridge-LM*, an asymmetric dual-organ architecture separating a *Frozen World Brain* (`Qwen4-35B-NVFP4`, $0%$ tool docs in prompt, $Delta theta_"brain" = 0$) from a $19.3$M-parameter *Motor Cerebellum* modulated by hot-swappable *$0.92$–$2.62$ MB `.safetensors` Cartridges* equipped with *Multi-Span Atomic Pointers* `<SPAN_k>`. Across 163 compiled cartridges, $N = 150$ live long-code tasks, $N = 36$ Chromium slide decks, and 350 multi-turn sessions on a single 16 GB RTX 5080, Cartridge-LM achieves $96%$ single-pass code serialization at 150–300 lines in $0.45$ s, saturates at rank $r = 4$ ($0.92$ MB) and 32–64 training episodes, preserves $98.5%$ warm KV-cache hits, and transfers `.safetensors` cartridges from `Qwen4-35B` to `Qwen3.5-4B` with zero recompilation. Finally, we document exact empirical failure boundaries: flat single-vector routing collapse at $K >= 32$, pointer decay past $2.3 times$ training context, and a rigorous null result on mean MMLU forgetting ($N = 1,213$).
  ]
]

#v(4pt)
#figure(
  image("../docs/figures/v25/fig1_architecture_overview.png", width: 98%),
  caption: [
    *Cartridge-LM dual-organ topology.* Top: Offline (`4–45 s` per MCP), `SpecEncoder` $E_omega$ compiles a tool manual into a `1.8 KB` Affordance key $a_p$ and a swappable Cartridge $phi_p$. Bottom: Online, Organ 1 (Frozen World Brain) reasons with `0%` tool docs in prompt; a read-only hidden-state tap $H_"ctx"$ feeds the Affordance Router and Organ 2 (`19.3M` Motor Cerebellum $psi_0 plus.o phi_(p^*)$), leaving the Brain's multi-turn KV-cache untouched across tool swaps.
  ],
)

= The Local Tool-Use Trilemma

Connecting a local foundation model (`Qwen4-35B-A3B` quantized to `NVFP4` on a `16 GB` GPU or Apple Silicon unified memory) to dozens of Model Context Protocol (MCP) servers exposes three structural bottlenecks:

1. *Prompt stuffing wastes capacity and fails on rigid DSLs.* Injecting `SKILL.md` manuals consumes `1,000–2,500` tokens per tool. Even with full documentation in context, `Qwen4-35B` commits `113` Chromium CSS/layout defects across `36` non-IT slide decks (`22.2%` zero-error rate) while burning `90,100` tokens, and drops from `92%` (`~80` lines) to *$0$–$4%$* (`150–300` lines) when escaping Python modules with nested docstrings into single-line JSON calls.
2. *Agentic self-repair loops carry a prohibitive token and latency tax.* Wrapping raw `35B` JSON generation in up to 3 AST/JSON error-feedback retries recovers only `38%` on `150–300` line modules while multiplying generated `35B` tokens by *$4.3 times$* (`~10,050` vs. `~2,310` tok) and wall-clock time by *$60 times$* (`27.1 s` vs. `0.45 s`).
3. *Internal backbone LoRAs break quantized kernels and prefix KV-caches.* Injecting $Delta W_p$ inside the Brain's layers alters every intermediate state $h_t^(ell)$. Switching from a SQL adapter to a Git adapter mid-conversation invalidates `100%` of cached prefix KV tensors, cannot fuse dynamically into locked `NVFP4` streaming weights, and binds every tool adapter to one specific backbone dimension.

*Core hypothesis.* World reasoning and tool formatting obey opposite statistical regimes: world comprehension is high-entropy and open-ended (requiring a large frozen Brain unpolluted by schema syntax), whereas tool serialization is a low-entropy deterministic motor translation of facts and plans *already present* in the Brain's context window.

= Mathematical Formulation

== Asymmetric Parameter Factorization & KV-Cache Invariance
Cartridge-LM partitions parameters into three disjoint groups (Figure 1):
$ Theta = (theta_"brain", quad psi_0, quad {phi_p}_(p=1)^K), quad Delta theta_"brain" equiv 0 $
where $theta_"brain"$ is the frozen World Brain, $psi_0$ is the shared `19.3M`-parameter Organ-2 base (`SpecEncoder` $E_omega$, Router/Bridge, and `5`-layer `512`-dim Motor Cerebellum), and each MCP tool $p in {1, dots, K}$ is stored as an isolated BF16 `.safetensors` cartridge:
$ phi_p = (a_p in RR^(d_c), quad M_p in RR^(L_s times d), quad {(A_m^(ell), B_m^(ell))}_(ell=1, m in cal(M))^5) $
Because information flows strictly one-way from the Brain/Aligner context states $H_"ctx" in RR^(T times d_b)$ into Organ 2, swapping $phi_p -> phi_q$ between turns leaves every historical Brain KV block bit-exact in VRAM.

== Dynamic NTK RoPE & Margin-Regularized Head+Tail Routing
Offline, the 2-layer bidirectional `SpecEncoder` $E_omega$ encodes each tool specification $"Spec"_p$ into a `1.8 KB` routing key $a_p in RR^896$ and initial grammar memory $M_p^((0)) in RR^(96 times 512)$. Online, only ${a_p}_(p=1)^K$ stays permanently in VRAM (`28 KB` at $K=16$). To route and align contexts up to $T = 6,144$ tokens using a causal context aligner trained at $T_0 = 1,024$, `v2.4` applies Dynamic NTK RoPE scaling for $T > T_0$ (bit-exact for $T <= T_0$) and fuses the opening command window $macron(h)_(1:64)$ with the terminal state $h_T$:
$ theta_i^"eff"(T) = (b_0 dot max(1, T / T_0)^(d_h / (d_h - 2)))^(-2i / d_h), quad h_"trig" = h_T + W_"head" (1 / min(T, 64) sum_(t=1)^min(T, 64) h_t) $
Routing is a single bilinear lookup over ${emptyset, 1, dots, K}$ with learned null margin $tau >= 0$ (`0.20 ms` median latency):
$ s_emptyset = u_emptyset^top tanh(W_"null" h_"trig") + tau, quad s_p = ("RMSNorm"(W_q h_"trig")^top "RMSNorm"(W_a a_p)) / sqrt(d_c), quad p^* = arg max_(j in {emptyset, 1..K}) s_j $
When $p^* = emptyset$, Organ 2 exits immediately (`20/20` adversarial LaTeX and SQL/Python keyword traps rejected cleanly).

#figure(
  image("../docs/figures/v25/fig2_cerebellum_circuit.png", width: 97%),
  caption: [
    *Inside Organ 2 (`5` layers, $d = 512$).* Each layer reads the concatenated Tri-Source KV bank $[M_p ; W_"ctx" H_"ctx" ; Z_"intent"]$ while Rank-$r$ Cartridge LoRAs modulate Self-Attention, Cross-Attention, and the SwiGLU FFN gate.
  ],
)

== Tri-Source Motor Cerebellum & SwiGLU Gate Modulation
When $p^* != emptyset$, the bridge extracts $Z_"intent" in RR^(16 times 512)$ via 16 learned queries and concatenates it with cartridge grammar memory $M_(p^*)$ and projected raw token states $W_"ctx" H_"ctx"$ (Figure 2):
$ C_(p^*) = [M_(p^*) quad ; quad W_"ctx" H_"ctx" quad ; quad Z_"intent"] in RR^((96 + T + 16) times 512) $
Ablating $W_"ctx" H_"ctx"$ collapses verbatim entity/number recall from `100%` to `0.0%`: $Z_"intent"$ captures *which* action structure to emit, whereas raw $H_"ctx"$ supplies exact identifiers. Within each layer $ell in {1..5}$, cartridge LoRAs modulate attention $(Q, K, V, O)$ and the SwiGLU FFN gate:
$ "FFN"_(p^*)^(ell)(x) = W_"down"^(ell) ("SiLU"((W_"gate"^(ell) + alpha / r B_("gate", p^*)^(ell) A_("gate", p^*)^(ell)) x) dot.o W_"up"^(ell) x) $

== Hybrid 3-Mode Output Head & Multi-Span Atomic Pointers `<SPAN_k>`
For structural tokens and short scalars, decoder state $x_t^((5))$ mixes schema vocabulary logits and context token-copy attention via $lambda_t = sigma(w_"gate"^top x_t^((5)))$:
$ P(y_t | y_(<t), C_(p^*)) = lambda_t P_"vocab"(y_t | x_t^((5))) + (1 - lambda_t) sum_(i : x_i = y_t) alpha_(t, i)^"copy" $
To bypass $O(L)$ token-copy compounding ($(1 - epsilon)^700 -> 0$) and single-line JSON escaping failures on multi-hundred-line payloads (Figure 3), predicting `<SPAN>` on its $k$-th occurrence triggers an ordinal-conditioned query $q_k = x_t^((5)) + e_"ord"(k)$ that selects exact start and end token boundaries $(s_k^*, e_k^*)$ in $O(1)$ steps:
$ ell_"start"^((k))(i) = ((W_s q_k)^top K_"span"(i)) / sqrt(d) + b_"open"(i), quad s_k^* = arg max_(1 <= i <= T) ell_"start"^((k))(i) $
$ e_k^* = arg max_(s_k^* <= j <= T) ((W_e [q_k ; K_"span"(s_k^*)])^top K_"span"(j)) / sqrt(d) $
where $b_"open"(i) = u_"delim"^top tanh(W_"delim" [e_(x_(i-3)) ; e_(x_(i-2)) ; e_(x_(i-1))])$ matches 3-token opening delimiters (`path` backticks or ```` ```python\n ```` fences) so inline docstring backticks never hijack $s_k^*$. The runtime slices the raw UTF-8 span, applies deterministic `json.dumps` escaping, and feeds `<SPAN_DONE>` enriched with $K_"span"(e_k^*)$ at step $t+1$.

#figure(
  image("../docs/figures/v25/fig3_multispan_pointer.png", width: 100%),
  caption: [
    *Long-code serialization (`150–300` lines).* Single-line LLM JSON escaping drops to `2%` (`@1`) and `38%` (`@3` retries, `4.3x` tokens); token-by-token pointer copying fails in $O(L)$; `<SPAN_k>` slices verbatim UTF-8 spans in `35` fixed steps (`0.45 s`).
  ],
)

= Scaling Laws: Payloads, Compression & Sample Complexity

All benchmarks ran locally on one *NVIDIA RTX 5080 (16 GB VRAM)* serving `Qwen4-35B-A3B-NVFP4` (`Basalt`, `~390 tok/s`) co-resident alongside the BF16 Sidecar (`677 MB` VRAM) and `6` real Stdio MCP servers.

== Payload Length Crossover & Retry Economics ($N = 150$)
We evaluated `25` algorithmic implementations across `6` length buckets (`B1` at `84` mean lines / `817` tokens up to `B6` at `614` mean lines / `5,962` tokens, `N = 150` modules), comparing Cartridge-LM `v2.4` (1 pass), a `1-Span` ablation, Raw `Qwen4-35B` JSON (`@1`), and Raw `Qwen4-35B` JSON with up to `3` AST/JSON error-feedback retries (`@3`).

#figure(
  image("../docs/figures/v25/fig4_payload_crossover.png", width: 100%),
  caption: [
    *Payload scaling across $N = 150$ live modules (shaded: 95% Wilson CI).* (a) `v2.4` sustains `96–100%` lossless serialization up to `~2.7k` tokens (`300` lines) before decaying to `56% -> 48%` at $2.3$–$2.9 times$ its `2,048`-token compile horizon. (b) Retry loops multiply `35B` token cost by $3.6$–$4.5 times$.
  ],
)

#figure(
  table(
    columns: (1.15fr, 1.35fr, 0.62fr, 0.68fr, 1.28fr, 1.28fr, 1.05fr),
    inset: (x: 5pt, y: 4.8pt),
    stroke: 0.5pt + rgb("#cbd5e1"),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { white },
    align: (left, right, right, right, right, right, right),
    [*Bucket (Mean)*], [*`v2.4` Ser. `[CI95]`*], [*`1-Span`*], [*`Raw @1`*], [*`Raw @3` `[CI95]`*], [*`35B` Tok (`v2.4`/`@3`)*], [*Time (`v2.4`/`@3`)*],
    [`B1` (`84L` · `817t`)], [*100.0%* `[86.7, 100]`], [0.0%], [92.0%], [100.0% `[86.7, 100]`], [`722` / `1,255` (`1.7×`)], [`0.43s` / `3.05s`],
    [`B2` (`156L` · `1.5kt`)], [*100.0%* `[86.7, 100]`], [0.0%], [60.0%], [96.0% `[80.5, 99.3]`], [`1,362` / `3,078` (`2.3×`)], [`0.45s` / `7.15s`],
    [`B3` (`233L` · `2.5kt`)], [*92.0%* `[75.0, 97.8]`], [0.0%], [*0.0%*], [32.0% `[17.2, 51.6]`], [`2,172` / `9,883` (*`4.5×`*)], [*`0.46s`* / `25.5s`],
    [`B4` (`281L` · `2.7kt`)], [*100.0%* `[86.7, 100]`], [0.0%], [*4.0%*], [44.0% `[26.7, 62.9]`], [`2,446` / `10,215` (*`4.2×`*)], [*`0.45s`* / `28.7s`],
    [`B5` (`479L` · `4.8kt`)], [*56.0%* `[37.1, 73.3]`], [0.0%], [0.0%], [24.0% `[11.5, 43.4]`], [`4,230` / `15,604` (`3.7×`)], [`0.46s` / `50.9s`],
    [`B6` (`614L` · `6.0kt`)], [*48.0%* `[30.0, 66.5]`], [0.0%], [0.0%], [12.0% `[4.2, 30.0]`], [`5,297` / `18,952` (`3.6×`)], [`0.49s` / `82.5s`],
  ),
  caption: [Crossover and agentic retry economics across `6` length buckets (`N = 25` per bucket, live `Basalt Qwen4-35B-NVFP4`).],
)

Across `150–300` line modules (`B3–B4`, `N = 50`), `v2.4` achieves *`96.0%` (`48/50`)* single-pass lossless serialization in `0.45 s`, compared to *`2.0%` (`1/50`)* for `Raw @1` and *`38.0%` (`19/50`)* after 3 self-repair retries (`4.3×` token tax, `27.1 s`). Crucially, `1-Span` scored `0.0%` across all buckets because test paths used unseen 3-level nested directories (`pkg/bucket/mod.py` vs. 2-level training paths), proving that `All-Span` ($M=3$) delimiter pointers generalize out-of-distribution to arbitrary path topologies where token-copying memorizes segment counts.

== Sub-Megabyte Rank Compression & Sample Complexity (`99` Compilations)
Sweeping training episodes $N in {8, 16, 32, 64, 128, 256}$ and LoRA rank $r in {2, 4, 8, 16, 32}$ (`3` seeds per cell, `99` full GPU compilations evaluated against live `CodeFS`, `DWA/Chromium`, and `DataOps` servers; Figure 5a–b) shows:
- *Sub-megabyte saturation (`r = 4`, `0.92 MB`):* Rank `r = 4` (`0.92 MB` BF16 `.safetensors`) achieves *`100.0 ± 0.0%`* live execution across all three MCPs (`9/9` runs at `100%`), matching $r = 32$ (`5.09 MB`). Even $r = 2$ (`0.64 MB`) reaches `99.4%` mean accuracy.
- *Fast sample convergence & zero-human compilation:* `CodeFS` saturates (`100.0%`) at *`32` shots*; `DWA` (`98.3%`) and `DataOps` (`96.7%`) saturate at *`64` shots*. Using `cartridge compile --llm-url` (zero human examples, teacher traces auto-synthesized from `tools/list` via local `Basalt 35B`) reaches `100.0 ± 0.0%` (`DataOps`), `95.6 ± 7.7%` (`CodeFS`), and `80.0 ± 6.7%` (`Git`).

#figure(
  image("../docs/figures/v25/fig5_scaling_and_limits.png", width: 100%),
  caption: [
    *Cartridge scaling laws and flat-router boundary.* (a) Live MCP accuracy saturates at `32–64` shots. (b) A `0.92 MB` rank-4 cartridge achieves `100.0%` across all 3 MCPs. (c) Across `64` compiled cartridges, flat single-vector routing holds `95.5–100%` up to $K = 16$ before collapsing at $K >= 32$.
  ],
)

= Systems Endurance, Cross-Domain DSLs & Cross-Brain Reuse

#figure(
  table(
    columns: (1.45fr, 1.75fr, 1.45fr, 1.65fr),
    inset: (x: 6pt, y: 5.5pt),
    stroke: 0.5pt + rgb("#cbd5e1"),
    fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else { white },
    align: (left, left, left, left),
    [*Dimension*], [*Live Protocol*], [*Monolithic / Internal LoRA*], [*`Cartridge-LM v2.4`*],
    [*Cross-Domain DSL*], [`N = 36` non-IT decks (Law, Med, Finance, Energy) in Headless Chromium], [`8/36` (`22.2%`) `0`-err · `113` defects · `90.1k` tok], [*`32/36` (`88.9%`) `0`-err* · `34` defects · `30.1k` tok (*`-66.6%`*)],
    [*`350`-Turn Endurance*], [`10 x 35` turns cycling `6` MCPs + live `5.5s` `typst_v2` hot-patch], [`0.0%` KV reuse across internal LoRA swaps], [*`348/350` (`99.43%`) ok* · `98.5%` warm KV hit · *`-1.15 MB` VRAM drift*],
    [*Cross-Brain Reuse*], [`Qwen3.5-4B` driving *`Qwen4-35B`'s exact `.safetensors` cartridges*], [Incompatible hidden dims & layer counts], [*`11/12` (`91.7%`) `STD-12` ser.* (`9/9` valid `4B` code) · *`9/12` `0`-err decks*],
  ),
  caption: [System-level decoupling gains verified on live Stdio MCP servers and co-resident `Basalt` / `Qwen3.5-4B`.],
)

= Empirical Boundaries & Engineering Post-Mortem

#callout(
  "Why report failure boundaries?",
  [Large-scale overnight stress-testing (`5.2 h` continuous GPU compute) revealed three crisp regimes where naive assumptions break—and how to architect around them.],
)

1. *The flat-router optimization cliff at $K >= 32$ (Figure 5c).* Compiling `64` distinct `.safetensors` cartridges across `8` crowded families (`sqlite_analytics` vs. `duckdb_olap` vs. `clickhouse_logs`) succeeded `100%` (`320/320` schema-valid greedy decodes in `23.5 min`). Up to *$K = 16$* mounted tools, flat bilinear routing achieves *`95.49 ± 5.50%`* holdout and *`94.44 ± 3.66%`* on intra-family near-synonym traps (`0.20 ms`). At $K in {32, 48, 64}$, however, cold joint `SpecEncoder` training with small random minibatches ($B = 8 << K + 1$) leaves `>87%` of classes unsampled per step and collapses prototype keys onto uniform chance $1/K$ (`3.16%..1.56%`). Scaling beyond `16` active tools requires either frozen-encoder full-bank contrastive InfoNCE batches or *two-stage hierarchical routing* (`family key → tool key`).
2. *Span extrapolation beyond $2.3 times$ compile horizon & co-resident KV budgeting.* While `Head+Tail` + NTK RoPE routing held `150/150` (`100%`) up to `6,000` tokens, `codefs` span extraction—compiled strictly at `max_ctx = 2,048`—decayed from `100%` (`2.7k` tok) to `56% → 48%` (`4.8k–6.0k` tok) when dense docstrings embedded multiple inline backticks. Compiling `codefs` with `max_ctx = 6,144` is required for `500+` line payloads. Separately, reserving `2,550 MiB` VRAM for PyTorch on a `16 GB` GPU (when Organ 2 only uses `677 MiB`) capped `Basalt`'s elastic KV pool at `4,096` tokens; lowering `reserve_mib` to `1,200` unlocks the full `16k` KV window.
3. *Honest null result on mean MMLU forgetting (`1,213` MMLU + `250` GSM8K).* Evaluating `Qwen3.5-4B` on `1,213` MMLU test items (8 subjects) and `250` GSM8K problems showed that a well-regularized `360`-step Rank-16 6-MCP internal backbone LoRA *does not degrade mean MMLU* (`75.52% → 75.52%`, `916/1,213`, exact McNemar $p = 1.0$; GSM8K `76.0% → 78.4%`, $p = 0.471$). However, under the flat average, internal LoRA *silently flipped `92 / 1,213` (`7.6%`) individual answers* (`46` broken, `46` gained; e.g., `college_mathematics` `-6.0 pts`, `computer_science` `+7.0 pts`) compared to *`0 / 1,213` flips* for Cartridge-LM. Practitioners should choose external cartridges not out of fear of MMLU collapse, but for *bit-exact output invariance*, *`NVFP4`/Metal engine compatibility*, *`98.5%` multi-turn KV-cache retention*, and *zero-recompile cross-model portability (`35B → 4B`)*.
4. *Cognitive vs. motor API boundary.* Editorial tone and semantic chart selection (`scatter` vs. `bar`) belong in the World Brain; deterministic DSL/JSON framing belongs in the `0.92 MB` cartridge. MCP tools should expose typed structural parameters rather than monolithic prose arguments.
