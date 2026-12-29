// Cartridge-LM v2.4 — Visual, Intuition-First Scientific Paper
// Compile: /home/nisseya/.local/bin/typst compile paper/cartridge_lm_v23.typ paper/cartridge_lm_v23.pdf

#set document(
  title: "Cartridge-LM: Decoupling Frozen World Brains from Hot-Swappable Motor Tool Cartridges",
  author: "Nisseya",
)

#set page(
  paper: "us-letter",
  margin: (x: 0.66in, y: 0.70in),
  numbering: "1",
  number-align: center,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.2pt, fill: luma(105))
      #grid(
        columns: (1fr, auto),
        [_Cartridge-LM: Frozen World Brains & Hot-Swappable Motor Tool Cartridges_],
        [_Technical Report v2.4 · December 2026_],
      )
      #v(-6pt)
      #line(length: 100%, stroke: 0.4pt + luma(180))
    ]
  },
)

#set text(
  font: "New Computer Modern",
  size: 9.35pt,
  lang: "en",
)
#set par(justify: true, leading: 0.54em, first-line-indent: 1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.72em, weak: true)
  set text(size: 10.9pt, weight: "bold")
  block(it)
  v(0.26em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.52em, weak: true)
  set text(size: 9.65pt, weight: "bold")
  block(it)
  v(0.18em, weak: true)
}
#show raw.where(block: false): box.with(
  fill: luma(242),
  inset: (x: 2.3pt, y: 0pt),
  outset: (y: 1.8pt),
  radius: 2pt,
)

#let booktabs(columns: auto, align: auto, ..cells) = {
  set text(size: 7.9pt)
  table(
    columns: columns,
    align: align,
    stroke: (_, y) => if y == 0 {
      (top: 1.0pt + black, bottom: 0.6pt + black)
    } else {
      none
    },
    inset: (x: 3.3pt, y: 2.5pt),
    ..cells,
    table.hline(stroke: 1.0pt + black),
  )
}

// =========================================================================
// TITLE & CONCISE ABSTRACT
// =========================================================================
#align(center)[
  #line(length: 100%, stroke: 1.6pt + black)
  #v(5pt)
  #text(size: 14.7pt, weight: "bold")[
    Cartridge-LM: Decoupling Frozen World Brains from Hot-Swappable Motor Tool Cartridges
  ]
  #v(5pt)
  #line(length: 100%, stroke: 0.6pt + black)
  #v(5pt)
  #text(size: 10.0pt, weight: "bold")[Nisseya] \
  #text(size: 8.65pt, fill: luma(80))[
    Open-Source ML & Systems Research · `github.com/Nisseya/cartridge-lm` \
    #emph[Architectural Principles, Multi-Span Atomic Pointer Mechanics & Live Single-GPU Evaluation (`v2.4`)]
  ]
  #v(5pt)
]

#pad(x: 18pt)[
  #set text(size: 8.85pt)
  #set par(first-line-indent: 0pt, leading: 0.53em)
  #align(center)[*Abstract*]
  #v(2pt)
  Current tool-augmented language models force a single monolithic network to both *understand the world* and *memorize rigid tool grammars*. Injecting tool manuals (`SKILL.md`) into the prompt wastes tens of thousands of tokens and still produces fragile CSS/DSL formatting; fine-tuning internal backbone LoRAs perturbs reasoning, breaks low-bit `NVFP4` engines, and invalidates `100%` of the multi-turn KV-cache whenever the active tool changes. We introduce *Cartridge-LM* (`v2.4`), a dual-organ architecture separating a *Frozen World Brain* (`0%` tool syntax) from an external `19.3M`-parameter *Motor Cerebellum* (`647.8 MB` co-resident VRAM) accepting `2.62 MB` hot-swappable per-tool *Cartridges*. Information flows strictly one-way from Brain to Cerebellum, guaranteeing zero catastrophic forgetting and `97.8%` multi-turn KV-cache retention across tool swaps. To serialize both structured arguments and `400`-line code modules up to `6,125` tokens, `v2.4` introduces *Multi-Span Atomic Pointers* `<SPAN_k>(s_k*, e_k*)` with bracket-matched end queries, *Dynamic NTK RoPE* scaling, and *Head+Tail trigger fusion*. Evaluated live on a single `16 GB` RTX 5080 with `Qwen4-35B-A3B-NVFP4` (`389 tok/s`) and `6` real MCP servers (`SQL`, `Git`, `Typst`, `Marp/Chromium`, `CodeFS`, `DataOps`), Cartridge-LM achieves `90/90` (`100%`) structured holdouts with `0` `35B` decode tokens, `100%` lossless tool-call serialization across `STD-12`, `XL-6` (`195`--`351` lines, where raw `35B` single-line JSON drops to `0/6`), and `XXL-8` (`3.8k`--`6.1k` tokens in `35` fixed steps), `20/20` (`100%`) adversarial `NO_TOOL` rejection, `-67.5%` `35B` tokens with `18x` fewer Chromium layout errors (`36 -> 2`), and `0.11 ms` routing across `256` MCPs (`448 KB` VRAM).
]

#v(7pt)

// =========================================================================
// TWO-COLUMN BODY
// =========================================================================
#show: columns.with(2, gutter: 14pt)

= Why Separate the Brain from Tools?

*What breaks in monolithic tool use.* Connecting a local LLM on a `16 GB` GPU to dozens of Model Context Protocol (MCP) tools exposes three structural bottlenecks:
1. *Prompt stuffing wastes capacity and fails on rigid DSLs:* Tool manuals (`SKILL.md` specifications, layout rules, JSON schemas) consume `1,000`--`2,500` tokens *per tool* ($> 300"k"$ tokens at `256` tools). Even with the full manual in context, a `35B` model commits `36` visual layout/CSS errors across `12` slide decks while burning `30,390` tokens, and collapses to `0/6` (`0%`) when escaping `200`--`350`-line Python modules into single-line JSON tool calls.
2. *Internal LoRA adapters destroy the multi-turn KV-cache:* Injecting a LoRA $Delta W_p$ inside the LLM's layers alters every hidden state $h_t^((l))$. Swapping from a SQL LoRA to a Git LoRA mid-conversation invalidates `100%` of cached keys and values, forcing full-history recomputation on every turn (while remaining incompatible with compiled `NVFP4` C++/CUDA kernels).
3. *Token-by-token pointer decoders collapse on long code:* A small external decoder copies short SQL column names easily, but copying a `700`-token Python file one token at a time compounds small per-step errors ($(1 - epsilon)^(700) arrow.r 0$, scoring `0%`).

*Why Brain--Cerebellum separation works (Figure~1).* World reasoning and tool formatting have opposite statistical properties:
- *World comprehension is high-entropy and open-ended:* deciding *which* legal numbers matter in an RGPD briefing, *which* chart type fits a time series, or *how* to design Tarjan's algorithm requires a large frozen foundation model (`Qwen4-35B`), free of syntactic clutter.
- *Tool serialization is low-entropy and rigid:* emitting valid Marp card splitters (`<!-- -->`), Typst headers, or escaped JSON schemas is a deterministic motor translation from facts already present in the Brain's context.

By enforcing a *strictly one-way read-only boundary* (`Brain` $arrow.r$ `Motor Cerebellum`), the Brain never stores tool weights and never reads `SKILL.md` manuals. A compact `19.3M` Motor Cerebellum reads the Brain's context $H_"ctx"$ and snaps in a `2.62 MB` tool Cartridge $phi_p$ in `5.7 ms` only when an action is emitted.

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig_v23_arch_end_to_end.svg", width: 100%),
  caption: [*End-to-end Cartridge-LM architecture.* Top: Offline, `SpecEncoder` compiles each tool manual once (`3–48 s`) into a `1.8 KB` routing key $a_p$ and a `2.62 MB` Motor Cartridge $phi_p$. Bottom: Online, Organ 1 (Frozen World Brain) reasons with `0%` tool documentation in prompt. A lightweight router either lets the Brain reply directly (`NO_TOOL` $emptyset$) or binds Cartridge $phi_(p^*)$ inside Organ 2 to synthesize the verified MCP call.],
)

= Dual-Organ Architecture & 8k Routing

Cartridge-LM partitions parameters into three disjoint groups: frozen World Brain weights $theta_"brain"$, shared Organ-2 base weights $psi_0$ (`SpecEncoder`, `Router/Bridge`, and base `Cerebellum`), and a library of $K$ independent `2.62 MB` Motor Cartridges ${phi_p}_(p=1)^K$.

== Offline Compilation, Dynamic NTK RoPE & Head+Tail Trigger

*Why it works.* Selecting *which* tool to invoke requires knowing only a tool's high-level purpose, whereas *executing* the tool requires its detailed grammar. Pre-encoding each manual $"Spec"_p$ offline separates these two scales:
$ (a_p, M_p^((0))) = E_omega ("Spec"_p), quad a_p in RR^(d_b), quad M_p^((0)) in RR^(96 times d_c). $
Only the tiny `1.8 KB` *affordance key* $a_p$ stays resident in GPU memory (`448 KB` total for $K = 256$ tools).

*Scaling routing past `6,000` tokens (`v2.4`).* In co-resident Sidecar mode alongside black-box C++/CUDA engines (`Basalt Qwen4-35B-NVFP4`), a frozen `210M` causal RoPE aligner (`BrainV2`, pretrained at $T_0 = 1,024$) aligns input tokens. On `250`--`414`-line code attachments (`2,400`--`6,125` tokens), standard routing fails for two reasons: RoPE phase wrap beyond $T_0$, and dilution of the opening user command (`"Write Python module..."` in tokens `1..64`) by thousands of trailing code/docstring tokens. `v2.4` resolves both without touching aligner weights by applying *Dynamic NTK RoPE scaling* ($theta_"eff" = theta (T / T_0)^(d_h / (d_h - 2))$ for $T > T_0$, bit-exact for $T <= T_0$) and fusing the mean opening command window $overline(h)_(1:64)$ into the final trigger $h_"trig" = h_T + W_"head" overline(h)_(1:64)$:
$ s_emptyset &= u_emptyset^top tanh(W_"null" h_"trig") + tau, \
  s_p &= ( chevron.l "RMSNorm"(W_q h_"trig"), "RMSNorm"(W_a a_p) chevron.r ) / sqrt(d_c), $
picking $p^* = op("argmax")_(j in {emptyset, 1, dots, K}) s_j$ in `0.11 ms` (with margin $tau >= 0$).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig_v23_cerebellum_block.svg", width: 100%),
  caption: [*Inside Organ 2: Layer-by-layer Motor Cerebellum block (`5` layers, $d = 512$) and `2.62 MB` Cartridge modulation.* Left: Why all three cross-attention memory streams (`Spec` $M_p$, `Context` $H_"ctx"$, `Intent` $Z$) are indispensable. Center: Rank-16 Cartridge LoRAs modulate Self-Attention, Cross-Attention, and SwiGLU *Gate* projections. Right: The unified output head combines DSL token generation, monotonic token copying, and $O(1)$ multi-span extraction.],
)

== Inside the Motor Cerebellum: Why 3 Memory Streams?

*Intuition & ablation proof (Figure~2).* Controlled ablations exposed two sharp bottlenecks that dictate Organ 2's internal design:
1. *Why both `Intent` $Z$ and raw `Context` $H_"ctx"$ are required:* Compressing the request into $L = 16$ latent vectors $Z in RR^(16 times 512)$ conveys *intent* (`88%` routing), but loses exact numbers and paths (*`0.0%` verbatim recall*). Exposing full token states $H_"ctx"$ alongside $Z$ lifts verbatim recall from *`0.0%` to `100.0%`*.
2. *Why SwiGLU Gate LoRAs matter:* Pre-trained SwiGLU gates $"SiLU"(W_"gate" x)$ actively zero out unfamiliar token transitions from unseen DSLs (`0%` exact match across `20` unseen APIs). Rank-$16$ Gate LoRAs inside `phi_p` unlock new grammars in `4.4 s` (*`91.0%` exact match*, `0.000000` Brain drift).

Each Cerebellum layer cross-attends over $M_"mem" = [ M_(p^*) ; W_"ctx" H_"ctx" ; Z ]$ while applying only the `2.62 MB` Cartridge deltas $phi_(p^*)$ (Table~1).

#figure(
  booktabs(
    columns: (1.65fr, 1.0fr, 1.15fr),
    align: (left, right, right),
    [*Architectural Component*], [*Parameter Size*], [*Role & Runtime State*],
    [Organ 1: `Qwen4-35B-A3B` (`Basalt`)], [`NVFP4` (`~19 GB` unified)], [`100%` frozen World Brain (`389 tok/s`)],
    [Co-Resident Sidecar (`v2.4`)], [`647.8 MB` VRAM], [`100%` frozen NTK-RoPE aligner + `19.3M` decoder],
    [VRAM Affordance Index ($K = 256$)], [`448.0 KB` VRAM], [`0.11 ms` routing (`1.8 KB` per tool)],
    [*Per-Tool Motor Cartridge $phi_p$*], [*`2.62 MB` BF16*], [*Hot-swapped in `5.7 ms` (`3.1–47.6 s` compile)*],
  ),
  caption: [Co-resident footprint on a single `16 GB` RTX 5080 (`47 GiB` RAM).],
)

== Why Multi-Turn KV-Caches Survive Tool Swaps

*Intuition (Figure~3).* Because Organ 2 sits *downstream* of Organ 1, neither the Brain's weights $theta_"brain"$ nor its prompt prefix $x_(1:T)$ depend on the active cartridge $phi_p$:
$ K_(1:T)^((l))(x_(1:T); theta_"brain", phi_p) equiv K_(1:T)^((l))(x_(1:T); theta_"brain", phi_(p')) quad forall l, p, p'. $
Every historical KV block stays bit-for-bit valid in VRAM when tools switch mid-session (`97.77%` live `Basalt` KV hit rate, `TTFT <= 0.1 s`).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig_v23_kv_invariance.svg", width: 100%),
  caption: [*Why external cartridges preserve multi-turn KV-caches.* (A) Swapping an internal backbone LoRA changes $W_K + Delta W_p$, invalidating `100%` of cached KV blocks. (B) Swapping `2.62 MB` *outside* the Brain preserves `97.77%` of `Basalt`'s GPU KV-cache across `5` consecutive tool swaps (`TTFT <= 0.1 s`).],
)

= Multi-Span Atomic Pointers (`v2.4`)

*What breaks in token-by-token copying (Figure~4A).* Standard Pointer-Generator heads (`v2.2`) mix $P_"voc"$ with copy attention $alpha_(t,s)$. While `1..4`-gram *Causal Induction-Shift* handles short phrases inside rich Marp/SQL templates, token-by-token copying fails on code and compound identifiers for three mechanical reasons:
1. *$O(L)$ Error Compounding:* Across `700`--`3,000` tokens, tiny per-step slips corrupt syntax (`0/12` on `STD-12`, `0/6` on `XL-6`).
2. *`scatter_add` Frequency Hijacking:* Summing $P_("copy")(w) = sum_(s: x_s = w) alpha_(t,s)$ lets a loop variable or literal repeated `50x` with `0.008` background attention (`0.40`) overpower a 1-occurrence header symbol (`0.35`).
3. *Leading BPE Subword Drops:* Copying only the code body as a single span while copying `path` and `entry_fn` token-by-token (`v2.3` / `1-Span`) still drops `2/12` leading 1-letter BPE subwords (`kmp_find_all` $arrow.r$ `promp_find_all`).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig_v23_span_vs_token.svg", width: 100%),
  caption: [*Eliminating $O(L)$ drift, `scatter_add` hijacking, and BPE subword drops.* (A) Token-by-token copying (`v2.2`) scores `0%` on code, while `1-Span` BPE header copying drops `2/12` compound symbols. (B) `Cartridge-LM v2.4` extracts *all* copied arguments (`path`, `entry_fn`, `code`) via ordinal-conditioned `<SPAN_k>(s_k*, e_k*)` calls with bracket-matched end queries—achieving `100%` lossless serialization up to `6,125` tokens in `35` fixed steps.],
)

*How `v2.4` Multi-Span Bracket-Matching solves all three in $O(1)$ (Figure~4B).* Every verbatim argument (`path`, `entry_fn`, `code`) already sits between delimiters in context (backticks #raw("`...`") or fences #raw("```python") ... #raw("```")). `v2.4` extracts all $M = 3$ arguments using `<SPAN>` and `<SPAN_DONE>` with two key mechanisms:
- *Causal Span-Ordinal & Pure Opening-Bracket Conditioning:* Let $k in {0, 1, 2}$ be the causal count of prior `<SPAN_DONE>` tokens, $overline(h)_s = "RMSNorm"(W_"ctx" h_s)$, and $overline(e)_s = "RMSNorm"(W_"in" "Emb"(x_s))$. With boundary features $f_("st")(s) = [overline(h)_s; overline(e)_(s-1); overline(e)_(s-2)]$ and $f_("en")(e) = [overline(h)_e; overline(e)_(e+1); overline(e)_(e+2)]$, we condition the end query $tilde(q)_k = q_("en")([overline(x); b_("open")(s_k^*)]) + u_k$ on the pure 3-token opening delimiter $b_("open")(s_k^*) = "RMSNorm"(overline(e)_(s_k^*-1) + 0.7 overline(e)_(s_k^*-2) + 0.5 overline(e)_(s_k^*-3))$:
$ s_k^* &= op("argmax")_(1 <= s <= T) [ ( chevron.l q_("st")(overline(x)) + v_k, k_("st")(f_("st")(s)) chevron.r ) / sqrt(d_c) + phi_("pos")(s) ], \
  e_k^* &= op("argmax")_(s_k^* <= e <= T) [ ( chevron.l tilde(q)_k, k_("en")(f_("en")(e)) chevron.r ) / sqrt(d_c) + phi_("len")^((k))(e - s_k^*) ], $
where monotonic bases $phi_("pos"), phi_("len")^((k))$ separate header vs body spans and `<SPAN_DONE>` receives $W_"done" overline(h)_(e_k^*) + u_k$. Backtick-opened spans (`k = 0, 1`) close strictly on the nearest backtick, while fence-opened code blocks (`k = 2`) reject all EOF docstring backticks and lock onto #raw("```") in `35` fixed decoder steps regardless of file size.

= Live Single-GPU Evaluation (`Qwen4-35B` + 6 MCPs)

We evaluate `Cartridge-LM v2.4` live on a single `16 GB` NVIDIA RTX 5080 (`47 GiB` RAM) running `Qwen4-35B-A3B-NVFP4` (`Basalt v0.12.0`) co-resident with our `647.8 MB` Sidecar and *six real Stdio MCP servers* (`SQL`, `Git`, `Typst`, `DWA` Marp/Chromium, `CodeFS` AST/`pytest`, `DataOps` CSV). Figure~5 and Table~2 report all verified suites.

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig_v23_results_summary.svg", width: 100%),
  caption: [*Live empirical summary on a single 16 GB RTX 5080 (`Qwen4-35B-NVFP4` + `6` real Stdio MCPs).* (A) `v2.4` lifts XL-6 E2E pass from `33.3% -> 83.3%` (`100%` lossless serialization vs `0%` Raw `35B` JSON), scales to `6,125` tokens (`8/8`), and hits `20/20` (`100%`) `NO_TOOL` rejection. (B) `-67.5%` `35B` tokens and `18x` fewer Chromium defects (`36 -> 2`). (C) `0.11 ms` routing at `256` MCPs and flat `35`-step (`~450 ms`) multi-span code serialization.],
)

#figure(
  placement: top,
  scope: "parent",
  booktabs(
    columns: (1.75fr, 1.15fr, 1.15fr, 1.35fr),
    align: (left, right, right, right),
    [*Benchmark Suite (Live Single-GPU Execution)*], [*Raw 35B / Prior*], [*Cartridge-LM `v2.4`*], [*Key Efficiency / Architectural Gain*],
    [*1. Structured 6-MCP Holdouts (`90`)*], [`75/90` (`v2.2`)], [*`90/90` (`100.0%`)*], [`0` `35B` decode tok · `3.1–47.6 s` compile],
    [*2a. `STD-12` Live `35B` Code (`~69` lines)*], [`10/12` 1-Span · `0/12` v2.2], [*`12/12` ser. (`8/8` valid)*], [`35` fixed steps (`453 ms`) · `0` BPE name drops],
    [*2b. `XL-6` Multi-Class (`195–351` lines)*], [*`0/6` Raw JSON* · `2/6` v2.3], [*`6/6` ser. / `5/6` E2E*], [`434 ms` (`100%` of valid `35B` up to `3,167` tok)],
    [*2c. `XXL-8` Ultra-Long (`3.8k–6.1k` tok)*], [`0/8` (`1,024`-RoPE v2.3)], [*`8/8` (`100.0%` E2E)*], [`35` fixed steps (`~467 ms` @ `414` lines)],
    [*3. Non-IT Cross-Domain Slides (`12`)*], [`3/12` `0`-err (`36` err)], [*`11/12` `0`-err (`2` err)*], [*`-67.5%` `35B` tok · `18x` fewer defects*],
    [*4. Adversarial `NO_TOOL` Traps (`20`)*], [`16/20` (`v2.3`)], [*`20/20` (`100.0%`)*], [`10/10` LaTeX + `10/10` traps · `0` syntax leak],
    [*5. Chained 6-MCP & `v2` Hot-Patch*], [`0/10` pre-patch], [*`30/30` steps · `10/10` v2*], [`5.51 s` surgical `typst v2` recompile],
    [*6–8. KV-Cache, `256` MCPs & `35B` IQ*], [`0%` KV (Internal LoRA)], [*`97.8%` KV · `0.11 ms`*], [`448 KB` @ `256` MCPs · `0.0` Brain drift],
  ),
  caption: [Master live evaluation summary on `1x RTX 5080 (16 GB)` with `Qwen4-35B-A3B-NVFP4` (`Basalt v0.12.0`).],
)

*Key Empirical Takeaways:*
- *`100%` Lossless Multi-Span Serialization from `50` to `414` Lines (`6,125` Tokens):* Factorized 4-way live ablations on identical `Qwen4-35B` outputs isolate each `v2.4` upgrade. On `STD-12` (`~69` lines) and the `55x`-literal OOD torture suite, upgrading from `1-Span` to `v2.4 All-Span` eliminates every BPE subword drop (`10/12 -> 12/12` lossless serialization, `100%` of valid Brain code). On `XL-6` (`195`--`351` lines, up to `3,167` tokens), *`Raw 35B Single-Line JSON` collapses to `0/6` (`0%`)* due to quote/newline escaping breakdowns, and `v2.3` (`1k`-RoPE) stalls at `2/6`; `v2.4` routes `6/6`, serializes `6/6` byte-for-byte in `434 ms` (`35` steps), and passes `5/6` E2E (`5/5` of valid Brain code), extending seamlessly to `8/8` (`100%`) across `3,807`--`6,125` tokens (`XXL-8`).
- *`100%` Adversarial `NO_TOOL` Specificity & Zero `35B` Overhead on Direct Tools:* Across `90` 6-MCP holdouts and `30`-step chained workflows, Organ 2 executes at `100%` first-shot accuracy with `0` `35B` decode tokens while rejecting `20/20` (`100%`) LaTeX and SQL/Git/Python keyword traps.

= Scope, API Design Principles & Conclusion

Where does Cartridge-LM deliver its strongest leverage, and where should responsibility remain in the World Brain (Table~3)?

#figure(
  booktabs(
    columns: (1.55fr, 1.05fr, 1.6fr),
    align: (left, left, left),
    [*Tool & Workload Regime*], [*Optimal Split*], [*Empirical Finding*],
    [Technical & DSL MCPs (`~90%+` of tools: `SQL`, `Git`, `CodeFS`, `DataOps`, `Typst`, `Marp` layout)], [*Cartridge-LM `v2.4`*], [`90/90` direct calls (`0` `35B` tok), `6/6` XL code ser. vs `0/6` Raw JSON, `18x` fewer CSS defects, `97.8%` KV hit],
    [Single short flat-JSON call (`< 80` lines, `1` tool, `1` turn)], [*Tie / Raw `35B` JSON*], [No `SKILL.md` overhead (`12/12` lossless ser. both; raw `35B` avoids Sidecar setup on one-off calls)],
    [Editorial tone, metaphor & visual choice (`~5–10%` prose-heavy APIs)], [*Brain Plans Content, Cartridge Formats*], [`35B` Brain picks implicit chart types (`1/6 -> 5/6`); APIs should pass structured slots, not raw prose blobs],
  ),
  caption: [Architectural division of labor validated across technical MCPs and live editorial/visual reasoning probes.],
)

*Clean API Boundary Between Style and Mechanics.* Live probes on implicit chart reasoning (`6` tasks without chart keywords) and stylized prose (`4` tones/languages) confirm a crisp systems rule: choosing *whether* a dataset warrants a line chart vs a 3-column comparison belongs to the `35B` Brain (`5/6` right visual & `5/6` `0`-error decks with a `~55`-token semantic micro-plan vs `1/6` without Brain planning). Conversely, baking natural-language section titles (`"### Analyse"`) inside Cartridge SFT leaks fixed wording into stylized decks (`4/4`). Well-designed MCPs—representing `> 90%` of real developer, database, filesystem, and layout tools—expose *typed structural arguments* (`layout`, `series`, `title`, `path`, `code`), letting the Brain own `100%` of reasoning and prose tone while `2.62 MB` Motor Cartridges guarantee deterministic syntax, `97.8%` KV-cache invariance, and `0.11 ms` scaling across `256` local tools on a single `16 GB` GPU.
