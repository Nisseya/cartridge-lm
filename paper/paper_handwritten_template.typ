// Cartridge-LM v2.4 — Clean Author Skeleton for Hand-Written Prose
// Keeps calibrated 2-column layout, all 5 vector SVGs, equations & verified tables.
// Compile anytime: /home/nisseya/.local/bin/typst compile paper/paper_handwritten_template.typ paper/paper_handwritten.pdf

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

#set text(font: "New Computer Modern", size: 9.35pt, lang: "en")
#set par(justify: true, leading: 0.54em, first-line-indent: 1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.72em, weak: true); set text(size: 10.9pt, weight: "bold"); block(it); v(0.26em, weak: true) }
#show heading.where(level: 2): it => { v(0.52em, weak: true); set text(size: 9.65pt, weight: "bold"); block(it); v(0.18em, weak: true) }
#show raw.where(block: false): box.with(fill: luma(242), inset: (x: 2.3pt, y: 0pt), outset: (y: 1.8pt), radius: 2pt)

#let booktabs(columns: auto, align: auto, ..cells) = {
  set text(size: 7.9pt)
  table(
    columns: columns, align: align,
    stroke: (_, y) => if y == 0 { (top: 1.0pt + black, bottom: 0.6pt + black) } else { none },
    inset: (x: 3.3pt, y: 2.5pt),
    ..cells,
    table.hline(stroke: 1.0pt + black),
  )
}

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
  #text(size: 8.65pt, fill: luma(80))[`github.com/Nisseya/cartridge-lm` · `huggingface.co/Nisseya`]
  #v(5pt)
]

#pad(x: 18pt)[
  #set text(size: 8.85pt)
  #set par(first-line-indent: 0pt, leading: 0.53em)
  #align(center)[*Abstract*]
  #v(2pt)
  // [WRITE BY HAND — ~120–150 words: Why stuffing SKILL.md or patching internal LoRAs breaks local agents, the Brain vs 2.62 MB Motor Cartridge split, Multi-Span <SPAN_k> pointers, and key RTX 5080 + Qwen4-35B-NVFP4 results.]
  _[Your hand-written abstract goes here. Reference draft & exact figures remain in `paper/cartridge_lm_v24.typ`.]_
]

#v(7pt)
#show: columns.with(2, gutter: 14pt)

= Motivation: Separating Thinking from Motor Syntax
// [WRITE BY HAND: 1) Prompt stuffing >300k tokens at 256 tools + CSS/JSON escaping failures; 2) Internal LoRAs invalidating 100% of multi-turn KV-cache and breaking NVFP4/Metal kernels; 3) Cortex vs Cerebellum intuition.]
_[Write Section 1 in your own voice here.]_

#figure(
  placement: top, scope: "parent",
  image("figures/fig_v23_arch_end_to_end.svg", width: 100%),
  caption: [*End-to-end Cartridge-LM architecture (`v2.4`).* Offline `SpecEncoder` compilation (`3–48 s`) vs online read-only `Brain -> Bridge -> Motor Cerebellum` execution.],
)

= Dual-Organ Architecture & Long-Context Routing
// [WRITE BY HAND: Offline SpecEncoder -> 1.8 KB affordance key + 2.62 MB Cartridge; Dynamic NTK RoPE + Head+Tail trigger fusion scaling past 6,000 tokens; why all 3 memory streams (M_p, H_ctx, Z) and SwiGLU Gate LoRA are needed.]
_[Write Section 2.1–2.3 prose here.]_

$ (a_p, M_p^((0))) = E_omega ("Spec"_p), quad h_"trig" = h_T + W_"head" overline(h)_(1:64) $
$ s_emptyset = u_emptyset^top tanh(W_"null" h_"trig") + tau, quad s_p = ( chevron.l "RMSNorm"(W_q h_"trig"), "RMSNorm"(W_a a_p) chevron.r ) / sqrt(d_c) $

#figure(
  placement: top, scope: "parent",
  image("figures/fig_v23_cerebellum_block.svg", width: 100%),
  caption: [*Inside Organ 2 (`5` layers, $d = 512$).* Tri-source cross-attention (`Spec` $M_p$, `Context` $H_"ctx"$, `Intent` $Z$) and `2.62 MB` Rank-16 Cartridge modulation.],
)

#figure(
  booktabs(
    columns: (1.65fr, 1.0fr, 1.15fr), align: (left, right, right),
    [*Component*], [*Size*], [*Runtime Role*],
    [Organ 1: `Qwen4-35B-A3B`], [`NVFP4` / Unified], [`100%` frozen World Brain (`389 tok/s`)],
    [Co-Resident Sidecar (`v2.4`)], [`647.8 MB` VRAM], [`100%` frozen NTK-RoPE aligner + `19.3M` decoder],
    [Affordance Index ($K = 256$)], [`448.0 KB` VRAM], [`0.11 ms` routing (`1.8 KB` / tool)],
    [*Per-Tool Cartridge $phi_p$*], [*`2.62 MB` BF16*], [*`5.7 ms` swap (`3.1–47.6 s` compile)*],
  ),
  caption: [Memory and runtime footprint on a single `16 GB` RTX 5080.],
)

#figure(
  placement: top, scope: "parent",
  image("figures/fig_v23_kv_invariance.svg", width: 100%),
  caption: [*Multi-turn KV-cache invariance:* `97.77%` cached KV reuse across `5` mid-session tool swaps (`TTFT <= 0.1 s`).],
)

= Multi-Span Atomic Pointers (`v2.4`)
// [WRITE BY HAND: Why token-by-token copying fails on long code ((1-eps)^L drift, scatter_add 50x loop hijack, 1-letter BPE subword drop) and how ordinal-conditioned bracket-matched <SPAN_k>(s_k*, e_k*) extracts all arguments in 35 fixed steps.]
_[Write Section 3 prose here.]_

$ s_k^* &= op("argmax")_(1 <= s <= T) [ ( chevron.l q_("st")(overline(x)) + v_k, k_("st")(f_("st")(s)) chevron.r ) / sqrt(d_c) + phi_("pos")(s) ], \
  e_k^* &= op("argmax")_(s_k^* <= e <= T) [ ( chevron.l tilde(q)_k, k_("en")(f_("en")(e)) chevron.r ) / sqrt(d_c) + phi_("len")^((k))(e - s_k^*) ]. $

#figure(
  placement: top, scope: "parent",
  image("figures/fig_v23_span_vs_token.svg", width: 100%),
  caption: [*Multi-Span Atomic Pointers (`v2.4`):* `100%` lossless extraction of `path`, `entry_fn`, and `414`-line code up to `6,125` tokens in `35` fixed steps.],
)

= Live Evaluation & Engineering Boundaries
// [WRITE BY HAND: Walk through the live Qwen4-35B + 6 MCP results, where Raw 35B JSON collapses (0/6 on XL-6), where Raw 35B is fine (<80-line single flat call), and why style/visual selection stays in the Brain.]
_[Write Sections 4 & 5 in your own voice here.]_

#figure(
  placement: top, scope: "parent",
  image("figures/fig_v23_results_summary.svg", width: 100%),
  caption: [*Live empirical summary on `1x RTX 5080 (16 GB)` (`Qwen4-35B-NVFP4` + `6` real Stdio MCPs).*],
)

#figure(
  placement: top, scope: "parent",
  booktabs(
    columns: (1.75fr, 1.15fr, 1.15fr, 1.35fr), align: (left, right, right, right),
    [*Benchmark Suite (Live Execution)*], [*Raw 35B / Prior*], [*Cartridge-LM `v2.4`*], [*Key Efficiency / Gain*],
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
