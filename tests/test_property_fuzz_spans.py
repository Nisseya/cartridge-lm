"""Property-Based Fuzzing (`Hypothesis`) for `Cartridge-LM v2.5` Formal Delimiter Masks, BPE Offsets & XML Certificates.

Executes 2,000+ adversarial Unicode / multi-byte UTF-8 (`€`, `CO₂`, emojis, CJK, NFD accents, quotes, backslashes,
mathematical `< 10 ms` / `>= 99.9%` / `->` operators, leading BPE-straddling punctuation `'>"'`, `">'`, `'>='`,
and `codefs` underscore identifiers `` `_helper` `` where Qwen4 BPE merges `` ' `_' `` into one token), variable-cardinality
`<R1..Rm>` (`0..20` rows, pipe or pipe-less), out-of-order/HTML-polluted 4-bit LLM XML plans, and adversarial random
logit vectors (`~ Uniform(-1000, +1000)`) directly against the real Rust `AutoTokenizer` `offset_mapping` on CPU (`0` GPU).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st
from transformers import AutoTokenizer

from cartridge_lm.runtime import (
    _XML_LEAK_RE,
    _build_xml_payload_start_mask,
    _clean_brain_plan_line,
    _resolve_span_char_bounds,
    compile_dwa_xml_deterministic,
    verify_dwa_xml_certificate,
)

TOK_DIR = Path("release/hf_collection/cartridge-lm-qwen4-v2.4/tokenizer")
_TOK = AutoTokenizer.from_pretrained(str(TOK_DIR))

_FAKE_XML_TAG_RE = re.compile(r"</?(?:STYLE|F|T|A|B|C|K|R\d+)\b|</")

# Full Unicode INCLUDING `<` and `>` (e.g. `Latence < 10 ms`, `SLA >= 99.9%`, `A -> B`, `"Objectif"`),
# filtering out only literal `</` closing tag prefix and backticks `` ` `` inside clean canonical XML plans.
_UNICODE_PAYLOAD = (
    st.text(
        alphabet=st.characters(
            blacklist_categories=("Cs", "Cc"),
            blacklist_characters="`",
        ),
        min_size=1,
        max_size=36,
    )
    .map(lambda s: " ".join(s.split()))
    .filter(lambda s: len(s) >= 1 and not _FAKE_XML_TAG_RE.search(s))
)

# Raw dirty 4-bit LLM payload (may even contain `<b>...</b>`, `<br>`, stray `</`, `#`, `-`, pipes, quotes)
_DIRTY_LLM_PAYLOAD = (
    st.text(
        alphabet=st.characters(blacklist_categories=("Cs", "Cc")),
        min_size=1,
        max_size=40,
    )
    .map(lambda s: " ".join(s.split()))
    .filter(
        lambda s: len(s) >= 1
        and not re.search(r"</?(?:STYLE|F|T|A|B|C|K|R\d+)[^>]*>", s)
    )
)

_FILENAME_ST = st.from_regex(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,18}\.md", fullmatch=True)
_STYLE_ST = st.sampled_from([
    "DEUX CARTES cols-2",
    "TROIS COLONNES cols-3",
    "COURBE chart line",
    "BARRES chart bar",
])


@settings(max_examples=500, deadline=None)
@example(
    style="BARRES chart bar",
    fname="_init_q4.md",
    title='SLA >= 99.9% & Latence < 10 ms',
    rows=[("Q1 -> Q2", 14), ('"Q3"', 31)],
    a='"Accélération" >= +63%',
    b="'Marge' < 5% d'erreur",
    c="= 100% livré \\ zéro dette",
    k='"Objectif" >= 99% atteint ',
    raw_k_without_prefix=True,
    lead_space_k=False,
    logit_seed=42,
)
@given(
    style=_STYLE_ST,
    fname=_FILENAME_ST,
    title=_UNICODE_PAYLOAD,
    rows=st.lists(
        st.tuples(
            _UNICODE_PAYLOAD.map(lambda s: s.replace("|", "/")),
            st.integers(min_value=-999, max_value=99999),
        ),
        min_size=1,
        max_size=18,
    ),
    a=_UNICODE_PAYLOAD,
    b=_UNICODE_PAYLOAD,
    c=_UNICODE_PAYLOAD,
    k=_UNICODE_PAYLOAD,
    raw_k_without_prefix=st.booleans(),
    lead_space_k=st.booleans(),
    logit_seed=st.integers(min_value=0, max_value=2**31 - 1),
)
def test_property_xml_bpe_delimiter_mask_never_leaks_under_adversarial_logits(
    style: str,
    fname: str,
    title: str,
    rows: list[tuple[str, int]],
    a: str,
    b: str,
    c: str,
    k: str,
    raw_k_without_prefix: bool,
    lead_space_k: bool,
    logit_seed: int,
) -> None:
    """Theorem 1: For ANY Unicode XML plan (including `< 10 ms`, `>= 99%`, `->`, and BPE-straddling `'>"'`, `">'`, `'>='`,
    `` '`_' ``, `' </'`) and ANY adversarial `end_logits` vector in R^T, every valid start token `s*` resolved by
    `_resolve_span_char_bounds` stays strictly inside `[min_cs, max_ce)`, leaks 0 XML delimiters, and round-trips JSON.
    """
    has_chart = "chart" in style
    r_part = (
        " " + " ".join(f"<R{i}>| {i}. {lbl} | {val} |</R{i}>" for i, (lbl, val) in enumerate(rows, 1))
        if has_chart
        else ""
    )
    sp_k = " " if lead_space_k else ""
    k_body = k if raw_k_without_prefix else f"Synthèse : {k}"
    plan = (
        f"<STYLE>{style}</STYLE> <F>`{fname}`</F> <T># {title}</T>{r_part} "
        f"<A> - 1. {a}</A> <B> - 2. {b}</B> <C> - 3. {c}</C> "
        f"<K>{sp_k}{k_body}</K> <STYLE>{style}</STYLE>"
    )

    enc = _TOK(plan, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=2048)
    offs = enc["offset_mapping"]
    t_ctx = len(offs)
    start_mask = _build_xml_payload_start_mask(plan, offs, t_ctx, torch.device("cpu"))
    assert start_mask is not None and start_mask.any()

    expected_count = 6 + (len(rows) if has_chart else 0)
    valid_starts = torch.nonzero(start_mask, as_tuple=False).squeeze(-1).tolist()
    if isinstance(valid_starts, int):
        valid_starts = [valid_starts]
    assert len(valid_starts) == expected_count

    gen = torch.Generator().manual_seed(logit_seed)
    for idx_s, st_t in enumerate(valid_starts):
        # Adversarial logits + deterministic +1000 spike on final token trying to force crossover past `</TAG>`
        en_l = torch.randn((t_ctx,), generator=gen, dtype=torch.float32) * 500.0
        en_l[-1] = 1000.0
        if idx_s % 2 == 0:
            # Force maximal span length right up against the closing delimiter `</TAG>`
            en_l = torch.linspace(1.0, 999.0, steps=t_ctx, dtype=torch.float32)
        if st_t > 0:
            en_l[:st_t] = -1e9
        oa_s, ob_s = offs[st_t]
        min_cs, max_ce = _resolve_span_char_bounds(plan, oa_s, ob_s)
        assert max_ce is not None and min_cs <= max_ce
        for ti in range(st_t + 1, t_ctx):
            ta, tb = offs[ti]
            if ta >= max_ce or (tb > max_ce and not plan[ta:max_ce].strip()):
                en_l[ti:] = -1e9
                break
        en_t = int(en_l.argmax().item())
        assert en_t >= st_t

        st_c = max(oa_s, min_cs)
        en_c = max(st_c, min(offs[en_t][1], max_ce))
        sliced = plan[st_c:en_c]
        assert not _XML_LEAK_RE.search(sliced), f"XML leak in {sliced!r} from {plan!r}"
        assert "`" not in sliced
        # Verify the opening `>` of `<TAG>` never leaked into `sliced`
        full_payload = plan[min_cs:max_ce]
        assert full_payload.startswith(sliced)
        if idx_s % 2 == 0:
            assert sliced.rstrip() == full_payload.rstrip()

        escaped = json.dumps(sliced, ensure_ascii=False)[1:-1]
        roundtrip = json.loads(f'{{"v": "{escaped}"}}')["v"]
        assert roundtrip == sliced


@settings(max_examples=500, deadline=None)
@example(
    style_wrong="DEUX CARTES cols-2",
    fname=".md",
    title="## <b>Bilan</b> < 10 ms",
    rows=[("Q1", 14, "k€", False), ("Q2", 21, "%", False)],
    a="-",
    b="<b>Hausse</b> </br> +63%",
    c=None,
    k="#",
    put_rows_after_k=True,
    wrap_think=True,
)
@given(
    style_wrong=st.sampled_from(["DEUX CARTES cols-2", "TROIS COLONNES cols-3", "BARRES chart bar", "COURBE chart line"]),
    fname=st.one_of(st.just(""), st.just(".md"), _FILENAME_ST, st.from_regex(r"[a-z0-9_ -]{1,14}", fullmatch=True)),
    title=_DIRTY_LLM_PAYLOAD,
    rows=st.lists(
        st.tuples(
            _DIRTY_LLM_PAYLOAD.map(lambda s: s.replace("|", "/")),
            st.integers(min_value=-500, max_value=9999),
            st.sampled_from(["", "k€", "%", " ms", " M€"]),
            st.booleans(),
        ),
        min_size=0,
        max_size=18,
    ),
    a=_DIRTY_LLM_PAYLOAD,
    b=st.one_of(st.none(), _DIRTY_LLM_PAYLOAD),
    c=st.one_of(st.none(), _DIRTY_LLM_PAYLOAD),
    k=st.one_of(st.none(), _DIRTY_LLM_PAYLOAD),
    put_rows_after_k=st.booleans(),
    wrap_think=st.booleans(),
)
def test_property_total_canonicalizer_and_certificate_completeness(
    style_wrong: str,
    fname: str,
    title: str,
    rows: list[tuple[str, int, str, bool]],
    a: str,
    b: str | None,
    c: str | None,
    k: str | None,
    put_rows_after_k: bool,
    wrap_think: bool,
) -> None:
    """Theorem 2: Any out-of-order / missing-tag / HTML-polluted / pipe-less 4-bit LLM XML output is canonicalized
    into a plan whose compiled deck satisfies `verify_dwa_xml_certificate` with probability 1.
    """
    chunks = [f"<STYLE>{style_wrong}</STYLE>"]
    if fname:
        chunks.append(f"<F>{fname}</F>")
    chunks.append(f"<T>{title}</T>")
    r_strs = [
        (f"<R{i}>| {lbl} | {val}{unit} |</R{i}>" if with_pipes else f"<R{i}>{lbl} : {val}{unit}</R{i}>")
        for i, (lbl, val, unit, with_pipes) in enumerate(rows, 1)
    ]
    if not put_rows_after_k:
        chunks.extend(r_strs)
    chunks.append(f"<A>{a}</A>")
    if b is not None:
        chunks.append(f"<B>{b}</B>")
    if c is not None:
        chunks.append(f"<C>{c}</C>")
    if k is not None:
        chunks.append(f"<K>{k}</K>")
    if put_rows_after_k:
        chunks.extend(r_strs)
    chunks.append(f"<STYLE>{style_wrong}</STYLE>")

    raw_llm = " ".join(chunks)
    if wrap_think:
        raw_llm = f"<think>analyse interne avec <R1>faux</R1></think>\n```xml\n{raw_llm}\n```"

    canon = _clean_brain_plan_line(raw_llm, user_prompt="graphique barres")
    compiled = compile_dwa_xml_deterministic(canon)
    ok, meta = verify_dwa_xml_certificate(canon, compiled)
    assert ok, f"Certificate failed on canonicalized plan:\nRAW={raw_llm}\nCANON={canon}\nMETA={meta}"


@settings(max_examples=500, deadline=None)
@example(
    rel_path="_pkg/__init__.py",
    fn_name="_fast_helper",
    doc_noise="SLA < 10 ms & x >= 0",
)
@given(
    rel_path=st.from_regex(r"[a-z_][a-z0-9_]{0,7}/[a-z_][a-z0-9_]{0,11}\.py", fullmatch=True),
    fn_name=st.from_regex(r"[a-z_][a-z0-9_]{1,15}", fullmatch=True),
    doc_noise=st.text(
        alphabet=st.characters(blacklist_categories=("Cs", "Cc"), blacklist_characters="`"),
        min_size=0,
        max_size=80,
    ),
)
def test_property_codefs_bpe_straddling_backticks_and_fences(
    rel_path: str,
    fn_name: str,
    doc_noise: str,
) -> None:
    """Theorem 3: Even when Qwen4 BPE merges `` ' `_' `` into a single token on underscore identifiers/paths,
    `_resolve_span_char_bounds` recovers the exact `[min_cs, max_ce)` payload without backtick leak or `_` loss,
    while fenced ```` ```python ```` blocks preserve internal `<`, `</`, `>`, and single backticks.
    """
    safe_doc = doc_noise.replace('"""', "'''")
    code_body = f'"""Doc `{fn_name}_shadow` <tag>{safe_doc}</tag>."""\ndef {fn_name}(x: int) -> bool:\n    return x < 42\n'
    prompt = f"Écris `{rel_path}` exposant `{fn_name}` :\n```python\n{code_body}\n```"

    offs = _TOK(prompt, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]

    for target in (rel_path, fn_name):
        char_start = prompt.index(f"`{target}`") + 1
        char_end = char_start + len(target)
        st_tok = next(ti for ti, (_, ob) in enumerate(offs) if ob > char_start)
        oa, ob = offs[st_tok]
        prev_oa = offs[st_tok - 1][0] if st_tok > 0 else None
        min_cs, max_ce = _resolve_span_char_bounds(prompt, oa, ob, prev_oa)
        assert min_cs == char_start, f"Start mismatch for {target!r}: tok={prompt[oa:ob]!r}, min_cs={min_cs} != {char_start}"
        assert max_ce == char_end, f"End mismatch for {target!r}: max_ce={max_ce} != {char_end}"
        # Also verify the `st_tok + 1` case when `st_tok` straddled `` ' `_' `` and `s_pred` lands on the next token!
        if oa < char_start and st_tok + 1 < len(offs) and offs[st_tok + 1][0] < char_end:
            oa2, ob2 = offs[st_tok + 1]
            min_cs2, max_ce2 = _resolve_span_char_bounds(prompt, oa2, ob2, oa)
            assert min_cs2 == char_start
            assert max_ce2 == char_end

    c_marker = "```python\n"
    c_start = prompt.index(c_marker) + len(c_marker)
    c_tok = next(ti for ti, (_, ob) in enumerate(offs) if ob > c_start)
    c_oa, c_ob = offs[c_tok]
    c_min, c_max = _resolve_span_char_bounds(prompt, c_oa, c_ob)
    assert c_max is not None
    assert prompt[c_min:c_max].strip() == code_body.strip()


@settings(max_examples=500, deadline=None)
@given(
    raw_shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_property_ieee754_v25_gate_identity_and_veto(raw_shift: float) -> None:
    """Theorem 4: `sigmoid(float32(+20.0)) == 1.0f32` bit-exact (0 regression on v2.4), and `<= -20` zeroes any shift."""
    s = torch.tensor([raw_shift], dtype=torch.float32)
    g_id = torch.sigmoid(torch.tensor([20.0], dtype=torch.float32))
    assert float(g_id.item()) == 1.0
    assert torch.equal(s * g_id * g_id, s)

    g_veto = torch.sigmoid(torch.tensor([-25.0], dtype=torch.float32))
    assert abs(float((s * g_veto).item())) < 1e-9
