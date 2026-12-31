"""Cross-Platform `CartridgeRuntime` (`CUDA` Blackwell NVFP4 / `Basalt`, macOS `MPS` / `Strata`, and `CPU`).

Mounts a shared Universal Sidecar (`sidecar.safetensors`) + `K` hot-swappable `2.62 MB` MCP Cartridges,
routes requests in `O(K)` (`~0.11 ms` at `K=256`), synthesizes verified JSON tool calls via `Token-Copy` +
`Multi-Span <SPAN_k>(s_k*, e_k*)`, executes them on live Stdio MCP servers, and chats with any OpenAI-compatible
local World Brain (`Basalt`, `Strata`, `MLX`, `vLLM`, `llama.cpp`) with `0%` tool manuals in the Brain prompt.
"""

from __future__ import annotations

import json
import re
import shlex
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cartridge_lm.checkpoint import (
    load_cartridge_safetensors,
    load_sidecar_safetensors,
    resolve_bundle_path,
)
from cartridge_lm.device import device_autocast, resolve_device, synchronize_device
from rsilab.harness.mcp_client import MCPStdioClient
from rsilab.models.brain_cerebellum import SPAN_DONE_ID, SPAN_OPEN_ID, CerebellumCartridge

EOS_ID = 0
BOS_ACT_ID = 1

SYS_PLAN_DWA_V2 = (
    "Résume la demande de slides en UNE SEULE LIGNE XML compacte (zéro retour à la ligne, <= 8 mots par balise, <= 10 mots dans <K>, "
    "en gardant les mots-clés, sigles et chiffres EXACTS de l'utilisateur). Termine obligatoirement par la même balise <STYLE> qu'au début.\n"
    "Choix du style : dès qu'il y a >= 3 valeurs numériques à tracer, choisis OBLIGATOIREMENT <STYLE>BARRES chart bar</STYLE> (catégories, trimestres Q1..Q4, sources) "
    "ou <STYLE>COURBE chart line</STYLE> (série temporelle annuelle), JAMAIS cols-2/cols-3. Mets UNIQUEMENT le nombre pur (sans unité k€/%/ms) dans la 2e colonne de <Rn>.\n"
    "Ordre STRICT des balises : <STYLE>...</STYLE> <F>`fichier.md`</F> <T># Titre</T> [<R1>| 1. Label | Nombre |</R1> ... AVANT <A>] <A> - 1. ...</A> <B> - 2. ...</B> <C> - 3. ...</C> <K>Synthèse : ...</K> <STYLE>...</STYLE>\n"
    "Ex 1 (2 cartes) : <STYLE>DEUX CARTES cols-2</STYLE> <F>`note.md`</F> <T># Sujet A-B</T> <A> - 1. Atout principal</A> <B> - 2. Risque et limite</B> <C> - 3. Bénéfice ciblé</C> <K>Synthèse : Sujet A-B sous contrôle strict</K> <STYLE>DEUX CARTES cols-2</STYLE>\n"
    "Ex 2 (3 colonnes) : <STYLE>TROIS COLONNES cols-3</STYLE> <F>`cadre.md`</F> <T># Cadre 3 Piliers</T> <A> - 1. Pilier légal</A> <B> - 2. Droits garantis</B> <C> - 3. Notification 72h</C> <K>Synthèse : Conformité stricte exigée</K> <STYLE>TROIS COLONNES cols-3</STYLE>\n"
    "Ex 3 (courbe) : <STYLE>COURBE chart line</STYLE> <F>`taux.md`</F> <T># Taux 2018–2021</T> <R1>| 1. 2018 | 1.9 |</R1> <R2>| 2. 2019 | 4.5 |</R2> <R3>| 3. 2020 | 3.1 |</R3> <R4>| 4. 2021 | 2.0 |</R4> <A> - 1. Pic observé en 2019</A> <B> - 2. Action banque centrale</B> <C> - 3. Retour vers 2.0%</C> <K>Synthèse : Stabilisation durable à 2.0%</K> <STYLE>COURBE chart line</STYLE>\n"
    "Ex 4 (barres) : <STYLE>BARRES chart bar</STYLE> <F>`ventes.md`</F> <T># Ventes Annuelles</T> <R1>| 1. Q1 | 14 |</R1> <R2>| 2. Q2 | 21 |</R2> <R3>| 3. Q3 | 19 |</R3> <R4>| 4. Q4 | 31 |</R4> <A> - 1. Accélération +63% au Q4</A> <B> - 2. Dynamique commerciale</B> <C> - 3. Hausse grands comptes</C> <K>Synthèse : Objectif annuel dépassé</K> <STYLE>BARRES chart bar</STYLE>"
)

_DWA_SLIDE_HINT_RE = re.compile(
    r"\b(slides?|diapos?|diapositives?|présentations?|presentations?|deck|pptx|marp|powerpoint)\b",
    re.IGNORECASE,
)
_DWA_LINE_HINT_RE = re.compile(r"\b(courbe|line|évolution|evolution|trajectoire|20\d{2})\b", re.IGNORECASE)


def _looks_like_dwa_slide_prompt(prompt: str) -> bool:
    stripped = prompt.lstrip()
    if stripped.startswith("<STYLE>"):
        return False
    return bool(_DWA_SLIDE_HINT_RE.search(stripped))


_INLINE_TAG_CLEAN_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_-]*(?:\s[^<>]*)?>")


def _clean_payload_text(s: str) -> str:
    txt = re.sub(r"<(?:b|strong)>(.*?)</(?:b|strong)>", r"**\1**", s, flags=re.IGNORECASE)
    txt = re.sub(r"<br\s*/?>", " ", txt, flags=re.IGNORECASE)
    txt = _INLINE_TAG_CLEAN_RE.sub(" ", txt)
    txt = txt.replace("</", "/ ")
    return " ".join(txt.split())


def _canonicalize_r_row(idx_1based: int, inner: str) -> str:
    cleaned = _clean_payload_text(inner)
    stripped = cleaned.strip().strip("|").strip()
    if "|" in stripped:
        cells = [c.strip() for c in stripped.split("|")]
    elif ";" in stripped:
        cells = [c.strip() for c in stripped.split(";", 1)]
    elif ":" in stripped:
        cells = [c.strip() for c in stripped.split(":", 1)]
    else:
        cells = [stripped]

    if len(cells) >= 2:
        lbl = re.sub(r"^\d+\.\s*", "", cells[0]).replace("|", "/").strip() or f"Série {idx_1based}"
        num_m = re.search(r"[-+]?\d+(?:[.,]\d+)?", cells[1])
        val = num_m.group(0).replace(",", ".") if num_m else "0"
        return f"| {idx_1based}. {lbl} | {val} |"

    raw_one = re.sub(r"^\d+\.\s*", "", stripped).replace("|", "/").strip()
    nums = list(re.finditer(r"[-+]?\d+(?:[.,]\d+)?", raw_one))
    if nums:
        last_m = nums[-1]
        val = last_m.group(0).replace(",", ".")
        lbl = (raw_one[: last_m.start()] + raw_one[last_m.end() :]).strip(" ,;:-") or f"Série {idx_1based}"
        return f"| {idx_1based}. {lbl} | {val} |"
    lbl = raw_one or f"Série {idx_1based}"
    return f"| {idx_1based}. {lbl} | 0 |"


def _clean_brain_plan_line(raw: str, user_prompt: str = "") -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    one_line = " ".join(txt.splitlines()).strip()
    m = re.search(r"<STYLE>.*</STYLE>", one_line)
    plan = m.group(0).strip() if m else one_line
    if not plan.startswith("<STYLE>"):
        return plan

    # Canonicalize tag order, backticks, `#` prefix, `<Rn>` numeric cells, and `<STYLE>` consistency
    # so 4-bit quantized local LLMs (e.g. Qwen4 4-bit MLX) never feed out-of-order XML to the cartridge!
    st_m = re.search(r"<STYLE>(.*?)</STYLE>", plan)
    f_m = re.search(r"<F>(.*?)</F>", plan)
    t_m = re.search(r"<T>(.*?)</T>", plan)
    a_m = re.search(r"<A>(.*?)</A>", plan)
    b_m = re.search(r"<B>(.*?)</B>", plan)
    c_m = re.search(r"<C>(.*?)</C>", plan)
    k_m = re.search(r"<K>(.*?)</K>", plan)
    r_matches = re.findall(r"<R(\d+)>(.*?)</R\1>", plan)
    if not st_m or not (t_m or a_m or r_matches):
        return plan

    style_val = _clean_payload_text(st_m.group(1))
    if r_matches and ("chart" not in style_val.lower()):
        # LLM emitted `<R1..Rn>` chart data but accidentally tagged `cols-2` / `cols-3`!
        is_line = bool(_DWA_LINE_HINT_RE.search(user_prompt)) and not bool(
            re.search(r"\b(barres?|bar)\b", user_prompt, re.IGNORECASE)
        )
        style_val = "COURBE chart line" if is_line else "BARRES chart bar"

    raw_fname = _clean_payload_text(f_m.group(1)) if f_m else ""
    fname = re.sub(r"[<>`\"'\s]+", "_", raw_fname.strip().strip("`").strip()).strip("_.") or "presentation.md"
    if not fname.endswith(".md"):
        fname = f"{fname}.md"
    if fname == ".md":
        fname = "presentation.md"

    raw_title = _clean_payload_text(t_m.group(1)).lstrip("#").strip() if t_m else ""
    title_inner = f"# {raw_title or 'Synthèse'}"

    def _norm_bullet(idx_b: int, s: str) -> str:
        cleaned_b = _clean_payload_text(s)
        body_b = re.sub(r"^[-*•\s]*\d+\.\s*", "", cleaned_b.strip())
        body_b = re.sub(r"^[-*•]+\s*", "", body_b).strip()
        if not body_b:
            body_b = f"Point clé {idx_b}"
        return f" - {idx_b}. {body_b}"

    a_raw = a_m.group(1) if a_m else "Point clé principal"
    b_raw = b_m.group(1) if b_m else "Analyse complémentaire"
    c_raw = c_m.group(1) if c_m else "Impact opérationnel"
    raw_k = _clean_payload_text(k_m.group(1)).lstrip("#").strip() if k_m else ""
    k_inner = raw_k or title_inner.lstrip("#").strip() or "Objectif validé"
    if not k_inner.lower().startswith("synthèse"):
        k_inner = f"Synthèse : {k_inner}"

    parts = [f"<STYLE>{style_val}</STYLE>", f"<F>`{fname}`</F>", f"<T>{title_inner}</T>"]
    if "chart" in style_val.lower() and r_matches:
        r_sorted = sorted(((int(k_i), v_i) for k_i, v_i in r_matches), key=lambda x: x[0])
        for idx_r, (_, r_raw) in enumerate(r_sorted, start=1):
            parts.append(f"<R{idx_r}>{_canonicalize_r_row(idx_r, r_raw)}</R{idx_r}>")
    parts.extend([
        f"<A>{_norm_bullet(1, a_raw)}</A>",
        f"<B>{_norm_bullet(2, b_raw)}</B>",
        f"<C>{_norm_bullet(3, c_raw)}</C>",
        f"<K>{k_inner}</K>",
        f"<STYLE>{style_val}</STYLE>",
    ])
    return " ".join(parts)


_XML_PAYLOAD_SPAN_RE = re.compile(r"<(F|T|A|B|C|K|R\d+)>(.*?)</\1>")
_XML_LEAK_RE = re.compile(r"</?(?:STYLE|F|T|A|B|C|K|R\d+)\b|</")


def _xml_payload_intervals(raw_ctx: str) -> list[tuple[int, int]]:
    if not raw_ctx.lstrip().startswith("<STYLE>"):
        return []
    intervals: list[tuple[int, int]] = []
    for m in _XML_PAYLOAD_SPAN_RE.finditer(raw_ctx):
        tag_name = m.group(1)
        ca, cb = m.span(2)
        if tag_name == "F":
            if ca < cb and raw_ctx[ca] == "`":
                ca += 1
            if cb > ca and raw_ctx[cb - 1] == "`":
                cb -= 1
        elif tag_name == "K":
            while ca < cb and raw_ctx[ca] == " ":
                ca += 1
        if ca < cb:
            intervals.append((ca, cb))
    return intervals


def _build_xml_payload_start_mask(raw_ctx: str, offs: list[tuple[int, int]], t_ctx: int, device: torch.device) -> torch.Tensor | None:
    """Formal start-token constraint for `<STYLE>...` plans: spans may ONLY start inside payload tags."""
    if not offs:
        return None
    intervals = _xml_payload_intervals(raw_ctx)
    if not intervals:
        return None

    mask = torch.zeros((t_ctx,), dtype=torch.bool, device=device)
    for ca, cb in intervals:
        st_i = next((ti for ti, (_, ob) in enumerate(offs) if ob > ca and ti < t_ctx), None)
        if st_i is not None and offs[st_i][0] < cb:
            mask[st_i] = True
    return mask if mask.any() else None


def _resolve_span_char_bounds(
    raw_ctx: str,
    oa: int,
    ob: int,
    prev_oa: int | None = None,
) -> tuple[int, int | None]:
    """Exact character-level `[min_cs, max_ce)` bounds for a BPE start token spanning `[oa, ob)`.

    Handles BPE tokens that straddle opening XML `>` (e.g. `'>\"'`, `\">'\"`, `'>='`) or opening
    inline backticks (e.g. `` ' `_' `` on Python underscore identifiers like `` `_helper` ``, whether
    `s_pred` lands on `` ' `_' `` itself or on the immediately following identifier token).
    """
    n = len(raw_ctx)
    if oa < 0 or oa >= n:
        return max(0, oa), None
    ob_eff = max(oa + 1, min(ob, n))
    prefix = raw_ctx[:oa]

    # 1. Triple-backtick fenced code block (`codefs` ```python\n...```): allow `<`, `</`, single `` ` `` inside!
    if prefix.count("```") % 2 == 1:
        close_fence = raw_ctx.rfind("\n```")
        if close_fence < oa:
            close_fence = raw_ctx.find("```", oa)
        return oa, (close_fence if close_fence >= oa else None)

    # 2. XML payload tag (`<F>`, `<T>`, `<Rn>`, `<A>`, `<B>`, `<C>`, `<K>`): exact `[ca, cb)` interval!
    if raw_ctx.lstrip().startswith("<STYLE>"):
        for ca, cb in _xml_payload_intervals(raw_ctx):
            if oa < cb and ob_eff > ca:
                return max(oa, ca), cb

    # 3. Inline single-backtick span (`pkg/a.py`, `_helper`, `<F>`bilan.md`</F>`): cannot cross closing `` ` ``!
    if oa > 0 and raw_ctx[oa - 1] == "`":
        close_bt = raw_ctx.find("`", oa)
        return oa, (close_bt if close_bt >= oa else None)
    tok_sub = raw_ctx[oa:ob_eff]
    if "```" not in tok_sub and "`" in tok_sub and prefix.count("`") % 2 == 0:
        min_cs = oa + tok_sub.index("`") + 1
        if min_cs < ob_eff:
            close_bt = raw_ctx.find("`", min_cs)
            return min_cs, (close_bt if close_bt >= min_cs else None)
    if prefix.count("`") % 2 == 1:
        open_bt = prefix.rfind("`")
        min_cs = (open_bt + 1) if (prev_oa is not None and prev_oa <= open_bt < oa) else oa
        close_bt = raw_ctx.find("`", min_cs)
        return min_cs, (close_bt if close_bt >= min_cs else None)

    return oa, None


def _delimiter_upper_char_bound(raw_ctx: str, st_c: int, st_end_c: int | None = None) -> int | None:
    """Exact structural upper character bound `e_max(s*)` preventing ANY delimiter/tag crossover."""
    ob = st_end_c if st_end_c is not None else (st_c + 1)
    _, max_ce = _resolve_span_char_bounds(raw_ctx, st_c, ob)
    return max_ce


def compile_dwa_xml_deterministic(plan: str) -> dict[str, Any] | None:
    """Total `O(N)` AST compiler for `<STYLE>...</STYLE>` plans (handles arbitrary `m` chart rows > 16 spans)."""
    if not plan.lstrip().startswith("<STYLE>"):
        return None
    st_m = re.search(r"<STYLE>(.*?)</STYLE>", plan)
    f_m = re.search(r"<F>`?(.*?)`?</F>", plan)
    t_m = re.search(r"<T>(.*?)</T>", plan)
    a_m = re.search(r"<A>(.*?)</A>", plan)
    b_m = re.search(r"<B>(.*?)</B>", plan)
    c_m = re.search(r"<C>(.*?)</C>", plan)
    k_m = re.search(r"<K>(.*?)</K>", plan)
    if not (st_m and f_m and t_m and a_m and b_m and c_m and k_m):
        return None

    style_l = st_m.group(1).lower()
    fname = f_m.group(1).strip().strip("`")
    title = t_m.group(1).strip()
    if not title.startswith("#"):
        title = f"# {title}"
    a_s, b_s, c_s = a_m.group(1), b_m.group(1), c_m.group(1)
    k_s = k_m.group(1).strip()
    r_matches = sorted(
        ((int(idx_s), row_s.strip()) for idx_s, row_s in re.findall(r"<R(\d+)>(.*?)</R\1>", plan)),
        key=lambda x: x[0],
    )

    if "chart" in style_l and r_matches:
        ckind = "line" if "line" in style_l else "bar"
        rows_md = "\n".join(r for _, r in r_matches)
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n{title}\n\n## Analyse chiffrée\n\n---\n\n"
            "<!-- _class: content with-title split-65 cards with-takeaway small -->\n\n"
            f"{title}\n\n```chart {ckind}\n| Série | Valeur |\n| --- | ---: |\n{rows_md}\n```\n\n"
            f"> ### Analyse\n>\n>{a_s}\n>{b_s}\n>{c_s}\n\n"
            f"{k_s}\n\n---\n\n<!-- _class: closing -->\n\n# {k_s}\n"
        )
    elif "cols-3" in style_l:
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n{title}\n\n## Les 3 piliers clés\n\n---\n\n"
            "<!-- _class: content with-title cols-3 cards with-takeaway medium -->\n\n"
            f"{title}\n\n> ### Pilier 1\n>\n>{a_s}\n\n<!-- -->\n\n"
            f"> ### Pilier 2\n>\n>{b_s}\n\n<!-- -->\n\n"
            f"> ### Pilier 3\n>\n>{c_s}\n\n"
            f"{k_s}\n\n---\n\n<!-- _class: closing -->\n\n# {k_s}\n"
        )
    else:
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n{title}\n\n## Synthèse exécutive\n\n---\n\n"
            "<!-- _class: content with-title cols-2 cards cards-header with-takeaway medium -->\n\n"
            f"{title}\n\n> ### Points clés\n>\n>{a_s}\n\n<!-- -->\n\n"
            f"> ### Perspectives\n>\n>{b_s}\n>{c_s}\n\n"
            f"{k_s}\n\n---\n\n<!-- _class: closing -->\n\n# {k_s}\n"
        )
    return {"tool": "create_deck", "arguments": {"path": fname, "text": md}}


def verify_dwa_xml_certificate(plan: str, parsed_call: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    """`O(N)` formal verifier proving 0 tag leaks, exact `<Rn>` cardinality, and 100% verbatim payload inclusion."""
    if not isinstance(parsed_call, dict) or parsed_call.get("tool") != "create_deck":
        return False, {"reason": "invalid_tool_call"}
    args = parsed_call.get("arguments")
    if not isinstance(args, dict):
        return False, {"reason": "missing_arguments"}
    path_out = str(args.get("path", ""))
    md = str(args.get("text", ""))
    if not path_out or not md:
        return False, {"reason": "empty_path_or_text"}
    if _XML_LEAK_RE.search(md) or _XML_LEAK_RE.search(path_out):
        return False, {"reason": "xml_delimiter_leak"}

    f_m = re.search(r"<F>`?(.*?)`?</F>", plan)
    if f_m and path_out != f_m.group(1).strip().strip("`"):
        return False, {"reason": "path_mismatch"}

    for tag in ("T", "A", "B", "C", "K"):
        tm = re.search(rf"<{tag}>(.*?)</{tag}>", plan)
        if tm:
            expected_sub = tm.group(1).strip()
            if expected_sub and expected_sub not in md:
                return False, {"reason": f"missing_payload_{tag}"}

    st_m = re.search(r"<STYLE>(.*?)</STYLE>", plan)
    r_rows = [r.strip() for _, r in re.findall(r"<R(\d+)>(.*?)</R\1>", plan)]
    if st_m and "chart" in st_m.group(1).lower() and r_rows:
        chart_m = re.search(r"```chart\s+(?:bar|line)\n([\s\S]*?)\n```", md)
        if not chart_m:
            return False, {"reason": "missing_chart_fence"}
        table_lines = [ln.strip() for ln in chart_m.group(1).splitlines() if ln.strip().startswith("|")]
        data_lines = [ln for ln in table_lines[2:]] if len(table_lines) >= 2 else []
        if len(data_lines) != len(r_rows):
            return False, {"reason": "row_cardinality_mismatch", "expected_rows": len(r_rows), "emitted_rows": len(data_lines)}
        for r_expected in r_rows:
            if r_expected not in data_lines:
                return False, {"reason": "missing_chart_row"}

    return True, {"verified": True, "expected_rows": len(r_rows)}


def _discover_openai_model(base_url: str, api_key: str = "local", timeout: float = 5.0) -> str | None:
    try:
        url = base_url.rstrip("/") + "/models"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"}, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict) and models[0].get("id"):
            return str(models[0]["id"])
    except Exception:
        return None
    return None


@dataclass
class MountedCartridge:
    name: str
    cartridge: CerebellumCartridge
    spec_text: str
    manifest: dict[str, Any]
    mcp_cmd: list[str] | None = None


@dataclass
class RouteDecision:
    selected_mcp: str  # "NO_TOOL" or mounted cartridge name
    tool_index: int    # 0 = NO_TOOL, 1..K = mounted index
    margin_over_no_tool: float
    route_ms: float


def openai_compatible_chat(
    messages: list[dict[str, str]],
    base_url: str = "http://127.0.0.1:8092/v1",
    model: str = "auto",
    max_tokens: int = 512,
    temperature: float = 0.0,
    api_key: str = "local",
    timeout: float = 120.0,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Zero-dependency OpenAI `/v1/chat/completions` client (`Basalt`, `Strata`, `MLX`, `vLLM`, `llama.cpp`)."""
    resolved_model = model
    if not resolved_model or resolved_model == "auto":
        resolved_model = _discover_openai_model(base_url, api_key=api_key) or "qwen4"

    url = base_url.rstrip("/") + "/chat/completions"

    def _post(m_name: str, with_no_think: bool) -> tuple[dict[str, Any], float]:
        payload: dict[str, Any] = {
            "model": m_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if with_no_think:
            payload["reasoning_effort"] = "none"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), max(1e-6, time.perf_counter() - t0)

    try:
        body, elapsed_s = _post(resolved_model, disable_thinking)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404, 422):
            fallback = _discover_openai_model(base_url, api_key=api_key)
            if fallback and fallback != resolved_model:
                resolved_model = fallback
            try:
                body, elapsed_s = _post(resolved_model, False)
            except Exception:
                raise exc from None
        else:
            raise

    content = body["choices"][0]["message"].get("content") or ""
    usage = body.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    return {
        "model": resolved_model,
        "content": content,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": comp_toks,
        "tok_per_s": round(comp_toks / elapsed_s, 1) if comp_toks else 0.0,
        "latency_ms": round(elapsed_s * 1000.0, 1),
    }


@torch.no_grad()
def decode_hybrid_greedy_crossplatform(
    sidecar: Any,
    act_tok: Any,
    h_tok_ctx: torch.Tensor,
    ctx_ids: torch.Tensor,
    ctx_mask: torch.Tensor,
    z_intent: torch.Tensor,
    cartridge: CerebellumCartridge | None,
    raw_ctx_texts: list[str] | None = None,
    max_new: int = 420,
) -> tuple[list[str], dict[str, Any]]:
    """Device-agnostic (`cuda` / `mps` / `cpu`) Token-Pointer + Multi-Span `<SPAN_k>` Greedy Decoder."""
    dev = z_intent.device
    t0 = time.perf_counter()
    b, t_ctx = ctx_ids.shape
    cur = torch.full((b, 1), BOS_ACT_ID, dtype=torch.long, device=dev)
    done_e = torch.full((b, 1), -1, dtype=torch.long, device=dev)
    fin = torch.zeros((b,), dtype=torch.bool, device=dev)

    offsets_per_b: list[list[tuple[int, int]]] = []
    start_masks_per_b: list[torch.Tensor | None] = [None for _ in range(b)]
    if raw_ctx_texts is not None:
        for bi_m, txt in enumerate(raw_ctx_texts):
            enc = act_tok(txt, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=t_ctx)
            offs_m = enc["offset_mapping"]
            offsets_per_b.append(offs_m)
            start_masks_per_b[bi_m] = _build_xml_payload_start_mask(txt, offs_m, t_ctx, dev)

    span_injections: list[dict[int, str]] = [{} for _ in range(b)]
    last_span_end = torch.full((b,), -1, dtype=torch.long, device=dev)
    spans_triggered = 0
    steps_run = 0

    for _ in range(max_new):
        steps_run += 1
        with device_autocast(dev):
            lp, x_hid = sidecar.cerebellum(
                action_in_ids=cur,
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_intent,
                h_ctx=h_tok_ctx,
                ctx_input_ids=ctx_ids,
                cartridge=cartridge,
                ctx_valid_mask=ctx_mask,
                last_only=True,
                span_done_end_idx=done_e,
                return_hidden=True,
            )
        nxt = lp[:, -1].argmax(-1)
        nxt = torch.where(fin, torch.full_like(nxt, EOS_ID), nxt)
        nxt_done_e = torch.full((b, 1), -1, dtype=torch.long, device=dev)

        is_span = (nxt == SPAN_OPEN_ID) & (~fin)
        if is_span.any() and cartridge is not None:
            sp_idx = torch.nonzero(is_span, as_tuple=False).squeeze(-1)
            ord_cur = (cur[sp_idx] == SPAN_DONE_ID).long().sum(dim=-1)
            st_mask_sub: torch.Tensor | None = None
            if any(start_masks_per_b[bi_s] is not None for bi_s in sp_idx.tolist()):
                rows_m = [
                    start_masks_per_b[bi_s] if start_masks_per_b[bi_s] is not None else ctx_mask[bi_s].bool()
                    for bi_s in sp_idx.tolist()
                ]
                st_mask_sub = torch.stack(rows_m, dim=0)
            with device_autocast(dev):
                _, en_l, s_pred = sidecar.cerebellum.predict_span_logits(
                    x_span=x_hid[sp_idx, 0, :],
                    h_ctx=h_tok_ctx[sp_idx],
                    ctx_input_ids=ctx_ids[sp_idx],
                    brain_tok_emb=sidecar.action_tok_emb,
                    ctx_valid_mask=ctx_mask[sp_idx],
                    cartridge=cartridge,
                    start_idx_override=None,
                    span_ord=ord_cur,
                    prev_end_idx=last_span_end[sp_idx],
                    start_valid_mask=st_mask_sub,
                )
                # Formal structural delimiter clamp on `en_l`: forbids `[s*, e*]` from crossing closing
                # XML tags (`</TAG>`), inline backticks (`` ` ``), or closing code fences (```` ``` ````)!
                if raw_ctx_texts is not None:
                    en_l = en_l.clone()
                    for k_i, bi_t in enumerate(sp_idx.tolist()):
                        if bi_t < len(offsets_per_b) and offsets_per_b[bi_t]:
                            offs_b = offsets_per_b[bi_t]
                            st_t = int(s_pred[k_i].item())
                            if st_t < len(offs_b):
                                oa_s, ob_s = offs_b[st_t]
                                prev_oa = offs_b[st_t - 1][0] if st_t > 0 else None
                                _, max_ce = _resolve_span_char_bounds(raw_ctx_texts[bi_t], oa_s, ob_s, prev_oa)
                                if max_ce is not None:
                                    for ti in range(st_t + 1, min(len(offs_b), en_l.size(1))):
                                        ta, tb = offs_b[ti]
                                        if ta >= max_ce or (tb > max_ce and not raw_ctx_texts[bi_t][ta:max_ce].strip()):
                                            en_l[k_i, ti:] = -1e9
                                            break
                e_pred = en_l.argmax(dim=-1)

            for k_i, bi_t in enumerate(sp_idx.tolist()):
                st_tok = int(s_pred[k_i].item())
                en_tok = int(e_pred[k_i].item())
                if raw_ctx_texts is not None and bi_t < len(offsets_per_b) and offsets_per_b[bi_t]:
                    offs = offsets_per_b[bi_t]
                    clamped_st = min(st_tok, len(offs) - 1)
                    oa_s, ob_s = offs[clamped_st]
                    prev_oa = offs[clamped_st - 1][0] if clamped_st > 0 else None
                    min_cs, max_ce = _resolve_span_char_bounds(raw_ctx_texts[bi_t], oa_s, ob_s, prev_oa)
                    st_c = min_cs
                    en_c = offs[min(en_tok, len(offs) - 1)][1]
                    if max_ce is not None:
                        en_c = min(en_c, max_ce)
                    en_c = max(st_c, en_c)
                    raw_slice = raw_ctx_texts[bi_t][st_c:en_c].strip("\n")
                    if (
                        st_c > 0
                        and raw_ctx_texts[bi_t][st_c - 1] == ">"
                        and raw_slice.startswith(" ")
                        and not raw_slice.startswith(" -")
                    ):
                        raw_slice = raw_slice.lstrip(" ")
                else:
                    raw_slice = act_tok.decode(ctx_ids[bi_t, st_tok : en_tok + 1].tolist(), skip_special_tokens=True)
                escaped_body = json.dumps(raw_slice, ensure_ascii=False)[1:-1]
                pos_in_out = cur.size(1) - 1
                span_injections[bi_t][pos_in_out] = escaped_body
                nxt[bi_t] = SPAN_DONE_ID
                nxt_done_e[bi_t, 0] = en_tok
                last_span_end[bi_t] = en_tok
                spans_triggered += 1

        cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        done_e = torch.cat([done_e, nxt_done_e], dim=1)
        fin = fin | (nxt == EOS_ID)
        if fin.all():
            break

    synchronize_device(dev)
    outs: list[str] = []
    for i in range(b):
        ids = cur[i, 1:].tolist()
        if EOS_ID in ids:
            ids = ids[: ids.index(EOS_ID)]
        if not span_injections[i]:
            outs.append(act_tok.decode(ids, skip_special_tokens=True))
        else:
            parts: list[str] = []
            seg: list[int] = []
            for idx_p, tid in enumerate(ids):
                if tid == SPAN_DONE_ID and idx_p in span_injections[i]:
                    if seg:
                        parts.append(act_tok.decode(seg, skip_special_tokens=True))
                        seg = []
                    parts.append(span_injections[i][idx_p])
                else:
                    seg.append(tid)
            if seg:
                parts.append(act_tok.decode(seg, skip_special_tokens=True))
            outs.append("".join(parts))

    return outs, {
        "decode_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "steps_run": steps_run,
        "spans_triggered": spans_triggered,
    }


class CartridgeRuntime:
    """High-level Multi-MCP Cartridge Engine for `Qwen4` (`Basalt` CUDA NVFP4 / `Strata` Mac MPS / `vLLM`)."""

    def __init__(self, sidecar: Any, tokenizer: Any, config: dict[str, Any], device: torch.device) -> None:
        self.sidecar = sidecar
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.mounted: list[MountedCartridge] = []
        self._by_name: dict[str, int] = {}

    @classmethod
    def from_pretrained(
        cls,
        bundle_or_repo: str | Path,
        device: str = "auto",
        mount_all_cartridges: bool = True,
    ) -> CartridgeRuntime:
        bdir = resolve_bundle_path(bundle_or_repo)
        dev = resolve_device(device)
        sidecar, tok, cfg = load_sidecar_safetensors(bdir, device=dev)
        rt = cls(sidecar=sidecar, tokenizer=tok, config=cfg, device=dev)
        cart_dir = bdir / "cartridges"
        if mount_all_cartridges and cart_dir.exists():
            rt.mount_directory(cart_dir)
        return rt

    def mount_cartridge(
        self,
        cartridge_path: str | Path,
        name: str | None = None,
        mcp_cmd: str | list[str] | None = None,
    ) -> MountedCartridge:
        cart, meta = load_cartridge_safetensors(cartridge_path, device=self.device)
        cname = name or str(meta.get("mcp_name") or Path(cartridge_path).stem)
        spec_text = str(meta.get("spec_text") or f"MCP `{cname}`")
        cmd_list = shlex.split(mcp_cmd) if isinstance(mcp_cmd, str) else (list(mcp_cmd) if mcp_cmd else None)
        mc = MountedCartridge(name=cname, cartridge=cart, spec_text=spec_text, manifest=meta, mcp_cmd=cmd_list)
        if cname in self._by_name:
            idx = self._by_name[cname]
            self.mounted[idx] = mc
        else:
            self._by_name[cname] = len(self.mounted)
            self.mounted.append(mc)
        return mc

    def mount_directory(self, cartridges_dir: str | Path) -> list[str]:
        cdir = Path(cartridges_dir)
        reg_p = cdir / "registry.json"
        order: list[Path] = []
        if reg_p.exists():
            reg = json.loads(reg_p.read_text(encoding="utf-8"))
            for item in reg.get("default_mount_order", []):
                p = cdir / f"{item}.safetensors"
                if p.exists():
                    order.append(p)
        for p in sorted(cdir.glob("*.safetensors")):
            if p not in order and not p.stem.endswith("_v2"):
                order.append(p)
        names: list[str] = []
        for p in order:
            mc = self.mount_cartridge(p)
            names.append(mc.name)
        return names

    def bind_mcp_command(self, name: str, mcp_cmd: str | list[str]) -> None:
        if name not in self._by_name:
            raise KeyError(f"Cartridge `{name}` is not mounted. Mounted: {list(self._by_name)}")
        self.mounted[self._by_name[name]].mcp_cmd = (
            shlex.split(mcp_cmd) if isinstance(mcp_cmd, str) else list(mcp_cmd)
        )

    def _prepare_batch(self, user_text: str, max_ctx: int = 6400, max_spec: int = 128) -> dict[str, torch.Tensor]:
        if not self.mounted:
            raise RuntimeError("No MCP cartridges mounted. Call `mount_cartridge(...)` first.")
        c_ids = self.tokenizer.encode(user_text, add_special_tokens=False)[:max_ctx]
        if not c_ids:
            c_ids = [EOS_ID]
        lc = len(c_ids)
        ctx_ids = torch.zeros((1, lc), dtype=torch.long, device=self.device)
        ctx_mask = torch.ones((1, lc), dtype=torch.bool, device=self.device)
        ctx_ids[0, :lc] = torch.tensor(c_ids, dtype=torch.long, device=self.device)

        k = len(self.mounted)
        spec_ids = torch.zeros((1, k, max_spec), dtype=torch.long, device=self.device)
        spec_pad = torch.ones((1, k, max_spec), dtype=torch.bool, device=self.device)
        for j, mc in enumerate(self.mounted):
            s_ids = self.tokenizer.encode(mc.spec_text, add_special_tokens=False)[:max_spec] or [EOS_ID]
            spec_ids[0, j, : len(s_ids)] = torch.tensor(s_ids, dtype=torch.long, device=self.device)
            spec_pad[0, j, : len(s_ids)] = False
        return {"ctx_ids": ctx_ids, "ctx_mask": ctx_mask, "spec_ids": spec_ids, "spec_pad": spec_pad}

    @torch.no_grad()
    def route_and_decode(
        self,
        user_text: str,
        force_mcp: str | None = None,
        max_new_tokens: int = 420,
    ) -> dict[str, Any]:
        """Route prompt across `NO_TOOL` + `K` mounted Cartridges and synthesize the JSON tool call if triggered."""
        b = self._prepare_batch(user_text)
        t0 = time.perf_counter()
        with device_autocast(self.device):
            ro = self.sidecar.route_and_emit_intent(
                b["ctx_ids"], b["ctx_mask"], b["spec_ids"], b["spec_pad"], h_ext=None
            )
        synchronize_device(self.device)
        route_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        logits = ro["ptr_logits"][0].float()
        pred_idx = int(logits.argmax(dim=-1).item())
        if force_mcp is not None:
            if force_mcp not in self._by_name:
                raise KeyError(f"Unknown forced cartridge `{force_mcp}`")
            pred_idx = self._by_name[force_mcp] + 1

        if pred_idx == 0:
            best_tool_logit = float(logits[1:].max().item()) if logits.numel() > 1 else -1e9
            return {
                "routed_to": "NO_TOOL",
                "tool_call": None,
                "raw_action": "",
                "route_ms": route_ms,
                "decode_ms": 0.0,
                "decode_steps": 0,
                "no_tool_margin_score": round(float(logits[0].item()) - best_tool_logit, 3),
            }

        mc = self.mounted[pred_idx - 1]
        raw_outs, dmeta = decode_hybrid_greedy_crossplatform(
            sidecar=self.sidecar,
            act_tok=self.tokenizer,
            h_tok_ctx=ro["h_tok_ctx"],
            ctx_ids=b["ctx_ids"],
            ctx_mask=b["ctx_mask"],
            z_intent=ro["z_intent"],
            cartridge=mc.cartridge,
            raw_ctx_texts=[user_text],
            max_new=max_new_tokens,
        )
        raw_str = raw_outs[0].strip()
        parsed_call: dict[str, Any] | None = None
        try:
            obj = json.loads(raw_str)
            if isinstance(obj, dict) and "tool" in obj and "arguments" in obj:
                parsed_call = obj
        except Exception:
            s_i, e_i = raw_str.find("{"), raw_str.rfind("}")
            if 0 <= s_i < e_i:
                try:
                    obj = json.loads(raw_str[s_i : e_i + 1])
                    if isinstance(obj, dict) and "tool" in obj:
                        parsed_call = obj
                except Exception:
                    parsed_call = None

        formal_cert: dict[str, Any] | None = None
        if mc.name == "dwa" and user_text.lstrip().startswith("<STYLE>"):
            cert_ok, cert_meta = verify_dwa_xml_certificate(user_text, parsed_call)
            if cert_ok:
                formal_cert = {"verified": True, "source": "neural_allspan", **cert_meta}
            else:
                det_call = compile_dwa_xml_deterministic(user_text)
                det_ok, det_meta = verify_dwa_xml_certificate(user_text, det_call)
                if det_call is not None and det_ok:
                    parsed_call = det_call
                    raw_str = json.dumps(det_call, ensure_ascii=False)
                    formal_cert = {
                        "verified": True,
                        "source": "deterministic_ast_fallback",
                        "neural_reject_reason": cert_meta.get("reason"),
                        **det_meta,
                    }
                else:
                    formal_cert = {"verified": False, **cert_meta}

        out_res: dict[str, Any] = {
            "routed_to": mc.name,
            "tool_call": parsed_call,
            "raw_action": raw_str,
            "route_ms": route_ms,
            "decode_ms": dmeta["decode_ms"],
            "decode_steps": dmeta["steps_run"],
            "spans_triggered": dmeta["spans_triggered"],
        }
        if formal_cert is not None:
            out_res["formal_certificate"] = formal_cert
        return out_res

    def act(
        self,
        prompt: str,
        execute_mcp: bool = True,
        llm_url: str | None = None,
        llm_model: str = "auto",
        force_mcp: str | None = None,
    ) -> dict[str, Any]:
        """End-to-end execution: route -> (2-stage Brain XML plan for `dwa` v2.4 when `--llm-url` is set) -> Cartridge -> live MCP."""
        effective_prompt = prompt
        brain_plan_meta: dict[str, Any] | None = None
        dwa_warning: str | None = None

        needs_dwa_plan = (
            "dwa" in self._by_name
            and not prompt.lstrip().startswith("<STYLE>")
            and (force_mcp == "dwa" or (force_mcp is None and _looks_like_dwa_slide_prompt(prompt)))
        )
        if needs_dwa_plan:
            if llm_url:
                plan_out = openai_compatible_chat(
                    [
                        {"role": "system", "content": SYS_PLAN_DWA_V2},
                        {"role": "user", "content": prompt},
                    ],
                    base_url=llm_url,
                    model=llm_model,
                    max_tokens=512,
                    temperature=0.0,
                    disable_thinking=True,
                )
                cleaned_plan = _clean_brain_plan_line(plan_out["content"], user_prompt=prompt)
                if cleaned_plan.startswith("<STYLE>"):
                    effective_prompt = cleaned_plan
                brain_plan_meta = {
                    "plan": cleaned_plan,
                    "model": plan_out.get("model"),
                    "prompt_tokens": plan_out.get("prompt_tokens"),
                    "completion_tokens": plan_out.get("completion_tokens"),
                    "latency_ms": plan_out.get("latency_ms"),
                }
            else:
                dwa_warning = (
                    "Cartridge `dwa` v2.4 expects a 1-line `<STYLE>...</STYLE>` XML plan "
                    "(pass `--llm-url` for automatic 2-stage Brain planning, or pass the XML plan directly)."
                )

        res = self.route_and_decode(effective_prompt, force_mcp=force_mcp)
        if brain_plan_meta is not None:
            res["brain_plan"] = brain_plan_meta
        if dwa_warning is not None:
            res["warning"] = dwa_warning

        if res["routed_to"] == "NO_TOOL":
            if llm_url:
                inv = ", ".join(m.name for m in self.mounted)
                sys_msg = f"You are a precise assistant. Mounted external motor cartridges: {inv}."
                chat_out = openai_compatible_chat(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                    base_url=llm_url,
                    model=llm_model,
                )
                res["brain_response"] = chat_out
            return res

        mc = self.mounted[self._by_name[res["routed_to"]]]
        if execute_mcp and mc.mcp_cmd and res["tool_call"] is not None:
            tname = str(res["tool_call"]["tool"])
            targs = dict(res["tool_call"].get("arguments") or {})
            with MCPStdioClient(mc.mcp_cmd, timeout=30.0) as client:
                mcp_res = client.call_tool(tname, targs)
            res["mcp_execution"] = {
                "is_error": mcp_res.is_error,
                "latency_ms": round(mcp_res.latency_ms, 2),
                "structured": mcp_res.structured,
                "text": mcp_res.text[:1000],
            }
        return res
