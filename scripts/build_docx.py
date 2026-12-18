#!/usr/bin/env python3
"""
Build a publication-ready, natively editable Microsoft Word manuscript (`final.docx`)
directly from `final.tex`, `results_macros.tex`, and `references.bib`.

All numeric results, citations, cross-references, and equation numbers are parsed
programmatically (zero hardcoded experimental numbers).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import zipfile
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

REPO_DIR = Path(__file__).resolve().parent.parent
TMP_DIR = Path("/tmp/orthoevo_docx_build")
TEX_PATH = REPO_DIR / "final.tex"
MACROS_PATH = REPO_DIR / "results_macros.tex"
BIB_PATH = REPO_DIR / "references.bib"
OUT_DOCX = REPO_DIR / "final.docx"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

COLOR_TEXT = RGBColor(0x11, 0x11, 0x11)
COLOR_ACCENT = RGBColor(0x1F, 0x3A, 0x6D)
COLOR_MUTED = RGBColor(0x55, 0x55, 0x55)

USABLE_WIDTH_CM = 17.0  # A4 21.0cm - 2.0cm left - 2.0cm right


# ---------------------------------------------------------------------------
# 1. Brace/Delimiter Utilities & LaTeX Metadata Builders
# ---------------------------------------------------------------------------

def strip_comments(tex: str) -> str:
    """Remove TeX comments (% not escaped by backslash) line by line."""
    out_lines: List[str] = []
    for line in tex.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "%":
                bs = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    cut = i
                    break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def find_matching_brace(s: str, open_idx: int) -> int:
    """Given s[open_idx] == '{', return index of matching '}'."""
    assert s[open_idx] == "{", f"Expected '{{' at {open_idx}, got {s[open_idx:open_idx+10]!r}"
    depth = 0
    i = open_idx
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' near: {s[open_idx:open_idx+80]!r}")


def extract_cmd_arg(s: str, cmd: str, start: int = 0) -> Optional[str]:
    """Extract first brace argument of \\cmd{...}."""
    m = re.search(rf"\\{re.escape(cmd)}\s*\{{", s[start:])
    if not m:
        return None
    brace_idx = start + m.end() - 1
    end_idx = find_matching_brace(s, brace_idx)
    return s[brace_idx + 1 : end_idx]


def parse_results_macros(path: Path) -> Dict[str, str]:
    macros: Dict[str, str] = {}
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(r"\newcommand{"):
            continue
        idx = line.find("{")
        name_end = find_matching_brace(line, idx)
        name = line[idx + 1 : name_end].lstrip("\\")
        val_start = line.find("{", name_end + 1)
        val_end = find_matching_brace(line, val_start)
        macros[name] = line[val_start + 1 : val_end]
    return macros


def expand_macros(text: str, macros: Dict[str, str], in_math: bool = False) -> str:
    if not macros:
        return text
    keys = sorted(macros.keys(), key=len, reverse=True)
    pattern = re.compile(r"\\(" + "|".join(re.escape(k) for k in keys) + r")(?:\{\})?(?![A-Za-z])")

    def repl(m: re.Match) -> str:
        val = macros[m.group(1)]
        if in_math:
            val = val.replace(r"\ensuremath{\pm}", r"\pm")
        else:
            val = val.replace(r"\ensuremath{\pm}", "±")
        return val

    out = pattern.sub(repl, text)
    if in_math:
        out = out.replace(r"\ensuremath{\pm}", r"\pm")
    else:
        out = out.replace(r"\ensuremath{\pm}", "±")
    return out


def build_aux_and_bbl() -> Tuple[Dict[str, int], Dict[str, str], List[Tuple[str, str]]]:
    """Run pdflatex + bibtex in TMP_DIR and extract citations, eq numbers, and bbl entries."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    for src in (TEX_PATH, MACROS_PATH, BIB_PATH):
        shutil.copy2(src, TMP_DIR / src.name)

    def run_cmd(cmd: List[str], label: str) -> None:
        res = subprocess.run(cmd, cwd=TMP_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"{label} failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")

    run_cmd(["pdflatex", "-interaction=nonstopmode", "final.tex"], "pdflatex pass 1")
    run_cmd(["bibtex", "final"], "bibtex")
    run_cmd(["pdflatex", "-interaction=nonstopmode", "final.tex"], "pdflatex pass 2")
    run_cmd(["pdflatex", "-interaction=nonstopmode", "final.tex"], "pdflatex pass 3")

    aux_txt = (TMP_DIR / "final.aux").read_text(encoding="utf-8")
    cite_map: Dict[str, int] = {}
    for m in re.finditer(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux_txt):
        cite_map[m.group(1)] = int(m.group(2))

    eq_map: Dict[str, str] = {}
    for m in re.finditer(r"\\newlabel\{(eq:[^}]+)\}\{\{([^}]+)\}", aux_txt):
        eq_map[m.group(1)] = m.group(2)

    bbl_txt = (TMP_DIR / "final.bbl").read_text(encoding="utf-8")
    bbl_body_m = re.search(r"\\begin\{thebibliography\}\{[^}]*\}(.*)\\end\{thebibliography\}", bbl_txt, re.S)
    if not bbl_body_m:
        raise RuntimeError("Could not parse \\begin{thebibliography} in final.bbl")
    bbl_body = bbl_body_m.group(1)

    bib_entries: List[Tuple[str, str]] = []
    parts = re.split(r"\\bibitem\{([^}]+)\}", bbl_body)
    for idx in range(1, len(parts), 2):
        key = parts[idx].strip()
        raw_entry = parts[idx + 1].strip()
        bib_entries.append((key, raw_entry))

    return cite_map, eq_map, bib_entries


def render_figures(eq_map: Dict[str, str]) -> Dict[str, Path]:
    """Compile the 3 TikZ/PGFPlots figures from final.tex via standalone + pdftoppm 400 DPI."""
    raw_tex = TEX_PATH.read_text(encoding="utf-8")

    def extract_env(label_name: str, env_name: str) -> str:
        pos = raw_tex.find(rf"\label{{{label_name}}}")
        assert pos != -1, f"Missing label {label_name}"
        b_start = raw_tex.rfind(rf"\begin{{{env_name}}}", 0, pos)
        b_end = raw_tex.find(rf"\end{{{env_name}}}", pos)
        assert b_start != -1 and b_end != -1
        return raw_tex[b_start : b_end + len(rf"\end{{{env_name}}}")]

    # Figure 1: Architecture TikZ diagram
    fig1_env = extract_env("fig:arch_overview", "figure*")
    t1_start = fig1_env.find(r"\begin{tikzpicture}")
    t1_end = fig1_env.rfind(r"\end{tikzpicture}") + len(r"\end{tikzpicture}")
    fig1_tikz = fig1_env[t1_start:t1_end]
    fig1_tex = "\n".join([
        r"\documentclass[border=6pt]{standalone}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{xcolor}",
        r"\usepackage{tikz}",
        r"\usetikzlibrary{arrows.meta,positioning,shapes.geometric,fit,calc}",
        r"\begin{document}",
        fig1_tikz,
        r"\end{document}",
    ])

    # Figure 2: Welch Verification plot
    fig2_env = extract_env("fig:welch_verification", "figure")
    t2_start = fig2_env.find(r"\begin{tikzpicture}")
    t2_end = fig2_env.rfind(r"\end{tikzpicture}") + len(r"\end{tikzpicture}")
    fig2_tikz = fig2_env[t2_start:t2_end]
    fig2_tikz = fig2_tikz.replace(r"width=0.95\columnwidth,", r"width=10.5cm,")
    fig2_tikz = fig2_tikz.replace(r"height=4.8cm,", r"height=5.6cm,")
    fig2_tikz = fig2_tikz.replace(r"\eqref{eq:welch_bound}", f"({eq_map['eq:welch_bound']})")
    fig2_tex = "\n".join([
        r"\documentclass[border=4pt]{standalone}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{xcolor}",
        r"\usepackage{tikz}",
        r"\usepackage{pgfplots}",
        r"\pgfplotsset{compat=1.18}",
        r"\input{results_macros.tex}",
        r"\begin{document}",
        fig2_tikz,
        r"\end{document}",
    ])

    # Figure 3: Two-panel Evolution & Lambda sensitivity plot
    fig3_env = extract_env("fig:evo_and_lambda", "figure*")
    m1_start = fig3_env.find(r"\begin{minipage}")
    m2_end = fig3_env.rfind(r"\end{minipage}") + len(r"\end{minipage}")
    fig3_body = fig3_env[m1_start:m2_end]
    fig3_body = fig3_body.replace(r"\begin{minipage}[t]{0.48\textwidth}", r"\begin{minipage}[t]{8.4cm}")
    fig3_body = fig3_body.replace(r"\hfill", r"\hspace{0.4cm}")
    fig3_body = fig3_body.replace(r"width=0.86\textwidth,", r"width=0.90\textwidth,")
    fig3_body = fig3_body.replace(r"at={(0.02,0.97)}, anchor=north west, font=\scriptsize,", r"at={(0.02,0.98)}, anchor=north west, font=\tiny,")
    fig3_body = fig3_body.replace(r"at={(0.98,0.97)}, anchor=north east, font=\scriptsize,", r"at={(0.98,0.98)}, anchor=north east, font=\tiny,")
    fig3_body = fig3_body.replace(r"Theorem~\ref{thm:ema}", "Theorem~3")
    fig3_tex = "\n".join([
        r"\documentclass[border=4pt]{standalone}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{xcolor}",
        r"\usepackage{tikz}",
        r"\usepackage{pgfplots}",
        r"\pgfplotsset{compat=1.18}",
        r"\input{results_macros.tex}",
        r"\begin{document}",
        fig3_body,
        r"\end{document}",
    ])

    outputs: Dict[str, Path] = {}
    for stem, content in [("fig1_arch", fig1_tex), ("fig2_welch", fig2_tex), ("fig3_evo_lambda", fig3_tex)]:
        tex_f = TMP_DIR / f"{stem}.tex"
        tex_f.write_text(content + "\n", encoding="utf-8")
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", tex_f.name],
            cwd=TMP_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {stem}:\n{res.stdout}\n{res.stderr}")
        png_prefix = TMP_DIR / stem
        subprocess.run(
            ["pdftoppm", "-png", "-r", "400", "-singlefile", f"{stem}.pdf", str(png_prefix)],
            cwd=TMP_DIR,
            check=True,
            capture_output=True,
        )
        outputs[stem] = TMP_DIR / f"{stem}.png"
        assert outputs[stem].exists(), f"Missing rendered PNG {outputs[stem]}"
    return outputs


# ---------------------------------------------------------------------------
# 2. Cross-Reference, Citation, Text, and Math Normalization
# ---------------------------------------------------------------------------

SECTION_REFS = {
    "sec:intro": "1",
    "sec:related": "2",
    "sec:method": "3",
    "sec:arch_overview": "3.1",
    "sec:routing": "3.2",
    "sec:ortho_penalty": "3.3",
    "sec:two_stage": "3.4",
    "sec:theory": "3.5",
    "sec:experiments": "4",
    "sec:controlled_exp": "4.1",
    "sec:mllm_protocol": "4.2",
    "sec:limitations": "5",
    "sec:conclusion": "6",
}

THEOREM_REFS = {
    "thm:welch": "1",
    "thm:isolation_rank": "2",
    "thm:ema": "3",
}

FIG_REFS = {
    "fig:arch_overview": "1",
    "fig:welch_verification": "2",
    "fig:evo_and_lambda": "3",
}

TABLE_REFS = {
    "tab:method_comparison": "1",
    "tab:controlled_routers": "2",
    "tab:mllm_main": "3",
    "tab:mllm_ablation": "4",
    "tab:complexity_profile": "5",
}

ALG_REFS = {
    "alg:orthoevo": "1",
}


def format_ieee_citations(keys_str: str, cite_map: Dict[str, int]) -> str:
    nums = sorted(cite_map[k.strip()] for k in keys_str.split(",") if k.strip())
    if not nums:
        raise ValueError(f"Empty/unknown cite keys: {keys_str!r}")
    ranges: List[Tuple[int, int]] = []
    start = end = nums[0]
    for n in nums[1:]:
        if n == end + 1:
            end = n
        else:
            ranges.append((start, end))
            start = end = n
    ranges.append((start, end))

    parts: List[str] = []
    for a, b in ranges:
        if b - a >= 2:
            parts.append(f"[{a}]\u2013[{b}]")
        elif b == a + 1:
            parts.append(f"[{a}], [{b}]")
        else:
            parts.append(f"[{a}]")
    return ", ".join(parts)


def resolve_refs_and_cites(text: str, cite_map: Dict[str, int], eq_map: Dict[str, str]) -> str:
    all_refs: Dict[str, str] = {}
    all_refs.update(SECTION_REFS)
    all_refs.update(THEOREM_REFS)
    all_refs.update(FIG_REFS)
    all_refs.update(TABLE_REFS)
    all_refs.update(ALG_REFS)

    # Convert Fig.~\ref{...}, Table~\ref{...}, Section~\ref{...} etc. (case-insensitive Fig. -> Figure optional, keep Fig. or Figure matching IEEE)
    def repl_eqref(m: re.Match) -> str:
        k = m.group(1).strip()
        if k not in eq_map:
            raise KeyError(f"Unknown eqref: {k}")
        return f"({eq_map[k]})"

    def repl_ref(m: re.Match) -> str:
        k = m.group(1).strip()
        if k in all_refs:
            return all_refs[k]
        if k in eq_map:
            return eq_map[k]
        raise KeyError(f"Unknown ref: {k}")

    def repl_cite(m: re.Match) -> str:
        return format_ieee_citations(m.group(1), cite_map)

    out = re.sub(r"\\eqref\{([^}]+)\}", repl_eqref, text)
    out = re.sub(r"\\ref\{([^}]+)\}", repl_ref, out)
    out = re.sub(r"\\cite\{([^}]+)\}", repl_cite, out)
    return out


def normalize_math_expr(expr: str, macros: Dict[str, str], cite_map: Dict[str, int], eq_map: Dict[str, str], is_display: bool = False) -> str:
    """Normalize LaTeX math for Pandoc -> OMML -> Word/LibreOffice clean rendering."""
    s = expand_macros(expr.strip(), macros, in_math=True)
    s = resolve_refs_and_cites(s, cite_map, eq_map)
    s = re.sub(r"\\label\{[^}]+\}", "", s)

    # Strip align markers & \nonumber; single-line equations where clean
    s = s.replace(r"\nonumber", "")
    s = re.sub(r"\\begin\{align\*?\}", "", s)
    s = re.sub(r"\\end\{align\*?\}", "", s)

    # Remove fine negative space commands Pandoc turns into zero-width chars
    s = s.replace(r"\!", "")
    s = re.sub(r"\\\[[0-9]+pt\]", "", s)

    # Replace \bar{...} with \overline{...} for horizontal bar in Word/LO
    s = re.sub(r"\\bar\{\\mathcal\{([A-Za-z])\}\}", r"\\overline{\\mathcal{\1}}", s)
    # Handle plain \bar{x} if any
    s = re.sub(r"\\bar\{([A-Za-z])\}", r"\\overline{\1}", s)

    # Upright Roman operators using \text{...} so LibreOffice & Word both keep them non-italic
    s = re.sub(r"\\limsup(?![A-Za-z])", r"\\text{lim\\ sup}", s)
    for op in ("Tr", "erank", "diag", "rank"):
        s = re.sub(rf"\\{op}(?![A-Za-z])", rf"\\text{{{op}}}", s)

    # Convert \mathrm{...} to \text{...} so multi-char Roman subscripts/units render cleanly upright
    def repl_mathrm(m: re.Match) -> str:
        inner = m.group(1)
        return rf"\text{{{inner}}}"
    s = re.sub(r"\\mathrm\{([^{}]+)\}", repl_mathrm, s)

    # En-dash range marker inside math (\text{--} -> \text{–})
    s = s.replace(r"\text{--}", "\\text{\u2013}")

    # Unary relation/sign inside subscripts (e.g. \mathcal{M}_+, x_{<t}) -> normal text run
    s = re.sub(r"_(?:\{\+\}|\+)", r"_{\\text{+}}", s)
    s = re.sub(r"_\{<([^{}]+)\}", r"_{\\text{<}\1}", s)

    s = s.replace(r"\dfrac", r"\frac")

    # Underbrace caption text: avoid literal parentheses inside \text{...} which LibreOffice escapes as \( \)
    s = s.replace(r"\mathcal{E}_V\text{ (Vision)}", r"\mathcal{E}_V\,(\text{Vision})")
    s = s.replace(r"\mathcal{E}_T\text{ (Text)}", r"\mathcal{E}_T\,(\text{Text})")

    # Strip \big( / \big) so standard auto-sized or plain parens render without odd sizing
    s = s.replace(r"\big(", "(").replace(r"\big)", ")")
    s = s.replace(r"\bigl(", "(").replace(r"\bigr)", ")")

    # Spacing normalization
    s = s.replace(r"\qquad", r"\ \ \ \ ").replace(r"\quad", r"\ \ ")
    s = s.replace(r"\;", r"\ ").replace(r"\:", r"\ ")
    s = s.replace(r"\,", r"\ ")

    # Convert standalone vertical bars |...| and \mid to upright \text{|}, and \| to upright double norm bar ‖
    s = s.replace(r"\|", "@@DNORM@@")
    s = s.replace(r"\mid", "@@MID@@")
    s = s.replace("|", r"\text{|}")
    s = s.replace("@@MID@@", r"\text{|}")
    s = s.replace("@@DNORM@@", "\\text{\u2016}")

    # For single-line flattening of multi-line align equations (Eqs 7, 16, 17, 20)
    if is_display and r"\begin{cases}" not in s:
        s = s.replace("&", " ").replace(r"\\", " ")

    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_wide_display_eq(norm: str) -> List[str]:
    """Split overly wide display equations onto two balanced lines so nothing clips."""
    marker = r" = 1 - \sqrt"
    if len(norm) > 150 and marker in norm:
        lhs, rhs = norm.split(marker, 1)
        return [lhs.strip(), r"\text{=} 1 - \sqrt" + rhs.strip()]
    return [norm]



# ---------------------------------------------------------------------------
# 3. Paragraph Run Tokenizer (Prose, Formatting, Inline Math)
# ---------------------------------------------------------------------------

@dataclass
class RunToken:
    kind: str  # "text" | "math"
    content: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    superscript: bool = False


def clean_prose_text(s: str, is_code: bool = False) -> str:
    if is_code:
        return (
            s.replace(r"\_", "_")
            .replace(r"\%", "%")
            .replace(r"\&", "&")
            .replace("~", " ")
        )
    s = s.replace(r"R\'enyi", "R\u00e9nyi")
    s = s.replace(r"``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace("{,}", ",")
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&").replace(r"\$", "$")
    s = s.replace(r"\,", "\u2009").replace("~", "\u00a0")
    s = s.replace(r"\/", "")
    # Sentence/abbreviation ties like vs.\ and etc.\ -> vs.
    s = re.sub(r"\\(?=\s)", "", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n+", " ", s)
    s = re.sub(r" {2,}", " ", s)
    return s


def preprocess_latex_prose(s: str, macros: Dict[str, str], cite_map: Dict[str, int], eq_map: Dict[str, str]) -> str:
    s = strip_comments(s)
    s = expand_macros(s, macros, in_math=False)
    s = resolve_refs_and_cites(s, cite_map, eq_map)
    s = s.replace(r"\noindent", "")
    # \IEEEPARstart{M}{ultimodal} -> Multimodal
    s = re.sub(r"\\IEEEPARstart\{([^}]*)\}\{([^}]*)\}", r"\1\2", s)
    # \texorpdfstring{a}{b} -> a
    while r"\texorpdfstring{" in s:
        idx = s.find(r"\texorpdfstring{")
        a_start = idx + len(r"\texorpdfstring")
        a_end = find_matching_brace(s, a_start)
        b_start = a_end + 1
        while b_start < len(s) and s[b_start].isspace():
            b_start += 1
        b_end = find_matching_brace(s, b_start)
        s = s[:idx] + s[a_start + 1 : a_end] + s[b_end + 1 :]
    # $^\dagger$ -> \textsuperscript{†}
    s = s.replace(r"$^\dagger$", r"\textsuperscript{†}")
    return s


def tokenize_inline(
    s: str,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    bold: bool = False,
    italic: bool = False,
    code: bool = False,
    superscript: bool = False,
) -> List[RunToken]:
    tokens: List[RunToken] = []
    i = 0
    buf: List[str] = []

    def flush_buf() -> None:
        if buf:
            txt = clean_prose_text("".join(buf), is_code=code)
            if txt:
                tokens.append(RunToken("text", txt, bold=bold, italic=italic, code=code, superscript=superscript))
            buf.clear()

    n = len(s)
    while i < n:
        ch = s[i]
        # Inline math $...$
        if ch == "$" and not code:
            flush_buf()
            j = i + 1
            while j < n:
                if s[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if s[j] == "$":
                    break
                j += 1
            if j >= n:
                raise ValueError(f"Unclosed '$' near: {s[i:i+60]!r}")
            raw_math = s[i + 1 : j]
            # Special case: $\,$, or superscript etc.
            norm_m = normalize_math_expr(raw_math, macros, cite_map, eq_map, is_display=False)
            tokens.append(RunToken("math", norm_m, bold=bold, italic=italic))
            i = j + 1
            continue

        # Commands
        if ch == "\\":
            # Escaped punctuation symbols (\%, \_, \&, \$, \,)
            if i + 1 < n and s[i + 1] in "%_&$\\, ":
                buf.append(s[i : i + 2])
                i += 2
                continue
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if m:
                cmd = m.group(1)
                after = i + len(m.group(0))
                if cmd in ("textbf", "emph", "textit", "texttt", "textsuperscript", "text", "textrm"):
                    while after < n and s[after].isspace():
                        after += 1
                    if after < n and s[after] == "{":
                        flush_buf()
                        end_b = find_matching_brace(s, after)
                        inner = s[after + 1 : end_b]
                        tokens.extend(
                            tokenize_inline(
                                inner,
                                macros,
                                cite_map,
                                eq_map,
                                bold=bold or (cmd == "textbf"),
                                italic=italic or (cmd in ("emph", "textit")),
                                code=code or (cmd == "texttt"),
                                superscript=superscript or (cmd == "textsuperscript"),
                            )
                        )
                        i = end_b + 1
                        continue
                if cmd == "url":
                    while after < n and s[after].isspace():
                        after += 1
                    if after < n and s[after] == "{":
                        flush_buf()
                        end_b = find_matching_brace(s, after)
                        inner = s[after + 1 : end_b]
                        tokens.append(RunToken("text", inner, code=True))
                        i = end_b + 1
                        continue
                if cmd == "R" or cmd == "r":
                    pass
                # Unknown/other text macro like \' -> let clean_prose_text handle R\'enyi
                buf.append(s[i : i + 2] if i + 1 < n else ch)
                i += 2 if i + 1 < n else 1
                continue

        # Grouping braces {} in prose
        if ch in "{}" and not code:
            # Keep if escaped previously; bare braces in prose are just grouping (note {,} already stays if unsplit, handle {,} explicitly)
            if ch == "{" and s[i : i + 3] == "{,}":
                buf.append(",")
                i += 3
                continue
            i += 1
            continue

        buf.append(ch)
        i += 1

    flush_buf()
    return tokens


# ---------------------------------------------------------------------------
# 4. Batch Pandoc OMML Converter + Word/LibreOffice Fixups
# ---------------------------------------------------------------------------

def batch_convert_math_to_omml(math_exprs: Sequence[Tuple[str, bool]]) -> Dict[Tuple[str, bool], etree._Element]:
    """
    Convert unique (normalized_math_str, is_display) pairs to native Word OMML
    elements via a single Pandoc invocation.
    Returns mapping (expr, is_display) -> <m:oMath> element.
    """
    unique_items = list(dict.fromkeys(math_exprs))
    md_lines: List[str] = []
    for idx, (expr, is_disp) in enumerate(unique_items):
        md_lines.append(f"MSTART{idx}MEND")
        md_lines.append("")
        if is_disp:
            md_lines.append(f"$${expr}$$")
        else:
            md_lines.append(f"Inline ${expr}$ end.")
        md_lines.append("")

    md_path = TMP_DIR / "math_batch.md"
    docx_path = TMP_DIR / "math_batch.docx"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    subprocess.run(
        ["pandoc", str(md_path), "-f", "markdown+tex_math_dollars", "-t", "docx", "-o", str(docx_path)],
        check=True,
        capture_output=True,
    )

    with zipfile.ZipFile(docx_path, "r") as z:
        doc_xml = etree.fromstring(z.read("word/document.xml"))

    def qn_tag(ns: str, tag: str) -> str:
        return f"{{{ns}}}{tag}"

    def _ensure_nor(m_r: etree._Element) -> None:
        rpr = m_r.find(qn_tag(M_NS, "rPr"))
        if rpr is None:
            rpr = etree.Element(qn_tag(M_NS, "rPr"))
            m_r.insert(0, rpr)
        if rpr.find(qn_tag(M_NS, "nor")) is None:
            rpr.insert(0, etree.Element(qn_tag(M_NS, "nor")))

    # Post-process underbrace nested <m:limLow> containing U+23DF into OOXML <m:groupChr>
    for limlow in list(doc_xml.findall(f".//{qn_tag(M_NS, 'limLow')}")):
        lim = limlow.find(qn_tag(M_NS, "lim"))
        if lim is not None and "".join(lim.itertext()).strip() == "\u23df":
            parent = limlow.getparent()
            p_idx = list(parent).index(limlow)
            e = limlow.find(qn_tag(M_NS, "e"))
            gchr = etree.Element(qn_tag(M_NS, "groupChr"))
            gpr = etree.SubElement(gchr, qn_tag(M_NS, "groupChrPr"))
            etree.SubElement(gpr, qn_tag(M_NS, "chr")).set(qn_tag(M_NS, "val"), "\u23df")
            etree.SubElement(gpr, qn_tag(M_NS, "pos")).set(qn_tag(M_NS, "val"), "bot")
            etree.SubElement(gpr, qn_tag(M_NS, "vertJc")).set(qn_tag(M_NS, "val"), "top")
            newe = etree.SubElement(gchr, qn_tag(M_NS, "e"))
            if e is not None:
                for ch in list(e):
                    newe.append(ch)
            parent.remove(limlow)
            parent.insert(p_idx, gchr)

    unary_containers = {qn_tag(M_NS, t) for t in ("oMath", "sub", "sup", "e", "den", "num")}
    unary_ops = {">", "<", "/", "+", "="}
    std_ops = {"min", "max", "log", "ln", "exp", "cos", "sin", "lim", "det", "dim", "sup", "inf", "limsup"}

    # Walk all <m:oMath> runs to eliminate StarMath unary errors and keep standard operators upright
    for omath_el in doc_xml.findall(f".//{qn_tag(M_NS, 'oMath')}"):
        for m_r in omath_el.findall(f".//{qn_tag(M_NS, 'r')}"):
            t_el = m_r.find(qn_tag(M_NS, "t"))
            if t_el is None or t_el.text is None:
                continue
            txt = t_el.text.strip()
            if txt in std_ops:
                _ensure_nor(m_r)
                continue
            if txt in unary_ops:
                parent = m_r.getparent()
                if parent is not None and parent.tag in unary_containers:
                    non_pr = [ch for ch in parent if not ch.tag.endswith("Pr")]
                    if non_pr and non_pr[0] is m_r:
                        _ensure_nor(m_r)

    # Extract each marker -> next paragraph's <m:oMath>
    body = doc_xml.find(qn_tag(W_NS, "body"))
    paras = body.findall(qn_tag(W_NS, "p"))

    omath_map: Dict[Tuple[str, bool], etree._Element] = {}
    marker_re = re.compile(r"^MSTART(\d+)MEND$")
    p_i = 0
    while p_i < len(paras):
        txt = "".join(paras[p_i].itertext()).strip()
        mm = marker_re.match(txt)
        if mm:
            item_idx = int(mm.group(1))
            key = unique_items[item_idx]
            assert p_i + 1 < len(paras), f"Missing math para after marker {item_idx}"
            next_p = paras[p_i + 1]
            omaths = next_p.findall(f".//{qn_tag(M_NS, 'oMath')}")
            assert len(omaths) == 1, f"Expected 1 oMath for {key}, got {len(omaths)} in {etree.tostring(next_p, encoding='unicode')}"
            om = deepcopy(omaths[0])
            # Set nice math font on math runs if needed; pandoc default Cambria Math is fine in Word and STIX in LO
            omath_map[key] = om
            p_i += 2
        else:
            p_i += 1

    assert len(omath_map) == len(unique_items), f"Converted {len(omath_map)} / {len(unique_items)} math items"
    return omath_map


# ---------------------------------------------------------------------------
# 5. Structural Document Parser (Blocks from final.tex)
# ---------------------------------------------------------------------------

@dataclass
class SectionBlock:
    level: int  # 1, 2, 3
    number: str
    title: str

@dataclass
class ParagraphBlock:
    text: str
    first_indent: bool = False

@dataclass
class EquationBlock:
    number: int
    math_expr: str  # normalized TeX

@dataclass
class ListBlock:
    ordered: bool
    items: List[str]

@dataclass
class TheoremBlock:
    kind: str  # "Theorem" | "Remark"
    number: int
    title: Optional[str]
    inner_tex: str

@dataclass
class ProofBlock:
    inner_tex: str

@dataclass
class FigureBlock:
    number: int
    img_key: str
    width_cm: float
    caption: str

@dataclass
class TableBlock:
    number: int
    label: str
    caption: str
    raw_tex: str

@dataclass
class AlgorithmBlock:
    number: int
    caption: str
    raw_tex: str


def split_top_level_stream(tex_body: str, cite_map: Dict[str, int], eq_map: Dict[str, str], macros: Dict[str, str]) -> List[object]:
    """
    Scan tex_body between \\maketitle and \\bibliographystyle into top-level blocks,
    tracking section/theorem/remark numbers sequentially.
    """
    blocks: List[object] = []
    sec_num = 0
    sub_num = 0
    subsub_num = 0
    thm_num = 0
    rem_num = 0
    eq_counter = 0

    fig_meta = {
        "fig:arch_overview": (1, "fig1_arch", 16.5),
        "fig:welch_verification": (2, "fig2_welch", 11.2),
        "fig:evo_and_lambda": (3, "fig3_evo_lambda", 16.8),
    }
    tab_meta = {
        "tab:method_comparison": 1,
        "tab:controlled_routers": 2,
        "tab:mllm_main": 3,
        "tab:mllm_ablation": 4,
        "tab:complexity_profile": 5,
    }

    def find_env_end(src: str, env_name: str, search_from: int) -> Tuple[int, int]:
        """Return (end_tag_start, after_end_tag) handling nested same-named envs."""
        open_pat = re.compile(rf"\\begin\{{{re.escape(env_name)}\}}")
        close_pat = re.compile(rf"\\end\{{{re.escape(env_name)}\}}")
        depth = 1
        pos = search_from
        while pos < len(src):
            m_open = open_pat.search(src, pos)
            m_close = close_pat.search(src, pos)
            if not m_close:
                raise ValueError(f"Unclosed \\begin{{{env_name}}}")
            if m_open and m_open.start() < m_close.start():
                depth += 1
                pos = m_open.end()
            else:
                depth -= 1
                if depth == 0:
                    return m_close.start(), m_close.end()
                pos = m_close.end()
        raise ValueError(f"Unclosed \\begin{{{env_name}}}")

    env_start_re = re.compile(
        r"\\begin\{(abstract|IEEEkeywords|enumerate|itemize|equation|align|theorem|remark|proof|figure\*?|table\*?|algorithm)\}|"
        r"\\(section|subsection|subsubsection)\{|"
        r"\\bibliographystyle\{"
    )

    def emit_prose_chunks(chunk: str) -> None:
        raw = chunk
        raw = re.sub(r"\\IEEEtriggeratref\{[^}]*\}", "", raw)
        raw = re.sub(r"\\IEEEtriggercmd\{[^}]*\}", "", raw)
        raw = re.sub(r"\\(?:clearpage|newpage|smallskip|medskip|bigskip)\b", "", raw)
        raw = raw.strip()
        if not raw:
            return
        for para in re.split(r"\n\s*\n", raw):
            p_str = re.sub(r"\s+", " ", para.strip())
            if p_str:
                blocks.append(ParagraphBlock(p_str))

    i = 0
    n = len(tex_body)
    while i < n:
        m = env_start_re.search(tex_body, i)
        if not m:
            emit_prose_chunks(tex_body[i:])
            break

        # Prose before next block
        if m.start() > i:
            emit_prose_chunks(tex_body[i : m.start()])

        if m.group(0).startswith(r"\bibliographystyle"):
            break

        if m.group(2):  # section / subsection / subsubsection
            kind = m.group(2)
            brace_open = m.end() - 1
            brace_close = find_matching_brace(tex_body, brace_open)
            title = tex_body[brace_open + 1 : brace_close]
            pos = brace_close + 1
            # Consume optional \label{...} right after heading
            lm = re.match(r"\s*\\label\{[^}]+\}", tex_body[pos:])
            if lm:
                pos += lm.end()
            if kind == "section":
                sec_num += 1
                sub_num = 0
                subsub_num = 0
                blocks.append(SectionBlock(1, str(sec_num), title))
            elif kind == "subsection":
                sub_num += 1
                subsub_num = 0
                blocks.append(SectionBlock(2, f"{sec_num}.{sub_num}", title))
            else:
                subsub_num += 1
                blocks.append(SectionBlock(3, f"{sec_num}.{sub_num}.{subsub_num}", title))
            i = pos
            continue

        env = m.group(1)
        body_start = m.end()
        body_end, after_end = find_env_end(tex_body, env, body_start)
        inner = tex_body[body_start:body_end]
        i = after_end

        if env in ("abstract", "IEEEkeywords"):
            blocks.append((env, inner.strip()))
        elif env in ("equation", "align"):
            eq_counter += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            if lbl_m:
                assert eq_map[lbl_m.group(1)] == str(eq_counter), (
                    f"Equation counter mismatch for {lbl_m.group(1)}: {eq_counter} vs {eq_map[lbl_m.group(1)]}"
                )
            blocks.append(EquationBlock(eq_counter, inner))
        elif env in ("enumerate", "itemize"):
            items = split_list_items(inner)
            blocks.append(ListBlock(ordered=(env == "enumerate"), items=items))
        elif env == "theorem":
            thm_num += 1
            opt_title = None
            rest = inner.lstrip()
            if rest.startswith("["):
                r_br = rest.find("]")
                opt_title = rest[1:r_br]
                rest = rest[r_br + 1 :].lstrip()
            rest = re.sub(r"^\\label\{[^}]+\}\s*", "", rest)
            blocks.append(TheoremBlock("Theorem", thm_num, opt_title, rest))
        elif env == "remark":
            rem_num += 1
            blocks.append(TheoremBlock("Remark", rem_num, None, inner.strip()))
        elif env == "proof":
            blocks.append(ProofBlock(inner.strip()))
        elif env in ("figure", "figure*"):
            cap = extract_cmd_arg(inner, "caption") or ""
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            lbl = lbl_m.group(1)
            fnum, fkey, wcm = fig_meta[lbl]
            blocks.append(FigureBlock(fnum, fkey, wcm, cap))
        elif env in ("table", "table*"):
            cap = extract_cmd_arg(inner, "caption") or ""
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            lbl = lbl_m.group(1)
            tnum = tab_meta[lbl]
            blocks.append(TableBlock(tnum, lbl, cap, inner))
        elif env == "algorithm":
            cap = extract_cmd_arg(inner, "caption") or ""
            blocks.append(AlgorithmBlock(1, cap, inner))

    # Fix equation numbers inside embedded inner blocks (theorems, proofs, lists) sequentially!
    final_blocks: List[object] = []
    # Note: top-level scan above didn't increment eq_counter for equations inside theorems/proofs/lists!
    # Re-number equations sequentially in exact document order:
    seq_eq = 0
    for b in blocks:
        if isinstance(b, EquationBlock):
            seq_eq += 1
            b.number = seq_eq
            final_blocks.append(b)
        elif isinstance(b, ListBlock):
            sub_items = []
            for it in b.items:
                parsed_it, seq_eq = split_embedded_equations(it, seq_eq, eq_map)
                sub_items.append(parsed_it)
            b._parsed_items = sub_items  # type: ignore[attr-defined]
            final_blocks.append(b)
        elif isinstance(b, (TheoremBlock, ProofBlock)):
            parsed_subs, seq_eq = parse_compound_inner(b.inner_tex, seq_eq, eq_map)
            b._parsed_blocks = parsed_subs  # type: ignore[attr-defined]
            final_blocks.append(b)
        else:
            final_blocks.append(b)

    assert seq_eq == 20, f"Expected 20 equations matching final.aux, found {seq_eq}"
    return final_blocks


def split_list_items(env_inner: str) -> List[str]:
    """Split a top-level enumerate/itemize body by \\item (ignoring nested \\item if any)."""
    items: List[str] = []
    depth = 0
    item_positions: List[int] = []
    i = 0
    while i < len(env_inner):
        if env_inner.startswith(r"\begin{enumerate}", i) or env_inner.startswith(r"\begin{itemize}", i):
            depth += 1
        elif env_inner.startswith(r"\end{enumerate}", i) or env_inner.startswith(r"\end{itemize}", i):
            depth -= 1
        elif depth == 0 and env_inner.startswith(r"\item", i) and (
            i + 5 == len(env_inner) or not env_inner[i + 5].isalpha()
        ):
            item_positions.append(i)
        i += 1
    for idx, pos in enumerate(item_positions):
        start = pos + 5
        end = item_positions[idx + 1] if idx + 1 < len(item_positions) else len(env_inner)
        items.append(env_inner[start:end].strip())
    return items


def split_embedded_equations(text: str, seq_eq: int, eq_map: Dict[str, str]) -> Tuple[List[object], int]:
    """Split a list item or inner block string around \\begin{equation/align} environments."""
    out: List[object] = []
    pat = re.compile(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", re.S)
    pos = 0
    for m in pat.finditer(text):
        pre = text[pos : m.start()].strip()
        if pre:
            out.append(ParagraphBlock(re.sub(r"\s+", " ", pre)))
        seq_eq += 1
        eq_inner = m.group(2)
        lbl_m = re.search(r"\\label\{([^}]+)\}", eq_inner)
        if lbl_m:
            assert eq_map[lbl_m.group(1)] == str(seq_eq), f"Mismatch {lbl_m.group(1)}: {seq_eq} vs {eq_map[lbl_m.group(1)]}"
        out.append(EquationBlock(seq_eq, eq_inner))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        out.append(ParagraphBlock(re.sub(r"\s+", " ", tail)))
    return out, seq_eq


def parse_compound_inner(inner_tex: str, seq_eq: int, eq_map: Dict[str, str]) -> Tuple[List[object], int]:
    """Parse Theorem / Proof / Remark interior containing prose, enumerate, equation, align."""
    out: List[object] = []
    pat = re.compile(r"\\begin\{(enumerate|itemize|equation|align)\}(.*?)\\end\{\1\}", re.S)
    pos = 0
    for m in pat.finditer(inner_tex):
        pre = inner_tex[pos : m.start()].strip()
        if pre:
            for para in re.split(r"\n\s*\n", pre):
                p_str = re.sub(r"\s+", " ", para.strip())
                if p_str:
                    out.append(ParagraphBlock(p_str))
        env = m.group(1)
        body = m.group(2)
        if env in ("equation", "align"):
            seq_eq += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", body)
            if lbl_m:
                assert eq_map[lbl_m.group(1)] == str(seq_eq), f"Mismatch {lbl_m.group(1)}: {seq_eq} vs {eq_map[lbl_m.group(1)]}"
            out.append(EquationBlock(seq_eq, body))
        else:
            raw_items = split_list_items(body)
            lb = ListBlock(ordered=(env == "enumerate"), items=raw_items)
            parsed_its = []
            for it in raw_items:
                pit, seq_eq = split_embedded_equations(it, seq_eq, eq_map)
                parsed_its.append(pit)
            lb._parsed_items = parsed_its  # type: ignore[attr-defined]
            out.append(lb)
        pos = m.end()
    tail = inner_tex[pos:].strip()
    if tail:
        for para in re.split(r"\n\s*\n", tail):
            p_str = re.sub(r"\s+", " ", para.strip())
            if p_str:
                out.append(ParagraphBlock(p_str))
    return out, seq_eq


# ---------------------------------------------------------------------------
# 6. Pre-Collect All Math Expressions (for 1-shot Batch Pandoc Conversion)
# ---------------------------------------------------------------------------

def parse_tabular_rows(raw_table_tex: str) -> Tuple[List[str], List[List[str]], List[int]]:
    """
    Parse \\begin{tabular}{...} ... \\end{tabular} into:
      headers: List[str]
      rows: List[List[str]]
      midrules_after: List[int] (0-based data row index BEFORE a \\midrule)
    Handles \\multirow{N}{*}{...} cleanly as a special marker "__MULTIROW__" on subsequent rows.
    """
    tab_m = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*)\\end\{tabular\}", raw_table_tex, re.S)
    assert tab_m, "Missing tabular"
    body = strip_comments(tab_m.group(1))
    # Split rows by \\
    raw_lines = [r.strip() for r in re.split(r"\\\\\s*", body)]
    headers: List[str] = []
    data_rows: List[List[str]] = []
    midrule_before_rows: List[int] = []

    in_header = False
    after_header = False
    for r in raw_lines:
        if not r or r == r"\bottomrule":
            continue
        if r.startswith(r"\toprule"):
            in_header = True
            r = r[len(r"\toprule"):].strip()
        if not r:
            continue
        has_midrule = False
        while r.startswith(r"\midrule"):
            has_midrule = True
            r = r[len(r"\midrule"):].strip()
        if not r:
            continue
        if has_midrule and after_header:
            midrule_before_rows.append(len(data_rows))
        cells = split_ampersand_cells(r)
        if not headers and in_header:
            headers = cells
            in_header = False
            after_header = True
        else:
            data_rows.append(cells)

    return headers, data_rows, midrule_before_rows


def split_ampersand_cells(row_str: str) -> List[str]:
    cells: List[str] = []
    buf: List[str] = []
    depth = 0
    in_math = False
    i = 0
    while i < len(row_str):
        ch = row_str[i]
        if ch == "\\" and i + 1 < len(row_str):
            buf.append(row_str[i : i + 2])
            i += 2
            continue
        if ch == "$":
            in_math = not in_math
        elif not in_math:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == "&" and depth == 0:
                cells.append("".join(buf).strip())
                buf.clear()
                i += 1
                continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def parse_algorithm_lines(raw_alg_tex: str) -> Tuple[str, List[Tuple[Optional[int], int, str]]]:
    """
    Parse \\begin{algorithmic}[1] ... \\end{algorithmic} into:
      require_tex: str
      lines: List[(line_no_or_None, indent_level, line_tex)]
    """
    req_m = re.search(r"\\Require\s+(.*)", raw_alg_tex)
    assert req_m
    require_tex = req_m.group(1).strip()

    alg_m = re.search(r"\\begin\{algorithmic\}\[1\](.*)\\end\{algorithmic\}", raw_alg_tex, re.S)
    assert alg_m
    body = strip_comments(alg_m.group(1))
    lines: List[Tuple[Optional[int], int, str]] = []
    indent = 0
    ln = 0
    for raw_l in body.splitlines():
        l = raw_l.strip()
        if not l or l.startswith(r"\Require"):
            continue
        if l.startswith(r"\State "):
            ln += 1
            lines.append((ln, indent, l[7:].strip()))
        elif l.startswith(r"\For{"):
            b_end = find_matching_brace(l, 4)
            cond = l[5:b_end]
            ln += 1
            lines.append((ln, indent, rf"\textbf{{for}} {cond} \textbf{{do}}"))
            indent += 1
        elif l.startswith(r"\EndFor"):
            indent = max(0, indent - 1)
            ln += 1
            lines.append((ln, indent, r"\textbf{end for}"))
        elif l.startswith(r"\If{"):
            b_end = find_matching_brace(l, 3)
            cond = l[4:b_end]
            ln += 1
            lines.append((ln, indent, rf"\textbf{{if}} {cond} \textbf{{then}}"))
            indent += 1
        elif l.startswith(r"\EndIf"):
            indent = max(0, indent - 1)
            ln += 1
            lines.append((ln, indent, r"\textbf{end if}"))
        else:
            raise ValueError(f"Unrecognized algorithmic line: {l!r}")
    return require_tex, lines


def collect_all_math(
    title: str,
    abstract_tex: str,
    blocks: Sequence[object],
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
) -> List[Tuple[str, bool]]:
    collected: List[Tuple[str, bool]] = []

    def scan_inline_str(tex_str: str) -> None:
        prep = preprocess_latex_prose(tex_str, macros, cite_map, eq_map)
        for tok in tokenize_inline(prep, macros, cite_map, eq_map):
            if tok.kind == "math":
                collected.append((tok.content, False))

    def scan_blocks(bs: Sequence[object]) -> None:
        for b in bs:
            if isinstance(b, tuple) and b[0] in ("abstract", "IEEEkeywords"):
                scan_inline_str(b[1])
            elif isinstance(b, SectionBlock):
                scan_inline_str(b.title)
            elif isinstance(b, ParagraphBlock):
                scan_inline_str(b.text)
            elif isinstance(b, EquationBlock):
                norm_disp = normalize_math_expr(b.math_expr, macros, cite_map, eq_map, is_display=True)
                for eq_part in split_wide_display_eq(norm_disp):
                    collected.append((eq_part, True))
            elif isinstance(b, ListBlock):
                for sub in b._parsed_items:  # type: ignore[attr-defined]
                    scan_blocks(sub)
            elif isinstance(b, (TheoremBlock, ProofBlock)):
                if isinstance(b, TheoremBlock) and b.title:
                    scan_inline_str(b.title)
                scan_blocks(b._parsed_blocks)  # type: ignore[attr-defined]
            elif isinstance(b, FigureBlock):
                scan_inline_str(b.caption)
            elif isinstance(b, TableBlock):
                scan_inline_str(b.caption)
                headers, rows, _ = parse_tabular_rows(b.raw_tex)
                for h in headers:
                    scan_inline_str(h)
                for row in rows:
                    for c in row:
                        if r"\multirow{" in c:
                            m_mr = re.match(r"\\multirow\{\d+\}\{\*\}\{(.*)\}", c, re.S)
                            if m_mr:
                                scan_inline_str(m_mr.group(1))
                        else:
                            scan_inline_str(c)
            elif isinstance(b, AlgorithmBlock):
                scan_inline_str(b.caption)
                req, alg_lines = parse_algorithm_lines(b.raw_tex)
                scan_inline_str(req)
                for _, _, ltex in alg_lines:
                    # Inline \textbf{if}/\textbf{then} tokens inside alg lines are supported directly
                    # Also handle \leftarrow, \le, \textbf inside alg lines cleanly
                    ltex_clean = ltex.replace(r"\mathrm{detach}", r"\text{detach}")
                    scan_inline_str(ltex_clean)

    scan_inline_str(title)
    scan_inline_str(abstract_tex)
    scan_blocks(blocks)
    return collected


# ---------------------------------------------------------------------------
# 7. python-docx Low-Level OOXML Styling Helpers
# ---------------------------------------------------------------------------

def set_run_font(run, font_name: str = "Times New Roman", size_pt: Optional[float] = None,
                 bold: Optional[bool] = None, italic: Optional[bool] = None,
                 color: Optional[RGBColor] = None) -> None:
    run.font.name = font_name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def scale_omath_font_size(om: etree._Element, size_pt: float) -> None:
    """Set Word font size on every <m:r> inside an OMML expression for compact table/caption fit."""
    half_pt = str(int(round(size_pt * 2)))
    m_rpr_tag = f"{{{M_NS}}}rPr"
    w_rpr_tag = f"{{{W_NS}}}rPr"
    w_sz_tag = f"{{{W_NS}}}sz"
    w_szcs_tag = f"{{{W_NS}}}szCs"
    w_val_attr = f"{{{W_NS}}}val"
    for m_r in om.findall(f".//{{{M_NS}}}r"):
        w_rpr = m_r.find(w_rpr_tag)
        if w_rpr is None:
            w_rpr = etree.Element(w_rpr_tag)
            m_rpr = m_r.find(m_rpr_tag)
            insert_idx = list(m_r).index(m_rpr) + 1 if m_rpr is not None else 0
            m_r.insert(insert_idx, w_rpr)
        for tag in (w_sz_tag, w_szcs_tag):
            sz_el = w_rpr.find(tag)
            if sz_el is None:
                sz_el = etree.SubElement(w_rpr, tag)
            sz_el.set(w_val_attr, half_pt)


def add_tokenized_content(
    para,
    tex_str: str,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
    font_size: float = 10.5,
    base_bold: bool = False,
    base_italic: bool = False,
    color: RGBColor = COLOR_TEXT,
) -> None:
    prep = preprocess_latex_prose(tex_str, macros, cite_map, eq_map)
    tokens = tokenize_inline(prep, macros, cite_map, eq_map, bold=base_bold, italic=base_italic)
    for tok in tokens:
        if tok.kind == "text":
            r = para.add_run(tok.content)
            if tok.code:
                set_run_font(r, font_name="Consolas", size_pt=max(font_size - 1.0, 7.0),
                             bold=tok.bold, italic=tok.italic, color=color)
            else:
                set_run_font(r, font_name="Times New Roman", size_pt=font_size,
                             bold=tok.bold, italic=tok.italic, color=color)
            if tok.superscript:
                r.font.superscript = True
        else:
            om = deepcopy(omath_map[(tok.content, False)])
            if font_size < 10.2:
                scale_omath_font_size(om, font_size)
            para._p.append(om)


def set_cell_margins(cell, top_dxa: int = 45, bottom_dxa: int = 45, left_dxa: int = 60, right_dxa: int = 60) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for side, val in (("top", top_dxa), ("bottom", bottom_dxa), ("left", left_dxa), ("right", right_dxa)):
        el = tcMar.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            tcMar.append(el)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")


def set_cell_width(cell, width_cm: float) -> None:
    dxa = int(round(width_cm * 566.929))
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.insert(0, tcW)
    tcW.set(qn("w:w"), str(dxa))
    tcW.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(shd)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None) -> None:
    """Each border arg: None or (sz_eighths, color_hex, val)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        old = tcBorders.find(qn(f"w:{side}"))
        if old is not None:
            tcBorders.remove(old)
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            sz, col, bval = spec
            el.set(qn("w:val"), bval)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), col)
        tcBorders.append(el)


def clear_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)


def configure_fixed_table(table, col_widths_cm: Sequence[float]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    total_dxa = int(round(sum(col_widths_cm) * 566.929))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.insert(0, tblW)
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")

    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is None:
        tblLayout = OxmlElement("w:tblLayout")
        tblPr.append(tblLayout)
    tblLayout.set(qn("w:type"), "fixed")

    # Replace tblGrid
    tblGrid = table._tbl.tblGrid
    for ch in list(tblGrid):
        tblGrid.remove(ch)
    for w_cm in col_widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_cm * 566.929))))
        tblGrid.append(gc)


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def set_paragraph_borders_and_shading(para, left_color: Optional[str] = None, left_sz: int = 18,
                                      top_color: Optional[str] = None, bottom_color: Optional[str] = None,
                                      rule_sz: int = 6, fill_hex: Optional[str] = None, space_pt: int = 6) -> None:
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    if left_color:
        el = OxmlElement("w:left")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(left_sz))
        el.set(qn("w:space"), str(space_pt))
        el.set(qn("w:color"), left_color)
        pBdr.append(el)
    if top_color:
        el = OxmlElement("w:top")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(rule_sz))
        el.set(qn("w:space"), str(space_pt))
        el.set(qn("w:color"), top_color)
        pBdr.append(el)
    if bottom_color:
        el = OxmlElement("w:bottom")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(rule_sz))
        el.set(qn("w:space"), str(space_pt))
        el.set(qn("w:color"), bottom_color)
        pBdr.append(el)
    pPr.append(pBdr)
    if fill_hex:
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
        pPr.append(shd)


def add_page_number_field(para) -> None:
    for instr_part in ("begin", "PAGE", "separate", "end"):
        r = para.add_run()
        set_run_font(r, "Times New Roman", 9.5, color=COLOR_MUTED)
        if instr_part == "PAGE":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = " PAGE "
            r._r.append(it)
        else:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), instr_part)
            r._r.append(fc)


# ---------------------------------------------------------------------------
# 8. Word Document Assembly
# ---------------------------------------------------------------------------

def render_equation_block(
    doc: Document,
    eq_block: EquationBlock,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
    left_indent_cm: float = 0.0,
) -> None:
    norm = normalize_math_expr(eq_block.math_expr, macros, cite_map, eq_map, is_display=True)
    eq_parts = split_wide_display_eq(norm)
    usable = USABLE_WIDTH_CM - left_indent_cm
    num_w = 1.10
    mid_w = usable - 2 * num_w
    tbl = doc.add_table(rows=1, cols=3)
    configure_fixed_table(tbl, [num_w, mid_w, num_w])
    clear_table_borders(tbl)
    row = tbl.rows[0]
    set_row_cant_split(row)

    for c_idx, cell in enumerate(row.cells):
        set_cell_width(cell, [num_w, mid_w, num_w][c_idx])
        set_cell_margins(cell, top_dxa=35, bottom_dxa=35, left_dxa=20, right_dxa=20)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_left = row.cells[0].paragraphs[0]
    p_left.paragraph_format.space_before = Pt(0)
    p_left.paragraph_format.space_after = Pt(0)

    for part_i, part_tex in enumerate(eq_parts):
        p_mid = row.cells[1].paragraphs[0] if part_i == 0 else row.cells[1].add_paragraph()
        p_mid.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_mid.paragraph_format.space_before = Pt(2 if part_i == 0 else 0)
        p_mid.paragraph_format.space_after = Pt(1 if part_i < len(eq_parts) - 1 else 2)
        om = deepcopy(omath_map[(part_tex, True)])
        p_mid._p.append(om)

    p_right = row.cells[2].paragraphs[0]
    p_right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_right.paragraph_format.space_before = Pt(0)
    p_right.paragraph_format.space_after = Pt(0)
    r_num = p_right.add_run(f"({eq_block.number})")
    set_run_font(r_num, "Times New Roman", 10.0, color=COLOR_TEXT)

    # Slight vertical breathing space after equation table (via spacer paragraph avoided, or keep tight!)
    if left_indent_cm > 0:
        tblInd = OxmlElement("w:tblInd")
        tblInd.set(qn("w:w"), str(int(round(left_indent_cm * 566.929))))
        tblInd.set(qn("w:type"), "dxa")
        tbl._tbl.tblPr.append(tblInd)


def render_booktabs_table(
    doc: Document,
    tb: TableBlock,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
) -> None:
    # Caption ABOVE table (keep_with_next=True)
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(3)
    cap_p.paragraph_format.line_spacing = 1.12
    cap_p.paragraph_format.keep_with_next = True
    r_lbl = cap_p.add_run(f"Table {tb.number}. ")
    set_run_font(r_lbl, "Times New Roman", 9.5, bold=True, color=COLOR_TEXT)
    add_tokenized_content(cap_p, tb.caption, macros, cite_map, eq_map, omath_map, font_size=9.5)

    headers, rows, midrules = parse_tabular_rows(tb.raw_tex)
    ncols = len(headers)

    # Carefully tuned column widths totaling exactly 17.00 cm (A4 portrait)
    if tb.number == 1:
        col_widths = [2.60, 2.00, 2.45, 2.85, 2.35, 2.35, 2.40]
        font_sz = 8.0
        h_pad = 45
        left_cols = {0}
    elif tb.number == 2:
        col_widths = [3.30, 2.50, 2.70, 2.10, 2.05, 2.05, 2.30]
        font_sz = 8.5
        h_pad = 45
        left_cols = {0}
    elif tb.number == 3:
        # 10 cols: Backbone, Method, VQAv2, GQA, TextVQA, POPE, MME-P, SQA-IMG, MMStar, Avg-7
        col_widths = [1.75, 2.65, 1.50, 1.50, 1.52, 1.50, 1.98, 1.58, 1.50, 1.52]
        font_sz = 7.5
        h_pad = 26
        left_cols = {1}
    elif tb.number == 4:
        # 10 cols: Variant, VQAv2, GQA, TextVQA, POPE, MMStar, H_V, H_T, L_ortho, erank
        col_widths = [4.05, 1.50, 1.50, 1.50, 1.50, 1.50, 1.10, 1.10, 1.35, 1.90]
        font_sz = 7.5
        h_pad = 26
        left_cols = {0}
    elif tb.number == 5:
        # 8 cols: Backbone, Architecture, Trainable, Active/Tok, Gram Mem, Train VRAM, Infer VRAM, Tok/s
        col_widths = [2.15, 3.05, 1.95, 1.95, 2.40, 1.90, 1.90, 1.70]
        font_sz = 7.8
        h_pad = 30
        left_cols = {1}
    else:
        raise ValueError(f"Unexpected table number {tb.number}")

    assert abs(sum(col_widths) - USABLE_WIDTH_CM) < 1e-6 and len(col_widths) == ncols

    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    configure_fixed_table(tbl, col_widths)
    clear_table_borders(tbl)

    rule_heavy = (12, "1A1A1A", "single")  # 1.5pt
    rule_mid = (6, "333333", "single")     # 0.75pt
    rule_light = (4, "888888", "single")   # 0.5pt
    keep_compact = len(rows) <= 12

    # Header Row
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for c_i, h_tex in enumerate(headers):
        cell = hdr_row.cells[c_i]
        set_cell_width(cell, col_widths[c_i])
        set_cell_margins(cell, top_dxa=55, bottom_dxa=55, left_dxa=h_pad, right_dxa=h_pad)
        set_cell_shading(cell, "EFF3F8")
        set_cell_borders(cell, top=rule_heavy, bottom=rule_mid)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i in left_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        if keep_compact:
            p.paragraph_format.keep_with_next = True
        add_tokenized_content(p, h_tex, macros, cite_map, eq_map, omath_map, font_size=font_sz)

    # Track \multirow vertical merges cleanly
    multirow_anchors: Dict[int, Tuple[int, int]] = {}  # col -> (start_data_row, span_len)

    for r_i, row_cells in enumerate(rows):
        row = tbl.rows[1 + r_i]
        set_row_cant_split(row)
        is_last = r_i == len(rows) - 1
        has_top_mid = r_i in midrules
        is_ours_row = any("OrthoEvo-MoE (Ours)" in c or "Full, $\\lambda=0.5$" in c or "Hybrid (Ours)" in c for c in row_cells)

        for c_i, raw_cell_tex in enumerate(row_cells):
            cell = row.cells[c_i]
            set_cell_width(cell, col_widths[c_i])
            set_cell_margins(cell, top_dxa=42, bottom_dxa=42, left_dxa=h_pad, right_dxa=h_pad)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_ours_row and not raw_cell_tex.startswith(r"\multirow"):
                set_cell_shading(cell, "F7FAFD")

            top_b = rule_light if has_top_mid else None
            bot_b = rule_heavy if is_last else None
            set_cell_borders(cell, top=top_b, bottom=bot_b)

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            if keep_compact and not is_last:
                p.paragraph_format.keep_with_next = True

            mr = re.match(r"\\multirow\{(\d+)\}\{\*\}\{(.*)\}", raw_cell_tex, re.S)
            if mr:
                span = int(mr.group(1))
                inner_tex = mr.group(2)
                multirow_anchors[c_i] = (r_i, span)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_tokenized_content(p, inner_tex, macros, cite_map, eq_map, omath_map,
                                      font_size=font_sz, base_bold=True)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i in left_cols else WD_ALIGN_PARAGRAPH.CENTER
                # Normalize "--" in table cells to en-dash "–" (not inside math)
                if raw_cell_tex == "--":
                    r = p.add_run("\u2013")
                    set_run_font(r, "Times New Roman", font_sz, color=COLOR_MUTED)
                else:
                    add_tokenized_content(p, raw_cell_tex, macros, cite_map, eq_map, omath_map, font_size=font_sz)

    # Apply vertical merges after setting cell borders/contents
    for c_i in range(ncols):
        # Scan rows for multirow anchors cleanly by re-parsing raw rows
        r_i = 0
        while r_i < len(rows):
            mr = re.match(r"\\multirow\{(\d+)\}\{\*\}", rows[r_i][c_i])
            if mr:
                span = int(mr.group(1))
                anchor_cell = tbl.rows[1 + r_i].cells[c_i]
                end_cell = tbl.rows[1 + r_i + span - 1].cells[c_i]
                # Ensure merged bottom border matches last row rule
                anchor_cell.merge(end_cell)
                set_cell_borders(
                    anchor_cell,
                    top=rule_light if (r_i in midrules) else None,
                    bottom=rule_heavy if (r_i + span - 1 == len(rows) - 1) else rule_light,
                )
                anchor_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                r_i += span
            else:
                r_i += 1

    # Add small bottom spacing paragraph after table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0


def render_algorithm_block(
    doc: Document,
    alg: AlgorithmBlock,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
) -> None:
    req_tex, lines = parse_algorithm_lines(alg.raw_tex)

    tbl = doc.add_table(rows=2 + len(lines), cols=2)
    col_widths = [0.85, USABLE_WIDTH_CM - 0.85]
    configure_fixed_table(tbl, col_widths)
    clear_table_borders(tbl)

    rule_heavy = (12, "1A1A1A", "single")
    rule_mid = (6, "333333", "single")

    # Title row (merged)
    r0 = tbl.rows[0]
    set_row_cant_split(r0)
    c0 = r0.cells[0].merge(r0.cells[1])
    set_cell_width(c0, USABLE_WIDTH_CM)
    set_cell_margins(c0, top_dxa=55, bottom_dxa=55, left_dxa=60, right_dxa=60)
    set_cell_shading(c0, "EFF3F8")
    set_cell_borders(c0, top=rule_heavy, bottom=rule_mid)
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.keep_with_next = True
    rt1 = p0.add_run(f"Algorithm {alg.number}: ")
    set_run_font(rt1, "Times New Roman", 9.5, bold=True, color=COLOR_TEXT)
    add_tokenized_content(p0, alg.caption, macros, cite_map, eq_map, omath_map, font_size=9.5, base_bold=True)

    # Require row (merged)
    r1 = tbl.rows[1]
    set_row_cant_split(r1)
    c1 = r1.cells[0].merge(r1.cells[1])
    set_cell_width(c1, USABLE_WIDTH_CM)
    set_cell_margins(c1, top_dxa=45, bottom_dxa=45, left_dxa=60, right_dxa=60)
    set_cell_borders(c1, bottom=rule_mid)
    p1 = c1.paragraphs[0]
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    p1.paragraph_format.line_spacing = 1.12
    p1.paragraph_format.keep_with_next = True
    ri = p1.add_run("Input: ")
    set_run_font(ri, "Times New Roman", 9.0, bold=True, color=COLOR_TEXT)
    add_tokenized_content(p1, req_tex, macros, cite_map, eq_map, omath_map, font_size=9.0)

    # Numbered lines
    for idx, (ln, indent_lvl, ltex) in enumerate(lines):
        row = tbl.rows[2 + idx]
        set_row_cant_split(row)
        is_last = idx == len(lines) - 1
        bot_b = rule_heavy if is_last else None

        cl = row.cells[0]
        set_cell_width(cl, col_widths[0])
        set_cell_margins(cl, top_dxa=24, bottom_dxa=28 if is_last else 24, left_dxa=60, right_dxa=40)
        set_cell_borders(cl, bottom=bot_b)
        pl = cl.paragraphs[0]
        pl.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pl.paragraph_format.space_before = Pt(0)
        pl.paragraph_format.space_after = Pt(0)
        if not is_last:
            pl.paragraph_format.keep_with_next = True
        rl = pl.add_run(f"{ln}:" if ln is not None else "")
        set_run_font(rl, "Times New Roman", 8.5, color=COLOR_MUTED)

        cr = row.cells[1]
        set_cell_width(cr, col_widths[1])
        set_cell_margins(cr, top_dxa=24, bottom_dxa=28 if is_last else 24, left_dxa=60 + indent_lvl * 280, right_dxa=60)
        set_cell_borders(cr, bottom=bot_b)
        pr = cr.paragraphs[0]
        pr.paragraph_format.space_before = Pt(0)
        pr.paragraph_format.space_after = Pt(0)
        pr.paragraph_format.line_spacing = 1.12
        if not is_last:
            pr.paragraph_format.keep_with_next = True
        ltex_clean = ltex.replace(r"\mathrm{detach}", r"\text{detach}")
        add_tokenized_content(pr, ltex_clean, macros, cite_map, eq_map, omath_map, font_size=9.0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0


def render_paragraph_text(
    doc: Document,
    tex_str: str,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
    font_size: float = 10.5,
    left_indent_cm: float = 0.0,
    prefix_runs: Optional[List[Tuple[str, bool, bool, RGBColor]]] = None,
    suffix_text: Optional[str] = None,
    box_style: Optional[Dict] = None,
    space_before: float = 0.0,
    space_after: float = 4.0,
) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if left_indent_cm > 0:
        p.paragraph_format.left_indent = Cm(left_indent_cm)
    if prefix_runs:
        for txt, bld, itl, col in prefix_runs:
            r = p.add_run(txt)
            set_run_font(r, "Times New Roman", font_size, bold=bld, italic=itl, color=col)
    add_tokenized_content(p, tex_str, macros, cite_map, eq_map, omath_map, font_size=font_size)
    if suffix_text:
        r = p.add_run(suffix_text)
        set_run_font(r, "Times New Roman", font_size, color=COLOR_TEXT)
    if box_style:
        set_paragraph_borders_and_shading(p, **box_style)


def render_list_block(
    doc: Document,
    lb: ListBlock,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
    base_indent_cm: float = 0.0,
    font_size: float = 10.5,
    box_style: Optional[Dict] = None,
) -> None:
    for idx, parsed_item_blocks in enumerate(lb._parsed_items, start=1):  # type: ignore[attr-defined]
        bullet = f"{idx}) " if lb.ordered else "•  "
        hang_cm = 0.55
        indent_cm = base_indent_cm + hang_cm
        for sub_idx, sb in enumerate(parsed_item_blocks):
            if isinstance(sb, ParagraphBlock):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if box_style else WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Cm(indent_cm)
                if sub_idx == 0:
                    p.paragraph_format.first_line_indent = Cm(-hang_cm)
                    p.paragraph_format.space_before = Pt(2)
                else:
                    p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.15
                if sub_idx == 0:
                    rb = p.add_run(bullet)
                    set_run_font(rb, "Times New Roman", font_size, bold=lb.ordered, color=COLOR_TEXT)
                add_tokenized_content(p, sb.text, macros, cite_map, eq_map, omath_map, font_size=font_size)
                if box_style:
                    set_paragraph_borders_and_shading(p, **box_style)
            elif isinstance(sb, EquationBlock):
                render_equation_block(doc, sb, macros, cite_map, eq_map, omath_map, left_indent_cm=indent_cm)


def render_theorem_or_proof(
    doc: Document,
    block: TheoremBlock | ProofBlock,
    macros: Dict[str, str],
    cite_map: Dict[str, int],
    eq_map: Dict[str, str],
    omath_map: Dict[Tuple[str, bool], etree._Element],
) -> None:
    is_thm = isinstance(block, TheoremBlock)
    sub_blocks: List[object] = block._parsed_blocks  # type: ignore[attr-defined]

    if is_thm:
        title_suffix = f" ({block.title}). " if block.title else ". "
        header_runs = [(f"{block.kind} {block.number}{title_suffix}", True, False, COLOR_ACCENT)]
        box = {"left_color": "2B4C7E", "left_sz": 18, "fill_hex": "F7F9FC", "space_pt": 7}
        indent = 0.25
        for idx, sb in enumerate(sub_blocks):
            if isinstance(sb, ParagraphBlock):
                render_paragraph_text(
                    doc,
                    sb.text,
                    macros,
                    cite_map,
                    eq_map,
                    omath_map,
                    font_size=10.0,
                    left_indent_cm=indent,
                    prefix_runs=header_runs if idx == 0 else None,
                    box_style=box,
                    space_before=4.0 if idx == 0 else 0.0,
                    space_after=3.0,
                )
            elif isinstance(sb, ListBlock):
                render_list_block(
                    doc, sb, macros, cite_map, eq_map, omath_map,
                    base_indent_cm=indent, font_size=10.0, box_style=box,
                )
            elif isinstance(sb, EquationBlock):
                render_equation_block(doc, sb, macros, cite_map, eq_map, omath_map, left_indent_cm=indent)
    else:
        # Proof block
        header_runs = [("Proof. ", False, True, COLOR_TEXT)]
        # Identify last paragraph so QED box sits cleanly at end of proof
        last_para_idx = -1
        for idx, sb in enumerate(sub_blocks):
            if isinstance(sb, ParagraphBlock):
                last_para_idx = idx
        for idx, sb in enumerate(sub_blocks):
            if isinstance(sb, ParagraphBlock):
                render_paragraph_text(
                    doc,
                    sb.text,
                    macros,
                    cite_map,
                    eq_map,
                    omath_map,
                    font_size=10.0,
                    left_indent_cm=0.15,
                    prefix_runs=header_runs if idx == 0 else None,
                    suffix_text="  \u25a1" if idx == last_para_idx else None,
                    space_before=2.0 if idx == 0 else 0.0,
                    space_after=5.0 if idx == last_para_idx else 3.0,
                )
            elif isinstance(sb, EquationBlock):
                render_equation_block(doc, sb, macros, cite_map, eq_map, omath_map, left_indent_cm=0.15)
        if last_para_idx == -1:
            p_qed = doc.add_paragraph()
            p_qed.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r_qed = p_qed.add_run("\u25a1")
            set_run_font(r_qed, "Times New Roman", 10.0)


def parse_bbl_entry_tokens(raw_entry: str) -> List[Tuple[str, bool]]:
    """Convert a raw IEEEtran \\bibitem entry string into (text, is_italic) segments."""
    s = raw_entry
    s = s.replace(r"\BIBentrySTDinterwordspacing", "").replace(r"\BIBentryALTinterwordspacing", "")
    s = s.replace(r"\newblock", " ")
    s = re.sub(r"\\hskip\s+[^\\]*\\relax", " ", s)
    s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)
    s = s.replace(r"\,", "\u2009").replace("~", " ")
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace(r"\&", "&").replace(r"\%", "%").replace(r"\_", "_")
    s = re.sub(r"\s+", " ", s).strip()

    segs: List[Tuple[str, bool]] = []
    i = 0
    buf: List[str] = []

    def flush(itl: bool = False) -> None:
        if buf:
            txt = "".join(buf)
            # Strip remaining { } capitalization braces
            txt = txt.replace("{", "").replace("}", "")
            txt = re.sub(r" {2,}", " ", txt)
            if txt:
                segs.append((txt, itl))
            buf.clear()

    while i < len(s):
        if s.startswith(r"\emph{", i) or s.startswith(r"\textit{", i):
            flush(False)
            brace_open = s.find("{", i)
            brace_close = find_matching_brace(s, brace_open)
            inner = s[brace_open + 1 : brace_close].replace("{", "").replace("}", "")
            segs.append((inner, True))
            i = brace_close + 1
            continue
        buf.append(s[i])
        i += 1
    flush(False)
    return segs


# ---------------------------------------------------------------------------
# 9. Automated Audit on Generated final.docx
# ---------------------------------------------------------------------------

def audit_docx(docx_path: Path, expected_refs: int) -> None:
    d = Document(str(docx_path))
    all_texts: List[str] = []
    for p in d.paragraphs:
        all_texts.append(p.text)
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                all_texts.append(cell.text)
    joined = "\n".join(all_texts)

    forbidden = [
        r"TBD", r"\btbd\b", r"\?\?", r"\\ref\{", r"\\eqref\{", r"\\cite\{",
        r"\\textbf\{", r"\\emph\{", r"\\texttt\{", r"\\mllm", r"\\abl",
        r"\\prof", r"\\ana", r"\\diag", r"\\syn", r"\\evo", r"\\welch",
        r"\\lambdaAcc", r"\\lambdaMin", r"\\lambdaZero", r"\\lambdaBest", r"\\lambdaMax",
        r"\\IEEE", r"\\trigger",
        r"\{,\}", r"\\\\", r"\\ensuremath", r"\\newcommand",
    ]
    for pat in forbidden:
        m = re.search(pat, joined)
        assert m is None, f"Audit failed! Forbidden token matching {pat!r} found near: {joined[max(0, m.start()-30):m.end()+30]!r}"

    with zipfile.ZipFile(docx_path, "r") as z:
        xml = etree.fromstring(z.read("word/document.xml"))
    omath_count = len(xml.findall(f".//{{{M_NS}}}oMath"))
    img_count = len([n for n in z.namelist() if n.startswith("word/media/")])

    # Check reference numbering [1] .. [expected_refs]
    for ref_i in range(1, expected_refs + 1):
        assert f"[{ref_i}]\t" in joined or f"[{ref_i}] " in joined, f"Missing reference [{ref_i}]"

    # Verify Table 3 exact headline numbers present
    assert "72.39" in joined and "72.82" in joined and "63.99" in joined and "59.25" in joined

    print(
        f"[AUDIT PASS] {docx_path.name}: {len(d.paragraphs)} paras, {len(d.tables)} tables "
        f"(5 data + 1 algorithm + 20 eqs = {len(d.tables)}), {img_count} figures, "
        f"{omath_count} native <m:oMath> expressions, {expected_refs} references."
    )


# ---------------------------------------------------------------------------
# 10. Main Builder
# ---------------------------------------------------------------------------

def main() -> None:
    print("Step 1/4: Building LaTeX/BibTeX metadata & citations in /tmp/orthoevo_docx_build ...")
    cite_map, eq_map, bib_entries = build_aux_and_bbl()
    macros = parse_results_macros(MACROS_PATH)
    print(f"  Loaded {len(macros)} macros, {len(cite_map)} bibcites, {len(eq_map)} labeled eqs, {len(bib_entries)} bbl entries.")

    print("Step 2/4: Rendering TikZ/PGFPlots figures (400 DPI) ...")
    fig_paths = render_figures(eq_map)
    for k, p in fig_paths.items():
        print(f"  Rendered {k}: {p} ({p.stat().st_size // 1024} KB)")

    raw_tex = TEX_PATH.read_text(encoding="utf-8")
    title_tex = extract_cmd_arg(raw_tex, "title")
    author_raw = extract_cmd_arg(raw_tex, "author")
    # Split authors from \thanks{...}
    thanks_list: List[str] = []
    first_thanks = author_raw.find(r"\thanks{")
    authors_only = author_raw[:first_thanks].strip() if first_thanks != -1 else author_raw.strip()
    pos = first_thanks
    while pos != -1:
        b_open = author_raw.find("{", pos)
        b_close = find_matching_brace(author_raw, b_open)
        thanks_list.append(author_raw[b_open + 1 : b_close])
        pos = author_raw.find(r"\thanks{", b_close + 1)

    mk_pos = raw_tex.find(r"\maketitle")
    doc_end = raw_tex.find(r"\end{document}")
    body_tex = strip_comments(raw_tex[mk_pos + len(r"\maketitle") : doc_end])

    # Extract abstract & keywords cleanly
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body_tex, re.S)
    abstract_tex = abs_m.group(1).strip() if abs_m else ""
    kw_m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", body_tex, re.S)
    keywords_tex = kw_m.group(1).strip() if kw_m else ""

    sec_start = body_tex.find(r"\section{")
    main_stream_tex = body_tex[sec_start:]
    blocks = split_top_level_stream(main_stream_tex, cite_map, eq_map, macros)

    print("Step 3/4: Converting all math expressions to native Word OMML via batch pandoc ...")
    math_reqs = collect_all_math(title_tex, abstract_tex, blocks, macros, cite_map, eq_map)
    omath_map = batch_convert_math_to_omml(math_reqs)
    print(f"  Converted {len(omath_map)} unique math expressions to native OMML.")

    print("Step 4/4: Assembling final.docx ...")
    doc = Document()

    # Configure A4 & margins (2.0cm L/R -> 17.0cm content width; 2.2cm T/B)
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(2.0)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)
    sec.header_distance = Cm(1.1)
    sec.footer_distance = Cm(1.1)
    sec.different_first_page_header_footer = True

    # Running Header (pages 2+) and Footer (pages 1+)
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hdr_p.add_run("OrthoEvo-MoE: Low-Rank Orthogonal Expert Evolution with Hybrid Modality-Aware Routing")
    set_run_font(rh, "Times New Roman", 8.5, italic=True, color=COLOR_MUTED)

    ftr_first = sec.first_page_footer.paragraphs[0]
    ftr_first.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(ftr_first)

    ftr_p = sec.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(ftr_p)

    # Normal style baseline
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = COLOR_TEXT

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(6)
    p_title.paragraph_format.line_spacing = 1.15
    add_tokenized_content(p_title, title_tex, macros, cite_map, eq_map, omath_map,
                          font_size=14.5, base_bold=True, color=COLOR_TEXT)

    # Authors
    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(3)
    add_tokenized_content(p_auth, authors_only, macros, cite_map, eq_map, omath_map, font_size=11.0)

    # Placeholder affiliation / notes
    for thx in thanks_list:
        p_thx = doc.add_paragraph()
        p_thx.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_thx.paragraph_format.space_before = Pt(0)
        p_thx.paragraph_format.space_after = Pt(2)
        p_thx.paragraph_format.line_spacing = 1.08
        add_tokenized_content(p_thx, thx, macros, cite_map, eq_map, omath_map,
                              font_size=8.5, base_italic=True, color=COLOR_MUTED)

    # Abstract block
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_before = Pt(8)
    p_abs.paragraph_format.space_after = Pt(4)
    p_abs.paragraph_format.left_indent = Cm(0.35)
    p_abs.paragraph_format.right_indent = Cm(0.35)
    p_abs.paragraph_format.line_spacing = 1.12
    ra = p_abs.add_run("Abstract\u2014")
    set_run_font(ra, "Times New Roman", 9.5, bold=True, color=COLOR_ACCENT)
    add_tokenized_content(p_abs, abstract_tex, macros, cite_map, eq_map, omath_map, font_size=9.5)
    set_paragraph_borders_and_shading(p_abs, top_color="2B4C7E", rule_sz=8, fill_hex="F7F9FC", space_pt=6)

    # Keywords block
    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_before = Pt(0)
    p_kw.paragraph_format.space_after = Pt(10)
    p_kw.paragraph_format.left_indent = Cm(0.35)
    p_kw.paragraph_format.right_indent = Cm(0.35)
    p_kw.paragraph_format.line_spacing = 1.12
    rk = p_kw.add_run("Keywords: ")
    set_run_font(rk, "Times New Roman", 9.5, bold=True, color=COLOR_ACCENT)
    add_tokenized_content(p_kw, keywords_tex, macros, cite_map, eq_map, omath_map, font_size=9.5, base_italic=True)
    set_paragraph_borders_and_shading(p_kw, bottom_color="2B4C7E", rule_sz=8, fill_hex="F7F9FC", space_pt=6)

    # Body Blocks
    for blk in blocks:
        if isinstance(blk, SectionBlock):
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.15
            if blk.level == 1:
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(4)
                rt = p.add_run(f"{blk.number}. ")
                set_run_font(rt, "Times New Roman", 12.0, bold=True, color=COLOR_ACCENT)
                add_tokenized_content(p, blk.title, macros, cite_map, eq_map, omath_map,
                                      font_size=12.0, base_bold=True, color=COLOR_ACCENT)
            elif blk.level == 2:
                p.paragraph_format.space_before = Pt(9)
                p.paragraph_format.space_after = Pt(3)
                rt = p.add_run(f"{blk.number} ")
                set_run_font(rt, "Times New Roman", 11.0, bold=True, color=COLOR_TEXT)
                add_tokenized_content(p, blk.title, macros, cite_map, eq_map, omath_map,
                                      font_size=11.0, base_bold=True, color=COLOR_TEXT)
            else:
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
                rt = p.add_run(f"{blk.number} ")
                set_run_font(rt, "Times New Roman", 10.5, bold=True, italic=True, color=COLOR_TEXT)
                add_tokenized_content(p, blk.title, macros, cite_map, eq_map, omath_map,
                                      font_size=10.5, base_bold=True, base_italic=True, color=COLOR_TEXT)

        elif isinstance(blk, ParagraphBlock):
            render_paragraph_text(doc, blk.text, macros, cite_map, eq_map, omath_map, font_size=10.5)

        elif isinstance(blk, EquationBlock):
            render_equation_block(doc, blk, macros, cite_map, eq_map, omath_map)

        elif isinstance(blk, ListBlock):
            render_list_block(doc, blk, macros, cite_map, eq_map, omath_map, font_size=10.5)

        elif isinstance(blk, (TheoremBlock, ProofBlock)):
            render_theorem_or_proof(doc, blk, macros, cite_map, eq_map, omath_map)

        elif isinstance(blk, FigureBlock):
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(8)
            p_img.paragraph_format.space_after = Pt(3)
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(str(fig_paths[blk.img_key]), width=Cm(blk.width_cm))

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_cap.paragraph_format.space_before = Pt(0)
            p_cap.paragraph_format.space_after = Pt(8)
            p_cap.paragraph_format.line_spacing = 1.12
            rc = p_cap.add_run(f"Figure {blk.number}. ")
            set_run_font(rc, "Times New Roman", 9.5, bold=True, color=COLOR_TEXT)
            add_tokenized_content(p_cap, blk.caption, macros, cite_map, eq_map, omath_map, font_size=9.5)

        elif isinstance(blk, TableBlock):
            render_booktabs_table(doc, blk, macros, cite_map, eq_map, omath_map)

        elif isinstance(blk, AlgorithmBlock):
            render_algorithm_block(doc, blk, macros, cite_map, eq_map, omath_map)

    # References Section
    p_ref_hdr = doc.add_paragraph()
    p_ref_hdr.paragraph_format.space_before = Pt(12)
    p_ref_hdr.paragraph_format.space_after = Pt(4)
    p_ref_hdr.paragraph_format.keep_with_next = True
    rr = p_ref_hdr.add_run("References")
    set_run_font(rr, "Times New Roman", 12.0, bold=True, color=COLOR_ACCENT)

    for idx, (_key, raw_entry) in enumerate(bib_entries, start=1):
        p_bib = doc.add_paragraph()
        p_bib.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_bib.paragraph_format.left_indent = Cm(0.85)
        p_bib.paragraph_format.first_line_indent = Cm(-0.85)
        p_bib.paragraph_format.space_before = Pt(0)
        p_bib.paragraph_format.space_after = Pt(2.5)
        p_bib.paragraph_format.line_spacing = 1.08
        r_idx = p_bib.add_run(f"[{idx}]\t")
        set_run_font(r_idx, "Times New Roman", 9.0, color=COLOR_TEXT)
        for seg_txt, is_itl in parse_bbl_entry_tokens(raw_entry):
            r_seg = p_bib.add_run(seg_txt)
            set_run_font(r_seg, "Times New Roman", 9.0, italic=is_itl, color=COLOR_TEXT)

    doc.save(str(OUT_DOCX))
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes).")
    audit_docx(OUT_DOCX, len(bib_entries))


if __name__ == "__main__":
    main()
