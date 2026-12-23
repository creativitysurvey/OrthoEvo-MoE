#!/usr/bin/env python3
"""
Generate a clean, publication-grade Chinese Word report (`journal_selection.docx`)
recommending 3 OA and 3 non-OA SCIE journals (2025 JCR IF < 3.0) optimized for
fast publication of the OrthoEvo-MoE manuscript.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

REPO_DIR = Path(__file__).resolve().parent.parent
OUT_DOCX = REPO_DIR / "journal_selection.docx"

# Color palette (matching final.docx academic navy theme)
HEX_NAVY = "1F3A6D"
HEX_BLUE_ACCENT = "2B4C7E"
HEX_TEAL = "0F6B66"
HEX_HDR_BG = "EFF3F8"
HEX_OA_BG = "F4F9F9"
HEX_NON_OA_BG = "F7FAFD"
HEX_CARD_BG = "F8FAFC"
HEX_CALLOUT_BG = "FFFBF2"
HEX_CALLOUT_BORDER = "B8860B"
HEX_LETTER_BG = "F7F9FC"
HEX_RULE_DARK = "1A1A1A"
HEX_RULE_MID = "4A5568"
HEX_RULE_LIGHT = "CBD5E0"

COLOR_TEXT = RGBColor(0x1A, 0x1A, 0x1A)
COLOR_NAVY = RGBColor(0x1F, 0x3A, 0x6D)
COLOR_BLUE = RGBColor(0x2B, 0x4C, 0x7E)
COLOR_TEAL = RGBColor(0x0F, 0x6B, 0x66)
COLOR_MUTED = RGBColor(0x55, 0x55, 0x55)
COLOR_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
COLOR_AMBER = RGBColor(0x8A, 0x5A, 0x00)

USABLE_WIDTH_CM = 17.0  # A4 21.0 - 2.0 - 2.0 cm

FONT_SANS_ZH = "Noto Sans CJK SC"
FONT_SERIF_ZH = "Noto Serif CJK SC"
FONT_ASCII = "Times New Roman"
FONT_MONO = "Liberation Mono"


# ---------------------------------------------------------------------------
# Low-level OOXML Helpers
# ---------------------------------------------------------------------------

def set_run_font(
    run,
    size_pt: float = 10.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = COLOR_TEXT,
    ascii_font: str = FONT_ASCII,
    zh_font: str = FONT_SERIF_ZH,
) -> None:
    run.font.name = ascii_font
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:cs"), ascii_font)
    rFonts.set(qn("w:eastAsia"), zh_font)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_rich_runs(
    para,
    segments: Sequence[Tuple],
    default_size: float = 9.5,
    default_color: RGBColor = COLOR_TEXT,
    default_ascii: str = FONT_ASCII,
    default_zh: str = FONT_SERIF_ZH,
) -> None:
    """
    Each segment: (text,) or (text, bold) or (text, bold, italic)
                  or (text, bold, italic, color) or (text, bold, italic, color, mono)
    """
    for seg in segments:
        txt = seg[0]
        bld = seg[1] if len(seg) > 1 else False
        itl = seg[2] if len(seg) > 2 else False
        col = seg[3] if len(seg) > 3 else default_color
        is_mono = seg[4] if len(seg) > 4 else False
        r = para.add_run(txt)
        if is_mono:
            set_run_font(r, size_pt=max(default_size - 0.8, 7.2), bold=bld, italic=itl,
                         color=col, ascii_font=FONT_MONO, zh_font=FONT_SANS_ZH)
        else:
            set_run_font(r, size_pt=default_size, bold=bld, italic=itl,
                         color=col, ascii_font=default_ascii, zh_font=default_zh)


def configure_fixed_table(table, col_widths_cm: Sequence[float]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    total_dxa = int(round(sum(col_widths_cm) * 566.929))
    tblW = tblPr.find(qn("w:tblW"))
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

    tblGrid = table._tbl.tblGrid
    for ch in list(tblGrid):
        tblGrid.remove(ch)
    for w_cm in col_widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_cm * 566.929))))
        tblGrid.append(gc)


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


def set_cell_width(cell, width_cm: float) -> None:
    dxa = int(round(width_cm * 566.929))
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.insert(0, tcW)
    tcW.set(qn("w:w"), str(dxa))
    tcW.set(qn("w:type"), "dxa")


def set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 80, right: int = 80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = tcMar.find(qn(f"w:{side}"))
        if el is None:
            el = OxmlElement(f"w:{side}")
            tcMar.append(el)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None) -> None:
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


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def set_para_borders_shading(
    para,
    top=None,
    bottom=None,
    left=None,
    right=None,
    fill_hex: Optional[str] = None,
    space_pt: int = 6,
) -> None:
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is not None:
            sz, col = spec
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), str(space_pt))
            el.set(qn("w:color"), col)
            pBdr.append(el)
    pPr.append(pBdr)
    if fill_hex:
        pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))


def add_page_field(para, size_pt: float = 8.5, color: RGBColor = COLOR_MUTED) -> None:
    for part in ("begin", "PAGE", "separate", "end"):
        r = para.add_run()
        set_run_font(r, size_pt=size_pt, color=color, ascii_font=FONT_ASCII, zh_font=FONT_SANS_ZH)
        if part == "PAGE":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = " PAGE "
            r._r.append(it)
        else:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), part)
            r._r.append(fc)


def add_spacer(doc: Document, after_pt: float = 4.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after_pt)
    p.paragraph_format.line_spacing = 1.0


def add_section_heading(doc: Document, text: str, space_before: float = 11.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(4.5)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=12.0, bold=True, color=COLOR_NAVY, ascii_font=FONT_SANS_ZH, zh_font=FONT_SANS_ZH)
    set_para_borders_shading(p, bottom=(10, HEX_NAVY), space_pt=3)


def add_journal_card(
    doc: Document,
    rank_label: str,
    name: str,
    publisher: str,
    badge_text: str,
    accent_hex: str,
    tint_hex: str,
    meta_rows: Sequence[Tuple[str, str, str, str]],
    url: str,
    section_hint: str,
    fit_bullets: Sequence[str],
    caveat: Optional[str] = None,
) -> None:
    """Render a compact, unbreakable 2-column journal recommendation card."""
    total_rows = 2 + len(meta_rows) + 1  # title + url/section + meta_rows + fit/caveat
    col_widths = [2.65, 5.85, 2.65, 5.85]  # sum = 17.00 cm
    tbl = doc.add_table(rows=total_rows, cols=4)
    configure_fixed_table(tbl, col_widths)
    clear_table_borders(tbl)

    outer_side = (18, accent_hex, "single")
    rule_thin = (4, HEX_RULE_LIGHT, "single")
    rule_top = (10, accent_hex, "single")
    rule_bot = (6, accent_hex, "single")

    # Row 0: Merged Title Header
    r0 = tbl.rows[0]
    set_row_cant_split(r0)
    c0 = r0.cells[0].merge(r0.cells[3])
    set_cell_width(c0, USABLE_WIDTH_CM)
    set_cell_margins(c0, top=65, bottom=60, left=110, right=110)
    set_cell_shading(c0, tint_hex)
    set_cell_borders(c0, top=rule_top, bottom=rule_thin, left=outer_side, right=rule_thin)
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.line_spacing = 1.15
    p0.paragraph_format.keep_with_next = True
    badge_color = COLOR_TEAL if accent_hex == HEX_TEAL else COLOR_NAVY
    add_rich_runs(
        p0,
        [
            (f"{rank_label}  ", True, False, badge_color),
            (name, True, False, COLOR_TEXT),
            (f"（{publisher}）    ", False, False, COLOR_MUTED),
            (f"[{badge_text}]", True, False, badge_color),
        ],
        default_size=10.0,
        default_ascii=FONT_SANS_ZH,
        default_zh=FONT_SANS_ZH,
    )

    # Meta rows (4 columns: Key | Val | Key | Val)
    for idx, (k1, v1, k2, v2) in enumerate(meta_rows):
        row = tbl.rows[1 + idx]
        set_row_cant_split(row)
        vals = [(k1, True, 0), (v1, False, 1), (k2, True, 2), (v2, False, 3)]
        for text, is_key, ci in vals:
            cell = row.cells[ci]
            set_cell_width(cell, col_widths[ci])
            set_cell_margins(cell, top=42, bottom=42, left=95 if ci == 0 else 70, right=70)
            set_cell_shading(cell, "F5F7FA" if is_key else "FFFFFF")
            set_cell_borders(
                cell,
                bottom=rule_thin,
                left=outer_side if ci == 0 else None,
                right=rule_thin if ci == 3 else None,
            )
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.keep_with_next = True
            r = p.add_run(text)
            set_run_font(
                r,
                size_pt=8.7,
                bold=is_key,
                color=COLOR_NAVY if is_key else COLOR_TEXT,
                ascii_font=FONT_SANS_ZH if is_key else FONT_ASCII,
                zh_font=FONT_SANS_ZH if is_key else FONT_SERIF_ZH,
            )

    # Row: URL & Section Hint (merged)
    r_url = tbl.rows[1 + len(meta_rows)]
    set_row_cant_split(r_url)
    cu = r_url.cells[0].merge(r_url.cells[3])
    set_cell_width(cu, USABLE_WIDTH_CM)
    set_cell_margins(cu, top=42, bottom=42, left=110, right=110)
    set_cell_shading(cu, "FFFFFF")
    set_cell_borders(cu, bottom=rule_thin, left=outer_side, right=rule_thin)
    pu = cu.paragraphs[0]
    pu.paragraph_format.space_before = Pt(0)
    pu.paragraph_format.space_after = Pt(0)
    pu.paragraph_format.line_spacing = 1.15
    pu.paragraph_format.keep_with_next = True
    add_rich_runs(
        pu,
        [
            ("官网入口：", True, False, COLOR_NAVY),
            (url, False, False, COLOR_BLUE, True),
            ("    |    推荐栏目：", True, False, COLOR_NAVY),
            (section_hint, False, False, COLOR_TEXT),
        ],
        default_size=8.6,
        default_zh=FONT_SERIF_ZH,
    )

    # Last Row: Fit Analysis & Caveat (merged)
    r_fit = tbl.rows[2 + len(meta_rows)]
    set_row_cant_split(r_fit)
    cf = r_fit.cells[0].merge(r_fit.cells[3])
    set_cell_width(cf, USABLE_WIDTH_CM)
    set_cell_margins(cf, top=55, bottom=60, left=110, right=110)
    set_cell_shading(cf, "FFFFFF")
    set_cell_borders(cf, bottom=rule_bot, left=outer_side, right=rule_thin)

    for b_i, bullet_txt in enumerate(fit_bullets):
        pf = cf.paragraphs[0] if b_i == 0 else cf.add_paragraph()
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.paragraph_format.left_indent = Cm(0.35)
        pf.paragraph_format.first_line_indent = Cm(-0.35)
        pf.paragraph_format.space_before = Pt(0 if b_i == 0 else 2.0)
        pf.paragraph_format.space_after = Pt(1.5 if (b_i < len(fit_bullets) - 1 or caveat) else 0)
        pf.paragraph_format.line_spacing = 1.18
        if b_i < len(fit_bullets) - 1 or caveat:
            pf.paragraph_format.keep_with_next = True
        prefix = "核心优势与契合点：" if b_i == 0 else "投稿建议："
        add_rich_runs(
            pf,
            [("• ", True, False, badge_color), (prefix, True, False, COLOR_TEXT), (bullet_txt, False, False, COLOR_TEXT)],
            default_size=8.9,
        )
    if caveat:
        pc = cf.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pc.paragraph_format.left_indent = Cm(0.35)
        pc.paragraph_format.first_line_indent = Cm(-0.35)
        pc.paragraph_format.space_before = Pt(2.0)
        pc.paragraph_format.space_after = Pt(0)
        pc.paragraph_format.line_spacing = 1.18
        add_rich_runs(
            pc,
            [("• ", True, False, COLOR_AMBER), ("注意事项：", True, False, COLOR_AMBER), (caveat, False, False, COLOR_TEXT)],
            default_size=8.9,
        )

    add_spacer(doc, after_pt=6.0)


def build_document() -> None:
    doc = Document()

    # A4 Portrait, 2.0 cm L/R, 1.9 cm T/B (tight crisp report layout)
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(2.0)
    sec.top_margin = Cm(1.9)
    sec.bottom_margin = Cm(1.85)
    sec.header_distance = Cm(0.95)
    sec.footer_distance = Cm(0.9)
    sec.different_first_page_header_footer = True

    # Running Header (Pages 2+)
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hdr_p.paragraph_format.space_after = Pt(2)
    r_hdr = hdr_p.add_run("OrthoEvo-MoE 论文选刊与快速发表方案（SCIE，IF < 3.0）")
    set_run_font(r_hdr, size_pt=8.2, italic=False, color=COLOR_MUTED, ascii_font=FONT_ASCII, zh_font=FONT_SANS_ZH)
    set_para_borders_shading(hdr_p, bottom=(4, HEX_RULE_LIGHT), space_pt=2)

    # Footers (First page & subsequent pages)
    for ftr in (sec.first_page_footer, sec.footer):
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_pre = fp.add_run("第 ")
        set_run_font(r_pre, size_pt=8.5, color=COLOR_MUTED, zh_font=FONT_SANS_ZH)
        add_page_field(fp, size_pt=8.5, color=COLOR_MUTED)
        r_suf = fp.add_run(" 页")
        set_run_font(r_suf, size_pt=8.5, color=COLOR_MUTED, zh_font=FONT_SANS_ZH)

    # -----------------------------------------------------------------------
    # Title Banner & Executive Profile Box (Page 1)
    # -----------------------------------------------------------------------
    p_kicker = doc.add_paragraph()
    p_kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_kicker.paragraph_format.space_before = Pt(2)
    p_kicker.paragraph_format.space_after = Pt(3)
    rk = p_kicker.add_run("SCIE 期刊遴选与投稿策略报告  |  数据更新至 2026 年 12 月")
    set_run_font(rk, size_pt=9.0, bold=True, color=COLOR_TEAL, ascii_font=FONT_SANS_ZH, zh_font=FONT_SANS_ZH)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(4)
    p_title.paragraph_format.line_spacing = 1.15
    rt = p_title.add_run("OrthoEvo-MoE 论文选刊与快速发表投稿方案")
    set_run_font(rt, size_pt=18.5, bold=True, color=COLOR_NAVY, ascii_font=FONT_SANS_ZH, zh_font=FONT_SANS_ZH)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(8)
    rs = p_sub.add_run("面向 IF < 3.0 的 3 本 OA 与 3 本非 OA SCIE 期刊深度对比、行动路线图与 Cover Letter 模板")
    set_run_font(rs, size_pt=10.2, color=COLOR_MUTED, ascii_font=FONT_ASCII, zh_font=FONT_SANS_ZH)

    # Executive Summary Box
    exec_tbl = doc.add_table(rows=1, cols=1)
    configure_fixed_table(exec_tbl, [USABLE_WIDTH_CM])
    clear_table_borders(exec_tbl)
    ec = exec_tbl.rows[0].cells[0]
    set_row_cant_split(exec_tbl.rows[0])
    set_cell_width(ec, USABLE_WIDTH_CM)
    set_cell_margins(ec, top=85, bottom=85, left=130, right=130)
    set_cell_shading(ec, HEX_NON_OA_BG)
    set_cell_borders(
        ec,
        top=(12, HEX_NAVY, "single"),
        bottom=(12, HEX_NAVY, "single"),
        left=(18, HEX_BLUE_ACCENT, "single"),
    )

    ep0 = ec.paragraphs[0]
    ep0.paragraph_format.space_before = Pt(0)
    ep0.paragraph_format.space_after = Pt(3.5)
    ep0.paragraph_format.line_spacing = 1.2
    add_rich_runs(
        ep0,
        [
            ("论文题目：", True, False, COLOR_NAVY),
            ("OrthoEvo-MoE: Low-Rank Orthogonal Expert Evolution with Hybrid Modality-Aware Routing for Multimodal Large Language Models", True, False, COLOR_TEXT),
        ],
        default_size=9.2,
    )

    ep1 = ec.add_paragraph()
    ep1.paragraph_format.space_before = Pt(0)
    ep1.paragraph_format.space_after = Pt(3.0)
    ep1.paragraph_format.line_spacing = 1.22
    add_rich_runs(
        ep1,
        [
            ("核心卖点：", True, False, COLOR_NAVY),
            ("提出低秩正交专家演化 MoE 框架，包含 3 个严格数学定理（Welch 下界可行性、跨模态梯度隔离与有效秩下界、EMA 收缩动力学）与完整证明；在受控合成实验及 Qwen2-VL-2B / LLaVA-1.5-7B 两大开源多模态大模型上完成 38 组多随机种子 A800 实验（7 个零 API 评判基准），消除专家子空间坍缩（63.99–64.00/64），正交化显存降低 >50,000×，训练/推理显存最多节省 49.6% / 23.8%，并附完整开源代码与 8 项单元测试。", False, False, COLOR_TEXT),
        ],
        default_size=9.0,
    )

    ep2 = ec.add_paragraph()
    ep2.paragraph_format.space_before = Pt(0)
    ep2.paragraph_format.space_after = Pt(0)
    ep2.paragraph_format.line_spacing = 1.22
    add_rich_runs(
        ep2,
        [
            ("选刊原则：", True, False, COLOR_NAVY),
            ("① 严格满足 SCIE 收录且 2025 JCR 影响因子（2026 年 6 月发布）< 3.0；② 非中科院 2023/2025 国际期刊预警名单；③ 在“尽快发表”前提下提供 ", False, False, COLOR_TEXT),
            ("3 本 OA（极速见刊）", True, False, COLOR_TEAL),
            (" 与 ", False, False, COLOR_TEXT),
            ("3 本非 OA 混合订阅制（0 元版面费）", True, False, COLOR_NAVY),
            (" 最优组合，并覆盖非 MDPI 备选方案。", False, False, COLOR_TEXT),
        ],
        default_size=9.0,
    )

    # -----------------------------------------------------------------------
    # Section 1: Quick Comparison Table
    # -----------------------------------------------------------------------
    add_section_heading(doc, "一、6 本推荐期刊核心指标速览表", space_before=11.0)

    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.space_before = Pt(0)
    p_intro.paragraph_format.space_after = Pt(4)
    p_intro.paragraph_format.line_spacing = 1.18
    p_intro.paragraph_format.keep_with_next = True
    add_rich_runs(
        p_intro,
        [("说明：表中影响因子采用 Clarivate JCR 2025 年度数据（2026 年 6 月更新），中科院分区参考 2025 年 3 月升级版。实际投稿前请以期刊官网最新 APC、模板及所在单位期刊目录为准。", False, False, COLOR_MUTED)],
        default_size=8.6,
    )

    cols = [1.20, 3.40, 1.15, 1.55, 1.15, 2.20, 2.85, 3.50]  # sum = 17.00 cm
    headers = ["序号", "期刊名称 (ISSN)", "类型", "出版社", "2025 IF", "中科院 / JCR", "审稿与见刊速度", "费用与推荐定位"]
    rows_data = [
        ("OA-1", "Electronics\n(2079-9292)", "OA", "MDPI", "2.9", "CS 4区\nJCR Q2", "初审中位数 14.8 天\n全程约 1–1.5 个月", "2,400 CHF\n极速首选（AI/系统契合）"),
        ("OA-2", "Applied Sciences\n(2076-3417)", "OA", "MDPI", "2.9", "4区\nJCR Q2", "初审中位数 16 天\n全程约 1–1.5 个月", "2,400 CHF\n极速双保险（体量稳妥）"),
        ("OA-3", "PeerJ Computer Science\n(2376-5992)", "OA", "PeerJ Inc.", "2.9", "CS 4区\nJCR Q2 / SJR Q1", "初审中位数 35 天\n全程约 2–3 个月", "2,370 USD\n非 MDPI 最优 OA 替代"),
        ("非OA-1", "Signal, Image and Video Processing (1863-1703)", "非 OA\n(混合)", "Springer\nNature", "2.7", "CS 4区\n5年 IF 2.5", "官方初审 4 天\n外审约 2–4 个月", "0 元（订阅模式）\n响应最快的传统非 OA"),
        ("非OA-2", "Neural Processing Letters\n(1370-4621)", "非 OA\n(混合)", "Springer\nNature", "2.8", "CS 4区\nScopus Q1", "官方初审 14 天\n外审约 3–5 个月", "0 元（订阅模式）\n理论+MoE/LoRA 对口"),
        ("非OA-3", "Multimedia Systems\n(0942-4962)", "非 OA\n(混合)", "Springer\nNature", "2.8", "CS 4区\nScopus Q1", "综合外审约 3 个月\nOnline First 见刊", "0 元（订阅模式）\n多模态基准与系统契合"),
    ]

    tbl = doc.add_table(rows=1 + len(rows_data), cols=len(headers))
    configure_fixed_table(tbl, cols)
    clear_table_borders(tbl)
    rule_heavy = (12, HEX_NAVY, "single")
    rule_mid = (6, HEX_RULE_MID, "single")
    rule_light = (4, HEX_RULE_LIGHT, "single")

    # Header
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for ci, htxt in enumerate(headers):
        cell = hdr_row.cells[ci]
        set_cell_width(cell, cols[ci])
        set_cell_margins(cell, top=60, bottom=60, left=42, right=42)
        set_cell_shading(cell, HEX_NAVY)
        set_cell_borders(cell, top=rule_heavy, bottom=rule_mid)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in (1, 7) else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        p.paragraph_format.keep_with_next = True
        r = p.add_run(htxt)
        set_run_font(r, size_pt=8.2, bold=True, color=COLOR_WHITE, ascii_font=FONT_SANS_ZH, zh_font=FONT_SANS_ZH)

    # Data rows
    for ri, rdata in enumerate(rows_data):
        row = tbl.rows[1 + ri]
        set_row_cant_split(row)
        is_last = ri == len(rows_data) - 1
        is_group_sep = ri == 3
        bg = HEX_OA_BG if ri < 3 else HEX_NON_OA_BG
        for ci, val in enumerate(rdata):
            cell = row.cells[ci]
            set_cell_width(cell, cols[ci])
            set_cell_margins(cell, top=52, bottom=52, left=42, right=42)
            set_cell_shading(cell, bg)
            set_cell_borders(
                cell,
                top=rule_mid if is_group_sep else (rule_light if ri > 0 else None),
                bottom=rule_heavy if is_last else None,
            )
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in (1, 7) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if not is_last:
                p.paragraph_format.keep_with_next = True
            col_color = COLOR_TEAL if (ci in (0, 2) and ri < 3) else (COLOR_NAVY if ci in (0, 2) else COLOR_TEXT)
            r = p.add_run(val)
            set_run_font(
                r,
                size_pt=8.0,
                bold=ci in (0, 2, 4),
                color=col_color,
                ascii_font=FONT_ASCII,
                zh_font=FONT_SERIF_ZH,
            )

    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(3)
    p_note.paragraph_format.space_after = Pt(4)
    p_note.paragraph_format.line_spacing = 1.15
    add_rich_runs(
        p_note,
        [
            ("注：", True, False, COLOR_MUTED),
            ("表中“非 OA”期刊均为 Springer Nature 混合订阅制（Hybrid）期刊；投稿录用后在签署版权协议阶段选择 ", False, False, COLOR_MUTED),
            ("Subscription（传统订阅模式）", True, False, COLOR_TEXT),
            (" 即可 0 元免费发表（无需支付可选 OA 的 APC 费用）。", False, False, COLOR_MUTED),
        ],
        default_size=8.3,
    )

    # -----------------------------------------------------------------------
    # Section 2: 3 OA Journals Detailed Cards
    # -----------------------------------------------------------------------
    add_section_heading(doc, "二、3 个 OA 期刊深度解析（极速见刊通道）", space_before=10.0)

    add_journal_card(
        doc,
        rank_label="OA-1",
        name="Electronics",
        publisher="MDPI",
        badge_text="极速首选",
        accent_hex=HEX_TEAL,
        tint_hex=HEX_OA_BG,
        meta_rows=[
            ("ISSN / 检索", "2079-9292  |  SCIE, EI, Scopus", "2025 影响因子", "2.9（5 年 IF 2.8，JCR Q2）"),
            ("中科院分区", "计算机科学 4 区（2025 升级版，非预警）", "出版周期", "半月刊（Continuous OA）"),
            ("官方审稿速度", "初审中位数 14.8 天；录用→见刊约 3 天", "版面费 (APC)", "2,400 CHF（约 1.9–2.0 万元）"),
        ],
        url="https://www.mdpi.com/journal/electronics",
        section_hint="Artificial Intelligence / Computer Science & Engineering",
        fit_bullets=[
            "对多模态大模型（MLLM）、高效微调（LoRA / MoE）以及系统级 GPU 显存与推理吞吐剖析（Table 5）接受度极高；审稿流程高度标准化，全程通常 1–1.5 个月完成录用并分配 DOI。",
            "官网提供完整 LaTeX 与 Word 模板；如检索到主题贴合的在征 Special Issue（如“Efficient Multimodal Foundation Models”或“Parameter-Efficient Fine-Tuning”），可进一步提升初审与分派编辑效率。",
        ],
        caveat="部分高校/单位对 MDPI 出版商存在内部限制或报销政策规定，投稿前务必核对本单位最新期刊认定与经费规定。",
    )

    add_journal_card(
        doc,
        rank_label="OA-2",
        name="Applied Sciences",
        publisher="MDPI",
        badge_text="极速双保险",
        accent_hex=HEX_TEAL,
        tint_hex=HEX_OA_BG,
        meta_rows=[
            ("ISSN / 检索", "2076-3417  |  SCIE, Scopus", "2025 影响因子", "2.9（JCR Q2）"),
            ("中科院分区", "4 区（2025 升级版，非预警）", "出版周期", "半月刊（Continuous OA）"),
            ("官方审稿速度", "初审中位数 16 天；录用→见刊 3 天", "版面费 (APC)", "2,400 CHF（约 1.9–2.0 万元）"),
        ],
        url="https://www.mdpi.com/journal/applsci",
        section_hint="Computing and Artificial Intelligence",
        fit_bullets=[
            "综合性工程应用期刊，发文体量大、审稿周期稳定；尤其青睐理论推导（Theorem 1–3 与 Welch 下界证明）与真实模型多基准实验（Qwen2-VL-2B & LLaVA-1.5-7B 38 组实验）并重的扎实工作。",
            "与 Electronics 并列极速 OA 第一梯队；若因主题栏目原因未进入 Electronics 外审，可无缝转投本刊并保持 1–1.5 个月见刊节奏。",
        ],
        caveat="同样隶属 MDPI 旗下，需提前确认单位对 MDPI 期刊的认定及 APC 报销要求；投稿时建议在 Cover Letter 突出代码可复现性与工程落地价值。",
    )

    add_journal_card(
        doc,
        rank_label="OA-3",
        name="PeerJ Computer Science",
        publisher="PeerJ Inc.",
        badge_text="非 MDPI 最优 OA",
        accent_hex=HEX_TEAL,
        tint_hex=HEX_OA_BG,
        meta_rows=[
            ("ISSN / 检索", "2376-5992  |  SCIE, Scopus, DBLP, PMC", "2025 影响因子", "2.9（JCR Q2，CiteScore 6.1）"),
            ("中科院分区", "计算机科学 4 区（2025 升级版，非预警）", "学科排名", "Scopus/SJR Q1（CS 领域口碑佳）"),
            ("官方审稿速度", "初审中位数 35 天；录用→见刊约 30 天", "版面费 (APC)", "2,370 USD（支持个人会员抵扣）"),
        ],
        url="https://peerj.com/computer-science/",
        section_hint="Artificial Intelligence / Computer Vision / Machine Learning",
        fit_bullets=[
            "非 MDPI 出版体系中综合口碑最好、速度最快的 SCIE OA 期刊之一（由 SAGE 参与支持），纯计算机领域学术编委审稿，在国内外高校普遍认可。",
            "录用标准明确聚焦“科学严谨性与可复现性（scientific soundness）”，而非刻意追求轰动效应。本论文具备 8 项单元测试（sanity_check.py）、完整训练/评测脚本及 3 随机种子配对 t 检验，天然符合其审稿偏好。",
        ],
        caveat="初审时间约比 MDPI 多 2–3 周，且对实验细节、数据来源与公开代码仓库链接核查较严格；建议提前清理并公开 GitHub 仓库再提交。",
    )

    # -----------------------------------------------------------------------
    # Section 3: 3 Non-OA Journals Detailed Cards
    # -----------------------------------------------------------------------
    add_section_heading(doc, "三、3 个非 OA 期刊深度解析（0 元版面费通道）", space_before=10.0)

    add_journal_card(
        doc,
        rank_label="非OA-1",
        name="Signal, Image and Video Processing (SIViP)",
        publisher="Springer Nature",
        badge_text="非 OA 响应最快",
        accent_hex=HEX_NAVY,
        tint_hex=HEX_NON_OA_BG,
        meta_rows=[
            ("ISSN / 检索", "1863-1703 / 1863-1711  |  SCIE, EI, Scopus", "2025 影响因子", "2.7（5 年 IF 2.5）"),
            ("中科院分区", "计算机科学 4 区（2025 升级版，非预警）", "OA 占比", "约 4%（96% 免费订阅发表）"),
            ("官方审稿速度", "初审中位数仅 4 天；外审全程约 2–4 个月", "版面费 (APC)", "0 元（选 Subscription 模式）"),
        ],
        url="https://link.springer.com/journal/11760",
        section_hint="Image/Video Understanding & Deep Learning Systems",
        fit_bullets=[
            "Springer 传统非 OA 期刊中编辑初审效率极高的代表（官方统计初审中位数 4 天，桌审分派迅速），适合在不支付版面费的前提下追求最快见刊。",
            "投稿时建议在引言与摘要中强化视觉-文本令牌不平衡下的视觉专家路由、7 大视觉问答基准（VQAv2 / GQA / TextVQA / POPE / MME / SQA-IMG / MMStar）及推理加速贡献。",
        ],
        caveat="偏重图像/视频信号与视觉处理视角；建议适当精简或把纯理论证明长推导放至附录/补充材料，避免正文显得偏纯 NLP。",
    )

    add_journal_card(
        doc,
        rank_label="非OA-2",
        name="Neural Processing Letters (NPL)",
        publisher="Springer Nature",
        badge_text="主题最对口",
        accent_hex=HEX_NAVY,
        tint_hex=HEX_NON_OA_BG,
        meta_rows=[
            ("ISSN / 检索", "1370-4621 / 1573-773X  |  SCIE, Scopus Q1", "2025 影响因子", "2.8（老牌神经网络期刊）"),
            ("中科院分区", "计算机科学 4 区（2025 升级版，非预警）", "创刊年份", "1994 年（声誉稳定）"),
            ("官方审稿速度", "初审中位数 14 天；外审全程约 3–5 个月", "版面费 (APC)", "0 元（选 Subscription 模式）"),
        ],
        url="https://link.springer.com/journal/11063",
        section_hint="Neural Network Architectures & Efficient Learning",
        fit_bullets=[
            "本清单中与 OrthoEvo-MoE 主题契合度最高的非 OA 期刊：长期收录神经网络架构设计、稀疏 MoE、参数高效微调（LoRA）、梯度冲突分析及理论收敛性证明。",
            "本论文的 Theorem 1–3（Welch 下界可行性、跨模态零梯度泄漏与有效秩保障、EMA 收缩逃逸动力学）配合成体系的合成验证（Fig. 2–3、Table 2），非常符合 NPL 审稿人的学术口味。",
        ],
        caveat="NPL 更强调简洁紧凑且论证严密的表达，外审轮次相对严谨，若急需 2 个月内拿到录用通知建议优先考虑 OA 梯队。",
    )

    add_journal_card(
        doc,
        rank_label="非OA-3",
        name="Multimedia Systems",
        publisher="Springer Nature",
        badge_text="多模态经典刊",
        accent_hex=HEX_NAVY,
        tint_hex=HEX_NON_OA_BG,
        meta_rows=[
            ("ISSN / 检索", "0942-4962 / 1432-1882  |  SCIE, Scopus Q1", "2025 影响因子", "2.8（5 年 IF 3.3，CiteScore 6.7）"),
            ("中科院分区", "计算机科学 4 区（2025 升级版，非预警）", "OA 占比", "约 2%（98% 免费订阅发表）"),
            ("参考审稿速度", "综合外审平均约 3 个月；Online First 见刊", "版面费 (APC)", "0 元（选 Subscription 模式）"),
        ],
        url="https://link.springer.com/journal/530",
        section_hint="Multimodal Systems & Vision-Language Intelligence",
        fit_bullets=[
            "多模态与多媒体系统老牌期刊（5 年 IF 3.3），非常契合本论文的视觉-语言跨模态融合架构、多基准全面评测以及系统级显存与解码吞吐优化（Table 3 & Table 5）。",
            "一旦录用即可通过 Springer Online First 先行上线并获取正式 DOI，利于学位答辩、项目结题或求职证明。",
        ],
        caveat="稿源集中度较高（近年中国学者占比较大），创新点与基线对比需写得充分透彻；投稿时明确对比 EvoMoE-LoRA 与 Static LoRA-MoE 的显存/方差优势有助于快速通过审稿。",
    )

    # Backup non-OA callout box
    bk_tbl = doc.add_table(rows=1, cols=1)
    configure_fixed_table(bk_tbl, [USABLE_WIDTH_CM])
    clear_table_borders(bk_tbl)
    bc = bk_tbl.rows[0].cells[0]
    set_row_cant_split(bk_tbl.rows[0])
    set_cell_width(bc, USABLE_WIDTH_CM)
    set_cell_margins(bc, top=60, bottom=60, left=110, right=110)
    set_cell_shading(bc, HEX_CALLOUT_BG)
    set_cell_borders(
        bc,
        top=(4, HEX_CALLOUT_BORDER, "single"),
        bottom=(4, HEX_CALLOUT_BORDER, "single"),
        left=(16, HEX_CALLOUT_BORDER, "single"),
        right=(4, HEX_CALLOUT_BORDER, "single"),
    )
    bp = bc.paragraphs[0]
    bp.paragraph_format.space_before = Pt(0)
    bp.paragraph_format.space_after = Pt(0)
    bp.paragraph_format.line_spacing = 1.2
    add_rich_runs(
        bp,
        [
            ("非 OA 替补备选（以防转投）：", True, False, COLOR_AMBER),
            ("若上述 3 本非 OA 均未送审或周期偏长，可顺序备选 ", False, False, COLOR_TEXT),
            ("Machine Vision and Applications", True, True, COLOR_TEXT),
            ("（Springer，ISSN 0932-8092，2025 IF 2.0，官方初审 30 天）与 ", False, False, COLOR_TEXT),
            ("Pattern Analysis and Applications", True, True, COLOR_TEXT),
            ("（Springer，ISSN 1433-7541，2025 IF 2.6，Scopus Q2），均支持免费订阅模式。", False, False, COLOR_TEXT),
        ],
        default_size=8.8,
    )

    # -----------------------------------------------------------------------
    # Section 4: Decision Roadmap & Pre-Submission Checklist
    # -----------------------------------------------------------------------
    add_section_heading(doc, "四、最优投稿路线图与投稿前核查清单", space_before=6.0)

    r_cols = [3.95, 4.65, 2.50, 5.90]  # sum = 17.00 cm
    r_hdr = ["决策场景", "推荐投递顺序", "预计录用周期", "关键操作策略"]
    r_rows = [
        ("场景 A：时间极紧且有经费\n（如毕业/结题考核）", "Electronics → Applied Sciences\n→ PeerJ CS", "1–1.5 个月\n（最快）", "直接投 Electronics；关注在征 Special Issue，按 MDPI LaTeX/Word 模板排版后提交。"),
        ("场景 B：单位不认 MDPI\n但仍需较快见刊", "PeerJ CS → SIViP\n（或 NPL）", "2–3 个月", "优先 PeerJ CS，突出开源代码、8 项单元测试与配对 t 检验，回应严谨性要求。"),
        ("场景 C：零版面费优先\n兼顾期刊口碑与效率", "SIViP（最快）/ NPL（最对口）\n→ Multimedia Systems", "2.5–4.5 个月", "追求最快初审选 SIViP；看重理论契合度选 NPL；协议阶段勾选 Subscription（非 OA）。"),
    ]

    rtbl = doc.add_table(rows=1 + len(r_rows), cols=4)
    configure_fixed_table(rtbl, r_cols)
    clear_table_borders(rtbl)
    rh = rtbl.rows[0]
    set_row_header(rh)
    set_row_cant_split(rh)
    for ci, htxt in enumerate(r_hdr):
        cell = rh.cells[ci]
        set_cell_width(cell, r_cols[ci])
        set_cell_margins(cell, top=42, bottom=42, left=55, right=55)
        set_cell_shading(cell, HEX_HDR_BG)
        set_cell_borders(cell, top=rule_heavy, bottom=rule_mid)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci == 2 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(htxt)
        set_run_font(r, size_pt=8.4, bold=True, color=COLOR_NAVY, ascii_font=FONT_SANS_ZH, zh_font=FONT_SANS_ZH)

    for ri, rvals in enumerate(r_rows):
        row = rtbl.rows[1 + ri]
        set_row_cant_split(row)
        is_last = ri == len(r_rows) - 1
        for ci, val in enumerate(rvals):
            cell = row.cells[ci]
            set_cell_width(cell, r_cols[ci])
            set_cell_margins(cell, top=38, bottom=38, left=55, right=55)
            set_cell_shading(cell, "FFFFFF" if ri % 2 == 0 else "F8FAFC")
            set_cell_borders(cell, top=rule_light if ri > 0 else None, bottom=rule_heavy if is_last else None)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci == 2 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if not is_last:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(val)
            set_run_font(r, size_pt=8.2, bold=(ci == 0), color=COLOR_NAVY if ci == 0 else COLOR_TEXT, zh_font=FONT_SERIF_ZH)

    # Checklist
    p_chk_title = doc.add_paragraph()
    p_chk_title.paragraph_format.space_before = Pt(6)
    p_chk_title.paragraph_format.space_after = Pt(2)
    p_chk_title.paragraph_format.keep_with_next = True
    add_rich_runs(p_chk_title, [("投稿前必查清单（Pre-Submission Checklist）", True, False, COLOR_NAVY)],
                  default_size=9.2, default_ascii=FONT_SANS_ZH, default_zh=FONT_SANS_ZH)

    checklist_items = [
        ("核查单位目录与经费政策：", "确认目标期刊不在本单位/学院内部不予认定或预警名单内（尤其针对 MDPI 系列），同时确认 OA APC 报销渠道或选择非 OA 订阅模式。"),
        ("实时复核 JCR 与 APC 数值：", "在 Clarivate JCR 与期刊官网再次核对最新 IF（确保 < 3.0）、APC 金额、版权协议选项及是否存在可加速的 Special Issue。"),
        ("替换论文占位符作者信息：", "当前仓库内 final.tex 与 final.docx 仍为占位作者（First / Second / Third Author），投稿前务必补充真实作者、单位、通讯邮箱、基金号与致谢。"),
        ("转换目标期刊官方模板：", "MDPI 期刊支持基于 final.tex / final.docx 转入官方模板；Springer Nature 期刊推荐使用 sn-jnl LaTeX 模板（单栏投稿更省心）。"),
        ("整理开源仓库与可复现说明：", "保留 GitHub 仓库中干净的核心脚本（orthoevo_moe.py、train_mllm_orthoevo.py、eval_and_profile.py、sanity_check.py 与 results/），在 Data/Code Availability 中附上正式链接。"),
    ]
    for title_part, body_part in checklist_items:
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pc.paragraph_format.left_indent = Cm(0.50)
        pc.paragraph_format.first_line_indent = Cm(-0.50)
        pc.paragraph_format.space_before = Pt(0.5)
        pc.paragraph_format.space_after = Pt(1.5)
        pc.paragraph_format.line_spacing = 1.14
        add_rich_runs(
            pc,
            [("☐  ", True, False, COLOR_TEAL), (title_part, True, False, COLOR_TEXT), (body_part, False, False, COLOR_TEXT)],
            default_size=8.4,
        )

    # -----------------------------------------------------------------------
    # Section 5: Ready-to-Use English Cover Letter Template
    # -----------------------------------------------------------------------
    add_section_heading(doc, "五、可直接套用的英文 Cover Letter 模板", space_before=7.0)

    p_cl_hint = doc.add_paragraph()
    p_cl_hint.paragraph_format.space_before = Pt(0)
    p_cl_hint.paragraph_format.space_after = Pt(3)
    p_cl_hint.paragraph_format.keep_with_next = True
    add_rich_runs(
        p_cl_hint,
        [("使用方法：将方括号 ", False, False, COLOR_MUTED), ("[...]", True, False, COLOR_BLUE, True),
         (" 替换为实际目标期刊名称、主编/编辑信息与作者署名即可直接提交。", False, False, COLOR_MUTED)],
        default_size=8.2,
    )

    cl_tbl = doc.add_table(rows=1, cols=1)
    configure_fixed_table(cl_tbl, [USABLE_WIDTH_CM])
    clear_table_borders(cl_tbl)
    clc = cl_tbl.rows[0].cells[0]
    set_row_cant_split(cl_tbl.rows[0])
    set_cell_width(clc, USABLE_WIDTH_CM)
    set_cell_margins(clc, top=65, bottom=65, left=120, right=120)
    set_cell_shading(clc, HEX_LETTER_BG)
    set_cell_borders(
        clc,
        top=(6, HEX_RULE_LIGHT, "single"),
        bottom=(6, HEX_RULE_LIGHT, "single"),
        left=(18, HEX_NAVY, "single"),
        right=(6, HEX_RULE_LIGHT, "single"),
    )

    letter_paras = [
        [("Dear ", False), ("[Editor-in-Chief Name / Editorial Board]", True, False, COLOR_BLUE), (",", False)],
        [("We are pleased to submit our original research manuscript entitled ", False),
         ("“OrthoEvo-MoE: Low-Rank Orthogonal Expert Evolution with Hybrid Modality-Aware Routing for Multimodal Large Language Models”", True, True),
         (" for consideration as a regular research article in ", False),
         ("[Target Journal Name]", True, False, COLOR_BLUE), (".", False)],
        [("Recent sparse Mixture-of-Experts (MoE) adaptation methods for Multimodal Large Language Models (MLLMs) face three coupled structural bottlenecks: (1) algebraic rank infeasibility and prohibitive Gram-matrix memory when orthogonalizing replicated full FFN experts; (2) exponential parameter contraction under passive single-seed EMA evolution; and (3) destructive cross-modal gradient interference under modality-agnostic routing. Our work addresses all three issues within a unified, parameter-efficient low-rank framework (", False),
         ("OrthoEvo-MoE", True), (") that integrates a Hybrid Modality-Aware Router, depth-invariant unified Gram subspace regularization, and a Two-Stage Dual-Seed evolution schedule.", False)],
        [("Key highlights of our manuscript include:", True)],
        [("  •  Formal theoretical guarantees (Theorems 1–3):", True),
         (" Welch-bound subspace feasibility, exact zero direct/final-layer cross-modal specialist gradient leakage with active effective-rank lower bounds via Weyl's inequality, and EMA contraction vs. two-stage divergence dynamics.", False)],
        [("  •  Comprehensive reproducible validation:", True),
         (" Controlled uncalibrated verification of Theorems 1–3 plus 38 multi-seed A800 GPU runs across Qwen2-VL-2B and LLaVA-1.5-7B over seven deterministic, zero-API-judge benchmarks (VQAv2, GQA, TextVQA, POPE, MME-Perception, ScienceQA-IMG, and MMStar).", False)],
        [("  •  Substantial efficiency and stability gains:", True),
         (" Near-exact effective-rank preservation (63.99–64.00/64 across 84–96 adapted FFN projections), >50,000× Gram-matrix memory reduction vs. full-FFN orthogonalization, up to 49.6% / 23.8% training/inference VRAM savings, up to 6.5× lower cross-seed variance than EvoMoE-LoRA on LLaVA-1.5-7B, and decoding speedup over existing MoE-LoRA baselines.", False)],
        [("  •  Full reproducibility:", True),
         (" PyTorch modules, 8 automated unit assertions, synthetic verification scripts, and complete training/evaluation pipelines are available at ", False),
         ("[GitHub Repository URL]", True, False, COLOR_BLUE), (".", False)],
        [("This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal or conference. All authors have approved the manuscript and declare no conflicts of interest. We believe its blend of formal analysis, rigorous multi-backbone empirical evaluation, and practical GPU efficiency will be of strong interest to the readership of ", False),
         ("[Target Journal Name]", True, False, COLOR_BLUE), (".", False)],
        [("Thank you for your time and consideration. We look forward to hearing from you.", False)],
        [("Sincerely,\n", False), ("[Corresponding Author Name]", True, False, COLOR_BLUE),
         ("  |  [Title / Affiliation]  |  [Email Address]  |  [Date]", False, False, COLOR_MUTED)],
    ]

    for lp_i, segs in enumerate(letter_paras):
        p = clc.paragraphs[0] if lp_i == 0 else clc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if lp_i in (0, 3, 4, 5, 6, 7, 10) else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.2 if lp_i in (3, 4, 5, 6) else (0 if lp_i == len(letter_paras) - 1 else 2.6))
        p.paragraph_format.line_spacing = 1.12
        add_rich_runs(p, segs, default_size=8.3, default_ascii=FONT_ASCII, default_zh=FONT_SERIF_ZH)

    doc.save(str(OUT_DOCX))
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes).")


if __name__ == "__main__":
    build_document()
