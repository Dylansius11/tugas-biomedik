"""Build the article (docx, tata letak template IJAIN) from paper/artikel/naskah.md.

Semua angka di naskah diambil langsung dari CSV di results/ lewat placeholder, jadi kalau analisis
dijalankan ulang, naskah ikut berubah dan tiap angka bisa dilacak ke berkasnya.

Usage:
    python paper/artikel/build_paper.py                 # tulis paper/artikel/out/artikel.docx
    python paper/artikel/build_paper.py --check         # hanya cek placeholder, sitasi, gambar

Sintaks naskah.md (lihat juga paper/artikel/README.md):
    front matter YAML di antara '---'          judul, penulis, afiliasi, abstrak dua bahasa, kata kunci
    # Judul / ## Subjudul                      Heading 1 / Heading 2, bernomor otomatis (1. / 1.1.)
    # Daftar Pustaka {-}                       heading tanpa nomor
    - butir                                    daftar berbutir
    {{exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f}}
                                               angka dari CSV; filter harus cocok tepat 1 baris
    [@kunci] atau [@a; @b]                     sitasi bernomor gaya IEEE dari referensi.yaml
    [[table: nama | judul tabel]]              tabel data dari CSV (lihat TABLES di bawah)
    Table: judul  + tabel pipa Markdown        tabel tulisan tangan
    [[figure: path/ke/gambar.png | keterangan | lebar_cm]]
    [[references]]                             daftar pustaka
    [TULIS: ...]                               bagian yang belum ditulis, disorot kuning
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
TEMPLATE = HERE / "template" / "template.docx"

# Tata letak diukur dari paper/artikel/TEMPLATE BIOMEDIK.pdf (template IJAIN, 1 Des 2026).
# Header dan footer mengikuti template (keputusan 8 Des 2026; sebelumnya dikosongkan). Garis pembatas hitam, bukan gradasi biru.
LAYOUT = {
    "font": "Times New Roman",
    "page_cm": (21.0, 29.7),
    "margin_cm": {"left": 3.0, "right": 2.4, "top": 2.5, "bottom": 2.5},   # teks 30 mm / 24 mm dari tepi
    "text_width_cm": 15.6,
    "title_pt": 17, "author_pt": 11, "affil_pt": 9, "corr_pt": 7,
    "info_pt": 7, "abstract_pt": 10, "license_pt": 8.5,
    "info_col_cm": 4.1, "gap_col_cm": 0.5, "abstract_col_cm": 11.0,           # kolom INFO ARTIKEL | celah | ABSTRAK (diukur dari template)
    "rule_rgb": "000000", "rule_eighths": 8, "box_fill": "F2F2F2", "box_bottom_eighths": 8,
    "body_pt": 11, "first_indent_cm": 0.5, "para_after_pt": 6,
    "h1_pt": 12, "h2_pt": 11,
    "bullet_left_cm": 1.13, "bullet_hang_cm": 0.63,
    "caption_pt": 10, "table_pt": 9,
    "ref_pt": 10, "ref_hang_cm": 0.64,
    "hf_pt": 9, "hf_distance_cm": 1.27,
    "journal": "International Journal of Advances in Intelligent Informatics", "issn": "ISSN 2442-6571",
    "volume": "Vol. xx, No. xx, December 2026, pp. xx-xx", "site": "http://ijain.org", "mail": "ijain@uad.ac.id",
}
LABELS = {
    "id": {"table": "Tabel", "figure": "Gambar", "info": "INFO ARTIKEL", "history": "Riwayat artikel",
           "dates": ("Diterima", "Direvisi", "Disetujui"), "kw": "Kata kunci", "abstract": "ABSTRAK",
           "license": "Artikel ini bersifat akses terbuka di bawah lisensi CC–BY-SA.",
           "corr": "* penulis korespondensi", "yes": "ya", "no": "tidak"},
    "en": {"table": "Table", "figure": "Fig.", "info": "ARTICLE INFO", "history": "Article history",
           "dates": ("Received", "Revised", "Accepted"), "kw": "Keywords", "abstract": "ABSTRACT",
           "license": "This is an open access article under the CC–BY-SA license.",
           "corr": "* corresponding author", "yes": "yes", "no": "no"},
}
STYLE_NAMES = {"h1": "Heading 1", "h2": "Heading 2", "h5": "Heading 5", "fig_caption": "figure caption",
               "table_head": "table head", "references": "references", "bullet": "bullet list"}

PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}")
CITE = re.compile(r"\[(@[^\]]+)\]")
TODO = re.compile(r"\[TULIS:[^\]]*\]")
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[TULIS:[^\]]*\])")

# diisi oleh build() dari front matter
FMT = {"decimal": ".", "lang": "id"}


# ---------- angka ----------

def dec(s: str) -> str:
    return s.replace(".", FMT["decimal"]) if FMT["decimal"] != "." else s


def _cast(v: str):
    v = v.strip()
    for typ in (int, float):
        try:
            return typ(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


CONFIG = ROOT / "configs" / "default.yaml"


def lookup_cfg(spec: str, decimal: str = ".") -> str:
    """'cfg:train.max_epochs' atau 'cfg:exp2.strong_aug.scale.0 | .2f' -> nilai dari configs/default.yaml."""
    parts = [p.strip() for p in spec[len("cfg:"):].split("|")]
    v = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    for key in parts[0].split("."):
        try:
            v = v[int(key)] if isinstance(v, list) else v[key]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ValueError(f"kunci config tidak ada: {parts[0]}") from None
    if isinstance(v, (dict, list)):
        raise ValueError(f"{parts[0]} bukan satu nilai, tambahkan kunci/indeks")
    out = format(v, parts[1]) if len(parts) > 1 else str(v)
    if isinstance(v, int) and len(parts) == 1 and abs(v) >= 10000:
        out = f"{v:,}".replace(",", " ")
        out = out.replace(" ", "." if decimal == "," else ",")
    return out.replace(".", decimal) if decimal != "." and not (isinstance(v, int) and abs(v) >= 10000) else out


def lookup(spec: str, decimal: str = ".") -> str:
    """'exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f' -> '0.055'."""
    if spec.strip().startswith("cfg:"):
        return lookup_cfg(spec.strip(), decimal)
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) not in (3, 4):
        raise ValueError(f"placeholder harus 'tabel | filter | kolom [| format]': {{{{{spec}}}}}")
    table, filt, col = parts[:3]
    fmt = parts[3] if len(parts) == 4 else ""
    path = RESULTS / f"{table}.csv"
    if not path.exists():
        raise ValueError(f"tabel tidak ada: {path.relative_to(ROOT)}")
    df = pd.read_csv(path)
    if filt:
        for cond in filt.split(","):
            key, val = (s.strip() for s in cond.split("="))
            if key not in df.columns:
                raise ValueError(f"kolom filter '{key}' tidak ada di {table}")
            v = _cast(val)
            df = df[df[key] == v] if isinstance(v, (int, float)) and not isinstance(v, bool) \
                else df[df[key].astype(str) == str(v)]
    if len(df) != 1:
        raise ValueError(f"{{{{{spec}}}}} cocok {len(df)} baris, harus tepat 1")
    if col not in df.columns:
        raise ValueError(f"kolom '{col}' tidak ada di {table}")
    v = df.iloc[0][col]
    if fmt and isinstance(v, str):  # kolom campuran (mis. auroc berisi teks di baris lain)
        try:
            v = float(v)
        except ValueError:
            raise ValueError(f"{{{{{spec}}}}} berisi teks '{v}', bukan angka") from None
    out = format(v, fmt) if fmt else str(v)
    return out.replace(".", decimal) if decimal != "." else out


# ---------- tabel data ----------

SRC = {"darwin": "Darwin", "montgomery": "Montgomery", "shenzhen": "Shenzhen"}


def _f(x: float, nd: int = 3, sign: bool = False) -> str:
    return dec(f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-", "−")


def _p(p: float) -> str:
    return "< " + dec("0.001") if p < 0.001 else dec(f"{p:.3f}")


def _yn(b: bool) -> str:
    return LABELS[FMT["lang"]]["yes" if b else "no"]


def _diff_rows(df: pd.DataFrame, arm_col: str) -> list[list[str]]:
    return [[SRC[r.foreign_source], getattr(r, arm_col),
             f"{_f(r.mean_diff_dice, sign=True)} [{_f(r.ci_low)}; {_f(r.ci_high)}]", _p(r.p_holm), _yn(r.meaningful)]
            for r in df.itertuples()]


def table_exp1_scenarios():
    """Percobaan 1 (benchmark): selisih Dice S1–S3 vs S0 per sumber asing."""
    df = pd.read_csv(RESULTS / "tables" / "T2_scenarios.csv")
    return ["Sumber asing", "Skenario", "Δ Dice vs S0 [IK 95%]", "p Holm", "Bermakna"], _diff_rows(df, "scenario")


def table_gap():
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T1_gap.csv")
    head = ["Sumber asing", "Lengan", "Median Dice dalam sumber", "Median Dice sumber asing", "Celah",
            "Gagal (%)", "Median HD95 (piksel)"]
    rows = [[SRC[r.foreign_source], r.scenario, _f(r.in_source_median_dice), _f(r.foreign_median_dice),
             _f(r.generalization_gap), _f(r.foreign_failure_rate_pct, 1), _f(r.foreign_median_hd95, 1)]
            for r in df.itertuples()]
    return head, rows


def table_arms():
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T2_arms.csv")
    return ["Sumber asing", "Lengan", "Δ Dice vs E0 [IK 95%]", "p Holm", "Bermakna"], _diff_rows(df, "arm")


def table_readiness():
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T6_readiness.csv")
    df = df[(df["group"] == "foreign") & df["alarm"].isin(["A1", "A2"])]
    head = ["Alarm", "Lengan", "Keputusan benar (dari 3 sumber asing)"]
    rows = [[a, s, f"{int(g['match'].sum())} / {len(g)}"] for (a, s), g in df.groupby(["alarm", "scenario"])]
    return head, rows


def table_sensitivity():
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T10_sensitivity_flagged.csv")
    df = df[df["n_flagged_foreign"] > 0]
    head = ["Sumber asing", "Lengan", "Citra ditandai", "Gagal, semua citra (%)", "Gagal, tanpa citra ditandai (%)",
            "Label kesiapan"]
    rows = [[SRC[r.foreign_source], r.scenario, str(r.n_flagged_foreign), _f(r.failure_rate_pct_all, 2),
             _f(r.failure_rate_pct_without_flagged, 2),
             r.truth_label_all if not r.label_changed else f"{r.truth_label_all} → {r.truth_label_without_flagged}"]
            for r in df.itertuples()]
    return head, rows


TABLES = {"exp1_scenarios": table_exp1_scenarios, "gap": table_gap, "arms": table_arms,
          "readiness": table_readiness, "sensitivity": table_sensitivity}


# ---------- parsing naskah ----------

@dataclass
class Doc:
    meta: dict
    blocks: list[tuple]
    cites: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    todos: int = 0


def parse(text: str) -> Doc:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    meta = yaml.safe_load(m.group(1)) if m else {}
    body = text[m.end():] if m else text
    blocks: list[tuple] = []
    lines = body.splitlines()
    i, para = 0, []

    def flush():
        if para:
            blocks.append(("p", " ".join(s.strip() for s in para)))
            para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip() or ln.lstrip().startswith("<!--"):
            flush()
            if ln.lstrip().startswith("<!--"):  # komentar penulis, lewati sampai -->
                while "-->" not in lines[i]:
                    i += 1
        elif hm := re.match(r"^(#{1,2})\s+(.*?)(\s*\{-\})?$", ln):
            flush()
            kind = "h5" if hm.group(3) else f"h{len(hm.group(1))}"
            blocks.append((kind, hm.group(2)))
        elif ln.lstrip().startswith("- "):
            flush()
            blocks.append(("bullet", ln.lstrip()[2:]))
        elif dm := re.match(r"^\[\[(table|figure):\s*(.*)\]\]$", ln.strip()):
            flush()
            blocks.append((dm.group(1), [s.strip() for s in dm.group(2).split("|")]))
        elif ln.strip() == "[[references]]":
            flush()
            blocks.append(("references",))
        elif ln.startswith("Table:"):
            flush()
            caption, rows = ln[len("Table:"):].strip(), []
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                # '\|' di dalam sel (mis. placeholder {{a \| b \| c}}) bukan pemisah kolom
                cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", lines[i].strip()[1:-1])]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("mdtable", caption, rows))
            continue
        else:
            para.append(ln)
        i += 1
    flush()
    return Doc(meta=meta, blocks=blocks)


def resolve_text(doc: Doc, text: str) -> str:
    """Isi placeholder angka dan ubah sitasi jadi [n]. Kesalahan dikumpulkan, tidak langsung berhenti."""
    def num(m):
        try:
            out = lookup(m.group(1), doc.meta.get("decimal", "."))
            return "−" + out[1:] if out.startswith("-") else out  # tanda minus, bukan tanda hubung
        except (ValueError, KeyError) as e:
            doc.errors.append(str(e))
            return "[??]"

    def cite(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in doc.meta["_refs"]:
                doc.errors.append(f"referensi tidak ada di referensi.yaml: {k}")
                nums.append("?")
                continue
            if k not in doc.cites:
                doc.cites.append(k)
            nums.append(str(doc.cites.index(k) + 1))
        return "[" + ", ".join(nums) + "]"

    text = PLACEHOLDER.sub(num, text)
    text = CITE.sub(cite, text)
    doc.todos += len(TODO.findall(text))
    return text


# ---------- penulisan docx ----------

def _cell_borders(cell, **edges) -> None:
    """edges: top/bottom/left/right = ukuran garis dalam 1/8 pt (0 = tanpa garis), atau (ukuran, "RRGGBB")."""
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, sz in edges.items():
        for old in borders.findall(qn(f"w:{edge}")):  # ganti, jangan dobel
            borders.remove(old)
        sz, color = sz if isinstance(sz, tuple) else (sz, "000000")
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:color"), color)
        borders.append(el)
    order = {"top": 0, "left": 1, "bottom": 2, "right": 3}  # urutan skema OOXML
    kids = sorted(list(borders), key=lambda e: order[e.tag.split("}")[1]])
    for k in kids:
        borders.remove(k)
    for k in kids:
        borders.append(k)


def _cell_shade(cell, fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _cell_margins(cell, left_cm: float = 0.0, right_cm: float = 0.0) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for edge, cm in (("left", left_cm), ("right", right_cm)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), str(int(cm * 567)))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)


class Writer:
    def __init__(self, use_template: bool):
        L = LAYOUT
        self.use_template = use_template
        self.lab = LABELS[FMT["lang"]]
        self.d = Document(str(TEMPLATE)) if use_template else Document()
        self.h1 = self.h2 = self.fig = self.tab = 0
        if use_template:
            body = self.d.element.body
            for el in list(body):
                if el.tag != qn("w:sectPr"):
                    body.remove(el)
            return
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Cm(L["page_cm"][0]), Cm(L["page_cm"][1])
        for side, v in L["margin_cm"].items():
            setattr(sec, f"{side}_margin", Cm(v))
        sec.header_distance = sec.footer_distance = Cm(L["hf_distance_cm"])
        normal = self.d.styles["Normal"]
        normal.font.name, normal.font.size = L["font"], Pt(L["body_pt"])
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), L["font"])
        pf = normal.paragraph_format
        pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(0), 1.0

    def header_footer(self, meta: dict):
        """Header dan footer seperti template IJAIN: halaman 1 berbeda dari halaman lain; garis pembatas hitam."""
        from docx.enum.text import WD_TAB_ALIGNMENT
        L = LAYOUT
        sec = self.d.sections[0]
        sec.different_first_page_header_footer = True
        mid, right = Cm(L["text_width_cm"] / 2), Cm(L["text_width_cm"])
        normal = self.d.styles["Normal"]

        def line(container, first=False):
            p = container.paragraphs[0] if first and not container.paragraphs[0].text and len(container.paragraphs) == 1 else container.add_paragraph()
            p.style = normal
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
            return p

        def add(p, text, italic=False, bold=False):
            r = p.add_run(text)
            r.font.size, r.font.italic, r.font.bold = Pt(L["hf_pt"]), italic, bold
            return r

        def page_no(p):
            r = add(p, "", bold=True)
            for kind, txt in (("begin", None), (None, " PAGE "), ("end", None)):
                if kind:
                    el = OxmlElement("w:fldChar")
                    el.set(qn("w:fldCharType"), kind)
                else:
                    el = OxmlElement("w:instrText")
                    el.set(qn("xml:space"), "preserve")
                    el.text = txt
                r._r.append(el)

        def border(p, edge):
            pPr = p._p.get_or_add_pPr()
            bdr = OxmlElement("w:pBdr")
            el = OxmlElement(f"w:{edge}")
            for k, v in (("val", "single"), ("sz", "8"), ("space", "3"), ("color", "000000")):
                el.set(qn(f"w:{k}"), v)
            bdr.append(el)
            pPr.insert_element_before(bdr, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
                                      "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi",
                                      "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing",
                                      "w:mirrorIndents", "w:suppressOverlap", "w:jc", "w:textDirection",
                                      "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle",
                                      "w:rPr", "w:sectPr", "w:pPrChange")

        # halaman 1: nama jurnal + ISSN, lalu volume + nomor halaman
        h = sec.first_page_header
        p1 = line(h, True)
        p1.paragraph_format.tab_stops.add_tab_stop(right, WD_TAB_ALIGNMENT.RIGHT)
        add(p1, L["journal"]); add(p1, "	" + L["issn"])
        p2 = line(h)
        p2.paragraph_format.tab_stops.add_tab_stop(right, WD_TAB_ALIGNMENT.RIGHT)
        add(p2, L["volume"]); add(p2, "	"); page_no(p2)
        border(p2, "bottom")
        f = sec.first_page_footer
        pf_ = line(f, True)
        pf_.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        add(pf_, f"{L['site']}      {L['mail']}")
        # halaman berikutnya: nomor halaman kiri, nama jurnal tengah, ISSN kanan, volume miring di bawahnya
        h = sec.header
        q1 = line(h, True)
        q1.paragraph_format.tab_stops.add_tab_stop(mid, WD_TAB_ALIGNMENT.CENTER)
        q1.paragraph_format.tab_stops.add_tab_stop(right, WD_TAB_ALIGNMENT.RIGHT)
        page_no(q1); add(q1, "	" + L["journal"] + "	" + L["issn"])
        q2 = line(h)
        q2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add(q2, L["volume"], italic=True)
        border(q2, "bottom")
        f = sec.footer
        qf = line(f, True)
        qf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        short = meta.get("judul_singkat") or meta["title"]
        first = meta["authors"][0]["name"].split()[-1]
        add(qf, f"{first} et.al ({short})", italic=True)
        border(qf, "top")

    def style(self, key: str):
        if not self.use_template:
            return None
        try:
            return self.d.styles[STYLE_NAMES[key]]
        except KeyError:
            return None

    def runs(self, par, text: str, size: float | None = None, bold: bool = False, italic: bool = False):
        for part in INLINE.split(text):
            if not part:
                continue
            if part.startswith("[TULIS:"):
                r = par.add_run(part)
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif part.startswith("**"):
                r = par.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("*"):
                r = par.add_run(part[1:-1])
                r.italic = True
            else:
                r = par.add_run(part)
            if bold:
                r.bold = True
            if italic:
                r.italic = True
            if size and not self.use_template:
                r.font.size = Pt(size)
                r.font.name = LAYOUT["font"]

    def para(self, text: str, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False,
             before=0.0, after=0.0, indent=None, style=None, container=None):
        p = (container or self.d).add_paragraph(style=style)
        if style is None or not self.use_template:
            p.alignment = align
            p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
            if indent is not None:
                p.paragraph_format.first_line_indent = Cm(indent)
        self.runs(p, text, size, bold, italic)
        return p

    def body(self, text: str):
        self.para(text, size=LAYOUT["body_pt"], indent=LAYOUT["first_indent_cm"], after=LAYOUT["para_after_pt"])

    def bullet(self, text: str):
        st = self.style("bullet")
        p = self.para(("" if st else "•\t") + text, size=LAYOUT["body_pt"], after=3, style=st)
        if not st:
            pf = p.paragraph_format
            pf.left_indent, pf.first_line_indent = Cm(LAYOUT["bullet_left_cm"]), Cm(-LAYOUT["bullet_hang_cm"])
            pf.tab_stops.add_tab_stop(Cm(LAYOUT["bullet_left_cm"]))

    def heading(self, kind: str, text: str):
        st = self.style(kind)
        if kind == "h1":
            self.h1, self.h2 = self.h1 + 1, 0
            label = text if st else f"{self.h1}.\t{text}"
        elif kind == "h2":
            self.h2 += 1
            label = text if st else f"{self.h1}.{self.h2}.\t{text}"
        else:
            label = text
        size = LAYOUT["h2_pt"] if kind == "h2" else LAYOUT["h1_pt"]
        p = self.para(label, size=size, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT,
                      before=12 if kind != "h2" else 6, after=3, style=st)
        pf = p.paragraph_format
        pf.keep_with_next = True
        if not st and kind != "h5":
            pf.tab_stops.add_tab_stop(Cm(0.63 if kind == "h1" else 0.9))

    def table(self, caption: str, head: list[str], rows: list[list[str]]):
        L = LAYOUT
        self.tab += 1
        cap = self.para(f"{self.lab['table']} {self.tab}. {caption}", size=L["caption_pt"],
                        align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, style=self.style("table_head"))
        cap.paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1 + len(rows), cols=len(head))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_i, cells in enumerate([head, *rows]):
            for c_i, val in enumerate(cells):
                cell = t.cell(r_i, c_i)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_i else WD_ALIGN_PARAGRAPH.LEFT
                self.runs(p, val, L["table_pt"], bold=(r_i == 0))
                # gaya tabel ilmiah: garis atas, garis bawah judul kolom, garis penutup
                _cell_borders(cell, left=0, right=0,
                              top=8 if r_i == 0 else 0,
                              bottom=4 if r_i == 0 else (8 if r_i == len(rows) else 0))
        self.para("", after=L["para_after_pt"])

    def figure(self, path: Path, caption: str, width_cm: float):
        L = LAYOUT
        self.fig += 1
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(min(width_cm, L["text_width_cm"])))
        self.para(f"{self.lab['figure']} {self.fig}. {caption}", size=L["caption_pt"],
                  align=WD_ALIGN_PARAGRAPH.CENTER, after=8, style=self.style("fig_caption"))

    def front(self, meta: dict, abstracts: list[tuple[str, str, list[str]]]):
        """abstracts: [(judul kotak, teks, kata kunci), ...] — Indonesia dulu, lalu Inggris."""
        L, lab = LAYOUT, self.lab
        left = WD_ALIGN_PARAGRAPH.LEFT
        self.para(meta["title"], size=L["title_pt"], align=left, after=10)
        p = self.d.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        for i, a in enumerate(meta["authors"]):
            self.runs(p, ("" if i == 0 else ", ") + a["name"], L["author_pt"])
            sup = p.add_run(f" {a['aff']},{i + 1}" + (",*" if a.get("corresponding") else ""))
            sup.font.superscript, sup.font.size = True, Pt(L["author_pt"])
        for key, aff in meta["affiliations"].items():
            q = self.para("", align=left)
            r = q.add_run(key)
            r.font.superscript, r.font.size = True, Pt(L["affil_pt"])
            self.runs(q, f" {aff}", L["affil_pt"])
        q = self.para("", align=left)
        for i, a in enumerate(meta["authors"]):
            r = q.add_run(("; " if i else "") + str(i + 1))
            r.font.superscript, r.font.size = True, Pt(L["affil_pt"])
            self.runs(q, f" {a.get('email', '[TULIS: email]')}" + ("*" if a.get("corresponding") else ""), L["affil_pt"])
        self.para(lab["corr"], size=L["corr_pt"], align=left, after=10)

        # Kotak INFO ARTIKEL | ABSTRAK mengikuti template: garis biru muda 2 pt di atas dan di bawah judul kolom,
        # kolom abstrak berlatar abu-abu F2F2F2 dengan garis hitam 1 pt di bawah, celah 0,5 cm di antara kolom.
        t = self.d.add_table(rows=2, cols=3)
        t.autofit = False
        widths = (L["info_col_cm"], L["gap_col_cm"], L["abstract_col_cm"])
        for col, w_ in zip(t.columns, widths):  # tblGrid juga diisi, supaya Word dan LibreOffice memakai lebar yang sama
            col.width = Cm(w_)
        tblPr = t._tbl.tblPr
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblPr.insert_element_before(lay, "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription", "w:tblPrChange")
        for row in t.rows:
            for c, w_ in zip(row.cells, widths):
                c.width = Cm(w_)
        blue = (L["rule_eighths"], L["rule_rgb"])
        (h_info, h_gap, h_abs), (b_info, b_gap, b_abs) = t.rows[0].cells, t.rows[1].cells
        for c in t.rows[0].cells + t.rows[1].cells:
            _cell_borders(c, left=0, right=0, top=0, bottom=0)
        _cell_borders(h_info, top=blue, bottom=blue)
        _cell_borders(h_gap, top=blue)
        _cell_borders(h_abs, top=blue, bottom=blue)
        _cell_borders(b_info, bottom=blue)
        _cell_borders(b_gap, bottom=blue)
        _cell_borders(b_abs, bottom=(L["box_bottom_eighths"], "000000"))
        _cell_shade(b_abs, L["box_fill"])
        _cell_margins(b_abs, 0.3, 0.3)
        self.runs(h_info.paragraphs[0], lab["info"], L["abstract_pt"] - 1)
        h_info.paragraphs[0].paragraph_format.space_before = Pt(8)
        h_info.paragraphs[0].paragraph_format.space_after = Pt(8)
        self.runs(h_abs.paragraphs[0], abstracts[0][0], L["abstract_pt"])
        h_abs.paragraphs[0].paragraph_format.space_before = Pt(8)
        h_abs.paragraphs[0].paragraph_format.space_after = Pt(8)
        _cell_margins(h_abs, 0.3, 0.3)
        self.para(lab["history"], size=L["info_pt"], bold=True, align=left, before=8, container=b_info)
        for d in lab["dates"]:
            self.para(d, size=L["info_pt"], align=left, container=b_info)
        for n, (head, text, kws) in enumerate(abstracts):
            if n:  # judul kotak abstrak tambahan (bila ada)
                self.para(head, size=L["abstract_pt"], align=left, before=8, after=2, container=b_abs)
            for chunk in text.strip().split("\n\n"):
                self.para(chunk.replace("\n", " "), size=L["abstract_pt"], before=6 if n == 0 else 2, container=b_abs)
            self.para(lab["kw"] if n == 0 else LABELS["en"]["kw"], size=L["info_pt"], bold=True, align=left, before=10, container=b_info)
            for k in kws:
                self.para(k, size=L["info_pt"], align=left, container=b_info)
        self.para(lab["license"], size=L["license_pt"], align=WD_ALIGN_PARAGRAPH.RIGHT, before=8, container=b_abs)
        # paragraf kosong bawaan sel yang tidak terpakai dirapikan agar tidak menambah tinggi
        for c in (b_info, b_abs):
            first = c.paragraphs[0]
            if not first.text.strip():
                first._element.getparent().remove(first._element)
        self.para("", after=6)

    def references(self, doc: Doc):
        L = LAYOUT
        for i, key in enumerate(doc.cites, 1):
            p = self.para(f"[{i}]\t{doc.meta['_refs'][key]}", size=L["ref_pt"], align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                          after=3, style=self.style("references"))
            if not self.use_template:
                pf = p.paragraph_format
                pf.left_indent, pf.first_line_indent = Cm(L["ref_hang_cm"]), Cm(-L["ref_hang_cm"])
                pf.tab_stops.add_tab_stop(Cm(L["ref_hang_cm"]))


def build(naskah: Path, refs_path: Path, out: Path | None, use_template: bool | None = None) -> Doc:
    doc = parse(naskah.read_text(encoding="utf-8"))
    doc.meta["_refs"] = yaml.safe_load(refs_path.read_text(encoding="utf-8")) or {}
    FMT["decimal"], FMT["lang"] = doc.meta.get("decimal", "."), doc.meta.get("lang", "id")
    use_template = TEMPLATE.exists() if use_template is None else use_template
    w = Writer(use_template)
    m = doc.meta
    abstracts = [(LABELS["id"]["abstract"], resolve_text(doc, m.get("abstrak", "")), m.get("kata_kunci", []))]
    if m.get("abstract"):
        abstracts.append((LABELS["en"]["abstract"], resolve_text(doc, m["abstract"]), m.get("keywords", [])))
    w.front(m, abstracts)
    if not use_template:
        w.header_footer(m)
    for b in doc.blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h5"):
            w.heading(kind, b[1])
        elif kind == "p":
            w.body(resolve_text(doc, b[1]))
        elif kind == "bullet":
            w.bullet(resolve_text(doc, b[1]))
        elif kind == "table":
            name = b[1][0]
            caption = b[1][1] if len(b[1]) > 1 else name
            if name not in TABLES:
                doc.errors.append(f"tabel data tidak dikenal: {name} (pilihan: {', '.join(TABLES)})")
                continue
            w.table(resolve_text(doc, caption), *TABLES[name]())
        elif kind == "mdtable":
            rows = [[resolve_text(doc, c) for c in r] for r in b[2]]
            w.table(resolve_text(doc, b[1]), rows[0], rows[1:])
        elif kind == "figure":
            path = ROOT / b[1][0]
            if not path.exists():
                doc.errors.append(f"gambar tidak ada: {b[1][0]}")
                continue
            w.figure(path, resolve_text(doc, b[1][1]), float(b[1][2]) if len(b[1]) > 2 else LAYOUT["text_width_cm"])
        elif kind == "references":
            w.references(doc)
    unused = sorted(set(doc.meta["_refs"]) - set(doc.cites))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        w.d.save(str(out))
    print(f"template: {'asli (' + str(TEMPLATE.relative_to(ROOT)) + ')' if use_template else 'tata letak IJAIN (LAYOUT)'}")
    print(f"{w.h1} bab, {w.tab} tabel, {w.fig} gambar, {len(doc.cites)} referensi dikutip, "
          f"{len(unused)} tidak dikutip ({', '.join(unused) or '-'}), {doc.todos} bagian [TULIS] tersisa")
    for e in doc.errors:
        print("  KESALAHAN:", e)
    if out is not None:
        print(f"ditulis: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--naskah", type=Path, default=HERE / "naskah.md")
    ap.add_argument("--refs", type=Path, default=HERE / "referensi.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "artikel.docx")
    ap.add_argument("--check", action="store_true", help="Cek saja, tidak menulis docx")
    a = ap.parse_args()
    doc = build(a.naskah, a.refs, None if a.check else a.out)
    sys.exit(1 if doc.errors else 0)


if __name__ == "__main__":
    main()
