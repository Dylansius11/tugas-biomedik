"""Build the article (docx, IJAIN-style template) from paper/artikel/naskah.md.

Semua angka di naskah diambil langsung dari CSV di results/ lewat placeholder, jadi kalau analisis
dijalankan ulang, naskah ikut berubah dan tiap angka bisa dilacak ke berkasnya.

Usage:
    python paper/artikel/build_paper.py                 # tulis paper/artikel/out/artikel.docx
    python paper/artikel/build_paper.py --check         # hanya cek placeholder, sitasi, gambar

Sintaks naskah.md (lihat juga paper/artikel/README.md):
    front matter YAML di antara '---'          judul, penulis, afiliasi, abstrak, kata kunci
    # Judul / ## Subjudul                      Heading 1 / Heading 2, bernomor otomatis
    # Acknowledgment {-}                       heading tanpa nomor (gaya Heading 5 template)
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

# Format cadangan bila template.docx asli belum ada. Ukuran huruf dari ekspor Markdown template;
# yang ditandai "TEBAKAN" belum tertulis di ekspor itu dan harus dicocokkan dengan .docx asli.
FALLBACK = {
    "font": "Times New Roman",
    "title_pt": 17, "author_pt": 11, "affil_pt": 9, "abstract_pt": 10, "h1_pt": 11, "caption_pt": 10,
    "body_pt": 10,            # TEBAKAN (IEEE: 10 pt)
    "h2_pt": 10,              # TEBAKAN
    "table_pt": 9,            # TEBAKAN
    "ref_pt": 9,              # TEBAKAN
    "margin_cm": 2.0,         # TEBAKAN, A4 sudah pasti
    "text_width_cm": 17.0,    # 21,0 − 2 × margin
}
STYLE_NAMES = {"h1": "Heading 1", "h2": "Heading 2", "h5": "Heading 5", "fig_caption": "figure caption",
               "table_head": "table head", "references": "references", "bullet": "bullet list"}

PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}")
CITE = re.compile(r"\[(@[^\]]+)\]")
TODO = re.compile(r"\[TULIS:[^\]]*\]")
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[TULIS:[^\]]*\])")


# ---------- angka dari CSV ----------

def _cast(v: str):
    v = v.strip()
    for typ in (int, float):
        try:
            return typ(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def lookup(spec: str, decimal: str = ".") -> str:
    """'exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f' -> '0.055'."""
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
            df = df[df[key].astype(str) == str(_cast(val))] if not isinstance(_cast(val), (int, float)) \
                else df[df[key] == _cast(val)]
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
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def table_exp1_scenarios() -> tuple[list[str], list[list[str]]]:
    """Percobaan 1 (benchmark): selisih Dice S1–S3 vs S0 per sumber asing."""
    df = pd.read_csv(RESULTS / "tables" / "T2_scenarios.csv")
    head = ["Foreign source", "Scenario", "Δ Dice vs S0 [95% CI]", "p (Holm)", "Meaningful"]
    rows = [[SRC[r.foreign_source], r.scenario, f"{_f(r.mean_diff_dice, sign=True)} [{_f(r.ci_low)}, {_f(r.ci_high)}]",
             f"{r.p_holm:.1e}", "yes" if r.meaningful else "no"] for r in df.itertuples()]
    return head, rows


def table_gap() -> tuple[list[str], list[list[str]]]:
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T1_gap.csv")
    head = ["Foreign source", "Arm", "In-source median Dice", "Foreign median Dice", "Gap", "Failure (%)", "HD95 (px)"]
    rows = [[SRC[r.foreign_source], r.scenario, _f(r.in_source_median_dice), _f(r.foreign_median_dice),
             _f(r.generalization_gap), f"{r.foreign_failure_rate_pct:.1f}", f"{r.foreign_median_hd95:.1f}"]
            for r in df.itertuples()]
    return head, rows


def table_arms() -> tuple[list[str], list[list[str]]]:
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T2_arms.csv")
    head = ["Foreign source", "Arm", "Δ Dice vs E0 [95% CI]", "p (Holm)", "Meaningful"]
    rows = [[SRC[r.foreign_source], r.arm, f"{_f(r.mean_diff_dice, sign=True)} [{_f(r.ci_low)}, {_f(r.ci_high)}]",
             f"{r.p_holm:.1e}", "yes" if r.meaningful else "no"] for r in df.itertuples()]
    return head, rows


def table_readiness() -> tuple[list[str], list[list[str]]]:
    df = pd.read_csv(RESULTS / "exp2" / "main" / "tables" / "T6_readiness.csv")
    df = df[(df["group"] == "foreign") & df["alarm"].isin(["A1", "A2"])]
    head = ["Alarm", "Arm", "Correct decisions (of 3 foreign sources)"]
    rows = [[a, s, f"{int(g['match'].sum())} / {len(g)}"] for (a, s), g in df.groupby(["alarm", "scenario"])]
    return head, rows


TABLES = {"exp1_scenarios": table_exp1_scenarios, "gap": table_gap, "arms": table_arms, "readiness": table_readiness}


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
            return lookup(m.group(1), doc.meta.get("decimal", "."))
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

class Writer:
    def __init__(self, use_template: bool):
        self.use_template = use_template
        self.d = Document(str(TEMPLATE)) if use_template else Document()
        self.h1 = self.h2 = self.fig = self.tab = 0
        if use_template:
            body = self.d.element.body
            for el in list(body):
                if el.tag != qn("w:sectPr"):
                    body.remove(el)
        else:
            sec = self.d.sections[0]
            sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
            for side in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
                setattr(sec, side, Cm(FALLBACK["margin_cm"]))
            normal = self.d.styles["Normal"]
            normal.font.name, normal.font.size = FALLBACK["font"], Pt(FALLBACK["body_pt"])
            normal.element.rPr.rFonts.set(qn("w:eastAsia"), FALLBACK["font"])

    def style(self, key: str):
        name = STYLE_NAMES[key]
        try:
            return self.d.styles[name] if self.use_template else None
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
                r.font.name = FALLBACK["font"]

    def para(self, text: str, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False,
             before=0, after=0, style=None):
        p = self.d.add_paragraph(style=style)
        if style is None or not self.use_template:
            p.alignment = align
            p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        self.runs(p, text, size, bold, italic)
        return p

    def heading(self, kind: str, text: str):
        st = self.style(kind)
        if kind == "h1":
            self.h1, self.h2 = self.h1 + 1, 0
            label = text if st else f"{self.h1}. {text}"
        elif kind == "h2":
            self.h2 += 1
            label = text if st else f"{self.h1}.{self.h2}. {text}"
        else:
            label = text
        size = {"h1": FALLBACK["h1_pt"], "h2": FALLBACK["h2_pt"], "h5": FALLBACK["h1_pt"]}[kind]
        p = self.para(label, size=size, bold=True, italic=(kind == "h2"), align=WD_ALIGN_PARAGRAPH.LEFT,
                      before=8, after=4, style=st)
        p.paragraph_format.keep_with_next = True

    def table(self, caption: str, head: list[str], rows: list[list[str]]):
        self.tab += 1
        cap = self.para(f"Table {self.tab}. {caption}", size=FALLBACK["caption_pt"], align=WD_ALIGN_PARAGRAPH.CENTER,
                        before=6, after=3, style=self.style("table_head"))
        cap.paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1 + len(rows), cols=len(head))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.style = self.d.styles["Table Grid"] if "Table Grid" in [s.name for s in self.d.styles] else None
        for r_i, cells in enumerate([head, *rows]):
            for c_i, val in enumerate(cells):
                cell = t.cell(r_i, c_i)
                cell.text = ""
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                self.runs(p, val, FALLBACK["table_pt"], bold=(r_i == 0))
        self.d.add_paragraph()

    def figure(self, path: Path, caption: str, width_cm: float):
        self.fig += 1
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Cm(min(width_cm, FALLBACK["text_width_cm"])))
        self.para(f"Fig. {self.fig}. {caption}", size=FALLBACK["caption_pt"], align=WD_ALIGN_PARAGRAPH.CENTER,
                  after=8, style=self.style("fig_caption"))

    def front(self, meta: dict, abstract: str):
        F = FALLBACK
        self.para(meta["title"], size=F["title_pt"], align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for i, a in enumerate(meta["authors"]):
            self.runs(p, ("" if i == 0 else ", ") + a["name"], F["author_pt"])
            sup = p.add_run(f"{a['aff']},{i + 1}" + (",*" if a.get("corresponding") else ""))
            sup.font.superscript = True
            sup.font.size = Pt(F["author_pt"])
        for key, aff in meta["affiliations"].items():
            q = self.para("", size=F["affil_pt"], align=WD_ALIGN_PARAGRAPH.CENTER)
            q.add_run(key).font.superscript = True
            self.runs(q, f" {aff}", F["affil_pt"])
        emails = "; ".join(f"{i + 1} {a.get('email', '[TULIS: email]')}" + ("*" if a.get("corresponding") else "")
                           for i, a in enumerate(meta["authors"]))
        self.para(emails, size=F["affil_pt"], align=WD_ALIGN_PARAGRAPH.CENTER)
        self.para("* corresponding author", size=F["affil_pt"], align=WD_ALIGN_PARAGRAPH.CENTER, after=8)

        t = self.d.add_table(rows=2, cols=2)
        left, right = t.cell(0, 0), t.cell(0, 1)
        self.runs(left.paragraphs[0], "ARTICLE INFO", F["abstract_pt"], bold=True)
        self.runs(right.paragraphs[0], "ABSTRACT", F["abstract_pt"], bold=True)
        self.runs(left.add_paragraph(), "Article history", F["abstract_pt"], bold=True)
        for lab in ("Received", "Revised", "Accepted"):
            self.runs(left.add_paragraph(), lab, F["abstract_pt"])
        right.merge(t.cell(1, 1))
        for chunk in abstract.strip().split("\n\n"):
            q = right.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            self.runs(q, chunk.replace("\n", " "), F["abstract_pt"])
        self.runs(right.add_paragraph(), "This is an open access article under the CC–BY-SA license.",
                  F["abstract_pt"], italic=True)
        kw = t.cell(1, 0)
        self.runs(kw.paragraphs[0], "Keywords", F["abstract_pt"], bold=True)
        for k in meta.get("keywords", []):
            self.runs(kw.add_paragraph(), k, F["abstract_pt"])
        self.d.add_paragraph()

    def references(self, doc: Doc):
        for i, key in enumerate(doc.cites, 1):
            p = self.para(f"[{i}] {doc.meta['_refs'][key]}", size=FALLBACK["ref_pt"], align=WD_ALIGN_PARAGRAPH.LEFT,
                          after=2, style=self.style("references"))
            if not self.use_template:
                p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.7), Cm(-0.7)


def build(naskah: Path, refs_path: Path, out: Path | None, use_template: bool | None = None) -> Doc:
    doc = parse(naskah.read_text(encoding="utf-8"))
    doc.meta["_refs"] = yaml.safe_load(refs_path.read_text(encoding="utf-8")) or {}
    use_template = TEMPLATE.exists() if use_template is None else use_template
    w = Writer(use_template)
    w.front(doc.meta, resolve_text(doc, doc.meta.get("abstract", "")))
    for b in doc.blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h5"):
            w.heading(kind, b[1])
        elif kind == "p":
            w.para(resolve_text(doc, b[1]), size=FALLBACK["body_pt"])
        elif kind == "bullet":
            st = w.style("bullet")
            w.para(("" if st else "• ") + resolve_text(doc, b[1]), size=FALLBACK["body_pt"], style=st)
        elif kind == "table":
            name, caption = b[1][0], (b[1][1] if len(b[1]) > 1 else name)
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
            w.figure(path, resolve_text(doc, b[1][1]), float(b[1][2]) if len(b[1]) > 2 else 16.0)
        elif kind == "references":
            w.references(doc)
    unused = sorted(set(doc.meta["_refs"]) - set(doc.cites))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        w.d.save(str(out))
    print(f"template: {'asli (' + str(TEMPLATE.relative_to(ROOT)) + ')' if use_template else 'cadangan (FALLBACK)'}")
    print(f"{w.h1} bab, {w.tab} tabel, {w.fig} gambar, {len(doc.cites)} referensi dikutip, "
          f"{len(unused)} tidak dikutip, {doc.todos} bagian [TULIS] tersisa")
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
