import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper" / "artikel"))
import build_paper as B  # noqa: E402

HAS_RESULTS = (B.RESULTS / "exp2" / "main" / "tables" / "T2_arms.csv").exists()


def test_markdown_table_keeps_escaped_pipes_inside_placeholders():
    doc = B.parse("Table: cap\n| a | b |\n|---|---|\n| {{t \\| f=1 \\| c}} | x |\n")
    kind, caption, rows = doc.blocks[0]
    assert kind == "mdtable" and caption == "cap"
    assert rows == [["a", "b"], ["{{t | f=1 | c}}", "x"]]


def test_headings_numbered_and_unnumbered():
    doc = B.parse("# Intro\n## Sub\n# References {-}\n")
    assert [b[0] for b in doc.blocks] == ["h1", "h2", "h5"]


def test_citations_numbered_by_first_use_and_unknown_key_reported():
    doc = B.Doc(meta={"_refs": {"a": "A", "b": "B"}}, blocks=[])
    assert B.resolve_text(doc, "x [@b] y [@a; @b]") == "x [1] y [2, 1]"
    B.resolve_text(doc, "[@zzz]")
    assert any("zzz" in e for e in doc.errors)


@pytest.mark.skipif(not HAS_RESULTS, reason="hasil Percobaan 2 belum ada")
def test_lookup_reads_one_row_and_rejects_ambiguous_filter():
    assert B.lookup("exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f") == "0.055"
    assert B.lookup("exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f", ",") == "0,055"
    with pytest.raises(ValueError, match="cocok 3 baris"):
        B.lookup("exp2/main/tables/T1_gap | fold=ho_shenzhen | foreign_median_dice")


@pytest.mark.skipif(not HAS_RESULTS, reason="hasil Percobaan 2 belum ada")
def test_full_manuscript_builds_without_errors(tmp_path):
    doc = B.build(B.HERE / "naskah.md", B.HERE / "referensi.yaml", tmp_path / "a.docx", use_template=False)
    assert doc.errors == []
    assert (tmp_path / "a.docx").stat().st_size > 50_000


def test_config_placeholders_use_decimal_comma_and_thousands_dot():
    assert B.lookup("cfg:metrics.failure_dice | .2f", ",") == "0,90"
    assert B.lookup("cfg:stats.bootstrap", ",") == "10.000"
    assert B.lookup("cfg:readiness.max_failure_rate | .0%", ",") == "5%"
    with pytest.raises(ValueError, match="kunci config"):
        B.lookup("cfg:train.tidak_ada")
