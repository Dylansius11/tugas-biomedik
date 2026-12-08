"""Uji sensitivitas: apakah kesimpulan berubah bila citra yang ditandai QC (config qc.flagged) dikeluarkan?

Citra tetap ada di data dan di semua tabel utama. Tabel ini hanya membandingkan "semua citra" dengan
"tanpa citra ditandai" untuk tingkat gagal, median Dice, dan label kesiapan, dengan aturan yang sama
dengan analisis utama (Dice per citra dirata-ratakan atas seed; siap bila gagal <= 5% dan penurunan
median Dice <= 0,02).

Usage:
    python scripts/sensitivity_flagged.py
Writes, for Percobaan 1 (results/tables, S0-S3) and Percobaan 2 (results/exp2/main/tables, E0-E2):
    T10_sensitivity_flagged.csv  semua citra vs tanpa citra ditandai, per lipatan dan skenario/lengan
    T11_flagged_cases.csv        metrik per citra ditandai (rata-rata seed) saat citra itu jadi sumber asing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cxrseg.config import ROOT, load_config  # noqa: E402
from cxrseg.stats import average_over_seeds  # noqa: E402


def load_runs(metric_dir: Path, pattern: str) -> pd.DataFrame:
    files = sorted(metric_dir.glob(pattern))
    if not files:
        raise SystemExit(f"tidak ada berkas metrik: {metric_dir}/{pattern}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def readiness(sub: pd.DataFrame, in_source_median: float, cfg: dict) -> dict:
    fail = 100.0 * sub["failed"].mean()
    med = float(sub["dice"].median())
    drop = in_source_median - med
    r = cfg["readiness"]
    ready = fail <= 100 * float(r["max_failure_rate"]) and drop <= float(r["max_median_dice_drop"])
    return {"n_images": len(sub), "failure_rate_pct": fail, "median_dice": med, "dice_drop": drop,
            "truth_label": "siap" if ready else "belum siap"}


def sensitivity(avg: pd.DataFrame, flagged: set[str], cfg: dict) -> pd.DataFrame:
    rows = []
    for (fold, scen), g in avg.groupby(["fold", "scenario"], sort=True):
        foreign = g[g["group"] == "foreign"]
        in_src_all = g[g["group"] == "in_source"]
        in_src_kept = in_src_all[~in_src_all["id"].isin(flagged)]
        n_flag = int(foreign["id"].isin(flagged).sum())
        full = readiness(foreign, float(in_src_all["dice"].median()), cfg)
        kept = readiness(foreign[~foreign["id"].isin(flagged)], float(in_src_kept["dice"].median()), cfg)
        rows.append({"fold": fold, "foreign_source": fold.replace("ho_", ""), "scenario": scen,
                     "n_flagged_foreign": n_flag,
                     **{f"{k}_all": v for k, v in full.items()},
                     **{f"{k}_without_flagged": v for k, v in kept.items()},
                     "failure_change_pct": kept["failure_rate_pct"] - full["failure_rate_pct"],
                     "label_changed": full["truth_label"] != kept["truth_label"]})
    return pd.DataFrame(rows)


def flagged_cases(avg: pd.DataFrame, flagged: set[str]) -> pd.DataFrame:
    cols = ["fold", "scenario", "id", "dice", "coverage", "area_error_pct", "hd95", "failed"]
    sub = avg[(avg["group"] == "foreign") & avg["id"].isin(flagged)]
    return sub[[c for c in cols if c in sub.columns]].sort_values(["id", "scenario"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Uji sensitivitas citra yang ditandai QC.")
    ap.add_argument("--out", default="results", help="Akar hasil analisis (membaca metrics/, menulis tables/); default results")
    args = ap.parse_args()
    res = Path(args.out)
    if not res.is_absolute():
        res = ROOT / res
    cfg = load_config()
    flagged = set(cfg.get("qc", {}).get("flagged", {}))
    fd = float(cfg["metrics"]["failure_dice"])
    jobs = [(res / "metrics", "*/*/seed*.csv", res / "tables"),
            (res / "exp2" / "main" / "metrics", "*/*/seed*.csv", res / "exp2" / "main" / "tables")]
    for metric_dir, pattern, out_dir in jobs:
        avg = average_over_seeds(load_runs(metric_dir, pattern), failure_dice=fd)
        t = sensitivity(avg, flagged, cfg)
        out = out_dir / "T10_sensitivity_flagged.csv"
        t.to_csv(out, index=False)
        flagged_cases(avg, flagged).to_csv(out_dir / "T11_flagged_cases.csv", index=False)
        hit = t[t["n_flagged_foreign"] > 0]
        print(f"{out}: {len(t)} baris, {len(hit)} terkena citra ditandai, "
              f"label kesiapan berubah: {int(t['label_changed'].sum())}")
        for r in hit.itertuples():
            print(f"  {r.foreign_source:<10} {r.scenario}: gagal {r.failure_rate_pct_all:.2f}% -> "
                  f"{r.failure_rate_pct_without_flagged:.2f}%  ({r.truth_label_all} -> {r.truth_label_without_flagged})")


if __name__ == "__main__":
    main()
