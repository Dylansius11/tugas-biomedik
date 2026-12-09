"""Gambar untuk artikel (paper/artikel), dibangun ulang dari tabel dan prediksi yang sudah ada.

Tidak menjalankan ulang analisis: semua angka dibaca dari results/ (dan pred.npz E2 untuk kasus terburuk).
Gaya seragam untuk naskah: Times New Roman (aturan template), desimal koma, tanpa judul di dalam gambar
(judul ada di keterangan naskah), lebar = lebar teks template (15,6 cm).

Warna (dicek dengan validator palet, lihat docs/plans atau README artikel):
    sumber  Darwin #257de0, Montgomery #f47230, Shenzhen #00b894   (slot kategorikal 1-3)
    lengan  E0 #b1a1f2, E1 #7c5ee6, E2 #4a2bb8                     (ramp ungu berurutan, tidak bentrok dengan sumber)
    lulus #8c8c8c (bulat) / gagal #dc3c3d (segitiga)                (warna status + bentuk penanda)
    kontur mask asli #f2a600 (utuh) / prediksi #ee7fac (putus-putus)

Usage:
    python scripts/paper_figures.py [--exp2-dir ../percobaan2]
Writes results/paper/figures/G0_convention.png, G1_clahe_grid.png ... G6_worst_e2.png and results/paper/tables/excess_location.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from cxrseg.config import ROOT, load_config  # noqa: E402
from cxrseg.data import held_out_source, load_manifest  # noqa: E402
from cxrseg.postprocess import postprocess_mask  # noqa: E402
from cxrseg.stats import average_over_seeds  # noqa: E402

TAB1, TAB2 = ROOT / "results" / "tables", ROOT / "results" / "exp2" / "main" / "tables"
OUT = ROOT / "results" / "paper" / "figures"
WIDTH_IN = 15.6 / 2.54

SRC = {"darwin": "Darwin", "montgomery": "Montgomery", "shenzhen": "Shenzhen"}
SRC_COLOR = {"darwin": "#257de0", "montgomery": "#f47230", "shenzhen": "#00b894"}
ARMS = ["E0", "E1", "E2"]
ARM_COLOR = {"E0": "#b1a1f2", "E1": "#7c5ee6", "E2": "#4a2bb8"}
PASS_C, FAIL_C = "#8c8c8c", "#dc3c3d"
GT_C, PRED_C = "#f2a600", "#ee7fac"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # ramp biru referensi
PANEL = "abcdefghi"
# tiga kasus terburuk E2 di Shenzhen (rontgen anak AP berurutan) yang dianalisis lokasi piksel berlebihnya
PEDIATRIC_AP = ["shenzhen/CHNCXR_0074_0", "shenzhen/CHNCXR_0075_0", "shenzhen/CHNCXR_0076_0"]


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.edgecolor": TEXT2, "axes.linewidth": 0.6, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 100,
    })


def num(x: float, nd: int) -> str:
    """Angka gaya Indonesia: desimal koma, tanda minus asli."""
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def comma_axis(ax, axis: str = "y", nd: int = 1) -> None:
    fmt = FuncFormatter(lambda v, _p: num(v, nd))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def ygrid(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def panel_title(ax, i: int, text: str) -> None:
    ax.set_title(f"({PANEL[i]}) {text}", loc="left", color=TEXT, pad=4)


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def seed_avg(metric_root: Path, cfg: dict) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in sorted(metric_root.glob("*/*/seed*.csv"))], ignore_index=True)
    return average_over_seeds(df, failure_dice=float(cfg["metrics"]["failure_dice"]))


# ---------------------------------------------------------------- G0: konvensi label per sumber
def g0_convention(cfg: dict) -> Path:
    """Satu contoh mask asli per sumber. Contoh = citra uji yang luas mask-nya paling dekat dengan median sumbernya."""
    processed = ROOT / cfg["data"]["processed_dir"]
    man = load_manifest(processed)
    conv = {"anatomical": "paru anatomis", "visible": "paru terlihat"}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, WIDTH_IN / 3 + 0.45))
    for i, (ax, src) in enumerate(zip(axes, ["darwin", "montgomery", "shenzhen"])):
        rows = man[(man["source"] == src) & (man["split"] == "test")]
        masks = {r.id: cv2.imread(str(processed / r.mask_path), cv2.IMREAD_GRAYSCALE) > 0 for r in rows.itertuples()}
        frac = pd.Series({k: m.mean() for k, m in masks.items()})
        pick = (frac - frac.median()).abs().idxmin()
        img = cv2.imread(str(processed / str(rows.set_index("id").loc[pick, "image_path"])), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.contourf(masks[pick], levels=[0.5, 1.5], colors=[GT_C], alpha=0.18)
        ax.contour(masks[pick], levels=[0.5], colors=GT_C, linewidths=1.4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        panel_title(ax, i, f"{SRC[src]}: {conv[cfg['exp2']['convention'][src]]}")
        ax.set_xlabel(f"luas mask {num(100 * frac[pick], 1)}% citra", fontsize=8, color=TEXT2)
    fig.tight_layout(w_pad=0.6)
    return save(fig, "G0_convention.png")


# ---------------------------------------------------------------- G1: grid CLAHE (Percobaan 1)
def g1_clahe_grid(cfg: dict) -> Path:
    t = pd.read_csv(TAB1 / "T4_tuning.csv")
    clips = sorted(t["clip_limit"].unique())
    tiles = sorted(t["tile_grid"].unique(), key=lambda s: int(str(s).split("x")[0]))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    vmin, vmax = t["val_dice"].min(), t["val_dice"].max()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.35), sharey=True)
    for i, (ax, fold) in enumerate(zip(axes, cfg["folds"])):
        sub = t[t["fold"] == fold].set_index(["clip_limit", "tile_grid"])
        grid = np.array([[sub.loc[(c, g), "val_dice"] for g in tiles] for c in clips])
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for r, c in np.ndindex(grid.shape):
            v = grid[r, c]
            dark = (v - vmin) / (vmax - vmin) > 0.55
            win = bool(sub.loc[(clips[r], tiles[c]), "is_winner"])
            ax.text(c, r, num(v, 4), ha="center", va="center", fontsize=7,
                    color="white" if dark else TEXT, fontweight="bold" if win else "normal")
            if win:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.4))
        ax.set_xticks(range(len(tiles)), [str(g).replace("x", "×") for g in tiles])
        ax.set_yticks(range(len(clips)), [num(c, 0) for c in clips])
        ax.set_xlabel("Ukuran grid ubin")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        panel_title(ax, i, f"Lipatan {SRC[held_out_source(fold)]}")
    axes[0].set_ylabel("Clip limit")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Dice validasi")
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: num(v, 3)))
    cb.outline.set_visible(False)
    return save(fig, "G1_clahe_grid.png")


# ---------------------------------------------------------------- G2: celah generalisasi (dumbbell)
def g2_gap(cfg: dict) -> Path:
    t = pd.read_csv(TAB2 / "T1_gap.csv")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.5), sharey=True)
    for i, (ax, fold) in enumerate(zip(axes, cfg["folds"])):
        sub = t[t["fold"] == fold].set_index("scenario").reindex(ARMS)
        for x, arm in enumerate(ARMS):
            ins, fo = sub.loc[arm, "in_source_median_dice"], sub.loc[arm, "foreign_median_dice"]
            # dalam sumber sedikit ke kiri, sumber asing sedikit ke kanan: tidak saling menutupi bila nilainya dekat
            ax.plot([x - 0.13, x + 0.13], [ins, fo], color=TEXT2, linewidth=1.0, zorder=1)
            ax.scatter([x - 0.13], [ins], s=30, facecolor="white", edgecolor=TEXT, linewidth=1.1, zorder=3)
            ax.scatter([x + 0.13], [fo], s=36, color=ARM_COLOR[arm], edgecolor=TEXT2, linewidth=0.5, zorder=3)
            # celah ditulis di satu baris di bawah data, sejajar lengannya
            ax.text(x, 0.735, f"Δ {num(ins - fo, 3)}", fontsize=7.5, color=TEXT, ha="center", va="bottom")
        ax.set_xticks(range(3), ARMS)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0.725, 1.0)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        comma_axis(ax, "y", 2)
        ygrid(ax)
        ax.set_xlabel("Lengan")
        panel_title(ax, i, f"Sumber asing: {SRC[held_out_source(fold)]}")
    axes[0].set_ylabel("Median Dice")
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=TEXT, label="Dalam sumber"),
               Line2D([], [], marker="o", linestyle="", color=ARM_COLOR["E1"], label="Sumber asing (warna = lengan)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, "G2_gap.png")


# ---------------------------------------------------------------- G3: sebaran Dice sumber asing
def g3_dice_box(cfg: dict, avg2: pd.DataFrame) -> Path:
    t1 = pd.read_csv(TAB2 / "T1_gap.csv").set_index(["fold", "scenario"])
    thr = float(cfg["metrics"]["failure_dice"])
    # Darwin butuh rentang 0-1; Montgomery dan Shenzhen diperbesar ke 0,65-1 supaya kotaknya terbaca.
    # Skala tiap panel berbeda dan ditulis di sumbunya masing-masing.
    ylims = {"ho_darwin": (0.0, 1.02), "ho_montgomery": (0.65, 1.0), "ho_shenzhen": (0.65, 1.0)}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.9))
    for i, (ax, fold) in enumerate(zip(axes, cfg["folds"])):
        data = [avg2[(avg2["fold"] == fold) & (avg2["scenario"] == a) & (avg2["group"] == "foreign")]["dice"].to_numpy()
                for a in ARMS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                        medianprops={"color": TEXT, "linewidth": 1.1},
                        whiskerprops={"color": TEXT2, "linewidth": 0.8}, capprops={"color": TEXT2, "linewidth": 0.8},
                        flierprops={"marker": "o", "markersize": 2.2, "markerfacecolor": TEXT2,
                                    "markeredgecolor": "none", "alpha": 0.45})
        for patch, arm in zip(bp["boxes"], ARMS):
            patch.set(facecolor=ARM_COLOR[arm], edgecolor=TEXT2, linewidth=0.8)
        ax.axhline(thr, color=FAIL_C, linestyle="--", linewidth=0.9, zorder=0)
        labels = [f"{a}\n{num(t1.loc[(fold, a), 'foreign_failure_rate_pct'], 1)}%" for a in ARMS]
        ax.set_xticks([1, 2, 3], labels)
        ax.set_ylim(*ylims[fold])
        ax.yaxis.set_major_locator(MultipleLocator(0.2 if fold == "ho_darwin" else 0.05))
        comma_axis(ax, "y", 1 if fold == "ho_darwin" else 2)
        ygrid(ax)
        panel_title(ax, i, f"Sumber asing: {SRC[held_out_source(fold)]}")
    axes[0].set_ylabel("Dice per citra (rata-rata 3 seed)")
    axes[1].set_xlabel("Lengan dan tingkat gagal")
    axes[1].text(0.55, thr - 0.006, f"ambang gagal {num(thr, 2)}", color=FAIL_C, fontsize=7.5, ha="left", va="top")
    fig.tight_layout(w_pad=1.2)
    return save(fig, "G3_dice_box.png")


# ---------------------------------------------------------------- G4: alarm vs Dice pada E2
def g4_alarm(cfg: dict) -> Path:
    sc = pd.read_csv(TAB2 / "alarm_scores.csv")
    t5 = pd.read_csv(TAB2 / "T5_alarm.csv").set_index(["fold", "scenario", "alarm"])
    thr = float(cfg["metrics"]["failure_dice"])
    names = {"A1": "Skor A1: jarak histogram", "A2": "Skor A2: entropi rata-rata (nat)"}
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 5.0), sharey="row")
    for r, alarm in enumerate(["A1", "A2"]):
        for c, fold in enumerate(cfg["folds"]):
            ax = axes[r, c]
            sub = sc[(sc["fold"] == fold) & (sc["scenario"] == "E2") & (sc["group"] == "foreign")]
            ok, bad = sub[~sub["failed"]], sub[sub["failed"]]
            ax.scatter(ok[alarm], ok["dice"], s=6, marker="o", color=PASS_C, alpha=0.45, linewidth=0, label="Lulus")
            ax.scatter(bad[alarm], bad["dice"], s=8, marker="^", color=FAIL_C, alpha=0.55, linewidth=0, label="Gagal")
            tau = float(t5.loc[(fold, "E2", alarm), "tau"])
            ax.axvline(tau, color=TEXT, linestyle=":", linewidth=1.0)
            ax.axhline(thr, color=FAIL_C, linestyle="--", linewidth=0.7, alpha=0.7)
            au = t5.loc[(fold, "E2", alarm), "auroc"]
            au_txt = "AUROC " + (num(float(au), 2) if str(au)[0].isdigit() else "–, gagal < 10")
            ax.set_ylim(0.25, 1.02)
            comma_axis(ax, "y", 1)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            comma_axis(ax, "x", 2 if alarm == "A1" else 3)
            ax.set_xlabel(names[alarm], fontsize=8)
            ygrid(ax)
            panel_title(ax, r * 3 + c, f"{alarm}, {SRC[held_out_source(fold)]}" + "\n" + au_txt)
        axes[r, 0].set_ylabel("Dice per citra")
    handles = [Line2D([], [], marker="o", linestyle="", color=PASS_C, label="Lulus"),
               Line2D([], [], marker="^", linestyle="", color=FAIL_C, label="Gagal (Dice < " + num(thr, 2) + ")"),
               Line2D([], [], color=TEXT, linestyle=":", label="Ambang alarm τ (persentil 95 validasi)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, "G4_alarm_e2.png")


# ---------------------------------------------------------------- G5: few-shot
def g5_fewshot(cfg: dict) -> Path:
    t = pd.read_csv(TAB2 / "T8_fewshot.csv")
    ks = [0] + [int(k) for k in cfg["exp2"]["fewshot"]["k"]]
    pos = {k: i for i, k in enumerate(ks)}           # sumbu berjarak sama: 0, 5, 10, 20, 50
    fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.78, 2.9))
    for src_key in ["darwin", "montgomery", "shenzhen"]:
        fold = f"ho_{src_key}"
        sub = t[(t["fold"] == fold) & (t["model"] != "E0")].sort_values("k")
        x = [pos[int(k)] for k in sub["k"]]
        col = SRC_COLOR[src_key]
        ax.fill_between(x, sub["fail_pct_seed_min"], sub["fail_pct_seed_max"], color=col, alpha=0.15, linewidth=0)
        ax.plot(x, sub["fail_pct_seed_mean"], color=col, linewidth=2, marker="o", markersize=4, clip_on=False, zorder=3)
        e0 = t[(t["fold"] == fold) & (t["model"] == "E0")]["fail_pct_seed_mean"].iloc[0]
        ax.scatter([-0.28], [e0], marker="x", s=30, color=col, linewidth=1.3, clip_on=False, zorder=3)
        ax.text(x[-1] + 0.12, sub["fail_pct_seed_mean"].iloc[-1], SRC[src_key], color=TEXT, fontsize=8, va="center")
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlim(-0.5, len(ks) - 0.35)
    ax.set_ylim(-1, 100)
    ax.set_xlabel("Citra berlabel dari sumber baru untuk adaptasi (k)")
    ax.set_ylabel(f"Citra gagal, Dice < {num(float(cfg['metrics']['failure_dice']), 2)} (%)")
    ygrid(ax)
    handles = [Line2D([], [], color=TEXT2, linewidth=2, marker="o", markersize=4, label="E2 + adaptasi (rata-rata 3 seed)"),
               plt.Rectangle((0, 0), 1, 1, color=TEXT2, alpha=0.15, label="Rentang 3 seed"),
               Line2D([], [], marker="x", linestyle="", color=TEXT2, label="E0 tanpa adaptasi")]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    return save(fig, "G5_fewshot.png")


# ---------------------------------------------------------------- G6: kasus terburuk E2
def g6_worst(cfg: dict, avg2: pd.DataFrame, exp2_dir: Path) -> Path:
    processed = ROOT / cfg["data"]["processed_dir"]
    man = load_manifest(processed).set_index("id")
    pp = cfg["postprocess"]
    seed0 = int(cfg["train"]["seeds"][0])
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH_IN, WIDTH_IN * 1.08))
    for r, fold in enumerate(cfg["folds"]):
        sub = avg2[(avg2["fold"] == fold) & (avg2["scenario"] == "E2") & (avg2["group"] == "foreign")]
        worst = sub.sort_values("dice").head(3)
        with np.load(exp2_dir / "E2" / fold / f"seed{seed0}" / "pred.npz") as z:
            probs = {i: p for i, p in zip(z["ids"].astype(str), z["prob_u8"]) if i in set(worst["id"])}
        for c, row in enumerate(worst.itertuples()):
            ax = axes[r, c]
            img = cv2.imread(str(processed / str(man.loc[row.id, "image_path"])), cv2.IMREAD_GRAYSCALE)
            gt = cv2.imread(str(processed / str(man.loc[row.id, "mask_path"])), cv2.IMREAD_GRAYSCALE) > 0
            pm = postprocess_mask(probs[row.id], threshold=float(pp["threshold"]),
                                  keep_components=int(pp["keep_components"]), closing_kernel=int(pp["closing_kernel"]))
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.contour(gt, levels=[0.5], colors=GT_C, linewidths=1.3)
            ax.contour(pm, levels=[0.5], colors=PRED_C, linewidths=1.3, linestyles="--")
            short = row.id.split("/")[1]
            short = short.split("_person")[0] if short[0].isdigit() else short
            ax.set_title(f"({PANEL[r * 3 + c]}) {short[:16]}, Dice {num(row.dice, 3)}", fontsize=8, loc="left", pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.set_ylabel(SRC[held_out_source(fold)], fontsize=9, color=TEXT)
    handles = [Line2D([], [], color=GT_C, linewidth=1.6, label="Mask asli"),
               Line2D([], [], color=PRED_C, linewidth=1.6, linestyle="--", label=f"Prediksi E2 (seed {seed0})")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.6, w_pad=0.4)
    return save(fig, "G6_worst_e2.png")


def excess_location(cfg: dict, exp2_dir: Path) -> Path:
    """Di mana piksel prediksi E2 yang berlebih (prediksi tanpa mask asli) berada, untuk citra Shenzhen yang ditandai.

    medial  = di antara tepi tengah mask asli dan garis tengah citra pada baris yang sama
    lateral = di luar tepi samping mask asli
    vertikal = di atas atau di bawah mask asli
    Rata-rata atas 3 seed. Ditulis ke results/paper/tables/excess_location.csv.
    """
    processed = ROOT / cfg["data"]["processed_dir"]
    man = load_manifest(processed).set_index("id")
    pp = cfg["postprocess"]
    ids = PEDIATRIC_AP
    rows = []
    for seed in cfg["train"]["seeds"]:
        with np.load(exp2_dir / "E2" / "ho_shenzhen" / f"seed{seed}" / "pred.npz") as z:
            probs = {i: p for i, p in zip(z["ids"].astype(str), z["prob_u8"]) if i in ids}
        for i in ids:
            gt = cv2.imread(str(processed / str(man.loc[i, "mask_path"])), cv2.IMREAD_GRAYSCALE) > 0
            pm = postprocess_mask(probs[i], threshold=float(pp["threshold"]), keep_components=int(pp["keep_components"]),
                                  closing_kernel=int(pp["closing_kernel"])) > 0
            extra = pm & ~gt
            mid = gt.shape[1] / 2
            gy = np.nonzero(gt)[0]
            med = lat = ver = 0
            for y, x in zip(*np.nonzero(extra)):
                part = np.nonzero(gt[y])[0]
                part = part[part < mid] if x < mid else part[part >= mid]
                if y < gy.min() or y > gy.max() or part.size == 0:
                    ver += 1
                elif (x > part.max()) if x < mid else (x < part.min()):
                    med += 1
                else:
                    lat += 1
            n = max(int(extra.sum()), 1)
            rows.append({"id": i, "seed": int(seed), "extra_px": int(extra.sum()), "missing_px": int((gt & ~pm).sum()),
                         "medial_pct": 100 * med / n, "lateral_pct": 100 * lat / n, "vertical_pct": 100 * ver / n})
    df = pd.DataFrame(rows)
    out = df.groupby("id", as_index=False)[["extra_px", "missing_px", "medial_pct", "lateral_pct", "vertical_pct"]].mean()
    allrow = {"id": "semua", **df[["extra_px", "missing_px", "medial_pct", "lateral_pct", "vertical_pct"]].mean().to_dict(),
              "medial_pct_min": df["medial_pct"].min(), "medial_pct_max": df["medial_pct"].max()}
    out = pd.concat([out, pd.DataFrame([allrow])], ignore_index=True)
    path = ROOT / "results" / "paper" / "tables" / "excess_location.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp2-dir", type=Path, default=ROOT.parent / "percobaan2", help="Folder Percobaan 2 (E2/{fold}/seed11/pred.npz)")
    a = ap.parse_args()
    cfg = load_config()
    style()
    avg2 = seed_avg(ROOT / "results" / "exp2" / "main" / "metrics", cfg)
    for p in (g0_convention(cfg), g1_clahe_grid(cfg), g2_gap(cfg), g3_dice_box(cfg, avg2), g4_alarm(cfg), g5_fewshot(cfg),
              g6_worst(cfg, avg2, a.exp2_dir), excess_location(cfg, a.exp2_dir)):
        print("ditulis:", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
