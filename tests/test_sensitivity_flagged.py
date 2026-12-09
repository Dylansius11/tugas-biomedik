import importlib.util
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "sensitivity_flagged", Path(__file__).resolve().parents[1] / "scripts" / "sensitivity_flagged.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

CFG = {"readiness": {"max_failure_rate": 0.05, "max_median_dice_drop": 0.02}}


def _avg(foreign_dice: list[float], ids: list[str]) -> pd.DataFrame:
    rows = [{"fold": "ho_x", "scenario": "E2", "id": i, "group": "foreign", "dice": d}
            for i, d in zip(ids, foreign_dice)]
    rows += [{"fold": "ho_x", "scenario": "E2", "id": f"in{i}", "group": "in_source", "dice": 0.96} for i in range(5)]
    df = pd.DataFrame(rows)
    df["failed"] = df["dice"] < 0.90
    return df


def test_removing_flagged_failures_can_flip_label_and_is_reported():
    ids = [f"x/{i}" for i in range(20)]
    dice = [0.95] * 19 + [0.70]          # 1 gagal dari 20 = 5% -> siap; tanpa citra itu tetap siap
    t = S.sensitivity(_avg(dice, ids), {"x/19"}, CFG)
    r = t.iloc[0]
    assert r.n_flagged_foreign == 1
    assert r.failure_rate_pct_all == 5.0 and r.failure_rate_pct_without_flagged == 0.0
    assert not r.label_changed

    dice = [0.95] * 18 + [0.70, 0.70]    # 10% -> belum siap; tanpa satu citra ditandai: 1/19 = 5,3% tetap belum siap
    t = S.sensitivity(_avg(dice, ids), {"x/19"}, CFG)
    assert t.iloc[0].truth_label_all == "belum siap" and not t.iloc[0].label_changed

    t = S.sensitivity(_avg(dice, ids), {"x/18", "x/19"}, CFG)   # tanpa keduanya -> 0% -> siap
    assert t.iloc[0].label_changed and t.iloc[0].truth_label_without_flagged == "siap"


def test_flagged_cases_lists_only_foreign_flagged_images():
    avg = _avg([0.95, 0.70], ["x/0", "x/1"])
    out = S.flagged_cases(avg, {"x/1", "in0"})
    assert out["id"].tolist() == ["x/1"]
