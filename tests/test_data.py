"""数据防泄露、点时成分对齐与切分边界单元测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import qlib
import torch
from qlib.data import D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.build_dataset import build_factor_matrix  # noqa: E402
from src.data.panel_dataset import CSIPanelDataset  # noqa: E402
from src.models.config import resolve_jkp_csv, resolve_qlib_provider  # noqa: E402

CACHE_DIR = ROOT / "cache/csi300_2009_2025"
QLIB_URI = resolve_qlib_provider()
JKP_PATH = resolve_jkp_csv()

pytestmark = pytest.mark.skipif(
    not (CACHE_DIR / "manifest.json").exists(),
    reason="Local dataset cache not built yet (run src/data/build_dataset.py first).",
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((CACHE_DIR / "manifest.json").read_text(encoding="utf-8"))


def test_cache_files_and_splits_exist(manifest: dict):
    assert (CACHE_DIR / "panel_shared.npz").exists()
    assert (CACHE_DIR / "scaler_stats.npz").exists()
    for sp in ["train", "valid", "test_paper", "test_2025"]:
        assert (CACHE_DIR / f"split_{sp}.npz").exists()
        assert manifest["splits"][sp]["trading_days"] > 200


def test_chronological_disjoint_splits(manifest: dict):
    tr = manifest["splits"]["train"]
    va = manifest["splits"]["valid"]
    tp = manifest["splits"]["test_paper"]
    t25 = manifest["splits"]["test_2025"]
    assert tr["first_date"] < tr["last_date"] < va["first_date"] < va["last_date"]
    assert va["last_date"] < tp["first_date"] < tp["last_date"] < t25["first_date"] < t25["last_date"]


def test_purge_gap_eliminates_label_overlap(manifest: dict):
    tr = manifest["splits"]["train"]
    va = manifest["splits"]["valid"]
    tp = manifest["splits"]["test_paper"]
    # Purged train's latest RET_10D date must strictly precede valid's first trading day
    assert tr["purged_latest_ret10d_date"] < va["first_date"]
    # Purged valid's latest RET_10D date must strictly precede test_paper's first trading day
    assert va["purged_latest_ret10d_date"] < tp["first_date"]


def test_jkp_prior_strictly_t_minus_1_no_same_day_leakage():
    """Perturbing day-t raw JKP return must NOT change day-t prior factor value."""
    raw = pd.read_csv(JKP_PATH, parse_dates=["date"])
    query = "location=='chn' and weighting=='vw_cap' and freq=='daily'"
    qlib.init(
        provider_uri=str(QLIB_URI),
        region="cn",
        kernels=1,
        joblib_backend="threading",
        dataset_cache=None,
        expression_cache=None,
    )
    cal = pd.DatetimeIndex(D.calendar(freq="day"))
    base = build_factor_matrix(raw, query, cal, window=20)

    target_day = pd.Timestamp("2024-06-03")
    perturbed = raw.copy()
    mask = (perturbed["location"] == "chn") & (perturbed["date"] == target_day)
    assert mask.sum() == 13
    perturbed.loc[mask, "ret"] += 0.50  # massive +50% shock on day t
    shocked = build_factor_matrix(perturbed, query, cal, window=20)

    # Day t and all days <= t must be bit-identical
    np.testing.assert_allclose(
        base.loc[:target_day].to_numpy(),
        shocked.loc[:target_day].to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
    # Day t+1 MUST reflect the shock (proves shift(1) is active)
    next_day = cal[cal.get_loc(target_day) + 1]
    assert np.all(np.abs(shocked.loc[next_day].to_numpy() - base.loc[next_day].to_numpy()) > 0.1)


@pytest.mark.parametrize("split", ["train", "valid", "test_paper", "test_2025"])
def test_panel_dataset_invariants_and_zero_lookahead(split: str):
    ds = CSIPanelDataset(CACHE_DIR, split=split, purged=False)
    assert len(ds) > 200
    assert ds.num_features == 158
    assert ds.num_priors == 13
    assert ds.num_labels == 10

    # Zero lookahead across ALL samples in this split: every lookback row date <= sample date
    win_dates = ds.row_date_idx[ds.window_row_idx]  # (N_samples, 20)
    assert np.all(win_dates <= ds.sample_date_idx[:, None])
    # Timesteps inside each 20-day window must be non-decreasing in time
    assert np.all(np.diff(win_dates, axis=1) >= 0)

    # Spot-check first, middle, and last trading days
    for pos in [0, len(ds) // 2, len(ds) - 1]:
        batch = ds.get_day(pos)
        n_t = len(batch.instruments)
        assert n_t >= 250
        assert len(set(batch.instruments.tolist())) == n_t, f"Duplicate stock on {batch.date}"
        assert batch.tensor.shape == (n_t, 20, 181)
        assert torch.isfinite(batch.tensor[:, :, :171]).all(), f"Non-finite input on {batch.date}"
        # Priors must be identical across all stocks on the same day at the final timestep
        prior_last = batch.tensor[:, -1, 158:171]
        assert float((prior_last - prior_last[0:1]).abs().max()) == 0.0

        if split in {"train", "valid"}:
            assert torch.isfinite(batch.tensor[:, -1, 171:]).all()
            # CSRankNorm check on RET_5D (index 4 -> col 175): mean ~ 0, std ~ 1
            y5 = batch.tensor[:, -1, 175].numpy()
            assert abs(float(np.mean(y5))) < 0.05
            assert 0.90 < float(np.std(y5)) < 1.10
        else:
            # Test split: tensor label col 175 must equal raw_ret_5d exactly (unnormalized!)
            y5 = batch.tensor[:, -1, 175].numpy()
            np.testing.assert_allclose(y5, batch.raw_ret_5d, rtol=0.0, atol=0.0, equal_nan=True)


def test_test_splits_match_direct_qlib_pit_universe_and_raw_returns():
    """Cross-verify cached test_paper and test_2025 raw targets against fresh Qlib queries."""
    qlib.init(
        provider_uri=str(QLIB_URI),
        region="cn",
        kernels=1,
        joblib_backend="threading",
        dataset_cache=None,
        expression_cache=None,
    )
    for split, probe_date in [("test_paper", "2023-06-15"), ("test_2025", "2025-09-15")]:
        ds = CSIPanelDataset(CACHE_DIR, split=split)
        pos = ds.day_dates.index(probe_date)
        batch = ds.get_day(pos)

        fresh = D.features(
            D.instruments("csi300"),
            ["Ref($close, -5) / Ref($close, -1) - 1"],
            start_time=probe_date,
            end_time=probe_date,
            freq="day",
            disk_cache=0,
        ).swaplevel().sort_index()
        fresh_insts = fresh.index.get_level_values("instrument").to_numpy(dtype=str)
        fresh_ret = fresh.iloc[:, 0].to_numpy(dtype=np.float32)

        # Must preserve ALL PIT constituents, including any with NaN future return
        assert np.array_equal(batch.instruments, fresh_insts)
        np.testing.assert_allclose(batch.raw_ret_5d, fresh_ret, rtol=1e-5, atol=1e-7, equal_nan=True)


def test_purged_dataset_trims_exact_boundary_days():
    ds_full = CSIPanelDataset(CACHE_DIR, split="train", purged=False)
    ds_purged = CSIPanelDataset(CACHE_DIR, split="train", purged=True)
    assert len(ds_full) - len(ds_purged) == 10
    assert ds_purged.day_dates[-1] < ds_full.day_dates[-1]
