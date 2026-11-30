"""构建沪深 300 零泄露动态成分面板缓存（2009–2025）。

时间切分协议：
- train      : 2009-01-01 .. 2019-12-31（RobustZScoreNorm 统计量唯一拟合区间）
- valid      : 2020-01-01 .. 2021-12-31
- test_paper : 2022-01-01 .. 2024-12-31（对标论文主测试窗口）
- test_2025  : 2025-01-01 .. 2025-12-31（论文发表后独立样本外观察窗口）

关键防泄露机制：
1. 严格按决策日 t 过滤 Point-in-Time 沪深 300 成分股，消除幸存者偏差；
2. 预先拉取历史 815 只曾入选成分股并集计算 20 日回看特征，避免调仓日新纳入个股伪填充；
3. JKP 13 主题先验因子严格滞后 1 个交易日（t-1）后再计算 20 日滚动复利收益；
4. RobustZScoreNorm 仅在训练集点时成分股上拟合，验证/测试集绝不接触归一化参数；
5. 训练/验证边界预计算 10 个交易日 Purge Gap 掩码，阻断多步远期标签跨切分渗漏。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.models.config import resolve_jkp_csv, resolve_qlib_provider  # noqa: E402


def build_factor_matrix(raw_df: pd.DataFrame, query: str, qlib_calendar: pd.Index, window: int) -> pd.DataFrame:
    """将 JKP 日频主题因子严格滞后 1 日后计算 20 日滚动复利收益，杜绝当日未来信息泄露。"""
    factor_returns = (
        raw_df
        .query(query)
        .pivot(index="date", columns="name", values="ret")
        .sort_index()
    )
    factor_returns.columns = [f"JKP_{c}" for c in factor_returns.columns]
    factor_returns = factor_returns.reindex(qlib_calendar)

    shifted = factor_returns.shift(1)
    rolling_log = np.log1p(shifted).rolling(window=window, min_periods=window).sum()
    cumulative_returns = np.expm1(rolling_log)
    cumulative_returns.columns = [f"{col}_RET{window}D" for col in cumulative_returns.columns]
    return cumulative_returns

HISTORY = 20
PURGE_DAYS = 10  # Max auxiliary horizon is RET_10D (t+10 close)
ROBUST_EPS = 1e-12
MAD_SCALE = 1.4826

SPLITS = {
    "train": ("2009-01-01", "2019-12-31"),
    "valid": ("2020-01-01", "2021-12-31"),
    "test_paper": ("2022-01-01", "2024-12-31"),
    "test_2025": ("2025-01-01", "2025-12-31"),
}


def compute_robust_zscore_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Qlib RobustZScoreNorm fit: median and (MAD + eps) * 1.4826."""
    med = np.nanmedian(x, axis=0)
    mad = np.nanmedian(np.abs(x - med), axis=0)
    scale = (mad + ROBUST_EPS) * MAD_SCALE
    return med.astype(np.float64), scale.astype(np.float64)


def apply_robust_zscore(x: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Apply RobustZScoreNorm with clip [-3, 3] and Fillna(0.0), matching Qlib."""
    out = (x - med) / scale
    out = np.clip(out, -3.0, 3.0)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)


def cs_rank_norm_matrix(df: pd.DataFrame) -> np.ndarray:
    """Exact Qlib CSRankNorm: (groupby(datetime).rank(pct=True) - 0.5) * 3.46."""
    ranked = df.groupby(level="datetime", group_keys=False).rank(pct=True)
    return ((ranked - 0.5) * 3.46).to_numpy(dtype=np.float32)


def build_pit_membership_index(
    provider_uri: Path, start: str, end: str
) -> pd.MultiIndex:
    """Return sorted MultiIndex (datetime, instrument) of exact point-in-time CSI 300 members."""
    # Query lightweight single field on D.instruments('csi300') to obtain Qlib's exact PIT universe
    pit_df = D.features(
        D.instruments("csi300"),
        ["$close"],
        start_time=start,
        end_time=end,
        freq="day",
        disk_cache=0,
    )
    pit_df = pit_df.swaplevel().sort_index()  # (datetime, instrument)
    return pit_df.index


def build_lookback_windows(
    panel_index: pd.MultiIndex,
    sample_index: pd.MultiIndex,
    calendar_to_pos: dict[pd.Timestamp, int],
    history: int = HISTORY,
) -> tuple[np.ndarray, int, int]:
    """Build (N_samples, history) int32 row pointers into panel_index using only dates <= t.

    For each target (t, stock), selects the stock's panel rows in the calendar range
    [cal[pos(t) - history + 1], ..., cal[pos(t)]]. Any missing trading sessions inside the
    window (e.g., temporary stock suspension) are forward-filled then backward-filled strictly
    within [t - history + 1, t], never crossing past t.
    """
    # Map (instrument, date_pos) -> row_id in panel_index
    inst_arr = panel_index.get_level_values("instrument").to_numpy()
    dt_arr = panel_index.get_level_values("datetime")
    dpos_arr = np.fromiter((calendar_to_pos[d] for d in dt_arr), dtype=np.int32, count=len(dt_arr))

    # Build per-instrument dict: inst -> (sorted date_pos array, row_id array)
    # Panel is sorted by (datetime, instrument); sorting by (instrument, date_pos) gives fast slices
    order = np.lexsort((dpos_arr, inst_arr))
    inst_sorted = inst_arr[order]
    dpos_sorted = dpos_arr[order]
    row_sorted = order.astype(np.int32)

    uniq_inst, idx_start, counts = np.unique(inst_sorted, return_index=True, return_counts=True)
    inst_lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, s, c in zip(uniq_inst, idx_start, counts):
        inst_lookup[str(code)] = (dpos_sorted[s : s + c], row_sorted[s : s + c])

    n_samples = len(sample_index)
    windows = np.empty((n_samples, history), dtype=np.int32)
    samp_inst = sample_index.get_level_values("instrument").to_numpy()
    samp_dt = sample_index.get_level_values("datetime")
    samp_dpos = np.fromiter((calendar_to_pos[d] for d in samp_dt), dtype=np.int32, count=n_samples)

    total_padded_cells = 0
    samples_with_padding = 0

    for i in range(n_samples):
        code = str(samp_inst[i])
        t_pos = int(samp_dpos[i])
        start_pos = t_pos - history + 1
        dpos_vec, row_vec = inst_lookup[code]

        # Slice rows with start_pos <= dpos <= t_pos using binary search
        lo = int(np.searchsorted(dpos_vec, start_pos, side="left"))
        hi = int(np.searchsorted(dpos_vec, t_pos, side="right"))
        if hi <= lo:
            raise RuntimeError(f"No panel history found for ({samp_dt[i].date()}, {code})")

        sub_dpos = dpos_vec[lo:hi]
        sub_rows = row_vec[lo:hi]

        if len(sub_dpos) == history:
            # Fast path: all 20 trading days present
            windows[i] = sub_rows
            continue

        # Rare suspension / IPO path: build 20-slot array and apply ffill then bfill within [start_pos, t_pos]
        buf = np.full(history, -1, dtype=np.int32)
        offsets = sub_dpos - start_pos
        buf[offsets] = sub_rows
        missing = int((buf < 0).sum())
        total_padded_cells += missing
        samples_with_padding += 1

        # ffill
        last = -1
        for k in range(history):
            if buf[k] >= 0:
                last = buf[k]
            elif last >= 0:
                buf[k] = last
        # bfill (for leading missing slots strictly inside [start_pos, t_pos])
        nxt = -1
        for k in range(history - 1, -1, -1):
            if buf[k] >= 0:
                nxt = buf[k]
            elif nxt >= 0:
                buf[k] = nxt
        if (buf < 0).any():
            raise RuntimeError(f"Failed to fill lookback window for ({samp_dt[i].date()}, {code})")
        windows[i] = buf

    return windows, total_padded_cells, samples_with_padding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        type=Path,
        default=resolve_qlib_provider(),
    )
    parser.add_argument(
        "--factors",
        type=Path,
        default=resolve_jkp_csv(),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "cache/csi300_2009_2025",
    )
    parser.add_argument("--kernels", type=int, default=4)
    args = parser.parse_args()

    t_start = time.monotonic()
    qlib.init(
        provider_uri=str(args.provider.resolve()),
        region="cn",
        kernels=args.kernels,
        joblib_backend="threading",
        dataset_cache=None,
        expression_cache=None,
    )

    full_cal = pd.DatetimeIndex(D.calendar(freq="day"))
    first_train_day = full_cal[full_cal >= SPLITS["train"][0]][0]
    first_train_loc = int(full_cal.get_loc(first_train_day))
    history_start = full_cal[first_train_loc - HISTORY + 1]
    final_test_day = full_cal[full_cal <= SPLITS["test_2025"][1]][-1]

    print(f"[Phase 1] Full history span: {history_start.date()} .. {final_test_day.date()}", flush=True)

    # 1. Build JKP China prior factor matrix (strictly t-1 shifted, 20-day rolling cumulative)
    jkp_raw = pd.read_csv(args.factors, parse_dates=["date"])
    jkp_query = "location=='chn' and weighting=='vw_cap' and freq=='daily'"
    priors_all = build_factor_matrix(jkp_raw, jkp_query, full_cal, window=HISTORY)
    if priors_all.shape[1] != 13:
        raise ValueError(f"Expected 13 JKP themes, got {list(priors_all.columns)}")

    sub_cal = full_cal[(full_cal >= history_start) & (full_cal <= final_test_day)]
    priors_sub = priors_all.loc[sub_cal].copy()
    if priors_sub.isna().any().any():
        raise ValueError("Found NaN in JKP prior factor matrix within 2008-12..2025-12!")

    # 2. Obtain exact Point-in-Time CSI 300 membership index across 2009-01-01..2025-12-31
    print("[Phase 1] Loading exact point-in-time CSI 300 constituents (2009..2025)...", flush=True)
    pit_index = build_pit_membership_index(
        args.provider.resolve(), SPLITS["train"][0], SPLITS["test_2025"][1]
    )
    all_pit_stocks = sorted(pit_index.get_level_values("instrument").unique().tolist())
    print(f"[Phase 1] PIT CSI 300 stock-days: {len(pit_index):,}, unique historical stocks: {len(all_pit_stocks)}", flush=True)

    # 3. Fetch Alpha158 + 10-horizon labels over the UNION of all historical CSI 300 stocks
    #    (so newly added constituents on rebalance days have real pre-entry history, no synthetic bfill!)
    fields, feature_names = Alpha158DL.get_feature_config(
        {
            "kbar": {},
            "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]},
            "rolling": {},
        }
    )
    horizons = list(range(1, 11))  # Matches official get_dataset.py (h=0..9 -> -(h+1))
    label_names = [f"RET_{h}D" for h in horizons]
    label_exprs = [f"Ref($close, -{h}) / Ref($close, -1) - 1" for h in horizons]

    print(
        f"[Phase 1] Computing Alpha158 ({len(feature_names)} features) + {len(label_names)} labels "
        f"for {len(all_pit_stocks)} historical stocks ({history_start.date()}..{final_test_day.date()})...",
        flush=True,
    )
    t_feat = time.monotonic()
    raw_df = D.features(
        all_pit_stocks,
        [*fields, *label_exprs],
        start_time=history_start,
        end_time=final_test_day,
        freq="day",
        disk_cache=0,
    )
    raw_df = raw_df.swaplevel().sort_index()  # MultiIndex (datetime, instrument)
    raw_df.columns = [*feature_names, *label_names]
    print(f"[Phase 1] Feature extraction done in {time.monotonic() - t_feat:.1f}s; raw panel rows: {len(raw_df):,}", flush=True)

    # Verify all PIT stock-days exist in raw_df
    missing_pit = pit_index.difference(raw_df.index)
    if len(missing_pit) > 0:
        raise RuntimeError(f"Missing {len(missing_pit)} PIT stock-days in raw panel!")

    # Restrict panel to rows actually needed (all rows of historical CSI 300 stocks within sub_cal)
    # Replace +/-inf with NaN before fitting scaler
    feat_raw = raw_df[feature_names].replace([np.inf, -np.inf], np.nan)
    lbl_raw = raw_df[label_names].replace([np.inf, -np.inf], np.nan)

    # 4. Fit RobustZScoreNorm STRICTLY on train (2009-01-01..2019-12-31) PIT CSI 300 rows
    train_s, train_e = SPLITS["train"]
    pit_dates = pit_index.get_level_values("datetime")
    train_pit_index = pit_index[(pit_dates >= train_s) & (pit_dates <= train_e)]

    print(f"[Phase 1] Fitting RobustZScoreNorm strictly on {len(train_pit_index):,} train PIT rows...", flush=True)
    x_train_fit = feat_raw.loc[train_pit_index].to_numpy(dtype=np.float64)
    feat_med, feat_scale = compute_robust_zscore_params(x_train_fit)

    # Fit prior scaler strictly on train PIT dates (broadcasted by daily PIT count, matching Alpha158WithJKP)
    train_prior_rows = priors_sub.loc[train_pit_index.get_level_values("datetime")].to_numpy(dtype=np.float64)
    prior_med, prior_scale = compute_robust_zscore_params(train_prior_rows)

    # Check purged train scaler drift (audit-only comparison)
    train_days = sub_cal[(sub_cal >= train_s) & (sub_cal <= train_e)]
    purged_train_end = train_days[-PURGE_DAYS - 1]
    train_purged_pit_index = pit_index[(pit_dates >= train_s) & (pit_dates <= purged_train_end)]
    feat_med_p, feat_scale_p = compute_robust_zscore_params(
        feat_raw.loc[train_purged_pit_index].to_numpy(dtype=np.float64)
    )
    scaler_purge_max_med_diff = float(np.max(np.abs(feat_med - feat_med_p)))
    scaler_purge_max_scale_diff = float(np.max(np.abs(feat_scale - feat_scale_p)))

    # Transform entire 2D feature panel & daily prior table using train-only parameters
    features_2d = apply_robust_zscore(feat_raw.to_numpy(dtype=np.float64), feat_med, feat_scale)
    priors_by_date = apply_robust_zscore(priors_sub.to_numpy(dtype=np.float64), prior_med, prior_scale)

    if not np.isfinite(features_2d).all():
        raise RuntimeError("Non-finite values in normalized features_2d!")
    if not np.isfinite(priors_by_date).all():
        raise RuntimeError("Non-finite values in normalized priors_by_date!")

    cal_to_pos = {ts: i for i, ts in enumerate(sub_cal)}
    panel_dt = raw_df.index.get_level_values("datetime")
    row_date_idx = np.fromiter((cal_to_pos[d] for d in panel_dt), dtype=np.int32, count=len(panel_dt))
    calendar_dates_str = sub_cal.strftime("%Y-%m-%d").to_numpy(dtype="U10")

    # 5. Prepare each split with strict zero-leakage guarantees, then compact panel to referenced rows only
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "scaler_stats.npz",
        feat_med=feat_med,
        feat_scale=feat_scale,
        prior_med=prior_med,
        prior_scale=prior_scale,
        feat_med_purged=feat_med_p,
        feat_scale_purged=feat_scale_p,
    )

    manifest: dict = {
        "protocol": "Option A: CSI 300 Paper Split (2009-2024) + Post-Paper True OOS (2025)",
        "provider_uri": str(args.provider.resolve()),
        "jkp_path": str(args.factors.resolve()),
        "history_len": HISTORY,
        "purge_gap_days": PURGE_DAYS,
        "feature_names": list(feature_names),
        "prior_names": list(priors_sub.columns),
        "label_names": label_names,
        "label_expressions": label_exprs,
        "target_column": "RET_5D (index 4: Ref($close, -5) / Ref($close, -1) - 1)",
        "known_official_quirk": "RET_1D (index 0) is Ref($close,-1)/Ref($close,-1)-1 == 0 identically in official get_dataset.py; preserved for Track A exact shape compatibility.",
        "prior_aggregation": "Strict t-1 shift followed by 20-day rolling cumulative log-return (zero same-day leakage).",
        "scaler_fit_window": [str(train_days[0].date()), str(train_days[-1].date())],
        "scaler_fit_stock_days": int(len(train_pit_index)),
        "scaler_purge_sensitivity": {
            "purged_train_end": str(purged_train_end.date()),
            "max_abs_median_diff": scaler_purge_max_med_diff,
            "max_abs_scale_diff": scaler_purge_max_scale_diff,
        },
        "splits": {},
    }

    split_names_ordered = ["train", "valid", "test_paper", "test_2025"]
    staged_splits: dict[str, dict] = {}
    used_row_chunks: list[np.ndarray] = []

    for part in split_names_ordered:
        s_str, e_str = SPLITS[part]
        is_learn = part in {"train", "valid"}
        part_pit = pit_index[(pit_dates >= s_str) & (pit_dates <= e_str)]
        part_lbl_raw = lbl_raw.loc[part_pit]

        if is_learn:
            # Drop rows where ANY of the 10 forward horizons is NaN (matches Qlib DropnaLabel on DK_L)
            valid_mask = part_lbl_raw.notna().all(axis=1)
            part_index = part_pit[valid_mask.to_numpy()]
            part_lbl_clean = part_lbl_raw.loc[part_index]
            labels_arr = cs_rank_norm_matrix(part_lbl_clean)
            raw_ret_5d_arr = part_lbl_clean["RET_5D"].to_numpy(dtype=np.float32)
            dropped_na_rows = int((~valid_mask).sum())
        else:
            # Test splits: NEVER drop rows with missing future returns (prevents lookahead filtering!)
            part_index = part_pit
            labels_arr = part_lbl_raw.to_numpy(dtype=np.float32)
            raw_ret_5d_arr = part_lbl_raw["RET_5D"].to_numpy(dtype=np.float32)
            dropped_na_rows = 0

        # Build lookback window row indices strictly using dates <= t
        win_idx, padded_cells, padded_samples = build_lookback_windows(
            raw_df.index, part_index, cal_to_pos, history=HISTORY
        )
        samp_dt = part_index.get_level_values("datetime")
        samp_didx = np.fromiter((cal_to_pos[d] for d in samp_dt), dtype=np.int32, count=len(samp_dt))
        samp_inst = part_index.get_level_values("instrument").to_numpy(dtype="U16")

        # Purge mask: for train/valid, drop the final PURGE_DAYS trading days so latest RET_10D <= split end
        unique_part_days = sub_cal[(sub_cal >= s_str) & (sub_cal <= e_str)]
        if is_learn:
            purge_cutoff = unique_part_days[-PURGE_DAYS - 1]
            purged_keep = np.asarray(samp_dt <= purge_cutoff, dtype=bool)
            purged_last_full_loc = int(full_cal.get_loc(purge_cutoff))
            purged_latest_label_date = str(full_cal[purged_last_full_loc + PURGE_DAYS].date())
        else:
            purge_cutoff = unique_part_days[-1]
            purged_keep = np.ones(len(part_index), dtype=bool)
            purged_latest_label_date = str(
                full_cal[int(full_cal.get_loc(unique_part_days[-1])) + PURGE_DAYS].date()
            )

        official_latest_label_date = str(
            full_cal[int(full_cal.get_loc(unique_part_days[-1])) + PURGE_DAYS].date()
        )

        if is_learn and not np.isfinite(labels_arr).all():
            raise RuntimeError(f"Non-finite learn labels in {part}")
        if not np.all(row_date_idx[win_idx] <= samp_didx[:, None]):
            raise RuntimeError(f"LOOKAHEAD DETECTED in {part} window indices!")

        used_row_chunks.append(np.unique(win_idx))
        staged_splits[part] = {
            "window_row_idx": win_idx,
            "sample_date_idx": samp_didx,
            "instruments": samp_inst,
            "labels": labels_arr,
            "raw_ret_5d": raw_ret_5d_arr,
            "purged_keep_mask": purged_keep,
        }

        daily_counts = pd.Series(samp_dt).value_counts().sort_index()
        manifest["splits"][part] = {
            "requested": [s_str, e_str],
            "first_date": str(unique_part_days[0].date()),
            "last_date": str(unique_part_days[-1].date()),
            "trading_days": int(len(unique_part_days)),
            "stock_days": int(len(part_index)),
            "dropped_na_label_rows": dropped_na_rows,
            "usable_ret_5d_count": int(np.isfinite(raw_ret_5d_arr).sum()),
            "usable_ret_5d_fraction": round(float(np.isfinite(raw_ret_5d_arr).mean()), 6),
            "daily_stock_count_min": int(daily_counts.min()),
            "daily_stock_count_median": float(daily_counts.median()),
            "daily_stock_count_max": int(daily_counts.max()),
            "padded_lookback_samples": int(padded_samples),
            "padded_lookback_cells": int(padded_cells),
            "padded_lookback_cell_fraction": round(float(padded_cells / (len(part_index) * HISTORY)), 6),
            "official_latest_ret10d_date": official_latest_label_date,
            "purged_cutoff_date": str(purge_cutoff.date()),
            "purged_trading_days": int(len(unique_part_days) - (PURGE_DAYS if is_learn else 0)),
            "purged_stock_days": int(purged_keep.sum()),
            "purged_latest_ret10d_date": purged_latest_label_date,
        }

    # Compact features_2d to ONLY rows actually referenced by lookback windows (cuts disk/RAM >50%)
    used_rows = np.unique(np.concatenate(used_row_chunks))
    old_to_new = np.full(len(features_2d), -1, dtype=np.int32)
    old_to_new[used_rows] = np.arange(len(used_rows), dtype=np.int32)
    compact_features = features_2d[used_rows]
    compact_row_date_idx = row_date_idx[used_rows]

    shared_path = args.out / "panel_shared.npz"
    np.savez(
        shared_path,
        features_2d=compact_features,
        priors_by_date=priors_by_date,
        row_date_idx=compact_row_date_idx,
        calendar_dates=calendar_dates_str,
    )
    manifest["panel_shared"] = {
        "raw_union_panel_rows": int(len(raw_df)),
        "compacted_referenced_rows": int(len(used_rows)),
        "unique_historical_stocks": int(len(all_pit_stocks)),
        "calendar_span": [str(sub_cal[0].date()), str(sub_cal[-1].date())],
        "calendar_days": int(len(sub_cal)),
        "file_size_mb": round(shared_path.stat().st_size / (1024 * 1024), 2),
    }

    for part in split_names_ordered:
        d = staged_splits[part]
        remapped = old_to_new[d["window_row_idx"]]
        if (remapped < 0).any():
            raise RuntimeError(f"Compaction remap error in {part}")
        d["window_row_idx"] = remapped
        sp_path = args.out / f"split_{part}.npz"
        np.savez(sp_path, **d)
        manifest["splits"][part]["file_size_mb"] = round(sp_path.stat().st_size / (1024 * 1024), 2)
        print(f"[Phase 1] Saved {part}: {manifest['splits'][part]}", flush=True)

    # Raw feature coverage audit over PIT rows
    pit_raw_feat = feat_raw.loc[pit_index]
    manifest["raw_pit_feature_audit"] = {
        "total_pit_stock_days": int(len(pit_raw_feat)),
        "finite_feature_fraction": round(float(np.isfinite(pit_raw_feat.to_numpy()).mean()), 6),
        "vwap0_finite_fraction": round(float(np.isfinite(pit_raw_feat["VWAP0"].to_numpy()).mean()), 6),
    }
    manifest["total_cache_size_mb"] = round(
        sum(p.stat().st_size for p in args.out.glob("*.npz")) / (1024 * 1024), 2
    )
    manifest["build_seconds"] = round(time.monotonic() - t_start, 2)

    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Also mirror a copy in results/phase1/ for clean reporting
    res_dir = REPO_ROOT / "results/phase1"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Phase 1] Done in {manifest['build_seconds']}s. Total cache size: {manifest['total_cache_size_mb']} MB")


if __name__ == "__main__":
    main()
