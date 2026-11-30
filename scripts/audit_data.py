"""沪深 300 行情与 JKP 主题因子数据完整性核查脚本（2009–2025）。"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.build_dataset import build_factor_matrix  # noqa: E402
from src.models.config import resolve_jkp_csv, resolve_qlib_provider  # noqa: E402

PAPER_SPLITS = {
    "train": ("2009-01-01", "2019-12-31"),
    "valid": ("2020-01-01", "2021-12-31"),
    "test": ("2022-01-01", "2024-12-31"),
}

SPOT_CHECK_WINDOWS = [
    ("2009-01-05", "2009-01-16"),
    ("2015-06-01", "2015-06-12"),
    ("2019-12-16", "2019-12-31"),
    ("2022-01-04", "2022-01-17"),
    ("2024-12-16", "2024-12-31"),
]

CHECK_PACKAGES = [
    "torch",
    "pytorch_lightning",
    "qlib",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "lightgbm",
    "xgboost",
    "statsmodels",
    "matplotlib",
    "seaborn",
    "yaml",
    "einops",
    "pytest",
    "hydra",
    "omegaconf",
]


def check_packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in CHECK_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[pkg] = None
    return versions


def audit_csi300_constituents(provider_uri: Path) -> dict:
    inst_file = provider_uri / "instruments" / "csi300.txt"
    if not inst_file.exists():
        raise FileNotFoundError(f"Missing {inst_file}")

    rows = []
    with inst_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((parts[0], pd.Timestamp(parts[1]), pd.Timestamp(parts[2])))
    df = pd.DataFrame(rows, columns=["instrument", "start", "end"])
    distinct_stocks = int(df["instrument"].nunique())
    unique_start_dates = int(df["start"].nunique())
    unique_end_dates = int(df["end"].nunique())

    # Check point-in-time daily counts across 2009-2024 using Qlib D.list_instruments
    inst_dict = D.list_instruments(
        D.instruments("csi300"),
        start_time="2009-01-01",
        end_time="2024-12-31",
        as_list=False,
    )
    calendar = pd.DatetimeIndex(
        D.calendar(start_time="2009-01-01", end_time="2024-12-31", freq="day")
    )
    daily_counts = pd.Series(0, index=calendar, dtype=int)
    for spans in inst_dict.values():
        for s, e in spans:
            mask = (calendar >= pd.Timestamp(s)) & (calendar <= pd.Timestamp(e))
            daily_counts.loc[mask] += 1

    # Measure semi-annual turnover proxy by comparing constituent sets across years
    sample_dates = [
        pd.Timestamp("2009-06-01"),
        pd.Timestamp("2014-06-03"),
        pd.Timestamp("2019-06-03"),
        pd.Timestamp("2022-06-01"),
        pd.Timestamp("2024-06-03"),
    ]
    date_sets: dict[str, set[str]] = {}
    for dt in sample_dates:
        s_set = {
            code
            for code, spans in inst_dict.items()
            if any(pd.Timestamp(s) <= dt <= pd.Timestamp(e) for s, e in spans)
        }
        date_sets[str(dt.date())] = s_set

    overlap_2009_2024 = len(date_sets["2009-06-01"] & date_sets["2024-06-03"])
    overlap_2019_2024 = len(date_sets["2019-06-03"] & date_sets["2024-06-03"])

    return {
        "instrument_file_rows": len(df),
        "distinct_historical_stocks": distinct_stocks,
        "unique_entry_dates": unique_start_dates,
        "unique_exit_dates": unique_end_dates,
        "point_in_time_verified": bool(distinct_stocks > 400 and unique_start_dates > 10),
        "daily_count_2009_2024": {
            "min": int(daily_counts.min()),
            "p05": float(daily_counts.quantile(0.05)),
            "median": float(daily_counts.median()),
            "max": int(daily_counts.max()),
            "days_below_290": int((daily_counts < 290).sum()),
            "days_above_310": int((daily_counts > 310).sum()),
        },
        "constituent_counts_on_sample_dates": {k: len(v) for k, v in date_sets.items()},
        "overlap_2009_vs_2024": overlap_2009_2024,
        "overlap_2019_vs_2024": overlap_2019_2024,
    }


def audit_benchmark() -> dict:
    bench = D.features(
        ["SH000300"],
        ["$close", "$open", "$volume"],
        start_time="2009-01-01",
        end_time="2024-12-31",
        freq="day",
        disk_cache=0,
    )
    cal = pd.DatetimeIndex(
        D.calendar(start_time="2009-01-01", end_time="2024-12-31", freq="day")
    )
    if bench.empty:
        return {"available": False}
    close = bench["$close"].droplevel("instrument").reindex(cal)
    return {
        "available": True,
        "expected_days": len(cal),
        "finite_close_days": int(np.isfinite(close).sum()),
        "missing_close_days": int((~np.isfinite(close)).sum()),
        "first_close_date": str(close.first_valid_index().date()),
        "last_close_date": str(close.last_valid_index().date()),
        "first_close_value": float(close.dropna().iloc[0]),
        "last_close_value": float(close.dropna().iloc[-1]),
    }


def audit_jkp(factors_path: Path, full_calendar: pd.DatetimeIndex) -> dict:
    raw_df = pd.read_csv(factors_path, parse_dates=["date"])
    query = "location=='chn' and weighting=='vw_cap' and freq=='daily'"
    sub = raw_df.query(query)
    piv = sub.pivot(index="date", columns="name", values="ret").sort_index()
    prior_mat = build_factor_matrix(raw_df, query, full_calendar, window=20)

    # Check NaNs within 2008-11-01..2024-12-31 (needed for 20-day lookback of 2009-01-01)
    check_cal = full_calendar[(full_calendar >= "2008-11-01") & (full_calendar <= "2024-12-31")]
    prior_check = prior_mat.loc[check_cal]
    raw_aligned = piv.reindex(check_cal)

    missing_raw_days = raw_aligned.isna().any(axis=1)
    missing_prior_days = prior_check.isna().any(axis=1)

    return {
        "themes_count": int(prior_mat.shape[1]),
        "themes": list(prior_mat.columns),
        "raw_date_range": [str(piv.index.min().date()), str(piv.index.max().date())],
        "check_window": [str(check_cal[0].date()), str(check_cal[-1].date())],
        "check_trading_days": len(check_cal),
        "raw_days_with_any_nan": int(missing_raw_days.sum()),
        "raw_nan_sample_dates": [str(d.date()) for d in check_cal[missing_raw_days][:15]],
        "rolling20_days_with_any_nan": int(missing_prior_days.sum()),
        "rolling20_nan_sample_dates": [str(d.date()) for d in check_cal[missing_prior_days][:15]],
        "rolling20_nan_cell_fraction": float(prior_check.isna().mean().mean()),
    }


def audit_features_and_labels() -> dict:
    fields, names = Alpha158DL.get_feature_config(
        {
            "kbar": {},
            "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]},
            "rolling": {},
        }
    )
    label_5d = "Ref($close, -5) / Ref($close, -1) - 1"
    label_10d = "Ref($close, -10) / Ref($close, -1) - 1"
    raw_fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor"]

    window_reports = []
    for start, end in SPOT_CHECK_WINDOWS:
        df = D.features(
            D.instruments("csi300"),
            [*fields, label_5d, label_10d, *raw_fields],
            start_time=start,
            end_time=end,
            freq="day",
            disk_cache=0,
        )
        df.columns = [*names, "RET_5D", "RET_10D", *raw_fields]
        feat_df = df[names]
        finite_mask = np.isfinite(feat_df)
        per_feat_cov = finite_mask.mean(axis=0)
        entirely_missing = per_feat_cov[per_feat_cov == 0].index.tolist()
        low_cov = {
            k: round(float(v), 4)
            for k, v in per_feat_cov[per_feat_cov < 0.90].items()
        }
        daily_counts = df.groupby(level="datetime").size()
        window_reports.append(
            {
                "window": [start, end],
                "stock_days": int(len(df)),
                "daily_stocks_min": int(daily_counts.min()),
                "daily_stocks_max": int(daily_counts.max()),
                "finite_feature_fraction": round(float(finite_mask.values.mean()), 6),
                "entirely_missing_features": entirely_missing,
                "features_below_90pct_coverage": low_cov,
                "vwap0_finite_fraction": round(float(per_feat_cov["VWAP0"]), 6),
                "raw_vwap_finite_fraction": round(float(np.isfinite(df["$vwap"]).mean()), 6),
                "raw_factor_finite_fraction": round(float(np.isfinite(df["$factor"]).mean()), 6),
                "ret_5d_finite_fraction": round(float(np.isfinite(df["RET_5D"]).mean()), 6),
                "ret_10d_finite_fraction": round(float(np.isfinite(df["RET_10D"]).mean()), 6),
            }
        )
    return {
        "alpha158_feature_count": len(names),
        "spot_checks": window_reports,
    }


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
        default=ROOT / "results/phase0/data_audit.json",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    qlib.init(
        provider_uri=str(args.provider.resolve()),
        region="cn",
        kernels=1,
        joblib_backend="threading",
        dataset_cache=None,
        expression_cache=None,
    )
    full_cal = pd.DatetimeIndex(D.calendar(freq="day"))

    split_days = {}
    for split, (s, e) in PAPER_SPLITS.items():
        sub = full_cal[(full_cal >= s) & (full_cal <= e)]
        split_days[split] = {
            "requested": [s, e],
            "first_trading_day": str(sub[0].date()) if len(sub) else None,
            "last_trading_day": str(sub[-1].date()) if len(sub) else None,
            "trading_days": int(len(sub)),
        }

    # Check tail after 2024-12-31 needed for RET_5D and RET_10D on 2024-12-31
    tail_2025 = full_cal[full_cal > "2024-12-31"]
    pre_2009 = full_cal[full_cal < "2009-01-01"]

    report = {
        "provider_uri": str(args.provider.resolve()),
        "calendar_start": str(full_cal[0].date()),
        "calendar_end": str(full_cal[-1].date()),
        "total_calendar_days": int(len(full_cal)),
        "pre_2009_history_days": int(len(pre_2009)),
        "post_2024_label_tail_days": int(len(tail_2025)),
        "covers_paper_protocol_2009_2024": bool(
            len(pre_2009) >= 80 and len(tail_2025) >= 15
        ),
        "paper_splits": split_days,
        "csi300_constituents": audit_csi300_constituents(args.provider.resolve()),
        "benchmark_SH000300": audit_benchmark(),
        "jkp_china_factors": audit_jkp(args.factors.resolve(), full_cal),
        "alpha158_and_labels": audit_features_and_labels(),
        "packages": check_packages(),
        "audit_seconds": round(time.monotonic() - t0, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
