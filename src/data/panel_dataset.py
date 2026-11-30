"""Memory-efficient, zero-leakage daily cross-sectional panel dataset for PRISM-VQ.

Instead of materializing a ~18 GB dense (N_stock_days, 20, 181) float32 tensor on disk,
we store a packed 2D panel of normalized stock features (N_rows, 158) and daily JKP
prior factors (N_dates, 13) alongside precomputed int32 lookback indices (N_samples, 20)
for each split. Slicing any trading day reconstructs the exact (N_t, 20, 181) cross-section
in < 0.2 ms with explicit (date, instruments, raw_ret_5d) metadata to prevent index drift.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class DailyCrossSectionBatch:
    """One trading day's cross-section with explicit alignment keys."""

    date: str
    instruments: np.ndarray  # shape (N_t,), str
    tensor: "torch.Tensor"  # shape (N_t, 20, 181), float32: [158 features | 13 priors | 10 labels]
    raw_ret_5d: np.ndarray  # shape (N_t,), float32, unnormalized 5D forward return (may contain NaN on test)


class CSIPanelDataset:
    """基于 cache/csi300_2009_2025/ 的轻量化沪深 300 面板数据集。"""

    def __init__(self, cache_dir: str | Path, split: str, purged: bool = False):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.purged = purged

        valid_splits = {"train", "valid", "test_paper", "test_2025"}
        if split not in valid_splits:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(valid_splits)}")

        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text(encoding="utf-8"))

        # Shared 2D panels (loaded once, ~850 MB total float32)
        with np.load(self.cache_dir / "panel_shared.npz", allow_pickle=False) as shared:
            self.features_2d: np.ndarray = shared["features_2d"]  # (N_rows, 158) float32
            self.priors_by_date: np.ndarray = shared["priors_by_date"]  # (N_cal, 13) float32
            self.row_date_idx: np.ndarray = shared["row_date_idx"]  # (N_rows,) int32
            self.calendar_dates: np.ndarray = shared["calendar_dates"]  # (N_cal,) U10

        with np.load(self.cache_dir / f"split_{split}.npz", allow_pickle=False) as sp:
            window_idx = sp["window_row_idx"]  # (N_samples, 20) int32
            sample_date_idx = sp["sample_date_idx"]  # (N_samples,) int32
            instruments = sp["instruments"]  # (N_samples,) str
            labels = sp["labels"]  # (N_samples, 10) float32 (CSRankNorm on train/valid, raw on test)
            raw_ret_5d = sp["raw_ret_5d"]  # (N_samples,) float32
            purged_mask = sp["purged_keep_mask"]  # (N_samples,) bool

        if purged and split in {"train", "valid"}:
            keep = purged_mask.astype(bool)
            window_idx = window_idx[keep]
            sample_date_idx = sample_date_idx[keep]
            instruments = instruments[keep]
            labels = labels[keep]
            raw_ret_5d = raw_ret_5d[keep]

        self.window_row_idx = window_idx
        self.sample_date_idx = sample_date_idx
        self.instruments = instruments
        self.labels = labels
        self.raw_ret_5d = raw_ret_5d

        # Group contiguous sample slices by trading day (samples are strictly sorted by date, instrument)
        unique_didx, starts, counts = np.unique(
            self.sample_date_idx, return_index=True, return_counts=True
        )
        # Verify contiguity
        if not np.all(starts[1:] == starts[:-1] + counts[:-1]):
            raise RuntimeError(f"Non-contiguous daily grouping detected in split {split}")

        self.day_date_idx = unique_didx
        self.day_dates = [str(self.calendar_dates[i]) for i in unique_didx]
        self.day_starts = starts
        self.day_counts = counts
        self.seq_len = int(self.window_row_idx.shape[1])
        self.num_features = int(self.features_2d.shape[1])
        self.num_priors = int(self.priors_by_date.shape[1])
        self.num_labels = int(self.labels.shape[1])

    def __len__(self) -> int:
        return len(self.day_dates)

    def get_day(self, day_pos: int) -> DailyCrossSectionBatch:
        s = int(self.day_starts[day_pos])
        e = s + int(self.day_counts[day_pos])
        w_idx = self.window_row_idx[s:e]  # (N_t, 20)
        n_t = e - s

        # Reconstruct (N_t, 20, 158) features
        feat = self.features_2d[w_idx]

        # Reconstruct (N_t, 20, 13) priors aligned to each timestep's actual calendar date
        w_didx = self.row_date_idx[w_idx]  # (N_t, 20)
        prior = self.priors_by_date[w_didx]

        # Labels live at the final timestep (matching official _get_data: batch[:, -1, 171:])
        # Populate only the final slot (and broadcast along time for strict compatibility with 3D format)
        lbl = np.broadcast_to(self.labels[s:e, None, :], (n_t, self.seq_len, self.num_labels))

        combined = np.concatenate([feat, prior, lbl], axis=-1).astype(np.float32, copy=False)
        import torch  # 延迟导入 torch，避免纯 GBDT 进程加载 libtorch 引发 OpenMP 冲突

        return DailyCrossSectionBatch(
            date=self.day_dates[day_pos],
            instruments=self.instruments[s:e],
            tensor=torch.from_numpy(combined),
            raw_ret_5d=self.raw_ret_5d[s:e],
        )

    def iter_days(self, shuffle: bool = False, seed: int | None = None) -> Iterator[DailyCrossSectionBatch]:
        order = np.arange(len(self))
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)
        for pos in order:
            yield self.get_day(int(pos))

    def get_flat_tabular(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return last-day tabular features (N, 171) + target + metadata for GBDT baselines (LightGBM)."""
        last_rows = self.window_row_idx[:, -1]
        x_feat = self.features_2d[last_rows]  # (N, 158)
        x_prior = self.priors_by_date[self.sample_date_idx]  # (N, 13)
        x = np.concatenate([x_feat, x_prior], axis=1).astype(np.float32, copy=False)
        y = self.labels[:, 4].astype(np.float32, copy=False)  # target_day=5 -> index 4
        dates = self.calendar_dates[self.sample_date_idx]
        return x, y, self.raw_ret_5d, dates, self.instruments
