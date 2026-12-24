"""GIFT-Eval training windows for PaCTS.

Split multivariate records into individual variates. For each series, cap the
available prefix at both 90% and the start of the official test windows.
Use the per-series training boundary to sample validation targets.
"""

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import datasets
import numpy as np
import torch
from dotenv import load_dotenv
from gluonts.dataset import DataEntry
from gluonts.dataset.common import ProcessDataEntry
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from gluonts.transform import InstanceSplitter
except Exception as e:
    raise ImportError(
        "Cannot import GluonTS InstanceSplitter. Please check your gluonts installation/version."
    ) from e


def _worker_init_fn(worker_id):
    """Fixed seed per worker for reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def itemize_start(entry: DataEntry) -> DataEntry:
    if "start" in entry and hasattr(entry["start"], "item"):
        entry["start"] = entry["start"].item()
    return entry


def _as_DT(y: np.ndarray) -> Tuple[np.ndarray, bool]:
    """把 2D target 统一为 [D, T]，返回 (y_DT, transposed_flag)。"""
    if y.ndim != 2:
        raise ValueError(f"_as_DT expects 2D, got {y.ndim}D shape={y.shape}")
    if y.shape[0] > y.shape[1]:
        return (np.transpose(y, (1, 0)), True)
    return (y, False)


M4_PRED_LENGTH_MAP = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
PRED_LENGTH_MAP = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}


def gift_eval_short_horizon(task_name: str, freq: str) -> Optional[int]:
    """该任务在 GIFT-Eval short term 的官方评测 horizon;freq 无法识别时返回 None。"""
    base = str(freq).lstrip("0123456789").split("-")[0].upper()
    base = {"MIN": "T", "ME": "M", "MS": "M", "YE": "A", "Y": "A", "QE": "Q"}.get(
        base, base
    )
    table = M4_PRED_LENGTH_MAP if "m4" in task_name.lower() else PRED_LENGTH_MAP
    return table.get(base)


GIFTEVAL_TEST_LEN = {
    "LOOP_SEATTLE/5T": 10800,
    "LOOP_SEATTLE/H": 1440,
    "bitbrains_rnd/5T": 1440,
    "bizitobs_l2c/5T": 3600,
    "bizitobs_application": 1200,
    "solar/10T": 5760,
    "solar/H": 1440,
    "SZ_TAXI/15T": 720,
    "us_births/D": 600,
    "M_DENSE/H": 2160,
    "jena_weather/H": 1440,
    "jena_weather/10T": 5760,
    "ett2/15T": 7200,
    "bizitobs_service": 1200,
    "ett2/H": 2160,
    "ett1/15T": 7200,
    "ett1/H": 2160,
    "electricity/H": 3840,
    "electricity/15T": 14400,
    "kdd_cup_2018_with_missing/H": 1440,
    "bitbrains_fast_storage/5T": 1440,
    "electricity/D": 150,
    "electricity/W": 24,
    "m4_monthly": 18,
    "m4_quarterly": 8,
    "m4_yearly": 6,
    "m4_daily": 14,
    "m4_hourly": 48,
    "m4_weekly": 13,
    "solar/D": 60,
    "kdd_cup_2018_with_missing/D": 60,
    "bitbrains_fast_storage/H": 96,
    "bitbrains_rnd/H": 96,
    "bizitobs_l2c/H": 720,
    "car_parts_with_missing": 12,
    "covid_deaths": 30,
    "ett1/D": 90,
    "hierarchical_sales/D": 210,
    "hierarchical_sales/W": 32,
    "hospital": 12,
    "LOOP_SEATTLE/D": 60,
    "M_DENSE/D": 90,
    "restaurant": 30,
    "SZ_TAXI/H": 96,
    "temperature_rain_with_missing": 90,
    "us_births/W": 112,
    "saugeenday/M": 84,
    "saugeenday/D": 600,
}
STRICT_TEST_CUT = True
print(
    f"[test-cut] STRICT_TEST_CUT={('ON' if STRICT_TEST_CUT else 'off')}{(f' (按官方窗口收紧 {len(GIFTEVAL_TEST_LEN)} 个 task 的切点)' if STRICT_TEST_CUT else ' (沿用固定 90% 切点)')}"
)


@dataclass
class TaskSpec:
    name: str
    series_fraction: Optional[float] = None
    max_series: Optional[int] = None
    weight: Optional[float] = None
    freq_override: Optional[str] = None
    storage_env_var: Optional[str] = None


class GiftEvalPretrainSeriesDataset(Dataset):
    """
    Map-style Dataset with time-based train/val split.
    All series appear in both train and val pools.
    Split is done by time truncation in __getitem__.
    """

    TRAIN_END_RATIO = 0.89

    def __init__(
        self,
        tasks: Sequence[TaskSpec],
        split: str = "train",
        val_fraction: float = 0.1,
        storage_env_var: str = "GIFT_EVAL",
        seed: int = 0,
        context_length: int = 2048,
        prediction_length: int = 64,
        horizon_mask_tasks: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        load_dotenv()
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        self.split = split
        self.val_fraction = float(val_fraction)
        self.seed = int(seed)
        self.context_length = int(context_length)
        self.prediction_length = int(prediction_length)
        self.default_storage_env_var = storage_env_var
        if split == "train":
            print(
                f"[test-cut/effective] STRICT_TEST_CUT={('ON' if STRICT_TEST_CUT else 'off')}  (这一行才是可信的验收信号)"
            )
        self.gifteval_prefix_ratio = 0.9
        self.horizon_mask_tasks = (
            set(horizon_mask_tasks) if horizon_mask_tasks else set()
        )
        self._specs: List[TaskSpec] = []
        self._hf: List[datasets.Dataset] = []
        self._process: List[ProcessDataEntry] = []
        self._names: List[str] = []
        self._series_pool: List[np.ndarray] = []
        self._task_example_count: List[int] = []
        self._env_vars: List[str] = []
        self._train_pred_len: List[Optional[int]] = []
        self._min_val_series_len: int = 10**9
        self.index: List[Tuple[int, int, int]] = []
        for spec in tasks:
            env_var = spec.storage_env_var or self.default_storage_env_var
            root = Path(os.getenv(env_var, ""))
            if not root.exists():
                print(
                    f"[GiftEvalDataset] env {env_var} invalid or path not exists: {root}"
                )
                continue
            ds_path = root / spec.name
            if not ds_path.exists():
                print(f"[GiftDataset] skip {ds_path} (not exists)")
                continue
            hf = datasets.load_from_disk(str(ds_path)).with_format("numpy")
            if spec.series_fraction is not None:
                n0 = len(hf)
                k = max(1, int(math.floor(n0 * float(spec.series_fraction))))
                hf = hf.shuffle(seed=self.seed).select(range(k))
            if spec.max_series is not None:
                hf = hf.select(range(min(int(spec.max_series), len(hf))))
            n = len(hf)
            if n < 1:
                continue
            if spec.freq_override is not None:
                freq = spec.freq_override
            else:
                if "freq" not in hf.features:
                    raise KeyError(f"Task {spec.name} has no 'freq' field.")
                freq = hf[0]["freq"]
            y0 = hf[0]["target"]
            one_dim = getattr(y0, "ndim", 1) == 1
            process = ProcessDataEntry(freq=freq, one_dim_target=one_dim)
            pool = np.arange(n)
            if getattr(y0, "ndim", 1) == 1:
                D = 1
            elif y0.ndim == 2:
                yDT, _ = _as_DT(np.asarray(y0))
                D = int(yDT.shape[0])
            else:
                raise ValueError(
                    f"Unsupported target ndim={y0.ndim} in task {spec.name}"
                )
            check_n = min(n, 10)
            for ci in range(check_n):
                yi = np.asarray(hf[ci]["target"])
                if yi.ndim == 2:
                    yi_dt, _ = _as_DT(yi)
                    series_len = yi_dt.shape[1]
                else:
                    series_len = yi.shape[0]
                T_avail = (
                    int(series_len * self.gifteval_prefix_ratio)
                    if env_var == "GIFT_EVAL"
                    else series_len
                )
                T_train = int(T_avail * self.TRAIN_END_RATIO)
                val_start = max(0, T_train - self.context_length)
                val_len = T_avail - val_start
                self._min_val_series_len = min(self._min_val_series_len, val_len)
            task_id = len(self._hf)
            self._specs.append(spec)
            self._hf.append(hf)
            self._process.append(process)
            self._names.append(spec.name)
            self._series_pool.append(pool)
            self._env_vars.append(env_var)
            tpl = None
            if spec.name in self.horizon_mask_tasks:
                h = gift_eval_short_horizon(spec.name, freq)
                if h is None:
                    print(f"[HorizonMask] ⚠️ {spec.name}: freq '{freq}' 无法识别,不截断")
                elif h < self.prediction_length:
                    tpl = int(h)
            self._train_pred_len.append(tpl)
            start_len = len(self.index)
            if D == 1:
                for row_idx in pool:
                    self.index.append((task_id, int(row_idx), -1))
            else:
                for row_idx in pool:
                    for d in range(D):
                        self.index.append((task_id, int(row_idx), d))
            self._task_example_count.append(len(self.index) - start_len)
        if len(self._hf) == 0 or len(self.index) == 0:
            raise ValueError("No data loaded. Check task list & GIFT_EVAL path.")
        self._task_example_count = [max(1, c) for c in self._task_example_count]
        self.val_min_past = min(
            self.context_length,
            max(0, self._min_val_series_len - self.prediction_length - 1),
        )
        n_series = sum((len(p) for p in self._series_pool))
        overlap_status = (
            "ZERO"
            if self.val_min_past >= self.context_length
            else f"PARTIAL (min_past={self.val_min_past})"
        )
        print(
            f"[DataLoader] split={self.split}, tasks={len(self._hf)}, total_series={n_series}, total_items={len(self.index)}, val_overlap={overlap_status}"
        )
        if self.horizon_mask_tasks:
            capped = {
                self._names[t]: self._train_pred_len[t]
                for t in range(len(self._names))
                if self._train_pred_len[t] is not None
            }
            missing = self.horizon_mask_tasks - set(self._names)
            print(
                f"[HorizonMask] split={self.split}, capped {len(capped)} tasks: {capped}"
            )
            if missing:
                print(f"[HorizonMask] ⚠️ 列表中但未加载的任务: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> DataEntry:
        task_id, row_idx, dim = self.index[i]
        hf = self._hf[task_id]
        process = self._process[task_id]
        name = self._names[task_id]
        row = hf[row_idx]
        entry: DataEntry = dict(row)
        entry.setdefault("item_id", f"{name}_{row_idx}")
        entry = itemize_start(entry)
        entry = process(entry)
        y = np.asarray(entry["target"])
        if dim >= 0:
            if y.ndim != 2:
                raise ValueError(
                    f"Expect 2D target when dim>=0, got {y.ndim}D shape={y.shape}"
                )
            yDT, _ = _as_DT(y)
            entry["target"] = yDT[dim]
            entry["item_id"] = f"{entry['item_id']}_dim{dim}"
        elif y.ndim == 2:
            yDT, _ = _as_DT(y)
            entry["target"] = yDT[0]
            entry["item_id"] = f"{entry['item_id']}_dim0"
        env_var = self._env_vars[task_id]
        if env_var == "GIFT_EVAL" and self.gifteval_prefix_ratio < 1.0:
            y1 = np.asarray(entry["target"])
            T = y1.shape[-1]
            cutoff = max(1, int(T * self.gifteval_prefix_ratio))
            if STRICT_TEST_CUT:
                tl = GIFTEVAL_TEST_LEN.get(name)
                if tl:
                    cutoff = max(1, min(cutoff, T - int(tl)))
            if cutoff < T:
                entry["target"] = y1[..., :cutoff]
        y2 = np.asarray(entry["target"])
        T_avail = y2.shape[-1]
        T_train = max(1, int(T_avail * self.TRAIN_END_RATIO))
        if self.split == "train":
            entry["target"] = y2[..., :T_train]
        else:
            val_start = max(0, T_train - self.context_length)
            entry["target"] = y2[..., val_start:T_avail]
        entry["task_name"] = name
        entry["_task_id"] = int(task_id)
        tpl = self._train_pred_len[task_id]
        entry["_train_pred_len"] = int(tpl) if tpl is not None else 0
        return entry

    def make_task_sampler(
        self,
        temperature_alpha: float = 0.5,
        epoch_size: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> WeightedRandomSampler:
        """Task temperature sampling: mass_i = N_i^alpha."""
        alpha = float(temperature_alpha)
        if epoch_size is None:
            epoch_size = len(self)
        task_mass = []
        for tid, spec in enumerate(self._specs):
            Ni = float(self._task_example_count[tid])
            if spec.weight is not None:
                mass = float(spec.weight)
            else:
                mass = Ni**alpha
            task_mass.append(mass)
        task_mass = np.asarray(task_mass, dtype=np.float64)
        weights = np.empty(len(self.index), dtype=np.float64)
        for j, (tid, _row, _dim) in enumerate(self.index):
            weights[j] = task_mass[tid] / float(self._task_example_count[tid])
        w = torch.as_tensor(weights, dtype=torch.double)
        return WeightedRandomSampler(
            weights=w,
            num_samples=int(epoch_size),
            replacement=True,
            generator=generator,
        )


from gluonts.transform.sampler import InstanceSampler, NumInstanceSampler


class ValBoundarySampler(InstanceSampler):
    """
    Per-series val sampler: min_past = this series' OWN train/val boundary, so the
    prediction window is guaranteed to start in the val region.

    The val slice built in __getitem__ is y[val_start : T_avail] with the train/val
    boundary at (T_train - val_start) inside the slice. That boundary is recoverable
    from the slice length alone:
      - long series  (val_start > 0):  boundary = context_length
      - short series (val_start == 0): boundary = int(TRAIN_END_RATIO * slice_len)
    both cases collapse to  min(context_length, int(train_end_ratio * slice_len))
    (off-by-one from double int() flooring is possible; a <=1-point overlap is
    negligible).

    Series whose val region is shorter than min_future yield no val instances
    (correct: better to drop them from val than to pollute the signal). Note this
    changes which datasets contribute to val loss — val losses are NOT directly
    comparable with runs using the old global-min_past sampler.
    """

    N: int = 4
    context_length: int = 4096
    train_end_ratio: float = 0.89
    deterministic: bool = True

    def __call__(self, ts: np.ndarray) -> np.ndarray:
        a, b = self._get_bounds(ts)
        T = ts.shape[self.axis]
        boundary = min(self.context_length, int(T * self.train_end_ratio))
        a = max(a, boundary)
        if b < a:
            return np.array([], dtype=int)
        if self.deterministic:
            return np.unique(np.linspace(a, b, num=self.N).round().astype(int))
        return np.random.randint(a, b + 1, size=self.N)


class InstanceCollateFn:
    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        num_instances_per_series: int = 1,
        allow_padding: bool = True,
        n_stats: int = 10,
        min_past: int = 0,
        min_future: Optional[int] = None,
        val_boundary: bool = False,
        train_end_ratio: float = 0.89,
    ):
        self.context_length = int(context_length)
        self.trim_lead_pad = int(0 or 0)
        self.prediction_length = int(prediction_length)
        self.n_stats = n_stats
        self.min_future = (
            int(min_future) if min_future is not None else int(prediction_length)
        )
        self.past_length = max(int(context_length), 0)
        self.num_instances = int(num_instances_per_series)
        self.val_boundary = bool(val_boundary)
        self.min_past = int(min_past)
        self.train_end_ratio = float(train_end_ratio)
        self._splitters: Dict[int, InstanceSplitter] = {}
        self.splitter = self._splitter_for(self.num_instances)
        self.allow_padding = bool(allow_padding)

    def _splitter_for(self, n: int) -> InstanceSplitter:
        n = max(1, int(n))
        if n in self._splitters:
            return self._splitters[n]
        if self.val_boundary:
            sampler = ValBoundarySampler(
                N=n,
                min_past=self.min_past,
                min_future=int(self.min_future),
                context_length=int(self.context_length),
                train_end_ratio=self.train_end_ratio,
            )
        else:
            sampler = NumInstanceSampler(
                N=n, min_past=self.min_past, min_future=int(self.min_future)
            )
        sp = InstanceSplitter(
            target_field="target",
            is_pad_field="is_pad",
            start_field="start",
            forecast_start_field="forecast_start",
            instance_sampler=sampler,
            past_length=self.past_length,
            future_length=self.prediction_length,
            time_series_fields=[],
            dummy_value=0.0,
        )
        self._splitters[n] = sp
        return sp

    def __call__(self, batch):
        splitter = self.splitter
        instances = list(splitter(batch, is_train=True))
        if len(instances) == 0:
            return {}
        past_list, future_list, pad_list = ([], [], [])
        task_id_list = []
        for ins in instances:
            past = np.asarray(ins["past_target"], dtype=np.float32)
            fut = np.asarray(ins["future_target"], dtype=np.float32)
            past = past.reshape(-1, 1) if past.ndim == 1 else past
            fut = fut.reshape(-1, 1) if fut.ndim == 1 else fut
            pad = np.asarray(ins["past_is_pad"], dtype=np.bool_)
            if 0 < fut.shape[0] < self.prediction_length:
                pad_len = self.prediction_length - fut.shape[0]
                fut = np.concatenate(
                    [fut, np.full((pad_len, fut.shape[1]), np.nan, dtype=np.float32)],
                    axis=0,
                )
            tpl = int(ins.get("_train_pred_len", 0) or 0)
            if 0 < tpl < fut.shape[0]:
                fut = fut.copy()
                fut[tpl:, :] = np.nan
            if (
                past.shape[0] != self.past_length
                or fut.shape[0] != self.prediction_length
            ):
                continue
            past_list.append(past)
            future_list.append(fut)
            pad_list.append(pad)
            task_id_list.append(int(ins.get("_task_id", -1)))
        if len(past_list) == 0:
            return {}
        vs = {p.shape[1] for p in past_list}
        if vs != {1}:
            raise ValueError("PaCTS training requires one variate per series")
        past = torch.from_numpy(np.stack(past_list, axis=0))
        future = torch.from_numpy(np.stack(future_list, axis=0))
        past_is_pad = torch.from_numpy(np.stack(pad_list, axis=0))
        past_observed = torch.isfinite(past) & ~past_is_pad.unsqueeze(-1)
        future_observed = torch.isfinite(future)
        past = torch.nan_to_num(past, nan=0.0, posinf=0.0, neginf=0.0)
        future = torch.nan_to_num(future, nan=0.0, posinf=0.0, neginf=0.0)
        result = {
            "past_target": past,
            "past_observed_target": past_observed,
            "past_is_pad": past_is_pad,
            "future_target": future,
            "future_observed_target": future_observed,
            "task_ids": torch.tensor(task_id_list, dtype=torch.long),
        }
        return result


def make_instance_collate_fn(
    context_length: int,
    prediction_length: int,
    num_instances_per_series: int = 1,
    allow_padding: bool = True,
    device=None,
    n_stats: int = 10,
    min_past: int = 0,
    min_future: Optional[int] = None,
    val_boundary: bool = False,
    train_end_ratio: float = 0.89,
):
    return InstanceCollateFn(
        context_length=context_length,
        prediction_length=prediction_length,
        num_instances_per_series=num_instances_per_series,
        allow_padding=allow_padding,
        n_stats=n_stats,
        min_past=min_past,
        min_future=min_future,
        val_boundary=val_boundary,
        train_end_ratio=train_end_ratio,
    )


def make_pretrain_loader_dataset(
    tasks: Sequence[TaskSpec],
    context_length: int,
    prediction_length: int,
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    temperature_alpha: float = 0.5,
    epoch_size: Optional[int] = None,
    use_sampler: bool = True,
    allow_padding: bool = True,
    num_instances_per_series: int = 1,
    val_fraction: float = 0.1,
    device: Optional[str] = None,
    n_stats: int = 10,
    seed: int = 0,
    storage_env_var: str = "GIFT_EVAL",
    min_future: Optional[int] = None,
    horizon_mask_tasks: Optional[Sequence[str]] = None,
) -> Tuple[GiftEvalPretrainSeriesDataset, DataLoader]:
    ds = GiftEvalPretrainSeriesDataset(
        tasks=tasks,
        split=split,
        val_fraction=val_fraction,
        storage_env_var=storage_env_var,
        seed=seed,
        context_length=context_length,
        prediction_length=prediction_length,
        horizon_mask_tasks=horizon_mask_tasks,
    )
    if split == "val":
        print(
            f"[Val collate] ValBoundarySampler: per-series min_past = min({context_length}, {ds.TRAIN_END_RATIO} * val_slice_len) (legacy global val_min_past would have been {ds.val_min_past})"
        )
    collate_fn = make_instance_collate_fn(
        context_length=context_length,
        prediction_length=prediction_length,
        num_instances_per_series=num_instances_per_series,
        allow_padding=allow_padding,
        device=None,
        n_stats=n_stats,
        min_past=0,
        min_future=min_future,
        val_boundary=split == "val",
        train_end_ratio=ds.TRAIN_END_RATIO,
    )
    sampler = None
    shuffle = False
    if use_sampler:
        gen = torch.Generator()
        gen.manual_seed(seed)
        sampler = ds.make_task_sampler(
            temperature_alpha=temperature_alpha, epoch_size=epoch_size, generator=gen
        )
        shuffle = False
    elif split == "val":
        idx = list(range(len(ds)))
        min_needed = batch_size * 4
        if len(idx) < min_needed:
            reps = (min_needed + len(idx) - 1) // len(idx)
            idx = (idx * reps)[:min_needed]
        sampler = idx
        shuffle = False
    else:
        sampler = None
        shuffle = False
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler=sampler,
        shuffle=shuffle,
        pin_memory=device is not None and str(device).startswith("cuda"),
        persistent_workers=num_workers > 0,
        collate_fn=collate_fn,
        drop_last=split == "train",
        worker_init_fn=_worker_init_fn,
        generator=torch.Generator().manual_seed(seed),
    )
    return (ds, loader)
