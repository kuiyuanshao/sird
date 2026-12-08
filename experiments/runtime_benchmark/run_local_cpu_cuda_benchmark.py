"""Controlled local CPU vs CUDA runtime benchmark for SIRD-Boot and SIRD-Laplace.

Runs one SRS replicate (0001.csv) per setting (Nutrition, Survival SampleOE, VCCC)
using each setting's official YAML configuration (m=20) on both CUDA and CPU,
executing strictly one run at a time to avoid hardware contention.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Tuple

import torch
import yaml

PROJECT_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()
)
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sird.sird import SIRD

BENCHMARK_DIR = Path(__file__).resolve().parent
CSV_PATH = BENCHMARK_DIR / "runtime_cpu_cuda_results.csv"
JSON_PATH = BENCHMARK_DIR / "runtime_cpu_cuda_results.json"

CSV_COLUMNS = [
    "setting",
    "dataset_variant",
    "method",
    "device",
    "hardware",
    "n_total",
    "n_val",
    "n_phase2_vars",
    "m",
    "train_s",
    "ggn_s",
    "fit_total_s",
    "impute_s",
    "total_s",
    "peak_vram_mb",
    "config_path",
    "data_path",
    "completed_utc",
]


def _load_data_info(script_path: Path, attr_name: str) -> Dict[str, List[str]]:
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, attr_name)


def _get_cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name).Trim()",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def _collect_hardware_metadata() -> Dict[str, Any]:
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_avail
        else None
    )
    return {
        "cpu_model": _get_cpu_model(),
        "cpu_logical_threads": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "gpu_model": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "os_platform": platform.platform(),
    }


def _build_benchmarks() -> List[Dict[str, Any]]:
    exp_root = PROJECT_ROOT / "experiments"

    nutri_info = _load_data_info(
        exp_root / "nutrition" / "03_run_simulation_sird_laplace.py",
        "data_info_srs",
    )
    surv_info = _load_data_info(
        exp_root / "survival" / "03_run_simulation_sird_laplace.py",
        "data_info_srs_oe",
    )
    vccc_info = _load_data_info(
        exp_root / "vccc" / "03_run_simulation_sird_laplace.py",
        "data_info_srs",
    )

    return [
        {
            "setting": "nutrition",
            "dataset_variant": "SRS/0001.csv",
            "data_path": exp_root / "nutrition" / "data" / "Sample" / "SRS" / "0001.csv",
            "config_dir": exp_root / "nutrition" / "data" / "Config",
            "data_info": nutri_info,
        },
        {
            "setting": "vccc",
            "dataset_variant": "SRS/0001.csv",
            "data_path": exp_root / "vccc" / "data" / "Sample" / "SRS" / "0001.csv",
            "config_dir": exp_root / "vccc" / "data" / "Config",
            "data_info": vccc_info,
        },
        {
            "setting": "survival",
            "dataset_variant": "SampleOE/SRS/0001.csv",
            "data_path": exp_root / "survival" / "data" / "SampleOE" / "SRS" / "0001.csv",
            "config_dir": exp_root / "survival" / "data" / "Config",
            "data_info": surv_info,
        },
    ]


def _load_existing_rows() -> List[Dict[str, Any]]:
    if JSON_PATH.exists():
        with JSON_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            return list(payload["results"])
    if not CSV_PATH.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(dict(r))
    return rows


def _save_results(rows: List[Dict[str, Any]], hardware_meta: Dict[str, Any]) -> None:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_COLUMNS})

    payload = {
        "benchmark_description": (
            "Single-replicate (SRS 0001.csv, m=20) wall-clock runtime comparison of "
            "SIRD-Boot and SIRD-Laplace on CPU and CUDA using official per-setting YAML configs."
        ),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_meta,
        "results": rows,
    }
    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _warmup_cuda() -> None:
    if torch.cuda.is_available():
        x = torch.randn((64, 64), device="cuda")
        _ = x @ x.T
        torch.cuda.synchronize()
        del x
        torch.cuda.empty_cache()


def run_single(
    spec: Dict[str, Any],
    method: str,
    device_str: str,
    hardware_meta: Dict[str, Any],
) -> Dict[str, Any]:
    config_file = spec["config_dir"] / f"best_config_sird_{method}.yaml"
    data_path: Path = spec["data_path"]
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing config file: {config_file}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing data file: {data_path}")

    with config_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(device_str)
    hw_label = hardware_meta["gpu_model"] if device.type == "cuda" else hardware_meta["cpu_model"]

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    print(
        f"\n[START] setting={spec['setting']} ({spec['dataset_variant']}) | "
        f"method={method} | device={device_str} ({hw_label})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="sird_bench_") as tmpdir:
        tmp_parquet = Path(tmpdir) / f"{spec['setting']}_{method}_{device_str}.parquet"

        _sync_if_cuda(device)
        t0 = perf_counter()

        sird_mod = SIRD(cfg, spec["data_info"], device=device)
        sird_mod.fit(str(data_path))

        _sync_if_cuda(device)
        t1 = perf_counter()

        sird_mod.impute(save_path=str(tmp_parquet))

        _sync_if_cuda(device)
        t2 = perf_counter()

        if not tmp_parquet.is_file() or tmp_parquet.stat().st_size == 0:
            raise RuntimeError(f"Expected non-empty parquet output at {tmp_parquet}")

        n_total = int(len(sird_mod.raw_df))
        n_val = int(len(sird_mod.valid_rows))
        train_s = float(getattr(sird_mod, "fit_s", 0.0))
        ggn_s = float(getattr(sird_mod, "ggn_s", 0.0))
        m_val = int(sird_mod.m)
        n_phase2_vars = int(len(spec["data_info"]["phase2_vars"]))

    fit_total_s = t1 - t0
    impute_s = t2 - t1
    total_s = t2 - t0

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if device.type == "cuda"
        else ""
    )

    del sird_mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row: Dict[str, Any] = {
        "setting": spec["setting"],
        "dataset_variant": spec["dataset_variant"],
        "method": method,
        "device": device_str,
        "hardware": hw_label,
        "n_total": n_total,
        "n_val": n_val,
        "n_phase2_vars": n_phase2_vars,
        "m": m_val,
        "train_s": round(train_s, 3),
        "ggn_s": round(ggn_s, 3),
        "fit_total_s": round(fit_total_s, 3),
        "impute_s": round(impute_s, 3),
        "total_s": round(total_s, 3),
        "peak_vram_mb": peak_vram_mb,
        "config_path": str(config_file),
        "data_path": str(data_path),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }

    print(
        f"[DONE]  setting={spec['setting']} | method={method} | device={device_str} | "
        f"train={row['train_s']:.2f}s | ggn={row['ggn_s']:.2f}s | "
        f"impute={row['impute_s']:.2f}s | total={row['total_s']:.2f}s",
        flush=True,
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CPU/CUDA SIRD runtime benchmark.")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cuda", "cpu"],
        choices=["cuda", "cpu"],
    )
    parser.add_argument(
        "--settings",
        nargs="+",
        default=["nutrition", "vccc", "survival"],
        choices=["nutrition", "vccc", "survival"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["laplace", "bootstrap"],
        choices=["laplace", "bootstrap"],
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run combinations even if already present in runtime_cpu_cuda_results.csv.",
    )
    args = parser.parse_args()

    hardware_meta = _collect_hardware_metadata()
    print("Hardware metadata:", json.dumps(hardware_meta, indent=2), flush=True)

    if "cuda" in args.devices and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    specs_by_name = {s["setting"]: s for s in _build_benchmarks()}
    rows = [] if args.force else _load_existing_rows()
    completed_keys: set[Tuple[str, str, str]] = {
        (r["setting"], r["method"], r["device"]) for r in rows
    }

    if "cuda" in args.devices:
        _warmup_cuda()

    for device_str in args.devices:
        for setting in args.settings:
            spec = specs_by_name[setting]
            for method in args.methods:
                key = (setting, method, device_str)
                if key in completed_keys and not args.force:
                    print(f"[SKIP] Already recorded: {key}", flush=True)
                    continue
                row = run_single(spec, method, device_str, hardware_meta)
                rows = [
                    r
                    for r in rows
                    if (r["setting"], r["method"], r["device"]) != key
                ]
                rows.append(row)
                completed_keys.add(key)
                _save_results(rows, hardware_meta)

    print(f"\nAll requested benchmarks finished. Saved to {CSV_PATH} and {JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
