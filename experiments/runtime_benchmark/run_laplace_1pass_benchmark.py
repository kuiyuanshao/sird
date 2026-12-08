"""Run the 6 SIRD-Laplace (1-pass) local workstation benchmarks (CUDA and CPU) using the exact protocol of run_local_cpu_cuda_benchmark.py."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from run_local_cpu_cuda_benchmark import (
    BENCHMARK_DIR,
    CSV_COLUMNS,
    _build_benchmarks,
    _collect_hardware_metadata,
    _warmup_cuda,
    run_single,
)

OUT_CSV = BENCHMARK_DIR / "runtime_laplace_1pass_results.csv"
OUT_JSON = BENCHMARK_DIR / "runtime_laplace_1pass_results.json"


def _save(rows: List[Dict[str, Any]], hardware_meta: Dict[str, Any]) -> None:
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_COLUMNS})
    payload = {
        "benchmark_description": (
            "Single-replicate (SRS 0001.csv, m=20) wall-clock runtime of 1-pass SIRD-Laplace "
            "on CUDA and CPU using official per-setting YAML configs."
        ),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_meta,
        "results": rows,
    }
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    hardware_meta = _collect_hardware_metadata()
    print("Hardware metadata:", json.dumps(hardware_meta, indent=2), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")

    specs_by_name = {s["setting"]: s for s in _build_benchmarks()}
    rows: List[Dict[str, Any]] = []
    _warmup_cuda()

    for device_str in ("cuda", "cpu"):
        for setting in ("nutrition", "vccc", "survival"):
            row = run_single(specs_by_name[setting], "laplace", device_str, hardware_meta)
            rows.append(row)
            _save(rows, hardware_meta)

    print(f"\nFinished all 6 1-pass Laplace runs -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
