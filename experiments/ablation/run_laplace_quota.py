import gc
import json
import runpy
import sys
import traceback
from pathlib import Path
from secrets import randbits

import pyarrow.parquet as pq
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sird.sird as core
from sird.laplace_mi import LaplaceMI

ROOT = HERE / "simulations" / "LAPLACE_QUOTA"
PLAN = yaml.safe_load((HERE / "result_configs/config_laplace_quota.yaml").read_text())
GRID = [(k, c) for k, values in PLAN["grid"].items() for c in values]
assert len(set(GRID)) == 9 and all(0 <= c < k for k, c in GRID)


class SavedFit(core.SIRD):
    # When set, fit() loads these weights instead of training.
    cached = None

    def _train_single_model(self, train_rows, model_idx=0):
        if self.cached is None:
            return super()._train_single_model(train_rows, model_idx)
        self.model = core.SIRD_NET(self.config, self.device, self.dim_info).to(self.device)
        self.model.load_state_dict(self.cached["state"])
        self.model_list.append(self.model)

    def _fit_laplace(self, train_rows):
        self.train_rows = train_rows


# Save plain data, not the pickled object, so later code versions can still read it.
def save_fit(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "state": {key: v.detach().cpu() for key, v in obj.model_list[0].state_dict().items()},
        "seeds": dict(obj.laplace_seeds),
        "columns": list(obj.transformer.generated_columns),
    }, tmp)
    tmp.replace(path)


def load_fit(cfg, info, csv, path):
    cached = torch.load(path, map_location="cpu", weights_only=True)
    obj = SavedFit(cfg, info)
    obj.cached = cached
    obj.fit(csv, laplace_seeds=dict(cached["seeds"]))
    if obj.transformer.generated_columns != cached["columns"]:
        raise RuntimeError(f"{path}: the encoded columns differ from those the weights were fitted on.")
    obj.cached = None
    return obj


class BlockLaplace(LaplaceMI):
    def set_posterior(self, prior_precision, likelihood_scale=None):
        if self.subnet_size < 10000:
            return super().set_posterior(prior_precision, likelihood_scale)
        self.prior_precision = prior_precision
        assert self.likelihood_scale == 1 and likelihood_scale is None
        k = self.subnet_size
        precision = self.H_ggn.to(self.device)
        precision.diagonal().add_(prior_precision)
        lower = torch.linalg.cholesky(precision)
        del precision
        self.chol_cov = torch.empty_like(self.H_ggn)
        for j in range(0, k, 512):
            width = min(512, k - j)
            rhs = lower.new_zeros(k, width)
            rhs[j:j + width].diagonal().fill_(1)
            block = torch.linalg.solve_triangular(lower.T, rhs, upper=True)
            self.chol_cov[:, j:j + width].copy_(block)
        ev = self.eigvals
        return dict(k=k, prior_precision=prior_precision, h_trace=ev.sum().item(),
                    effective_dim=(ev / (ev + prior_precision)).sum().item())


def studies():
    for study in ("nutrition", "survival", "vccc"):
        folder = HERE.parent / study
        infos = runpy.run_path(str(folder / "03_run_simulation_sird_laplace.py"))["DATA_INFOS"]
        cfg = yaml.safe_load((folder / "data/Config/best_config_sird_laplace.yaml").read_text())
        assert cfg["sample"]["mi_approx"] == "LAPLACE"
        for name in (["SampleE", "SampleOE"] if study == "survival" else ["Sample"]):
            info = infos[name]["srs"] if study == "survival" else infos["srs"]
            yield (study.upper() if name == "Sample" else name,
                   folder / "data" / name / "SRS", cfg, info)


def run(study, digit, pair):
    name, folder, cfg, info = study
    base = ROOT / name
    k, c = pair
    target = base / f"K_{k:05d}_KC_{c:04d}" / f"{digit}.parquet"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fit = base / "fit_weights" / f"{digit}.pt"
    fit.parent.mkdir(exist_ok=True)
    csv = str(folder / f"{digit}.csv")
    print(name, digit, k, c, flush=True)
    if fit.exists():
        obj = load_fit(cfg, info, csv, fit)
    else:
        obj = SavedFit(cfg, info)
        obj.fit(csv)
        save_fit(obj, fit)
    obj.laplace_cfg.update(subnet_size=k, condition_quota=c)
    for key in obj.laplace_seeds:
        if key != "fit_seed":
            obj.laplace_seeds[key] = randbits(32)
    core.SIRD._fit_laplace(obj, obj.train_rows)
    assert obj.laplace_stats["k"] == k and obj.subnet_diagnostics["reserved"] == c
    tmp = target.with_suffix(".tmp")
    obj.impute(m=PLAN["m"], save_path=str(tmp))
    assert pq.ParquetFile(tmp).metadata.num_rows == len(obj.raw_df) * PLAN["m"]
    meta = dict(config=obj.config, seeds=obj.laplace_seeds, stats=obj.laplace_stats,
                k=k, kr=k-c, kc=c, mc_repeats=obj.laplace_model.mc_repeats)
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    tmp.replace(target)
    print("DONE", name, digit, k, c, flush=True)


if __name__ == "__main__":
    assert torch.cuda.is_available()
    torch.set_num_threads(6)
    core.LaplaceMI = BlockLaplace
    datasets = list(studies())
    for i in range(1, PLAN["replicates"] + 1):
        for study in datasets:
            assert (study[1] / f"{i:04d}.csv").exists()
    failures = []
    for i in range(1, PLAN["replicates"] + 1):
        for study in datasets:
            for pair in GRID:
                try:
                    run(study, f"{i:04d}", pair)
                except Exception:
                    traceback.print_exc()
                    failures.append((study[0], i, pair))
                    if len(failures) >= 3:
                        raise
                gc.collect()
                torch.cuda.empty_cache()
    print("Failures", failures)
    sys.exit(int(bool(failures)))

