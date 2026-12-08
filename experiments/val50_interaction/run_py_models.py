#!/usr/bin/env python3
"""Unified Python runner for the 50%-validation Neyman-INF interaction experiment.

Task grid (1 model x 1 replicate per Slurm array task):
  Default core array (--array=1-120):
    1-60:    nutrition   (1-20 gain, 21-40 sird_bootstrap, 41-60 sird_laplace)
    61-120:  survival_e  (61-80 gain, 81-100 sird_bootstrap, 101-120 sird_laplace)

  TabCSDI extension :
    121-140: nutrition   x tabcsdi (reps 1-20) (not submitted by default)
    141-160: survival_e  x tabcsdi (reps 1-20) (not submitted by default)
"""

import os
import sys
import yaml
import argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = next(p for p in SCRIPT_DIR.parents if (p / "pyproject.toml").is_file())
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

N_REPLICATES = 20
STUDIES = ("nutrition", "survival_e")
CORE_METHODS = ("gain", "sird_bootstrap", "sird_laplace")
ALL_METHODS = CORE_METHODS + ("tabcsdi",)

NUTRITION_DATA_INFO = {
    "cat_vars": [
        "idx", "usborn", "high_chol", "female",
        "bkg_pr", "bkg_o", "hypertension", "R", "W", "outcome_strata"
    ],
    "num_vars": [
        "id", "c_age", "c_bmi", "sbp",
        "ln_na_avg", "ln_k_avg", "ln_kcal_avg", "ln_protein_avg",
        "ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true",
        "inf"
    ],
    "phase2_vars": ["ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true"],
    "phase1_vars": ["ln_na_avg", "ln_k_avg", "ln_kcal_avg", "ln_protein_avg"]
}

SURVIVAL_OE_DATA_INFO = {
    "cat_vars": [
        "SEX", "RACE", "SMOKE", "EXER", "ALC", "INSURANCE", "REGION",
        "URBAN", "INCOME", "MARRIAGE", "HYPERTENSION", "EVENT", "EVENT_STAR",
        "rs10811661", "rs17584499", "rs7754840", "rs7756992", "rs9465871",
        "rs11708067", "rs17036101", "rs358806", "rs4402960", "rs4607103",
        "rs1111875", "rs4506565", "rs5015480", "rs5219", "rs9300039",
        "rs10811661_STAR", "rs7756992_STAR", "rs11708067_STAR", "rs17036101_STAR",
        "rs17584499_STAR", "rs1111875_STAR", "rs4402960_STAR", "rs4607103_STAR",
        "rs7754840_STAR", "rs9300039_STAR", "rs5015480_STAR", "rs9465871_STAR",
        "rs4506565_STAR", "rs5219_STAR", "rs358806_STAR",
        "SMOKE_STAR", "INCOME_STAR", "ALC_STAR", "EXER_STAR",
        "R", "W", "STRATA"
    ],
    "num_vars": [
        "ID", "AGE", "EDU", "HEIGHT", "BMI", "MED_Count",
        "Creatinine", "Urea", "Potassium", "Sodium", "Chloride",
        "Bicarbonate", "Calcium", "Magnesium", "Phosphate", "Triglyceride",
        "HDL", "LDL", "Hb", "HCT", "RBC", "WBC", "Platelet", "MCV", "RDW",
        "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils",
        "Na_INTAKE", "K_INTAKE", "KCAL_INTAKE", "PROTEIN_INTAKE", "AST",
        "ALT", "ALP", "GGT", "Bilirubin", "Albumin", "Globulin", "Protein",
        "Glucose", "F_Glucose", "HbA1c", "Insulin", "Ferritin", "SBP",
        "Temperature", "HR", "SpO2", "WEIGHT", "eGFR", "T_I", "C",
        "HbA1c_STAR", "Creatinine_STAR", "eGFR_STAR", "WEIGHT_STAR",
        "BMI_STAR", "EDU_STAR", "C_STAR", "T_I_STAR",
        "Glucose_STAR", "F_Glucose_STAR", "Insulin_STAR",
        "Na_INTAKE_STAR", "K_INTAKE_STAR", "KCAL_INTAKE_STAR", "PROTEIN_INTAKE_STAR"
    ],
    "phase2_vars": [
        "rs10811661", "rs7756992", "rs11708067", "rs17036101", "rs17584499", "rs1111875",
        "rs4402960", "rs4607103", "rs7754840", "rs9300039", "rs5015480", "rs9465871",
        "rs4506565", "rs5219", "rs358806",
        "HbA1c", "Creatinine", "eGFR", "WEIGHT", "BMI",
        "SMOKE", "INCOME", "ALC", "EXER", "EDU",
        "Glucose", "F_Glucose", "Insulin", "Na_INTAKE", "K_INTAKE",
        "KCAL_INTAKE", "PROTEIN_INTAKE", "C", "EVENT", "T_I"
    ],
    "phase1_vars": [
        "rs10811661_STAR", "rs7756992_STAR", "rs11708067_STAR", "rs17036101_STAR", "rs17584499_STAR", "rs1111875_STAR",
        "rs4402960_STAR", "rs4607103_STAR", "rs7754840_STAR", "rs9300039_STAR", "rs5015480_STAR", "rs9465871_STAR",
        "rs4506565_STAR", "rs5219_STAR", "rs358806_STAR",
        "HbA1c_STAR", "Creatinine_STAR", "eGFR_STAR", "WEIGHT_STAR", "BMI_STAR",
        "SMOKE_STAR", "INCOME_STAR", "ALC_STAR", "EXER_STAR", "EDU_STAR",
        "Glucose_STAR", "F_Glucose_STAR", "Insulin_STAR", "Na_INTAKE_STAR", "K_INTAKE_STAR",
        "KCAL_INTAKE_STAR", "PROTEIN_INTAKE_STAR", "C_STAR", "EVENT_STAR", "T_I_STAR"
    ]
}

SURVIVAL_E_DATA_INFO = {
    "cat_vars": [v for v in SURVIVAL_OE_DATA_INFO["cat_vars"] if v not in ("EVENT_STAR",)],
    "num_vars": [v for v in SURVIVAL_OE_DATA_INFO["num_vars"] if v not in ("C_STAR", "T_I_STAR")],
    "phase2_vars": [v for v in SURVIVAL_OE_DATA_INFO["phase2_vars"] if v not in ("C", "EVENT", "T_I")],
    "phase1_vars": [v for v in SURVIVAL_OE_DATA_INFO["phase1_vars"] if v not in ("C_STAR", "EVENT_STAR", "T_I_STAR")]
}

DATA_INFOS = {
    "nutrition": NUTRITION_DATA_INFO,
    "survival_e": SURVIVAL_E_DATA_INFO
}


def decode_task_id(task_id: int):
    core_total = len(STUDIES) * len(CORE_METHODS) * N_REPLICATES  # 120
    full_total = core_total + len(STUDIES) * N_REPLICATES         # 160
    if not (1 <= task_id <= full_total):
        raise ValueError(f"task_id must be in 1..{full_total} (got {task_id})")
    if task_id <= core_total:
        idx0 = task_id - 1
        per_study = len(CORE_METHODS) * N_REPLICATES
        study = STUDIES[idx0 // per_study]
        rem = idx0 % per_study
        method = CORE_METHODS[rem // N_REPLICATES]
        rep = (rem % N_REPLICATES) + 1
    else:
        idx0 = task_id - core_total - 1
        study = STUDIES[idx0 // N_REPLICATES]
        method = "tabcsdi"
        rep = (idx0 % N_REPLICATES) + 1
    return study, method, rep


def resolve_paths(study: str, method: str, rep: int):
    digit = str(rep).zfill(4)
    if study == "nutrition":
        root = SCRIPT_DIR / "nutrition"
        in_csv = root / "data" / "Sample" / "Neyman_INF" / f"{digit}.csv"
        out_pq = root / "simulations" / "Neyman_INF" / method / f"{digit}.parquet"
    else:
        st = "SampleE"
        root = SCRIPT_DIR / "survival"
        in_csv = root / "data" / st / "Neyman" / f"{digit}.csv"
        out_pq = root / "simulations" / st / "Neyman" / method / f"{digit}.parquet"
    cfg_yaml = root / "data" / "Config" / f"best_config_{method}.yaml"
    return cfg_yaml, in_csv, out_pq, digit


def run_task(study: str, method: str, rep: int, dry_run: bool = False, overwrite: bool = False):
    cfg_yaml, in_csv, out_pq, digit = resolve_paths(study, method, rep)
    print(f"[PY TASK] study={study} | method={method} | rep={digit} | cfg={cfg_yaml} | in={in_csv} | out={out_pq}")

    if not cfg_yaml.exists():
        raise FileNotFoundError(f"Missing config: {cfg_yaml}")
    if not in_csv.exists():
        raise FileNotFoundError(f"Missing sample CSV: {in_csv}")
    if dry_run:
        return

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    if out_pq.exists() and not overwrite:
        print(f"Output already exists, skipping: {out_pq}")
        return

    with open(cfg_yaml, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)
    data_info = DATA_INFOS[study]

    if method == "gain":
        from benchmarks.gain.gain import GAIN
        model = GAIN(base_config, data_info)
    elif method in ("sird_bootstrap", "sird_laplace"):
        from sird.sird import SIRD
        model = SIRD(base_config, data_info)
    elif method == "tabcsdi":
        from benchmarks.tabcsdi.tabcsdi import TabCSDI
        model = TabCSDI(base_config, data_info)
    else:
        raise ValueError(f"Unknown Python method: {method}")

    model.fit(str(in_csv))
    model.impute(save_path=str(out_pq))
    print(f"Done {study} | {method} | rep {digit}")


def main():
    parser = argparse.ArgumentParser(description="Unified Python runner (50% Neyman-INF, 20 reps, m=5).")
    parser.add_argument("--task_id", type=int, default=None)
    parser.add_argument("--study", type=str, default=None, choices=STUDIES)
    parser.add_argument("--method", type=str, default=None, choices=ALL_METHODS)
    parser.add_argument("--rep", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    overwrite = args.overwrite or os.environ.get("OVERWRITE", "").strip().lower() in ("1", "true", "yes")

    if args.task_id is None and args.study is None:
        env_tid = os.environ.get("SLURM_ARRAY_TASK_ID", "").strip()
        if env_tid:
            args.task_id = int(env_tid)

    if args.task_id is not None:
        study, method, rep = decode_task_id(args.task_id)
    else:
        if args.study is None or args.method is None or args.rep is None:
            raise SystemExit("Provide --task_id <1..120> (or 121..160 for TabCSDI) OR --study, --method, --rep.")
        study, method, rep = args.study, args.method, args.rep

    run_task(study, method, rep, dry_run=args.dry_run, overwrite=overwrite)


if __name__ == "__main__":
    main()
