import copy
import json
import multiprocessing
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import randbits
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .data_transformer import DataTransformer
from .laplace_mi import LaplaceMI
from .laplace_subnet import select_condition_subnet
from .networks import BatchedSIRDNet, SIRD_NET
from .swag import SWAG

warnings.filterwarnings("ignore", message=".*Attempting to run cuBLAS.*")
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*'pin_memory' argument is set as true but not supported on MPS.*")


def _detect_cgroup_cpus():
    v2 = Path("/sys/fs/cgroup/cpu.max")
    if v2.is_file():
        try:
            parts = v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    return max(1, q // p)
        except (OSError, ValueError):
            pass
    q_f = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    p_f = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q_f.is_file() and p_f.is_file():
        try:
            q = int(q_f.read_text(encoding="utf-8").strip())
            p = int(p_f.read_text(encoding="utf-8").strip())
            if q > 0 and p > 0:
                return max(1, q // p)
        except (OSError, ValueError):
            pass
    return None


def resolve_cpu_workers(m: int, n_jobs=None, reserve: int = 2) -> int:
    host_logical = os.cpu_count() or 1
    host_physical = None
    try:
        import psutil
        host_physical = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    if not host_physical:
        host_physical = max(1, host_logical // 2) if host_logical >= 4 else host_logical

    external_caps = []
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if 0 < aff < host_logical:
                external_caps.append(aff)
        except OSError:
            pass
    cg = _detect_cgroup_cpus()
    if cg is not None:
        external_caps.append(cg)
    for var in ("SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS", "LSB_DJOB_NUMPROC", "NCPUS"):
        val = os.environ.get(var, "").strip()
        if val.isdigit() and int(val) > 0:
            external_caps.append(int(val))

    constrained = len(external_caps) > 0
    avail = min([host_logical, *external_caps]) if constrained else host_physical

    if n_jobs is None:
        env_jobs = os.environ.get("SIRD_NUM_WORKERS", "").strip()
        if env_jobs:
            try:
                n_jobs = int(env_jobs)
            except ValueError:
                n_jobs = None

    if n_jobs is not None:
        target = int(n_jobs) if int(n_jobs) > 0 else (avail + 1 + int(n_jobs))
    else:
        target = avail if constrained else (avail - int(reserve))

    return max(1, min(int(m), int(target)))


# Module-level so spawned workers can import it. Keep the loss in sync with SIRD.calc_loss.
def _cpu_bootstrap_worker(payload):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # interop pool already started
        pass

    device = torch.device("cpu")
    config = payload["config"]
    dim_info = payload["dim_info"]
    discrete = payload["discrete"]
    num_steps = int(payload["num_steps"])
    epochs = int(payload["epochs"])
    bs = int(payload["bs"])
    loss_num = float(payload["loss_num"])
    loss_cat = float(payload["loss_cat"])
    cat_sizes = payload["cat_sizes"]

    X_num = torch.from_numpy(payload["X_num"])
    X_cat = torch.from_numpy(payload["X_cat"])
    True_res = torch.from_numpy(payload["True_res"])
    Pi_prior = torch.from_numpy(payload["Pi_prior"])
    Covariates = torch.from_numpy(payload["Covariates"])
    alpha_bars = torch.from_numpy(payload["alpha_bars"])
    beta_bars = torch.from_numpy(payload["beta_bars"])
    log_post_w_s = torch.from_numpy(payload["log_post_w_s"])
    log_post_w_p = torch.from_numpy(payload["log_post_w_p"])
    post_beta_t = torch.from_numpy(payload["post_beta_t"])

    cat_groups = []
    cat_inv_perm = None
    identity_perm = True
    if cat_sizes:
        by_k = {}
        offset = 0
        for k in cat_sizes:
            by_k.setdefault(k, []).append(offset)
            offset += k
        perm = []
        for k, starts in by_k.items():
            cols = []
            for s in starts:
                cols.extend(range(s, s + k))
            perm.extend(cols)
            cat_groups.append((k, len(starts), torch.tensor(cols, dtype=torch.long)))
        identity_perm = (perm == list(range(offset)))
        if not identity_perm:
            inv = [0] * offset
            for new_pos, old_pos in enumerate(perm):
                inv[old_pos] = new_pos
            cat_inv_perm = torch.tensor(inv, dtype=torch.long)

    def _compute_post(x_t, x_start, x_proxy, lw_s, lw_p, bt):
        log_prior = torch.logaddexp(
            lw_s + torch.log(x_start + 1e-30),
            lw_p + torch.log(x_proxy + 1e-30),
        )
        p_proxy = (x_t * x_proxy).sum(dim=-1, keepdim=True)
        log_lik_noise = torch.log(bt * p_proxy + 1e-30)
        log_lik_stay = torch.log((1.0 - bt) + bt * p_proxy + 1e-30)
        log_unnorm = log_prior + x_t * log_lik_stay + (1.0 - x_t) * log_lik_noise
        return log_unnorm - torch.logsumexp(log_unnorm, dim=-1, keepdim=True)

    adam_cfg = config.get("train", {}).get("Adam", {})
    lr = float(adam_cfg.get("lr", 2.0e-4))
    wd = float(adam_cfg.get("weight_decay", 1.0e-6))
    n_val = X_num.shape[0]
    actual_bs = min(bs, n_val)
    total_needed = epochs * actual_bs
    n_ep = (total_needed + n_val - 1) // n_val
    B_float = float(actual_bs)

    results = []
    for slot, local_boot_idx, seed in payload["tasks"]:
        torch.manual_seed(int(seed))
        t_idx = torch.from_numpy(local_boot_idx).long()
        scores = torch.rand((n_ep, n_val))
        perms = scores.argsort(dim=-1).reshape(-1)[:total_needed]
        all_batches = t_idx[perms].reshape(epochs, actual_bs).contiguous()

        model = SIRD_NET(config, device, dim_info)
        model.train()
        optim = AdamW(model.parameters(), lr=lr, weight_decay=wd)

        for step in range(epochs):
            batch_idx = all_batches[step]
            optim.zero_grad(set_to_none=True)

            b_x_num = X_num[batch_idx]
            b_x_cat = X_cat[batch_idx]
            true_res_p2 = True_res[batch_idx]
            b_cond = Covariates[batch_idx]

            t = torch.randint(0, num_steps, (actual_bs,), dtype=torch.long)
            a_bar = alpha_bars[t].view(actual_bs, 1)
            b_bar = beta_bars[t].view(actual_bs, 1)

            eps_num = torch.randn_like(b_x_num)
            x_t_num = b_x_num + a_bar * true_res_p2 + b_bar * eps_num

            if cat_sizes:
                pi_p = Pi_prior[batch_idx]
                log_probs = torch.logaddexp(
                    torch.log((1.0 - a_bar) + 1e-30) + torch.log(b_x_cat + 1e-30),
                    torch.log(a_bar + 1e-30) + torch.log(pi_p + 1e-30),
                )
                gumbel = -torch.log(-torch.log(torch.rand_like(log_probs) + 1e-30) + 1e-30)
                sc = log_probs + gumbel
                parts = [
                    F.one_hot(sc.index_select(-1, cols).reshape(actual_bs, g, k).argmax(dim=-1), k)
                    .to(sc.dtype)
                    .reshape(actual_bs, g * k)
                    for k, g, cols in cat_groups
                ]
                x_t_cat = torch.cat(parts, dim=-1)
                if not identity_perm:
                    x_t_cat = x_t_cat.index_select(-1, cat_inv_perm)
                x_curr = torch.cat([x_t_num, x_t_cat], dim=1)
            else:
                pi_p = b_x_cat
                x_t_cat = b_x_cat
                x_curr = x_t_num

            out_num, out_cat = model(x_curr, b_cond, t)

            loss = x_curr.new_zeros(())
            if out_num is not None:
                pred_res, pred_eps = out_num.chunk(2, dim=1)
                loss = loss + loss_num * F.mse_loss(pred_res, true_res_p2) + F.mse_loss(pred_eps, eps_num)
            if out_cat is not None and discrete == "Multinomial":
                lw_s = log_post_w_s[t].reshape(actual_bs, 1, 1)
                lw_p = log_post_w_p[t].reshape(actual_bs, 1, 1)
                bt = post_beta_t[t].reshape(actual_bs, 1, 1)
                for k, g, cols in cat_groups:
                    lg = out_cat.index_select(-1, cols).reshape(actual_bs, g, k)
                    xt = x_t_cat.index_select(-1, cols).reshape(actual_bs, g, k)
                    x0 = b_x_cat.index_select(-1, cols).reshape(actual_bs, g, k)
                    pr = pi_p.index_select(-1, cols).reshape(actual_bs, g, k)
                    pp = F.softmax(lg, dim=-1)
                    lt = _compute_post(xt, x0, pr, lw_s, lw_p, bt)
                    lm = _compute_post(xt, pp, pr, lw_s, lw_p, bt)
                    loss = loss + (lt.exp() * (lt - lm)).sum() * (loss_cat / B_float)

            loss.backward()
            optim.step()

        results.append((int(slot), {k: v.detach().cpu() for k, v in model.state_dict().items()}))
    return results


class SIRD:
    def __init__(self, config, data_info, device=None, n_jobs=None):
        self.config = config or {}
        self.data_info = data_info
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        print(f"Active Device: {self.device}")

        diffusion_cfg = self.config.get("diffusion", {})
        sample_cfg = self.config.get("sample", {})
        train_cfg = self.config.get("train", {})

        self.num_steps = diffusion_cfg.get("num_steps", 30)
        self.sum_scale = torch.tensor(diffusion_cfg.get("sum_scale", 0.01), dtype=torch.float32, device=self.device)
        self.discrete = diffusion_cfg.get("discrete", "Multinomial")

        self.mi_approx = sample_cfg.get("mi_approx", None)
        self.m = sample_cfg.get("m", 5)
        self.num_train_mods = self.m if self.mi_approx == "BOOTSTRAP" else 1
        self.laplace_cfg = sample_cfg.get("laplace", {})
        self.eval_bs = sample_cfg.get("eval_batch_size", None)

        self.epochs = train_cfg.get("epochs", 5000)  # gradient steps, not passes over the data
        self.bs = train_cfg.get("batch_size", 128)
        self.loss_num = train_cfg.get("loss_num", 1.0)
        self.loss_cat = train_cfg.get("loss_cat", 1.0)
        self.n_jobs = n_jobs if n_jobs is not None else train_cfg.get("n_jobs", None)
        self.cpu_reserve = int(train_cfg.get("cpu_reserve", 2))

        b = torch.linspace(0, 1, self.num_steps, device=self.device) ** 3
        betas = b / b.sum() * self.sum_scale
        betas_cumsum = betas.cumsum(dim=0).clip(0, 1)

        a = torch.flip(torch.linspace(0, 1, self.num_steps, device=self.device), dims=[0])
        alphas = a / a.sum()
        self.alpha_bars = alphas.cumsum(dim=0).clip(0, 1)

        alphas_cumsum_prev = F.pad(self.alpha_bars[:-1], (1, 0), value=self.alpha_bars[1])
        betas_cumsum_prev = F.pad(betas_cumsum[:-1], (1, 0), value=betas_cumsum[1])
        self.beta_bars = torch.sqrt(betas_cumsum)

        self.post_w_p = F.pad(self.alpha_bars[:-1], (1, 0), value=0.0).to(self.device)
        self.post_w_s = 1.0 - self.post_w_p
        self.post_beta_t = (1.0 - (1.0 - self.alpha_bars) / (1.0 - self.post_w_p + 1e-30)).clamp(1e-5, 1.0 - 1e-5)
        self.log_post_w_p = torch.log(self.post_w_p + 1e-30)
        self.log_post_w_s = torch.log(self.post_w_s + 1e-30)

        posterior_variance = betas * betas_cumsum_prev / betas_cumsum
        # betas_cumsum is 0 at step 0, so these ratios are undefined there and set by hand.
        posterior_variance[0] = 0
        self.posterior_log_variance = torch.log(posterior_variance.clamp(min=1e-20))
        self.posterior_sd = (0.5 * self.posterior_log_variance).exp()

        self.posterior_mean_coef1 = betas_cumsum_prev / betas_cumsum
        self.posterior_mean_coef2 = (betas * alphas_cumsum_prev - betas_cumsum_prev * alphas) / betas_cumsum
        self.posterior_mean_coef3 = betas / betas_cumsum
        self.posterior_mean_coef1[0] = 0
        self.posterior_mean_coef2[0] = 0
        self.posterior_mean_coef3[0] = 1

        self.model = None
        self.model_list = []
        self.swag_model = None
        self.laplace_model = None
        self.transformer = None

        self.X_num = None
        self.X_cat = None
        self.A_num = None
        self.A_cat = None
        self.True_res = None
        self.Pi_prior = None
        self.Covariates = None
        self.condition_group_sizes = {}
        self.dropped_constant_conditions = ()
        self.dim_info = {}
        self.cat_sizes = []
        self.has_partner_mask = []
        self._cat_groups = []
        self._cat_inv_perm = None
        self._cat_groups_identity_perm = True
        self.num_names = data_info["num_vars"]
        self.p2_vars = data_info["phase2_vars"]

    def _build_step_batches(self, t_idx_pool, n_steps, bs):
        if t_idx_pool.ndim == 1:
            n_val = t_idx_pool.shape[0]
            total_needed = n_steps * bs
            n_ep = (total_needed + n_val - 1) // n_val
            scores = torch.rand((n_ep, n_val), device=self.device)
            perms = scores.argsort(dim=-1).reshape(-1)[:total_needed]
            return t_idx_pool[perms].reshape(n_steps, bs).contiguous()
        M, n_val = t_idx_pool.shape
        total_needed = n_steps * bs
        n_ep = (total_needed + n_val - 1) // n_val
        scores = torch.rand((M, n_ep, n_val), device=self.device)
        perms = scores.argsort(dim=-1).reshape(M, -1)[:, :total_needed]
        gathered = torch.gather(t_idx_pool, 1, perms)
        return gathered.reshape(M, n_steps, bs).permute(1, 0, 2).contiguous()

    def _make_adamw(self, params, *, capturable=False):
        adam_cfg = self.config.get('train', {}).get('Adam', {})
        lr = float(adam_cfg.get('lr', 2.0e-4))
        wd = float(adam_cfg.get('weight_decay', 1.0e-6))
        if self.device.type == 'cuda':
            try:
                return AdamW(params, lr=lr, weight_decay=wd, fused=True, capturable=capturable)
            except (TypeError, RuntimeError):
                return AdamW(params, lr=lr, weight_decay=wd, capturable=capturable)
        return AdamW(params, lr=lr, weight_decay=wd)

    def _train_bootstrap_batched(self, train_rows):
        M = self.num_train_mods
        n_val = len(train_rows)
        actual_bs = min(self.bs, n_val)

        models = [SIRD_NET(self.config, self.device, self.dim_info).to(self.device) for _ in range(M)]
        batched_net = BatchedSIRDNet(models).to(self.device)
        batched_net.train()

        boot_idx_np = np.stack(
            [np.random.choice(train_rows, n_val, replace=True) for _ in range(M)],
            axis=0,
        )
        t_idx_pool = torch.from_numpy(boot_idx_np).long().to(self.device)

        use_graph = self.device.type == 'cuda' and self.epochs >= 28  # 3 warm-up + 25 captured steps
        optim = self._make_adamw(batched_net.parameters(), capturable=use_graph)

        chunk_size = 500
        if use_graph:
            unroll = 25
            warmup_steps = min(3, self.epochs)
            rem = self.epochs - warmup_steps
            n_replays, tail_steps = divmod(rem, unroll)

            # AdamW creates its state lazily, so it must exist before graph capture.
            warmup_batches = self._build_step_batches(t_idx_pool, warmup_steps, actual_bs)
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for s in range(warmup_steps):
                    optim.zero_grad(set_to_none=True)
                    loss, _, _ = self._calc_loss_batched(batched_net, warmup_batches[s])
                    loss.backward()
                    optim.step()
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()

            # The graph replays from this buffer's address, so refill it in place.
            static_batches = torch.empty((unroll, M, actual_bs), dtype=torch.long, device=self.device)
            static_batches.copy_(self._build_step_batches(t_idx_pool, unroll, actual_bs))
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    for u in range(unroll):
                        optim.zero_grad(set_to_none=True)
                        loss, _, _ = self._calc_loss_batched(batched_net, static_batches[u])
                        loss.backward()
                        optim.step()
                torch.cuda.synchronize()

                replays_per_chunk = max(1, chunk_size // unroll)
                done_replays = 0
                while done_replays < n_replays:
                    cur_r = min(replays_per_chunk, n_replays - done_replays)
                    chunk_batches = self._build_step_batches(t_idx_pool, cur_r * unroll, actual_bs).view(
                        cur_r, unroll, M, actual_bs
                    )
                    for r in range(cur_r):
                        static_batches.copy_(chunk_batches[r])
                        g.replay()
                    done_replays += cur_r
                torch.cuda.synchronize()
            finally:
                g.reset()
                del g

            if tail_steps > 0:
                tail_batches = self._build_step_batches(t_idx_pool, tail_steps, actual_bs)
                for s in range(tail_steps):
                    optim.zero_grad(set_to_none=True)
                    loss, _, _ = self._calc_loss_batched(batched_net, tail_batches[s])
                    loss.backward()
                    optim.step()
                torch.cuda.synchronize()
        else:
            done = 0
            while done < self.epochs:
                cur = min(chunk_size, self.epochs - done)
                chunk_batches = self._build_step_batches(t_idx_pool, cur, actual_bs)
                for s in range(cur):
                    optim.zero_grad(set_to_none=True)
                    loss, _, _ = self._calc_loss_batched(batched_net, chunk_batches[s])
                    loss.backward()
                    optim.step()
                done += cur

        batched_net.unpack_to(models, num_batches_tracked=self.epochs)
        self.model_list.extend(models)
        self.model = models[-1]

    def _train_bootstrap_cpu_mp(self, train_rows, n_workers):
        M = self.num_train_mods
        n_val = len(train_rows)
        t_rows = torch.as_tensor(train_rows, dtype=torch.long, device=self.device)

        base_payload = {
            "config": self.config,
            "dim_info": self.dim_info,
            "discrete": self.discrete,
            "num_steps": self.num_steps,
            "epochs": self.epochs,
            "bs": self.bs,
            "loss_num": self.loss_num,
            "loss_cat": self.loss_cat,
            "cat_sizes": list(self.cat_sizes),
            "X_num": self.X_num[t_rows].detach().cpu().numpy(),
            "X_cat": self.X_cat[t_rows].detach().cpu().numpy(),
            "True_res": self.True_res[t_rows].detach().cpu().numpy(),
            "Pi_prior": self.Pi_prior[t_rows].detach().cpu().numpy(),
            "Covariates": self.Covariates[t_rows].detach().cpu().numpy(),
            "alpha_bars": self.alpha_bars.detach().cpu().numpy(),
            "beta_bars": self.beta_bars.detach().cpu().numpy(),
            "log_post_w_s": self.log_post_w_s.detach().cpu().numpy(),
            "log_post_w_p": self.log_post_w_p.detach().cpu().numpy(),
            "post_beta_t": self.post_beta_t.detach().cpu().numpy(),
        }

        all_tasks = [
            (slot, np.random.choice(n_val, n_val, replace=True), randbits(32))
            for slot in range(M)
        ]
        chunks = [c.tolist() for c in np.array_split(np.arange(M), n_workers) if len(c) > 0]
        worker_payloads = [
            {**base_payload, "tasks": [all_tasks[idx] for idx in chunk]}
            for chunk in chunks
        ]

        # Workers read these limits at import, so set them before spawning.
        thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in thread_vars}
        try:
            for k in thread_vars:
                os.environ[k] = "1"
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=len(worker_payloads), mp_context=mp_ctx) as ex:
                parts = list(ex.map(_cpu_bootstrap_worker, worker_payloads))
        except (RuntimeError, OSError) as exc:
            print(f"CPU multiprocessing unavailable ({exc}); falling back to batched CPU training.")
            self._train_bootstrap_batched(train_rows)
            return
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        state_by_slot = {}
        for part in parts:
            for slot, sd in part:
                state_by_slot[slot] = sd

        models = []
        for slot in range(M):
            m_net = SIRD_NET(self.config, self.device, self.dim_info).to(self.device)
            m_net.load_state_dict(state_by_slot[slot])
            models.append(m_net)
        self.model_list.extend(models)
        self.model = models[-1]

    def _train_single_model(self, train_rows, model_idx=0):
        print(f"\nTraining Model {model_idx + 1}/{self.num_train_mods}...")
        n_val = len(train_rows)
        actual_bs = min(self.bs, n_val)
        idx = (
            np.random.choice(train_rows, n_val, replace=True)
            if self.mi_approx == "BOOTSTRAP"
            else train_rows
        )
        t_idx = torch.from_numpy(idx).long().to(self.device)

        self.model = SIRD_NET(self.config, self.device, self.dim_info).to(self.device)
        self.model.train()

        if self.mi_approx == "SWAG":
            swa_start_iter = int(self.epochs * 0.50)
            sgd_cfg = self.config.get('train', {}).get('SGD', {})
            sgd_lr = sgd_cfg.get('lr', 1.0e-2)
            optim = SGD(
                self.model.parameters(),
                lr=sgd_lr,
                momentum=sgd_cfg.get('momentum', 0.9),
                weight_decay=sgd_cfg.get('weight_decay', 1.0e-6),
            )
            scheduler = CosineAnnealingLR(optim, T_max=swa_start_iter, eta_min=sgd_lr * 0.25)
            self.swag_model = SWAG(self.model, max_num_models=50).to(self.device)
            all_batches = self._build_step_batches(t_idx, self.epochs, actual_bs)

            for step in range(self.epochs):
                optim.zero_grad(set_to_none=True)
                loss, _, _ = self.calc_loss(all_batches[step])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optim.step()

                if step < swa_start_iter:
                    scheduler.step()
                else:
                    if step == swa_start_iter:
                        for param_group in optim.param_groups:
                            param_group['lr'] = sgd_lr * 0.25
                    if (step - swa_start_iter) % 50 == 0:
                        self.swag_model.collect_model(self.model)
            self.model_list.append(self.model)
            return

        use_graph = self.device.type == 'cuda' and self.epochs >= 28  # 3 warm-up + 25 captured steps
        optim = self._make_adamw(self.model.parameters(), capturable=use_graph)

        if use_graph:
            unroll = 25
            warmup_steps = min(3, self.epochs)
            rem = self.epochs - warmup_steps
            n_replays, tail_steps = divmod(rem, unroll)

            # AdamW creates its state lazily, so it must exist before graph capture.
            warmup_batches = self._build_step_batches(t_idx, warmup_steps, actual_bs)
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for s in range(warmup_steps):
                    optim.zero_grad(set_to_none=True)
                    loss, _, _ = self.calc_loss(warmup_batches[s])
                    loss.backward()
                    optim.step()
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()

            # The graph replays from this buffer's address, so refill it in place.
            static_batches = torch.empty((unroll, actual_bs), dtype=torch.long, device=self.device)
            static_batches.copy_(self._build_step_batches(t_idx, unroll, actual_bs))
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    for u in range(unroll):
                        optim.zero_grad(set_to_none=True)
                        loss, _, _ = self.calc_loss(static_batches[u])
                        loss.backward()
                        optim.step()
                torch.cuda.synchronize()

                all_replay_batches = self._build_step_batches(t_idx, n_replays * unroll, actual_bs).view(
                    n_replays, unroll, actual_bs
                )
                for r in range(n_replays):
                    static_batches.copy_(all_replay_batches[r])
                    g.replay()
                torch.cuda.synchronize()
            finally:
                g.reset()
                del g

            if tail_steps > 0:
                tail_batches = self._build_step_batches(t_idx, tail_steps, actual_bs)
                for s in range(tail_steps):
                    optim.zero_grad(set_to_none=True)
                    loss, _, _ = self.calc_loss(tail_batches[s])
                    loss.backward()
                    optim.step()
                torch.cuda.synchronize()
        else:
            all_batches = self._build_step_batches(t_idx, self.epochs, actual_bs)
            for step in range(self.epochs):
                optim.zero_grad(set_to_none=True)
                loss, _, _ = self.calc_loss(all_batches[step])
                loss.backward()
                optim.step()

        self.model_list.append(self.model)

    def fit(self, file_path=None, provided_data=None, *, laplace_seeds=None):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        started = perf_counter()
        if self.mi_approx == "LAPLACE":
            self.laplace_seeds = laplace_seeds or {
                name: randbits(32)
                for name in ("fit_seed", "curvature_seed", "subnet_seed", "weight_seed", "draw_seed")
            }
            np.random.seed(self.laplace_seeds["fit_seed"])
            torch.manual_seed(self.laplace_seeds["fit_seed"])

        if provided_data is None:
            df_raw = pd.read_csv(file_path).loc[:, lambda d: ~d.columns.str.contains('^Unnamed')]
        else:
            df_raw = provided_data
        for c in self.data_info.get('num_vars', []):
            if c in df_raw.columns:
                try:
                    df_raw[c] = pd.to_numeric(df_raw[c], errors='raise')
                except (ValueError, TypeError):
                    df_raw[c] = pd.factorize(df_raw[c])[0]

        self.transformer = DataTransformer(self.data_info, self.config).fit(df_raw)
        df_proc = self.transformer.transform()

        self.raw_df = df_raw
        self.dropped_constant_conditions = self.transformer.dropped_constant_conditions
        self.valid_rows = np.flatnonzero(self.transformer.valid_mask)
        schema = self.transformer.get_sird_schema()
        self._tensorize_data(df_proc, schema)

        if self.dropped_constant_conditions:
            print(f"Dropped constant conditions: {', '.join(self.dropped_constant_conditions)}")

        print(f"Global Valid Rows: {len(self.valid_rows)}")
        train_rows = self.valid_rows
        self.model_list = []

        if self.mi_approx == "BOOTSTRAP" and self.num_train_mods > 1:
            if self.device.type == "cuda":
                print(f"\nTraining {self.num_train_mods} Bootstrap Models (batched on {self.device})...")
                self._train_bootstrap_batched(train_rows)
            else:
                n_workers = resolve_cpu_workers(
                    self.num_train_mods, n_jobs=self.n_jobs, reserve=self.cpu_reserve
                )
                if n_workers >= 2:
                    dist = [len(c) for c in np.array_split(np.arange(self.num_train_mods), n_workers)]
                    print(
                        f"\nTraining {self.num_train_mods} Bootstrap Models on CPU "
                        f"({n_workers} workers, split={dist})..."
                    )
                    self._train_bootstrap_cpu_mp(train_rows, n_workers)
                else:
                    print(f"\nTraining {self.num_train_mods} Bootstrap Models (batched on {self.device})...")
                    self._train_bootstrap_batched(train_rows)
        else:
            for k in range(self.num_train_mods):
                self._train_single_model(train_rows, model_idx=k)

        self.fit_s = perf_counter() - started
        if self.mi_approx == "LAPLACE":
            self._fit_laplace(train_rows)
        return self

    def _fit_laplace(self, train_rows):
        started = perf_counter()
        model = self.model_list[0]
        size = self.laplace_cfg.get("subnet_size", 4096)
        quota = self.laplace_cfg.get("condition_quota", 1024)
        selection, self.laplace_allocations = select_condition_subnet(
            model, self.transformer, self.condition_group_sizes,
            size=size, quota=quota, seed=self.laplace_seeds["subnet_seed"],
        )
        self.laplace_model = LaplaceMI(
            model, subnet_size=size,
            seed=self.laplace_seeds["curvature_seed"],
        ).fit(self, train_rows, selection=selection)
        self.subnet_diagnostics = {
            "mode": self.laplace_model.subnet_mode,
            "subnet_size": size,
            "condition_quota": quota,
            "condition_groups": self.condition_group_sizes,
            "reserved": sum(row["reserved"] for row in self.laplace_allocations),
            "columns": self.laplace_allocations,
            "seeds": self.laplace_seeds,
        }
        precision = self.laplace_model.mackay_prior_precision()
        self.laplace_stats = self.laplace_model.set_posterior(prior_precision=precision)
        self.laplace_generator = torch.Generator(device="cpu").manual_seed(self.laplace_seeds["weight_seed"])
        self.laplace_draw_started = False
        self.ggn_s = perf_counter() - started

    def _build_cat_groups(self):
        self._cat_groups = []
        self._cat_inv_perm = None
        self._cat_groups_identity_perm = True
        if not self.cat_sizes:
            return

        by_k = {}
        offset = 0
        for var_i, k in enumerate(self.cat_sizes):
            by_k.setdefault(k, []).append((offset, bool(self.has_partner_mask[var_i])))
            offset += k

        perm = []
        for k, entries in by_k.items():
            cols = []
            partners = []
            for start, has_p in entries:
                cols.extend(range(start, start + k))
                partners.append(has_p)
            perm.extend(cols)
            self._cat_groups.append((
                k,
                len(entries),
                torch.tensor(cols, dtype=torch.long, device=self.device),
                torch.tensor(partners, dtype=torch.bool, device=self.device),
            ))

        total_c = offset
        self._cat_groups_identity_perm = (perm == list(range(total_c)))
        if not self._cat_groups_identity_perm:
            inv = [0] * total_c
            for new_pos, old_pos in enumerate(perm):
                inv[old_pos] = new_pos
            self._cat_inv_perm = torch.tensor(inv, dtype=torch.long, device=self.device)

    def _tensorize_data(self, df, schema):
        is_bits = self.discrete == 'AnalogBits'

        p2_nums = [v for v in schema if 'numeric_p2' in v['type']]
        p2_cats = [v for v in schema if 'categorical_p2' in v['type']]

        x_num_list, x_cat_list = [], []
        p1_num_list, p1_cat_list = [], []
        self.cat_sizes = []
        self.has_partner_mask = []

        for v in p2_nums:
            x_num_list.append(df[v['name']].values.reshape(-1, 1))
            partner = v['pair_partner']
            if partner:
                p1_num_list.append(df[partner].values.reshape(-1, 1))
            else:
                p1_num_list.append(np.zeros((len(df), 1)))

        for v in p2_cats:
            k = v['num_classes']
            if is_bits:
                x_num_list.append(df[df.columns[v['start_idx']:v['end_idx']]].values)
                partner = v['pair_partner']
                if partner:
                    p1_cols = [c for c in df.columns if c.startswith(partner + "_")]
                    p1_num_list.append(df[p1_cols].values)
                else:
                    p1_num_list.append(np.zeros((len(df), k)))
            else:
                self.cat_sizes.append(k)
                x_cat_list.append(df[df.columns[v['start_idx']:v['end_idx']]].values)
                partner = v['pair_partner']
                if partner:
                    p1_cols = [c for c in df.columns if c.startswith(partner + "_")]
                    p1_cat_list.append(df[p1_cols].values)
                    self.has_partner_mask.append(True)
                else:
                    p1_cat_list.append(np.zeros((len(df), k)))
                    self.has_partner_mask.append(False)

        np_x_num = np.hstack(x_num_list) if x_num_list else np.empty((len(df), 0))
        np_x_cat = np.hstack(x_cat_list) if x_cat_list else np.empty((len(df), 0))
        np_p1_num = np.hstack(p1_num_list) if p1_num_list else np.empty((len(df), 0))
        np_p1_cat = np.hstack(p1_cat_list) if p1_cat_list else np.empty((len(df), 0))

        aux_schema = [v for v in schema if v["type"] in ("numeric_aux", "categorical_aux")]
        aux_num, aux_cat = {}, {}
        for v in aux_schema:
            name = v['name']
            if 'numeric' in v['type']:
                aux_num[name] = df[name].values.reshape(-1, 1)
            else:
                encoded = df.iloc[:, v['start_idx']:v['end_idx']].values
                (aux_num if is_bits else aux_cat)[name] = encoded

        np_aux_num = np.hstack(list(aux_num.values())) if aux_num else np.empty((len(df), 0))
        np_aux_cat = np.hstack(list(aux_cat.values())) if aux_cat else np.empty((len(df), 0))
        self.condition_group_sizes = {
            name: values.shape[1] for groups in (aux_num, aux_cat) for name, values in groups.items()
        }

        cov_list = []
        if np_aux_num.shape[1] > 0:
            cov_list.append(np_aux_num)
        if np_aux_cat.shape[1] > 0:
            cov_list.append(np_aux_cat)

        np_cov = np.hstack(cov_list) if cov_list else np.empty((len(df), 0))

        self.X_num = torch.tensor(np_x_num, dtype=torch.float32, device=self.device)
        self.X_cat = torch.tensor(np_x_cat, dtype=torch.float32, device=self.device)
        self.A_num = torch.tensor(np_p1_num, dtype=torch.float32, device=self.device)
        self.A_cat = torch.tensor(np_p1_cat, dtype=torch.float32, device=self.device)
        self.True_res = self.A_num - self.X_num
        self.Covariates = torch.tensor(np_cov, dtype=torch.float32, device=self.device)

        self.dim_info = {
            'input_dim': self.X_num.shape[1] + self.X_cat.shape[1],
            'cond_dim': self.Covariates.shape[1],
            'out_num_dim': self.X_num.shape[1],
            'out_cat_dim': self.X_cat.shape[1],
        }
        self._build_cat_groups()
        self.Pi_prior = self._categorical_prior(self.A_cat) if self.cat_sizes else torch.empty_like(self.A_cat)

    def _categorical_prior(self, proxy):
        if not self.cat_sizes:
            return torch.empty_like(proxy)
        pi_prior_list = []
        for i, p in enumerate(torch.split(proxy, self.cat_sizes, dim=1)):
            if self.has_partner_mask[i]:
                pi_prior_list.append(p)
            else:
                pi_prior_list.append(torch.ones_like(p) / p.shape[1])
        return torch.cat(pi_prior_list, dim=1) if pi_prior_list else torch.empty_like(proxy)

    def _forward_categorical(self, reference, prior, a_bar, *, generator=None):
        if not self.cat_sizes:
            return reference
        log_probs = torch.logaddexp(
            torch.log((1.0 - a_bar) + 1e-30) + torch.log(reference + 1e-30),
            torch.log(a_bar + 1e-30) + torch.log(prior + 1e-30),
        )
        uniform = torch.rand(
            log_probs.shape, dtype=log_probs.dtype, device=log_probs.device, generator=generator
        )
        gumbel = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
        scores = log_probs + gumbel
        prefix = scores.shape[:-1]
        parts = []
        for k, g, cols, _ in self._cat_groups:
            sg = scores.index_select(-1, cols).reshape(*prefix, g, k)
            parts.append(F.one_hot(sg.argmax(dim=-1), k).to(scores.dtype).reshape(*prefix, g * k))
        out = torch.cat(parts, dim=-1)
        return out if self._cat_groups_identity_perm else out.index_select(-1, self._cat_inv_perm)

    def _compute_posterior_grouped(self, x_t, x_start, x_proxy, log_w_s, log_w_p, beta_t):
        log_prior = torch.logaddexp(
            log_w_s + torch.log(x_start + 1e-30),
            log_w_p + torch.log(x_proxy + 1e-30),
        )
        p_proxy_at_xt = (x_t * x_proxy).sum(dim=-1, keepdim=True)
        log_lik_noise = torch.log(beta_t * p_proxy_at_xt + 1e-30)
        log_lik_stay = torch.log((1.0 - beta_t) + beta_t * p_proxy_at_xt + 1e-30)
        log_likelihood = x_t * log_lik_stay + (1.0 - x_t) * log_lik_noise
        log_unnorm = log_prior + log_likelihood
        return log_unnorm - torch.logsumexp(log_unnorm, dim=-1, keepdim=True)

    def _cat_kl_loss_grouped(self, out_cat, x_t_cat, b_x_cat, pi_prior, t):
        prefix = out_cat.shape[:-1]
        B = float(prefix[-1])
        log_w_s = self.log_post_w_s[t].reshape(*prefix, 1, 1)
        log_w_p = self.log_post_w_p[t].reshape(*prefix, 1, 1)
        beta_t = self.post_beta_t[t].reshape(*prefix, 1, 1)

        loss_c = out_cat.new_zeros(())
        for k, g, cols, _ in self._cat_groups:
            lg = out_cat.index_select(-1, cols).reshape(*prefix, g, k)
            xt = x_t_cat.index_select(-1, cols).reshape(*prefix, g, k)
            x0 = b_x_cat.index_select(-1, cols).reshape(*prefix, g, k)
            pr = pi_prior.index_select(-1, cols).reshape(*prefix, g, k)
            pred_probs = F.softmax(lg, dim=-1)
            log_true = self._compute_posterior_grouped(xt, x0, pr, log_w_s, log_w_p, beta_t)
            log_mod = self._compute_posterior_grouped(xt, pred_probs, pr, log_w_s, log_w_p, beta_t)
            loss_c = loss_c + (log_true.exp() * (log_true - log_mod)).sum() * (self.loss_cat / B)
        return loss_c

    def _calc_loss_batched(self, batched_net, batch_idx):
        M, B = batch_idx.shape
        flat_idx = batch_idx.reshape(-1)
        b_x_num = self.X_num[flat_idx].reshape(M, B, -1)
        b_x_cat = self.X_cat[flat_idx].reshape(M, B, -1)
        b_true_res = self.True_res[flat_idx].reshape(M, B, -1)
        b_cond = self.Covariates[flat_idx].reshape(M, B, -1)

        t = torch.randint(0, self.num_steps, (M, B), device=self.device, dtype=torch.long)
        a_bar = self.alpha_bars[t].unsqueeze(-1)
        b_bar = self.beta_bars[t].unsqueeze(-1)

        eps_num_p2 = torch.randn_like(b_x_num)
        x_t_num = b_x_num + a_bar * b_true_res + b_bar * eps_num_p2

        if self.cat_sizes:
            pi_prior = self.Pi_prior[flat_idx].reshape(M, B, -1)
            x_t_cat = self._forward_categorical(b_x_cat, pi_prior, a_bar)
            x_curr = torch.cat([x_t_num, x_t_cat], dim=-1)
        else:
            pi_prior = b_x_cat
            x_t_cat = b_x_cat
            x_curr = x_t_num

        out_num, out_cat = batched_net(x_curr, b_cond, t)

        loss_n = x_curr.new_zeros(())
        loss_c = x_curr.new_zeros(())
        if out_num is not None:
            pred_res, pred_eps = out_num.chunk(2, dim=-1)
            # Sum over models so each one gets the same gradient as when trained alone.
            loss_n = (
                self.loss_num * (pred_res - b_true_res).pow(2).mean(dim=(1, 2)).sum()
                + (pred_eps - eps_num_p2).pow(2).mean(dim=(1, 2)).sum()
            )
        if out_cat is not None and self.discrete == "Multinomial":
            loss_c = self._cat_kl_loss_grouped(out_cat, x_t_cat, b_x_cat, pi_prior, t)

        return loss_n + loss_c, loss_n, loss_c

    def calc_loss(self, batch_idx, model=None):
        net = self.model if model is None else model
        B = len(batch_idx)
        b_x_num = self.X_num[batch_idx]
        b_x_cat = self.X_cat[batch_idx]
        true_res_p2 = self.True_res[batch_idx]
        b_cond = self.Covariates[batch_idx]

        t = torch.randint(0, self.num_steps, (B,), device=self.device, dtype=torch.long)
        a_bar = self.alpha_bars[t].view(B, 1)
        b_bar = self.beta_bars[t].view(B, 1)

        eps_num_p2 = torch.randn_like(b_x_num)
        x_t_num = b_x_num + a_bar * true_res_p2 + b_bar * eps_num_p2

        if self.cat_sizes:
            pi_prior = self.Pi_prior[batch_idx]
            x_t_cat = self._forward_categorical(b_x_cat, pi_prior, a_bar)
            x_curr = torch.cat([x_t_num, x_t_cat], dim=1)
        else:
            pi_prior = b_x_cat
            x_t_cat = b_x_cat
            x_curr = x_t_num

        out_num, out_cat = net(x_curr, b_cond, t)

        loss_n = x_curr.new_zeros(())
        loss_c = x_curr.new_zeros(())
        if out_num is not None:
            pred_res, pred_eps = out_num.chunk(2, dim=1)
            loss_n = self.loss_num * F.mse_loss(pred_res, true_res_p2) + F.mse_loss(pred_eps, eps_num_p2)
        if out_cat is not None and self.discrete == "Multinomial":
            loss_c = self._cat_kl_loss_grouped(out_cat, x_t_cat, b_x_cat, pi_prior, t)

        return loss_n + loss_c, loss_n, loss_c

    def _numeric_reverse_mean(self, x_t, res, eps, step):
        a, b = self.alpha_bars[step], self.beta_bars[step]
        x_start = x_t - a * res - b * eps
        return (
            self.posterior_mean_coef1[step] * x_t
            + self.posterior_mean_coef2[step] * res
            + self.posterior_mean_coef3[step] * x_start
        )

    def _init_reverse_cat(self, pi_prior):
        if not self.cat_sizes:
            return pi_prior.new_empty((*pi_prior.shape[:-1], 0))
        prefix = pi_prior.shape[:-1]
        parts = []
        for k, g, cols, has_partner in self._cat_groups:
            pg = pi_prior.index_select(-1, cols).reshape(*prefix, g, k)
            # Paired variables start at the proxy; unpaired ones are drawn from the uniform prior.
            if has_partner.all():
                idx = pg.argmax(dim=-1)
            else:
                log_p = torch.log(pg + 1e-30)
                gumbel = -torch.log(-torch.log(torch.rand_like(log_p) + 1e-30) + 1e-30)
                scores = torch.where(has_partner.view(*([1] * len(prefix)), g, 1), pg, log_p + gumbel)
                idx = scores.argmax(dim=-1)
            parts.append(F.one_hot(idx, k).to(pi_prior.dtype).reshape(*prefix, g * k))
        out = torch.cat(parts, dim=-1)
        return out if self._cat_groups_identity_perm else out.index_select(-1, self._cat_inv_perm)

    def _step_reverse_cat(self, out_cat, x_t_cat, pi_prior, step_idx):
        prefix = out_cat.shape[:-1]
        log_w_s = self.log_post_w_s[step_idx]
        log_w_p = self.log_post_w_p[step_idx]
        beta_t = self.post_beta_t[step_idx]
        parts = []
        for k, g, cols, _ in self._cat_groups:
            lg = out_cat.index_select(-1, cols).reshape(*prefix, g, k)
            xt = x_t_cat.index_select(-1, cols).reshape(*prefix, g, k)
            pr = pi_prior.index_select(-1, cols).reshape(*prefix, g, k)
            pred_probs = F.softmax(lg, dim=-1)
            log_post = self._compute_posterior_grouped(xt, pred_probs, pr, log_w_s, log_w_p, beta_t)
            if step_idx > 0:
                gumbel = -torch.log(-torch.log(torch.rand_like(log_post) + 1e-30) + 1e-30)
                sample = log_post + gumbel
            else:
                sample = log_post
            parts.append(F.one_hot(sample.argmax(dim=-1), k).to(out_cat.dtype).reshape(*prefix, g * k))
        out = torch.cat(parts, dim=-1)
        return out if self._cat_groups_identity_perm else out.index_select(-1, self._cat_inv_perm)

    def _draw_swag_model(self):
        # SWAG stores parameters only, so BatchNorm statistics are recomputed for each draw.
        net = self.swag_model.sample(scale=0.5, cov=True)
        for mod in net.modules():
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.reset_running_stats()
                mod.momentum = None  # None = cumulative average
        net.train()
        rows = torch.from_numpy(self.valid_rows).long().to(self.device)
        with torch.no_grad():
            for _ in range(self.num_steps):
                self.calc_loss(rows, model=net)
        return copy.deepcopy(net).eval()

    def _draw_imputation_models(self, m_s, laplace_generator=None):
        if self.mi_approx == "BOOTSTRAP":
            if len(self.model_list) < m_s:
                raise ValueError(f"BOOTSTRAP has {len(self.model_list)} trained models, fewer than m={m_s}.")
            return self.model_list[:m_s]
        if self.mi_approx == "SWAG" and self.swag_model is not None and self.swag_model.n_models.item() > 1:
            return [self._draw_swag_model() for _ in range(m_s)]
        if self.mi_approx == "LAPLACE" and self.laplace_model is not None:
            scale = self.laplace_cfg.get("sample_scale", 1.0)
            # sample() returns a shared work model, so copy each draw.
            return [
                copy.deepcopy(self.laplace_model.sample(scale=scale, generator=laplace_generator))
                for _ in range(m_s)
            ]
        return [self.model_list[0]] * m_s

    def _reverse_diffusion_batched(self, models, row_idx, batch_size=2048, mc_dropout=False):
        if not hasattr(self, "_cat_groups"):
            self._build_cat_groups()
        if self.cat_sizes and not hasattr(self, "Pi_prior"):
            self.Pi_prior = self._categorical_prior(self.A_cat)
        M = len(models)
        batched_net = BatchedSIRDNet(models).to(self.device)
        batched_net.eval()
        batched_net.mc_dropout = mc_dropout

        row_idx_t = torch.as_tensor(row_idx, dtype=torch.long, device=self.device)
        N = int(row_idx_t.numel())
        p2_n_dim = self.X_num.shape[1]
        collected_num, collected_cat = [], []
        sqrt_scale = torch.sqrt(self.sum_scale)

        with torch.no_grad():
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                idx = row_idx_t[start:end]
                B = int(idx.numel())

                b_cond = self.Covariates[idx].unsqueeze(0).expand(M, B, -1)
                b_a_num = self.A_num[idx].unsqueeze(0).expand(M, B, -1)
                x_t_num = b_a_num + sqrt_scale * torch.randn((M, B, p2_n_dim), device=self.device, dtype=b_a_num.dtype)

                if self.cat_sizes:
                    pi_prior = self.Pi_prior[idx].unsqueeze(0).expand(M, B, -1)
                    x_t_cat = self._init_reverse_cat(pi_prior)
                else:
                    pi_prior = None
                    x_t_cat = b_a_num.new_empty((M, B, 0))

                for i in reversed(range(self.num_steps)):
                    tt = torch.full((M, B), i, device=self.device, dtype=torch.long)
                    x_curr = torch.cat([x_t_num, x_t_cat], dim=-1) if self.cat_sizes else x_t_num
                    out_num, out_cat = batched_net(x_curr, b_cond, tt)

                    if out_num is not None:
                        res, eps = out_num.chunk(2, dim=-1)
                        x_t_p2 = x_t_num[:, :, :p2_n_dim]
                        post_mean_p2 = self._numeric_reverse_mean(x_t_p2, res, eps, i)
                        if i > 0:
                            x_t_num = post_mean_p2 + self.posterior_sd[i] * torch.randn_like(x_t_p2)
                        else:
                            x_t_num = post_mean_p2

                    if out_cat is not None:
                        x_t_cat = self._step_reverse_cat(out_cat, x_t_cat, pi_prior, i)

                if p2_n_dim > 0:
                    collected_num.append(x_t_num[:, :, :p2_n_dim].cpu().numpy())
                if self.cat_sizes:
                    collected_cat.append(x_t_cat.cpu().numpy())

        full_num = np.concatenate(collected_num, axis=1) if collected_num else None
        full_cat = np.concatenate(collected_cat, axis=1) if collected_cat else None
        return [
            self._unpack_outputs(
                full_num[m_i] if full_num is not None else None,
                full_cat[m_i] if full_cat is not None else None,
            )
            for m_i in range(M)
        ]

    def _unpack_outputs(self, full_num, full_cat):
        final_dict = {}
        schema = self.transformer.get_sird_schema()
        curr_n, curr_c = 0, 0
        p2_nums = [v for v in schema if 'numeric_p2' in v['type']]
        p2_cats = [v for v in schema if 'categorical_p2' in v['type']]
        is_bits = self.discrete == 'AnalogBits'

        if full_num is not None:
            for v in p2_nums:
                final_dict[v['name']] = full_num[:, curr_n:curr_n + 1]
                curr_n += 1
            if is_bits:
                for v in p2_cats:
                    k = v['num_classes']
                    final_dict[v['name']] = full_num[:, curr_n:curr_n + k]
                    curr_n += k

        if full_cat is not None and not is_bits:
            for v in p2_cats:
                k = v['num_classes']
                final_dict[v['name']] = full_cat[:, curr_c:curr_c + k]
                curr_c += k

        return final_dict

    def _fill_missing_df(self, x_0_dict, miss_rows, miss_labels, p2_schema, samp_i):
        gen_df_dict = {}
        for v in p2_schema:
            val = x_0_dict[v['name']]
            if isinstance(val, torch.Tensor):
                val = val.cpu().numpy()
            if 'numeric' in v['type']:
                gen_df_dict[v['name']] = val.reshape(-1)
            elif 'categorical' in v['type']:
                start, num_cls = v['start_idx'], v['num_classes']
                cols = self.transformer.generated_columns[start: start + num_cls]
                for k, col_name in enumerate(cols):
                    gen_df_dict[col_name] = val[:, k]

        df_gen_p2 = pd.DataFrame(gen_df_dict, index=miss_labels)
        df_denorm = self.transformer.inverse_transform(df_gen_p2)
        df_denorm.index = miss_labels
        df_f = self.raw_df.copy()

        for col in df_denorm.columns:
            if col in df_f.columns:
                try:
                    df_denorm[col] = df_denorm[col].astype(df_f[col].dtype)
                except (ValueError, TypeError):
                    pass

        for col in self.p2_vars:
            if col in df_f.columns and col in df_denorm.columns:
                df_f.loc[miss_labels, col] = df_f.loc[miss_labels, col].fillna(df_denorm[col])

        df_f.insert(0, "imp_id", samp_i)
        return df_f

    def impute(self, m=None, save_path=None, *, laplace_generator=None):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pd.set_option('future.no_silent_downcasting', True)
        if self.mi_approx == "LAPLACE" and laplace_generator is None:
            # Seed only once so repeated impute() calls give new draws.
            if not self.laplace_draw_started:
                torch.manual_seed(self.laplace_seeds["draw_seed"])
                self.laplace_draw_started = True
            laplace_generator = self.laplace_generator
        m_s = m if m else self.m
        if self.eval_bs is not None:
            batch_chunk = max(1, int(self.eval_bs))
        else:
            row_budget = 40960 if self.device.type == 'cuda' else 10240
            batch_chunk = max(1, row_budget // max(1, m_s))

        if self.mi_approx == "SWAG":
            if self.swag_model is None or self.swag_model.n_models.item() == 0:
                print("Warning: No SWAG collected. Using base model.")
            else:
                print(f"Using SWAG sampling ({self.swag_model.n_models.item()} models)")

        p2_present = [c for c in self.p2_vars if c in self.raw_df.columns]
        miss_mask_np = (
            self.raw_df[p2_present].isna().any(axis=1).to_numpy()
            if p2_present
            else np.zeros(len(self.raw_df), dtype=bool)
        )
        miss_rows = np.flatnonzero(miss_mask_np)
        miss_labels = self.raw_df.index[miss_rows]
        p2_schema = [v for v in self.transformer.get_sird_schema() if 'p2' in v['type']]

        all_imputed_dfs = []
        if len(miss_rows) == 0:
            for samp_i in range(1, m_s + 1):
                df_f = self.raw_df.copy()
                df_f.insert(0, "imp_id", samp_i)
                all_imputed_dfs.append(df_f)
        else:
            models = self._draw_imputation_models(m_s, laplace_generator)
            x_0_list = self._reverse_diffusion_batched(
                models, miss_rows, batch_size=batch_chunk, mc_dropout=self.mi_approx == "DROPOUT",
            )
            del models
            for samp_i, x_0_dict in enumerate(x_0_list, start=1):
                all_imputed_dfs.append(self._fill_missing_df(x_0_dict, miss_rows, miss_labels, p2_schema, samp_i))

        if save_path is not None:
            stacked = pd.concat(all_imputed_dfs, ignore_index=True)
            if self.mi_approx == "LAPLACE":
                import pyarrow as pa
                import pyarrow.parquet as pq

                table = pa.Table.from_pandas(stacked, preserve_index=False)
                metadata = dict(table.schema.metadata or {})
                metadata[b"sird_subnet"] = json.dumps(self.subnet_diagnostics).encode()
                pq.write_table(table.replace_schema_metadata(metadata), save_path)
            else:
                stacked.to_parquet(save_path, index=False)
            print(f"Saved stacked imputations to: {save_path}")
        return all_imputed_dfs

    def _compute_posterior_vec(self, x_t, x_start, x_proxy, t):
        log_w_s = self.log_post_w_s[t].unsqueeze(1)
        log_w_p = self.log_post_w_p[t].unsqueeze(1)
        beta_t = self.post_beta_t[t].unsqueeze(1)
        log_prior = torch.logaddexp(
            log_w_s + torch.log(x_start + 1e-30),
            log_w_p + torch.log(x_proxy + 1e-30),
        )
        p_proxy_at_xt = (x_t * x_proxy).sum(dim=1, keepdim=True)

        log_lik_noise = torch.log(beta_t * p_proxy_at_xt + 1e-30)
        log_lik_stay = torch.log((1.0 - beta_t) + beta_t * p_proxy_at_xt + 1e-30)
        log_likelihood = x_t * log_lik_stay + (1.0 - x_t) * log_lik_noise

        log_unnorm = log_prior + log_likelihood
        return log_unnorm - torch.logsumexp(log_unnorm, dim=1, keepdim=True)
