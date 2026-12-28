from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jacrev, vmap
from tqdm import tqdm


class LaplaceMI:
    def __init__(
        self,
        base_model: nn.Module,
        *,
        subnet_size: int,
        seed: int,
        likelihood_scale: float = 1.0,
        mc_repeats: int = 1,
    ):
        self.base_model = copy.deepcopy(base_model).eval()
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        self.device = next(self.base_model.parameters()).device

        self.subnet_size = int(subnet_size)
        self.subnet_mode = "condition_quota"
        self.prior_precision = None
        self.likelihood_scale = float(likelihood_scale)
        self.mc_repeats = int(mc_repeats)
        self.curvature_plan = {}
        self.seed = int(seed)

        self.selected_param_names: List[str] = []
        self.selected_flat_indices: Optional[torch.Tensor] = None
        self.param_slices: List[Tuple[str, torch.Size, int, int]] = []
        self.map_subvec: Optional[torch.Tensor] = None
        self.H_ggn: Optional[torch.Tensor] = None
        self.chol_cov: Optional[torch.Tensor] = None
        self.n_val: int = 0
        self.eigvals: Optional[torch.Tensor] = None

        self._work_model = copy.deepcopy(self.base_model).eval()

    def _build_slices(self, names: Sequence[str]):
        named = dict(self.base_model.named_parameters())
        slices = []
        offset = 0
        vecs = []
        for n in names:
            p = named[n]
            numel = p.numel()
            slices.append((n, p.shape, offset, offset + numel))
            vecs.append(p.detach().reshape(-1))
            offset += numel
        full_vec = torch.cat(vecs)
        return slices, full_vec

    def fit(self, sird_obj, train_rows: np.ndarray, *, selection) -> "LaplaceMI":
        self.base_model.eval()
        self.n_val = int(len(train_rows))
        names, flat_idx = selection
        self.selected_param_names = names
        self.selected_flat_indices = flat_idx
        self.param_slices, full_vec = self._build_slices(names)

        k = int(flat_idx.numel())
        flat_idx_dev = flat_idx.to(self.device)
        self.map_subvec = full_vec[flat_idx_dev].double().cpu()

        all_params = {n: p.detach() for n, p in self.base_model.named_parameters()}
        all_buffers = {n: b.detach() for n, b in self.base_model.named_buffers()}
        selected_params = {n: all_params[n] for n in names}
        static_params = {n: v for n, v in all_params.items() if n not in selected_params}

        numeric_dim = sird_obj.X_num.shape[1]
        numeric_weights = sird_obj.X_num.new_empty(0)
        if numeric_dim:
            mse_weights = (sird_obj.loss_num, 1.0)
            numeric_weights = sird_obj.X_num.new_tensor(mse_weights).repeat_interleave(numeric_dim)
            # The MSE averages over outputs, so its Hessian is 2 / numeric_dim.
            numeric_weights = numeric_weights * (2.0 / numeric_dim)

        def single_forward(sel_p, xt_num, xt_cat, cond, step, prior):
            merged = {**static_params, **sel_p, **all_buffers}
            out_num, out_cat = functional_call(
                self.base_model,
                merged,
                (torch.cat((xt_num, xt_cat)).unsqueeze(0), cond.unsqueeze(0), step.unsqueeze(0)),
            )
            log_post = xt_cat.new_empty(0)
            if out_cat is not None:
                sizes = sird_obj.cat_sizes
                log_post = torch.cat([
                    sird_obj._compute_posterior_vec(
                        x.unsqueeze(0), logits.softmax(dim=-1), p.unsqueeze(0), step.unsqueeze(0)
                    ).squeeze(0)
                    for logits, x, p in zip(out_cat.split(sizes, dim=1),
                                             xt_cat.split(sizes), prior.split(sizes))
                ])
            numeric = out_num.squeeze(0) if out_num is not None else xt_num
            return torch.cat((numeric, log_post)), log_post

        jac_fn = vmap(jacrev(single_forward, argnums=0, has_aux=True),
                      in_dims=(None, 0, 0, 0, 0, 0))

        H_acc = torch.zeros((k, k), dtype=torch.float64, device=self.device)
        idx_all = torch.as_tensor(train_rows, dtype=torch.long, device=self.device)
        x0_all = sird_obj.X_num[idx_all]
        a_all = sird_obj.A_num[idx_all]
        cat_all = sird_obj.X_cat[idx_all]
        prior_all = sird_obj._categorical_prior(sird_obj.A_cat[idx_all])
        c_all = sird_obj.Covariates[idx_all]
        true_res_all = a_all - x0_all

        gen = torch.Generator(device=self.device).manual_seed(self.seed + 17)
        num_steps = int(sird_obj.num_steps)
        batch_size = 10
        self.curvature_plan = {
            "device": str(self.device),
            "batch_size": batch_size,
            "output_dim": 2 * numeric_dim + sum(sird_obj.cat_sizes),
            "differentiated_params": full_vec.numel(),
        }
        tqdm.write(f"Laplace curvature ({self.device}): batch size {batch_size}")

        local_slices = []
        offset = 0
        for n in names:
            sz = selected_params[n].numel()
            mask = (flat_idx_dev >= offset) & (flat_idx_dev < offset + sz)
            if mask.any():
                local_slices.append((n, sz, flat_idx_dev[mask] - offset))
            offset += sz

        with torch.no_grad(), tqdm(
            total=self.n_val * self.mc_repeats, desc="Laplace curvature", unit="row-step",
            leave=False,
        ) as pbar:
            for _ in range(self.mc_repeats):
                steps_all = torch.randint(
                    0, num_steps, (self.n_val,), dtype=torch.long, device=self.device, generator=gen
                )
                a_bar_all = sird_obj.alpha_bars[steps_all].unsqueeze(1)
                b_bar_all = sird_obj.beta_bars[steps_all].unsqueeze(1)
                eps = torch.randn(x0_all.shape, device=self.device, generator=gen)
                xt_all = x0_all + a_bar_all * true_res_all + b_bar_all * eps
                if cat_all.shape[1] > 0:
                    xt_cat = sird_obj._forward_categorical(cat_all, prior_all, a_bar_all, generator=gen)
                else:
                    xt_cat = cat_all
                for start in range(0, self.n_val, batch_size):
                    end = min(start + batch_size, self.n_val)
                    xb = xt_all[start:end]
                    cb = c_all[start:end]
                    tb = steps_all[start:end]

                    j_dict, log_post = jac_fn(
                        selected_params, xb, xt_cat[start:end], cb, tb,
                        prior_all[start:end],
                    )
                    j_sub = torch.cat(
                        [
                            j_dict[n].reshape(end - start, -1, sz).index_select(2, lidx)
                            for n, sz, lidx in local_slices
                        ],
                        dim=2,
                    )
                    del j_dict

                    # Weighting by the probabilities gives the categorical Fisher information.
                    weights = torch.cat((
                        numeric_weights.expand(end - start, -1),
                        sird_obj.loss_cat * log_post.exp(),
                    ), dim=1)
                    j_2d = (j_sub * weights.sqrt().unsqueeze(-1)).reshape(-1, k)
                    H_acc.add_((j_2d.T @ j_2d).double())
                    del j_sub, j_2d
                    pbar.update(end - start)

        H_acc.div_(float(self.mc_repeats))
        H_acc = 0.5 * (H_acc + H_acc.T)
        self.H_ggn = H_acc.cpu()
        self.eigvals = torch.linalg.eigvalsh(H_acc).clamp_min(0.0).cpu()

        return self

    def set_posterior(self, prior_precision: float, likelihood_scale: Optional[float] = None) -> Dict[str, float]:
        assert self.H_ggn is not None and self.eigvals is not None, "Call fit() first."
        self.prior_precision = float(prior_precision)
        if likelihood_scale is not None:
            self.likelihood_scale = float(likelihood_scale)

        k = self.H_ggn.shape[0]
        H_dev = self.H_ggn.to(self.device)
        P = self.likelihood_scale * H_dev + self.prior_precision * torch.eye(k, dtype=torch.float64, device=self.device)
        R = torch.linalg.cholesky(P)
        eye = torch.eye(k, dtype=torch.float64, device=self.device)
        R_inv = torch.linalg.solve_triangular(R, eye, upper=False)
        # Not a Cholesky factor, but R^-T is a square root of P^-1, which is enough for sampling.
        self.chol_cov = R_inv.T.cpu()

        ev = self.eigvals * self.likelihood_scale
        eff_dim = float((ev / (ev + self.prior_precision)).sum().item())
        max_sd = float(self.chol_cov.pow(2).sum(dim=1).sqrt().max().item())
        rms_sd = float(self.chol_cov.pow(2).sum(dim=1).mean().sqrt().item())
        return {
            "k": k,
            "prior_precision": self.prior_precision,
            "likelihood_scale": self.likelihood_scale,
            "effective_dim": eff_dim,
            "eff_dim_frac": eff_dim / k,
            "param_rms_sd": rms_sd,
            "param_max_sd": max_sd,
            "h_trace": float(ev.sum().item()),
            "h_max_eig": float(ev.max().item()),
        }

    def mackay_prior_precision(self, likelihood_scale: Optional[float] = None, max_iter: int = 30) -> float:
        assert self.eigvals is not None and self.map_subvec is not None
        tau = self.likelihood_scale if likelihood_scale is None else float(likelihood_scale)
        ev = self.eigvals * tau
        norm_sq = float(self.map_subvec.pow(2).sum().item())
        lam = 1.0
        for _ in range(max_iter):
            gamma = float((ev / (ev + lam)).sum().item())
            lam_new = max(gamma / max(norm_sq, 1e-12), 1e-4)
            if abs(lam_new - lam) / max(lam, 1e-12) < 1e-5:
                lam = lam_new
                break
            lam = lam_new
        return float(lam)

    def sample(self, scale: float = 1.0, generator: Optional[torch.Generator] = None) -> nn.Module:
        assert self.chol_cov is not None and self.map_subvec is not None
        k = self.map_subvec.numel()
        if generator is not None:
            u = torch.randn(k, dtype=torch.float64, generator=generator)
        else:
            u = torch.randn(k, dtype=torch.float64)
        delta = (scale ** 0.5) * (self.chol_cov @ u)
        theta_sub = (self.map_subvec + delta).float().to(self.device)

        self._work_model.load_state_dict(self.base_model.state_dict())
        work_params = dict(self._work_model.named_parameters())

        full_map = torch.cat([work_params[n].data.reshape(-1) for n, _, _, _ in self.param_slices])
        full_map[self.selected_flat_indices.to(self.device)] = theta_sub
        for name, shape, s, e in self.param_slices:
            work_params[name].data.copy_(full_map[s:e].view(shape))


        self._work_model.eval()
        return self._work_model

    def state_dict_cpu(self) -> Dict:
        return {
            "ggn_units": "loss_weighted",
            "subnet_mode": self.subnet_mode,
            "subnet_size": self.subnet_size,
            "prior_precision": self.prior_precision,
            "likelihood_scale": self.likelihood_scale,
            "mc_repeats": self.mc_repeats,
            "seed": self.seed,
            "n_val": self.n_val,
            "curvature_plan": self.curvature_plan,
            "selected_param_names": self.selected_param_names,
            "selected_flat_indices": self.selected_flat_indices,
            "map_subvec": self.map_subvec,
            "eigvals": self.eigvals,
            "H_ggn": self.H_ggn,
        }
