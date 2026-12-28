import contextlib
import math
import time
import typing as ty

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as nn_init
from torch import Tensor
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import Dataset

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:
    SDPBackend = None
    sdpa_kernel = None

from .data_transformer import DataTransformer
from .diff_models_table import DiffCSDIV3


class Tokenizer(nn.Module):
    def __init__(
        self,
        d_numerical: int,
        categories: ty.Optional[ty.List[int]],
        d_token: int,
        bias: bool,
    ) -> None:
        super().__init__()

        d_bias = d_numerical + len(categories)
        category_offsets = torch.tensor([0] + categories[:-1]).cumsum(0)
        self.d_token = d_token
        self.register_buffer("category_offsets", category_offsets)
        self.category_embeddings = nn.Embedding(sum(categories) + 1, self.d_token)
        self.category_embeddings.weight.requires_grad = False
        nn_init.kaiming_uniform_(self.category_embeddings.weight, a=math.sqrt(5))

        self.weight = nn.Parameter(Tensor(d_numerical, self.d_token))
        self.weight.requires_grad = False

        self.bias = nn.Parameter(Tensor(d_bias, self.d_token)) if bias else None
        nn_init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn_init.kaiming_uniform_(self.bias, a=math.sqrt(5))
            self.bias.requires_grad = False

    @property
    def n_tokens(self) -> int:
        return len(self.weight) + (
            0 if self.category_offsets is None else len(self.category_offsets)
        )

    def forward(self, x_num: Tensor, x_cat: ty.Optional[Tensor]) -> Tensor:
        x_some = x_num if x_cat is None else x_cat
        x_cat = x_cat.type(torch.int32) if x_cat is not None else None

        assert x_some is not None
        x = self.weight.T * x_num

        x = x[:, np.newaxis, :, :]
        x = x.permute(0, 1, 3, 2)
        if x_cat is not None:
            x = torch.cat(
                [x, self.category_embeddings(x_cat + self.category_offsets[None])],
                dim=2,
            )
        if self.bias is not None:
            x = x + self.bias[None]
        return x

    def recover(self, Batch, d_numerical):
        B, L, K = Batch.shape
        L_new = int(L / self.d_token)
        Batch = Batch.reshape(B, L_new, self.d_token)
        Batch = Batch - self.bias

        Batch_numerical = Batch[:, :d_numerical, :]
        Batch_numerical = Batch_numerical / self.weight
        Batch_numerical = torch.mean(Batch_numerical, 2, keepdim=False)

        if Batch.shape[1] > d_numerical:
            Batch_cat = Batch[:, d_numerical:, :]
            new_Batch_cat = torch.zeros(
                [Batch_cat.shape[0], Batch_cat.shape[1]], device=Batch_numerical.device
            )

            for i in range(Batch_cat.shape[1]):
                token_start = self.category_offsets[i] + 1
                if i == Batch_cat.shape[1] - 1:
                    token_end = self.category_embeddings.weight.shape[0] - 1
                else:
                    token_end = self.category_offsets[i + 1]

                emb_vec = self.category_embeddings.weight[token_start: token_end + 1, :]

                diff = Batch_cat[:, i, :].unsqueeze(1) - emb_vec.unsqueeze(0)
                distances = torch.norm(diff, dim=2)
                nearest = torch.argmin(distances, dim=1)
                new_Batch_cat[:, i] = nearest + 1

            return torch.cat([Batch_numerical, new_Batch_cat], dim=1)

        return Batch_numerical


class TabCSDIDataset(Dataset):
    def __init__(self, observed_values, observed_masks):
        self.observed_values = observed_values
        self.observed_masks = observed_masks
        self.num_features = observed_values.shape[1]

    def __len__(self):
        return len(self.observed_values)

    def __getitem__(self, index):
        return {
            "observed_data": self.observed_values[index],
            "observed_mask": self.observed_masks[index],
            "gt_mask": self.observed_masks[index],
            "timepoints": np.arange(self.num_features),
        }


class TabCSDI(nn.Module):
    def __init__(self, config, data_info, device=None, use_amp=True, use_cuda_graph=True):
        super().__init__()
        self.config = config
        self.data_info = data_info
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        self.transformer = DataTransformer(self.config, self.data_info)
        self.df_raw = None

        self.tokenizer = None
        self.embed_layer = None
        self.diffmodel = None
        self._cached_pe = None
        self._feat_idx = None
        self._col_arange = None
        self._sdp_backend = None

    def _build_networks(self, cont_list, num_cate_list):
        self.cont_list = cont_list
        self.num_cate_list = num_cate_list

        self.emb_time_dim = self.config["model"]["timeemb"]
        self.emb_feature_dim = self.config["model"]["featureemb"]
        self.is_unconditional = bool(self.config["model"].get("is_unconditional", False))
        self.token_dim = (
            self.config["diffusion"].get("token_emb_dim", 1)
            if self.config["diffusion"].get("mixed", True)
            else 1
        )

        self.tokenizer = Tokenizer(
            d_numerical=len(cont_list),
            categories=num_cate_list,
            d_token=self.token_dim,
            bias=True,
        )

        self.emb_total_dim = (
            self.emb_time_dim + self.emb_feature_dim + (0 if self.is_unconditional else 1)
        )
        self.embed_layer = nn.Embedding(num_embeddings=1, embedding_dim=self.emb_feature_dim)

        config_diff = dict(self.config["diffusion"])
        config_diff["side_dim"] = self.emb_total_dim
        self.diffmodel = DiffCSDIV3(
            config=config_diff,
            time_dim=self.emb_time_dim,
            feat_dim=self.emb_feature_dim,
            has_mask=not self.is_unconditional,
        )

        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = (
                np.linspace(
                    config_diff["beta_start"] ** 0.5,
                    config_diff["beta_end"] ** 0.5,
                    self.num_steps,
                )
                ** 2
            )
        else:
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1.0 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = (
            torch.tensor(self.alpha, dtype=torch.float32, device=self.device)
            .unsqueeze(1)
            .unsqueeze(1)
        )
        self.sqrt_alpha = torch.tensor(
            self.alpha ** 0.5, dtype=torch.float32, device=self.device
        )
        self.sqrt_1m_alpha = torch.tensor(
            (1.0 - self.alpha) ** 0.5, dtype=torch.float32, device=self.device
        )

        self.to(self.device)
        self._cached_pe = None
        self._feat_idx = None
        self._col_arange = None
        self._sdp_backend = None

    def _select_sdp_backend(self, L):
        if self.device.type != "cuda" or sdpa_kernel is None or SDPBackend is None:
            return None
        major, _ = torch.cuda.get_device_capability(self.device)
        cudnn_ok = (
            self.use_amp
            and major >= 8
            and hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
            and torch.backends.cuda.cudnn_sdp_enabled()
        )
        eff_ok = (
            hasattr(torch.backends.cuda, "mem_efficient_sdp_enabled")
            and torch.backends.cuda.mem_efficient_sdp_enabled()
        )
        if L >= 64 and cudnn_ok:
            return SDPBackend.CUDNN_ATTENTION
        if eff_ok:
            return SDPBackend.EFFICIENT_ATTENTION
        if cudnn_ok:
            return SDPBackend.CUDNN_ATTENTION
        return None

    def _sdpa_ctx(self):
        if self._sdp_backend is not None and sdpa_kernel is not None:
            return sdpa_kernel(self._sdp_backend)
        return contextlib.nullcontext()

    def _init_caches(self, L):
        pos = torch.arange(L, device=self.device, dtype=torch.float32).unsqueeze(1)
        div = 1.0 / torch.pow(
            10000.0,
            torch.arange(0, self.emb_time_dim, 2, device=self.device, dtype=torch.float32)
            / self.emb_time_dim,
        )
        cached_pe = torch.zeros(1, L, self.emb_time_dim, dtype=torch.float32, device=self.device)
        cached_pe[0, :, 0::2] = torch.sin(pos * div)
        cached_pe[0, :, 1::2] = torch.cos(pos * div)
        self._cached_pe = cached_pe
        self._feat_idx = torch.zeros(1, device=self.device, dtype=torch.long)
        self._col_arange = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0)
        self._sdp_backend = self._select_sdp_backend(L)

    def _encode_ft_if_needed(self, obs_2d):
        if self.config["model"]["task"] != "ft":
            return obs_2d
        obs_3d = obs_2d.unsqueeze(1)
        x_num = obs_3d[:, :, :len(self.cont_list)]
        x_cat = obs_3d[:, :, len(self.cont_list):] if len(self.num_cate_list) > 0 else None
        out = self.tokenizer(x_num, x_cat)
        B_, _, L_, C_ = out.shape
        return out.reshape(B_, L_ * C_)

    def _build_diff_input(self, ob, noisy, cm):
        if self.token_dim == 1:
            return torch.stack([cm * ob, (1.0 - cm) * noisy], dim=-1)
        B, L = cm.shape
        cm_rep = torch.repeat_interleave(cm, self.token_dim, dim=1)
        cond_obs = (cm_rep * ob).reshape(B, L, self.token_dim)
        noisy_tgt = ((1.0 - cm_rep) * noisy).reshape(B, L, self.token_dim)
        return torch.cat([cond_obs, noisy_tgt], dim=-1)

    def _train_step_loss(self, ob, mb):
        B, L = mb.shape
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            scores = torch.rand_like(mb).clamp_min(1e-7) * mb - (1.0 - mb)
            order = scores.argsort(dim=1, descending=True)
            ranks = torch.empty_like(order)
            ranks.scatter_(1, order, self._col_arange.expand(B, L))
            num_obs = mb.sum(dim=1, keepdim=True)
            num_masked = torch.round(num_obs * torch.rand((B, 1), device=self.device))
            cm = ((mb > 0.5) & (ranks >= num_masked)).to(mb.dtype)

            t = torch.randint(0, self.num_steps, (B,), device=self.device)
            noise = torch.randn_like(ob)
            noisy = self.sqrt_alpha[t].unsqueeze(1) * ob + self.sqrt_1m_alpha[t].unsqueeze(1) * noise
            x_in = self._build_diff_input(ob, noisy, cm)
            fe = self.embed_layer(self._feat_idx).view(1, 1, -1)
            with self._sdpa_ctx():
                pred = self.diffmodel(x_in, self._cached_pe, fe, cm.unsqueeze(-1), t)

            tmask = mb - cm
            if self.token_dim != 1:
                tmask = torch.repeat_interleave(tmask, self.token_dim, dim=1)
            res = (noise - pred) * tmask
            return (res * res).sum() / torch.clamp(tmask.sum(), min=1.0)

    def fit(self, file_path=None, provided_data=None):
        if provided_data is None:
            print(f"Loading data from {file_path}...", flush=True)
            self.df_raw = pd.read_csv(file_path).reset_index(drop=True)
            self.df_raw = self.df_raw.loc[:, ~self.df_raw.columns.str.contains("^Unnamed")]
        else:
            self.df_raw = provided_data.copy()

        self.df_raw.columns = self.df_raw.columns.str.strip()

        for c in self.data_info.get("num_vars", []):
            if c in self.df_raw.columns:
                try:
                    self.df_raw[c] = pd.to_numeric(self.df_raw[c], errors="raise")
                except (ValueError, TypeError):
                    self.df_raw[c] = pd.factorize(self.df_raw[c])[0]

        self.transformer.fit(self.df_raw)
        transformed_values, observed_masks = self.transformer.transform(self.df_raw)

        cont_indices, num_cate_list = self.transformer.get_model_metadata()
        self._build_networks(cont_indices, num_cate_list)

        obs_all = torch.as_tensor(transformed_values, dtype=torch.float32, device=self.device)
        mask_all = torch.as_tensor(observed_masks, dtype=torch.float32, device=self.device)
        N, L = obs_all.shape
        self._init_caches(L)
        obs_all = self._encode_ft_if_needed(obs_all)

        batch_size = int(self.config["train"]["batch_size"])
        n_batches = N // batch_size  # same as drop_last=True
        if n_batches == 0:
            batch_size = N
            n_batches = 1

        epochs = int(self.config["train"]["epochs"])
        milestones = [
            int(0.25 * epochs),
            int(0.5 * epochs),
            int(0.75 * epochs),
            int(0.9 * epochs),
        ]
        params = list(self.diffmodel.parameters()) + list(self.embed_layer.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))
        use_graph = bool(self.use_cuda_graph and not scaler.is_enabled() and epochs > 0)

        sdp_name = self._sdp_backend.name if self._sdp_backend is not None else "default"
        print(
            f"Starting TabCSDI training: N={N}, L={L}, epochs={epochs}, "
            f"batch_size={batch_size}, steps={epochs * n_batches}, "
            f"device={self.device}, amp={self.use_amp} ({self.amp_dtype if self.use_amp else 'fp32'}), "
            f"cuda_graph={use_graph}, sdpa={sdp_name}",
            flush=True,
        )

        self.train()
        t_start = time.perf_counter()
        log_interval = max(1, epochs // 6)

        if use_graph:
            unroll = next(k for k in range(min(n_batches, 32), 0, -1) if n_batches % k == 0)
            n_groups = n_batches // unroll

            lr_tensor = torch.tensor(
                float(self.config["train"]["lr"]), device=self.device, dtype=torch.float32
            )
            try:
                optimizer = Adam(params, lr=lr_tensor, weight_decay=1e-6, fused=True, capturable=True)
            except (TypeError, RuntimeError):
                optimizer = Adam(params, lr=lr_tensor, weight_decay=1e-6, capturable=True)

            static_idx = torch.randint(0, N, (unroll, batch_size), dtype=torch.long, device=self.device)
            static_loss = torch.zeros((), dtype=torch.float32, device=self.device)

            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._train_step_loss(obs_all[static_idx[0]], mask_all[static_idx[0]])
                    loss.backward()
                    optimizer.step()
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    for u in range(unroll):
                        optimizer.zero_grad(set_to_none=True)
                        loss = self._train_step_loss(obs_all[static_idx[u]], mask_all[static_idx[u]])
                        loss.backward()
                        optimizer.step()
                    static_loss.copy_(loss)
                torch.cuda.synchronize()

                for epoch in range(epochs):
                    perm = torch.randperm(N, device=self.device)[: n_batches * batch_size].view(
                        n_groups, unroll, batch_size
                    )
                    for grp in range(n_groups):
                        static_idx.copy_(perm[grp])
                        g.replay()
                    hits = milestones.count(epoch + 1)
                    if hits:
                        lr_tensor.mul_(0.1 ** hits)
                    if (epoch + 1) % log_interval == 0 or (epoch + 1) == epochs:
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - t_start
                        print(
                            f"  Epoch {epoch + 1}/{epochs} | loss={static_loss.item():.4f} | "
                            f"elapsed={elapsed:.1f}s ({(epoch + 1) * n_batches / elapsed:.1f} steps/s)",
                            flush=True,
                        )
                torch.cuda.synchronize()
            finally:
                g.reset()
                del g
        else:
            optimizer = Adam(params, lr=float(self.config["train"]["lr"]), weight_decay=1e-6)
            lr_scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
            for epoch in range(epochs):
                perm = torch.randperm(N, device=self.device)
                for b in range(n_batches):
                    idx = perm[b * batch_size: (b + 1) * batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._train_step_loss(obs_all[idx], mask_all[idx])
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                lr_scheduler.step()
                if (epoch + 1) % log_interval == 0 or (epoch + 1) == epochs:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"  Epoch {epoch + 1}/{epochs} | loss={loss.item():.4f} | "
                        f"elapsed={elapsed:.1f}s ({(epoch + 1) * n_batches / elapsed:.1f} steps/s)",
                        flush=True,
                    )

        print("Training complete.", flush=True)

    def impute(self, m=None, save_path=None, chunk_bm=None):
        m = m if m is not None else self.config.get("sample", {}).get("m", 5)
        if chunk_bm is None:
            chunk_bm = 8192 if self.device.type == "cuda" else 512
        print(f"Generating {m} Imputations...", flush=True)

        transformed_values, observed_masks = self.transformer.transform(self.df_raw)
        obs_all = torch.as_tensor(transformed_values, dtype=torch.float32, device=self.device)
        mask_all = torch.as_tensor(observed_masks, dtype=torch.float32, device=self.device)
        N, L = obs_all.shape
        if self._cached_pe is None or self._cached_pe.shape[1] != L:
            self._init_caches(L)

        miss_rows = torch.nonzero(mask_all.sum(dim=1) < L, as_tuple=False).reshape(-1)
        N_miss = int(miss_rows.numel())
        miss_idx_np = miss_rows.cpu().numpy()

        if N_miss == 0:
            all_imputed_dfs = []
            for i in range(m):
                df_f = self.df_raw.copy()
                df_f["imp_id"] = i + 1
                all_imputed_dfs.append(df_f)
            if save_path:
                pd.concat(all_imputed_dfs, ignore_index=True).to_parquet(save_path, index=False)
                print(f"Saved stacked imputations to: {save_path}", flush=True)
            return all_imputed_dfs

        obs_miss = self._encode_ft_if_needed(obs_all[miss_rows])
        mask_miss = mask_all[miss_rows]
        out_L = obs_miss.shape[1]

        effective_chunk_bm = max(m, int(chunk_bm))
        chunk_rows = max(1, min(N_miss, effective_chunk_bm // m))

        self.eval()
        alpha_hat_t = torch.as_tensor(self.alpha_hat, dtype=torch.float32, device=self.device)
        alpha_t = torch.as_tensor(self.alpha, dtype=torch.float32, device=self.device)
        beta_t = torch.as_tensor(self.beta, dtype=torch.float32, device=self.device)
        t_vecs = [torch.full((1,), t, dtype=torch.long, device=self.device) for t in range(self.num_steps)]

        out_miss = torch.empty((N_miss, m, out_L), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            fe = self.embed_layer(self._feat_idx).view(1, 1, -1)
            for start in range(0, N_miss, chunk_rows):
                end = min(N_miss, start + chunk_rows)
                b_cur = end - start
                od = obs_miss[start:end].unsqueeze(1).expand(b_cur, m, out_L).reshape(b_cur * m, out_L)
                gm = mask_miss[start:end].unsqueeze(1).expand(b_cur, m, L).reshape(b_cur * m, L)
                cm_u = gm.unsqueeze(-1)
                if self.token_dim == 1:
                    cond_obs = gm * od
                    inv_mask = 1.0 - gm
                else:
                    gm_rep = torch.repeat_interleave(gm, self.token_dim, dim=1)
                    cond_obs = (gm_rep * od).reshape(b_cur * m, L, self.token_dim)
                    inv_mask = 1.0 - gm_rep

                cur = torch.randn_like(od)
                for t in range(self.num_steps - 1, -1, -1):
                    if self.token_dim == 1:
                        x_in = torch.stack([cond_obs, inv_mask * cur], dim=-1)
                    else:
                        noisy_tgt = (inv_mask * cur).reshape(b_cur * m, L, self.token_dim)
                        x_in = torch.cat([cond_obs, noisy_tgt], dim=-1)
                    t_b = t_vecs[t].expand(b_cur * m)
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        with self._sdpa_ctx():
                            pred = self.diffmodel(x_in, self._cached_pe, fe, cm_u, t_b)
                    pred = pred.float()
                    c1 = 1.0 / torch.sqrt(alpha_hat_t[t])
                    c2 = (1.0 - alpha_hat_t[t]) / torch.sqrt(1.0 - alpha_t[t])
                    cur = c1 * (cur - c2 * pred)
                    if t > 0:
                        sig = torch.sqrt((1.0 - alpha_t[t - 1]) / (1.0 - alpha_t[t]) * beta_t[t])
                        cur = cur + sig * torch.randn_like(cur)

                out_miss[start:end] = cur.reshape(b_cur, m, out_L)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        all_imputed_dfs = []
        miss_labels = self.df_raw.index[miss_idx_np]
        is_ft = self.config["model"]["task"] == "ft"
        if not is_ft:
            out_miss_np = out_miss.cpu().numpy()

        for i in range(m):
            if is_ft:
                recovered = self.tokenizer.recover(
                    out_miss[:, i, :].unsqueeze(-1), len(self.cont_list)
                ).cpu().numpy()
            else:
                recovered = out_miss_np[:, i, :]

            df_denorm = self.transformer.inverse_transform(recovered)
            df_denorm.index = miss_labels
            df_f = self.df_raw.copy()

            for col in df_denorm.columns:
                if col in df_f.columns and df_f.loc[miss_labels, col].isna().any():
                    try:
                        df_denorm[col] = df_denorm[col].astype(df_f[col].dtype)
                    except ValueError:
                        pass
                    df_f.loc[miss_labels, col] = df_f.loc[miss_labels, col].fillna(df_denorm[col])

            df_f["imp_id"] = i + 1
            all_imputed_dfs.append(df_f)

        if save_path:
            final_df = pd.concat(all_imputed_dfs, ignore_index=True)
            final_df.to_parquet(save_path, index=False)
            print(f"Saved stacked imputations to: {save_path}", flush=True)

        return all_imputed_dfs

    def forward(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_data = self._encode_ft_if_needed(observed_data)
        observed_mask = batch["observed_mask"].to(self.device).float()
        L = observed_mask.shape[1]
        if self._cached_pe is None or self._cached_pe.shape[1] != L:
            self._init_caches(L)
        return self._train_step_loss(observed_data, observed_mask)
