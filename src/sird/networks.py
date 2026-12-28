import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return a * F.relu(b)


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class ResNetBlock(nn.Module):
    def __init__(self, d_main, d_hidden, dropout):
        super().__init__()
        self.normalization = nn.LayerNorm(d_main)
        self.linear1 = nn.Linear(d_main, d_hidden)
        self.activation1 = ReGLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_hidden // 2, d_main)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, t_emb, c_emb=0):
        x_in = self.normalization(x)
        x_in = x_in + t_emb + c_emb
        x_in = self.dropout1(self.activation1(self.linear1(x_in)))
        x_in = self.dropout2(self.linear2(x_in))
        return x + x_in


class MainModel(nn.Module):
    def __init__(self, config, device, dim_info):
        super().__init__()
        self.device = device
        self.config = config

        diffusion_cfg = config.get("diffusion", {})
        model_cfg = config.get("model", {})

        self.d_main = model_cfg.get("channels", 256)
        self.d_emb = diffusion_cfg.get("diffusion_embedding_dim", 128)
        self.num_steps = int(diffusion_cfg.get("num_steps", 30))

        self.input_dim = dim_info['input_dim']
        self.cond_dim = dim_info['cond_dim']
        self.out_num_dim = dim_info['out_num_dim']
        self.out_cat_dim = dim_info['out_cat_dim']
        self.has_cond = self.cond_dim > 0

        dropout_rate = model_cfg.get("dropout", 0.5)
        num_layers = model_cfg.get("layers", 5)

        self.first_layer = nn.Linear(self.input_dim, self.d_main)
        self.time_embed = nn.Sequential(
            nn.Linear(self.d_emb, self.d_main),
            nn.SiLU(),
            nn.Linear(self.d_main, self.d_main)
        )
        if self.has_cond:
            self.cond_embed = nn.Sequential(
                nn.Linear(self.cond_dim, self.d_main),
                nn.SiLU()
            )
        self.blocks = nn.ModuleList(
            ResNetBlock(self.d_main, self.d_main * 2, dropout_rate)
            for _ in range(num_layers)
        )
        current_dim = self.d_main

        self.head = nn.Sequential(
            nn.BatchNorm1d(current_dim),
            nn.ReLU()
        )

        if self.out_cat_dim > 0:
            self.head_cat = nn.Linear(current_dim, self.out_cat_dim)
        if self.out_num_dim > 0:
            self.head_num_res = nn.Linear(current_dim, self.out_num_dim)
            self.head_num_eps = nn.Linear(current_dim, self.out_num_dim)

        steps = torch.arange(self.num_steps, dtype=torch.long)
        self.register_buffer("time_table", timestep_embedding(steps, self.d_emb), persistent=False)

    def forward(self, x_curr, cond, t):
        t_sin = self.time_table[t]
        t_emb = self.time_embed(t_sin)
        c_emb = self.cond_embed(cond) if self.has_cond else 0
        x_in = self.first_layer(x_curr) + c_emb

        for block in self.blocks:
            x_in = block(x_in, t_emb)

        x = self.head(x_in)
        out_cat = self.head_cat(x) if self.out_cat_dim > 0 else None
        out_num = None
        if self.out_num_dim > 0:
            out_num = torch.cat([self.head_num_res(x), self.head_num_eps(x)], dim=1)
        return out_num, out_cat


class SIRD_NET(nn.Module):
    def __init__(self, config, device, dim_info):
        super().__init__()
        self.model = MainModel(config, device, dim_info)

    def forward(self, x_curr, cond, t):
        return self.model(x_curr, cond, t)


# Keep the forward pass in sync with MainModel.
class BatchedSIRDNet(nn.Module):
    def __init__(self, models):
        super().__init__()
        ref = models[0].model
        self.M = len(models)
        self.d_main = ref.d_main
        self.d_emb = ref.d_emb
        self.has_cond = ref.has_cond
        self.out_num_dim = ref.out_num_dim
        self.out_cat_dim = ref.out_cat_dim
        self.num_layers = len(ref.blocks)
        self.dropout_rate = float(ref.blocks[0].dropout1.p) if self.num_layers > 0 else 0.0
        self.mc_dropout = False

        self.register_buffer("time_table", ref.time_table.detach().clone(), persistent=False)

        def stack_w(fn):
            return nn.Parameter(torch.stack([fn(m.model).weight.detach().T.contiguous() for m in models], dim=0))

        def stack_b(fn):
            return nn.Parameter(torch.stack([fn(m.model).bias.detach().unsqueeze(0).contiguous() for m in models], dim=0))

        self.first_w = stack_w(lambda mm: mm.first_layer)
        self.first_b = stack_b(lambda mm: mm.first_layer)
        self.te0_w = stack_w(lambda mm: mm.time_embed[0])
        self.te0_b = stack_b(lambda mm: mm.time_embed[0])
        self.te2_w = stack_w(lambda mm: mm.time_embed[2])
        self.te2_b = stack_b(lambda mm: mm.time_embed[2])

        if self.has_cond:
            self.ce_w = stack_w(lambda mm: mm.cond_embed[0])
            self.ce_b = stack_b(lambda mm: mm.cond_embed[0])

        self.ln_w = nn.ParameterList([
            nn.Parameter(torch.stack([m.model.blocks[l].normalization.weight.detach().unsqueeze(0).contiguous() for m in models], dim=0))
            for l in range(self.num_layers)
        ])
        self.ln_b = nn.ParameterList([
            nn.Parameter(torch.stack([m.model.blocks[l].normalization.bias.detach().unsqueeze(0).contiguous() for m in models], dim=0))
            for l in range(self.num_layers)
        ])
        self.l1_w = nn.ParameterList([stack_w(lambda mm, l=l: mm.blocks[l].linear1) for l in range(self.num_layers)])
        self.l1_b = nn.ParameterList([stack_b(lambda mm, l=l: mm.blocks[l].linear1) for l in range(self.num_layers)])
        self.l2_w = nn.ParameterList([stack_w(lambda mm, l=l: mm.blocks[l].linear2) for l in range(self.num_layers)])
        self.l2_b = nn.ParameterList([stack_b(lambda mm, l=l: mm.blocks[l].linear2) for l in range(self.num_layers)])

        self.bn_w = nn.Parameter(torch.stack([m.model.head[0].weight.detach().unsqueeze(0).contiguous() for m in models], dim=0))
        self.bn_b = nn.Parameter(torch.stack([m.model.head[0].bias.detach().unsqueeze(0).contiguous() for m in models], dim=0))
        self.register_buffer(
            "bn_rm",
            torch.stack([m.model.head[0].running_mean.detach().clone() for m in models], dim=0),
        )
        self.register_buffer(
            "bn_rv",
            torch.stack([m.model.head[0].running_var.detach().clone() for m in models], dim=0),
        )

        if self.out_cat_dim > 0:
            self.cat_w = stack_w(lambda mm: mm.head_cat)
            self.cat_b = stack_b(lambda mm: mm.head_cat)
        if self.out_num_dim > 0:
            self.res_w = stack_w(lambda mm: mm.head_num_res)
            self.res_b = stack_b(lambda mm: mm.head_num_res)
            self.eps_w = stack_w(lambda mm: mm.head_num_eps)
            self.eps_b = stack_b(lambda mm: mm.head_num_eps)

    def forward(self, x_curr, cond, t):
        t_sin = self.time_table[t]
        t_emb = torch.bmm(F.silu(torch.bmm(t_sin, self.te0_w) + self.te0_b), self.te2_w) + self.te2_b
        x = torch.bmm(x_curr, self.first_w) + self.first_b
        if self.has_cond:
            x = x + F.silu(torch.bmm(cond, self.ce_w) + self.ce_b)

        drop_p = self.dropout_rate
        training = self.training
        use_drop = drop_p > 0.0 and (training or self.mc_dropout)
        for l in range(self.num_layers):
            x_in = F.layer_norm(x, (self.d_main,)) * self.ln_w[l] + self.ln_b[l]
            x_in = x_in + t_emb
            h = torch.bmm(x_in, self.l1_w[l]) + self.l1_b[l]
            a, b = h.chunk(2, dim=-1)
            h = a * F.relu(b)
            if use_drop:
                h = F.dropout(h, p=drop_p, training=True)
            h = torch.bmm(h, self.l2_w[l]) + self.l2_b[l]
            if use_drop:
                h = F.dropout(h, p=drop_p, training=True)
            x = x + h

        if training:
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, unbiased=False, keepdim=True)
            with torch.no_grad():
                bf = float(x.shape[1])
                # BatchNorm1d stores the unbiased variance in its running statistics.
                var_unb = var * (bf / max(bf - 1.0, 1.0))
                self.bn_rm.lerp_(mean.squeeze(1), 0.1)
                self.bn_rv.lerp_(var_unb.squeeze(1), 0.1)
            x_bn = (x - mean) * torch.rsqrt(var + 1e-5) * self.bn_w + self.bn_b
        else:
            x_bn = (x - self.bn_rm.unsqueeze(1)) * torch.rsqrt(self.bn_rv.unsqueeze(1) + 1e-5) * self.bn_w + self.bn_b
        x = F.relu(x_bn)

        out_cat = (torch.bmm(x, self.cat_w) + self.cat_b) if self.out_cat_dim > 0 else None
        out_num = None
        if self.out_num_dim > 0:
            out_num = torch.cat([
                torch.bmm(x, self.res_w) + self.res_b,
                torch.bmm(x, self.eps_w) + self.eps_b,
            ], dim=-1)
        return out_num, out_cat

    @torch.no_grad()
    def unpack_to(self, models, num_batches_tracked: int = 0):
        for i, m in enumerate(models):
            mm = m.model
            mm.first_layer.weight.copy_(self.first_w[i].T)
            mm.first_layer.bias.copy_(self.first_b[i].squeeze(0))
            mm.time_embed[0].weight.copy_(self.te0_w[i].T)
            mm.time_embed[0].bias.copy_(self.te0_b[i].squeeze(0))
            mm.time_embed[2].weight.copy_(self.te2_w[i].T)
            mm.time_embed[2].bias.copy_(self.te2_b[i].squeeze(0))
            if self.has_cond:
                mm.cond_embed[0].weight.copy_(self.ce_w[i].T)
                mm.cond_embed[0].bias.copy_(self.ce_b[i].squeeze(0))
            for l in range(self.num_layers):
                blk = mm.blocks[l]
                blk.normalization.weight.copy_(self.ln_w[l][i].squeeze(0))
                blk.normalization.bias.copy_(self.ln_b[l][i].squeeze(0))
                blk.linear1.weight.copy_(self.l1_w[l][i].T)
                blk.linear1.bias.copy_(self.l1_b[l][i].squeeze(0))
                blk.linear2.weight.copy_(self.l2_w[l][i].T)
                blk.linear2.bias.copy_(self.l2_b[l][i].squeeze(0))
            bn = mm.head[0]
            bn.weight.copy_(self.bn_w[i].squeeze(0))
            bn.bias.copy_(self.bn_b[i].squeeze(0))
            bn.running_mean.copy_(self.bn_rm[i])
            bn.running_var.copy_(self.bn_rv[i])
            if num_batches_tracked > 0:
                bn.num_batches_tracked.fill_(int(num_batches_tracked))
            if self.out_cat_dim > 0:
                mm.head_cat.weight.copy_(self.cat_w[i].T)
                mm.head_cat.bias.copy_(self.cat_b[i].squeeze(0))
            if self.out_num_dim > 0:
                mm.head_num_res.weight.copy_(self.res_w[i].T)
                mm.head_num_res.bias.copy_(self.res_b[i].squeeze(0))
                mm.head_num_eps.weight.copy_(self.eps_w[i].T)
                mm.head_num_eps.bias.copy_(self.eps_b[i].squeeze(0))
