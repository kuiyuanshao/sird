import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ReGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=-1)
        return a * F.relu(b)

def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
        timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2: embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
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

    def forward(self, x_curr, cond, t):
        t_emb = self.time_embed(timestep_embedding(t, self.d_emb))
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
