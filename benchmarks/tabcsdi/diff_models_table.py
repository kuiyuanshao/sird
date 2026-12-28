import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def get_torch_trans(heads=8, layers=1, channels=64):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu"
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers)


def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer


class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(
            0
        )
        table = steps * frequencies
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)
        return table


class diff_CSDI(nn.Module):
    def __init__(self, config, inputdim=2):
        super().__init__()
        self.config = config
        self.channels = config["channels"]

        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )

        self.token_emb_dim = config["token_emb_dim"] if config["mixed"] else 1
        inputdim = 2 * self.token_emb_dim

        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, self.token_emb_dim, 1)
        nn.init.zeros_(self.output_projection2.weight)

        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    side_dim=config["side_dim"],
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                )
                for _ in range(config["layers"])
            ]
        )

    def forward(self, x, cond_info, diffusion_step):
        B, inputdim, K, L = x.shape

        x = x.reshape(B, inputdim, K * L)
        x = self.input_projection(x)
        x = F.relu(x)
        x = x.reshape(B, self.channels, K, L)

        diffusion_emb = self.diffusion_embedding(diffusion_step)

        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, cond_info, diffusion_emb)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, self.channels, K * L)

        x = self.output_projection1(x)
        x = F.relu(x)
        x = self.output_projection2(x)
        if self.config["mixed"]:
            x = x.permute(0, 2, 1)
            x = x.reshape(B, K, L * self.token_emb_dim)
        else:
            x = x.reshape(B, K, L)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

        self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)
        self.feature_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)

    def forward_time(self, y, base_shape):
        B, channel, K, L = base_shape
        if L == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3).reshape(B * K, channel, L)
        y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y

    def forward_feature(self, y, base_shape):
        B, channel, K, L = base_shape
        if K == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
        y = self.feature_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
        return y

    def forward(self, x, cond_info, diffusion_emb):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)

        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(
            -1
        )
        y = x + diffusion_emb

        y = self.forward_time(y, base_shape)
        y = self.forward_feature(y, base_shape)
        y = self.mid_projection(y)

        _, cond_dim, _, _ = cond_info.shape
        cond_info = cond_info.reshape(B, cond_dim, K * L)
        cond_info = self.cond_projection(cond_info)
        y = y + cond_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)
        return (x + residual) / math.sqrt(2.0), skip


class ManualTransformerBlock(nn.Module):
    def __init__(self, d_model=128, nhead=2, dim_feedforward=64, dropout=0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x):
        B, L, D = x.shape
        qkv = self.qkv_proj(x).view(B, L, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        dp = self.dropout_p if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=dp)
        attn = attn.transpose(1, 2).reshape(B, L, D)
        x = self.norm1(x + F.dropout(self.out_proj(attn), p=dp, training=self.training))
        ff = self.linear2(F.dropout(F.gelu(self.linear1(x)), p=dp, training=self.training))
        return self.norm2(x + F.dropout(ff, p=dp, training=self.training))


class ResidualBlockV3(nn.Module):
    def __init__(self, time_dim, feat_dim, has_mask, channels, diffusion_embedding_dim, nheads):
        super().__init__()
        self.has_mask = has_mask
        side_dim = time_dim + feat_dim + (1 if has_mask else 0)
        cond_std = math.sqrt(2.0 / side_dim)

        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_pe_proj = nn.Linear(time_dim, 2 * channels)
        self.cond_fe_proj = nn.Linear(feat_dim, 2 * channels, bias=False)
        nn.init.normal_(self.cond_pe_proj.weight, std=cond_std)
        nn.init.normal_(self.cond_fe_proj.weight, std=cond_std)
        if has_mask:
            self.cond_mask_weight = nn.Parameter(torch.empty(2 * channels))
            nn.init.normal_(self.cond_mask_weight, std=cond_std)

        self.mid_projection = nn.Linear(channels, 2 * channels)
        self.output_projection = nn.Linear(channels, 2 * channels)
        nn.init.kaiming_normal_(self.mid_projection.weight)
        nn.init.kaiming_normal_(self.output_projection.weight)

        self.time_layer = ManualTransformerBlock(channels, nheads, dim_feedforward=64, dropout=0.1)

    def forward(self, x, cached_pe, feat_emb, cond_mask, diffusion_emb):
        y = x + self.diffusion_projection(diffusion_emb).unsqueeze(1)
        if y.shape[1] > 1:
            y = self.time_layer(y)
        cond_base = self.cond_pe_proj(cached_pe) + self.cond_fe_proj(feat_emb)
        if self.has_mask:
            y = self.mid_projection(y) + cond_base + cond_mask * self.cond_mask_weight
        else:
            y = self.mid_projection(y) + cond_base
        gate, filt = torch.chunk(y, 2, dim=-1)
        y = torch.sigmoid(gate) * torch.tanh(filt)
        y = self.output_projection(y)
        residual, skip = torch.chunk(y, 2, dim=-1)
        return (x + residual) * (1.0 / math.sqrt(2.0)), skip


class DiffCSDIV3(nn.Module):
    def __init__(self, config, time_dim, feat_dim, has_mask):
        super().__init__()
        self.config = config
        self.channels = config["channels"]
        self.token_emb_dim = config["token_emb_dim"] if config["mixed"] else 1
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )
        self.input_projection = nn.Linear(2 * self.token_emb_dim, self.channels)
        self.output_projection1 = nn.Linear(self.channels, self.channels)
        self.output_projection2 = nn.Linear(self.channels, self.token_emb_dim)
        nn.init.kaiming_normal_(self.input_projection.weight)
        nn.init.kaiming_normal_(self.output_projection1.weight)
        nn.init.zeros_(self.output_projection2.weight)
        self.residual_layers = nn.ModuleList(
            [
                ResidualBlockV3(
                    time_dim=time_dim,
                    feat_dim=feat_dim,
                    has_mask=has_mask,
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                )
                for _ in range(config["layers"])
            ]
        )

    def forward(self, x, cached_pe, feat_emb, cond_mask, diffusion_step):
        h = F.relu(self.input_projection(x))
        diff_emb = self.diffusion_embedding(diffusion_step)
        skip_sum = None
        for layer in self.residual_layers:
            h, skip = layer(h, cached_pe, feat_emb, cond_mask, diff_emb)
            skip_sum = skip if skip_sum is None else (skip_sum + skip)
        out = F.relu(self.output_projection1(skip_sum * (1.0 / math.sqrt(len(self.residual_layers)))))
        out = self.output_projection2(out)
        if self.token_emb_dim == 1:
            return out.squeeze(-1)
        return out.reshape(out.shape[0], -1)
