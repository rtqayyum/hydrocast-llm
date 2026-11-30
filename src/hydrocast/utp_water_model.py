"""Numerical two-block GPT-2 water adaptation; not an exact traffic replication.

Architecture attribution: LLM-UTP, Zhang et al., Nature Communications (2026),
DOI 10.1038/s41467-026-73610-2, public source revision
50a4f5b0e76d09c952a01f07390bf57c77b22a26/model/LLM_UTP.py.
Independent implementation of the published components. Deliberate choices:
feature-axis softmax (never batch coupling); 64 convolution channels as in the
article; active blocks only; Stage 1 all active weights train, Stage 2 attention
projections frozen. No vocabulary or position embeddings: numerical station
embeddings enter the two blocks directly, as in the inspected public forward.
Haar window denoising is a declared water-specific choice, NOT author-verified.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GPT_REPOSITORY = "openai-community/gpt2"
GPT_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
MODEL_ID = "hydrocast-utp-water-v1"


def haar_trend(x):
    """One-level orthonormal Haar, MAD universal soft threshold, within 12 bins.

    x is already filled using training-only medians/past-only carry, then scaled.
    No data outside the current available-history window is used.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.shape[-1] != 12 or not np.isfinite(a).all():
        raise ValueError("Expected finite 12-bin histories")
    mean = (a[..., 0::2] + a[..., 1::2]) / math.sqrt(2)
    detail = (a[..., 0::2] - a[..., 1::2]) / math.sqrt(2)
    sigma = np.median(np.abs(detail), axis=-1, keepdims=True) / 0.6744897501960817
    threshold = sigma * math.sqrt(2 * math.log(12))
    detail = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0)
    out = np.empty_like(a)
    out[..., 0::2] = (mean + detail) / math.sqrt(2)
    out[..., 1::2] = (mean - detail) / math.sqrt(2)
    return out.astype(np.float32)


class RMS(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x / (x.square().mean(-1, keepdim=True).sqrt() + 1e-8) * self.weight


class GPTBlock(nn.Module):
    """GPT-2 pre-LN block, with explicit Linear orientation for HF Conv1D weights."""
    def __init__(self, width=768, heads=12, dropout=0.1):
        super().__init__()
        if width % heads:
            raise ValueError("Heads must divide embedding width")
        self.heads = heads
        self.ln_1 = nn.LayerNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width, eps=1e-5)
        self.mlp_in = nn.Linear(width, 4 * width)
        self.mlp_out = nn.Linear(4 * width, width)
        self.dropout = float(dropout)

    def forward(self, x):
        batch, nodes, width = x.shape
        q, k, v = self.qkv(self.ln_1(x)).split(width, dim=-1)
        def heads(a):
            return a.reshape(batch, nodes, self.heads, width // self.heads).transpose(1, 2)
        z = F.scaled_dot_product_attention(
            heads(q), heads(k), heads(v), is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        z = z.transpose(1, 2).contiguous().reshape(batch, nodes, width)
        x = x + F.dropout(self.attention_out(z), self.dropout, self.training)
        u = self.mlp_in(self.ln_2(x))
        # GPT-2 gelu_new, rather than the exact-erf GELU.
        u = 0.5 * u * (1 + torch.tanh(math.sqrt(2 / math.pi) * (u + 0.044715 * u.pow(3))))
        return x + F.dropout(self.mlp_out(u), self.dropout, self.training)

    def load_hf(self, handle, prefix):
        mapping = {
            "ln_1.weight": ("ln_1.weight", False), "ln_1.bias": ("ln_1.bias", False),
            "qkv.weight": ("attn.c_attn.weight", True), "qkv.bias": ("attn.c_attn.bias", False),
            "attention_out.weight": ("attn.c_proj.weight", True), "attention_out.bias": ("attn.c_proj.bias", False),
            "ln_2.weight": ("ln_2.weight", False), "ln_2.bias": ("ln_2.bias", False),
            "mlp_in.weight": ("mlp.c_fc.weight", True), "mlp_in.bias": ("mlp.c_fc.bias", False),
            "mlp_out.weight": ("mlp.c_proj.weight", True), "mlp_out.bias": ("mlp.c_proj.bias", False),
        }
        target = self.state_dict()
        loaded = {}
        for key, (source, transpose) in mapping.items():
            value = handle.get_tensor(prefix + source)
            if transpose:
                value = value.t()
            if value.shape != target[key].shape or not torch.isfinite(value).all():
                raise RuntimeError("Invalid pretrained block tensor " + key)
            loaded[key] = value.contiguous()
        self.load_state_dict(loaded, strict=True)


class WaterUTP(nn.Module):
    def __init__(self, width=768, heads=12, channels=64, dropout=0.1):
        super().__init__()
        if width % 2:
            raise ValueError("Embedding width must be even")
        self.raw = nn.Linear(12, 256)
        self.trend = nn.Linear(12, 256)
        self.raw_residual = nn.Linear(12, 256)
        self.fusion = nn.Conv2d(2, channels, 3, padding=1)
        self.fusion_weights = nn.Parameter(torch.ones(channels))
        self.back = nn.Linear(256, 12)
        self.fusion_norm = RMS(12)
        self.convs = nn.ModuleList([nn.Conv2d(1, channels, 3, padding=d, dilation=d) for d in (1, 2, 4)])
        self.conv_weights = nn.ParameterList([nn.Parameter(torch.ones(channels)) for _ in range(3)])
        self.grus = nn.ModuleList([nn.GRU(12, 12, batch_first=True) for _ in range(3)])
        self.gru_weights = nn.Parameter(torch.full((3,), 0.33))
        self.gru_norm = RMS(12)
        self.encoder_mlp = nn.Sequential(nn.Linear(12, 256), nn.GELU(), nn.Linear(256, 12))
        self.raw_projection = nn.Linear(12, width // 2)
        self.encoded_projection = nn.Linear(12, width // 2)
        self.blocks = nn.ModuleList([GPTBlock(width, heads, dropout) for _ in range(2)])
        self.output = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 1))
        self.width = width

    @staticmethod
    def fuse(z, weights):
        return (z * weights[None, :, None, None]).sum(1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[-2:] != (12, 2) or not (1 <= x.shape[1] <= 256):
            raise ValueError("Expected [batch, nodes<=256, 12, 2]")
        raw = x[..., 0]
        a, b = F.relu(self.raw(raw)), F.relu(self.trend(x[..., 1]))
        # Explicit feature-axis normalization avoids mixing distinct forecast origins.
        z = torch.stack((a * a.softmax(-1), b * b.softmax(-1)), dim=1)
        z = self.fuse(self.fusion(z), self.fusion_weights) + self.raw_residual(raw)
        z = self.fusion_norm(self.back(z)).unsqueeze(1)
        outputs = []
        for conv, weights, gru in zip(self.convs, self.conv_weights, self.grus):
            encoded = self.fuse(F.relu(conv(z)), weights) + raw
            outputs.append(gru(encoded)[0])  # Station sequence, as in inspected source.
        encoded = sum(w * v for w, v in zip(self.gru_weights, outputs)) + raw
        encoded = self.encoder_mlp(self.gru_norm(encoded)) + encoded
        x = torch.cat((self.raw_projection(raw), self.encoded_projection(encoded)), dim=-1)
        for block in self.blocks:
            x = block(x)
        return self.output(x).squeeze(-1)

    def stage(self, regional=False):
        for p in self.parameters():
            p.requires_grad_(True)
        if regional:
            for block in self.blocks:
                for layer in (block.qkv, block.attention_out):
                    for p in layer.parameters():
                        p.requires_grad_(False)
        return {
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "frozen_names": [n for n, p in self.named_parameters() if not p.requires_grad],
        }

    def pretrained(self, path):
        from safetensors import safe_open
        if self.width != 768:
            raise ValueError("Pretrained GPT-2 requires width=768")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            prefix = "transformer." if "transformer.h.0.ln_1.weight" in keys else ""
            for i, block in enumerate(self.blocks):
                block.load_hf(handle, prefix + "h.%d." % i)


def masked_mse(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("Shape or mask dtype mismatch")
    if not mask.any():
        raise ValueError("Empty supervised batch")
    selected, truth = prediction[mask], target[mask]
    if not torch.isfinite(selected).all() or not torch.isfinite(truth).all():
        raise FloatingPointError("Nonfinite supervised value")
    return (selected - truth).square().mean()
