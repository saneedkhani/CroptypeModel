"""Crop-type model architectures (PyTorch). Every model has the same contract:

    input   x: float32 tensor (B, T=7, C=11)  normalised monthly values (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI)
    output  logits (B, num_classes)

The architectures follow the papers screened in researchPapers/ and baselineReproduction/ and were written for this
repository (no third-party model code is copied). Adaptations to the 7-step monthly series are listed per class.

| name          | paper                                   | idea                                                         |
|---------------|-----------------------------------------|--------------------------------------------------------------|
| tempcnn       | Pelletier et al. 2019; BreizhCrops 2019 | 3 temporal conv blocks + dense layer                         |
| msresnet      | BreizhCrops 2019 (MSResNet)             | 3 parallel residual branches with kernels 3 / 5 / 7          |
| lstm          | BreizhCrops 2019 (LSTM)                 | LayerNorm -> stacked (bi)LSTM / GRU -> last states of all layers |
| transformer   | BreizhCrops 2019 (TransformerEncoder)   | self-attention encoder + day-of-year encoding, max-pool      |
| inceptiontime | Fawaz et al. 2020; BreizhCrops 2019     | inception modules with residual connections                  |
| ltae          | Garnot & Landrieu 2020 (PSE + L-TAE)    | per-date embedding, lightweight temporal attention (master query per head) |
"""
from __future__ import annotations

import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.code.common import DOY, NB, T


def sinusoid_table(positions, d_hid: int, period: float = 1000.0) -> torch.Tensor:
    """Transformer-style sinusoidal encoding of the given positions (here: day of year), shape (len(positions), d_hid)."""
    pos = torch.tensor(list(positions), dtype=torch.float32)[:, None]
    i = torch.arange(d_hid, dtype=torch.float32)[None, :]
    angle = pos / torch.pow(torch.tensor(float(period)), 2 * torch.div(i, 2, rounding_mode="floor") / d_hid)
    table = torch.zeros(len(positions), d_hid)
    table[:, 0::2] = torch.sin(angle[:, 0::2])
    table[:, 1::2] = torch.cos(angle[:, 1::2])
    return table


class _BNTime(nn.Module):
    """BatchNorm over the channel axis of a (B, T, C) tensor (statistics over batch and time)."""

    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


# ---------------------------------------------------------------------------------------------------------- TempCNN
class TempCNN(nn.Module):
    """Pelletier et al. 2019: three Conv1d-BatchNorm-ReLU-Dropout blocks over time, flatten, dense layer (4 x hidden)."""

    def __init__(self, input_dim: int, num_classes: int, seq_len: int = T, hidden_dims: int = 128, kernel_size: int = 7,
                 dropout: float = 0.18):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("tempcnn: kernel_size must be odd")
        layers, c = [], input_dim
        for _ in range(3):
            layers += [nn.Conv1d(c, hidden_dims, kernel_size, padding=kernel_size // 2), nn.BatchNorm1d(hidden_dims),
                       nn.ReLU(), nn.Dropout(dropout)]
            c = hidden_dims
        self.convs = nn.Sequential(*layers)
        self.dense = nn.Sequential(nn.Flatten(), nn.Linear(hidden_dims * seq_len, 4 * hidden_dims),
                                   nn.BatchNorm1d(4 * hidden_dims), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(4 * hidden_dims, num_classes)

    def forward(self, x):
        return self.head(self.dense(self.convs(x.transpose(1, 2))))


# ---------------------------------------------------------------------------------------------------------- MS-ResNet
class _ResBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, k, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)
        self.short = nn.Identity() if cin == cout else nn.Sequential(nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(h)) + self.short(x))


class MSResNet(nn.Module):
    """Multi-scale 1D ResNet: a stem convolution, then one residual branch per kernel size (widths hidden, 2x, 4x),
    global average pooling per branch, concatenation, linear head.
    Adaptation: no striding / max-pooling (the series has only 7 steps), so the branches see the full sequence."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: int = 32, kernel_sizes=(3, 5, 7),
                 blocks_per_stage: int = 1, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(input_dim, hidden_dims, 7, padding=3, bias=False), nn.BatchNorm1d(hidden_dims), nn.ReLU())
        widths = [hidden_dims, 2 * hidden_dims, 4 * hidden_dims]
        branches = []
        for k in kernel_sizes:
            if k % 2 == 0:
                raise ValueError("msresnet: kernel sizes must be odd")
            blocks, c = [], hidden_dims
            for w in widths:
                for _ in range(int(blocks_per_stage)):
                    blocks.append(_ResBlock1d(c, w, k))
                    c = w
            branches.append(nn.Sequential(*blocks))
        self.branches = nn.ModuleList(branches)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * hidden_dims * len(kernel_sizes), num_classes)

    def forward(self, x):
        h = self.stem(x.transpose(1, 2))
        z = torch.cat([b(h).mean(-1) for b in self.branches], dim=1)
        return self.head(self.drop(z))


# ---------------------------------------------------------------------------------------------------------- LSTM / GRU
class RNNClassifier(nn.Module):
    """Input LayerNorm -> stacked LSTM or GRU -> final hidden states of all layers and directions -> LayerNorm -> linear."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: int = 128, num_layers: int = 4, dropout: float = 0.57,
                 bidirectional: bool = True, cell: str = "lstm"):
        super().__init__()
        if cell not in ("lstm", "gru"):
            raise ValueError("lstm: cell must be 'lstm' or 'gru'")
        self.cell = cell
        self.in_norm = nn.LayerNorm(input_dim)
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(input_dim, hidden_dims, num_layers=int(num_layers), batch_first=True,
                       dropout=dropout if num_layers > 1 else 0.0, bidirectional=bool(bidirectional))
        d = hidden_dims * int(num_layers) * (2 if bidirectional else 1)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, num_classes)

    def forward(self, x):
        _, state = self.rnn(self.in_norm(x))
        h = state[0] if self.cell == "lstm" else state                  # (layers * directions, B, hidden)
        h = h.transpose(0, 1).flatten(1)
        return self.head(self.drop(self.out_norm(h)))


# ---------------------------------------------------------------------------------------------------------- Transformer
class TransformerClassifier(nn.Module):
    """Linear embedding -> + sinusoidal day-of-year encoding -> Transformer encoder -> max over time -> linear head.
    Adaptation: the day-of-year encoding (middle of each month) is added; the BreizhCrops version has none."""

    def __init__(self, input_dim: int, num_classes: int, d_model: int = 64, n_head: int = 2, n_layers: int = 5,
                 dim_ff: int = 128, dropout: float = 0.018, positions=tuple(DOY), period: float = 1000.0):
        super().__init__()
        if d_model % n_head:
            raise ValueError("transformer: d_model must be divisible by n_head")
        self.inp = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.register_buffer("pos", sinusoid_table(positions, d_model, period))
        layer = nn.TransformerEncoderLayer(d_model, n_head, dim_ff, dropout, activation="relu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, int(n_layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        h = self.encoder(self.inp(x) + self.pos)
        return self.head(self.norm(h.max(dim=1).values))


# ---------------------------------------------------------------------------------------------------------- InceptionTime
class _InceptionModule(nn.Module):
    def __init__(self, cin: int, n_filters: int, kernel_sizes):
        super().__init__()
        self.use_bottleneck = cin > 1
        self.bottleneck = nn.Conv1d(cin, n_filters, 1, bias=False) if self.use_bottleneck else nn.Identity()
        cb = n_filters if self.use_bottleneck else cin
        self.convs = nn.ModuleList([nn.Conv1d(cb, n_filters, k, padding=k // 2, bias=False) for k in kernel_sizes])
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(cin, n_filters, 1, bias=False))
        self.bn = nn.BatchNorm1d(n_filters * (len(kernel_sizes) + 1))

    def forward(self, x):
        b = self.bottleneck(x)
        return F.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], dim=1)))


class InceptionTime(nn.Module):
    """Inception modules (bottleneck, parallel convolutions, max-pool branch) with a residual connection every 3 modules,
    global average pooling, linear head. Adaptation: kernel sizes 7 / 5 / 3 instead of 40 / 20 / 10 (series of 7 steps)."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: int = 128, depth: int = 6, kernel_sizes=(7, 5, 3)):
        super().__init__()
        n_branch = len(kernel_sizes) + 1
        if hidden_dims % n_branch:
            raise ValueError(f"inceptiontime: hidden_dims must be divisible by {n_branch}")
        if any(k % 2 == 0 for k in kernel_sizes):
            raise ValueError("inceptiontime: kernel sizes must be odd")
        nf = hidden_dims // n_branch
        blocks, shortcuts, c, res_in = [], [], input_dim, input_dim
        for d in range(int(depth)):
            blocks.append(_InceptionModule(c, nf, kernel_sizes))
            c = hidden_dims
            if d % 3 == 2:
                shortcuts.append(nn.Sequential(nn.Conv1d(res_in, c, 1, bias=False), nn.BatchNorm1d(c)))
                res_in = c
        self.blocks = nn.ModuleList(blocks)
        self.shortcuts = nn.ModuleList(shortcuts)
        self.head = nn.Linear(hidden_dims, num_classes)

    def forward(self, x):
        h = x.transpose(1, 2)
        res, s = h, 0
        for d, m in enumerate(self.blocks):
            h = m(h)
            if d % 3 == 2:
                h = F.relu(h + self.shortcuts[s](res))
                res, s = h, s + 1
        return self.head(h.mean(-1))


# ---------------------------------------------------------------------------------------------------------- L-TAE
class LTAE(nn.Module):
    """Lightweight Temporal Attention Encoder (Garnot & Landrieu 2020). Each head has one learned master query; keys are
    a linear projection of the input; the values of head h are the h-th group of input channels (no value projection);
    the head outputs are concatenated, followed by an optional MLP, dropout and LayerNorm."""

    def __init__(self, in_channels: int = 128, d_model: int = 128, n_head: int = 8, d_k: int = 8, mlp_dims=(),
                 dropout: float = 0.2, positions=tuple(DOY), period: float = 1000.0):
        super().__init__()
        if d_model % n_head:
            raise ValueError("ltae: d_model must be divisible by n_head")
        self.n_head, self.d_k, self.d_model = int(n_head), int(d_k), int(d_model)
        self.in_norm = nn.LayerNorm(in_channels)
        self.inconv = nn.Identity() if d_model == in_channels else nn.Sequential(nn.Linear(in_channels, d_model), nn.LayerNorm(d_model))
        self.register_buffer("pos", sinusoid_table(positions, d_model // n_head, period).repeat(1, n_head))
        self.query = nn.Parameter(torch.randn(self.n_head, self.d_k) * math.sqrt(2.0 / self.d_k))
        self.key = nn.Linear(d_model, self.n_head * self.d_k)
        nn.init.normal_(self.key.weight, mean=0.0, std=math.sqrt(2.0 / self.d_k))
        mlp, c = [], d_model
        for w in mlp_dims:
            mlp += [nn.Linear(c, w), nn.BatchNorm1d(w), nn.ReLU()]
            c = w
        self.mlp = nn.Sequential(*mlp)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(c)
        self.out_dim = c

    def attention(self, x):
        h = self.inconv(self.in_norm(x)) + self.pos                               # (B, T, d_model)
        k = self.key(h).unflatten(-1, (self.n_head, self.d_k))                   # (B, T, H, d_k)
        att = torch.softmax(torch.einsum("bthd,hd->bht", k, self.query) / math.sqrt(self.d_k), dim=-1)   # (B, H, T)
        return h, att

    def forward(self, x):
        h, att = self.attention(x)
        v = h.unflatten(-1, (self.n_head, self.d_model // self.n_head))          # (B, T, H, d_model / H)
        out = torch.einsum("bht,bthd->bhd", att, v).flatten(1)                   # (B, d_model)
        return self.out_norm(self.drop(self.mlp(out)))


class LTAEClassifier(nn.Module):
    """PSE + L-TAE for single pixels. The pixel-set encoder of a set with one pixel reduces to a per-date MLP
    (Linear-BN-ReLU layers, then Linear-BN to d_model); then L-TAE over the 7 dates; then an MLP decoder."""

    def __init__(self, input_dim: int, num_classes: int, embed_dims=(32, 64), d_model: int = 128, n_head: int = 8,
                 d_k: int = 8, dropout: float = 0.2, decoder_dims=(64, 32), positions=tuple(DOY), period: float = 1000.0):
        super().__init__()
        layers, c = [], input_dim
        for w in embed_dims:
            layers += [nn.Linear(c, w), _BNTime(w), nn.ReLU()]
            c = w
        layers += [nn.Linear(c, d_model), _BNTime(d_model)]
        self.embed = nn.Sequential(*layers)
        self.encoder = LTAE(d_model, d_model, n_head, d_k, (), dropout, positions, period)
        dec, c = [], self.encoder.out_dim
        for w in decoder_dims:
            dec += [nn.Linear(c, w), nn.BatchNorm1d(w), nn.ReLU()]
            c = w
        dec.append(nn.Linear(c, num_classes))
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(self.embed(x)))


# ---------------------------------------------------------------------------------------------------------- registry
MODELS: dict[str, type[nn.Module]] = {
    "tempcnn": TempCNN, "msresnet": MSResNet, "lstm": RNNClassifier, "transformer": TransformerClassifier,
    "inceptiontime": InceptionTime, "ltae": LTAEClassifier}
PAPERS = {
    "tempcnn": "Pelletier et al. 2019 (TempCNN); BreizhCrops, Russwurm et al. 2019",
    "msresnet": "BreizhCrops, Russwurm et al. 2019 (MSResNet)",
    "lstm": "BreizhCrops, Russwurm et al. 2019 (LSTM); CropHarvest LSTM, Tseng et al. 2021",
    "transformer": "BreizhCrops, Russwurm et al. 2019 (TransformerEncoder)",
    "inceptiontime": "Ismail Fawaz et al. 2020 (InceptionTime); BreizhCrops, Russwurm et al. 2019",
    "ltae": "Garnot & Landrieu 2020 (PSE + L-TAE)"}


def build_model(name: str, num_classes: int, params: dict | None = None, input_dim: int = NB, seq_len: int = T) -> nn.Module:
    """Build a model by registry name. Unknown parameters raise an error (no silent typos in configs / HPO spaces)."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {sorted(MODELS)}")
    cls = MODELS[name]
    kw = dict(params or {})
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self", "input_dim", "num_classes"}
    unknown = set(kw) - accepted
    if unknown:
        raise ValueError(f"{name}: unknown model parameters {sorted(unknown)} (accepted: {sorted(accepted)})")
    for k, v in list(kw.items()):
        if isinstance(v, list):
            kw[k] = tuple(v)
    if "seq_len" in accepted:
        kw.setdefault("seq_len", seq_len)
    return cls(input_dim=input_dim, num_classes=num_classes, **kw)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


class InferenceWrapper(nn.Module):
    """Raw features (B, 77) month-major -> class probabilities (B, C): reshape to (B, 7, 11), normalise with the
    training-split mean / std, model, softmax. This is the module exported as the frozen TorchScript file."""

    def __init__(self, model: nn.Module, mu, sd):
        super().__init__()
        self.model = model
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32).reshape(NB))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32).reshape(NB))

    def forward(self, x):
        z = (x.reshape(-1, T, NB) - self.mu) / self.sd
        return torch.softmax(self.model(z).float(), dim=-1)
