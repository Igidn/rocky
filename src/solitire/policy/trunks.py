"""Interchangeable sequence trunks for the learned policy.

Every trunk consumes one policy step at a time: an input of shape
``(N, in_features)`` and an optional carry state, and returns a hidden vector
``(N, hidden_size)`` plus the updated carry.  The carry is opaque to callers, so
a GRU hidden tensor, a Mamba scan state, a transformer KV cache or ``None`` (for
the memoryless MLP) can all be swapped without changing the surrounding code.

The four variants share a parameter budget so ablations compare memory
mechanisms rather than capacity.  The budget is an input projection plus
``8 * hidden_size**2`` parameters per layer; each trunk picks its internal
width (MLP expansion, attention feed-forward size, GRU hidden size, Mamba inner
width) as the integer whose exact parameter count lands closest to that
budget.  At the default configuration the four counts agree within about one
percent, and the spread stays under ten percent for hidden sizes of nine and
above; very small widths cannot hit the budget because every block has a fixed
minimum cost.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "GRUTrunk",
    "MLPTrunk",
    "MambaTrunk",
    "SequenceTrunk",
    "TransformerTrunk",
    "build_trunk",
]

#: Parameters per layer, as a multiple of ``hidden_size**2``.
_BLOCK_BUDGET = 8
#: Default state width of the selective scan.
_D_STATE = 16
#: Depthwise convolution kernel of the selective scan block.
_CONV_KERNEL = 4


def _resolve_device_dtype(
    module: nn.Module, device: Any, dtype: Any
) -> tuple[torch.device, torch.dtype]:
    """Fill missing device/dtype from the module's first parameter."""
    if device is not None and dtype is not None:
        return torch.device(device), dtype
    for param in module.parameters():
        if device is None:
            device = param.device
        if dtype is None:
            dtype = param.dtype
        break
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        dtype = torch.get_default_dtype()
    return torch.device(device), dtype


def _as_step_input(x: Tensor, in_features: int) -> Tensor:
    """Validate a single-step input of shape ``(N, in_features)``."""
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.dim() != 2:
        raise ValueError(f"x must have shape (N, {in_features}), got {tuple(x.shape)}")
    if x.shape[-1] != in_features:
        raise ValueError(
            f"x must have last dimension {in_features}, got {tuple(x.shape)}"
        )
    return x


def _closest(
    candidates: range, count_fn: Any, target: int
) -> int:
    """Return the candidate whose parameter count is closest to ``target``."""
    best = candidates[0]
    best_err = abs(count_fn(best) - target)
    for candidate in candidates:
        err = abs(count_fn(candidate) - target)
        if err < best_err:
            best, best_err = candidate, err
    return best


def _choose_heads(hidden_size: int) -> int:
    """Pick a head count that divides ``hidden_size`` (multiple of four if possible)."""
    for heads in (8, 4, 2, 1):
        if heads <= hidden_size and hidden_size % heads == 0:
            return heads
    return 1


def _sinusoidal(position: Tensor, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Fixed sinusoidal encoding for ``position`` shaped ``(N,)``."""
    position = position.to(device=device, dtype=torch.float32).unsqueeze(-1)
    half = dim // 2
    if half == 0:
        return torch.zeros(position.shape[0], dim, device=device, dtype=dtype)
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=device, dtype=torch.float32)
        / max(1, half)
    )
    angles = position * freqs
    pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.to(dtype=dtype)


@runtime_checkable
class SequenceTrunk(Protocol):
    """Interface shared by every sequence trunk."""

    hidden_size: int

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> Any:
        """Return a zeroed carry state for ``batch`` sequences."""
        ...

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        """Map ``(N, in_features)`` plus carry to ``(N, hidden_size)`` plus carry."""
        ...

    def param_count(self) -> int:
        """Number of trainable parameters."""
        ...


class _Trunk(nn.Module):
    """Common parameter counting for the concrete trunks."""

    hidden_size: int

    def param_count(self) -> int:
        return sum(param.numel() for param in self.parameters())


class MLPTrunk(_Trunk):
    """Memoryless baseline: a residual stack of feed-forward blocks.

    The carry state is always ``None``.  Each block is a two-layer MLP whose
    inner width is chosen to match the shared parameter budget.
    """

    def __init__(self, cfg: Any, in_features: int | None = None) -> None:
        super().__init__()
        hidden = int(cfg.hidden_size)
        if hidden <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden}")
        in_features = int(cfg.obs_dim if in_features is None else in_features)
        layers = max(1, int(cfg.num_layers))

        self.hidden_size = hidden
        self.in_features = in_features
        self.num_layers = layers
        self.input_proj = nn.Linear(in_features, hidden)

        target = _BLOCK_BUDGET * hidden * hidden
        width = _closest(
            range(1, 8 * hidden + 1),
            lambda w: 2 * hidden * w + w + hidden,
            target,
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, hidden))
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden)

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> None:
        return None

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        x = _as_step_input(x, self.in_features)
        h = self.input_proj(x)
        for block in self.blocks:
            h = h + block(h)
        return self.norm(h), None


class GRUTrunk(_Trunk):
    """Gated recurrent unit with a hidden carry.

    The GRU runs at an internal width sized to the shared budget and a linear
    layer projects back to ``hidden_size``.
    """

    def __init__(self, cfg: Any, in_features: int | None = None) -> None:
        super().__init__()
        hidden = int(cfg.hidden_size)
        if hidden <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden}")
        in_features = int(cfg.obs_dim if in_features is None else in_features)
        layers = max(1, int(cfg.num_layers))

        self.hidden_size = hidden
        self.in_features = in_features
        self.num_layers = layers
        self.input_proj = nn.Linear(in_features, hidden)

        target = _BLOCK_BUDGET * hidden * hidden

        def count(gru_hidden: int) -> int:
            total = 0
            for layer in range(layers):
                layer_input = hidden if layer == 0 else gru_hidden
                total += 3 * (layer_input * gru_hidden + gru_hidden * gru_hidden + 2 * gru_hidden)
            return total + gru_hidden * hidden + hidden

        self.gru_hidden = _closest(range(1, 4 * hidden + 1), count, target * layers)
        self.gru = nn.GRU(hidden, self.gru_hidden, num_layers=layers, batch_first=True)
        self.out_proj = nn.Linear(self.gru_hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> Tensor:
        device, dtype = _resolve_device_dtype(self, device, dtype)
        return torch.zeros(
            self.num_layers, batch, self.gru_hidden, device=device, dtype=dtype
        )

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        x = _as_step_input(x, self.in_features)
        if state is None:
            state = self.init_state(x.shape[0], x.device, x.dtype)
        if not isinstance(state, Tensor) or state.shape != (
            self.num_layers,
            x.shape[0],
            self.gru_hidden,
        ):
            raise ValueError("GRU state has the wrong shape or type")
        h = self.input_proj(x).unsqueeze(1)
        out, state = self.gru(h, state)
        return self.norm(self.out_proj(out[:, 0])), state


class _MambaBlock(nn.Module):
    """One selective-scan block with a depthwise causal convolution.

    The pure-PyTorch recurrence is an exact single-step selective scan.  When
    ``mamba-ssm`` is importable and the tensors live on CUDA its fused kernel is
    used for the scan; any import or kernel failure silently falls back to the
    portable path.
    """

    def __init__(self, hidden: int, d_inner: int, d_state: int, conv_kernel: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.d_inner = d_inner
        self.d_state = d_state
        self.conv_kernel = conv_kernel
        self.dt_rank = max(1, hidden // 16)

        self.in_proj = nn.Linear(hidden, 2 * d_inner)
        self.conv = nn.Conv1d(
            d_inner, d_inner, conv_kernel, groups=d_inner, padding=conv_kernel - 1
        )
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        self.dt_bias = nn.Parameter(torch.zeros(d_inner))
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32))
            .unsqueeze(0)
            .repeat(d_inner, 1)
        )
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, hidden)

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> Any:
        device, dtype = _resolve_device_dtype(self, device, dtype)
        conv = torch.zeros(
            batch, self.d_inner, self.conv_kernel - 1, device=device, dtype=dtype
        )
        ssm = torch.zeros(batch, self.d_inner, self.d_state, device=device, dtype=dtype)
        return conv, ssm

    def _scan(self, u: Tensor, dt: Tensor, b: Tensor, c: Tensor, ssm: Tensor) -> Any:
        a = -torch.exp(self.A_log.to(dtype=dt.dtype))
        if u.is_cuda:
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            except Exception:
                selective_scan_fn = None
            if selective_scan_fn is not None:
                try:
                    y, last = selective_scan_fn(
                        u.unsqueeze(-1),
                        dt.unsqueeze(-1),
                        a,
                        b.unsqueeze(-1),
                        c.unsqueeze(-1),
                        self.D.to(dtype=dt.dtype),
                        delta_softplus=False,
                        return_last_state=True,
                    )
                    return y.squeeze(-1), last
                except Exception:
                    pass
        da = torch.exp(dt.unsqueeze(-1) * a)
        db = dt.unsqueeze(-1) * b.unsqueeze(1)
        new_ssm = da * ssm + db * u.unsqueeze(-1)
        y = (new_ssm * c.unsqueeze(1)).sum(-1) + self.D.to(dtype=u.dtype) * u
        return y, new_ssm

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        if state is None:
            state = self.init_state(x.shape[0], x.device, x.dtype)
        conv_state, ssm_state = state

        x_in, z = self.in_proj(x).chunk(2, dim=-1)
        window = torch.cat([conv_state, x_in.unsqueeze(-1)], dim=-1)
        new_conv = window[..., 1:]
        kernel = self.conv.weight[:, 0, :].unsqueeze(0)
        u = (window * kernel).sum(-1) + self.conv.bias

        dt_raw, b, c = self.x_proj(u).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt_raw) + self.dt_bias)
        y, new_ssm = self._scan(u, dt, b, c, ssm_state)
        y = y * F.silu(z)
        return self.out_proj(y), (new_conv, new_ssm)


class MambaTrunk(_Trunk):
    """Stack of selective-scan blocks with an O(1) recurrent carry.

    ``mamba-ssm`` is optional: the block imports it lazily and falls back to a
    correct pure-PyTorch scan, so the trunk runs on CPU without CUDA kernels.
    """

    def __init__(self, cfg: Any, in_features: int | None = None) -> None:
        super().__init__()
        hidden = int(cfg.hidden_size)
        if hidden <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden}")
        in_features = int(cfg.obs_dim if in_features is None else in_features)
        layers = max(1, int(cfg.num_layers))

        self.hidden_size = hidden
        self.in_features = in_features
        self.num_layers = layers
        self.input_proj = nn.Linear(in_features, hidden)

        dt_rank = max(1, hidden // 16)
        target = _BLOCK_BUDGET * hidden * hidden

        def count(d_inner: int) -> int:
            return (
                hidden * 2 * d_inner
                + 2 * d_inner
                + d_inner * _CONV_KERNEL
                + d_inner
                + d_inner * (dt_rank + 2 * _D_STATE)
                + (dt_rank + 2 * _D_STATE)
                + dt_rank * d_inner
                + d_inner
                + d_inner
                + d_inner * _D_STATE
                + d_inner
                + d_inner * hidden
                + hidden
            )

        self.d_inner = _closest(range(1, 6 * hidden + 1), count, target)
        self.blocks = nn.ModuleList(
            _MambaBlock(hidden, self.d_inner, _D_STATE, _CONV_KERNEL)
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden)

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> Any:
        device, dtype = _resolve_device_dtype(self, device, dtype)
        return tuple(
            block.init_state(batch, device, dtype) for block in self.blocks
        )

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        x = _as_step_input(x, self.in_features)
        if state is None:
            state = self.init_state(x.shape[0], x.device, x.dtype)
        if not isinstance(state, (tuple, list)) or len(state) != len(self.blocks):
            raise ValueError("Mamba state must hold one entry per block")
        h = self.input_proj(x)
        new_state = []
        for block, block_state in zip(self.blocks, state, strict=True):
            out, block_state = block(h, block_state)
            h = h + out
            new_state.append(block_state)
        return self.norm(h), tuple(new_state)


class _TransformerBlock(nn.Module):
    """Pre-norm causal self-attention plus a feed-forward network."""

    def __init__(self, hidden: int, heads: int, ff: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, ff), nn.GELU(), nn.Linear(ff, hidden)
        )
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, x: Tensor, cache: Any, position: Tensor) -> tuple[Tensor, Any]:
        batch = x.shape[0]
        pe = _sinusoidal(position, self.hidden, x.device, x.dtype)
        qkv = self.qkv(self.norm1(x) + pe)
        q, k, v = qkv.view(batch, 1, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        # q/k/v: (N, heads, 1, head_dim)
        cache_k, cache_v = cache
        k_all = torch.cat([cache_k, k], dim=2)
        v_all = torch.cat([cache_v, v], dim=2)
        scores = (q @ k_all.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        context = (attn @ v_all).transpose(1, 2).reshape(batch, 1, self.hidden)
        x = x + self.out(context.squeeze(1))
        x = x + self.mlp(self.norm2(x))
        return x, (k_all, v_all)


class TransformerTrunk(_Trunk):
    """Causal transformer decoded one step at a time through a KV cache.

    The cache is the carry state, so memory grows with the number of steps seen
    only up to ``context_window``; older keys and values are dropped once the
    window is full.  Sinusoidal positions keep the cache order-aware.
    """

    def __init__(self, cfg: Any, in_features: int | None = None) -> None:
        super().__init__()
        hidden = int(cfg.hidden_size)
        if hidden <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden}")
        in_features = int(cfg.obs_dim if in_features is None else in_features)
        layers = max(1, int(cfg.num_layers))

        self.hidden_size = hidden
        self.in_features = in_features
        self.num_layers = layers
        self.heads = _choose_heads(hidden)
        self.head_dim = hidden // self.heads
        window = int(cfg.context_window)
        self.max_cache = window if window > 0 else None
        self.input_proj = nn.Linear(in_features, hidden)

        target = _BLOCK_BUDGET * hidden * hidden
        attention = 3 * hidden * hidden + 3 * hidden + hidden * hidden + hidden
        ff = _closest(
            range(1, 6 * hidden + 1),
            lambda width: attention + 2 * hidden * width + width + hidden + 4 * hidden,
            target,
        )
        self.blocks = nn.ModuleList(
            _TransformerBlock(hidden, self.heads, ff) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden)

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> Any:
        device, dtype = _resolve_device_dtype(self, device, dtype)
        empty = torch.zeros(
            batch, self.heads, 0, self.head_dim, device=device, dtype=dtype
        )
        caches = tuple((empty, empty) for _ in range(self.num_layers))
        position = torch.zeros(batch, device=device, dtype=torch.long)
        return caches, position

    def forward(self, x: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        x = _as_step_input(x, self.in_features)
        if state is None:
            state = self.init_state(x.shape[0], x.device, x.dtype)
        if not isinstance(state, tuple) or len(state) != 2:
            raise ValueError("Transformer state must be (per-layer KV caches, position)")
        caches, position = state
        if len(caches) != len(self.blocks):
            raise ValueError("Transformer state must hold one cache per block")
        if position.shape != (x.shape[0],):
            raise ValueError("Transformer position must have shape (N,)")

        h = self.input_proj(x)
        new_caches = []
        for block, cache in zip(self.blocks, caches, strict=True):
            h, cache = block(h, cache, position)
            if self.max_cache is not None and cache[0].shape[2] > self.max_cache:
                cache = (cache[0][:, :, -self.max_cache :], cache[1][:, :, -self.max_cache :])
            new_caches.append(cache)
        return self.norm(h), (tuple(new_caches), position + 1)


_TRUNKS = {
    "mlp": MLPTrunk,
    "gru": GRUTrunk,
    "mamba": MambaTrunk,
    "transformer": TransformerTrunk,
}


def build_trunk(name: str, cfg: Any) -> SequenceTrunk:
    """Construct the trunk selected by ``name``.

    ``name`` is one of ``mlp``, ``gru``, ``mamba`` or ``transformer``; ``cfg`` is
    a policy configuration providing ``hidden_size``, ``num_layers``,
    ``obs_dim`` and ``context_window``.
    """
    key = str(name).lower()
    try:
        cls = _TRUNKS[key]
    except KeyError as exc:
        raise ValueError(
            f"unknown trunk {name!r}; expected one of {sorted(_TRUNKS)}"
        ) from exc
    return cls(cfg)  # type: ignore[return-value]
