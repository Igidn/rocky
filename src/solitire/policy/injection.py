"""Mode and event feature injection for the sequence policy.

The flight phase is a small discrete mode and the environment also exposes a
handful of continuous event features (trigger requests, phase timers, ...).
:class:`StateInjection` embeds the mode, projects it together with the event
features into the trunk width, and either adds the result to the trunk features
or uses it to FiLM-modulate them.

The module is memoryless: it operates on the last dimension only and keeps the
leading batch layout, so it can be dropped between any two trunk blocks.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import PolicyConfig

__all__ = ["MODE_COUNT", "StateInjection"]

#: Number of flight-phase modes understood by the phase machine (0..7).
MODE_COUNT = 8


class StateInjection(nn.Module):
    """Inject flight mode and event features into trunk hidden features.

    Parameters
    ----------
    hidden_size:
        Width of the trunk features, i.e. the last dimension of ``hidden``.
    mode_dim:
        Size of the learned mode embedding.
    event_dim:
        Number of continuous event features.  ``0`` disables the event
        projection; the caller may then omit the ``event`` argument.
    num_modes:
        Number of distinct mode indices.  Indices outside ``0..num_modes-1``
        are clamped, so an unexpected mode never indexes out of range.
    film:
        When ``True`` the mode / event features produce a per-channel scale
        and shift that modulate ``hidden``.  When ``False`` they produce an
        additive offset instead.
    film_hidden:
        Width of the hidden layer used to produce the FiLM parameters.
        Defaults to ``hidden_size``.

    Notes
    -----
    The output has the same shape, dtype and device as ``hidden``.  Only the
    last dimension is touched; any leading batch dimensions are preserved in
    order.
    """

    def __init__(
        self,
        hidden_size: int,
        mode_dim: int = 8,
        event_dim: int = 0,
        *,
        num_modes: int = MODE_COUNT,
        film: bool = False,
        film_hidden: int | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if mode_dim <= 0:
            raise ValueError(f"mode_dim must be positive, got {mode_dim}")
        if event_dim < 0:
            raise ValueError(f"event_dim must be non-negative, got {event_dim}")
        if num_modes <= 0:
            raise ValueError(f"num_modes must be positive, got {num_modes}")

        self.hidden_size = int(hidden_size)
        self.mode_dim = int(mode_dim)
        self.event_dim = int(event_dim)
        self.num_modes = int(num_modes)
        self.film = bool(film)

        self.mode_embedding = nn.Embedding(self.num_modes, self.mode_dim)

        # The additive and FiLM paths use disjoint parameters: the additive
        # projections would be dead weights under FiLM (and vice versa).
        self.mode_proj: nn.Linear | None = None
        self.event_proj: nn.Linear | None = None
        self.film_net: nn.Sequential | None = None

        if self.film:
            film_in = self.mode_dim + self.event_dim
            film_width = int(film_hidden) if film_hidden is not None else self.hidden_size
            if film_width <= 0:
                raise ValueError(f"film_hidden must be positive, got {film_width}")
            self.film_net = nn.Sequential(
                nn.Linear(film_in, film_width),
                nn.SiLU(),
                nn.Linear(film_width, 2 * self.hidden_size),
            )
            # Start near the identity transform: zero shift, unit scale.
            last = self.film_net[-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, std=0.02)
            nn.init.zeros_(last.bias)
        else:
            self.mode_proj = nn.Linear(self.mode_dim, self.hidden_size)
            if self.event_dim > 0:
                self.event_proj = nn.Linear(self.event_dim, self.hidden_size)

    @classmethod
    def from_config(
        cls,
        cfg: PolicyConfig,
        event_dim: int = 0,
        *,
        film: bool = False,
        num_modes: int = MODE_COUNT,
        film_hidden: int | None = None,
    ) -> StateInjection:
        """Build an injection module from a :class:`PolicyConfig`.

        This is the constructor the sequence policy uses: it takes the trunk
        width and mode embedding size from the configuration and leaves the
        event-feature width to the caller.
        """
        return cls(
            hidden_size=cfg.hidden_size,
            mode_dim=cfg.mode_dim,
            event_dim=event_dim,
            num_modes=num_modes,
            film=film,
            film_hidden=film_hidden,
        )

    def _validate(self, hidden: Tensor, mode: Tensor, event: Tensor | None) -> Tensor | None:
        """Check shapes and dtypes, returning a normalized event tensor."""
        if not isinstance(hidden, Tensor):
            raise TypeError(f"hidden must be a torch.Tensor, got {type(hidden).__name__}")
        if hidden.dim() < 1 or hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"hidden must have shape (..., {self.hidden_size}), got {tuple(hidden.shape)}"
            )

        lead = hidden.shape[:-1]
        if not isinstance(mode, Tensor):
            raise TypeError(f"mode must be a torch.Tensor, got {type(mode).__name__}")
        if mode.shape != lead:
            raise ValueError(f"mode must have shape {tuple(lead)}, got {tuple(mode.shape)}")
        if mode.is_floating_point() or mode.dtype is torch.bool:
            raise TypeError(f"mode must hold integer indices, got dtype {mode.dtype}")

        if self.event_dim == 0:
            if event is not None:
                if not isinstance(event, Tensor):
                    raise TypeError(
                        f"event must be a torch.Tensor, got {type(event).__name__}"
                    )
                if event.shape != (*lead, 0):
                    raise ValueError(
                        "event features were given but event_dim is 0; "
                        "pass event_dim to the constructor"
                    )
            return None

        expected = (*lead, self.event_dim)
        if event is None:
            return hidden.new_zeros(expected)
        if not isinstance(event, Tensor):
            raise TypeError(f"event must be a torch.Tensor, got {type(event).__name__}")
        if event.shape != expected:
            raise ValueError(f"event must have shape {expected}, got {tuple(event.shape)}")
        return event

    def forward(self, hidden: Tensor, mode: Tensor, event: Tensor | None = None) -> Tensor:
        """Inject mode and event features into ``hidden``.

        Parameters
        ----------
        hidden:
            Trunk features of shape ``(..., hidden_size)``.
        mode:
            Integer mode indices of shape ``(...)``.  Values outside the
            embedding table are clamped to the nearest valid index.
        event:
            Optional continuous event features of shape ``(..., event_dim)``.
            Missing features are treated as zeros.

        Returns
        -------
        Tensor
            Features with the same shape, dtype and device as ``hidden``.
        """
        event = self._validate(hidden, mode, event)

        index = mode.to(device=hidden.device, dtype=torch.long)
        index = index.clamp(0, self.num_modes - 1)
        mode_emb = self.mode_embedding(index)

        param_dtype = self.mode_embedding.weight.dtype
        mode_emb = mode_emb.to(dtype=param_dtype)

        if event is not None:
            event_feat = event.to(device=hidden.device, dtype=param_dtype)
        else:
            event_feat = None

        if self.film:
            assert self.film_net is not None
            features = mode_emb
            if event_feat is not None:
                features = torch.cat((features, event_feat), dim=-1)
            scale_raw, shift = self.film_net(features).chunk(2, dim=-1)
            scale = 1.0 + scale_raw
            return hidden * scale.to(dtype=hidden.dtype) + shift.to(dtype=hidden.dtype)

        assert self.mode_proj is not None
        delta = self.mode_proj(mode_emb)
        if event_feat is not None and self.event_proj is not None:
            delta = delta + self.event_proj(event_feat)
        return hidden + delta.to(dtype=hidden.dtype)
