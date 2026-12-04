from __future__ import annotations

from types import SimpleNamespace

import torch

from solitire.config import NormalizationStats, load_config
from solitire.env.obs import (
    OBS_BLOCKS,
    OBS_DIM,
    ObservationBuilder,
    default_stats,
)
from solitire.env.phase import Mode, PhaseEvents
from solitire.plant.state import zeros_state


def _nav(
    n: int, *, p=None, v=None, q=None, w=None, p_diag=None, innovation=None, nis=None, wind=None
):
    """Duck-typed stand-in for ``nav.eskf.NavState`` (env never imports nav)."""
    def col(value, dim, default):
        if value is None:
            return torch.full((n, dim), default, dtype=torch.float64)
        return torch.as_tensor(value, dtype=torch.float64).reshape(n, dim)

    return SimpleNamespace(
        p=col(p, 3, 0.0),
        v=col(v, 3, 0.0),
        q=col(q, 4, 0.0) if q is not None else torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * n, dtype=torch.float64
        ),
        w=col(w, 3, 0.0),
        P_diag=col(p_diag, 15, 0.0),
        innovation=col(innovation, 6, 0.0),
        nis=torch.zeros(n, dtype=torch.float64) if nis is None else torch.as_tensor(
            nis, dtype=torch.float64
        ).reshape(n),
        wind=col(wind, 3, 0.0),
    )


def _truth(
    n: int, *, mode: int = 1, m: float = 20000.0, m_prop: float = 18000.0, t_phase: float = 0.0
):
    s = zeros_state(n, dtype=torch.float64)
    s.mode = torch.full((n,), mode, dtype=torch.int64)
    s.m = torch.full((n,), m, dtype=torch.float64)
    s.m_prop = torch.full((n,), m_prop, dtype=torch.float64)
    s.t_phase = torch.full((n,), t_phase, dtype=torch.float64)
    # Deliberately distinct from nav so we can prove state comes from nav.
    s.p = torch.full((n, 3), 999.0, dtype=torch.float64)
    s.v = torch.full((n, 3), -999.0, dtype=torch.float64)
    return s


def _events(n: int, **flags):
    return PhaseEvents(
        boostback_ignite=torch.full((n,), flags.get("boostback", False), dtype=torch.bool),
        entry_ignite=torch.full((n,), flags.get("entry", False), dtype=torch.bool),
        landing_ignite=torch.full((n,), flags.get("landing", False), dtype=torch.bool),
        deploy_legs=torch.full((n,), flags.get("deploy", False), dtype=torch.bool),
    )


def test_obs_dim_matches_config() -> None:
    assert OBS_DIM == sum(dim for _, dim in OBS_BLOCKS)
    assert load_config().env.obs.dim == OBS_DIM


def test_build_shape_and_finite() -> None:
    builder = ObservationBuilder(load_config())
    obs = builder.build(_truth(4), _nav(4), _events(4), prev_action=None)
    assert obs.obs.shape == (4, OBS_DIM)
    assert torch.isfinite(obs.obs).all()


def test_deterministic() -> None:
    builder = ObservationBuilder(load_config())
    args = (_truth(3), _nav(3), _events(3, landing=True), torch.zeros(3, 5, dtype=torch.float64))
    a = builder.build(*args)
    b = builder.build(*args)
    assert torch.equal(a.obs, b.obs)


def test_state_comes_from_nav_not_truth() -> None:
    builder = ObservationBuilder(load_config())
    nav = _nav(1, p=[100.0, 0.0, -5000.0], v=[0.0, 0.0, -10.0])
    truth_a = _truth(1)
    truth_b = _truth(1)
    truth_b.p = torch.full((1, 3), -12345.0, dtype=torch.float64)  # truth moves
    truth_b.v = torch.full((1, 3), 54321.0, dtype=torch.float64)
    a = builder.build(truth_a, nav, _events(1))
    b = builder.build(truth_b, nav, _events(1))
    assert torch.equal(a.obs, b.obs)


def test_altitude_block_is_negative_nav_z() -> None:
    builder = ObservationBuilder(load_config())
    nav = _nav(1, p=[0.0, 0.0, -4200.0])
    obs = builder.build(_truth(1), nav, _events(1))
    # altitude is the second-to-last-but-3 block; locate via the layout.
    start = sum(dim for _, dim in OBS_BLOCKS[: OBS_BLOCKS.index(("altitude", 1))])
    assert obs.obs[0, start].item() == torch.tensor(4200.0, dtype=torch.float64).item()


def test_mach_qdyn_use_air_relative_speed() -> None:
    # Ground speed is 100 m/s eastward; a 40 m/s eastward wind makes the
    # air-relative speed 60 m/s.  Mach and q_dyn must reflect 60, not 100.
    builder = ObservationBuilder(load_config())
    v = [100.0, 0.0, 0.0]

    def block(obs, name):
        idx = OBS_BLOCKS.index((name, dict(OBS_BLOCKS)[name]))
        start = sum(dim for _, dim in OBS_BLOCKS[:idx])
        return obs.obs[0, start]

    still = builder.build(_truth(1), _nav(1, v=v, wind=[0.0, 0.0, 0.0]), _events(1))
    windy = builder.build(_truth(1), _nav(1, v=v, wind=[40.0, 0.0, 0.0]), _events(1))

    mach_ratio = block(windy, "mach") / block(still, "mach")
    qdyn_ratio = block(windy, "dynamic_pressure") / block(still, "dynamic_pressure")
    assert torch.allclose(mach_ratio, torch.tensor(0.6, dtype=mach_ratio.dtype))
    assert torch.allclose(qdyn_ratio, torch.tensor(0.36, dtype=qdyn_ratio.dtype))


def test_mode_onehot_block() -> None:
    builder = ObservationBuilder(load_config())
    obs = builder.build(_truth(1, mode=int(Mode.ENTRY)), _nav(1), _events(1))
    idx = OBS_BLOCKS.index(("mode_onehot", 8))
    start = sum(dim for _, dim in OBS_BLOCKS[:idx])
    oh = obs.obs[0, start : start + 8]
    expected = torch.zeros(8, dtype=torch.float64)
    expected[int(Mode.ENTRY)] = 1.0
    assert torch.equal(oh, expected)


def test_event_flags_block() -> None:
    builder = ObservationBuilder(load_config())
    obs = builder.build(_truth(1), _nav(1), _events(1, entry=True, deploy=True))
    idx = OBS_BLOCKS.index(("event_flags", 4))
    start = sum(dim for _, dim in OBS_BLOCKS[:idx])
    flags = obs.obs[0, start : start + 4]
    assert flags.tolist() == [0.0, 1.0, 0.0, 1.0]


def test_normalization_applied() -> None:
    # mean 0 / std 1 (identity) vs a custom affine must differ, and a known
    # element must equal (raw - mean) / std.
    mean = [0.0] * OBS_DIM
    std = [1.0] * OBS_DIM
    mean[0] = 10.0  # position-x block, first element
    std[0] = 2.0
    builder = ObservationBuilder(load_config(), stats=NormalizationStats(mean=mean, std=std))
    nav = _nav(1, p=[100.0, 0.0, 0.0])
    obs = builder.build(_truth(1), nav, _events(1))
    assert obs.obs[0, 0].item() == (100.0 - 10.0) / 2.0


def test_bad_stats_fall_back_to_identity() -> None:
    # Wrong-length stats must not corrupt the output; builder still produces OBS_DIM.
    builder = ObservationBuilder(load_config(), stats=NormalizationStats(mean=[0.0], std=[1.0]))
    obs = builder.build(_truth(2), _nav(2), _events(2))
    assert obs.obs.shape == (2, OBS_DIM)
    assert torch.isfinite(obs.obs).all()


def test_default_stats_identity() -> None:
    stats = default_stats()
    assert len(stats.mean) == OBS_DIM
    assert stats.mean == [0.0] * OBS_DIM
    assert stats.std == [1.0] * OBS_DIM