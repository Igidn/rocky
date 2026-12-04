from __future__ import annotations

from types import SimpleNamespace

import pytest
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
        t = torch.as_tensor(value, dtype=torch.float64)
        if t.ndim == 1 and t.numel() == dim:
            return t.reshape(1, dim).expand(n, dim)
        return t.reshape(n, dim)

    return SimpleNamespace(
        p=col(p, 3, 0.0),
        v=col(v, 3, 0.0),
        q=col(q, 4, 0.0) if q is not None else torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * n, dtype=torch.float64
        ),
        w=col(w, 3, 0.0),
        # Keep the covariance's natural shape so tests can exercise
        # (15,), (1, 15), (N, 225) and (N, 15, 15) inputs.
        P_diag=(
            torch.zeros(n, 15, dtype=torch.float64)
            if p_diag is None
            else torch.as_tensor(p_diag, dtype=torch.float64)
        ),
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


def _nav_index(nav, idx):
    """Select a sub-batch from the duck-typed nav namespace."""
    return SimpleNamespace(**{key: value[idx] for key, value in vars(nav).items()})


def _block(obs, name: str):
    """Slice one named block out of a built observation."""
    dims = dict(OBS_BLOCKS)
    idx = OBS_BLOCKS.index((name, dims[name]))
    start = sum(dim for _, dim in OBS_BLOCKS[:idx])
    return obs.obs[:, start : start + dims[name]]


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


def test_obs_layout_is_61_and_ordered() -> None:
    # The shipped config pins the width; names must follow SPEC §7.1 order.
    assert OBS_DIM == 61
    assert [name for name, _ in OBS_BLOCKS] == [
        "position_est",
        "velocity_est",
        "quaternion_est",
        "rates_est",
        "mass_fraction",
        "propellant_fraction",
        "covariance_diag_sqrt",
        "innovation",
        "nis",
        "prev_action",
        "mode_onehot",
        "phase_timer",
        "event_flags",
        "altitude",
        "mach",
        "dynamic_pressure",
        "wind_est",
    ]


def test_normalization_round_trip_all_blocks() -> None:
    # Frozen stats are a pure per-element affine map: undoing it must recover
    # the identity-normalized vector exactly, for every block.
    mean = [0.1 * i for i in range(OBS_DIM)]
    std = [1.0 + 0.01 * i for i in range(OBS_DIM)]
    truth = _truth(2, mode=int(Mode.ENTRY), t_phase=3.5)
    nav = _nav(
        2,
        p=[[1.0, -2.0, -300.0], [4.0, 5.0, -600.0]],
        v=[3.0, 4.0, -5.0],
        q=[[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]],
        w=[0.1, 0.2, 0.3],
        p_diag=[0.5] * 15,
        innovation=[0.2] * 6,
        nis=[1.5, 2.5],
        wind=[1.0, 2.0, 3.0],
    )
    events = _events(2, boostback=True, deploy=True)
    raw = ObservationBuilder(load_config()).build(truth, nav, events, prev_action=[1.0] * 5).obs
    stats = NormalizationStats(mean=mean, std=std)
    norm = ObservationBuilder(load_config(), stats=stats).build(
        truth, nav, events, prev_action=[1.0] * 5
    ).obs
    m = torch.tensor(mean, dtype=norm.dtype)
    s = torch.tensor(std, dtype=norm.dtype)
    assert torch.allclose(norm * s + m, raw, rtol=1e-5, atol=1e-3)


def test_zero_std_stats_fall_back_to_identity() -> None:
    mean = [0.0] * OBS_DIM
    std = [1.0] * OBS_DIM
    std[7] = 0.0  # a zero std would divide by zero
    nav = _nav(1, v=[1.0, 2.0, 3.0], p_diag=[1.0] * 15)
    fallback = ObservationBuilder(load_config(), stats=NormalizationStats(mean=mean, std=std))
    identity = ObservationBuilder(load_config())
    a = fallback.build(_truth(1), nav, _events(1)).obs
    b = identity.build(_truth(1), nav, _events(1)).obs
    assert torch.equal(a, b)
    assert torch.isfinite(a).all()


def test_mode_onehot_sums_to_one_for_every_mode() -> None:
    builder = ObservationBuilder(load_config())
    for mode in range(len(Mode)):
        oh = _block(builder.build(_truth(1, mode=mode), _nav(1), _events(1)), "mode_onehot")
        assert oh.shape == (1, len(Mode))
        assert oh.sum().item() == 1.0
        assert oh[0, mode].item() == 1.0


def test_mode_onehot_clamps_out_of_range() -> None:
    builder = ObservationBuilder(load_config())
    low = _block(builder.build(_truth(1, mode=-3), _nav(1), _events(1)), "mode_onehot")
    high = _block(builder.build(_truth(1, mode=99), _nav(1), _events(1)), "mode_onehot")
    assert low[0, 0].item() == 1.0
    assert high[0, len(Mode) - 1].item() == 1.0


def test_event_flags_mapping_and_missing_events() -> None:
    builder = ObservationBuilder(load_config())
    all_on = _block(
        builder.build(
            _truth(1), _nav(1), _events(1, boostback=True, entry=True, landing=True, deploy=True)
        ),
        "event_flags",
    )
    assert all_on.tolist() == [[1.0, 1.0, 1.0, 1.0]]
    none = _block(builder.build(_truth(1), _nav(1), None), "event_flags")
    assert none.tolist() == [[0.0, 0.0, 0.0, 0.0]]


def test_phase_timer_comes_from_truth() -> None:
    builder = ObservationBuilder(load_config())
    obs = builder.build(_truth(1, t_phase=12.5), _nav(1), _events(1))
    assert _block(obs, "phase_timer")[0, 0].item() == 12.5


def test_finite_at_zero_airspeed_and_zero_covariance() -> None:
    builder = ObservationBuilder(load_config())
    # Zero velocity + zero wind -> zero airspeed; zero covariance -> zero
    # sqrt(diag(P)).  Both must stay finite through Mach / q_dyn and log1p.
    nav = _nav(2, v=[0.0, 0.0, 0.0], wind=[0.0, 0.0, 0.0], p_diag=[0.0] * 15)
    obs = builder.build(_truth(2), nav, _events(2))
    assert torch.isfinite(obs.obs).all()
    assert _block(obs, "mach").abs().max().item() == 0.0
    assert _block(obs, "covariance_diag_sqrt").abs().max().item() == 0.0


def test_batch_independence() -> None:
    builder = ObservationBuilder(load_config())
    nav = _nav(
        3,
        p=[[1.0, 2.0, -3.0], [4.0, 5.0, -6.0], [7.0, 8.0, -9.0]],
        v=[[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
        p_diag=(torch.arange(45.0, dtype=torch.float64) * 0.1).reshape(3, 15),
        nis=[1.0, 2.0, 3.0],
    )
    truth = _truth(3, mode=int(Mode.LANDING_BURN), t_phase=1.5)
    full = builder.build(truth, nav, _events(3, landing=True)).obs
    for i in range(3):
        sub = builder.build(truth.index([i]), _nav_index(nav, [i]), _events(1, landing=True)).obs
        assert torch.allclose(full[i : i + 1], sub)


def test_single_covariance_diagonal_broadcasts() -> None:
    builder = ObservationBuilder(load_config())
    diag = torch.arange(1.0, 16.0, dtype=torch.float64)
    obs = builder.build(_truth(3), _nav(3, p_diag=diag), _events(3))
    expected = torch.log1p(torch.sqrt(diag))
    for row in _block(obs, "covariance_diag_sqrt"):
        assert torch.allclose(row, expected)


def test_full_and_flattened_covariance_use_diagonal() -> None:
    builder = ObservationBuilder(load_config())
    diag = torch.arange(1.0, 16.0, dtype=torch.float64)
    matrix = torch.diag_embed(diag).expand(2, 15, 15).clone()
    matrix += 999.0 * (1.0 - torch.eye(15, dtype=torch.float64))  # off-diagonals ignored
    expected = torch.log1p(torch.sqrt(diag)).expand(2, 15)

    from_matrix = _block(
        builder.build(_truth(2), _nav(2, p_diag=matrix), _events(2)), "covariance_diag_sqrt"
    )
    from_flat = _block(
        builder.build(_truth(2), _nav(2, p_diag=matrix.reshape(2, 225)), _events(2)),
        "covariance_diag_sqrt",
    )
    assert torch.allclose(from_matrix, expected)
    assert torch.allclose(from_flat, expected)


def test_prev_action_default_broadcast_and_batched() -> None:
    builder = ObservationBuilder(load_config())
    default = _block(builder.build(_truth(2), _nav(2), _events(2)), "prev_action")
    assert default.tolist() == [[0.0] * 5, [0.0] * 5]

    row = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64)
    broadcast = _block(
        builder.build(_truth(2), _nav(2), _events(2), prev_action=row), "prev_action"
    )
    assert broadcast.tolist() == [row.tolist(), row.tolist()]

    batched = _block(
        builder.build(_truth(2), _nav(2), _events(2), prev_action=torch.stack((row, -row))),
        "prev_action",
    )
    assert batched.tolist() == [row.tolist(), (-row).tolist()]


def test_single_wind_vector_broadcasts_over_batch() -> None:
    builder = ObservationBuilder(load_config())
    nav = _nav(3)
    nav.wind = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)  # unbatched (3,)
    wind = _block(builder.build(_truth(3), nav, _events(3)), "wind_est")
    assert wind.tolist() == [[1.0, 2.0, 3.0]] * 3


def test_batch_mismatch_raises() -> None:
    builder = ObservationBuilder(load_config())
    with pytest.raises(ValueError, match="expected batch 3, got 2"):
        builder.build(_truth(3), _nav(2), _events(3))
    with pytest.raises(ValueError, match="expected batch 3, got 2"):
        builder.build(_truth(3), _nav(3, p_diag=torch.zeros(2, 15)), _events(3))