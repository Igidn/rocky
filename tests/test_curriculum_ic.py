from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch

from solitire.config import AppConfig, DispersionConfig, EnvConfig, VehicleConfig, load_config
from solitire.env.booster_env import ACTION_DIM, make_env
from solitire.env.dispersions import sample_dispersions
from solitire.env.phase import Mode
from solitire.env.types import InitialCondition
from solitire.plant.state import TruthState

DRY_MASS = 1800.0
PROPELLANT = 18_000.0
LENGTH = 18.0
N_ENVS = 4

_TRUTH_FIELDS = tuple(f.name for f in fields(TruthState))


def _vehicle() -> VehicleConfig:
    return VehicleConfig(
        dry_mass_kg=DRY_MASS,
        propellant_mass_kg=PROPELLANT,
        length_m=LENGTH,
        diameter_m=2.2,
    )


def _cfg(disp: DispersionConfig | None = None) -> AppConfig:
    return AppConfig(
        vehicle=_vehicle(),
        env=EnvConfig(dispersions=disp or DispersionConfig()),
    )


def _nominal() -> AppConfig:
    return _cfg(
        DispersionConfig(
            mass_fraction_pct=0.0,
            thrust_pct=0.0,
            isp_pct=0.0,
            aero_pct=0.0,
            wind_max_m_s=0.0,
            gimbal_misalignment_deg=0.0,
            initial_position_std_m=0.0,
            initial_velocity_std_m_s=0.0,
        )
    )


def _assert_truth_equal(a: TruthState, b: TruthState) -> None:
    for name in _TRUTH_FIELDS:
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def _action(n: int) -> torch.Tensor:
    action = torch.zeros(n, ACTION_DIM)
    action[:, 2] = -4.0
    action[:, 0] = 0.3
    return action


def test_default_init_none_matches_omitting_init() -> None:
    cfg = _cfg()
    without = sample_dispersions(8, key=42, cfg=cfg)
    explicit = sample_dispersions(8, key=42, cfg=cfg, init=None)

    _assert_truth_equal(without.truth, explicit.truth)
    assert set(without.params) == set(explicit.params)
    for name in without.params:
        assert torch.equal(without.params[name], explicit.params[name]), name
    assert without.seeds is not None and explicit.seeds is not None
    assert torch.equal(without.seeds, explicit.seeds)


def test_default_env_reset_is_unchanged() -> None:
    base = load_config()
    cfg = replace(base, env=replace(base.env, n_envs=N_ENVS))

    plain = make_env(cfg)
    explicit = make_env(cfg)
    plain_obs = plain.reset(7)
    explicit_obs = explicit.reset(7, init=None)

    _assert_truth_equal(plain.truth, explicit.truth)
    for name in plain._params:
        assert torch.equal(plain._params[name], explicit._params[name]), name
    assert plain._seeds is not None and explicit._seeds is not None
    assert torch.equal(plain._seeds, explicit._seeds)
    assert torch.equal(plain_obs.obs, explicit_obs.obs)


def test_default_reset_still_starts_on_the_pad() -> None:
    cfg = replace(load_config(), env=replace(load_config().env, n_envs=N_ENVS))
    env = make_env(cfg)
    env.reset(0)

    assert torch.equal(env.truth.mode, torch.full((N_ENVS,), int(Mode.PRELAUNCH)))
    assert torch.equal(env.truth.t_phase, torch.zeros(N_ENVS))
    assert torch.allclose(
        env.truth.p[:, 2], torch.full((N_ENVS,), -0.5 * cfg.vehicle.length_m)
    )
    assert torch.allclose(env.truth.v, torch.zeros(N_ENVS, 3))


def test_altitude_sets_ned_position() -> None:
    init = InitialCondition(altitude_m=5000.0)
    truth = sample_dispersions(4, key=0, cfg=_nominal(), init=init).truth

    assert torch.allclose(truth.p[:, 2], torch.full((4,), -5000.0))
    assert torch.allclose(truth.p[:, :2], torch.zeros(4, 2))


@pytest.mark.parametrize("gamma_deg", [-90.0, -30.0, 0.0, 45.0])
def test_speed_and_flight_path_set_velocity(gamma_deg: float) -> None:
    speed = 200.0
    init = InitialCondition(speed_m_s=speed, flight_path_deg=gamma_deg)
    episode = sample_dispersions(4, key=0, cfg=_nominal(), init=init)
    truth = episode.truth

    gamma = torch.tensor(gamma_deg * torch.pi / 180.0)
    expected = torch.stack(
        (
            torch.full((4,), speed) * torch.cos(gamma),
            torch.zeros(4),
            -torch.full((4,), speed) * torch.sin(gamma),
        ),
        dim=-1,
    )
    assert torch.allclose(truth.v, expected, atol=1e-5)
    assert torch.allclose(truth.v.norm(dim=-1), torch.full((4,), speed), atol=1e-5)
    assert torch.equal(episode.params["initial_velocity_m_s"], truth.v)


def test_negative_flight_path_descends_in_ned() -> None:
    truth = sample_dispersions(
        2, key=0, cfg=_nominal(), init=InitialCondition(speed_m_s=100.0, flight_path_deg=-90.0)
    ).truth
    # NED z points down, so a descending booster has positive vertical velocity.
    assert torch.allclose(truth.v[:, 2], torch.full((2,), 100.0), atol=1e-5)
    assert torch.allclose(truth.v[:, :2], torch.zeros(2, 2), atol=1e-5)


def test_speed_alone_defaults_to_vertical_descent() -> None:
    truth = sample_dispersions(
        3, key=0, cfg=_nominal(), init=InitialCondition(speed_m_s=80.0)
    ).truth
    assert torch.allclose(truth.v[:, 2], torch.full((3,), 80.0), atol=1e-5)
    assert torch.allclose(truth.v[:, :2], torch.zeros(3, 2), atol=1e-5)


@pytest.mark.parametrize("mode", [Mode.LANDING_BURN, Mode.ENTRY, Mode.AERO_DESCENT])
def test_mode_sets_phase_state(mode: Mode) -> None:
    truth = sample_dispersions(
        3, key=0, cfg=_nominal(), init=InitialCondition(mode=mode)
    ).truth
    assert torch.equal(truth.mode, torch.full((3,), int(mode)))
    assert torch.equal(truth.t_phase, torch.zeros(3))


def test_mode_only_leaves_position_velocity_and_tank_untouched() -> None:
    base = sample_dispersions(3, key=0, cfg=_nominal()).truth
    truth = sample_dispersions(
        3, key=0, cfg=_nominal(), init=InitialCondition(mode=Mode.LANDING_BURN)
    ).truth

    assert torch.equal(truth.p, base.p)
    assert torch.equal(truth.v, base.v)
    assert torch.equal(truth.m, base.m)
    assert torch.equal(truth.m_prop, base.m_prop)


def test_propellant_fraction_scales_tank_and_mass() -> None:
    episode = sample_dispersions(
        3,
        key=0,
        cfg=_nominal(),
        init=InitialCondition(propellant_fraction=0.25),
    )
    truth = episode.truth

    assert torch.allclose(truth.m_prop, torch.full((3,), 0.25 * PROPELLANT))
    assert torch.allclose(truth.m, torch.full((3,), DRY_MASS + 0.25 * PROPELLANT))
    # The tank is no longer full, so the booster is lighter than the pad start.
    pad = sample_dispersions(3, key=0, cfg=_nominal()).truth
    assert bool((truth.m < pad.m).all())


def test_full_propellant_fraction_matches_the_pad_mass() -> None:
    pad = sample_dispersions(3, key=0, cfg=_nominal()).truth
    full = sample_dispersions(
        3,
        key=0,
        cfg=_nominal(),
        init=InitialCondition(propellant_fraction=1.0),
    ).truth
    assert torch.allclose(full.m, pad.m)
    assert torch.allclose(full.m_prop, pad.m_prop)


def test_propellant_fraction_composes_with_mass_dispersion() -> None:
    cfg = _cfg(DispersionConfig(mass_fraction_pct=5.0))
    episode = sample_dispersions(
        8, key=0, cfg=cfg, init=InitialCondition(propellant_fraction=0.5)
    )
    scale = episode.params["mass_scale"]
    tank = 0.5 * PROPELLANT

    # Same convention as the nominal path: the load scales with the draw and is
    # capped at the tank, while total mass scales from the same draw.
    assert torch.allclose(episode.truth.m_prop, (tank * scale).clamp(max=PROPELLANT))
    assert torch.allclose(episode.truth.m, (DRY_MASS + tank) * scale)
    # The implied dry mass therefore stays consistent instead of drifting.
    assert torch.allclose(episode.truth.m - episode.truth.m_prop, DRY_MASS * scale)


def test_engines_is_accepted_without_changing_the_plant() -> None:
    # The propulsion model is a single aggregate engine, so engine count is
    # intent metadata only; it must not silently alter the truth state.
    base = sample_dispersions(3, key=0, cfg=_nominal()).truth
    with_engines = sample_dispersions(
        3, key=0, cfg=_nominal(), init=InitialCondition(engines=1)
    ).truth
    _assert_truth_equal(base, with_engines)


def test_batch_seeds_stay_independent_under_init() -> None:
    init = InitialCondition(altitude_m=2000.0, mode=Mode.LANDING_BURN)
    episode = sample_dispersions(32, key=0, cfg=_cfg(), init=init)

    assert episode.params["mass_scale"].unique().numel() == 32
    assert episode.params["wind_speed_m_s"].unique().numel() == 32
    # The curriculum condition itself is shared by every row.
    assert torch.allclose(episode.truth.p[:, 2], torch.full((32,), -2000.0))
    assert torch.equal(episode.truth.mode, torch.full((32,), int(Mode.LANDING_BURN)))

    other = sample_dispersions(32, key=1, cfg=_cfg(), init=init)
    assert not torch.equal(episode.params["mass_scale"], other.params["mass_scale"])
    assert torch.allclose(other.truth.p[:, 2], torch.full((32,), -2000.0))


def test_same_key_reproduces_the_same_init_draws() -> None:
    init = InitialCondition(
        altitude_m=5000.0,
        speed_m_s=150.0,
        flight_path_deg=-60.0,
        mode=Mode.LANDING_BURN,
        propellant_fraction=0.4,
    )
    a = sample_dispersions(8, key=11, cfg=_cfg(), init=init)
    b = sample_dispersions(8, key=11, cfg=_cfg(), init=init)

    _assert_truth_equal(a.truth, b.truth)
    for name in a.params:
        assert torch.equal(a.params[name], b.params[name]), name


def test_env_reset_with_init_applies_the_condition() -> None:
    cfg = replace(load_config(), env=replace(load_config().env, n_envs=N_ENVS))
    env = make_env(cfg)
    init = InitialCondition(
        altitude_m=2000.0,
        speed_m_s=50.0,
        flight_path_deg=-90.0,
        mode=Mode.LANDING_BURN,
        propellant_fraction=0.3,
    )
    obs = env.reset(0, init=init)

    assert obs.obs.shape == (N_ENVS, env.obs.dim)
    assert bool(torch.isfinite(obs.obs).all())
    assert torch.allclose(env.truth.p[:, 2], torch.full((N_ENVS,), -2000.0))
    assert torch.allclose(env.truth.v[:, 2], torch.full((N_ENVS,), 50.0), atol=1e-5)
    assert torch.equal(env.truth.mode, torch.full((N_ENVS,), int(Mode.LANDING_BURN)))
    assert torch.equal(env.truth.t_phase, torch.zeros(N_ENVS))

    result = env.step(_action(N_ENVS))
    assert bool(torch.isfinite(result.obs.obs).all())
    assert bool(torch.isfinite(result.reward).all())


def test_reset_indices_still_behaves_after_an_init_reset() -> None:
    cfg = replace(load_config(), env=replace(load_config().env, n_envs=N_ENVS))
    env = make_env(cfg)
    env.reset(0, init=InitialCondition(altitude_m=2000.0, mode=Mode.LANDING_BURN))
    for _ in range(2):
        env.step(_action(N_ENVS))

    before = {name: getattr(env.truth, name).clone() for name in _TRUTH_FIELDS}
    idx = torch.tensor([1, 3])
    keep = torch.tensor([True, False, True, False])

    obs = env.reset_indices(idx)

    assert obs.obs.shape == (N_ENVS, env.obs.dim)
    assert bool(torch.isfinite(obs.obs).all())
    for name in _TRUTH_FIELDS:
        assert torch.equal(getattr(env.truth, name)[keep], before[name][keep]), name
    # The selected rows restart on the pad, not at the curriculum condition.
    assert torch.equal(
        env.truth.mode[idx], torch.full((2,), int(Mode.PRELAUNCH))
    )
    result = env.step(_action(N_ENVS))
    assert bool(torch.isfinite(result.obs.obs).all())


@pytest.mark.parametrize(
    ("init", "error", "match"),
    [
        (InitialCondition(altitude_m=-1.0), ValueError, "altitude_m"),
        (InitialCondition(altitude_m=float("nan")), ValueError, "altitude_m"),
        (InitialCondition(speed_m_s=-1.0), ValueError, "speed_m_s"),
        (InitialCondition(speed_m_s=float("inf")), ValueError, "speed_m_s"),
        (InitialCondition(flight_path_deg=91.0), ValueError, "flight_path_deg"),
        (InitialCondition(flight_path_deg=-91.0), ValueError, "flight_path_deg"),
        (InitialCondition(propellant_fraction=-0.1), ValueError, "propellant_fraction"),
        (InitialCondition(propellant_fraction=1.1), ValueError, "propellant_fraction"),
        (InitialCondition(engines=0), ValueError, "engines"),
        (InitialCondition(engines=1.5), ValueError, "engines"),
        (InitialCondition(mode=len(Mode)), ValueError, "mode"),
        (InitialCondition(mode=1.5), ValueError, "mode"),
    ],
)
def test_invalid_initial_conditions_raise(
    init: InitialCondition, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        sample_dispersions(2, key=0, cfg=_nominal(), init=init)
