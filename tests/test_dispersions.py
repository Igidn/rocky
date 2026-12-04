from __future__ import annotations

import pytest
import torch

from solitire.config import AppConfig, DispersionConfig, EnvConfig, VehicleConfig
from solitire.env.dispersions import DispersionSampler, EpisodeInit, sample_dispersions
from solitire.env.phase import Mode
from solitire.env.types import EpisodeParams
from solitire.plant.vehicle import VehicleModel
from solitire.quat import rotate

DRY_MASS = 1800.0
PROPELLANT = 18_000.0
LENGTH = 18.0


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


def _nose_ned(q: torch.Tensor) -> torch.Tensor:
    body = torch.zeros((q.shape[0], 3), dtype=q.dtype)
    body[:, 0] = 1.0
    return rotate(q, body)


def test_nominal_initial_condition_is_on_the_pad() -> None:
    init = sample_dispersions(3, key=0, cfg=_nominal())
    truth = init.truth

    assert isinstance(init, EpisodeInit)
    assert init.n == 3
    assert torch.equal(truth.mode, torch.full((3,), int(Mode.PRELAUNCH)))
    assert torch.equal(truth.t, torch.zeros(3))
    assert torch.equal(truth.t_phase, torch.zeros(3))
    assert torch.equal(truth.throttle, torch.zeros(3))
    assert torch.equal(truth.legs, torch.zeros(3))
    # CG sits half a body length above the pad (NED z is down).
    assert torch.allclose(truth.p[:, 2], torch.full((3,), -0.5 * LENGTH))
    assert torch.allclose(truth.p[:, :2], torch.zeros(3, 2))
    assert torch.allclose(truth.v, torch.zeros(3, 3))


def test_nominal_attitude_is_upright() -> None:
    init = sample_dispersions(4, key=0, cfg=_nominal())
    # Body +X (nose) points along NED up (-Z) on the pad.
    expected = torch.tensor([0.0, 0.0, -1.0]).expand(4, 3)
    assert torch.allclose(_nose_ned(init.truth.q), expected, atol=1e-6)


def test_nominal_mass_is_full_tank() -> None:
    init = sample_dispersions(2, key=0, cfg=_nominal())
    assert torch.allclose(init.truth.m, torch.full((2,), DRY_MASS + PROPELLANT))
    assert torch.allclose(init.truth.m_prop, torch.full((2,), PROPELLANT))


def test_nominal_parameters_are_neutral() -> None:
    init = sample_dispersions(2, key=0, cfg=_nominal())
    params = init.params
    for name in ("mass_scale", "thrust_scale", "isp_scale", "aero_scale"):
        assert torch.allclose(params[name], torch.ones(2))
    for name in (
        "wind_speed_m_s",
        "gust_intensity",
        "gimbal_misalignment_deg",
    ):
        assert torch.allclose(params[name], torch.zeros(2))


def test_dispersion_bounds_follow_the_config() -> None:
    disp = DispersionConfig(
        mass_fraction_pct=5.0,
        thrust_pct=5.0,
        isp_pct=3.0,
        aero_pct=15.0,
        wind_max_m_s=20.0,
        gimbal_misalignment_deg=0.5,
    )
    init = sample_dispersions(64, key=123, cfg=_cfg(disp))
    p = init.params

    assert ((p["mass_scale"] >= 0.95) & (p["mass_scale"] <= 1.05)).all()
    assert ((p["thrust_scale"] >= 0.95) & (p["thrust_scale"] <= 1.05)).all()
    assert ((p["isp_scale"] >= 0.97) & (p["isp_scale"] <= 1.03)).all()
    assert ((p["aero_scale"] >= 0.85) & (p["aero_scale"] <= 1.15)).all()
    assert ((p["wind_speed_m_s"] >= 0.0) & (p["wind_speed_m_s"] < 20.0)).all()
    assert ((p["wind_direction_deg"] >= 0.0) & (p["wind_direction_deg"] < 360.0)).all()
    assert (p["gust_intensity"] >= 0.0).all()
    assert (p["gust_intensity"] <= 0.5 * p["wind_speed_m_s"]).all()
    assert ((p["gimbal_misalignment_deg"] >= -0.5) & (p["gimbal_misalignment_deg"] <= 0.5)).all()


def test_mass_scale_scales_total_mass_and_caps_propellant() -> None:
    init = sample_dispersions(16, key=7, cfg=_cfg(DispersionConfig(mass_fraction_pct=5.0)))
    nominal = DRY_MASS + PROPELLANT
    assert torch.allclose(init.truth.m, init.params["mass_scale"] * nominal)
    # The tank is capped: a positive mass draw adds dry mass, never overfill.
    assert (init.truth.m_prop <= PROPELLANT + 1e-6).all()
    assert (init.truth.m_prop >= 0.0).all()


def test_initial_position_and_velocity_are_absolute_in_params() -> None:
    init = sample_dispersions(5, key=3, cfg=_cfg())
    assert torch.equal(init.params["initial_position_m"], init.truth.p)
    assert torch.equal(init.params["initial_velocity_m_s"], init.truth.v)


def test_same_key_reproduces_the_same_draws() -> None:
    cfg = _cfg()
    a = sample_dispersions(8, key=42, cfg=cfg)
    b = sample_dispersions(8, key=42, cfg=cfg)

    assert torch.equal(a.truth.p, b.truth.p)
    assert torch.equal(a.truth.m, b.truth.m)
    assert torch.equal(a.truth.q, b.truth.q)
    for name in a.params:
        assert torch.equal(a.params[name], b.params[name])


def test_different_keys_differ() -> None:
    cfg = _cfg()
    a = sample_dispersions(8, key=1, cfg=cfg)
    b = sample_dispersions(8, key=2, cfg=cfg)
    assert not torch.equal(a.params["mass_scale"], b.params["mass_scale"])


def test_environments_in_a_batch_are_independent() -> None:
    init = sample_dispersions(32, key=0, cfg=_cfg())
    # A single scalar key must still give every environment its own draw.
    assert init.params["mass_scale"].unique().numel() == 32
    assert init.params["wind_speed_m_s"].unique().numel() == 32


def test_explicit_per_environment_seeds_are_used_verbatim() -> None:
    cfg = _cfg()
    seeds = torch.tensor([10, 20, 30])
    a = sample_dispersions(3, key=seeds, cfg=cfg)
    b = sample_dispersions(3, key=seeds, cfg=cfg)
    assert torch.equal(a.params["mass_scale"], b.params["mass_scale"])
    assert a.params["mass_scale"].unique().numel() == 3


def test_generator_key_is_reproducible() -> None:
    cfg = _cfg()
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    a = sample_dispersions(4, key=g1, cfg=cfg)
    b = sample_dispersions(4, key=g2, cfg=cfg)
    assert torch.equal(a.truth.p, b.truth.p)
    assert torch.equal(a.params["wind_speed_m_s"], b.params["wind_speed_m_s"])


def test_invalid_key_length_raises() -> None:
    with pytest.raises(ValueError, match="key must have"):
        sample_dispersions(3, key=torch.tensor([1, 2]), cfg=_cfg())


def test_empty_batch() -> None:
    init = sample_dispersions(0, key=0, cfg=_cfg())
    assert init.n == 0
    assert init.truth.p.shape == (0, 3)
    assert init.params["mass_scale"].shape == (0,)


def test_params_round_trip_through_episode_params() -> None:
    init = sample_dispersions(2, key=9, cfg=_cfg())
    row = {
        name: (tuple(value[0].tolist()) if value.ndim > 1 else float(value[0]))
        for name, value in init.params.items()
    }
    episode = EpisodeParams.from_dict(row)

    assert episode.mass_scale == pytest.approx(row["mass_scale"])
    assert episode.initial_position_m == pytest.approx(row["initial_position_m"])
    assert set(episode.as_dict()) == set(init.params)


def test_sampler_caches_the_last_init_and_accepts_overrides() -> None:
    sampler = DispersionSampler(_nominal())
    init = sampler.reset(3, key=0)
    assert sampler.last is init

    overridden = sampler.reset(2, key=0, cfg=_cfg(DispersionConfig(wind_max_m_s=10.0)))
    assert overridden.n == 2
    assert sampler.last is overridden


def test_vehicle_config_can_be_passed_directly() -> None:
    # A bare VehicleConfig has no dispersion section -> nominal draws.
    init = sample_dispersions(2, key=0, cfg=_vehicle())
    assert torch.allclose(init.truth.m, torch.full((2,), DRY_MASS + PROPELLANT))
    assert torch.allclose(init.truth.p[:, 2], torch.full((2,), -0.5 * LENGTH))


def test_supplied_vehicle_model_is_the_source_of_truth() -> None:
    small = VehicleConfig(
        dry_mass_kg=500.0, propellant_mass_kg=5_000.0, length_m=10.0, diameter_m=1.0
    )
    model = VehicleModel.from_config(small, dtype=torch.float64)
    init = sample_dispersions(2, key=0, cfg=_nominal(), vehicle=model)

    assert init.truth.p.dtype == torch.float64
    assert torch.allclose(init.truth.p[:, 2], torch.full((2,), -5.0, dtype=torch.float64))
    assert torch.allclose(init.truth.m_prop, torch.full((2,), 5_000.0, dtype=torch.float64))
    assert torch.allclose(init.truth.m, torch.full((2,), 5_500.0, dtype=torch.float64))


def test_missing_vehicle_mass_properties_raise() -> None:
    with pytest.raises(ValueError, match="no vehicle mass properties"):
        sample_dispersions(2, key=0, cfg=EnvConfig())


def test_key_none_uses_the_env_seed() -> None:
    cfg = AppConfig(vehicle=_vehicle(), env=EnvConfig(seed=17))
    a = sample_dispersions(4, key=None, cfg=cfg)
    b = sample_dispersions(4, key=17, cfg=cfg)
    assert torch.equal(a.params["mass_scale"], b.params["mass_scale"])


def test_length_one_tensor_key_matches_scalar_key() -> None:
    cfg = _cfg()
    a = sample_dispersions(4, key=torch.tensor([5]), cfg=cfg)
    b = sample_dispersions(4, key=5, cfg=cfg)
    assert torch.equal(a.params["mass_scale"], b.params["mass_scale"])


def test_global_rng_is_untouched() -> None:
    cfg = _cfg()
    before = torch.random.get_rng_state()
    sample_dispersions(8, key=3, cfg=cfg)
    assert torch.equal(torch.random.get_rng_state(), before)


def test_position_and_velocity_offsets_use_the_configured_std() -> None:
    cfg = _cfg(DispersionConfig(initial_position_std_m=2.0, initial_velocity_std_m_s=1.0))
    init = sample_dispersions(16, key=0, cfg=cfg)
    assert (init.truth.p[:, 2] + 0.5 * LENGTH).abs().max() > 0.0
    assert (init.truth.p[:, :2].abs().max()) > 0.0
    assert init.truth.v.abs().max() > 0.0
    assert torch.equal(init.params["initial_position_m"], init.truth.p)


def test_episode_init_index_and_to() -> None:
    init = sample_dispersions(4, key=0, cfg=_cfg())
    sub = init.index(torch.tensor([2]))
    assert sub.n == 1
    assert torch.equal(sub.params["mass_scale"], init.params["mass_scale"][2:3])
    assert init.to("cpu").n == 4


def test_invalid_dispersion_ranges_raise() -> None:
    with pytest.raises(ValueError, match="mass_fraction_pct"):
        sample_dispersions(2, key=0, cfg=_cfg(DispersionConfig(mass_fraction_pct=-1.0)))
    with pytest.raises(ValueError, match="aero_pct"):
        sample_dispersions(2, key=0, cfg=_cfg(DispersionConfig(aero_pct=101.0)))


def test_non_integer_batch_size_raises() -> None:
    with pytest.raises(TypeError, match="n must be an int"):
        sample_dispersions(2.0, cfg=_cfg())  # type: ignore[arg-type]


def test_negative_batch_size_raises() -> None:
    with pytest.raises(ValueError, match="n must be >= 0"):
        sample_dispersions(-1, cfg=_cfg())
