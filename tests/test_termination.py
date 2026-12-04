from __future__ import annotations

import math

import torch

from solitire.config import (
    AppConfig,
    ContactConfig,
    EnvConfig,
    PhaseWindow,
    TerminationConfig,
    VehicleConfig,
)
from solitire.env.phase import Mode
from solitire.env.termination import TerminationChecker, TerminationFlags
from solitire.plant.state import zeros_state
from solitire.quat import from_euler

UPRIGHT = math.pi / 2  # pitch that points body +X at NED up ([0, 0, -1])


def _vec3(value, n: int) -> torch.Tensor:
    """A ``(n, 3)`` tensor, broadcasting a single 3-vector across the batch."""
    t = torch.as_tensor(value, dtype=torch.float64).reshape(-1)
    if t.numel() == 3 and n != 1:
        t = t.repeat(n)
    return t.reshape(n, 3)


def _state(
    n: int = 1,
    *,
    mode: int = int(Mode.ASCENT),
    t: float = 10.0,
    t_phase: float = 10.0,
    p=None,
    v=None,
    pitch: float = UPRIGHT,
    mass: float = 20_000.0,
    prop: float = 10_000.0,
):
    s = zeros_state(n, dtype=torch.float64)
    s.mode = torch.full((n,), mode, dtype=torch.int64)
    s.t = torch.full((n,), t, dtype=torch.float64)
    s.t_phase = torch.full((n,), t_phase, dtype=torch.float64)
    s.m = torch.full((n,), mass, dtype=torch.float64)
    s.m_prop = torch.full((n,), prop, dtype=torch.float64)
    if p is not None:
        s.p = _vec3(p, n)
    if v is not None:
        s.v = _vec3(v, n)
    pitch_t = torch.full((n,), pitch, dtype=torch.float64)
    zero = torch.zeros(n, dtype=torch.float64)
    s.q = from_euler(zero, pitch_t, zero)
    return s


def _checker() -> TerminationChecker:
    return TerminationChecker(TerminationConfig())


# -- nominal ---------------------------------------------------------------


def test_nominal_flight_has_no_flags() -> None:
    s = _state(p=[0.0, 0.0, -10_000.0], v=[100.0, 0.0, -200.0])
    flags = _checker().flags(s)
    assert not flags.terminated.any()
    assert not flags.truncated.any()


# -- termination -----------------------------------------------------------


def test_terminal_mode_is_touchdown() -> None:
    s = _state(mode=int(Mode.TERMINAL), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0])
    flags = _checker().flags(s)
    assert flags.touchdown.item()
    assert not flags.crash.item()
    assert flags.terminated.item()
    assert not flags.truncated.item()


def test_hard_vertical_impact_crashes() -> None:
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 50.0])
    flags = _checker().flags(s)
    assert flags.crash.item()
    assert not flags.touchdown.item()
    assert flags.terminated.item()


def test_hard_horizontal_impact_crashes() -> None:
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, 0.0], v=[10.0, 0.0, 0.0])
    assert _checker().flags(s).crash.item()


def test_soft_ground_contact_is_not_premature_crash() -> None:
    # Soft, upright contact: let the contact model settle the legs and the phase
    # machine decide the stable touchdown instead of killing the episode here.
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, 0.0], v=[0.1, 0.0, 0.2])
    flags = _checker().flags(s)
    assert not flags.crash.item()
    assert not flags.terminated.item()


def test_tip_over_crashes_even_on_terminal() -> None:
    # 20 deg from vertical > max_tilt_deg (15): a tip-over is a crash, not a
    # successful touchdown.
    s = _state(
        mode=int(Mode.TERMINAL),
        p=[0.0, 0.0, 0.0],
        v=[0.0, 0.0, 0.0],
        pitch=UPRIGHT - math.radians(20.0),
    )
    flags = _checker().flags(s)
    assert flags.crash.item()
    assert not flags.touchdown.item()
    assert flags.terminated.item()


def test_tilt_is_not_a_crash_away_from_the_ground() -> None:
    # Boostback / flip can point the nose anywhere; only ground contact matters.
    s = _state(mode=int(Mode.BOOSTBACK), pitch=0.0, p=[0.0, 0.0, -20_000.0])
    assert not _checker().flags(s).crash.item()


def test_fuel_exhaustion_terminates() -> None:
    s = _state(prop=0.0)
    flags = _checker().flags(s)
    assert flags.fuel_exhausted.item()
    assert flags.terminated.item()


def test_fuel_fraction_threshold() -> None:
    cfg = TerminationConfig(min_propellant_fraction=0.1)
    s = _state(mass=100.0, prop=5.0)  # 5% <= 10%
    assert TerminationChecker(cfg).flags(s).fuel_exhausted.item()
    s = _state(mass=100.0, prop=20.0)  # 20% > 10%
    assert not TerminationChecker(cfg).flags(s).fuel_exhausted.item()


def test_zero_mass_placeholder_is_not_fuel_exhaustion() -> None:
    s = _state(mass=0.0, prop=0.0)
    assert not _checker().flags(s).fuel_exhausted.item()


def test_zeroed_placeholder_state_is_not_a_crash() -> None:
    # zeros_state() sits at the pad with identity attitude (nose horizontal, so
    # a 90 deg tilt reading); PRELAUNCH must never be classified as a crash.
    s = zeros_state(1, dtype=torch.float64)
    assert not _checker().flags(s).crash.item()


def test_prelaunch_never_crashes() -> None:
    s = _state(mode=int(Mode.PRELAUNCH), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0], pitch=0.0)
    assert not _checker().flags(s).crash.item()


def test_hard_impact_detected_with_cg_above_the_pad() -> None:
    # The CG of an upright, leg-supported booster sits ~half a body length above
    # the pad; the lowest-point test must still see the ground.
    cfg = AppConfig(
        vehicle=VehicleConfig(length_m=18.0, diameter_m=2.2),
        env=EnvConfig(contact=ContactConfig(leg_drop_m=0.5)),
    )
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, -9.0], v=[0.0, 0.0, 20.0])
    flags = TerminationChecker(cfg).flags(s)
    assert flags.crash.item()
    assert flags.terminated.item()


def test_tip_over_detected_with_cg_above_the_pad() -> None:
    # Lying on the pad (CG still above it) without a stable touchdown is a crash,
    # not something that waits for TERMINAL.
    cfg = AppConfig(
        vehicle=VehicleConfig(length_m=18.0, diameter_m=2.2),
        env=EnvConfig(contact=ContactConfig(leg_drop_m=0.5, leg_span_m=1.5)),
    )
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, -1.0], v=[0.0, 0.0, 0.0], pitch=0.0)
    assert TerminationChecker(cfg).flags(s).crash.item()


def test_hard_bounce_is_a_crash() -> None:
    # Upward velocity at the ground is a hard impact too (e.g. a bounce).
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, -30.0])
    assert _checker().flags(s).crash.item()


def test_fast_liftoff_is_not_a_crash() -> None:
    # ASCENT right off the pad is legitimately fast and upward.
    s = _state(mode=int(Mode.ASCENT), p=[0.0, 0.0, -1.0], v=[0.0, 0.0, -30.0])
    assert not _checker().flags(s).crash.item()


def test_pitched_ascent_near_pad_is_not_a_crash() -> None:
    # An early pitch program is not a tip-over: attitude limits apply to descent.
    cfg = AppConfig(vehicle=VehicleConfig(length_m=18.0, diameter_m=2.2))
    s = _state(
        mode=int(Mode.ASCENT),
        p=[0.0, 0.0, -5.0],
        v=[0.0, 0.0, -50.0],
        pitch=UPRIGHT - math.radians(20.0),
    )
    assert not TerminationChecker(cfg).flags(s).crash.item()


def test_inverted_near_ground_crashes() -> None:
    # Nose below the horizon (120 deg from vertical): the airframe still extends
    # below the CG, so the clearance must not go negative.
    cfg = AppConfig(vehicle=VehicleConfig(length_m=18.0, diameter_m=2.2))
    s = _state(
        mode=int(Mode.LANDING_BURN),
        p=[0.0, 0.0, -3.0],
        v=[0.0, 0.0, 0.0],
        pitch=UPRIGHT - math.radians(120.0),
    )
    assert TerminationChecker(cfg).flags(s).crash.item()


def test_env_config_fallback_uses_leg_offsets_only() -> None:
    # Without cfg.vehicle the clearance reduces to the leg geometry; deployed
    # legs still put a horizontal airframe on the ground.
    cfg = EnvConfig(contact=ContactConfig(leg_drop_m=0.5, leg_span_m=1.5))
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, -1.0], v=[0.0, 0.0, 0.0], pitch=0.0)
    s.legs = torch.ones(1, dtype=torch.float64)
    assert TerminationChecker(cfg).flags(s).crash.item()


def test_max_episode_time_terminates() -> None:
    s = _state(t=600.0, mode=int(Mode.AERO_DESCENT), t_phase=10.0)
    flags = _checker().flags(s)
    assert flags.max_time.item()
    assert flags.terminated.item()


# -- truncation ------------------------------------------------------------


def test_past_legal_window_truncates() -> None:
    # ASCENT window is [0, 120] s in the shipped config.
    s = _state(mode=int(Mode.ASCENT), t_phase=121.0)
    flags = _checker().flags(s)
    assert flags.out_of_window.item()
    assert flags.truncated.item()
    assert not flags.terminated.item()


def test_inside_legal_window_does_not_truncate() -> None:
    s = _state(mode=int(Mode.ASCENT), t_phase=120.0)
    assert not _checker().flags(s).out_of_window.item()


def test_prelaunch_and_terminal_windows_are_not_violations() -> None:
    pre = _state(mode=int(Mode.PRELAUNCH), t=-1.0, t_phase=50.0)
    assert not _checker().flags(pre).out_of_window.item()
    term = _state(mode=int(Mode.TERMINAL), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0])
    assert not _checker().flags(term).out_of_window.item()


def test_window_override_from_env_config() -> None:
    cfg = EnvConfig(
        legal_windows=[
            PhaseWindow(mode=int(Mode.ASCENT), min_time_s=0.0, max_time_s=10.0)
        ]
    )
    s = _state(mode=int(Mode.ASCENT), t_phase=11.0)
    assert TerminationChecker(cfg).flags(s).out_of_window.item()


def test_altitude_envelope_truncates() -> None:
    s = _state(p=[0.0, 0.0, -250_000.0])  # 250 km > 200 km bound
    flags = _checker().flags(s)
    assert flags.out_of_bounds.item()
    assert flags.truncated.item()


def test_terminated_dominates_truncation() -> None:
    s = _state(t=600.0, t_phase=999.0)  # time limit AND past the window
    flags = _checker().flags(s)
    assert flags.terminated.item()
    assert not flags.truncated.item()


def test_out_of_bounds_suppressed_when_terminated() -> None:
    s = _state(t=600.0, p=[0.0, 0.0, -250_000.0], mode=int(Mode.AERO_DESCENT), t_phase=10.0)
    flags = _checker().flags(s)
    assert flags.out_of_bounds.item()
    assert flags.terminated.item()
    assert not flags.truncated.item()


def test_env_episode_limit_is_respected() -> None:
    # EnvConfig carries its own episode limit; the tighter of it and the
    # termination section's limit wins.
    cfg = AppConfig(env=EnvConfig(max_episode_time_s=100.0))
    s = _state(t=150.0, mode=int(Mode.AERO_DESCENT), t_phase=10.0)
    assert TerminationChecker(cfg).flags(s).max_time.item()


# -- batching / interface --------------------------------------------------


def test_batched_environments_are_independent() -> None:
    s = _state(n=3, mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0])
    s.v[2] = torch.tensor([0.0, 0.0, 50.0])  # only env 2 is a hard impact
    flags = _checker().flags(s)
    assert flags.crash.tolist() == [False, False, True]
    assert flags.terminated.tolist() == [False, False, True]


def test_check_matches_flags() -> None:
    s = _state(mode=int(Mode.TERMINAL), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0])
    checker = _checker()
    terminated, truncated = checker.check(s)
    flags = checker.flags(s)
    assert torch.equal(terminated, flags.terminated)
    assert torch.equal(truncated, flags.truncated)


def test_per_call_config_overrides_default() -> None:
    s = _state(t=10.0)
    checker = TerminationChecker(TerminationConfig(max_episode_time_s=600.0))
    assert not checker.flags(s).max_time.item()
    assert checker.flags(s, cfg=TerminationConfig(max_episode_time_s=5.0)).max_time.item()


def test_ground_plane_comes_from_contact_config() -> None:
    cfg = EnvConfig(contact=ContactConfig(ground_altitude_m=100.0))
    # NED z = 100 -> altitude = ground - z = 0: on the pad, hard impact.
    s = _state(mode=int(Mode.LANDING_BURN), p=[0.0, 0.0, 100.0], v=[0.0, 0.0, 20.0])
    assert TerminationChecker(cfg).flags(s).crash.item()


def test_flags_index_and_to() -> None:
    s = _state(n=2, mode=int(Mode.TERMINAL), p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0])
    flags = _checker().flags(s)
    sub = flags.index(torch.tensor([1]))
    assert isinstance(sub, TerminationFlags)
    assert sub.n == 1
    assert sub.touchdown.item()
    assert flags.to("cpu").n == 2
    assert set(flags.as_dict()) >= {"terminated", "truncated", "touchdown", "crash"}
