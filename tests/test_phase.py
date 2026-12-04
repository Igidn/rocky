from __future__ import annotations

import torch

from solitire.config import EnvConfig, PhaseWindow, load_config
from solitire.env.phase import LEGAL_WINDOWS, Mode, PhaseMachine
from solitire.plant.state import zeros_state


def _machine() -> PhaseMachine:
    return PhaseMachine(load_config().env)


def _state(n: int = 1, *, mode: int = 0, t: float = 0.0, v=None, p=None):
    s = zeros_state(n, dtype=torch.float64)
    s.mode = torch.full((n,), mode, dtype=torch.int64)
    s.t = torch.full((n,), t, dtype=torch.float64)
    if v is not None:
        s.v = torch.as_tensor(v, dtype=torch.float64).reshape(n, 3)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=torch.float64).reshape(n, 3)
    return s

def test_liftoff_predicate_drives_prelaunch_to_ascent() -> None:
    m = _machine()
    # t < 0: still prelaunch.
    s = _state(mode=int(Mode.PRELAUNCH), t=-1.0)
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.PRELAUNCH)
    # t >= 0: liftoff predicate fires.
    s = _state(mode=int(Mode.PRELAUNCH), t=0.0)
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.ASCENT)


def test_ascent_holds_until_speed_predicate() -> None:
    # The shipped default has target=None (undecided MECO speed), so the
    # boundary never fires; test with an explicit target instead.
    m = PhaseMachine(
        EnvConfig(
            legal_windows=[
                PhaseWindow(mode=int(Mode.ASCENT), min_time_s=0.0, max_time_s=120.0,
                            predicate="speed_at_least", target=1400.0)
            ]
        )
    )
    # Below the target speed -> stay in ascent.
    s = _state(mode=int(Mode.ASCENT), v=[0.0, 0.0, -100.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.ASCENT)
    # At/above the target speed -> coast.
    s = _state(mode=int(Mode.ASCENT), v=[0.0, 0.0, -2000.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.COAST)


def test_undecided_target_never_fires() -> None:
    # Default config: ascent predicate has target=None -> no transition even at
    # very high speed (guards against training on a placeholder threshold).
    m = _machine()
    s = _state(mode=int(Mode.ASCENT), v=[0.0, 0.0, -9000.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.ASCENT)


def test_boostback_exit_on_downrange_reversal() -> None:
    m = _machine()
    # Still moving downrange (+x) -> stay in boostback.
    s = _state(mode=int(Mode.BOOSTBACK), v=[500.0, 0.0, 0.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.BOOSTBACK)
    # Downrange velocity reversed -> entry.
    s = _state(mode=int(Mode.BOOSTBACK), v=[-10.0, 0.0, 0.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.ENTRY)


def test_entry_exit_on_speed_at_most() -> None:
    m = PhaseMachine(
        EnvConfig(
            legal_windows=[
                PhaseWindow(mode=int(Mode.ENTRY), min_time_s=0.0, max_time_s=300.0,
                            predicate="speed_at_most", target=300.0)
            ]
        )
    )
    s = _state(mode=int(Mode.ENTRY), v=[0.0, 0.0, -1000.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.ENTRY)
    s = _state(mode=int(Mode.ENTRY), v=[0.0, 0.0, -100.0])
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.AERO_DESCENT)


def test_landing_burn_to_terminal_on_touchdown_signal() -> None:
    m = _machine()
    n = 2
    s = _state(n=n, mode=int(Mode.LANDING_BURN))
    touchdown = torch.tensor([False, True])
    m.step(s, dt=0.0, touchdown=touchdown)
    # Only the environment that reported touchdown transitions.
    assert s.mode.tolist() == [int(Mode.LANDING_BURN), int(Mode.TERMINAL)]
    # No touchdown signal -> nobody transitions.
    s = _state(n=n, mode=int(Mode.LANDING_BURN))
    m.step(s, dt=0.0, touchdown=None)
    assert s.mode.tolist() == [int(Mode.LANDING_BURN), int(Mode.LANDING_BURN)]

class _Cmd:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_learned_trigger_fires_inside_window() -> None:
    m = _machine()
    # COAST, t_phase within [0, 300] -> boostback ignition accepted.
    s = _state(mode=int(Mode.COAST))
    cmd = _Cmd(boostback_ignite=torch.tensor([True]))
    ev = m.step(s, cmd=cmd, dt=1.0)
    assert ev.boostback_ignite.item()
    assert s.mode.item() == int(Mode.BOOSTBACK)


def test_learned_trigger_suppressed_outside_window() -> None:
    m = _machine()
    # COAST window is [0, 300]; advance t_phase past it.
    s = _state(mode=int(Mode.COAST))
    s.t_phase = torch.full((1,), 400.0, dtype=torch.float64)
    cmd = _Cmd(boostback_ignite=torch.tensor([True]))
    ev = m.step(s, cmd=cmd, dt=0.0)
    assert not ev.boostback_ignite.item()
    assert s.mode.item() == int(Mode.COAST)


def test_transition_resets_phase_timer() -> None:
    m = PhaseMachine(
        EnvConfig(
            legal_windows=[
                PhaseWindow(mode=int(Mode.ASCENT), min_time_s=0.0, max_time_s=120.0,
                            predicate="speed_at_least", target=1400.0)
            ]
        )
    )
    s = _state(mode=int(Mode.ASCENT), v=[0.0, 0.0, -2000.0])
    s.t_phase = torch.full((1,), 42.0, dtype=torch.float64)
    m.step(s, dt=0.0)
    assert s.mode.item() == int(Mode.COAST)
    assert s.t_phase.item() == 0.0

def test_default_windows_carry_predicates() -> None:
    assert LEGAL_WINDOWS[int(Mode.ASCENT)].predicate == "speed_at_least"
    assert LEGAL_WINDOWS[int(Mode.ASCENT)].target is None  # undecided (§15.2 #2)
    assert LEGAL_WINDOWS[int(Mode.ENTRY)].predicate == "speed_at_most"
    assert LEGAL_WINDOWS[int(Mode.ENTRY)].target is None
    assert LEGAL_WINDOWS[int(Mode.LANDING_BURN)].predicate == "touchdown"
    # Learned-trigger-only modes have no schedule predicate.
    assert LEGAL_WINDOWS[int(Mode.COAST)].predicate is None
    assert LEGAL_WINDOWS[int(Mode.AERO_DESCENT)].predicate is None


def test_config_windows_override_defaults() -> None:
    cfg = EnvConfig(
        legal_windows=[
            PhaseWindow(mode=int(Mode.ASCENT), min_time_s=0.0, max_time_s=10.0,
                        predicate="altitude_at_most", target=5000.0)
        ]
    )
    m = PhaseMachine(cfg)
    assert m.legal_window(int(Mode.ASCENT)).predicate == "altitude_at_most"
    # Untouched modes keep the built-in defaults.
    assert m.legal_window(int(Mode.LANDING_BURN)).predicate == "touchdown"
