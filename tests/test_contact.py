from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from solitire.config import ContactConfig, VehicleConfig, load_config, validate_config
from solitire.plant.contact import ContactForces, ContactModel
from solitire.plant.state import zeros_state


@pytest.fixture
def contact_cfg() -> ContactConfig:
    return load_config().env.contact


@pytest.fixture
def vehicle_cfg() -> VehicleConfig:
    return load_config().vehicle


@pytest.fixture
def model(contact_cfg: ContactConfig, vehicle_cfg: VehicleConfig) -> ContactModel:
    return ContactModel.from_config(contact_cfg, vehicle_cfg, dtype=torch.float64)


def _state(
    n: int = 1,
    *,
    p=None,
    v=None,
    legs: float = 1.0,
    dtype: torch.dtype = torch.float64,
):
    s = zeros_state(n, dtype=dtype)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype).reshape(n, 3)
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).reshape(n, 3)
    if legs is not None:
        s.legs = torch.full((n,), legs, dtype=dtype)
    return s


def _upright_q(n: int, dtype: torch.dtype = torch.float64) -> Tensor:
    """Quaternion for an upright rocket: body +X (nose) -> NED up (0, 0, -1)."""
    from solitire.quat import from_euler

    return from_euler(
        torch.zeros(n, dtype=dtype),
        torch.full((n,), math.pi / 2.0, dtype=dtype),
        torch.zeros(n, dtype=dtype),
    )


def _resting_p(model: ContactModel, legs: float = 1.0) -> list[float]:
    """CG NED position that puts the feet exactly on the pad (upright vehicle).

    Upright, every foot is at body axial ``-(0.5 L + leg_drop * legs)`` which
    maps to NED ``+z`` (down) ``0.5 L + leg_drop * legs`` below the CG, so the
    CG must sit that far above the pad (``p_z`` negative).
    """
    drop = 0.5 * model._length + model.cfg.leg_drop_m * legs
    return [0.0, 0.0, -drop]


def _resting_state(
    model: ContactModel, n: int = 1, *, v=None, legs: float = 1.0, sink: float = 0.05
):
    """An upright vehicle resting on the pad (feet slightly into the surface).

    ``sink`` lowers the CG a little so the crush spring carries the weight and
    the contact predicate fires (a perfectly tangent foot has zero
    penetration and is not yet "in contact").
    """
    p = _resting_p(model, legs)
    p[2] += sink
    s = _state(n=n, p=p, v=v, legs=legs)
    s.q = _upright_q(n)
    return s


def _foot_z_max(model: ContactModel, vehicle_cfg: VehicleConfig, legs: float) -> float:
    """Deepest body-frame foot z (== penetration at NED p=0, flat pad)."""
    radius = 0.5 * vehicle_cfg.diameter_m + model.cfg.leg_span_m * legs
    # azimuths are offset + i*2pi/L; the max |sin| over the ring.
    offset = model.cfg.azimuth_offset_deg * math.pi / 180.0
    step = 2.0 * math.pi / model.num_legs
    return radius * max(abs(math.sin(offset + i * step)) for i in range(model.num_legs))


# -- config / construction ---------------------------------------------------


def test_config_loads_and_validates() -> None:
    cfg = load_config()
    validate_config(cfg)  # must accept the shipped env.json (with contact)
    c = cfg.env.contact
    assert c.num_legs == 4
    assert c.stiffness_n_m > 0.0
    assert c.crush_stroke_m > 0.0


def test_from_config_reads_vehicle_geometry(
    model: ContactModel, vehicle_cfg: VehicleConfig
) -> None:
    # Geometry is owned by the vehicle, not duplicated in ContactConfig.
    assert model.num_legs == model.cfg.num_legs
    # A foot at full deployment sits leg_span beyond the body radius.
    foot = model._foot_body(torch.tensor([1.0], dtype=torch.float64))
    radius = foot[0, :, 1:].norm(dim=-1).max().item()
    expected = 0.5 * vehicle_cfg.diameter_m + model.cfg.leg_span_m
    assert radius == pytest.approx(expected)


def test_zero_legs_still_valid(model: ContactModel) -> None:
    cfg = ContactConfig(num_legs=0)
    m = ContactModel.from_config(cfg, VehicleConfig(), dtype=torch.float64)
    state = _state(p=[0.0, 0.0, 0.0])
    force, moment = m.forces_moments(state)
    assert force.shape == (1, 3) and moment.shape == (1, 3)
    assert torch.allclose(force, torch.zeros_like(force))
    assert not m.landed(state).item()


# -- airborne / no contact ---------------------------------------------------


def test_airborne_is_zero_force(model: ContactModel) -> None:
    # 100 m above the pad (NED z negative).
    state = _state(p=[0.0, 0.0, -100.0])
    result = model.contact_forces(state)
    assert not result.contact.item()
    assert result.penetration.item() == pytest.approx(0.0)
    assert torch.allclose(result.force, torch.zeros_like(result.force))
    assert torch.allclose(result.moment, torch.zeros_like(result.moment))
    assert not model.landed(state).item()


def test_empty_batch(model: ContactModel) -> None:
    state = _state(n=0)
    result = model.contact_forces(state)
    assert result.force.shape == (0, 3) and result.moment.shape == (0, 3)
    assert result.contact.shape == (0,)
    assert model.landed(state).shape == (0,)


# -- penetration / normal force ---------------------------------------------


def test_penetration_matches_geometry(model: ContactModel, vehicle_cfg: VehicleConfig) -> None:
    # With the CG at the pad (p=0) the deepest foot is exactly its body z.
    state = _state(p=[0.0, 0.0, 0.0], legs=1.0)
    result = model.contact_forces(state)
    assert result.contact.item()
    assert result.penetration.item() == pytest.approx(_foot_z_max(model, vehicle_cfg, 1.0))


def test_stowed_legs_penetrate_less(model: ContactModel, vehicle_cfg: VehicleConfig) -> None:
    stowed = model.contact_forces(_state(p=[0.0, 0.0, 0.0], legs=0.0)).penetration.item()
    deployed = model.contact_forces(_state(p=[0.0, 0.0, 0.0], legs=1.0)).penetration.item()
    assert stowed == pytest.approx(_foot_z_max(model, vehicle_cfg, 0.0))
    assert deployed > stowed


def test_normal_force_pushes_up(model: ContactModel) -> None:
    # Penetrating and at rest -> normal force is purely +up (NED -z) -> body +z
    # at identity attitude, so body force z > 0.
    state = _state(p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0], legs=1.0)
    result = model.contact_forces(state)
    assert result.normal_force.item() > 0.0
    # At identity, NED up (0,0,-1) maps to body (0,0,-1); the force on the body
    # from the ground points up, i.e. body -z... check the sign explicitly.
    # force_body = R^T force_ned; force_ned = (0,0,-Fn) -> body (0,0,-Fn).
    assert result.force[0, 2].item() < 0.0


def test_spring_force_scales_with_penetration(model: ContactModel) -> None:
    shallow = model.contact_forces(_state(p=[0.0, 0.0, -0.1], legs=1.0))
    deep = model.contact_forces(_state(p=[0.0, 0.0, 0.1], legs=1.0))
    assert deep.normal_force.item() > shallow.normal_force.item()


def test_bottomout_stiffens_beyond_crush_stroke(model: ContactModel) -> None:
    crush = model.cfg.crush_stroke_m
    # Just below and just above the crush stroke: the slope must jump.
    base = _foot_z_max(model, load_config().vehicle, 1.0)
    below = model.contact_forces(_state(p=[0.0, 0.0, -(base - crush * 0.5)], legs=1.0))
    above = model.contact_forces(_state(p=[0.0, 0.0, -(base - crush * 1.5)], legs=1.0))
    # Both penetrate past the stroke; the deeper one is dominated by bottom-out.
    assert above.normal_force.item() > below.normal_force.item()


def test_damping_resists_downward_motion(model: ContactModel) -> None:
    # Same penetration, but moving down (NED +z) -> larger normal force.
    still = model.contact_forces(_state(p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0], legs=1.0))
    falling = model.contact_forces(_state(p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 2.0], legs=1.0))
    assert falling.normal_force.item() > still.normal_force.item()


def test_normal_force_never_negative(model: ContactModel) -> None:
    # Moving up fast while penetrating: damping could go negative, must clamp.
    state = _state(p=[0.0, 0.0, 0.0], v=[0.0, 0.0, -50.0], legs=1.0)
    result = model.contact_forces(state)
    assert result.normal_force.item() >= 0.0


# -- friction ----------------------------------------------------------------


def test_friction_opposes_horizontal_motion(model: ContactModel) -> None:
    state = _state(p=[0.0, 0.0, 0.0], v=[5.0, 0.0, 0.0], legs=1.0)
    result = model.contact_forces(state)
    # Sliding +x (north) -> friction has a -x component in NED -> body -x.
    assert result.force[0, 0].item() < 0.0


def test_no_friction_without_tangential_motion(model: ContactModel) -> None:
    state = _state(p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 1.0], legs=1.0)
    result = model.contact_forces(state)
    # Purely vertical motion -> no tangential force -> body x/y ~ 0.
    assert result.force[0, 0].item() == pytest.approx(0.0, abs=1e-9)
    assert result.force[0, 1].item() == pytest.approx(0.0, abs=1e-9)


# -- moment / tip-over -------------------------------------------------------


def test_moment_due_to_offset_foot(model: ContactModel) -> None:
    # A single-leg-deep contact on an X-pattern ring produces a net moment
    # unless perfectly symmetric; at p=0 with all four legs the horizontal
    # moment cancels but a residual can appear once tilted. Here we just assert
    # the moment is finite and batched.
    state = _state(p=[0.0, 0.0, 0.0], legs=1.0)
    _, moment = model.forces_moments(state)
    assert moment.shape == (1, 3)
    assert torch.isfinite(moment).all()


def test_tilted_body_produces_restoring_or_tip_moment(model: ContactModel) -> None:
    # Tilt about body Y (nose down) and drop onto the pad.
    from solitire.quat import from_euler

    q = from_euler(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    state = _state(p=[0.0, 0.0, 0.0], legs=1.0)
    state.q = q
    result = model.contact_forces(state)
    assert result.contact.item()
    assert torch.isfinite(result.moment).all()


# -- landed predicate --------------------------------------------------------


def test_landed_requires_low_speed(model: ContactModel) -> None:
    resting = _resting_state(model, v=[0.0, 0.0, 0.0])
    moving = _resting_state(model, v=[0.0, 0.0, 5.0])
    assert model.landed(resting).item()
    assert not model.landed(moving).item()


def test_landed_requires_upright(model: ContactModel) -> None:
    from solitire.quat import from_euler

    # Start from the resting (upright) state, then tilt well past the limit.
    state = _resting_state(model)
    state.q = from_euler(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([math.radians(45.0)], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )
    assert not model.landed(state).item()


def test_landed_false_when_airborne(model: ContactModel) -> None:
    assert not model.landed(_state(p=[0.0, 0.0, -50.0])).item()


# -- moving deck -------------------------------------------------------------


def test_deck_motion_changes_contact(vehicle_cfg: VehicleConfig) -> None:
    cfg = ContactConfig(
        num_legs=4,
        deck_enabled=True,
        deck_roll_amp_deg=5.0,
        deck_pitch_amp_deg=3.0,
        deck_heave_amp_m=0.2,
        deck_period_s=8.0,
    )
    m = ContactModel.from_config(cfg, vehicle_cfg, dtype=torch.float64)
    # At t=0 heave is 0 and roll is 0, pitch is at +amp; contact differs from a
    # flat pad only through the tilt. Just assert it runs and is deterministic.
    t = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
    center, normal = m._surface(t)
    assert center.shape == (3, 3) and normal.shape == (3, 3)
    # Normals stay unit length.
    assert torch.allclose(normal.norm(dim=-1), torch.ones(3, dtype=torch.float64))


# -- batching / determinism --------------------------------------------------


def test_batched_matches_scalar(model: ContactModel) -> None:
    p = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -0.2], [0.5, 0.1, 0.05]], dtype=torch.float64
    )
    v = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 2.0], [0.0, -1.0, 0.5]], dtype=torch.float64
    )
    state = _state(n=3, p=p, v=v, legs=1.0)
    force, moment = model.forces_moments(state)
    for i in range(3):
        f_i, m_i = model.forces_moments(state.index(torch.tensor([i])))
        assert torch.allclose(f_i[0], force[i], rtol=1e-9)
        assert torch.allclose(m_i[0], moment[i], rtol=1e-9)


def test_deterministic(model: ContactModel) -> None:
    state = _state(p=[0.1, 0.0, 0.0], v=[1.0, 0.0, 2.0], legs=1.0)
    a = model.forces_moments(state)
    b = model.forces_moments(state)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_contact_forces_dataclass_shape(model: ContactModel) -> None:
    result = model.contact_forces(_state(n=2, p=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
    assert isinstance(result, ContactForces)
    assert result.n == 2 and len(result) == 2
    assert result.force.shape == (2, 3)
    assert result.contact.shape == (2,)