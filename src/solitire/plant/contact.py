from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import ContactConfig, VehicleConfig
from ..quat import conjugate, from_euler, rotate, to_matrix
from .state import TruthState

__all__ = ["ContactForces", "ContactModel"]

_EPS = 1e-12
_TWO_PI = 2.0 * math.pi


def _rotate_ned(q: Tensor, v: Tensor) -> Tensor:
    """Rotate body vectors ``v`` ``[N, ..., 3]`` into NED by ``q`` ``[N, 4]``.

    Unlike :func:`solitire.quat.rotate` (which only handles ``[N, 3]``), this
    broadcasts the direction-cosine matrix over any number of trailing vector
    axes, so a whole ``[N, L, 3]`` ring of feet rotates in one op.
    """
    r = to_matrix(q)  # (N, 3, 3)
    return torch.matmul(r.unsqueeze(-3), v.unsqueeze(-1)).squeeze(-1)


@dataclass
class ContactForces:
    """Result of a contact evaluation, batched over ``[N]``.

    ``force`` / ``moment`` are expressed in the **body frame** (matching
    :class:`~solitire.plant.aero.AeroModel`,
    :class:`~solitire.plant.grid_fin.GridFinModel` and
    :class:`~solitire.plant.propulsion.PropulsionModel`, so ``dynamics`` can sum
    every contribution before rotating into NED).  The remaining fields are
    diagnostics used by termination / logging.
    """

    force: Tensor  # (N, 3) body-frame contact force, N
    moment: Tensor  # (N, 3) body-frame contact moment about the CG, N m
    contact: Tensor  # (N,) bool, any leg touching the surface
    penetration: Tensor  # (N,) deepest leg penetration, m (>= 0)
    normal_force: Tensor  # (N,) total normal force magnitude, N

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.force.shape[0]

    def __len__(self) -> int:
        return self.n


class ContactModel:
    def __init__(
        self,
        cfg: ContactConfig,
        *,
        length_m: float,
        body_radius_m: float,
    ) -> None:
        self.cfg = cfg
        self._length = float(length_m)
        self._radius = float(body_radius_m)

        self._num_legs = int(cfg.num_legs)
        self._offset = math.radians(float(cfg.azimuth_offset_deg))
        self._leg_span = float(cfg.leg_span_m)
        self._leg_drop = float(cfg.leg_drop_m)

        self._k = float(cfg.stiffness_n_m)
        self._k_bottom = float(cfg.bottomout_stiffness_n_m)
        self._damping = float(cfg.damping_n_s_m)
        self._crush = float(cfg.crush_stroke_m)
        self._mu = float(cfg.friction_mu)

        self._ground = float(cfg.ground_altitude_m)
        self._landed_speed = float(cfg.landed_speed_m_s)
        self._landed_tilt = math.radians(float(cfg.landed_tilt_deg))

        self._deck = bool(cfg.deck_enabled)
        self._deck_roll = math.radians(float(cfg.deck_roll_amp_deg))
        self._deck_pitch = math.radians(float(cfg.deck_pitch_amp_deg))
        self._deck_heave = float(cfg.deck_heave_amp_m)
        self._deck_period = max(float(cfg.deck_period_s), _EPS)

        # Per-leg azimuth unit vectors in the body Y-Z plane (X is the long
        # axis).  Precomputed once; the foot radius / axial offset are applied
        # per step from ``state.legs``.
        cos_phi = torch.empty(self._num_legs, dtype=torch.float64)
        sin_phi = torch.empty(self._num_legs, dtype=torch.float64)
        for i in range(self._num_legs):
            phi = self._offset + i * (_TWO_PI / self._num_legs)
            cos_phi[i] = math.cos(phi)
            sin_phi[i] = math.sin(phi)
        self._cos_phi = cos_phi
        self._sin_phi = sin_phi

    @classmethod
    def from_config(
        cls,
        cfg: ContactConfig,
        vehicle: VehicleConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> ContactModel:
        """Build from a :class:`ContactConfig` plus the vehicle geometry.

        ``length_m`` / ``body_radius_m`` are read from ``vehicle`` so the
        contact geometry always agrees with the airframe (single source of
        truth).
        """
        model = cls(
            cfg,
            length_m=vehicle.length_m,
            body_radius_m=0.5 * vehicle.diameter_m,
        )
        model._cos_phi = model._cos_phi.to(device=device, dtype=dtype)
        model._sin_phi = model._sin_phi.to(device=device, dtype=dtype)
        return model

    @property
    def num_legs(self) -> int:
        return self._num_legs

    @property
    def landed_speed_m_s(self) -> float:
        return self._landed_speed

    @property
    def landed_tilt_rad(self) -> float:
        return self._landed_tilt

    def _foot_body(self, legs: Tensor) -> Tensor:
        """Body-frame foot positions ``[N, L, 3]`` for deployment ``legs`` ``[N]``."""
        n = legs.shape[0]
        device, dtype = legs.device, legs.dtype
        cos_phi = self._cos_phi.to(device=device, dtype=dtype)
        sin_phi = self._sin_phi.to(device=device, dtype=dtype)

        radius = self._radius + self._leg_span * legs  # (N,)
        axial = -(0.5 * self._length) - self._leg_drop * legs  # (N,)
        # (N, L, 3): x axial, y = radius cos(phi), z = radius sin(phi).
        y = radius.unsqueeze(-1) * cos_phi
        z = radius.unsqueeze(-1) * sin_phi
        x = axial.unsqueeze(-1).expand(n, self._num_legs)
        return torch.stack((x, y, z), dim=-1)

    def _surface(self, t: Tensor) -> tuple[Tensor, Tensor]:
        """Ground-plane ``(center[N, 3], up_normal[N, 3])`` in NED.

        A flat pad has ``center = [0, 0, ground_altitude]`` and
        ``up_normal = [0, 0, -1]`` (NED z points down).  When the deck motion is
        enabled the plane rolls / pitches sinusoidally at ``deck_period_s`` and
        heaves vertically, so both the centre and the normal move with time.
        """
        n = t.shape[0]
        device, dtype = t.device, t.dtype
        if not self._deck:
            center = torch.zeros((n, 3), device=device, dtype=dtype)
            center[:, 2] = self._ground
            normal = torch.zeros((n, 3), device=device, dtype=dtype)
            normal[:, 2] = -1.0
            return center, normal

        phase = _TWO_PI * t / self._deck_period
        roll = self._deck_roll * torch.sin(phase)
        pitch = self._deck_pitch * torch.sin(phase + 0.5 * math.pi)
        q_deck = from_euler(roll, pitch, torch.zeros_like(roll))
        up = torch.zeros((n, 3), device=device, dtype=dtype)
        up[:, 2] = -1.0
        normal = rotate(q_deck, up)
        # Heave raises the deck (positive up -> negative NED z).
        center = torch.zeros((n, 3), device=device, dtype=dtype)
        center[:, 2] = self._ground - self._deck_heave * torch.sin(phase)
        return center, normal

    def contact_forces(self, state: TruthState) -> ContactForces:
        """Full contact evaluation (force / moment + diagnostics)."""
        p = state.p
        n = p.shape[0]
        device, dtype = p.device, p.dtype
        zero3 = torch.zeros((n, 3), device=device, dtype=dtype)

        if self._num_legs == 0 or n == 0:
            contact = torch.zeros(n, dtype=torch.bool, device=device)
            return ContactForces(
                force=zero3,
                moment=zero3.clone(),
                contact=contact,
                penetration=torch.zeros(n, device=device, dtype=dtype),
                normal_force=torch.zeros(n, device=device, dtype=dtype),
            )

        # Body -> NED rotation and its transpose (NED -> body).
        foot_body = self._foot_body(state.legs)  # (N, L, 3)
        r_ned = _rotate_ned(state.q, foot_body)  # (N, L, 3)
        foot_ned = p.unsqueeze(-2) + r_ned  # (N, L, 3)

        center, up = self._surface(state.t)  # (N, 3), (N, 3)
        # Signed height above the plane; positive == above, negative == below.
        signed = ((foot_ned - center.unsqueeze(-2)) * up.unsqueeze(-2)).sum(-1)  # (N, L)
        penetration = (-signed).clamp_min(0.0)  # (N, L)
        in_contact = penetration > 0.0  # (N, L)

        # Foot velocity in NED: v + omega x r, with omega rotated into NED.
        omega_ned = rotate(state.q, state.w)  # (N, 3)
        v_foot = state.v.unsqueeze(-2) + torch.cross(
            omega_ned.unsqueeze(-2).expand_as(r_ned), r_ned, dim=-1
        )  # (N, L, 3)
        v_normal = (v_foot * up.unsqueeze(-2)).sum(-1)  # (N, L)

        # Crush-region spring + stiff bottom-out + viscous damping.
        over = (penetration - self._crush).clamp_min(0.0)
        f_spring = self._k * penetration + self._k_bottom * over
        f_damp = -self._damping * v_normal
        f_normal = (f_spring + f_damp).clamp_min(0.0) * in_contact  # (N, L)

        # Coulomb friction opposing tangential foot motion.
        v_tan = v_foot - v_normal.unsqueeze(-1) * up.unsqueeze(-2)  # (N, L, 3)
        speed_t = v_tan.norm(dim=-1)  # (N, L)
        f_fric_mag = self._mu * f_normal  # (N, L)
        # Scale by speed/|speed| but fade to zero as speed -> 0 to avoid chatter.
        fric_dir = v_tan / speed_t.clamp_min(_EPS).unsqueeze(-1)
        fric_scale = (speed_t / (speed_t + 1e-3)).unsqueeze(-1)  # smooth Coulomb
        f_fric = -f_fric_mag.unsqueeze(-1) * fric_dir * fric_scale  # (N, L, 3)

        f_normal_vec = f_normal.unsqueeze(-1) * up.unsqueeze(-2)  # (N, L, 3)
        f_leg_ned = f_normal_vec + f_fric  # (N, L, 3)

        force_ned = f_leg_ned.sum(-2)  # (N, 3)
        moment_ned = torch.cross(r_ned, f_leg_ned, dim=-1).sum(-2)  # (N, 3)

        # NED -> body: R(q)^T = R(conj(q)).
        force = rotate(conjugate(state.q), force_ned)
        moment = rotate(conjugate(state.q), moment_ned)

        return ContactForces(
            force=force,
            moment=moment,
            contact=in_contact.any(-1),
            penetration=penetration.amax(-1),
            normal_force=f_normal.sum(-1),
        )

    def forces_moments(self, state: TruthState) -> tuple[Tensor, Tensor]:
        """Body-frame contact force and moment ``(force[N, 3], moment[N, 3])``."""
        result = self.contact_forces(state)
        return result.force, result.moment

    def landed(self, state: TruthState) -> Tensor:
        """Boolean ``[N]``: resting stably on the surface.

        True where at least one leg is in contact, the speed is below
        ``landed_speed_m_s`` and the body tilt from vertical is below
        ``landed_tilt_deg``.  Tilt is the angle between the body nose axis
        (body +X in NED) and the local surface up direction.
        """
        n = state.p.shape[0]
        device = state.p.device
        if self._num_legs == 0 or n == 0:
            return torch.zeros(n, dtype=torch.bool, device=device)

        result = self.contact_forces(state)
        _, up = self._surface(state.t)

        nose_ned = rotate(state.q, self._axis_x(state))  # (N, 3)
        # cos(tilt) = dot(nose, up); clamp for acos.
        cos_tilt = (nose_ned * up).sum(-1).clamp(-1.0, 1.0)
        tilt = torch.acos(cos_tilt)
        speed = state.v.norm(dim=-1)

        return result.contact & (speed < self._landed_speed) & (tilt < self._landed_tilt)

    @staticmethod
    def _axis_x(state: TruthState) -> Tensor:
        x = torch.zeros_like(state.p)
        x[:, 0] = 1.0
        return x
