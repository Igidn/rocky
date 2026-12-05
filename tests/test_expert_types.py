from __future__ import annotations

import pytest
import torch

from solitire.expert.types import (
    ExpertSample,
    ExpertTrajectory,
    GuidanceCommand,
    GuidancePolicy,
)
from solitire.plant.state import zeros_state


def _trajectory(*, t: torch.Tensor | None = None) -> ExpertTrajectory:
    if t is None:
        t = torch.linspace(0.0, 4.0, 5, dtype=torch.float64)
    length = t.numel()
    rows = torch.arange(length * 3, dtype=t.dtype).reshape(length, 3)
    return ExpertTrajectory(
        t=t,
        p=rows,
        v=rows + 10,
        a=rows + 20,
        u=torch.zeros(length, 2, dtype=t.dtype),
        mode=torch.zeros(length, dtype=torch.int64),
    )


def _sample() -> ExpertSample:
    return ExpertSample(
        t=torch.tensor(0.5),
        p=torch.tensor([1.0, 2.0, 3.0]),
        v=torch.tensor([4.0, 5.0, 6.0]),
        q=torch.tensor([1.0, 0.0, 0.0, 0.0]),
        a_cmd=torch.tensor([0.1, 0.2, 0.3]),
        roll_cmd=torch.tensor(0.4),
        aux=torch.tensor(0.5),
        mode=torch.tensor(2),
        trigger=torch.tensor([1.0, 0.0, 1.0]),
    )


def test_guidance_command_accepts_matching_batch() -> None:
    a_cmd = torch.zeros(2, 3)
    command = GuidanceCommand(
        a_cmd=a_cmd,
        roll_cmd=torch.zeros(2),
        aux=torch.ones(2),
    )
    assert command.a_cmd is a_cmd


def test_guidance_command_rejects_bad_shapes_and_dtypes() -> None:
    a_cmd = torch.zeros(2, 3)
    with pytest.raises(ValueError, match=r"a_cmd must have shape \(N, 3\)"):
        GuidanceCommand(a_cmd=torch.zeros(3), roll_cmd=torch.zeros(2), aux=torch.zeros(2))
    with pytest.raises(ValueError, match=r"roll_cmd must have shape \(2,\)"):
        GuidanceCommand(a_cmd=a_cmd, roll_cmd=torch.zeros(3), aux=torch.zeros(2))
    with pytest.raises(TypeError, match="aux must be a floating-point tensor"):
        GuidanceCommand(a_cmd=a_cmd, roll_cmd=torch.zeros(2), aux=torch.zeros(2, dtype=torch.int64))
    with pytest.raises(TypeError, match="aux dtype"):
        GuidanceCommand(
            a_cmd=a_cmd,
            roll_cmd=torch.zeros(2),
            aux=torch.zeros(2, dtype=torch.float64),
        )


def test_trajectory_interpolates_at_knots_and_between_them() -> None:
    trajectory = _trajectory()
    p, v, a = trajectory.at(1.0)
    torch.testing.assert_close(p, trajectory.p[1])
    torch.testing.assert_close(v, trajectory.v[1])
    torch.testing.assert_close(a, trajectory.a[1])

    p_mid, _, _ = trajectory.at(1.5)
    torch.testing.assert_close(p_mid, 0.5 * (trajectory.p[1] + trajectory.p[2]))


def test_trajectory_clamps_outside_stored_range() -> None:
    trajectory = _trajectory()
    torch.testing.assert_close(trajectory.at(-10.0)[0], trajectory.p[0])
    torch.testing.assert_close(trajectory.at(100.0)[0], trajectory.p[-1])
    torch.testing.assert_close(trajectory.at(float("-inf"))[0], trajectory.p[0])
    torch.testing.assert_close(trajectory.at(float("inf"))[0], trajectory.p[-1])


def test_trajectory_query_shapes_follow_the_query() -> None:
    trajectory = _trajectory()
    for shape in [(), (4,), (2, 3)]:
        query = torch.zeros(shape, dtype=torch.float64)
        for out in trajectory.at(query):
            assert out.shape == shape + (3,)


def test_trajectory_matches_manual_linear_interpolation_for_batches() -> None:
    trajectory = _trajectory()
    query = torch.tensor([0.25, 1.75, 3.5], dtype=torch.float64)
    lower = torch.tensor([0, 1, 3])
    upper = lower + 1
    weight = (query - trajectory.t[lower]) / (trajectory.t[upper] - trajectory.t[lower])
    expected = trajectory.p[lower] + weight.unsqueeze(-1) * (
        trajectory.p[upper] - trajectory.p[lower]
    )
    torch.testing.assert_close(trajectory.at(query)[0], expected)


def test_single_sample_trajectory_expands_to_query_shape() -> None:
    trajectory = _trajectory(t=torch.tensor([1.0], dtype=torch.float64))
    for shape in [(), (4,), (2, 0)]:
        query = torch.zeros(shape, dtype=torch.float64)
        p_out = trajectory.at(query)[0]
        assert p_out.shape == shape + (3,)
        torch.testing.assert_close(p_out, trajectory.p[0].expand(*shape, 3))


def test_trajectory_accepts_non_contiguous_time() -> None:
    time = torch.linspace(0.0, 2.0, 5, dtype=torch.float64)[::2]
    assert not time.is_contiguous()
    trajectory = _trajectory(t=time)
    torch.testing.assert_close(
        trajectory.at(0.5)[0], 0.5 * (trajectory.p[0] + trajectory.p[1])
    )


def test_reference_uses_state_time_and_returns_batched_ned() -> None:
    trajectory = _trajectory()
    state = zeros_state(3, dtype=torch.float64)
    state.t = torch.tensor([0.0, 1.5, 7.0], dtype=torch.float64)

    p_ref, v_ref, a_ref = trajectory.reference(state)

    assert p_ref.shape == (3, 3)
    assert v_ref.shape == (3, 3)
    assert a_ref.shape == (3, 3)
    expected = trajectory.at(state.t)
    for got, want in zip((p_ref, v_ref, a_ref), expected, strict=True):
        torch.testing.assert_close(got, want)


def test_trajectory_normalises_mode_to_int64() -> None:
    trajectory = _trajectory()
    trajectory = ExpertTrajectory(
        t=trajectory.t,
        p=trajectory.p,
        v=trajectory.v,
        a=trajectory.a,
        u=trajectory.u,
        mode=torch.zeros(5, dtype=torch.int32),
    )
    assert trajectory.mode.dtype == torch.int64


def test_trajectory_rejects_inconsistent_inputs() -> None:
    trajectory = _trajectory()
    with pytest.raises(ValueError, match="strictly increasing"):
        _trajectory(t=torch.tensor([0.0, 2.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="non-finite"):
        _trajectory(t=torch.tensor([0.0, float("nan")], dtype=torch.float64))
    with pytest.raises(ValueError, match="p must have shape"):
        ExpertTrajectory(
            t=trajectory.t,
            p=torch.zeros(5, 2),
            v=trajectory.v,
            a=trajectory.a,
            u=trajectory.u,
            mode=trajectory.mode,
        )
    with pytest.raises(ValueError, match="u must have shape"):
        ExpertTrajectory(
            t=trajectory.t,
            p=trajectory.p,
            v=trajectory.v,
            a=trajectory.a,
            u=torch.zeros(4, 2),
            mode=trajectory.mode,
        )
    with pytest.raises(TypeError, match="mode must have an integer dtype"):
        ExpertTrajectory(
            t=trajectory.t,
            p=trajectory.p,
            v=trajectory.v,
            a=trajectory.a,
            u=trajectory.u,
            mode=torch.zeros(5),
        )
    with pytest.raises(ValueError, match="cost must be finite"):
        ExpertTrajectory(
            t=trajectory.t,
            p=trajectory.p,
            v=trajectory.v,
            a=trajectory.a,
            u=trajectory.u,
            mode=trajectory.mode,
            cost=float("nan"),
        )
    with pytest.raises(TypeError, match="converged must be a bool"):
        ExpertTrajectory(
            t=trajectory.t,
            p=trajectory.p,
            v=trajectory.v,
            a=trajectory.a,
            u=trajectory.u,
            mode=trajectory.mode,
            converged=1,
        )
    with pytest.raises(TypeError, match="meta must be a dict"):
        ExpertTrajectory(
            t=trajectory.t,
            p=trajectory.p,
            v=trajectory.v,
            a=trajectory.a,
            u=trajectory.u,
            mode=trajectory.mode,
            meta=[],
        )


def test_expert_sample_as_command_adds_batch_dimension() -> None:
    sample = _sample()
    command = sample.as_command()
    assert command.a_cmd.shape == (1, 3)
    assert command.roll_cmd.shape == (1,)
    assert command.aux.shape == (1,)
    torch.testing.assert_close(command.a_cmd[0], sample.a_cmd)
    torch.testing.assert_close(command.roll_cmd[0], sample.roll_cmd)
    torch.testing.assert_close(command.aux[0], sample.aux)


def test_expert_sample_rejects_non_scalar_fields() -> None:
    sample = _sample()
    with pytest.raises(ValueError, match="t must be a scalar tensor"):
        ExpertSample(**{**sample.__dict__, "t": torch.zeros(1)})
    with pytest.raises(ValueError, match="mode must be a scalar tensor"):
        ExpertSample(**{**sample.__dict__, "mode": torch.zeros(1, dtype=torch.int64)})
    with pytest.raises(ValueError, match="trigger must be 1-D"):
        ExpertSample(**{**sample.__dict__, "trigger": torch.zeros(2, 2)})
    with pytest.raises(ValueError, match="p must have shape"):
        ExpertSample(**{**sample.__dict__, "p": torch.zeros(4)})


def test_guidance_policy_is_runtime_checkable() -> None:
    class Policy:
        def __call__(self, state) -> GuidanceCommand:
            return GuidanceCommand(
                a_cmd=torch.zeros(state.n, 3),
                roll_cmd=torch.zeros(state.n),
                aux=torch.zeros(state.n),
            )

    assert isinstance(Policy(), GuidancePolicy)
    assert not isinstance(object(), GuidancePolicy)
