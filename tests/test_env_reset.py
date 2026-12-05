from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch

from solitire.config import AppConfig, load_config
from solitire.env.booster_env import ACTION_DIM, BoosterEnv, make_env
from solitire.plant.state import TruthState

N_ENVS = 4
_TRUTH_FIELDS = tuple(f.name for f in fields(TruthState))


@pytest.fixture(scope="module")
def cfg() -> AppConfig:
    base = load_config()
    return replace(base, env=replace(base.env, n_envs=N_ENVS))


@pytest.fixture(scope="module")
def single_cfg() -> AppConfig:
    base = load_config()
    return replace(base, env=replace(base.env, n_envs=1))


def _action(n: int) -> torch.Tensor:
    """A feasible, non-zero action so the previous-action row is not trivially zero."""
    action = torch.zeros(n, ACTION_DIM)
    action[:, 2] = -4.0
    action[:, 0] = 0.3
    return action


def _snapshot_truth(truth: TruthState) -> dict[str, torch.Tensor]:
    return {name: getattr(truth, name).clone() for name in _TRUTH_FIELDS}


def _snapshot_params(env: BoosterEnv) -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in env._params.items()}


def _keep(n: int, rows: list[int]) -> torch.Tensor:
    mask = torch.zeros(n, dtype=torch.bool)
    mask[rows] = True
    return mask


def _stepped_env(cfg: AppConfig, steps: int = 3) -> BoosterEnv:
    env = make_env(cfg)
    env.reset(0)
    for _ in range(steps):
        env.step(_action(cfg.env.n_envs))
    return env


def test_reset_indices_returns_full_batch_finite_obs(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)

    obs = env.reset_indices([1, 3])

    assert obs.obs.shape == (N_ENVS, env.obs.dim)
    assert bool(torch.isfinite(obs.obs).all())
    assert env.n == N_ENVS


def test_only_indexed_rows_change(cfg: AppConfig) -> None:
    env = _stepped_env(cfg)
    truth_before = _snapshot_truth(env.truth)
    params_before = _snapshot_params(env)
    prev_action_before = env._prev_action.clone()
    nav_before = env.eskf.nav_state()
    imu_prev_before = env.imu._prev_v.clone()
    imu_call_before = env.imu._call.clone()

    idx = torch.tensor([1, 3])
    env.reset_indices(idx)
    keep = _keep(N_ENVS, [0, 2])

    for name in _TRUTH_FIELDS:
        assert torch.equal(getattr(env.truth, name)[keep], truth_before[name][keep]), name
    for name, value in params_before.items():
        assert torch.equal(env._params[name][keep], value[keep]), name
    assert torch.equal(env._prev_action[keep], prev_action_before[keep])
    nav_after = env.eskf.nav_state()
    for name in ("p", "v", "q", "w", "P_diag", "innovation", "nis", "wind"):
        assert torch.equal(getattr(nav_after, name)[keep], getattr(nav_before, name)[keep]), name
    assert torch.equal(env.imu._prev_v[keep], imu_prev_before[keep])
    assert torch.equal(env.imu._call[keep], imu_call_before[keep])


def test_reset_rows_match_fresh_single_env_reset(
    cfg: AppConfig, single_cfg: AppConfig
) -> None:
    env = _stepped_env(cfg)
    keys = torch.tensor([101, 202])
    idx = torch.tensor([0, 2])

    obs = env.reset_indices(idx, key=keys)

    for row, key in zip(idx.tolist(), keys.tolist(), strict=True):
        fresh = make_env(single_cfg)
        fresh_obs = fresh.reset(key)
        assert torch.equal(env.truth.p[row], fresh.truth.p[0])
        assert torch.equal(env.truth.q[row], fresh.truth.q[0])
        assert torch.equal(env.truth.m[row], fresh.truth.m[0])
        assert torch.equal(env._params["mass_scale"][row], fresh._params["mass_scale"][0])
        assert torch.equal(obs.obs[row], fresh_obs.obs[0]), f"obs differs for row {row}"


def test_reset_is_deterministic_without_a_key(cfg: AppConfig) -> None:
    env = _stepped_env(cfg)
    idx = [1, 3]

    first = env.reset_indices(idx)
    first_truth = _snapshot_truth(env.truth)
    first_params = _snapshot_params(env)
    second = env.reset_indices(idx)

    assert torch.equal(first.obs, second.obs)
    for name in _TRUTH_FIELDS:
        assert torch.equal(first_truth[name], getattr(env.truth, name)), name
    for name, value in first_params.items():
        assert torch.equal(value, env._params[name]), name


def test_default_key_gives_rows_independent_dispersions(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)

    env.reset_indices([0, 1])

    assert env._params["mass_scale"][0] != env._params["mass_scale"][1]
    assert env._params["wind_speed_m_s"][0] != env._params["wind_speed_m_s"][1]


def test_previous_action_zeroed_for_reset_rows_only(cfg: AppConfig) -> None:
    env = _stepped_env(cfg)
    before = env._prev_action.clone()
    keep = _keep(N_ENVS, [0, 2])

    env.reset_indices([1, 3])

    assert torch.equal(env._prev_action[_keep(N_ENVS, [1, 3])], torch.zeros(2, ACTION_DIM))
    assert torch.equal(env._prev_action[keep], before[keep])
    assert bool((before[_keep(N_ENVS, [1, 3])] != 0).any())


def test_index_forms_select_the_same_rows(cfg: AppConfig) -> None:
    results = []
    for idx in (
        [1, 2],
        torch.tensor([1, 2]),
        slice(1, 3),
        torch.tensor([False, True, True, False]),
    ):
        env = make_env(cfg)
        env.reset(0)
        obs = env.reset_indices(idx)
        results.append((env.truth.p.clone(), obs.obs.clone()))

    for truth, obs in results[1:]:
        assert torch.equal(truth, results[0][0])
        assert torch.equal(obs, results[0][1])


def test_stepping_still_works_after_partial_reset(cfg: AppConfig) -> None:
    env = _stepped_env(cfg)
    env.reset_indices([0, 2])

    result = env.step(_action(N_ENVS))

    assert result.obs.obs.shape == (N_ENVS, env.obs.dim)
    assert bool(torch.isfinite(result.obs.obs).all())
    assert bool(torch.isfinite(result.reward).all())
    assert result.terminated.shape == (N_ENVS,)


def test_reset_row_tracks_a_fresh_env_while_stepping(
    cfg: AppConfig, single_cfg: AppConfig
) -> None:
    env = _stepped_env(cfg)
    rows = [1, 2]
    keys = torch.tensor([123, 456])
    env.reset_indices(rows, key=keys)
    action = _action(N_ENVS)
    fresh = [make_env(single_cfg) for _ in rows]
    for single_env, key in zip(fresh, keys.tolist(), strict=True):
        single_env.reset(key)

    for step in range(5):
        batched = env.step(action)
        singles = [single_env.step(_action(1)) for single_env in fresh]
        for row, single in zip(rows, singles, strict=True):
            assert torch.equal(batched.obs.obs[row], single.obs.obs[0]), f"obs {row} at {step}"
            assert torch.equal(batched.reward[row], single.reward[0]), f"reward {row} at {step}"
            for name in _TRUTH_FIELDS:
                assert torch.equal(
                    getattr(batched.info["truth"], name)[row],
                    getattr(single.info["truth"], name)[0],
                ), f"truth {name} {row} at {step}"


def test_non_indexed_rows_match_an_untouched_control(cfg: AppConfig) -> None:
    control = _stepped_env(cfg)
    reset = _stepped_env(cfg)
    reset.reset_indices([1, 3])
    keep = _keep(N_ENVS, [0, 2])
    action = _action(N_ENVS)

    for step in range(10):
        expected = control.step(action)
        actual = reset.step(action)
        assert torch.equal(actual.obs.obs[keep], expected.obs.obs[keep]), f"obs at {step}"
        assert torch.equal(actual.reward[keep], expected.reward[keep]), f"reward at {step}"
        for name in _TRUTH_FIELDS:
            assert torch.equal(
                getattr(actual.info["truth"], name)[keep],
                getattr(expected.info["truth"], name)[keep],
            ), f"truth {name} at {step}"


@pytest.mark.parametrize(
    "idx",
    [
        torch.tensor([N_ENVS]),
        torch.tensor([-1]),
        torch.tensor([], dtype=torch.int64),
        torch.tensor([False, False, False, False]),
        torch.tensor([True, False]),
        torch.tensor([0, 0]),
        torch.tensor([0.0, 1.0]),
    ],
    ids=["out-of-range", "negative", "empty", "empty-mask", "short-mask", "duplicate", "float"],
)
def test_invalid_indices_raise(cfg: AppConfig, idx: torch.Tensor) -> None:
    env = make_env(cfg)
    env.reset(0)

    with pytest.raises((ValueError, TypeError)):
        env.reset_indices(idx)


def test_reset_indices_before_reset_raises(cfg: AppConfig) -> None:
    env = make_env(cfg)
    with pytest.raises(RuntimeError):
        env.reset_indices([0])
