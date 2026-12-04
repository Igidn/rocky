from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch

from solitire.config import AppConfig, load_config
from solitire.env.booster_env import ACTION_DIM, BoosterEnv, make_env
from solitire.env.obs import OBS_DIM
from solitire.env.types import Obs, StepResult
from solitire.plant.state import TruthState

_TRUTH_FIELDS = tuple(f.name for f in fields(TruthState))


@pytest.fixture(scope="module")
def cfg() -> AppConfig:
    return load_config()


def _actions(n_envs: int, steps: int) -> list[torch.Tensor]:
    """A short, finite action sequence repeated for every environment."""
    base = torch.tensor([0.3, -0.2, 0.1, 0.05, 0.0])
    return [base.repeat(n_envs, 1) for _ in range(steps)]


def _snapshot_truth(truth: TruthState) -> dict[str, torch.Tensor]:
    return {name: getattr(truth, name).clone() for name in _TRUTH_FIELDS}


def _assert_truth_equal(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    for name in _TRUTH_FIELDS:
        assert torch.equal(left[name], right[name]), f"truth field {name} differs"


def _rollout(env: BoosterEnv, key: object, actions: list[torch.Tensor]) -> dict[str, list]:
    """Reset and step ``env``, recording every observable output."""
    initial = env.reset(key)
    record: dict[str, list] = {
        "obs": [initial.obs.clone()],
        "reward": [],
        "terminated": [],
        "truncated": [],
        "truth": [],
    }
    for action in actions:
        result = env.step(action)
        record["obs"].append(result.obs.obs.clone())
        record["reward"].append(result.reward.clone())
        record["terminated"].append(result.terminated.clone())
        record["truncated"].append(result.truncated.clone())
        record["truth"].append(_snapshot_truth(result.info["truth"]))
    return record


def test_make_env_returns_booster_env_and_reset_shape(cfg: AppConfig) -> None:
    env = make_env(cfg)

    assert isinstance(env, BoosterEnv)
    assert env.n == 0
    assert env.truth is None

    obs = env.reset(0)

    assert isinstance(obs, Obs)
    assert obs.obs.shape == (cfg.env.n_envs, OBS_DIM)
    assert bool(torch.isfinite(obs.obs).all())
    assert env.n == cfg.env.n_envs
    assert env.truth is not None
    assert env.truth.n == cfg.env.n_envs


def test_reset_is_reproducible_with_key(cfg: AppConfig) -> None:
    env = make_env(cfg)

    first = env.reset(key=11)
    first_truth = _snapshot_truth(env.truth)
    second = env.reset(key=11)

    assert torch.equal(first.obs, second.obs)
    _assert_truth_equal(first_truth, _snapshot_truth(env.truth))


def test_step_result_shapes_and_dtypes(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)
    n = cfg.env.n_envs

    result = env.step(torch.zeros(n, ACTION_DIM))

    assert isinstance(result, StepResult)
    assert result.obs.obs.shape == (n, OBS_DIM)
    assert result.obs.obs.dtype == env.dtype
    assert result.reward.shape == (n,)
    assert result.terminated.shape == (n,)
    assert result.terminated.dtype == torch.bool
    assert result.truncated.shape == (n,)
    assert result.truncated.dtype == torch.bool
    assert isinstance(result.info["truth"], TruthState)
    assert result.info["truth"].n == n
    assert result.info["mode"].shape == (n,)
    assert result.info["mode"].dtype == torch.int64
    assert result.info["ekf"].p.shape == (n, 3)


def test_rollout_is_bit_for_bit_deterministic(cfg: AppConfig) -> None:
    actions = _actions(cfg.env.n_envs, steps=5)

    first = _rollout(make_env(cfg), 3, actions)
    second = _rollout(make_env(cfg), 3, actions)

    for name in ("obs", "reward", "terminated", "truncated"):
        assert len(first[name]) == len(second[name])
        for step, (left, right) in enumerate(zip(first[name], second[name], strict=True)):
            assert torch.equal(left, right), f"{name} differs at step {step}"
    for step, (left, right) in enumerate(zip(first["truth"], second["truth"], strict=True)):
        try:
            _assert_truth_equal(left, right)
        except AssertionError as exc:  # add the step index to the field name
            raise AssertionError(f"step {step}: {exc}") from exc


def test_different_keys_change_initial_observation(cfg: AppConfig) -> None:
    env = make_env(cfg)

    first = env.reset(0)
    second = env.reset(1)

    assert not torch.equal(first.obs, second.obs)


def test_identically_seeded_batch_rows_match_single_env(cfg: AppConfig) -> None:
    n_envs = 3
    batch_cfg = replace(cfg, env=replace(cfg.env, n_envs=n_envs))
    batch_env = make_env(batch_cfg)
    single_env = make_env(cfg)

    key = 7
    batch_obs = batch_env.reset(torch.full((n_envs,), key, dtype=torch.int64))
    single_obs = single_env.reset(key)

    for row in range(n_envs):
        assert torch.equal(batch_obs.obs[row], single_obs.obs[0])

    actions = _actions(1, steps=4)
    for step, action in enumerate(actions):
        batch_result = batch_env.step(action.expand(n_envs, -1))
        single_result = single_env.step(action)
        for row in range(n_envs):
            assert torch.equal(
                batch_result.obs.obs[row], single_result.obs.obs[0]
            ), f"obs differs at step {step}, row {row}"
            assert torch.equal(
                batch_result.reward[row], single_result.reward[0]
            ), f"reward differs at step {step}, row {row}"


def test_step_result_index_matches_batch_rows(cfg: AppConfig) -> None:
    n_envs = 3
    batch_cfg = replace(cfg, env=replace(cfg.env, n_envs=n_envs))
    env = make_env(batch_cfg)
    env.reset(torch.tensor([5, 6, 7]))
    result = env.step(torch.zeros(n_envs, ACTION_DIM))

    idx = torch.tensor([0, 2])
    subset = result.index(idx)

    assert subset.obs.obs.shape == (2, OBS_DIM)
    assert torch.equal(subset.obs.obs, result.obs.obs[idx])
    assert torch.equal(subset.reward, result.reward[idx])
    assert torch.equal(subset.terminated, result.terminated[idx])
    assert torch.equal(subset.truncated, result.truncated[idx])
    assert torch.equal(subset.info["mode"], result.info["mode"][idx])
    assert torch.equal(subset.info["truth"].p, result.info["truth"].p[idx])
    assert torch.equal(subset.info["ekf"].p, result.info["ekf"].p[idx])


@pytest.mark.parametrize(
    "action",
    [
        torch.zeros(1, ACTION_DIM),
        torch.zeros(2, ACTION_DIM - 1),
        torch.tensor(
            [
                [float("nan"), 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        torch.zeros(ACTION_DIM),
    ],
    ids=["wrong-batch", "too-few-columns", "non-finite", "not-2d"],
)
def test_invalid_actions_raise_value_error(cfg: AppConfig, action: torch.Tensor) -> None:
    env = make_env(replace(cfg, env=replace(cfg.env, n_envs=2)))
    env.reset(0)

    with pytest.raises(ValueError):
        env.step(action)


def test_optional_trigger_columns_are_accepted(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)
    n = cfg.env.n_envs

    action = torch.zeros(n, ACTION_DIM + 4)
    action[:, ACTION_DIM:] = 1.0  # request every trigger

    result = env.step(action)

    assert result.obs.obs.shape == (n, OBS_DIM)
    assert bool(torch.isfinite(result.obs.obs).all())
    assert result.reward.shape == (n,)


def test_termination_flags_stay_batched_bools(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)

    for action in _actions(cfg.env.n_envs, steps=5):
        result = env.step(action)
        assert result.terminated.dtype == torch.bool
        assert result.truncated.dtype == torch.bool
        assert result.terminated.shape == (cfg.env.n_envs,)
        assert result.truncated.shape == (cfg.env.n_envs,)


def _upward_action(n: int) -> torch.Tensor:
    """A feasible upward acceleration command (stays inside the thrust envelope)."""
    action = torch.zeros(n, ACTION_DIM)
    action[:, 2] = -4.0
    return action


def test_actuator_state_lags_and_tracks_the_command(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)
    n = cfg.env.n_envs

    # The actual throttle spools up over several steps instead of jumping to
    # the demand: it is positive immediately, grows monotonically, and only
    # reaches its steady value after the first-order lag has settled.
    throttles = torch.stack(
        [env.step(_upward_action(n)).info["truth"].throttle.clone() for _ in range(10)]
    )
    assert bool((throttles[0] > 0).all())
    assert bool((throttles.diff(dim=0) >= 0).all())
    assert bool((throttles[-1] > throttles[0]).all())

    # A lateral command deflects the actual gimbal (slew + lag), and the reward
    # sees the actual throttle rather than a permanently-zero placeholder.
    lateral = _upward_action(n)
    lateral[:, 0] = 2.0
    before = env.truth.gimbal.abs().max()
    result = env.step(lateral)
    assert float(result.info["truth"].gimbal.abs().max()) > float(before)
    assert bool((result.info["debug"]["reward"]["throttle"] < 0).all())


def test_reset_clears_actuator_state(cfg: AppConfig) -> None:
    env = make_env(cfg)
    env.reset(0)
    env.step(_upward_action(cfg.env.n_envs))
    assert bool((env.truth.throttle > 0).all())

    env.reset(0)

    assert bool((env.truth.throttle == 0).all())
    assert bool((env.truth.gimbal == 0).all())
