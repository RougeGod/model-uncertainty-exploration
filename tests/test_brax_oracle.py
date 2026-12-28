"""Brax reacher with its known reward (--oracle-reward) and --episode-length."""

import jax
import numpy as np
import pytest

import main
from config import Args
from environments import make_state_reconstruction_wrapper
from wrappers import BraxGymnaxWrapper

EPISODE_LENGTH = 50
NUM_STEPS = 120


@pytest.fixture(scope="module")
def rollout():
    """Random-action steps through two episode ends, with the oracle's prediction."""
    env = make_state_reconstruction_wrapper(
        BraxGymnaxWrapper("reacher", episode_length=EPISODE_LENGTH), "reacher"
    )
    params = env.default_params

    def step(carry, key):
        obs, state = carry
        action = jax.random.uniform(key, (2,), minval=-1.0, maxval=1.0)
        next_obs, state, reward, terminated, truncated, info = env.step(
            key, state, action, params
        )
        oracle = env.obs_to_reward_terminated(
            obs, action, info["final_observation"], params
        )
        return (next_obs, state), {
            "obs": obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "oracle_reward": oracle[0],
            "oracle_terminated": oracle[1],
        }

    key = jax.random.key(0)
    _, out = jax.jit(lambda c, k: jax.lax.scan(step, c, k))(
        env.reset(key, params), jax.random.split(key, NUM_STEPS)
    )
    assert params.max_steps_in_episode == EPISODE_LENGTH
    return jax.tree.map(np.asarray, out)


def test_oracle_matches_env(rollout):
    np.testing.assert_allclose(rollout["oracle_reward"], rollout["reward"], atol=1e-5)
    np.testing.assert_array_equal(rollout["oracle_terminated"], rollout["terminated"])
    assert np.std(rollout["reward"]) > 0.1


def test_episode_length_truncates_and_draws_a_new_target(rollout):
    ends = np.flatnonzero(rollout["truncated"])
    np.testing.assert_array_equal(ends, [EPISODE_LENGTH - 1, 2 * EPISODE_LENGTH - 1])
    target = rollout["obs"][:, 4:6]
    changed = np.flatnonzero(np.abs(np.diff(target, axis=0)).max(axis=1) > 1e-4)
    np.testing.assert_array_equal(changed, ends)


def test_oracle_reward_rejects_learned_reward():
    with pytest.raises(ValueError, match="mutually exclusive"):
        Args(env="reacher", oracle_reward=True, predict_reward_terminated=True)


@pytest.mark.parametrize("option", [{"oracle_reward": True}, {"episode_length": 50}])
def test_brax_options_reject_other_envs(tmp_path, option):
    with pytest.raises(ValueError, match="Brax-only"):
        main.main(Args(env="Pendulum-v1", log_dir=str(tmp_path), **option))
