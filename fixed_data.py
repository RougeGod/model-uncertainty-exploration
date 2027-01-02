import jax
import jax.numpy as jnp

import evaluation
from agents import Experience
from batching import vsplit
from logger import log_eval
from ppo import make_rollout


def run_fixed_data(
    agent, env, env_params, eval_config, loggers, seed_keys, offline, iterations
):
    """Each iteration: update the agent on the same data, then evaluate it.

    ``offline`` (unbatched :class:`ppo.Transition`, ``(N, ...)``) is all the data any
    seed ever sees; the real env is only used to evaluate. Logging steps count
    iterations, and step 0 evaluates the untrained agent.
    """
    key, init_key = vsplit(seed_keys)
    agent_state = agent.init(init_key)
    num_seeds = len(seed_keys)
    buffer = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (num_seeds, *x.shape)).copy(), offline
    )
    batched_eval = evaluation.make_batched_evaluate_policy(
        eval_config, env, getattr(agent, "make_rollout", make_rollout)
    )
    for step in range(iterations + 1):
        if step > 0:
            key, update_key = vsplit(key)
            agent_state = agent.update(
                agent_state,
                Experience(
                    buffer,
                    size=offline.obs.shape[0],
                    step=step,
                    latest=None,
                    rollout=step - 1,
                ),
                update_key,
            )
        key, eval_keys = vsplit(key)
        policy = agent.eval_policy(agent_state)
        log_eval(loggers, batched_eval, policy, env_params, eval_keys, step)
    return agent_state, iterations
