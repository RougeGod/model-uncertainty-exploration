import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opax.utils.models import EpinetModel


def test_epinet_model_predicts_and_trains():
    """One row per epistemic index; training fits the data and leaves the prior alone."""
    model = EpinetModel(
        input_dim=3, output_dim=2, num_ensemble=4, hidden_dim=32, deterministic=True
    )
    initial = params = model.init_params(jax.random.key(0))
    opt_state = model.init_opt_state(params)
    x = jax.random.normal(jax.random.key(1), (64, 3))
    y = jnp.stack([x[:, 0] * x[:, 1], jnp.sin(x[:, 2])], axis=-1)

    prediction = model._predict(params, x)
    assert prediction.shape == (4, 64, 4)
    np.testing.assert_allclose(
        model._predict(params, x[5]), prediction[:, 5], atol=1e-5
    )
    # The indices disagree: this is the epistemic uncertainty OPAX plans with.
    assert (prediction[..., :2].std(axis=0) > 0).all()

    def mse(params):
        return jnp.mean((model._predict(params, x)[..., :2].mean(axis=0) - y) ** 2)

    for _ in range(300):
        params, opt_state, _, _ = model._train_step(params, opt_state, x, y)
    assert mse(params) < 0.5 * mse(initial)
    for fixed in ("prior", "indices"):
        chex.assert_trees_all_equal(params[fixed], initial[fixed])
    with pytest.raises(AssertionError):
        chex.assert_trees_all_equal(params["key"], initial["key"])
