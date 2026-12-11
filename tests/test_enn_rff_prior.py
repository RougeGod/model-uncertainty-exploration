import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from models.enn import TRAINABLE_PARAMS
from networks import ENN, MLPEnsemble, RFFPrior

IN, OUT, N = 4, 3, 8  # input dim, output dim, index_dim


def _prior(num_features=64, length_scale=1.0, seed=0):
    return RFFPrior(
        num_models=N,
        in_features=IN,
        hidden_features=num_features,
        out_features=OUT,
        rngs=nnx.Rngs(seed),
        length_scale=length_scale,
    )


def _xz(seed=0):
    kx, kz = jax.random.split(jax.random.key(seed))
    return jax.random.normal(kx, (IN,)), jax.random.normal(kz, (N,))


def _enn(prior_type="rff", prior_scale=2.0):
    return ENN(
        IN,
        16,
        8,
        4,
        OUT,
        N,
        num_layers=2,
        activation="silu",
        epinet_num_layers=1,
        epinet_activation="silu",
        prior_scale=prior_scale,
        epinet_prior_type=prior_type,
        epinet_rff_num_features=64,
        epinet_rff_length_scale=1.0,
        rngs=nnx.Rngs(0),
    )


def _snapshot(module):
    return [np.array(leaf) for leaf in jax.tree.leaves(nnx.state(module))]


# --- RFFPrior on its own ---


def test_rff_prior_matches_the_mlp_ensemble_contract():
    x, z = _xz()
    mlp = MLPEnsemble(N, IN, 5, OUT, rngs=nnx.Rngs(0))
    assert _prior()(x, z).shape == mlp(x, z).shape == (OUT,)


def test_rff_prior_is_the_z_weighted_sum_of_per_index_readouts():
    # Checks both einsums against an explicit loop.
    x, z = _xz()
    prior = _prior()
    phi = prior.features(x)
    readout = prior.readout[...]
    expected = sum(z[n] * (phi @ readout[n]) for n in range(N))
    assert jnp.allclose(prior(x, z), expected, atol=1e-5)


def test_rff_prior_is_linear_in_the_index():
    x, z1 = _xz(0)
    _, z2 = _xz(1)
    prior = _prior()
    assert jnp.allclose(
        prior(x, 2.0 * z1 - 3.0 * z2),
        2.0 * prior(x, z1) - 3.0 * prior(x, z2),
        atol=1e-4,
    )
    assert jnp.allclose(prior(x, jnp.zeros(N)), 0.0)


@pytest.mark.parametrize("length_scale", [0.5, 2.0])
def test_rff_features_approximate_the_rbf_kernel(length_scale):
    # Checks that length_scale is actually wired through.
    prior = _prior(num_features=8192, length_scale=length_scale)
    x, _ = _xz(0)
    x2 = x + 0.5 * jax.random.normal(jax.random.key(3), (IN,))
    # The bias column adds exactly 1 to the inner product.
    approx = prior.features(x) @ prior.features(x2) - 1.0
    exact = jnp.exp(-jnp.sum((x - x2) ** 2) / (2 * length_scale**2))
    assert jnp.abs(approx - exact) < 0.05  # RFF error is ~1/sqrt(D) ≈ 0.01


def test_rff_prior_has_no_trainable_params():
    assert not jax.tree.leaves(nnx.state(_prior(), nnx.Param))


# --- Inside the ENN ---


def test_at_init_the_epinet_output_is_the_scaled_rff_prior():
    # The learnable part's output layer starts at zero, so sample - base = prior term.
    enn = _enn(prior_scale=2.0)
    x, z = _xz()
    y, sample = enn(x, z)
    assert jnp.allclose(sample - y, 2.0 * enn.epinet.prior(x, z), atol=1e-5)


def test_training_moves_the_learnable_part_but_not_the_rff_prior():
    enn = _enn()
    optimizer = nnx.Optimizer(enn, optax.adam(1e-2), wrt=TRAINABLE_PARAMS)
    prior_before = _snapshot(enn.epinet.prior)
    learnable_before = _snapshot(enn.epinet.learnable)

    x = jax.random.normal(jax.random.key(0), (32, IN))
    z = jax.random.normal(jax.random.key(1), (N,))

    def loss_fn(enn):
        sample = nnx.vmap(lambda m, xi: m(xi, z)[1], in_axes=(None, 0))(enn, x)
        return jnp.mean((sample - 1.0) ** 2)

    for _ in range(5):
        optimizer.update(enn, nnx.grad(loss_fn)(enn))

    for before, after in zip(prior_before, _snapshot(enn.epinet.prior), strict=True):
        np.testing.assert_array_equal(before, after)
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(
            learnable_before, _snapshot(enn.epinet.learnable), strict=True
        )
    )


def test_unknown_prior_type_is_rejected():
    with pytest.raises(ValueError, match="prior_type"):
        _enn(prior_type="gp")
