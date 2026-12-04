"""
Tests for the nonlinear (EKF / monte-carlo) code paths: measure-functions (sigmoid), nonlinear processes
(SaturatedLinearModel), and the BinomialFilter. (The EKF jacobian -- vs. autograd -- is tested in
test_kalman_filter.py.) Where possible, results are compared to an independent ground-truth
(autograd jacobians; gauss-hermite quadrature of exact marginal likelihoods). Monte-carlo noise is pinned with seeded
`FixedWhiteNoise`, so these tests are deterministic.
"""
import math
import warnings
from typing import Optional

import numpy as np
import pytest
import torch
from scipy import stats
from torch.distributions import Binomial

from torchcast.internals.monte_carlo import FixedWhiteNoise
from torchcast.kalman_filter import KalmanFilter, BinomialFilter
from torchcast.process import LocalLevel, SaturatedLinearModel
from torchcast.mixture import MixtureModel
from torchcast.mixture.component import MixtureComponent
from torchcast.state_space.transforms import LogTransform


def _white_noise(num_samples: int, seed: int = 0) -> FixedWhiteNoise:
    return FixedWhiteNoise(num_samples, random_state=np.random.RandomState(seed))


def _gauss_hermite_expectation(fun, mean: torch.Tensor, var: torch.Tensor, num_nodes: int = 200) -> torch.Tensor:
    """E[fun(Z)] for Z ~ N(mean, var), elementwise, with high-order quadrature."""
    x, w = np.polynomial.hermite.hermgauss(num_nodes)
    x = torch.as_tensor(x, dtype=torch.float64)
    w = torch.as_tensor(w / math.sqrt(math.pi), dtype=torch.float64)
    nodes = mean.double().unsqueeze(-1) + (2 * var.double()).sqrt().unsqueeze(-1) * x
    return (w * fun(nodes)).sum(-1)


def _linear_moments(pred, measure_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    For a model whose only nonlinearity is a measure-function, the pre-function measured mean (``H @ state``) is
    gaussian: return its mean and variance for each group*time.
    """
    mm = pred.measurement_model_flat
    H = mm._get_linear_measure_mat(0)
    mean = (H @ pred.state_means_flat.unsqueeze(-1)).squeeze(-1)[:, measure_idx]
    var = (H @ pred.state_covs_flat @ H.transpose(-1, -2))[:, measure_idx, measure_idx]
    return mean, var


@torch.no_grad()
def test_saturated_measured_mean_formula():
    torch.manual_seed(0)
    process = SaturatedLinearModel(id='slm', predictors=['a', 'b'])
    X = torch.randn(5, 1, 2)
    cache = process.prepare_measurement_cache(X=X)
    mean = torch.randn(5, 3)  # coefficients for a, b; then the ceiling
    measured = process.get_measured_mean(mean, time=0, cache=cache)
    yhat = (X[:, 0] * mean[:, :2]).sum(-1)
    ceiling = mean[:, 2]
    # the measurement function should: equal yhat far below the ceiling, and approach the ceiling far above it:
    far_below = process.get_measured_mean(
        torch.cat([mean[:, :2], (yhat + 50).unsqueeze(-1)], -1), time=0, cache=cache
    )
    assert torch.allclose(far_below, yhat, atol=1e-3)
    far_above = process.get_measured_mean(
        torch.cat([mean[:, :2], (yhat - 50).unsqueeze(-1)], -1), time=0, cache=cache
    )
    assert torch.allclose(far_above, yhat - 50, atol=1e-2)
    # and never exceed min(yhat, ceiling) by much / never exceed yhat:
    assert (measured <= yhat + 1e-6).all()


@torch.no_grad()
def test_sigmoid_mc_log_prob_matches_quadrature():
    """
    With a sigmoid measure-function and gaussian likelihood, the marginal likelihood is
    ``E[N(y; sigmoid(Z), R)]`` over the (gaussian) pre-sigmoid measured mean ``Z``.
    """
    torch.manual_seed(0)
    kf = KalmanFilter(processes=[LocalLevel(id='level')], measures=['y'], measure_funs={'y': 'sigmoid'})
    kf.mc_sampling = _white_noise(20_000)
    y = torch.rand(3, 8, 1) * .6 + .2
    pred = kf(y)
    lp = pred.log_prob(y).reshape(-1).double()

    z_mean, z_var = _linear_moments(pred, 0)
    r = pred.measure_covs_flat[:, 0, 0].double()
    obs = y.reshape(-1).double()

    def density(z):
        mu = torch.sigmoid(z.clamp(-8, 8))
        return torch.exp(-.5 * (obs.unsqueeze(-1) - mu) ** 2 / r.unsqueeze(-1)) / (2 * math.pi * r.unsqueeze(-1)).sqrt()

    exact = _gauss_hermite_expectation(density, z_mean, z_var).log()
    assert torch.allclose(lp, exact, atol=.005)


@pytest.mark.parametrize("observed_counts", [True, False])
@torch.no_grad()
def test_binomial_mc_log_prob_matches_quadrature(observed_counts: bool):
    torch.manual_seed(0)
    num_obs = 5
    bf = BinomialFilter(
        processes=[LocalLevel(id='level')], measures=['y'], observed_counts=observed_counts,
        do_post_hoc_correction='none'
    )
    bf.mc_sampling = _white_noise(20_000)
    counts = torch.randint(0, num_obs + 1, (3, 8, 1)).float()
    y = counts if observed_counts else counts / num_obs
    pred = bf(y, num_obs=num_obs)
    lp = pred.log_prob(y).reshape(-1).double()

    z_mean, z_var = _linear_moments(pred, 0)
    k = counts.reshape(-1).double()

    def lik(z):
        p = torch.sigmoid(z.clamp(-8, 8))
        return Binomial(total_count=num_obs, probs=p).log_prob(k.unsqueeze(-1)).exp()

    exact = _gauss_hermite_expectation(lik, z_mean, z_var).log()
    # (monte-carlo error with 20k samples is ~.003 here -- confirmed to shrink with more samples, i.e. not a bias)
    assert torch.allclose(lp, exact, atol=.015)
    assert abs((lp - exact).mean()) < .005


@torch.no_grad()
def test_binomial_counts_vs_proportions():
    """The same data as counts (observed_counts=True) or proportions (observed_counts=False) is the same model."""
    torch.manual_seed(0)
    num_obs = 4
    counts = torch.randint(0, num_obs + 1, (3, 10, 1)).float()
    counts[0, 4] = float('nan')

    preds = {}
    for observed_counts in (True, False):
        torch.manual_seed(1)
        bf = BinomialFilter(
            processes=[LocalLevel(id='level')],
            measures=['y'],
            observed_counts=observed_counts,
            do_post_hoc_correction='num_obs'
        )
        bf.mc_sampling = _white_noise(500)
        y = counts if observed_counts else counts / num_obs
        preds[observed_counts] = (bf(y, num_obs=num_obs), y)
    (p_counts, y_counts), (p_props, y_props) = preds[True], preds[False]
    assert torch.allclose(p_counts.state_means, p_props.state_means)
    assert torch.allclose(p_counts.state_covs, p_props.state_covs)
    assert torch.allclose(p_counts.log_prob(y_counts), p_props.log_prob(y_props), atol=1e-5)
    df_counts = p_counts.to_dataframe(use_map=True)
    df_props = p_props.to_dataframe(use_map=True)
    assert np.allclose(df_counts['mean'].values, df_props['mean'].values)


@torch.no_grad()
def test_binomial_update_adds_binomial_variance():
    torch.manual_seed(0)
    bf = BinomialFilter(
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in ['visit', 'spend']],
        measures=['visit', 'spend'],
        binary_measures=['visit'],
        observed_counts=False,
        do_post_hoc_correction='none',
    )
    measured_mean = torch.tensor([[.2, 1.], [.7, 2.]])
    measure_cov = torch.diag_embed(torch.tensor([[0., .5], [0., .5]]))
    num_obs = torch.tensor([[1.], [3.]])
    input = torch.tensor([[1., 1.5], [0., 2.5]])
    _, mm_out, mcov_out = bf._prepare_update(
        input=input, measured_mean=measured_mean, measure_cov=measure_cov, num_obs=num_obs, binary_idx=[0]
    )
    expected = measured_mean[:, 0] * (1 - measured_mean[:, 0]) / num_obs[:, 0]
    assert torch.allclose(mcov_out[:, 0, 0], expected)
    assert torch.allclose(mcov_out[:, 1, 1], measure_cov[:, 1, 1])  # gaussian measure unchanged
    assert torch.allclose(mm_out, measured_mean)  # no post-hoc correction


@torch.no_grad()
def test_mc_predictions_match_quadrature():
    """
    For a sigmoid measure-function with gaussian likelihood, the monte-carlo mean (use_map=False) should be
    E[sigmoid(Z)], and the interval-bounds should be quantiles of sigmoid(Z) + noise.
    """
    torch.manual_seed(0)
    kf = KalmanFilter(processes=[LocalLevel(id='level')], measures=['y'], measure_funs={'y': 'sigmoid'})
    # small measurement-noise, so that the monte-carlo error in the mean is dominated by the (pinned) state samples:
    kf.measure_covariance.cholesky_log_diag.fill_(math.log(.05))
    kf.mc_sampling = _white_noise(50)  # (only for the log-prob; outputs use `num_samples`)
    y = torch.rand(3, 8, 1) * .6 + .2
    pred = kf(y)
    df = pred.to_dataframe(conf=.9, use_map=False, num_samples=20_000)

    z_mean, z_var = _linear_moments(pred, 0)
    r = pred.measure_covs_flat[:, 0, 0].double()
    expected_mean = _gauss_hermite_expectation(lambda z: torch.sigmoid(z.clamp(-8, 8)), z_mean, z_var)
    assert np.allclose(df['mean'].values, expected_mean.numpy(), atol=.003)

    def cdf_at(q):
        q = torch.as_tensor(q, dtype=torch.float64).unsqueeze(-1)
        return _gauss_hermite_expectation(
            lambda z: torch.special.ndtr((q - torch.sigmoid(z.clamp(-8, 8))) / r.unsqueeze(-1).sqrt()), z_mean, z_var
        )

    # (~5 standard-errors for a sample-quantile's coverage with 20k samples)
    assert np.allclose(cdf_at(df['lower'].values).numpy(), .05, atol=.01)
    assert np.allclose(cdf_at(df['upper'].values).numpy(), .95, atol=.01)


@torch.no_grad()
def test_binomial_log_prob_with_missing_binary():
    """Rows where the binary measure is missing get the (exact) gaussian log-prob of the other measure."""
    torch.manual_seed(0)
    visit = (torch.rand(3, 10) > .4).float()
    spend = torch.randn(3, 10).cumsum(1) * .3 + 2
    visit[:, 5] = float('nan')
    bf = BinomialFilter(
        do_post_hoc_correction='num_obs',
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in ['visit', 'spend']],
        measures=['visit', 'spend'],
        binary_measures=['visit'],
    )
    bf.mc_sampling = _white_noise(500)
    y = torch.stack([visit, spend], -1)
    pred = bf(y)
    lp = pred.log_prob(y)[:, 5]

    H = pred.measurement_model_flat._get_linear_measure_mat(0)
    rows = torch.arange(pred.num_groups) * pred.num_timesteps + 5
    mean = (H @ pred.state_means_flat.unsqueeze(-1)).squeeze(-1)[rows, 1]
    var = (H @ pred.state_covs_flat @ H.transpose(-1, -2))[rows, 1, 1] + pred.measure_covs_flat[rows, 1, 1]
    expected = torch.distributions.Normal(mean, var.sqrt()).log_prob(spend[:, 5])
    assert torch.allclose(lp, expected, atol=1e-5)


def test_binomial_fit_recovers_probability():
    torch.manual_seed(0)
    true_prob = .25
    y = (torch.rand(30, 40, 1) < true_prob).float()
    bf = BinomialFilter(do_post_hoc_correction='num_obs', processes=[LocalLevel(id='level')], measures=['y'])
    bf.mc_sampling = _white_noise(100)
    bf.fit(y, stopping={'max_iter': 15}, verbose=0)
    with torch.no_grad():
        pred = bf(y)
        mean_prob = pred.means[:, -10:, 0].mean().item()
    assert abs(mean_prob - true_prob) < .05


def test_mc_sampling_seeded_by_torch():
    """
    A model's default monte-carlo noise (for the log-prob) is seeded from ``torch.initial_seed()``, so
    ``torch.manual_seed()`` before creating the model makes a fit reproducible.
    """
    noise = lambda: FixedWhiteNoise(20)(3, torch.float32, torch.device('cpu'))
    torch.manual_seed(1)
    a = noise()
    torch.manual_seed(1)
    torch.rand(10)  # (it doesn't depend on torch's random state, only on the seed)
    assert torch.equal(noise(), a)
    torch.manual_seed(2)
    assert not torch.equal(noise(), a)

    y = (torch.rand(10, 20, 1) < .3).float()

    def fit(seed: int) -> dict:
        torch.manual_seed(seed)
        bf = BinomialFilter(processes=[LocalLevel(id='level')], measures=['y'])
        bf.mc_sampling = 50
        bf.fit(y, stopping={'max_iter': 3}, verbose=0)
        return {k: v.clone() for k, v in bf.state_dict().items() if torch.is_tensor(v)}

    fit1, fit1_again, fit2 = fit(1), fit(1), fit(2)
    assert all(torch.equal(fit1[k], fit1_again[k]) for k in fit1)
    assert any(not torch.equal(fit1[k], fit2[k]) for k in fit1)


# mixture components on measures with a nonlinear measurement --------------------------------------------------------

# the 'low' component: an offset from the standard regime's (sigmoid) mean, with extra noise
_COMPONENT_OFFSET, _COMPONENT_SD = -.4, .03
_LOW_VALUE = .1


def _sigmoid_mixture_kf(num_samples: int = 20_000, process_var_multi: Optional[float] = None) -> KalmanFilter:
    """
    A sigmoid measure-function with gaussian likelihood, plus a 'low' mixture component.

    :param process_var_multi: If set, the process-variance (relative to the measure-variance) -- e.g. large enough
     that the sigmoid's nonlinearity matters (vs. the linearized approximation).
    """
    kf = KalmanFilter(
        processes=[LocalLevel(id='level')],
        measures=['y'],
        measure_funs={'y': 'sigmoid'},
        mixture=[MixtureComponent(measure='y', offset_init=_COMPONENT_OFFSET, prob_init=.2, id='low')],
    )
    with torch.no_grad():
        kf.measure_covariance.cholesky_log_diag.fill_(math.log(.05))
        if process_var_multi is not None:
            kf.process_covariance.cholesky_log_diag.fill_(math.log(process_var_multi))
        kf.mixture.components[0]._log_extra_std.fill_(math.log(_COMPONENT_SD))
    kf.mc_sampling = _white_noise(num_samples)
    return kf


def _sigmoid_mixture_data(low: float = .2, high: float = .8) -> torch.Tensor:
    torch.manual_seed(0)
    y = torch.rand(3, 8, 1) * (high - low) + low
    y[torch.rand(3, 8) < .2] = _LOW_VALUE
    return y


@torch.no_grad()
def test_mixture_nonlinear_log_prob_matches_quadrature():
    """
    The marginal likelihood is ``P(standard) * E[N(y; sigmoid(Z), R)] + P(low) * E[N(y; sigmoid(Z) + mu, R + sigma^2)]``,
    using the combo-prior at each timestep.

    (With default state-uncertainty: the monte-carlo log-prob converges slowly when the measurement-noise is small
    relative to the spread of the sampled means, so this tests the mixture logic rather than monte-carlo efficiency.)
    """
    kf = _sigmoid_mixture_kf()
    y = _sigmoid_mixture_data()
    pred = kf(y)
    lp = pred.log_prob(y).reshape(-1).double()

    z_mean, z_var = _linear_moments(pred, 0)
    r = pred.measure_covs_flat[:, 0, 0].double()
    obs = y.reshape(-1).double()
    probs = pred.combo_probs.reshape(-1, 2).double()  # combos: (standard, low)

    def density(z, offset=0., var=r):
        mu = torch.sigmoid(z.clamp(-8, 8)) + offset
        return torch.exp(-.5 * (obs.unsqueeze(-1) - mu) ** 2 / var.unsqueeze(-1)) / (2 * math.pi * var.unsqueeze(-1)).sqrt()

    standard_lik = _gauss_hermite_expectation(density, z_mean, z_var)
    component_lik = _gauss_hermite_expectation(
        lambda z: density(z, offset=_COMPONENT_OFFSET, var=r + _COMPONENT_SD ** 2), z_mean, z_var
    )
    exact = (probs[:, 0] * standard_lik + probs[:, 1] * component_lik).log()
    # (monte-carlo error; confirmed to shrink at ~1/sqrt(num_samples), i.e. not a bias)
    assert torch.allclose(lp, exact, atol=.01)
    assert (lp - exact).abs().mean() < .003

    # and it's differentiable wrt the component's params:
    with torch.enable_grad():
        pred = kf(y)
        pred.log_prob(y).sum().backward()
    component = kf.mixture.components[0]
    for param in (component.offset, component._log_extra_std, component.logit):
        assert param.grad is not None and param.grad.abs() > 0


@torch.no_grad()
def test_mixture_nonlinear_predictions_match_quadrature():
    """
    Means: ``E[sigmoid(Z)] + P(low) * mu`` (the component is an offset). Intervals: quantiles of the mixture of
    ``sigmoid(Z) + noise`` and ``sigmoid(Z) + mu + noise'`` (with the component's extra variance). With
    ``use_map=True``, ``E[sigmoid(Z)]`` is replaced by ``sigmoid(E[Z])``.
    """
    # (enough state-uncertainty that the nonlinearity matters -- the linearized mean/intervals fail this test)
    kf = _sigmoid_mixture_kf(process_var_multi=5.)
    y = _sigmoid_mixture_data(.7, .9)  # (away from sigmoid(0), where the sigmoid is ~linear)
    pred = kf(y, out_timesteps=14)  # (forecasts, so the state-uncertainty grows)

    z_mean, z_var = _linear_moments(pred, 0)
    r = pred.measure_covs_flat[:, 0, 0].double()
    probs = pred.combo_probs.reshape(-1, 2).double()
    standard_mean = _gauss_hermite_expectation(lambda z: torch.sigmoid(z.clamp(-8, 8)), z_mean, z_var)
    expected_mean = standard_mean + probs[:, 1] * _COMPONENT_OFFSET

    # (`.means` uses the default 1000 samples, rounded up to 1024 -- the same draws as `get_means()`. with quasi-monte-
    # carlo, that's well within this tolerance; plain monte-carlo needs over 20x as many samples for it)
    assert torch.equal(pred.means, pred.get_means(use_map=False))
    assert np.allclose(pred.means[..., 0].reshape(-1).numpy(), expected_mean.numpy(), atol=5e-4)

    # (4096 samples, for the intervals' tolerance below: ~4x the coverage-error of these draws -- plain monte-carlo
    # needs ~20k)
    num_samples = 4096
    df = pred.to_dataframe(conf=.9, use_map=False, num_samples=num_samples)
    assert np.allclose(df['mean'].values, expected_mean.numpy(), atol=5e-4)

    def cdf_at(q):
        q = torch.as_tensor(q, dtype=torch.float64)
        standard = _gauss_hermite_expectation(
            lambda z: torch.special.ndtr((q.unsqueeze(-1) - torch.sigmoid(z.clamp(-8, 8))) / r.unsqueeze(-1).sqrt()),
            z_mean, z_var
        )
        component = _gauss_hermite_expectation(
            lambda z: torch.special.ndtr(
                (q.unsqueeze(-1) - torch.sigmoid(z.clamp(-8, 8)) - _COMPONENT_OFFSET) /
                (r.unsqueeze(-1) + _COMPONENT_SD ** 2).sqrt()
            ),
            z_mean, z_var
        )
        return probs[:, 0] * standard + probs[:, 1] * component

    assert np.allclose(cdf_at(df['lower'].values).numpy(), .05, atol=.01)
    assert np.allclose(cdf_at(df['upper'].values).numpy(), .95, atol=.01)

    df_map = pred.to_dataframe(conf=.9, use_map=True, num_samples=num_samples)
    map_mean = torch.sigmoid(z_mean.double()) + probs[:, 1] * _COMPONENT_OFFSET
    assert np.allclose(df_map['mean'].values, map_mean.numpy(), atol=1e-5)
    assert np.allclose(df_map['lower'].values, df['lower'].values)

    # with a transform, the draws are back-transformed (so the mean is E[exp(Y)] under the mixture):
    df_exp = pred.to_dataframe(conf=.9, transform=LogTransform(), use_map=False, num_samples=num_samples)
    standard_exp = _gauss_hermite_expectation(lambda z: torch.exp(torch.sigmoid(z.clamp(-8, 8))), z_mean, z_var)
    expected_exp = standard_exp * (
        probs[:, 0] * torch.exp(r / 2) +
        probs[:, 1] * torch.exp(_COMPONENT_OFFSET + (r + _COMPONENT_SD ** 2) / 2)
    )
    assert np.allclose(df_exp['mean'].values, expected_exp.numpy(), atol=.001)
    assert np.allclose(df_exp['lower'].values, np.exp(df['lower'].values), rtol=1e-5)

    # ... with `use_map`, the measure is treated as linear, with the linearized moments: per regime, the lognormal
    # mean exp(m + v/2), with m = sigmoid(z_mean) (+ offset) and v = sigmoid'(z_mean)^2 * z_var + r (+ component var):
    p_map = torch.sigmoid(z_mean.double())
    lin_var = (p_map * (1 - p_map)) ** 2 * z_var.double() + r
    expected_map_exp = (
        probs[:, 0] * torch.exp(p_map + lin_var / 2) +
        probs[:, 1] * torch.exp(p_map + _COMPONENT_OFFSET + (lin_var + _COMPONENT_SD ** 2) / 2)
    )
    df_map_exp = pred.to_dataframe(conf=.9, transform=LogTransform(), use_map=True, num_samples=num_samples)
    assert np.allclose(df_map_exp['mean'].values, expected_map_exp.numpy(), rtol=1e-4)
    assert np.array_equal(df_map_exp['lower'].values, df_exp['lower'].values)  # (intervals: monte-carlo either way)
    # ... and `bias_adjust=0` gives the plug-in exp(MAP):
    df_plugin = pred.to_dataframe(conf=False, transform=LogTransform(bias_adjust=0), use_map=True)
    expected_plugin = probs[:, 0] * torch.exp(p_map) + probs[:, 1] * torch.exp(p_map + _COMPONENT_OFFSET)
    assert np.allclose(df_plugin['mean'].values, expected_plugin.numpy(), rtol=1e-4)

    # the transform's noise-distribution is used for every regime, each with its own variance: here, a single node at
    # -10 (standard-deviations), so each regime's back-transformed mean is
    # E[exp(sigmoid(Z))] * exp(offset - 10 * sqrt(R + extra_var)):
    from torchcast.state_space import SmearingTransform
    smear = SmearingTransform(LogTransform(), torch.tensor([-10.]))
    df_smear = pred.to_dataframe(conf=.9, transform=smear, use_map=False)
    expected_smear = standard_exp * (
        probs[:, 0] * torch.exp(-10 * r.sqrt()) +
        probs[:, 1] * torch.exp(_COMPONENT_OFFSET - 10 * (r + _COMPONENT_SD ** 2).sqrt())
    )
    assert np.allclose(df_smear['mean'].values, expected_smear.numpy(), atol=.005)


@torch.no_grad()
def test_mixture_nonlinear_get_mixture_warns():
    kf = _sigmoid_mixture_kf(num_samples=100)
    y = _sigmoid_mixture_data()
    pred = kf(y)
    with pytest.warns(UserWarning, match="linearized"):
        mixture = pred.get_mixture('y')
    # the regime-probabilities are exact:
    assert torch.allclose(mixture.probs, pred.combo_probs)
    with pytest.warns(UserWarning, match="linearized"):
        pred._get_regime_combos()


def test_binomial_mixture_with_nonlinear_process():
    """
    The motivating use-case: a binary 'visit' measure, plus a 'spend' measure (missing when there's no visit) with a
    saturating (nonlinear) process and a mixture component for low-spend visits.
    """
    torch.manual_seed(0)
    num_groups, num_times = 4, 15
    X = torch.randn(num_groups, num_times, 2)
    visit = (torch.rand(num_groups, num_times) > .4).float()
    spend = torch.randn(num_groups, num_times).cumsum(1) * .2 + 3.
    spend[torch.rand(num_groups, num_times) > .85] = -1.
    spend[visit == 0] = float('nan')
    y = torch.stack([visit, spend], -1)

    bf = BinomialFilter(
        do_post_hoc_correction='num_obs',
        processes=[
            LocalLevel(id='level_visit', measure='visit'),
            LocalLevel(id='level_spend', measure='spend'),
            SaturatedLinearModel(id='slm', predictors=['a', 'b'], measure='spend'),
        ],
        measures=['visit', 'spend'],
        binary_measures=['visit'],
        mixture=MixtureModel([MixtureComponent(measure='spend', offset_init=-1., prob_init=.1, id='quick')]),
    )
    bf.mc_sampling = _white_noise(50)
    pred = bf(y, X=X)
    lp = pred.log_prob(y)
    assert torch.isfinite(lp).all()
    lp.sum().backward()
    assert bf.mixture.components[0].offset.grad.abs() > 0

    with torch.no_grad():
        df = pred.to_dataframe(conf=.9, transform={'spend': LogTransform()})
    assert np.isfinite(df[['mean', 'lower', 'upper']].values).all()

    bf.zero_grad()
    bf.fit(y, X=X, stopping={'max_iter': 3}, verbose=0)


@torch.no_grad()
def test_mc_mvnorm_log_prob():
    from torchcast.state_space.predictions import _mc_mvnorm_log_prob

    torch.manual_seed(0)
    for d in (1, 3):
        A = torch.randn(5, d, d)
        cov = A @ A.transpose(-1, -2) + torch.eye(d)
        resid = torch.randn(7, 5, d)
        expected = torch.distributions.MultivariateNormal(torch.zeros(d), cov).log_prob(resid)
        assert torch.allclose(_mc_mvnorm_log_prob(resid, cov), expected, atol=1e-5)


@torch.no_grad()
def test_mixture_nonlinear_multivariate_negligible():
    """
    With two gaussian measures (one nonlinear, with a mixture component), a negligible component gives the same
    log-prob as no mixture -- incl. the joint (bivariate) monte-carlo likelihood of the standard regime.
    """
    torch.manual_seed(0)
    measures = ['a', 'b']
    X = torch.randn(3, 10, 2)
    y = torch.randn(3, 10, 2).cumsum(1) * .2
    y[0, 4, 1] = float('nan')

    def make(mixture):
        torch.manual_seed(1)
        kf = KalmanFilter(
            processes=[
                LocalLevel(id='level_a', measure='a'),
                LocalLevel(id='level_b', measure='b'),
                SaturatedLinearModel(id='slm', predictors=['x1', 'x2'], measure='b'),
            ],
            measures=measures,
            mixture=mixture,
        )
        kf.mc_sampling = _white_noise(200)
        return kf

    kf_mix = make([MixtureComponent(measure='b', offset_init=-3., prob_init=.1, id='low')])
    with torch.no_grad():
        kf_mix.mixture.components[0].logit.fill_(-40.)
    kf = make(None)
    kf.load_state_dict({k: v for k, v in kf_mix.state_dict().items() if not k.startswith('mixture.')})
    lp_mix = kf_mix(y, X=X).log_prob(y)
    lp = kf(y, X=X).log_prob(y)
    assert torch.allclose(lp_mix, lp, atol=1e-4)


@torch.no_grad()
def test_output_samples_separate_from_mc_sampling():
    """
    Sample-based outputs use `num_samples` draws with the predictions' seed -- not the model's `mc_sampling`, which is
    only for the log-prob. `derived` doesn't depend on whether intervals are computed.
    """
    torch.manual_seed(0)
    kf = KalmanFilter(
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in 'ab'],
        measures=['a', 'b'],
        measure_funs={'a': 'sigmoid'},
    )
    y = torch.rand(3, 8, 2) * .6 + .2
    derived = {'total': lambda s: s['a'] + s['b']}
    dfs = {}
    for mc in (50, 300):
        kf.mc_sampling = _white_noise(mc)
        pred = kf(y)
        dfs[mc] = pred.to_dataframe(conf=.9, use_map=False, derived=derived)
    for col in ('mean', 'lower', 'upper'):
        assert np.array_equal(dfs[50][col].values, dfs[300][col].values)

    df_small = pred.to_dataframe(conf=.9, use_map=False, derived=derived, num_samples=100)
    assert not np.allclose(df_small['upper'].values, dfs[50]['upper'].values)

    df_means = pred.to_dataframe(conf=False, use_map=False, derived=derived)
    assert np.array_equal(df_means['mean'].values, dfs[50]['mean'].values)


def _make_binomial(**kwargs):
    from torchcast.kalman_filter import BinomialFilter
    return BinomialFilter(processes=[LocalLevel(id='level')], measures=['y'], **kwargs)


def test_post_hoc_correction_modes():
    # booleans are deprecated aliases:
    # (``True`` keeps its previous behavior, rather than becoming the new default, 'auto')
    with pytest.warns(FutureWarning, match="``do_post_hoc_correction=True`` is deprecated; use ``'num_obs'``"):
        assert _make_binomial(do_post_hoc_correction=True).post_hoc_correction == 'num_obs'
    with pytest.warns(FutureWarning, match="``do_post_hoc_correction=False`` is deprecated; use ``'none'``"):
        assert _make_binomial(do_post_hoc_correction=False).post_hoc_correction == 'none'
    assert _make_binomial().post_hoc_correction == 'auto'
    with pytest.raises(ValueError, match="should be one of"):
        _make_binomial(do_post_hoc_correction='sometimes')
    # 'static' has no slope (nothing to identify it when ``num_obs`` doesn't vary); 'num_obs' does:
    names = lambda bf: sorted(nm for nm, _ in bf.named_parameters() if 'post_correction' in nm)
    assert names(_make_binomial(do_post_hoc_correction='static')) == ['post_correction_module.bias']
    assert names(_make_binomial(do_post_hoc_correction='num_obs')) == [
        'post_correction_module.bias', 'post_correction_module.weight'
    ]
    assert names(_make_binomial(do_post_hoc_correction='none')) == []
    assert names(_make_binomial()) == []  # ('auto': not created until resolved)

    # 'auto' can't be used before it's resolved:
    y = (torch.rand(3, 10, 1) > .5).float()
    with pytest.raises(RuntimeError, match="only resolved by ``BinomialFilter.fit"):
        _make_binomial()(y)
    _make_binomial(do_post_hoc_correction='static')(y)


@pytest.mark.parametrize(
    argnames=['num_obs', 'expected'],
    argvalues=[(None, 'static'), ('constant', 'static'), ('varying', 'num_obs')]
)
def test_post_hoc_correction_auto_in_fit(num_obs, expected):
    torch.manual_seed(0)
    kwargs = {}
    if num_obs is None:  # binary data
        y = (torch.rand(3, 10, 1) > .5).float()
    else:
        n = torch.full((3, 10, 1), 5.) if num_obs == 'constant' else torch.randint(1, 10, (3, 10, 1)).float()
        y = torch.distributions.Binomial(n, probs=.3).sample()
        kwargs.update(num_obs=n, observed_counts=True)
    bf = _make_binomial(observed_counts=kwargs.pop('observed_counts', None))
    optimized = []

    def make_optimizer(params: list) -> torch.optim.Optimizer:
        optimized.extend(params)
        return torch.optim.Adam(params, lr=.01)

    bf.fit(y, optimizer=make_optimizer, stopping={'max_iter': 2}, verbose=0, **kwargs)
    assert bf.post_hoc_correction == expected
    # its parameters were created before the optimizer, so they're fitted:
    correction_params = [p for nm, p in bf.named_parameters() if 'post_correction' in nm]
    assert correction_params and all(any(p is q for q in optimized) for p in correction_params)
    bf(y, **kwargs)


def test_post_hoc_correction_kept_across_fits():
    # fitting a model whose correction is already chosen (explicitly, or by an earlier fit) keeps it
    torch.manual_seed(0)
    y = (torch.rand(3, 10, 1) > .5).float()
    for mode in ('static', 'num_obs', 'auto'):
        bf = _make_binomial(do_post_hoc_correction=mode)
        bf.fit(y, stopping={'max_iter': 1}, verbose=0)
        module = bf.post_correction_module
        assert module is not None
        bf.fit(y, stopping={'max_iter': 1}, verbose=0, set_initial_values=False)
        assert bf.post_correction_module is module


def test_post_hoc_correction_loading():
    import pickle
    torch.manual_seed(0)
    y = (torch.rand(3, 10, 1) > .5).float()
    for mode in ('none', 'static', 'num_obs'):
        saved = _make_binomial(do_post_hoc_correction=mode)
        with torch.no_grad():
            expected = saved(y).means
        # a model created with the default ('auto') matches the saved parameters:
        loaded = _make_binomial()
        loaded.load_state_dict(saved.state_dict())
        assert loaded.post_hoc_correction == mode
        with torch.no_grad():
            torch.testing.assert_close(loaded(y).means, expected)
    # the deprecated ``True`` (= 'num_obs') loads what it saved before 2.0, a correction with a slope:
    saved = _make_binomial(do_post_hoc_correction='num_obs')
    with pytest.warns(FutureWarning):
        loaded = _make_binomial(do_post_hoc_correction=True)
    loaded.load_state_dict(saved.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(loaded(y).means, saved(y).means)
    # an explicit mismatch raises:
    with pytest.raises(RuntimeError, match="saved with 'num_obs'"):
        _make_binomial(do_post_hoc_correction='static').load_state_dict(
            _make_binomial(do_post_hoc_correction='num_obs').state_dict()
        )
    # pickled before the modes existed (the correction was a ``Linear``, i.e. 'num_obs', or absent):
    for mode in ('num_obs', 'none'):
        old = _make_binomial(do_post_hoc_correction=mode)
        del old.post_hoc_correction
        assert pickle.loads(pickle.dumps(old)).post_hoc_correction == mode
