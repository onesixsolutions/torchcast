import math

import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

from torchcast.kalman_filter import KalmanFilter, BinomialFilter
from torchcast.process import LocalLevel, LinearModel
from torchcast.mixture import MixtureModel
from torchcast.mixture.component import MixtureComponent
from torchcast.mixture.latent_class import LatentClass
from torchcast.mixture.class_transition import ClassTransition, StickyClassTransition
from torchcast.mixture.regime_transition import RegimeTransition, StickyTransition, StaticTransition


def _make_kf(measures, mixture_measures, **mixture_kwargs) -> KalmanFilter:
    torch.manual_seed(123)
    mixture = None
    if mixture_measures:
        mixture = MixtureModel(
            [MixtureComponent(measure=m, offset_init=-4., prob_init=.2, id=f'{m}_low') for m in mixture_measures],
            **mixture_kwargs
        )
    return KalmanFilter(
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in measures],
        measures=measures,
        mixture=mixture,
    )


def _make_y(num_groups: int = 3, num_times: int = 15, num_measures: int = 2) -> torch.Tensor:
    torch.manual_seed(1)
    y = torch.randn((num_groups, num_times, num_measures)).cumsum(1) * .3
    y[:, ::4, 0] -= 4.  # some low outliers on the first measure
    return y


def test_mixture_model_combos():
    components = [
        MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='a1'),
        MixtureComponent(measure='c', offset_init=0., prob_init=.2, id='c1'),
        MixtureComponent(measure='c', offset_init=0., prob_init=.2, id='c2'),
    ]
    rm = MixtureModel(components)
    assert rm.mixture_measures == ['a', 'c']
    assert rm.num_combos == 2 * 3
    assert all(r.is_standard for r in rm.core_combos[0])
    assert rm.get_regimes('c') == [rm.core_combos[0][1], *components[1:]]
    base_probs = rm.get_base_probs()
    assert torch.isclose(base_probs.sum(), torch.tensor(1.))
    # marginal prob of 'a' being non-standard is its prob_init (it's the only component for 'a'):
    a_weird = torch.tensor([not combo[0].is_standard for combo in rm.core_combos])
    assert torch.isclose(base_probs[a_weird].sum(), torch.tensor(.1))

    # all observed: every combo is distinguishable
    effective, mapping = rm.get_effective_combos(['a', 'b', 'c'])
    assert len(effective) == 6
    assert effective[0] == ()
    # 'c' unobserved: combos collapse onto 'a' being standard or not
    effective, mapping = rm.get_effective_combos(['a', 'b'])
    assert len(effective) == 2
    assert (mapping == a_weird.long()).all()

    # 'a' unobserved: effective combos are of 'c's regimes; offsets go to 'c's position among the observed measures
    with torch.no_grad():
        components[1].offset.fill_(3.)
    effective, _ = rm.get_effective_combos(['c', 'b'])
    assert effective == [(), ('c.c1',), ('c.c2',)]
    shift, extra_var = rm.get_combo_offsets(effective[1], ['c', 'b'], like=base_probs)
    assert torch.equal(shift, torch.tensor([3., 0.]))
    assert extra_var[0] > 0 and extra_var[1] == 0


def test_standard_regime():
    # the standard regime has no parameters (so isn't fit), but its values follow the model's dtype/device
    rm = MixtureModel([MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='a1')])
    standard = rm.get_regimes('a')[0]
    assert standard.is_standard and standard.id == '__standard__'
    assert list(rm.parameters()) == list(rm.components.parameters()) + list(rm.transition.parameters())
    assert not any('standard' in k for k in rm.state_dict())
    assert rm.double()._get_log_base_probs().dtype == torch.float64
    # the standard regime's id is reserved:
    with pytest.raises(ValueError, match='reserved'):
        MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='__standard__')


def test_mixture_model_validation():
    with pytest.raises(ValueError, match="not in `measures`"):
        KalmanFilter(
            processes=[LocalLevel(id='lvl')],
            measures=['a'],
            mixture=[MixtureComponent(measure='z', offset_init=0., prob_init=.1, id='z1')]
        )
    with pytest.raises(ValueError, match="unique ids"):
        MixtureModel([MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='x') for _ in range(2)])
    with pytest.raises(ValueError, match="combos"):
        MixtureModel(
            [MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='a1')],
            transition=StickyTransition(num_combos=3)
        )
    with pytest.raises(ValueError, match="not yet supported .* non-gaussian"):
        BinomialFilter(
            do_post_hoc_correction='num_obs',
            processes=[LocalLevel(id='lvl', measure='visit')],
            measures=['visit'],
            mixture=[MixtureComponent(measure='visit', offset_init=0., prob_init=.1, id='v1')]
        )
    # a list of components is shorthand for a MixtureModel:
    kf = KalmanFilter(
        processes=[LocalLevel(id='lvl')],
        measures=['a'],
        mixture=[MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='a1')]
    )
    assert isinstance(kf.mixture, MixtureModel) and isinstance(kf.mixture.transition, StickyTransition)


def test_sticky_transition():
    torch.manual_seed(1)
    transition = StickyTransition(num_combos=4)
    with torch.no_grad():
        transition._stay_logit.normal_()
    base_probs = torch.softmax(torch.randn(4), 0)
    T = transition.get_matrix(base_probs)
    assert torch.allclose(T.sum(-1), torch.ones(4))
    # base_probs is the stationary distribution:
    assert torch.allclose(base_probs @ T, base_probs, atol=1e-6)
    # forward matches the matrix form:
    posterior = torch.softmax(torch.randn(5, 4), -1)
    assert torch.allclose(transition(posterior, base_probs), posterior @ T, atol=1e-6)
    # no stickiness -> static mixture:
    with torch.no_grad():
        transition._stay_logit.fill_(-30.)
    assert torch.allclose(transition(posterior, base_probs), base_probs.expand(5, -1), atol=1e-6)
    assert torch.allclose(transition.initial(base_probs, 5), base_probs.expand(5, -1))


def test_custom_transition():
    class MyTransition(RegimeTransition):
        def initial(self, base_probs, num_groups):
            return base_probs.expand(num_groups, -1)

        def forward(self, posterior, base_probs):
            return posterior

    kf = _make_kf(['y'], ['y'], transition=MyTransition(num_combos=2))
    assert isinstance(kf.mixture.transition, MyTransition)


def test_parameters_registered_and_get_grads():
    kf = _make_kf(['y1', 'y2'], ['y1'])
    names = {n for n, _ in kf.named_parameters()}
    for expected in ('mixture.components.0.offset', 'mixture.components.0._log_extra_std',
                     'mixture.components.0.logit', 'mixture.transition._stay_logit'):
        assert expected in names
    assert any(k.startswith('mixture.') for k in kf.state_dict())

    y = _make_y()
    kf(y).log_prob(y).sum().backward()
    component = kf.mixture.components[0]
    for param in (component.offset, component._log_extra_std, component.logit):
        assert param.grad is not None and param.grad.abs() > 0
    assert (kf.mixture.transition._stay_logit.grad.abs() > 0).all()


@pytest.mark.parametrize("measures,mixture_measures", [
    (['y1'], ['y1']),
    (['y1', 'y2'], ['y1']),
    (['y1', 'y2'], ['y1', 'y2']),
])
@torch.no_grad()
def test_negligible_mixture_matches_kf(measures, mixture_measures):
    kf_mix = _make_kf(measures, mixture_measures)
    for component in kf_mix.mixture.components:
        component.logit.fill_(-30.)
    kf = _make_kf(measures, [])
    kf.load_state_dict({k: v for k, v in kf_mix.state_dict().items() if not k.startswith('mixture.')})

    y = _make_y(num_measures=len(measures))
    y[0, 3:6, 0] = float('nan')
    y[1, 7, -1] = float('nan')
    pred_mix, pred = kf_mix(y), kf(y)
    assert torch.allclose(pred_mix.state_means, pred.state_means, atol=1e-5)
    assert torch.allclose(pred_mix.state_covs, pred.state_covs, atol=1e-5)
    assert torch.allclose(pred_mix.log_prob(y), pred.log_prob(y), atol=1e-4)


@torch.no_grad()
def test_update_step_univariate():
    kf = _make_kf(['y'], ['y'])
    component = kf.mixture.components[0]
    prob = .2

    mean = torch.tensor([[1.0]])
    cov = torch.tensor([[[.5]]])
    H = torch.tensor([[[1.0]]])
    R = torch.tensor([[[.3]]])
    for obs in (1.2, -3.5):
        input = torch.tensor([[obs]])
        state = kf._update_step(
            input=input, mean=mean, cov=cov, measured_mean=mean, measure_mat=H, measure_cov=R,
            combo_prior=kf.mixture.get_base_probs().expand(1, -1),
        )

        # by hand: the standard regime is the usual update; the component's regime is an update with the residual
        # offset by the component's mean, and the component's variance added to the measurement-noise.
        S_n = cov + R
        K_n = cov / S_n
        mean_n = mean + K_n * (obs - mean)
        cov_n = (1 - K_n) * cov
        S_w = cov + R + component.extra_var
        K_w = cov / S_w
        mean_w = mean + K_w * (obs - mean - component.offset)
        cov_w = (1 - K_w) * cov
        lik_n = Normal(mean, S_n.sqrt()).log_prob(input).exp()
        lik_w = Normal(mean + component.offset, S_w.sqrt()).log_prob(input).exp()
        w_w = prob * lik_w / (prob * lik_w + (1 - prob) * lik_n)
        w_n = 1 - w_w
        expected_mean = w_n * mean_n + w_w * mean_w
        expected_cov = w_n * (cov_n + (mean_n - expected_mean) ** 2) + w_w * (cov_w + (mean_w - expected_mean) ** 2)

        assert torch.allclose(state.combo_probs[:, 1], w_w.view(1), atol=1e-6)
        assert torch.allclose(state.mean, expected_mean.view(1, 1), atol=1e-6)
        assert torch.allclose(state.cov, expected_cov.view(1, 1, 1), atol=1e-6)


@torch.no_grad()
@pytest.mark.parametrize('update_weight', [1., .5, 0.])
def test_update_weight_univariate(update_weight: float):
    # a component's update-weight scales its regime's kalman gain, without changing the posterior over regimes:
    kf = _make_kf(['y'], ['y'])
    component = kf.mixture.components[0]
    component.update_weight = update_weight
    prob = .2

    mean = torch.tensor([[1.0]])
    cov = torch.tensor([[[.5]]])
    H = torch.tensor([[[1.0]]])
    R = torch.tensor([[[.3]]])
    for obs in (1.2, -3.5):
        input = torch.tensor([[obs]])
        state = kf._update_step(
            input=input, mean=mean, cov=cov, measured_mean=mean, measure_mat=H, measure_cov=R,
            combo_prior=kf.mixture.get_base_probs().expand(1, -1),
        )
        S_n = cov + R
        K_n = cov / S_n
        mean_n = mean + K_n * (obs - mean)
        cov_n = (1 - K_n) * cov
        S_w = cov + R + component.extra_var
        K_w = update_weight * cov / S_w
        mean_w = mean + K_w * (obs - mean - component.offset)
        cov_w = (1 - K_w) * cov
        lik_n = Normal(mean, S_n.sqrt()).log_prob(input).exp()
        lik_w = Normal(mean + component.offset, S_w.sqrt()).log_prob(input).exp()
        w_w = prob * lik_w / (prob * lik_w + (1 - prob) * lik_n)
        w_n = 1 - w_w
        expected_mean = w_n * mean_n + w_w * mean_w
        expected_cov = w_n * (cov_n + (mean_n - expected_mean) ** 2) + w_w * (cov_w + (mean_w - expected_mean) ** 2)

        assert torch.allclose(state.combo_probs[:, 1], w_w.view(1), atol=1e-6)
        assert torch.allclose(state.mean, expected_mean.view(1, 1), atol=1e-5)
        assert torch.allclose(state.cov, expected_cov.view(1, 1, 1), atol=1e-5)


@torch.no_grad()
def test_update_weight_zero_with_correlated_measures():
    # with two measures and correlated noise, a weight of 0 on one measure's regime gives the update from the other
    # measure alone (not no update): the limit of inflating its innovation-variance is dropping it
    kf = _make_kf(['y1', 'y2'], ['y1'])
    kf.mixture.components[0].update_weight = 0.
    mean = torch.tensor([[1.0, -.5]])
    cov = torch.tensor([[[.5, .2], [.2, .4]]])
    H = torch.eye(2).unsqueeze(0)
    R = torch.tensor([[[.3, .15], [.15, .25]]])
    input = torch.tensor([[-3.0, .4]])
    state = kf._update_step(
        input=input, mean=mean, cov=cov, measured_mean=mean, measure_mat=H, measure_cov=R,
        combo_prior=torch.tensor([[0., 1.]]),  # (certain that y1 is in the component's regime)
    )
    # the update from y2 alone:
    H2 = H[:, 1:]
    S2 = H2 @ cov @ H2.transpose(-1, -2) + R[:, 1:, 1:]
    K2 = cov @ H2.transpose(-1, -2) / S2
    expected_mean = mean + (K2 @ (input[:, 1:] - mean[:, 1:]).unsqueeze(-1)).squeeze(-1)
    expected_cov = cov - K2 @ H2 @ cov
    assert torch.allclose(state.combo_probs, torch.tensor([[0., 1.]]), atol=1e-6)
    assert torch.allclose(state.mean, expected_mean, atol=1e-5)
    assert torch.allclose(state.cov, expected_cov, atol=1e-5)
    # (and it isn't the prior: y2 still moved both states, through their covariance)
    assert not torch.allclose(state.mean, mean, atol=1e-2)


def test_update_weight_validation_and_old_pickles():
    with pytest.raises(ValueError, match='update_weight'):
        MixtureComponent(measure='y', offset_init=-4., prob_init=.2, id='low', update_weight=1.5)
    # a component pickled before update weights existed updates fully:
    kf = _make_kf(['y'], ['y'])
    del kf.mixture.components[0].update_weight
    assert kf.mixture.get_combo_update_weights(('y.y_low',), ['y'], like=torch.zeros(1)) is None
    with torch.no_grad():
        pred = kf(_make_y(num_measures=1))
    assert torch.isfinite(pred.means).all()
    # (and a weight of 0 runs end to end too)
    kf.mixture.components[0].update_weight = 0.
    with torch.no_grad():
        assert torch.isfinite(kf(_make_y(num_measures=1)).means).all()


@torch.no_grad()
def test_update_weight_zero_stops_the_ratchet():
    # a series that steps down from 4 to 0, with a component offset of -4: once the state is above 0, each 0 is
    # plausible as the component's regime at a higher state, and that reading pulls the state up, so with full
    # updates the state climbs instead of following the data down. With update_weight=0, only the standard
    # reading moves the state, and it follows the data.
    y = torch.zeros((1, 80, 1))
    y[:, :8] = 4.
    final = {}
    for update_weight in (1., 0.):
        kf = _make_kf(['y'], ['y'])
        kf.mixture.components[0].update_weight = update_weight
        means = kf(y).means[0, :, 0]
        final[update_weight] = means[-1].item()
        if update_weight == 1.:
            assert final[1.] > means[7].item()  # (it rose after the data stepped down)
    assert final[1.] > 2 and abs(final[0.]) < 1


@torch.no_grad()
def test_update_step_unobserved_mixture_measure():
    kf = _make_kf(['y1', 'y2'], ['y1'])
    kf_plain = _make_kf(['y1', 'y2'], [])
    mean = torch.randn(4, 2)
    cov = torch.eye(2).expand(4, -1, -1) * .5
    # only 'y2' observed:
    kwargs = dict(
        input=torch.randn(4, 1),
        mean=mean,
        cov=cov,
        measured_mean=mean[:, [1]],
        measure_mat=torch.tensor([[[0., 1.]]]).expand(4, -1, -1),
        measure_cov=torch.full((4, 1, 1), .3),
    )
    # no fallback to the base-rates: the prior comes from forward()
    with pytest.raises(ValueError, match='combo_prior'):
        kf._update_step(**kwargs, val_idx=torch.tensor([1]))
    state = kf._update_step(**kwargs, val_idx=torch.tensor([1]), combo_prior=kf.mixture.get_base_probs().expand(4, -1))
    expected_mean, expected_cov = kf_plain._update_step(**kwargs, val_idx=torch.tensor([1]))
    assert torch.allclose(state.mean, expected_mean)
    assert torch.allclose(state.cov, expected_cov)
    # the regime is unobserved, so the posterior is the prior:
    assert torch.allclose(state.combo_probs, kf.mixture.get_base_probs().expand(4, -1))


@torch.no_grad()
def test_log_prob_brute_force():
    measures = ['y1', 'y2']
    kf = _make_kf(measures, measures)
    y = _make_y(num_measures=2)
    y[0, 5, 1] = float('nan')
    pred = kf(y)
    lp = pred.log_prob(y)

    rm = kf.mixture
    H = torch.eye(2)
    R = kf.measure_covariance({}, num_groups=1, num_times=1)[0, 0]
    for g, t in [(0, 0), (1, 4), (2, 9), (0, 5)]:
        obs = y[g, t]
        observed = (~obs.isnan()).nonzero().view(-1).tolist()
        m = pred.state_means[g, t] @ H.T
        S = H @ pred.state_covs[g, t] @ H.T + R
        total = 0.
        for combo, prob in zip(rm.core_combos, pred.combo_probs[g, t]):
            # each measure in a component's regime: offset mean, and extra variance
            offset = torch.stack([torch.tensor(0.) if c is None else c.offset for c in combo])
            extra = torch.stack([torch.tensor(0.) if c is None else c.extra_var for c in combo])
            m_c, S_c = m + offset, S + torch.diag(extra)
            lik = MultivariateNormal(m_c[observed], S_c[observed][:, observed]).log_prob(obs[observed]).exp()
            total += prob * lik
        assert math.isclose(lp[g, t].item(), math.log(total), rel_tol=1e-4)


def test_binomial_filter_with_mixture():
    """
    A binary measure (e.g. 'did they visit') plus a gaussian measure with a mixture component (e.g. 'log-spend'), where
    the gaussian measure is missing whenever the binary one is 0.
    """
    torch.manual_seed(1)
    num_groups, num_times = 4, 20
    visit = (torch.rand(num_groups, num_times) > .4).float()
    spend = torch.randn(num_groups, num_times).cumsum(1) * .2 + 3.
    spend[torch.rand(num_groups, num_times) > .85] = -1.  # quick visits
    spend[visit == 0] = float('nan')
    y = torch.stack([visit, spend], -1)

    measures = ['visit', 'spend']
    bf = BinomialFilter(
        do_post_hoc_correction='num_obs',
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in measures],
        measures=measures,
        binary_measures=['visit'],
        mixture=MixtureModel([MixtureComponent(measure='spend', offset_init=-1., prob_init=.1, id='quick')]),
    )
    bf.mc_sampling = 50
    pred = bf(y)
    lp = pred.log_prob(y)
    assert torch.isfinite(lp).all()
    lp.sum().backward()
    component = bf.mixture.components[0]
    for param in (component.offset, component._log_extra_std, component.logit):
        assert param.grad is not None and param.grad.abs() > 0

    # end-to-end training:
    bf.zero_grad()
    bf.fit(y, stopping={'max_iter': 3}, verbose=0)


@torch.no_grad()
def test_binary_measures_excluded_from_responsibilities():
    """
    Binary measures don't score the regime-combos: with a binary measure correlated (in the state) with the mixture
    measure, changing the binary observation changes the updated state, but not the combo-posterior.
    """
    bf = BinomialFilter(
        do_post_hoc_correction='num_obs',
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in ['visit', 'spend']],
        measures=['visit', 'spend'],
        binary_measures=['visit'],
        mixture=MixtureModel([MixtureComponent(measure='spend', offset_init=-1., prob_init=.1, id='quick')]),
    )
    num_groups = 3
    mean = torch.tensor([[.4, 3.]]).expand(num_groups, -1)
    kwargs = dict(
        mean=mean,
        cov=torch.tensor([[1., .8], [.8, 1.]]).expand(num_groups, -1, -1),
        measured_mean=torch.stack([torch.sigmoid(mean[:, 0]), mean[:, 1]], -1),
        measure_mat=torch.eye(2).expand(num_groups, -1, -1),
        measure_cov=torch.diag(torch.tensor([0., .3])).expand(num_groups, -1, -1),
        combo_prior=bf.mixture.get_base_probs().expand(num_groups, -1),
        num_obs=torch.ones(num_groups, 1),
        binary_idx=[0],
    )
    spend = torch.tensor([2., 1., 3.])
    no_visit = bf._update_step(input=torch.stack([torch.zeros(3), spend], -1), **kwargs)
    visit = bf._update_step(input=torch.stack([torch.ones(3), spend], -1), **kwargs)
    assert not torch.allclose(no_visit.mean, visit.mean)
    assert torch.allclose(no_visit.combo_probs, visit.combo_probs)


@torch.no_grad()
def test_no_stickiness_is_static():
    measures = ['y1', 'y2']
    kf_static = _make_kf(measures, measures, transition=StaticTransition(num_combos=4))
    kf_sticky = _make_kf(measures, measures)
    kf_sticky.load_state_dict(
        {k: v for k, v in kf_static.state_dict().items() if 'transition' not in k}, strict=False
    )
    kf_sticky.mixture.transition._stay_logit.fill_(-30.)
    y = _make_y(num_measures=2)
    y[0, 3:6, 0] = float('nan')
    pred_static, pred_sticky = kf_static(y), kf_sticky(y)
    base_probs = kf_static.mixture.get_base_probs()
    assert torch.allclose(pred_static.combo_probs, base_probs.expand_as(pred_static.combo_probs))
    assert torch.allclose(pred_sticky.combo_probs, pred_static.combo_probs, atol=1e-6)
    assert torch.allclose(pred_sticky.state_means, pred_static.state_means, atol=1e-5)
    assert torch.allclose(pred_sticky.log_prob(y), pred_static.log_prob(y), atol=1e-5)


@torch.no_grad()
def test_combo_probs_through_time():
    kf = _make_kf(['y'], ['y'])
    transition = kf.mixture.transition
    transition._stay_logit.fill_(2.)  # stay ~ .88
    base_probs = kf.mixture.get_base_probs()

    y = torch.zeros((2, 10, 1))
    y[0, 4] = -4.  # an outlier (at the component's mean) for group 0 only
    y[:, 7] = float('nan')
    pred = kf(y)
    priors = pred.combo_probs
    assert torch.allclose(priors[:, 0], base_probs.expand(2, -1))
    # after the outlier, group 0 is more likely to be in the 'low' regime -- both vs. the base-rate and vs. group 1:
    assert priors[0, 5, 1] > .5 > base_probs[1]
    assert priors[0, 5, 1] > priors[1, 5, 1]
    # ...and this decays back towards the base-rate as normal observations come in:
    assert priors[0, 6, 1] < priors[0, 5, 1]
    # when the observation is missing, the prior just evolves via the transition:
    assert torch.allclose(priors[:, 8], transition(priors[:, 7], base_probs), atol=1e-6)
    # forecasting past the data:
    pred_fcast = kf(y, out_timesteps=13)
    assert torch.allclose(pred_fcast.combo_probs[:, 11], transition(pred_fcast.combo_probs[:, 10], base_probs))
    # slicing keeps priors aligned:
    assert torch.allclose(pred[:, 4:6].combo_probs, priors[:, 4:6])


@pytest.mark.parametrize("n_step,every_step", [(2, True), (3, True), (3, False)])
@torch.no_grad()
def test_n_step_combo_probs(n_step: int, every_step: bool):
    """
    As in ``test_n_step_matches_nan_forecast``: an h-step prediction for t should match a 1-step prediction with the
    observations between t - h and t missing.
    """
    kf = _make_kf(['y1', 'y2'], ['y1'])
    kf.mixture.transition._stay_logit.fill_(1.)
    y = _make_y(num_measures=2)
    pred_n = kf(y, n_step=n_step, every_step=every_step)
    for t in range(y.shape[1]):
        h = min(t + 1, n_step) if every_step else (t % n_step) + 1
        y_nan = y.clone()
        y_nan[:, (t - h + 1):t] = float('nan')
        pred_1 = kf(y_nan, n_step=1)
        assert torch.allclose(pred_n.state_means[:, t], pred_1.state_means[:, t], atol=1e-5)
        assert torch.allclose(pred_n.state_covs[:, t], pred_1.state_covs[:, t], atol=1e-5)
        assert torch.allclose(pred_n.combo_probs[:, t], pred_1.combo_probs[:, t], atol=1e-6)
    # so the log-prob matches too:
    assert torch.allclose(pred_n.log_prob(y)[:, -1], kf(y_nan, n_step=1).log_prob(y)[:, -1], atol=1e-5)


@torch.no_grad()
def test_initial_state_continuation():
    kf = _make_kf(['y1', 'y2'], ['y1'])
    kf.mixture.transition._stay_logit.fill_(1.)
    y = _make_y(num_measures=2)
    y[:, 11, 0] = -4.  # an outlier right before the split, so the combo-probs at the split are informative
    split = 12

    full = kf(y)
    state = kf(y[:, :split], include_updates_in_output=True).get_state_at_times(split - 1)
    assert state.combo_probs.shape == (y.shape[0], kf.mixture.num_combos)
    cont = kf(y[:, split:], initial_state=state)
    assert torch.allclose(cont.state_means, full.state_means[:, split:], atol=1e-5)
    assert torch.allclose(cont.state_covs, full.state_covs[:, split:], atol=1e-5)
    assert torch.allclose(cont.combo_probs, full.combo_probs[:, split:], atol=1e-6)
    assert torch.allclose(cont.log_prob(y[:, split:]), full.log_prob(y)[:, split:], atol=1e-5)

    # a plain (mean, cov) tuple restarts combo-probs from the transition's initial distribution:
    cont_tuple = kf(y[:, split:], initial_state=tuple(state))
    assert torch.allclose(cont_tuple.combo_probs[:, 0], kf.mixture.get_base_probs().expand(y.shape[0], -1))

    # 'prediction'-type states also carry combo-probs:
    pred_state = full.get_state_at_times(split, type_='prediction')
    assert torch.allclose(pred_state.combo_probs, full.combo_probs[:, split])

    # simulate from the state (the regimes are simulated too, so the regime-probs are one-hot):
    sim = kf.simulate(out_timesteps=5, initial_state=state, num_sims=2)
    assert sim.combo_probs.shape == (2 * y.shape[0], 5, kf.mixture.num_combos)
    assert ((sim.combo_probs == 0) | (sim.combo_probs == 1)).all() and (sim.combo_probs.sum(-1) == 1).all()

    # a model without mixture components rejects combo-probs:
    kf_plain = _make_kf(['y1', 'y2'], [])
    with pytest.raises(ValueError, match="no mixture components"):
        kf_plain(y[:, split:], initial_state=state)


def _make_kf_with_predictors(stay_logit: float = 1., coefs=(2., -.5)) -> KalmanFilter:
    """Like ``_make_kf(['y1', 'y2'], ['y1'])``, but the component's base-rate depends on predictors."""
    torch.manual_seed(123)
    kf = KalmanFilter(
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in ['y1', 'y2']],
        measures=['y1', 'y2'],
        mixture=[
            MixtureComponent(measure='y1', offset_init=-4., prob_init=.2, id='y1_low', predictors=['treated', 'other'])
        ],
    )
    with torch.no_grad():
        kf.mixture.components[0].coefs.copy_(torch.tensor(coefs))
        kf.mixture.transition._stay_logit.fill_(stay_logit)
    return kf


def _make_X(num_groups: int = 3, num_times: int = 15) -> torch.Tensor:
    torch.manual_seed(2)
    treated = (torch.rand(num_groups, num_times) > .5).float()
    return torch.stack([treated, torch.randn(num_groups, num_times)], -1)


@torch.no_grad()
def test_component_predictors_base_rates():
    y, X = _make_y(num_measures=2), _make_X()

    # zero coefficients: same as no predictors
    kf_zero = _make_kf_with_predictors(coefs=(0., 0.))
    kf_plain = _make_kf(['y1', 'y2'], ['y1'])
    kf_plain.load_state_dict({k: v for k, v in kf_zero.state_dict().items() if not k.endswith('coefs')})
    pred_zero, pred_plain = kf_zero(y, X=X), kf_plain(y)
    assert torch.allclose(pred_zero.combo_probs, pred_plain.combo_probs)
    assert torch.allclose(pred_zero.log_prob(y), pred_plain.log_prob(y))

    # no stickiness: the combo-prior at each timestep is just the base-rate given that timestep's predictors:
    kf = _make_kf_with_predictors(stay_logit=-30.)
    component = kf.mixture.components[0]
    pred = kf(y, X=X)
    expected = torch.sigmoid(component.logit + X @ component.coefs)
    assert torch.allclose(pred.combo_probs[..., 1], expected, atol=1e-6)
    # incl. when forecasting past the data:
    X_long = torch.cat([X, _make_X(num_times=4)], 1)
    pred_fcast = kf(y, X=X_long, out_timesteps=19)
    assert torch.allclose(pred_fcast.combo_probs[..., 1], torch.sigmoid(component.logit + X_long @ component.coefs),
                          atol=1e-6)
    # treated timesteps have more 'low' regime:
    treated = X[..., 0].bool()
    assert pred.combo_probs[..., 1][treated].mean() > 2 * pred.combo_probs[..., 1][~treated].mean()

    # with stickiness, the base-probs for the current predictors are still the stationary distribution:
    kf = _make_kf_with_predictors()
    base = kf.mixture.get_base_probs({kf.mixture.components[0].qualified_id: X[:, 0]})  # (num_groups, num_combos)
    assert torch.allclose(kf.mixture.transition(base, base), base, atol=1e-6)
    assert torch.allclose(kf(y, X=X).combo_probs[:, 0], base, atol=1e-6)


@pytest.mark.parametrize("n_step,every_step", [(2, True), (3, True), (3, False)])
@torch.no_grad()
def test_component_predictors_n_step(n_step: int, every_step: bool):
    """As in ``test_n_step_combo_probs``, but with time-varying base-rates (catches off-by-one time-indexing)."""
    kf = _make_kf_with_predictors()
    y, X = _make_y(num_measures=2), _make_X()
    pred_n = kf(y, n_step=n_step, every_step=every_step, X=X)
    for t in range(y.shape[1]):
        h = min(t + 1, n_step) if every_step else (t % n_step) + 1
        y_nan = y.clone()
        y_nan[:, (t - h + 1):t] = float('nan')
        pred_1 = kf(y_nan, n_step=1, X=X)
        assert torch.allclose(pred_n.combo_probs[:, t], pred_1.combo_probs[:, t], atol=1e-6)
        assert torch.allclose(pred_n.state_means[:, t], pred_1.state_means[:, t], atol=1e-5)


@torch.no_grad()
def test_component_predictors_continuation():
    kf = _make_kf_with_predictors()
    y, X = _make_y(num_measures=2), _make_X()
    split = 9
    full = kf(y, X=X)
    state = kf(y[:, :split], X=X[:, :split], include_updates_in_output=True).get_state_at_times(split - 1)
    cont = kf(y[:, split:], X=X[:, split:], initial_state=state)
    assert torch.allclose(cont.combo_probs, full.combo_probs[:, split:], atol=1e-6)
    assert torch.allclose(cont.log_prob(y[:, split:]), full.log_prob(y)[:, split:], atol=1e-5)
    sim = kf.simulate(out_timesteps=5, initial_state=state, num_sims=2, X=X[:, split:split + 5])
    assert sim.combo_probs.shape == (2 * y.shape[0], 5, kf.mixture.num_combos)


def test_component_predictors_kwargs():
    y, X = _make_y(num_measures=2), _make_X()
    kf = _make_kf_with_predictors()
    with pytest.raises(TypeError, match="expected a `X`"):
        kf(y)
    with pytest.raises(ValueError, match="to have shape"):
        kf(y, X=X[..., :1])
    with pytest.raises(ValueError, match="timesteps"):
        kf(y, X=X[:, :5])
    with pytest.raises(ValueError, match="needs `X`"):
        kf.mixture._get_log_base_probs()
    with pytest.raises(ValueError, match="list of strings"):
        MixtureComponent(measure='y1', offset_init=0., prob_init=.1, id='x', predictors='treated')

    # a different `X` for a LinearModel, via the `{id}__X` override:
    torch.manual_seed(0)
    kf = KalmanFilter(
        processes=[LocalLevel(id='level', measure='y1'), LinearModel(id='lm', predictors=['a', 'b', 'c'], measure='y1')],
        measures=['y1'],
        mixture=[MixtureComponent(measure='y1', offset_init=-4., prob_init=.2, id='low', predictors=['treated'])],
    )
    X_lm = torch.randn(3, 15, 3)
    pred = kf(y[..., :1], X=X_lm, low__X=X[..., :1])
    lp = pred.log_prob(y[..., :1])
    lp.sum().backward()
    assert kf.mixture.components[0].coefs.grad.abs() > 0
    with pytest.raises(RuntimeError, match="Unexpected kwargs"):
        kf(y[..., :1], X=X_lm, low__X=X[..., :1], typo=1)


def test_component_predictors_fit():
    """A treatment that makes the 'low' regime more common: fitting recovers a positive coefficient."""
    torch.manual_seed(0)
    num_groups, num_times = 20, 30
    treated = (torch.arange(num_groups) % 2).float().view(-1, 1).expand(-1, num_times)
    y = torch.randn(num_groups, num_times).cumsum(1) * .1
    is_low = torch.rand(num_groups, num_times) < torch.where(treated.bool(), .4, .05)
    y[is_low] = -4. + torch.randn(int(is_low.sum())) * .3
    kf = KalmanFilter(
        processes=[LocalLevel(id='level')],
        measures=['y'],
        mixture=[MixtureComponent(measure='y', offset_init=-3., prob_init=.1, id='low', predictors=['treated'])],
    )
    kf.fit(y.unsqueeze(-1), X=treated.unsqueeze(-1), stopping={'max_iter': 30}, verbose=0)
    component = kf.mixture.components[0]
    with torch.no_grad():
        p_untreated = torch.sigmoid(component.logit).item()
        p_treated = torch.sigmoid(component.logit + component.coefs[0]).item()
    assert .0 < p_untreated < .15
    assert .25 < p_treated < .6


@torch.no_grad()
def test_component_predictors_kwarg_name():
    """`MixtureComponent(model_mat_kwarg_name=...)` names the `forward()` keyword-argument with its predictors."""
    torch.manual_seed(0)
    y = torch.randn(3, 10, 1)
    X = torch.randn(3, 10, 1)

    def make(**kwargs):
        torch.manual_seed(1)
        component = MixtureComponent(measure='y', offset_init=-3., prob_init=.1, id='low', predictors=['p'], **kwargs)
        kf = KalmanFilter(processes=[LocalLevel(id='level')], measures=['y'], mixture=[component])
        component.coefs.fill_(1.)
        return kf

    expected = make()(y, X=X).combo_probs
    renamed = make(model_mat_kwarg_name='Z')
    assert torch.equal(renamed(y, Z=X).combo_probs, expected)
    with pytest.raises(TypeError, match="`Z`"):
        renamed(y, X=X)


def test_standard_probs():
    components = [
        MixtureComponent(measure='a', offset_init=0., prob_init=.1, id='a1'),
        MixtureComponent(measure='c', offset_init=0., prob_init=.2, id='c1'),
        MixtureComponent(measure='c', offset_init=0., prob_init=.2, id='c2'),
    ]
    rm = MixtureModel(components)
    combo_probs = torch.softmax(torch.randn(4, rm.num_combos), -1)
    probs = rm.get_standard_probs(combo_probs, ['a', 'b', 'c'])
    for j, m in enumerate(['a', 'b', 'c']):
        if m == 'b':
            assert torch.allclose(probs[:, j], torch.ones(4))
            continue
        k = rm.mixture_measures.index(m)
        standard = torch.tensor([combo[k].is_standard for combo in rm.core_combos])
        assert torch.allclose(probs[:, j], combo_probs[:, standard].sum(-1))
    # at base-probs, matches the base-rate:
    assert torch.allclose(rm.get_standard_probs(rm.get_base_probs().unsqueeze(0), ['a'])[0], torch.tensor([.9]))


@torch.no_grad()
def test_ewma_scaler_weights():
    from torchcast.state_space.adaptive_scaling import EWMAdaptiveScaler

    torch.manual_seed(1)
    resids = [torch.randn(3, 2) for _ in range(5)]
    skip = torch.zeros(3, 2, dtype=torch.bool)

    def run(weights):
        torch.manual_seed(2)
        scaler = EWMAdaptiveScaler(num_measures=2)
        scaler.initialize(20)
        scaler.reset()
        return [scaler(r, skip, weights=weights) for r in resids], scaler

    unweighted, s0 = run(None)
    ones, s1 = run(torch.ones(3, 2))
    assert all(torch.allclose(a, b) for a, b in zip(unweighted, ones))

    # zero weight on the last residual == skipping it:
    torch.manual_seed(1)
    scaler = EWMAdaptiveScaler(num_measures=2)
    scaler.initialize(20)
    scaler.reset()
    for i, r in enumerate(resids):
        w = torch.ones(3, 2)
        w[0, 1] = 0. if i == 4 else 1.
        scaler(r, skip, weights=w)
    torch.manual_seed(1)
    scaler_skip = EWMAdaptiveScaler(num_measures=2)
    scaler_skip.initialize(20)
    scaler_skip.reset()
    for i, r in enumerate(resids):
        sk = skip.clone()
        sk[0, 1] = i == 4
        scaler_skip(r, sk)
    assert torch.allclose(scaler._running, scaler_skip._running)
    assert torch.allclose(scaler._time, scaler_skip._time.float())


@torch.no_grad()
def test_adaptive_scaling_ignores_explained_outliers():
    """
    A low outlier that's explained by the mixture component shouldn't inflate the adaptive scaling (whereas without the
    mixture, it does): for the scaling, it should be (almost) as if the observation were missing.
    """
    def make(with_mixture: bool):
        torch.manual_seed(0)
        kf = KalmanFilter(
            processes=[LocalLevel(id='level')],
            measures=['y'],
            adaptive_scaling=True,
            mixture=[MixtureComponent('y', offset_init=-6., prob_init=.05, id='low')] if with_mixture else None
        )
        kf.adaptive_scaling.initialize(30)
        kf.adaptive_scaling.weight.fill_(1.)
        if with_mixture:
            kf.mixture.components[0]._log_extra_std.fill_(-1.)
        return kf

    torch.manual_seed(1)
    y = torch.randn(4, 30, 1) * .3
    y_outlier, y_missing = y.clone(), y.clone()
    y_outlier[:, 15] = -6.
    y_missing[:, 15] = float('nan')
    for with_mixture in (False, True):
        kf = make(with_mixture)
        # measure-variance at t=16 reflects the scaling after observing t=15:
        ratio = kf(y_outlier).measure_covs[:, 16, 0, 0] / kf(y_missing).measure_covs[:, 16, 0, 0]
        if with_mixture:
            assert torch.allclose(ratio, torch.ones_like(ratio), atol=.01)
        else:
            assert (ratio > 2).all()


def test_mixture_of_normals():
    from scipy import stats
    from torchcast.state_space import MixtureOfNormals

    # a single component is just a normal:
    single = MixtureOfNormals(['standard'], torch.ones(3, 1), torch.tensor([[0.], [1.], [-2.]]), torch.full((3, 1), 4.))
    for q in (.025, .5, .9):
        expected = torch.as_tensor(stats.norm.ppf(q, loc=[0., 1., -2.], scale=2.), dtype=torch.float32)
        assert torch.allclose(single.quantile(q), expected, atol=1e-4)

    # a skewed mixture:
    mix = MixtureOfNormals(
        ['standard', 'low'],
        probs=torch.tensor([[.9, .1]]),
        means=torch.tensor([[5., -5.]]),
        vars=torch.tensor([[.25, 1.]])
    )
    assert torch.allclose(mix.mean(), torch.tensor([4.]))
    assert torch.allclose(mix.var(), torch.tensor([.9 * (.25 + 25) + .1 * (1 + 25) - 16]))
    for q in (.05, .1, .5, .95):
        assert torch.allclose(mix.cdf(mix.quantile(q)), torch.tensor([q]), atol=1e-5)
    # the 5% quantile is in the low component, but the 50% is in the standard one:
    assert mix.quantile(.05) < -3 and mix.quantile(.5) > 4


@torch.no_grad()
def test_prediction_outputs():
    measures = ['y1', 'y2']
    kf = _make_kf(measures, ['y1'])
    y = _make_y(num_measures=2)
    y[0, 3:6, 0] = float('nan')
    pred = kf(y)
    G, T = y.shape[:2]

    # per-measure mixture:
    mix = pred.get_mixture('y1')
    assert mix.labels == ['__standard__', 'y1_low']
    assert mix.probs.shape == (G, T, 2)
    assert torch.allclose(mix.probs.sum(-1), torch.ones(G, T))
    with pytest.raises(ValueError, match="no mixture components"):
        pred.get_mixture('y2')

    # means/covs are the moments of the joint mixture; their marginals match the per-measure mixture:
    means, covs = pred
    assert torch.allclose(means[..., 0], mix.mean(), atol=1e-5)
    assert torch.allclose(covs[..., 0, 0], mix.var(), atol=1e-4)
    # 'y2' has no components, so its moments are the standard-regime ones:
    measured_mean, system_cov = pred._measured_moments_flat()
    assert torch.allclose(means[..., 1], measured_mean[:, 1].view(G, T), atol=1e-5)
    assert torch.allclose(covs[..., 1, 1], system_cov[:, 1, 1].view(G, T), atol=1e-5)

    # cross-covariance vs. sampling from the mixture, for one group/time:
    labels, probs, combo_means, combo_covs = pred._get_regime_combos()
    assert labels == [('__standard__', None), ('y1_low', None)]
    g, t = 1, 8
    torch.manual_seed(0)
    n = 400_000
    which = torch.multinomial(probs[g, t], n, replacement=True)
    samples = MultivariateNormal(combo_means[g, t], combo_covs[g, t]).sample((n,))[torch.arange(n), which]
    assert torch.allclose(samples.T.cov(), covs[g, t], atol=.02, rtol=.02)

    # dataframe: exact mixture quantiles for y1, gaussian for y2
    df = pred.to_dataframe(type='predictions', conf=.9)
    df_y1 = df.query("measure == 'y1'").sort_values(['group', 'time'])
    assert torch.allclose(torch.as_tensor(df_y1['lower'].values, dtype=torch.float32), mix.quantile(.05).reshape(-1),
                          atol=1e-4)
    assert (df['lower'] < df['mean']).all() and (df['mean'] < df['upper']).all()


@torch.no_grad()
def test_negligible_mixture_outputs_match_kf():
    kf_mix = _make_kf(['y1', 'y2'], ['y1'])
    kf_mix.mixture.components[0].logit.fill_(-30.)
    kf = _make_kf(['y1', 'y2'], [])
    kf.load_state_dict({k: v for k, v in kf_mix.state_dict().items() if not k.startswith('mixture.')})
    y = _make_y(num_measures=2)
    pred_mix, pred = kf_mix(y), kf(y)
    assert torch.allclose(pred_mix.means, pred.means, atol=1e-5)
    assert torch.allclose(pred_mix.covs, pred.covs, atol=1e-5)
    df_mix, df = pred_mix.to_dataframe(), pred.to_dataframe()
    for col in ('mean', 'lower', 'upper'):
        assert np.allclose(df_mix[col].values, df[col].values, atol=1e-3)


@torch.no_grad()
def test_binomial_prediction_outputs():
    torch.manual_seed(1)
    num_groups, num_times = 4, 20
    visit = (torch.rand(num_groups, num_times) > .4).float()
    spend = torch.randn(num_groups, num_times).cumsum(1) * .2 + 3.
    spend[visit == 0] = float('nan')
    y = torch.stack([visit, spend], -1)
    measures = ['visit', 'spend']
    bf = BinomialFilter(
        do_post_hoc_correction='num_obs',
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in measures],
        measures=measures,
        binary_measures=['visit'],
        mixture=[MixtureComponent(measure='spend', offset_init=-1., prob_init=.1, id='quick')],
    )
    bf.mc_sampling = 200
    pred = bf(y)
    means = pred.means
    assert torch.allclose(means[..., 1], pred.get_mixture('spend').mean(), atol=1e-5)
    assert ((means[..., 0] > 0) & (means[..., 0] < 1)).all()
    df = pred.to_dataframe(use_map=True)
    assert set(df['measure']) == {'visit', 'spend'}
    assert np.isfinite(df[['mean', 'lower', 'upper']].values).all()


@torch.no_grad()
def test_mixture_covs_warns_once():
    import warnings
    from torchcast.state_space import predictions

    kf = _make_kf(['y1', 'y2'], ['y1'])
    pred = kf(_make_y(num_measures=2))
    predictions._warn_once.pop('mixture_cov', None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _ = pred.means
        assert not [w for w in caught if 'mixture' in str(w.message)]
        mean, cov = pred  # (the common pattern the warning is for)
        _ = pred.covs
    assert len([w for w in caught if 'covariance of a (non-gaussian) mixture' in str(w.message)]) == 1


@torch.no_grad()
def test_components_are_offsets():
    """
    A component is an offset from each group's own (state-dependent) level: a group whose level is low isn't thereby
    in the 'low' regime -- only observations well below *its* level are.
    """
    torch.manual_seed(0)
    num_times = 30
    level = torch.tensor([3., -1.]).view(2, 1, 1)  # a typical group, and a group with a low level
    y = level + torch.randn(2, num_times, 1) * .1
    y[:, 20] -= 4.  # a 'quick visit' for both
    kf = KalmanFilter(
        processes=[LocalLevel(id='level')],
        measures=['y'],
        mixture=[MixtureComponent(measure='y', offset_init=-4., prob_init=.1, id='low')],
    )
    with torch.no_grad():
        kf.mixture.components[0]._log_extra_std.fill_(math.log(.3))
        kf.measure_covariance.cholesky_log_diag.fill_(math.log(.1))
    pred = kf(y, include_updates_in_output=True)
    p_low = pred.update_combo_probs[..., 1]
    # once each group's level is learned, normal observations are standard for both. (Before that, the offset and the
    # level aren't identified: e.g. 'standard regime at level 3' vs. 'low regime at level 7' -- only the base-rate
    # distinguishes them -- so allow a burn-in.)
    normal = torch.ones(num_times, dtype=torch.bool)
    normal[:8] = normal[20] = False
    assert (p_low[:, normal] < .01).all()
    # ...and the quick visit is 'low' for both:
    assert (p_low[:, 20] > .99).all()
    # the quick visit barely moves the state (its offset is explained):
    assert torch.allclose(pred.update_means[:, 20], pred.update_means[:, 19], atol=.05)


@torch.no_grad()
def test_joseph_form_option():
    """
    `MixtureModel(joseph_form=False)` uses the simpler covariance update for the non-standard regime-combos -- the same,
    in exact arithmetic. The standard combo follows the model's `joseph_form`.
    """
    y = _make_y(num_measures=2)
    y[0, 3, 1] = float('nan')
    preds = {}
    for joseph_form in (True, False):
        kf = _make_kf(['y1', 'y2'], ['y1', 'y2'], joseph_form=joseph_form)
        assert kf.mixture.joseph_form is joseph_form
        preds[joseph_form] = kf(y, include_updates_in_output=True)
    assert MixtureModel([MixtureComponent(measure='y', offset_init=0., prob_init=.1, id='a')]).joseph_form
    for attr in ('update_means', 'update_covs', 'update_combo_probs'):
        assert torch.allclose(getattr(preds[True], attr), getattr(preds[False], attr), atol=1e-5)
    assert torch.allclose(preds[True].log_prob(y), preds[False].log_prob(y), atol=1e-5)

    # which update each combo uses: record the batch-size of each call. all mixture measures are observed here, so
    # every update-step is a mixture update, with 4 effective combos x 3 groups -- the first 3 rows are the standard
    # combo.
    kf = _make_kf(['y1', 'y2'], ['y1', 'y2'])
    calls = {}

    def record(name, fun):
        def wrapped(cov, K, *args, **kwargs):
            calls.setdefault(name, set()).add(K.shape[:-2].numel())  # (number of combos x groups)
            return fun(cov, K, *args, **kwargs)
        return wrapped

    kf._covariance_update = record('joseph', KalmanFilter._covariance_update)
    kf._simple_covariance_update = record('simple', KalmanFilter._simple_covariance_update)
    expected = {
        # (model, mixture): calls
        (True, True): {'joseph': {12}},
        (True, False): {'joseph': {3}, 'simple': {9}},
        (False, True): {'joseph': {9}, 'simple': {3}},
        (False, False): {'simple': {12}},
    }
    for (model_joseph, mixture_joseph), expected_calls in expected.items():
        calls.clear()
        kf.joseph_form = model_joseph
        kf.mixture.joseph_form = mixture_joseph
        kf(_make_y(num_measures=2))
        assert calls == expected_calls, (model_joseph, mixture_joseph)


@torch.no_grad()
def test_kalman_update_broadcasts():
    """
    `_kalman_update` with a leading (combo) batch-dimension on some tensors, broadcasting against the others, is the same
    as running it for each slice separately. (In particular, `measured_cov` -- `(G, S, M)` -- has one fewer dim than
    `system_cov` -- `(E, G, M, M)`; when its (transposed) shape happens to equal `(E, G, M)`, i.e. E == G == M == S,
    as here, `torch.linalg.solve` would silently read it as a batch of vectors unless the batch-dims are broadcast
    first.)
    """
    torch.manual_seed(0)
    kf = _make_kf(['y1', 'y2'], ['y1'])
    E, G, S, M = 2, 2, 2, 2
    A = torch.randn(G, S, S)
    cov = A @ A.transpose(-1, -2) + torch.eye(S)
    mean, H = torch.randn(G, S), torch.randn(G, M, S)
    measure_cov = torch.eye(M) * .3 + torch.diag_embed(torch.rand(E, 1, M))  # (E, 1, M, M)
    input = torch.randn(E, G, M)
    measured_cov = cov @ H.transpose(-1, -2)
    for joseph in (True, False):
        batched = kf._kalman_update(
            input=input, mean=mean, cov=cov, measured_mean=mean[:, :M], measure_mat=H, measure_cov=measure_cov,
            measured_cov=measured_cov, system_cov=H @ measured_cov + measure_cov, joseph=joseph
        )
        assert batched.mean.shape == (E, G, S) and batched.cov.shape == (E, G, S, S)
        for e in range(E):
            single = kf._kalman_update(
                input=input[e], mean=mean, cov=cov, measured_mean=mean[:, :M], measure_mat=H,
                measure_cov=measure_cov[e].expand(G, M, M), joseph=joseph
            )
            assert torch.allclose(batched.mean[e], single.mean, atol=1e-5)
            assert torch.allclose(batched.cov[e], single.cov, atol=1e-5)


# Latent classes -------------------------------------------------------------------------------------------------------

def _classes(*ratios: float, component: str = 'y1.y1_low') -> list[LatentClass]:
    """A reference class, then one class per ratio: ``component``'s rate relative to the reference."""
    return [LatentClass('ref')] + [
        LatentClass(f'c{i + 1}', relative_rate_init={component: ratio}) for i, ratio in enumerate(ratios)
    ]


def test_latent_classes_parameters():
    """
    No classes (the default) adds no parameters. With classes, the only extra parameters are the classes' prior logits
    and offsets: the transition is shared, over the combos within a class.
    """
    kf = _make_kf(['y1', 'y2'], ['y1', 'y2'])
    assert kf.mixture.num_classes == 1 and not any('_class' in k for k in kf.state_dict())
    assert all(len(label) == 3 and label[-1] is None for label in kf.mixture.labels)  # a regime per measure, no class

    kf2 = _make_kf(['y1', 'y2'], ['y1', 'y2'], classes=_classes(2., 3.))
    assert kf2.mixture.num_combos == 12 and kf2.mixture._num_core_combos == 4
    assert kf2.mixture.transition._stay_logit.shape == (4,)
    shapes = lambda m: {k: tuple(v.shape) for k, v in m.state_dict().items()}
    extra = shapes(kf2).items() - shapes(kf).items()
    assert dict(extra) == {'mixture._class_prior_logits': (2,), 'mixture._class_regime_offsets': (2, 2)}
    with pytest.raises(ValueError, match="per class"):
        _make_kf(['y1', 'y2'], ['y1', 'y2'], classes=_classes(2., 3.), transition=StickyTransition(num_combos=12))


@torch.no_grad()
def test_identical_classes_match_single_class():
    """
    Two classes with the same base-rates are indistinguishable: the same log-prob and predictions as one class, the
    class-probabilities stay at their prior, and the regime-probabilities summed over classes are the single class's.
    """
    y = _make_y()
    kf1 = _make_kf(['y1', 'y2'], ['y1', 'y2'])
    kf2 = _make_kf(['y1', 'y2'], ['y1', 'y2'], classes=_classes(2.))
    kf1.mixture.transition._stay_logit.normal_()
    kf2.load_state_dict(kf1.state_dict(), strict=False)
    kf2.mixture._class_regime_offsets.zero_()
    kf2.mixture._class_prior_logits.fill_(.5)

    pred1, pred2 = kf1(y, out_timesteps=20, n_step=2), kf2(y, out_timesteps=20, n_step=2)
    assert torch.allclose(pred1.log_prob(y), pred2.log_prob(y), atol=1e-5)
    assert torch.allclose(pred1.means, pred2.means, atol=1e-5)
    class_prior = kf2.mixture._class_log_prior.exp()
    assert torch.allclose(class_prior, torch.sigmoid(torch.tensor([-.5, .5])))
    assert torch.allclose(pred2.latent_class_probs, class_prior.expand(3, 20, -1), atol=1e-5)
    with pytest.raises(RuntimeError, match='latent classes'):
        pred1.latent_class_probs
    rp2 = pred2.combo_probs.unflatten(-1, (2, -1)).sum(-2)
    assert torch.allclose(pred1.combo_probs, rp2, atol=1e-5)


@torch.no_grad()
def test_latent_classes_transition():
    """
    With classes, the (shared) transition applies within each class, with the class's base-rates: block-diagonal,
    conserving class mass, with each class's base-rates as its stationary distribution.
    """
    torch.manual_seed(1)
    num_classes, per_class = 3, 4
    mixture = MixtureModel(
        [MixtureComponent(measure=m, offset_init=0., prob_init=.1, id=m) for m in ['a', 'b']],
        classes=[LatentClass('c0'), LatentClass('c1', relative_rate_init={'a.a': 2.}),
                 LatentClass('c2', relative_rate_init={'b.b': 2.})],
    )
    transition = mixture.transition
    transition._stay_logit.normal_()
    C = num_classes * per_class
    base_probs = torch.softmax(torch.randn(C), 0)
    # (sticky is linear, so the matrix's rows are the next-prior from each combo)
    T = mixture.get_next_prior(torch.eye(C), base_probs)
    assert torch.allclose(T.sum(-1), torch.ones(C))
    for c in range(num_classes):
        block = slice(c * per_class, (c + 1) * per_class)
        # block-diagonal: no transitions between classes
        assert (T[block, :block.start] == 0).all() and (T[block, block.stop:] == 0).all()
        # within a class, the shared transition with the class's (normalized) base-rates, which are stationary:
        within = base_probs[block] / base_probs[block].sum()
        assert torch.allclose(T[block, block], transition.get_matrix(within), atol=1e-6)
        assert torch.allclose(within @ T[block, block], within, atol=1e-6)

    posterior = torch.softmax(torch.randn(5, C), -1)
    nxt = mixture.get_next_prior(posterior, base_probs)
    assert torch.allclose(nxt, posterior @ T, atol=1e-6)
    assert torch.allclose(mixture._get_class_probs(nxt), mixture._get_class_probs(posterior), atol=1e-6)
    assert torch.allclose(mixture._initial_combo_probs(base_probs, 5), base_probs.expand(5, -1), atol=1e-6)
    # per-group base-probs (components with predictors):
    group_base_probs = torch.softmax(torch.randn(5, C), -1)
    expected = torch.stack([posterior[g] @ mixture.get_next_prior(torch.eye(C), group_base_probs[g]) for g in range(5)])
    assert torch.allclose(mixture.get_next_prior(posterior, group_base_probs), expected, atol=1e-6)

    # a static transition with classes: regimes are redrawn from the class's base-rates; the class stays.
    mixture.transition = StaticTransition(num_combos=per_class)
    nxt = mixture.get_next_prior(posterior, base_probs)
    within_base = base_probs.view(num_classes, per_class)
    within_base = within_base / within_base.sum(-1, keepdim=True)
    expected = (mixture._get_class_probs(posterior).unsqueeze(-1) * within_base).flatten(-2)
    assert torch.allclose(nxt, expected, atol=1e-6)


def test_latent_classes_hessian_when_class_certain():
    """
    A group can be (numerically) certain of its class, so the other classes' masses underflow. The combo-prior should
    still have finite second derivatives (e.g. for ``newton_refine()``), not just first derivatives.
    """
    torch.manual_seed(0)
    mixture = MixtureModel(
        [MixtureComponent(measure='y', offset_init=-4., prob_init=.1, id='low')],
        classes=[LatentClass('a'), LatentClass('b', relative_rate_init={'y.low': 3.})],
    )
    base_probs = mixture.get_base_probs().detach()
    # class-major combos: (a, standard), (a, low), (b, standard), (b, low); class 'b' has mass ~1e-20: representable
    # in float32, but its cube isn't
    logits = torch.tensor([[0., -1., -46., -47.]], requires_grad=True)
    posterior = torch.softmax(logits, -1)
    assert 1e-30 < posterior[0, 2:].sum() < 1e-13

    prior = mixture.get_next_prior(posterior, base_probs)
    assert torch.allclose(prior.sum(-1), torch.ones(1))
    weights = torch.randn(prior.shape)
    grad, = torch.autograd.grad((prior * weights).sum(), logits, create_graph=True)
    assert torch.isfinite(grad).all()
    hvp, = torch.autograd.grad((grad * torch.randn(grad.shape)).sum(), logits)
    assert torch.isfinite(hvp).all()


@torch.no_grad()
def test_latent_classes_base_probs():
    """Combos are class-major; each class has its own base-rates (the component's logit + the class's offset)."""
    torch.manual_seed(0)
    mixture = MixtureModel(
        [MixtureComponent(measure='y', offset_init=-4., prob_init=.1, id='low', predictors=['x'])],
        classes=[LatentClass('a'), LatentClass('b', relative_rate_init={'y.low': 3.}),
                 LatentClass('c', relative_rate_init={'y.low': .5})],
    )
    assert mixture.num_combos == 6 and [label[-1] for label in mixture.labels] == ['a', 'a', 'b', 'b', 'c', 'c']
    assert [label[0] for label in mixture.labels] == ['__standard__', 'low'] * 3
    mixture._class_prior_logits.normal_()
    X = torch.randn(2, 4, 1)
    component = mixture.components[0]
    base_probs = mixture.get_base_probs({component.qualified_id: X})
    assert base_probs.shape == (2, 4, 6)
    assert torch.allclose(base_probs.sum(-1), torch.ones(2, 4))
    class_probs = mixture._get_class_probs(base_probs)
    assert torch.allclose(class_probs, mixture._class_log_prior.exp().expand(2, 4, -1))
    offsets = torch.cat([torch.zeros(1), mixture._class_regime_offsets[0]])
    for c in range(3):
        p_low = base_probs[..., 2 * c + 1] / class_probs[..., c]
        assert torch.allclose(p_low, torch.sigmoid(component.get_logit(X) + offsets[c]), atol=1e-6)


@torch.no_grad()
def test_latent_class_init():
    """
    `LatentClass` initial values: membership-probs (normalized; equal by default), and rates relative to the first.
    """
    components = [
        MixtureComponent(measure='y', offset_init=-4., prob_init=.1, id='low'),
        MixtureComponent(measure='y', offset_init=4., prob_init=.02, id='high'),
    ]
    mixture = MixtureModel(components, classes=[
        LatentClass('low_value', membership_prob_init=.6),
        LatentClass('high_value', membership_prob_init=.6, relative_rate_init={'y.high': .1}),
    ])
    assert torch.allclose(mixture._class_log_prior.exp(), torch.tensor([.5, .5]))
    # the ratio multiplies the component's odds vs. the standard regime; others are unchanged:
    base_probs = mixture.get_base_probs().view(2, 3)
    odds = base_probs[:, 1:] / base_probs[:, :1]  # (class, component)
    assert torch.allclose(odds[1] / odds[0], torch.tensor([1., .1]), atol=1e-6)

    mixture = MixtureModel(components, classes=[
        LatentClass('a', membership_prob_init=.2),
        LatentClass('b', membership_prob_init=.8, relative_rate_init={'y.low': 2.}),
    ])
    assert torch.allclose(mixture._class_log_prior.exp(), torch.tensor([.2, .8]))
    mixture = MixtureModel(components, classes=_classes(2., component='y.low'))
    assert torch.allclose(mixture._class_log_prior.exp(), torch.tensor([.5, .5]))

    def make(classes):
        return MixtureModel(components, classes=classes)

    with pytest.raises(ValueError, match="at least two"):
        make([LatentClass('a')])
    with pytest.raises(ValueError, match="unique ids"):
        make([LatentClass('a'), LatentClass('a', relative_rate_init={'y.low': 2.})])
    with pytest.raises(ValueError, match="reference"):
        make([LatentClass('a', relative_rate_init={'y.low': 2.}), LatentClass('b', relative_rate_init={'y.low': 2.})])
    with pytest.raises(ValueError, match="other than 1"):
        make([LatentClass('a'), LatentClass('b')])
    with pytest.raises(ValueError, match="other than 1"):
        make([LatentClass('a'), LatentClass('b', relative_rate_init={'y.low': 1.})])
    with pytest.raises(ValueError, match="unknown components"):
        make([LatentClass('a'), LatentClass('b', relative_rate_init={'low': 2.})])
    with pytest.raises(ValueError, match="all classes, or for none"):
        make([LatentClass('a', membership_prob_init=.5), LatentClass('b', relative_rate_init={'y.low': 2.})])
    with pytest.raises(ValueError, match="positive"):
        LatentClass('b', relative_rate_init={'y.low': 0.})
    with pytest.raises(ValueError, match="between 0 and 1"):
        LatentClass('b', membership_prob_init=1.)


def test_latent_classes_with_two_components():
    """A 'high' and a 'low' component on one measure, and a component on another: classes x 3 x 2 combos."""
    torch.manual_seed(0)
    mixture = MixtureModel(
        [
            MixtureComponent(measure='y1', offset_init=-4., prob_init=.1, id='low'),
            MixtureComponent(measure='y1', offset_init=4., prob_init=.05, id='high'),
            MixtureComponent(measure='y2', offset_init=-4., prob_init=.1, id='low'),
        ],
        classes=[LatentClass('steady'), LatentClass('volatile', relative_rate_init={'y1.high': .1})],
    )
    assert mixture.num_combos == 2 * 3 * 2
    kf = KalmanFilter(
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in ['y1', 'y2']],
        measures=['y1', 'y2'],
        mixture=mixture,
    )
    # classes don't add state-updates: only the observable combos are distinct.
    assert len(mixture.get_effective_combos(['y1', 'y2'])[0]) == 6
    assert len(mixture.get_effective_combos(['y1'])[0]) == 3

    y = _make_y()
    y[1, 3:6, 1] = float('nan')
    pred = kf(y, out_timesteps=20)
    pred.log_prob(y).sum().backward()
    assert (mixture._class_regime_offsets.grad.abs() > 0).all()
    assert (mixture._class_prior_logits.grad.abs() > 0).all()

    with torch.no_grad():
        class_probs = pred.latent_class_probs
        # no observations -> no change in class-probabilities:
        assert torch.allclose(class_probs[:, 15:], class_probs[:, 15:16].expand(-1, 5, -1), atol=1e-6)
        assert torch.allclose(pred.get_mixture('y1').probs.sum(-1), torch.ones(3, 20), atol=1e-6)
        labels, probs, _, _ = pred._get_regime_combos()
        assert len(set(labels)) == mixture.num_combos and labels[-1] == ('high', 'low', 'volatile')
        assert pred.sample(5, shared_noise=False).means.shape == (5, 3, 20, 2)
        # simulated trajectories stay in one class:
        sim_class = kf.simulate(out_timesteps=5, num_groups=2, num_sims=10).latent_class_probs
        assert (sim_class == sim_class[:, :1]).all()


def test_latent_classes_fit():
    """
    Groups from two classes with different rates of low outliers (2% vs. 25%): fitting with two classes recovers the
    rates, separates the groups' posterior class-probabilities, and these carry over into forecasts.
    """
    torch.manual_seed(0)
    num_groups, num_times = 40, 40
    frequent = torch.arange(num_groups) % 2 == 1
    y = torch.randn(num_groups, num_times).cumsum(1) * .1
    is_low = torch.rand(num_groups, num_times) < torch.where(frequent, .25, .02).unsqueeze(-1)
    y[is_low] += -4. + torch.randn(int(is_low.sum())) * .3
    kf = KalmanFilter(
        processes=[LocalLevel(id='level')],
        measures=['y'],
        mixture=MixtureModel(
            [MixtureComponent(measure='y', offset_init=-3., prob_init=.1, id='low')],
            classes=[LatentClass('rare'), LatentClass('frequent', relative_rate_init={'y.low': 3.})],
        ),
    )
    kf.fit(y.unsqueeze(-1), stopping={'max_iter': 40}, verbose=0)
    mixture = kf.mixture
    with torch.no_grad():
        offsets = torch.cat([torch.zeros(1), mixture._class_regime_offsets[0]])
        rates = torch.sigmoid(mixture.components[0].logit + offsets)
        assert 0. < rates[0] < .05
        assert .15 < rates[1] < .35

        pred = kf(y.unsqueeze(-1), out_timesteps=num_times + 10)
        class_probs = pred.latent_class_probs  # (G, T, 2)
        assert ((class_probs[:, num_times - 1, 1] > .5) == frequent).all()
        # forecasts keep each group's class -- the regime-probs don't revert to a shared base-rate:
        p_low = pred.get_mixture('y').probs[:, -1, 1]
        assert (p_low[frequent].mean() / p_low[~frequent].mean()) > 5



def test_class_transition_default_and_old_pickles():
    """
    Without a ``class_transition`` (the default), classes are fixed and there are no extra parameters; a model pickled
    before class transitions existed (no attribute at all) predicts the same. A class transition adds one stay-logit
    per class, and is validated against the classes.
    """
    y = _make_y()
    kf = _make_kf(['y1', 'y2'], ['y1', 'y2'], classes=_classes(2., 3.))
    assert kf.mixture.class_transition is None
    assert not any('class_transition' in k for k in kf.state_dict())
    with torch.no_grad():
        pred = kf(y, out_timesteps=20)
        del kf.mixture.class_transition
        pred_old = kf(y, out_timesteps=20)
    assert torch.equal(pred.means, pred_old.means) and torch.equal(pred.combo_probs, pred_old.combo_probs)

    kf2 = _make_kf(['y1', 'y2'], ['y1', 'y2'], classes=_classes(2., 3.),
                   class_transition=StickyClassTransition(num_classes=3))
    extra = set(kf2.state_dict()) - set(kf.state_dict())
    assert extra == {'mixture.class_transition._stay_logit'}
    assert torch.allclose(kf2.mixture.class_transition.get_stay_prob(), torch.full((3,), .99))
    # a warm start from a model without it keeps the new parameter's initial value:
    kf2.load_state_dict(kf.state_dict(), strict=False)

    with pytest.raises(ValueError, match="requires `classes`"):
        _make_kf(['y1'], ['y1'], class_transition=StickyClassTransition(num_classes=2))
    with pytest.raises(ValueError, match="3 classes, but"):
        _make_kf(['y1'], ['y1'], classes=_classes(2.), class_transition=StickyClassTransition(num_classes=3))
    with pytest.raises(ValueError, match="min_stay"):
        StickyClassTransition(num_classes=2, stay_init=.9, min_stay=.95)


@torch.no_grad()
def test_class_transition_matrix():
    """
    The class-chain keeps the class prior stationary and moves mass between classes with each regime carried over;
    then the within-class transition applies as before. Probabilities still sum to 1.
    """
    torch.manual_seed(1)
    per_class = 4
    mixture = MixtureModel(
        [MixtureComponent(measure=m, offset_init=0., prob_init=.1, id=m) for m in ['a', 'b']],
        classes=[LatentClass('c0'), LatentClass('c1', relative_rate_init={'a.a': 2.}),
                 LatentClass('c2', relative_rate_init={'b.b': 2.})],
        class_transition=StickyClassTransition(num_classes=3, stay_init=.9, min_stay=.5),
    )
    mixture._class_prior_logits.normal_()
    mixture.class_transition._stay_logit.normal_()
    mixture.transition._stay_logit.normal_()
    stay = mixture.class_transition.get_stay_prob()
    assert (stay > .5).all() and (stay < 1).all()
    log_prior = mixture._class_log_prior
    C = mixture.class_transition.get_matrix(log_prior)
    assert torch.allclose(C.sum(-1), torch.ones(3))
    assert torch.allclose(log_prior.exp() @ C, log_prior.exp(), atol=1e-6)

    base_probs = mixture.get_base_probs()
    posterior = torch.softmax(torch.randn(5, mixture.num_combos), -1)
    nxt = mixture.get_next_prior(posterior, base_probs)
    assert torch.allclose(nxt.sum(-1), torch.ones(5), atol=1e-6)
    assert torch.allclose(mixture._get_class_probs(nxt), mixture._get_class_probs(posterior) @ C, atol=1e-6)
    # the same as switching classes (regimes carried over: C kron identity), then the fixed-class model:
    switched = posterior @ torch.kron(C, torch.eye(per_class))
    class_transition = mixture.class_transition
    mixture.class_transition = None
    assert torch.allclose(nxt, mixture.get_next_prior(switched, base_probs), atol=1e-6)
    # and from the class prior, the class prior stays:
    mixture.class_transition = class_transition
    assert torch.allclose(mixture._get_class_probs(mixture.get_next_prior(base_probs.expand(2, -1), base_probs)),
                          log_prior.exp().expand(2, -1), atol=1e-6)
    # if every stay rounds to 1, nothing moves (and nothing is nan):
    class_transition._stay_logit.fill_(100.)
    assert torch.allclose(mixture._get_class_probs(mixture.get_next_prior(posterior, base_probs)),
                          mixture._get_class_probs(posterior), atol=1e-6)


def test_custom_class_transition():
    """
    A class-chain only needs ``get_matrix()``: the base-class applies it, carrying each regime over. Sticky's own
    ``forward()`` gives the same as applying its matrix.
    """
    class FullMatrix(ClassTransition):
        def __init__(self, num_classes: int):
            super().__init__(num_classes=num_classes)
            self.logits = torch.nn.Parameter(torch.randn(num_classes, num_classes))

        def get_matrix(self, class_log_prior):
            return torch.softmax(self.logits, -1)

    torch.manual_seed(0)
    y = _make_y()
    kf = _make_kf(['y1', 'y2'], ['y1'], classes=_classes(3.), class_transition=FullMatrix(num_classes=2))
    kf(y).log_prob(y).sum().backward()
    assert torch.isfinite(kf.mixture.class_transition.logits.grad).all()

    with torch.no_grad():
        by_class = torch.softmax(torch.randn(5, 6), -1).unflatten(-1, (2, 3))
        log_prior = torch.log_softmax(torch.randn(2), 0)
        C = kf.mixture.class_transition.get_matrix(log_prior)
        expected = torch.stack([by_class[:, :, r] @ C for r in range(3)], -1)
        assert torch.allclose(kf.mixture.class_transition(by_class, log_prior), expected, atol=1e-6)

        sticky = StickyClassTransition(num_classes=2, stay_init=.8)
        assert torch.allclose(sticky(by_class, log_prior), ClassTransition.forward(sticky, by_class, log_prior),
                              atol=1e-6)
    with pytest.raises(NotImplementedError):
        ClassTransition(num_classes=2).get_matrix(log_prior)
    with pytest.raises(ValueError, match="at least 2"):
        ClassTransition(num_classes=1)

@pytest.mark.parametrize('switching', [False, True])
@torch.no_grad()
def test_class_transition_tracks_a_change(switching: bool):
    """
    A group with frequent low outliers for 100 timesteps, then none for 100: with fixed classes it stays in the
    frequent class (all its evidence still counts), so its probability of a low outlier stays high; with class
    switching it moves to the rare class.
    """
    torch.manual_seed(0)
    num_times = 200
    y = torch.randn(1, num_times).cumsum(1) * .05
    is_low = (torch.rand(1, num_times) < .5) & (torch.arange(num_times) < 100)
    y[is_low] -= 4.
    kf = KalmanFilter(
        processes=[LocalLevel(id='level')],
        measures=['y'],
        mixture=MixtureModel(
            [MixtureComponent(measure='y', offset_init=-4., prob_init=.02, id='low')],
            classes=[LatentClass('rare'), LatentClass('frequent', relative_rate_init={'y.low': 50.})],
            transition=StaticTransition(num_combos=2),
            class_transition=StickyClassTransition(num_classes=2, stay_init=.95) if switching else None,
        ),
    )
    pred = kf(y.unsqueeze(-1))
    p_frequent = pred.latent_class_probs[0, :, 1]
    p_low = pred.get_mixture('y').probs[0, :, 1]
    assert p_frequent[99] > .9
    if switching:
        assert p_frequent[-1] < .2 and p_low[-1] < .1
    else:
        assert p_frequent[-1] > .8 and p_low[-1] > .4


def test_class_transition_gradients_and_fit():
    """Gradients reach the stay-logits and are finite; a short fit runs."""
    y = _make_y()
    kf = _make_kf(['y1', 'y2'], ['y1'], classes=_classes(3.), class_transition=StickyClassTransition(num_classes=2))
    kf(y).log_prob(y).sum().backward()
    grad = kf.mixture.class_transition._stay_logit.grad
    assert torch.isfinite(grad).all() and (grad.abs() > 0).all()
    assert all(torch.isfinite(p.grad).all() for p in kf.parameters() if p.grad is not None)
    kf.fit(y, stopping={'max_iter': 3}, verbose=0)
    assert torch.isfinite(kf.mixture.class_transition._stay_logit).all()


def test_class_transition_hessian_when_class_certain():
    """
    As with fixed classes (``test_latent_classes_hessian_when_class_certain``): finite second derivatives when one
    class's mass underflows in float32.
    """
    torch.manual_seed(0)
    mixture = MixtureModel(
        [MixtureComponent(measure='y', offset_init=-4., prob_init=.1, id='low')],
        classes=[LatentClass('a'), LatentClass('b', relative_rate_init={'y.low': 3.})],
        class_transition=StickyClassTransition(num_classes=2, stay_init=1 - 1e-6),
    )
    base_probs = mixture.get_base_probs().detach()
    logits = torch.tensor([[0., -1., -46., -47.]], requires_grad=True)
    posterior = torch.softmax(logits, -1)
    prior = mixture.get_next_prior(posterior, base_probs)
    assert torch.allclose(prior.sum(-1), torch.ones(1))
    grad, = torch.autograd.grad((prior * torch.randn(prior.shape)).sum(), logits, create_graph=True)
    assert torch.isfinite(grad).all()
    hvp, = torch.autograd.grad((grad * torch.randn(grad.shape)).sum(), logits)
    assert torch.isfinite(hvp).all()


@torch.no_grad()
def test_simulate_class_switching():
    """Simulated trajectories switch class at about the rate the class-chain says, and keep the class prior."""
    torch.manual_seed(0)
    kf = _make_kf(['y1'], ['y1'], classes=_classes(2.), transition=StaticTransition(num_combos=2),
                  class_transition=StickyClassTransition(num_classes=2, stay_init=.9))
    kf.mixture._class_prior_logits.fill_(-1.)
    sim_class = kf.simulate(out_timesteps=40, num_groups=500).latent_class_probs[..., 1]  # (groups, times)
    switched = (sim_class[:, 1:] != sim_class[:, :-1]).float().mean()
    C = kf.mixture.class_transition.get_matrix(kf.mixture._class_log_prior)
    prior = kf.mixture._class_log_prior.exp()
    expected = prior[0] * C[0, 1] + prior[1] * C[1, 0]
    assert abs(switched - expected) < .02
    assert abs(sim_class.mean() - prior[1]) < .04

def test_component_params_from_arrays():
    # one-element arrays (e.g. computed from data) become scalar params, so their offsets stack with other measures'
    component = MixtureComponent('a', offset_init=np.array([-2.]), prob_init=np.array([.1]), id='low')
    assert component.offset.shape == component.logit.shape == ()
    kf = KalmanFilter(
        measures=['a', 'b'], processes=[LocalLevel(id=f'l{m}', measure=m) for m in 'ab'], mixture=[component]
    )
    with torch.no_grad():
        kf(torch.randn(3, 5, 2))
    with pytest.raises(ValueError, match='single number'):
        MixtureComponent('a', offset_init=[-2., -3.], prob_init=.1, id='low')


@torch.no_grad()
def test_simulate_regimes():
    # regimes are simulated: one combo per step, persisting as the (sticky) transition says; `sample()` follows them
    torch.manual_seed(0)
    low = MixtureComponent('y', offset_init=-2., prob_init=.2, id='low')
    kf = KalmanFilter(
        processes=[LocalLevel(id='level', measure='y')],
        measures=['y'],
        mixture=MixtureModel([low], transition=StickyTransition(num_combos=2, stay_init=.8)),
    )
    sim = kf.simulate(out_timesteps=50, num_groups=1, num_sims=400, generator=torch.Generator().manual_seed(0))
    probs = sim.combo_probs  # (sims, times, combos)
    assert ((probs == 0) | (probs == 1)).all() and (probs.sum(-1) == 1).all()

    path = probs.argmax(-1)
    is_low = path == kf.mixture.core_combos.index((low,))
    prev_low, next_low = is_low[:, :-1], is_low[:, 1:]
    stay = kf.mixture.transition.get_stay_prob()[0]
    # P(same as the previous step) = stay + (1 - stay) * base-rate
    assert abs(next_low[prev_low].float().mean() - (stay + (1 - stay) * .2)) < .03
    assert abs((~next_low[~prev_low]).float().mean() - (stay + (1 - stay) * .8)) < .02

    # observations are drawn in the simulated regime
    samples = sim.sample(5, shared_noise=False)
    assert torch.equal(samples.combos, path.expand_as(samples.combos))

    # reproducible with a generator
    again = kf.simulate(out_timesteps=50, num_groups=1, num_sims=400, generator=torch.Generator().manual_seed(0))
    assert torch.equal(again.state_means, sim.state_means) and torch.equal(again.combo_probs, sim.combo_probs)
    other = kf.simulate(out_timesteps=50, num_groups=1, num_sims=400, generator=torch.Generator().manual_seed(1))
    assert not torch.equal(other.state_means, sim.state_means)


@torch.no_grad()
def test_simulate_latent_classes():
    """
    With latent classes, each simulated trajectory stays in one class, drawn from the class prior (here with a static
    transition: the regimes are redrawn each timestep, but the class stays).
    """
    torch.manual_seed(0)
    kf = _make_kf(['y1', 'y2'], ['y1'], classes=_classes(2.), transition=StaticTransition(num_combos=2))
    assert not list(kf.mixture.transition.parameters())
    kf.mixture._class_regime_offsets.fill_(4.)
    kf.mixture._class_prior_logits.fill_(-1.)
    sim_class = kf.simulate(out_timesteps=30, num_groups=1000).latent_class_probs
    assert (sim_class == sim_class[:, :1]).all()
    assert abs(sim_class[:, 0, 1].mean() - torch.sigmoid(torch.tensor(-1.))) < .04
