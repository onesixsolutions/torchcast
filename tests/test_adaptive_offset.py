import pytest
import torch

from torchcast.kalman_filter import KalmanFilter, BinomialFilter
from torchcast.mixture import AdaptiveOffset, MixtureComponent, MixtureModel
from torchcast.process import LocalLevel

GLOBAL_OFFSET = -4.


def _make_kf(adaptive_offset=True, measures=('y1', 'y2'), offset_init: float = GLOBAL_OFFSET) -> KalmanFilter:
    torch.manual_seed(123)
    kf = KalmanFilter(
        processes=[LocalLevel(id=f'level_{m}', measure=m) for m in measures],
        measures=list(measures),
        mixture=[
            MixtureComponent(
                measure='y1', offset_init=offset_init, prob_init=.2, id='low', adaptive_offset=adaptive_offset
            )
        ],
    )
    with torch.no_grad():
        kf.mixture.components[0]._log_extra_std.fill_(-1.)
    return kf


def _make_two_mode_y(gaps=(-2., -8.), num_times: int = 60, low_every: int = 3, num_measures: int = 2) -> torch.Tensor:
    """
    Each group has a slowly-moving level, and every ``low_every``-th observation of the first measure is ``gap``
    below it: groups differ in how far apart their two modes are.
    """
    torch.manual_seed(1)
    num_groups = len(gaps)
    y = torch.randn((num_groups, num_times, num_measures)).cumsum(1) * .05 + torch.randn(num_groups, 1, num_measures)
    y = y + torch.randn_like(y) * .1
    for g, gap in enumerate(gaps):
        y[g, ::low_every, 0] += gap
    return y


def _get_multipliers(pred, which: str = 'update') -> torch.Tensor:
    states = pred.update_offset_states if which == 'update' else pred.offset_states
    return pred.mixture.get_offset_multipliers(states)[..., 0]


def test_component_validation():
    c = MixtureComponent(measure='y', offset_init=-1., prob_init=.1, id='low', adaptive_offset=True)
    assert isinstance(c.adaptive_offset, AdaptiveOffset)
    assert 'adaptive_offset._log_prior_obs' in dict(c.named_parameters())
    assert MixtureComponent(measure='y', offset_init=-1., prob_init=.1, id='low').adaptive_offset is None
    with pytest.raises(ValueError, match="prior_obs"):
        AdaptiveOffset(prior_obs=0.)
    with pytest.raises(ValueError, match="average"):
        AdaptiveOffset(average='bogus')
    fixed = AdaptiveOffset(learn_prior_obs=False)
    assert not list(fixed.parameters())


@torch.no_grad()
def test_defaults_unchanged():
    y = _make_two_mode_y()
    kf_plain = _make_kf(adaptive_offset=False)
    assert not kf_plain.mixture.has_adaptive_offsets
    pred = kf_plain(y, include_updates_in_output=True)
    assert pred.offset_states is None and pred.update_offset_states is None
    assert pred.get_state_at_times(5).offset_state is None

    # an adaptive offset with an overwhelming prior stays at the global offset, so matches the plain model:
    kf_adapt = _make_kf(adaptive_offset=AdaptiveOffset(prior_obs=1e9, learn_prior_obs=False))
    kf_adapt.load_state_dict(kf_plain.state_dict(), strict=False)
    pred_adapt = kf_adapt(y)
    assert torch.allclose(pred_adapt.state_means, pred.state_means, atol=1e-4)
    assert torch.allclose(pred_adapt.log_prob(y), pred.log_prob(y), atol=1e-4)


@torch.no_grad()
def test_offset_adapts_to_group_gap():
    gaps = (-2., -8.)
    kf = _make_kf()
    y = _make_two_mode_y(gaps=gaps, num_times=90)
    pred = kf(y, include_updates_in_output=True)
    final_offset = GLOBAL_OFFSET * _get_multipliers(pred)[:, -1]
    # each group's offset moves from the global one (-4) towards its own gap:
    assert final_offset[0] > -3. and final_offset[1] < -6.
    # ... at least half-way (not all the way: the prior, the level's own noise, and imperfect posterior weights):
    gaps = torch.tensor(gaps)
    assert ((final_offset - gaps).abs() < (GLOBAL_OFFSET - gaps).abs() / 2).all()

    # ... and that's a better fit than the global offset:
    kf_plain = _make_kf(adaptive_offset=False)
    assert kf(y).log_prob(y).sum() > kf_plain(y).log_prob(y).sum()


@torch.no_grad()
def test_sign_never_flips():
    # unit: readings on the far side of the standard regime can't make the multiplier negative, even without a floor
    ao = AdaptiveOffset(prior_obs=1., learn_prior_obs=False, min_multiplier=0.)
    state = ao.get_initial_state(3, like=torch.zeros(()))
    for _ in range(20):
        state = ao.update(state, reading=torch.tensor([-5., -.5, 0.]), weight=torch.ones(3))
    multi = ao.get_multiplier(state)
    assert (multi > 0).all()
    assert multi[0] < .05  # (pushed towards the link's floor, not past it)

    ao_multi = AdaptiveOffset(prior_obs=1., learn_prior_obs=False, average='multiplier', min_multiplier=0.)
    state = ao_multi.get_initial_state(1, like=torch.zeros(()))
    for _ in range(20):
        state = ao_multi.update(state, reading=torch.tensor([-5.]), weight=torch.ones(1))
    assert (ao_multi.get_multiplier(state) > 0).all()

    # end-to-end, with groups whose 'low' observations are actually high:
    kf = _make_kf()
    y = _make_two_mode_y(gaps=(3., 6.))
    pred = kf(y, include_updates_in_output=True)
    assert (_get_multipliers(pred) > 0).all()


@torch.no_grad()
@pytest.mark.parametrize('average', ['residual', 'multiplier'])
def test_min_multiplier(average: str):
    # A long run of readings right on the standard level, each counted as if it were half-likely to be in this regime
    # (as when the regimes have merged), can't push the multiplier below the floor:
    for floor in (.5, .2):
        ao = AdaptiveOffset(prior_obs=1., learn_prior_obs=False, min_multiplier=floor, average=average)
        state = ao.get_initial_state(2, like=torch.zeros(()))
        multis = []
        for _ in range(500):
            state = ao.update(state, reading=torch.tensor([0., -1.]), weight=torch.full((2,), .5))
            multis.append(ao.get_multiplier(state))
        multis = torch.stack(multis)
        assert (multis >= floor).all()
        assert torch.allclose(multis[-1], torch.full((2,), floor), atol=.02)  # (it does get there)
    # ... while a group with no history still uses the global offset, and one above the floor is barely affected:
    ao = AdaptiveOffset(prior_obs=1., learn_prior_obs=False)
    assert torch.allclose(ao.get_multiplier(ao.get_initial_state(1, like=torch.zeros(()))), torch.ones(1), atol=1e-4)
    assert torch.allclose(ao._link(torch.tensor([.8, 2.])), torch.tensor([.8, 2.]), atol=1e-3)
    with pytest.raises(ValueError):
        AdaptiveOffset(min_multiplier=1.)

    # end-to-end: a group sitting right on its level for a long run, with a component whose offset is small next to
    # its extra noise. Without a floor its multiplier collapses; with the default floor, it stops there:
    y = _make_two_mode_y(gaps=(-8., -8.), num_times=200)
    y[1, :, 0] = y[1, 1, 0]  # (index 1: not one of the low observations)
    min_multis = {}
    for floor in (0., .5):
        ao = AdaptiveOffset(prior_obs=1., learn_prior_obs=False, average=average, min_multiplier=floor)
        kf = _make_kf(adaptive_offset=ao, offset_init=-1.)
        kf.mixture.components[0]._log_extra_std.fill_(0.)
        min_multis[floor] = _get_multipliers(kf(y, include_updates_in_output=True))[1].min()
    assert min_multis[0.] < .2
    assert min_multis[.5] >= .5


@torch.no_grad()
def test_shrinkage_with_little_history():
    n0 = 4.
    ao = AdaptiveOffset(prior_obs=n0, learn_prior_obs=False)
    state = ao.get_initial_state(2, like=torch.zeros(()))
    # one observation surely in the regime, at twice the global offset; and one half-weighted:
    state = ao.update(state, reading=torch.tensor([2., 2.]), weight=torch.tensor([1., .5]))
    expected = 1 + (2 - 1) * torch.tensor([1 / (1 + n0), .5 / (.5 + n0)])
    assert torch.allclose(state[:, 0], expected)
    assert torch.allclose(state[:, 1], torch.tensor([1., .5]))
    # no weight, no change:
    state2 = ao.update(state, reading=torch.tensor([100., 100.]), weight=torch.zeros(2))
    assert torch.equal(state2, state)

    # end-to-end: a group with no observations of the mixture measure stays at the global offset
    kf = _make_kf()
    y = _make_two_mode_y(gaps=(-8., -8.))
    y[1, :, 0] = float('nan')
    pred = kf(y, include_updates_in_output=True)
    multi = _get_multipliers(pred)
    assert torch.allclose(multi[1], torch.ones_like(multi[1]), atol=1e-4)
    # ... while the other moves gradually: closer to its gap after more low observations
    assert 1 < multi[0, 3] < multi[0, 30]


@torch.no_grad()
def test_min_alpha():
    ao = AdaptiveOffset(prior_obs=1., learn_prior_obs=False, min_alpha=.2)
    state = ao.get_initial_state(1, like=torch.zeros(()))
    for _ in range(50):
        state = ao.update(state, reading=torch.tensor([1.]), weight=torch.ones(1))
    state = ao.update(state, reading=torch.tensor([3.]), weight=torch.ones(1))
    # a running mean would barely move after 50 observations; the floor keeps it moving by 20%:
    assert torch.allclose(state[:, 0], torch.tensor([1.4]))


@torch.no_grad()
def test_initial_state_continuation():
    kf = _make_kf()
    y = _make_two_mode_y(num_times=40)
    split = 25

    full = kf(y, include_updates_in_output=True)
    state = kf(y[:, :split], include_updates_in_output=True).get_state_at_times(split - 1)
    assert set(state.offset_state) == {'y1.low'}
    assert state.offset_state['y1.low'].shape == (y.shape[0], 2)
    cont = kf(y[:, split:], initial_state=state, include_updates_in_output=True)
    assert torch.allclose(cont.state_means, full.state_means[:, split:], atol=1e-5)
    assert torch.allclose(cont.log_prob(y[:, split:]), full.log_prob(y)[:, split:], atol=1e-5)
    assert torch.allclose(_get_multipliers(cont), _get_multipliers(full)[:, split:], atol=1e-6)

    # a plain (mean, cov) tuple restarts the offsets at the global one:
    cont_tuple = kf(y[:, split:], initial_state=tuple(state))
    assert torch.allclose(_get_multipliers(cont_tuple, 'pred')[:, 0], torch.ones(y.shape[0]), atol=1e-4)

    # forecasting past the data: the offsets stay where the last update left them
    fcast = kf(y[:, :split], out_timesteps=split + 5)
    multi = _get_multipliers(fcast, 'pred')
    assert torch.allclose(multi[:, split:], multi[:, [split]].expand(-1, 5))
    mix = fcast.get_mixture('y1')
    assert torch.allclose(mix.means[:, split:, 1] - mix.means[:, split:, 0], GLOBAL_OFFSET * multi[:, split:])

    # n-step predictions use the offsets as of the update they're rolled forward from:
    pred3 = kf(y, n_step=3)
    multi3 = _get_multipliers(pred3, 'pred')
    assert torch.allclose(multi3[:, 10], _get_multipliers(full, 'pred')[:, 8])

    # simulate from the state:
    sim = kf.simulate(out_timesteps=5, initial_state=state, num_sims=2)
    assert sim.offset_states['y1.low'].shape == (2 * y.shape[0], 5, 2)

    # models without adaptive offsets reject the state:
    with pytest.raises(ValueError, match="no adaptive offsets"):
        _make_kf(adaptive_offset=False)(y[:, split:], initial_state=state)


def test_gradients():
    kf = _make_kf()
    y = _make_two_mode_y(num_times=30)
    y[0, 4:7, 1] = float('nan')  # (exercises the per-nan-pattern update)
    kf(y).log_prob(y).sum().backward()
    component = kf.mixture.components[0]
    assert component.offset.grad is not None and component.offset.grad != 0
    assert component.adaptive_offset._log_prior_obs.grad is not None
    assert component.adaptive_offset._log_prior_obs.grad != 0


@torch.no_grad()
def test_prediction_outputs():
    kf = _make_kf()
    y = _make_two_mode_y(num_times=30)
    pred = kf(y)
    G, T = y.shape[:2]
    multi = _get_multipliers(pred, 'pred')

    # each row's low regime sits at its own offset:
    mix = pred.get_mixture('y1')
    assert torch.allclose(mix.means[..., 1] - mix.means[..., 0], GLOBAL_OFFSET * multi, atol=1e-5)
    labels, probs, combo_means, _ = pred._get_regime_combos()
    assert torch.allclose(combo_means[..., 1, 0] - combo_means[..., 0, 0], GLOBAL_OFFSET * multi, atol=1e-5)

    # samples in the low regime are centered on the row's offset:
    samples = pred.sample(2000, shared_noise=False, observation_noise=False, regime_noise_scale={'low': 0.})
    in_low = samples.combos == 1
    centers = mix.means[..., 1].expand_as(samples.means[..., 0])
    assert torch.allclose(samples.means[..., 0][in_low], centers[in_low], atol=1e-4)

    df = pred.to_dataframe(type='predictions', conf=.9)
    assert len(df) == G * T * 2
    assert (df['lower'] < df['upper']).all()

    # subsetting keeps the per-row offsets:
    sub = pred[1:, 5:10]
    assert torch.allclose(sub.get_mixture('y1').means, mix.means[1:, 5:10])


@torch.no_grad()
def test_binomial_filter():
    torch.manual_seed(0)
    bf = BinomialFilter(
        processes=[LocalLevel(id='lb', measure='b'), LocalLevel(id='ly', measure='y1')],
        measures=['b', 'y1'],
        binary_measures=['b'],
        do_post_hoc_correction='static',
        mixture=[MixtureComponent(measure='y1', offset_init=-4., prob_init=.2, id='low', adaptive_offset=True)],
    )
    y = _make_two_mode_y(num_times=20)
    y[..., 0] = (y[..., 0] > 0).float()
    y = y[..., [0, 1]]
    pred = bf(y)
    assert torch.isfinite(pred.log_prob(y)).all()


@torch.no_grad()
def test_models_pickled_before_adaptive_offsets():
    # a model pickled by an older torchcast: its components have no `adaptive_offset` attribute
    kf = _make_kf(adaptive_offset=False)
    for c in kf.mixture.components:
        del c.adaptive_offset
    y = _make_two_mode_y(num_times=10)
    pred = kf(y, include_updates_in_output=True)
    assert pred.offset_states is None
    assert torch.isfinite(pred.log_prob(y)).all()
