import pytest
import torch

from torchcast.kalman_filter import KalmanFilter
from torchcast.mixture import MixtureComponent
from torchcast.process import LocalLevel

OFFSET = -4.
COEF = -.5


def _make_kf(adaptive_offset: bool = False, coef: float = COEF) -> KalmanFilter:
    torch.manual_seed(123)
    kf = KalmanFilter(
        processes=[LocalLevel(id='level', measure='y')],
        measures=['y'],
        mixture=[
            MixtureComponent(
                measure='y',
                offset_init=OFFSET,
                prob_init=.3,
                id='low',
                offset_predictors=['treated'],
                adaptive_offset=adaptive_offset
            )
        ],
    )
    with torch.no_grad():
        kf.mixture.components[0]._log_extra_std.fill_(-1.)
        kf.mixture.components[0].offset_coefs.fill_(coef)
    return kf


def _make_data(num_groups: int = 40, num_times: int = 60) -> tuple[torch.Tensor, torch.Tensor]:
    """Every third observation is low: by ``OFFSET`` when untreated, and by ``OFFSET * exp(COEF)`` when treated."""
    torch.manual_seed(1)
    y = torch.randn(num_groups, 1, 1) + torch.randn(num_groups, num_times, 1) * .1
    X = (torch.rand(num_groups, num_times, 1) > .5).to(y.dtype)
    low = torch.zeros_like(y)
    low[:, ::3] = 1.
    return y + low * OFFSET * (COEF * X).exp(), X


def test_validation():
    with pytest.raises(ValueError, match="list of strings"):
        MixtureComponent(measure='y', offset_init=-1., prob_init=.1, id='low', offset_predictors='treated')
    assert MixtureComponent(measure='y', offset_init=-1., prob_init=.1, id='low').offset_coefs is None
    kf = _make_kf()
    y, X = _make_data(num_groups=3, num_times=5)
    with pytest.raises(TypeError, match="offset_X"):
        kf(y)
    with pytest.raises(ValueError, match="shape"):
        kf(y, offset_X=X.squeeze(-1))
    with pytest.raises(ValueError, match="timesteps"):
        kf(y, offset_X=X, out_timesteps=8)


@torch.no_grad()
def test_zero_coefs_change_nothing():
    y, X = _make_data(num_groups=5, num_times=20)
    kf = _make_kf(coef=0.)
    plain = _make_kf(coef=0.)
    plain.mixture.components[0].offset_predictors = []
    lp = kf(y, low__offset_X=X).log_prob(y)
    assert torch.allclose(lp, plain(y).log_prob(y))


@torch.no_grad()
def test_offset_follows_predictors():
    y, X = _make_data(num_groups=5, num_times=20)
    pred = _make_kf()(y, offset_X=X)
    mixture = pred.get_mixture('y')
    gap = mixture.means[..., 1] - mixture.means[..., 0]
    assert torch.allclose(gap, OFFSET * (COEF * X[..., 0]).exp())
    # the right coefficient explains the data better than none, or one with the wrong sign:
    lp = {coef: _make_kf(coef=coef)(y, offset_X=X).log_prob(y).sum() for coef in (COEF, 0., -COEF)}
    assert lp[COEF] > lp[0.] > lp[-COEF]


@torch.no_grad()
def test_forecasts_use_each_timesteps_predictors():
    y, X = _make_data(num_groups=5, num_times=20)
    kf = _make_kf()
    horizon = torch.cat([X, 1 - X[:, -4:]], 1)
    pred = kf(y, offset_X=horizon, out_timesteps=24)
    mixture = pred.get_mixture('y')
    gap = mixture.means[..., 1] - mixture.means[..., 0]
    assert torch.allclose(gap, OFFSET * (COEF * horizon[..., 0]).exp())
    # likewise several steps ahead, and through the back-transformed means and samples:
    pred3 = kf(y, offset_X=X, n_step=3)
    mixture3 = pred3.get_mixture('y')
    assert torch.allclose(mixture3.means[..., 1] - mixture3.means[..., 0], OFFSET * (COEF * X[..., 0]).exp())
    expected = (mixture.probs * mixture.means).sum(-1)
    assert torch.allclose(pred.means[..., 0], expected, atol=1e-5)
    # samples in the low regime are centered on the row's offset:
    samples = pred.sample(500, shared_noise=False, observation_noise=False, regime_noise_scale={'low': 0.})
    in_low = samples.combos == 1
    centers = mixture.means[..., 1].expand_as(samples.means[..., 0])
    assert torch.allclose(samples.means[..., 0][in_low], centers[in_low], atol=1e-4)


def test_coefficient_is_learned():
    y, X = _make_data()
    kf = _make_kf(coef=0.)
    kf.fit(y, offset_X=X, verbose=0)
    assert kf.mixture.components[0].offset_coefs.item() == pytest.approx(COEF, abs=.1)


@torch.no_grad()
def test_with_adaptive_offset():
    """A group's adaptive multiple holds what the predictors leave unexplained: here nothing, so it stays near 1."""
    y, X = _make_data(num_groups=5, num_times=60)
    kf = _make_kf(adaptive_offset=True)
    pred = kf(y, offset_X=X, include_updates_in_output=True)
    states = {k: v[:, -1] for k, v in pred.update_offset_states.items()}
    assert set(states) == {'y.low', 'y.low:predicted'}
    adaptive = kf.mixture.components[0].adaptive_offset.get_multiplier(states['y.low'])
    assert torch.allclose(adaptive, torch.ones_like(adaptive), atol=.15)
    without = _make_kf(adaptive_offset=True, coef=0.)(y, offset_X=X, include_updates_in_output=True)
    last_state = without.update_offset_states['y.low'][:, -1]
    multiple = without.mixture.components[0].adaptive_offset.get_multiplier(last_state)
    assert (multiple < .9).all()  # (with no coefficient, the adaptive multiple absorbs the treated rows' smaller gap)

    # a forecast continued from the last state matches one made in a single pass:
    horizon = torch.cat([X, X[:, :5]], 1)
    full = kf(y, offset_X=horizon, out_timesteps=65)
    last = kf(y, offset_X=X, include_updates_in_output=True).get_state_at_times(59)
    cont = kf(initial_state=last, offset_X=horizon[:, 60:], out_timesteps=5)
    assert torch.allclose(cont.means, full.means[:, 60:], atol=1e-5)
    # simulating takes the predictors too:
    sim = kf.simulate(out_timesteps=5, initial_state=last, num_sims=2, offset_X=horizon[:, 60:])
    assert sim.offset_states['y.low:predicted'].shape == (10, 5, 1)
