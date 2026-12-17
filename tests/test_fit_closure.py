"""
``StateSpaceModel.fit()``'s closure caches its last evaluation: L-BFGS with ``max_iter=1`` starts each ``step()`` by
evaluating the point the previous line search accepted, which it almost always evaluated last.
"""
import math

import pytest
import torch

from torchcast.kalman_filter import KalmanFilter
from torchcast.process import LinearModel, LocalLevel
from torchcast.state_space.state_space import _OptimizerClosure
from torchcast.utils import Stopping

NUM_ITER = 8


def _make_kf(ndim: int = 2) -> KalmanFilter:
    return KalmanFilter(
        processes=[LocalLevel(id=f'll{i}', measure=str(i)) for i in range(ndim)] +
                  [LinearModel(id=f'lm{i}', predictors=['x1', 'x2', 'x3'], measure=str(i)) for i in range(ndim)],
        measures=[str(i) for i in range(ndim)]
    )


def _data(num_groups: int = 60, num_times: int = 20):
    torch.manual_seed(123)
    X = torch.randn((num_groups, num_times, 3))
    with torch.no_grad():
        y = torch.distributions.MultivariateNormal(*_make_kf().simulate(out_timesteps=num_times,
                                                                        num_groups=num_groups, X=X)).sample()
    return y, X


def _fit(y, X, cache: bool, monkeypatch) -> tuple[KalmanFilter, list, int]:
    if not cache:
        original = _OptimizerClosure.__call__

        def _no_cache(self):
            self._cache = None
            return original(self)

        monkeypatch.setattr(_OptimizerClosure, '__call__', _no_cache)
    torch.manual_seed(1)
    kf = _make_kf()
    forwards = []
    kf.register_forward_hook(lambda *args: forwards.append(1))
    losses = []
    # (abstol=0: never converges, so both fits run exactly NUM_ITER iterations)
    kf.fit(y, X=X, stopping=Stopping(abstol=0., max_iter=NUM_ITER), callbacks=[losses.append], verbose=0)
    monkeypatch.undo()
    return kf, losses, len(forwards)


def test_fit_caches_repeated_evaluations(monkeypatch):
    y, X = _data()
    kf_cached, losses_cached, forwards_cached = _fit(y, X, cache=True, monkeypatch=monkeypatch)
    kf_plain, losses_plain, forwards_plain = _fit(y, X, cache=False, monkeypatch=monkeypatch)

    # the same fit (the cache serves identical evaluations):
    for (name, p1), p2 in zip(kf_cached.named_parameters(), kf_plain.parameters()):
        torch.testing.assert_close(p1, p2, msg=name)
    assert losses_cached == losses_plain

    # with fewer forward passes: without the cache, each iteration also re-evaluates its starting point, and (in this
    # test) the loss after each step is a separate evaluation, so the uncached fit before this change did
    # ``forwards_plain - NUM_ITER``:
    forwards_before = forwards_plain - NUM_ITER
    print(f"\nforward passes in {NUM_ITER} iterations: {forwards_before} before, {forwards_cached} with the cache")
    assert forwards_cached <= forwards_before - (NUM_ITER - 2)


def test_fit_reports_the_current_iterates_loss(monkeypatch):
    y, X = _data()
    kf, losses, _ = _fit(y, X, cache=True, monkeypatch=monkeypatch)
    assert len(losses) == NUM_ITER
    with torch.no_grad():
        final_loss = -kf(y, X=X).log_prob(y).mean().item()
    # (the loss passed to callbacks and stopping is at the parameters the iteration ended on, not where it started):
    assert abs(losses[-1] - final_loss) < 1e-5
    assert all(later <= earlier + 1e-6 for earlier, later in zip(losses, losses[1:]))


@pytest.mark.parametrize('bad', ['nan', 'linalg_error'])
def test_bad_trial_point_backtracks(bad):
    # the first trial point of iteration 2's line search is unusable: a nan loss (as when a trial step overflows) or
    # invalid covariances. the line search backs off from it and the fit carries on (with an infinite loss, the line
    # search's interpolation made the next trial step nan and the fit failed)
    y, X = _data()
    torch.manual_seed(1)
    kf = _make_kf()
    calls = {'n': 0}

    def get_loss(pred, _y):
        calls['n'] += 1
        loss = -pred.log_prob(_y).mean()
        if calls['n'] == 3:
            if bad == 'linalg_error':
                raise torch.linalg.LinAlgError('simulated')
            return loss * float('nan')
        return loss

    losses = []
    kf.fit(y, X=X, get_loss=get_loss, stopping=Stopping(abstol=0., max_iter=4), callbacks=[losses.append], verbose=0)
    assert len(losses) == 4 and all(map(math.isfinite, losses)), losses
    assert all(later <= earlier + 1e-6 for earlier, later in zip(losses, losses[1:]))
    assert all(torch.isfinite(p).all() for p in kf.parameters())


def _fit_with_bad_evals(get_loss_fun, max_iter: int = 4, optimizer=None) -> tuple[KalmanFilter, list]:
    y, X = _data()
    torch.manual_seed(1)
    kf = _make_kf()
    if callable(optimizer):
        optimizer = optimizer(kf)
    losses = []
    kf.fit(
        y,
        X=X,
        get_loss=get_loss_fun,
        optimizer=optimizer,
        stopping=Stopping(abstol=0., max_iter=max_iter),
        callbacks=[losses.append],
        verbose=0
    )
    return kf, losses


def _assert_fit_ok(kf: KalmanFilter, losses: list, max_iter: int = 4):
    assert len(losses) == max_iter and all(map(math.isfinite, losses)), losses
    assert all(later <= earlier + 1e-6 for earlier, later in zip(losses, losses[1:]))
    assert all(torch.isfinite(p).all() for p in kf.parameters())


def test_bad_first_trial_point_backtracks():
    # evaluation 2 is the first line-search trial step after the one successful evaluation (at the initial params): an
    # overshoot there is the most common bad evaluation, and the fit should back off rather than raise
    calls = {'n': 0}

    def get_loss(pred, _y):
        calls['n'] += 1
        if calls['n'] == 2:
            raise torch.linalg.LinAlgError('simulated')
        return -pred.log_prob(_y).mean()

    _assert_fit_ok(*_fit_with_bad_evals(get_loss))


def _scale_grad(loss: torch.Tensor, multi: float) -> torch.Tensor:
    # same (finite) loss, but every gradient is multiplied by ``multi``
    loss.register_hook(lambda g: g * multi)
    return loss


@pytest.mark.parametrize('multi', [float('nan'), 1e15, -1e15, float('inf')])
def test_bad_grad_trial_point_backtracks(multi):
    # a finite loss with nan/huge gradients at a trial point is unusable too: it would corrupt L-BFGS's history
    calls = {'n': 0}

    def get_loss(pred, _y):
        calls['n'] += 1
        loss = -pred.log_prob(_y).mean()
        if calls['n'] in (2, 3):
            return _scale_grad(loss, multi)
        return loss

    _assert_fit_ok(*_fit_with_bad_evals(get_loss))


@pytest.mark.parametrize('bad', ['linalg_error', 'nan_grad'])
def test_bad_first_eval_raises(bad):
    # at the initial params there's nothing to back off to: zero gradients there would make L-BFGS report convergence
    def get_loss(pred, _y):
        loss = -pred.log_prob(_y).mean()
        if bad == 'linalg_error':
            raise torch.linalg.LinAlgError('simulated')
        return _scale_grad(loss, float('nan'))

    with pytest.raises(RuntimeError, match='first eval'):
        _fit_with_bad_evals(get_loss)


def test_persistent_bad_grads_raise():
    # if every evaluation after the first is unusable, the bad count isn't reset by them and the fit gives up
    calls = {'n': 0}

    def get_loss(pred, _y):
        calls['n'] += 1
        loss = -pred.log_prob(_y).mean()
        if calls['n'] > 1:
            return _scale_grad(loss, float('nan'))
        return loss

    with pytest.raises(RuntimeError, match='cannot find a region'):
        _fit_with_bad_evals(get_loss, max_iter=10)


def test_params_without_grads():
    # a user-built optimizer can include params that never get a gradient (here: a frozen one), whose ``grad`` is None

    def make_optimizer(kf: KalmanFilter) -> torch.optim.Optimizer:
        next(kf.parameters()).requires_grad_(False)
        return torch.optim.LBFGS(kf.parameters(), max_iter=1, max_eval=25, line_search_fn='strong_wolfe')

    _assert_fit_ok(*_fit_with_bad_evals(lambda pred, _y: -pred.log_prob(_y).mean(), optimizer=make_optimizer))
