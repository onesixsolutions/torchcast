import torch

from torchcast.utils import Stopping


def test_monitor_params_callable_selects_a_subset():
    module = torch.nn.Module()
    module.a = torch.nn.Parameter(torch.zeros(2))
    module.b = torch.nn.Parameter(torch.ones(3))
    module.c = torch.nn.Parameter(torch.full((4,), 2.))

    stopping = Stopping(monitor_loss=False, monitor_params=lambda nm: nm in ('a', 'c'), module=module)
    monitored = list(stopping._get_module_params())
    assert [p.numel() for p in monitored] == [2, 4]
    assert monitored[0] is module.a and monitored[1] is module.c

    # changing an unmonitored parameter doesn't count as a change:
    assert not stopping(None)
    with torch.no_grad():
        module.b.add_(10.)
    stopping(None)
    assert stopping.last_change == 0
