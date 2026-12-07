from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch

from autocast.nn.base import _vit_forward
from autocast.processors.azula_vit import AzulaViTProcessor


def _make_processor(*, compile_vit: bool = False) -> AzulaViTProcessor:
    return AzulaViTProcessor(
        in_channels=3,
        out_channels=3,
        spatial_resolution=(8, 8),
        hidden_dim=16,
        num_heads=2,
        n_layers=1,
        patch_size=1,
        temporal_method="none",
        n_noise_channels=8,
        compile_vit=compile_vit,
    )


@pytest.mark.parametrize("compile_vit", [False, True])
def test_native_compilation_dispatch_on_cpu(
    monkeypatch: pytest.MonkeyPatch, compile_vit: bool
) -> None:
    model = _make_processor(compile_vit=compile_vit)
    x, noise = torch.randn(2, 3, 8, 8), torch.randn(2, 8)
    compiled = Mock(wraps=_vit_forward)
    monkeypatch.setattr("autocast.nn.base._compiled_vit_forward", lambda: compiled)

    model.eval()(x, noise)
    model.train()
    with torch.no_grad():
        model(x, noise)
    assert not getattr(model.model, "_vit_preflight_done", False)

    model(x, noise)  # The first real training forward is eager.
    compiled.assert_not_called()
    model(x, noise)
    assert compiled.call_count == int(compile_vit)

    model.eval()(x, noise)
    model.train()
    with torch.no_grad():
        model(x, noise)
    assert compiled.call_count == int(compile_vit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compilation parity")
def test_compiled_native_training_matches_eager() -> None:
    torch.manual_seed(42)
    eager = _make_processor().cuda().train()
    compiled = deepcopy(eager)
    compiled.model.compile_vit = True
    x = torch.randn(2, 3, 8, 8, device="cuda")
    noise = torch.randn(2, 8, device="cuda")
    target = torch.randn_like(x)
    optimizers = [
        torch.optim.SGD(model.parameters(), lr=1e-3) for model in (eager, compiled)
    ]
    for _ in range(3):
        results = []
        for model, optimizer in zip((eager, compiled), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, noise)
            loss = (prediction - target).square().mean()
            loss.backward()
            results.append(
                (
                    prediction.detach().clone(),
                    [
                        p.grad.detach().clone()
                        for p in model.parameters()
                        if p.grad is not None
                    ],
                )
            )
            optimizer.step()
        torch.testing.assert_close(results[0][0], results[1][0], atol=2e-3, rtol=2e-3)
        for a, b in zip(results[0][1], results[1][1], strict=True):
            torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(
            eager.state_dict(), compiled.state_dict(), atol=2e-5, rtol=2e-4
        )
    assert compiled.model._vit_preflight_done
    # A post-compile EMA-style copy/strict state restoration is still ordinary.
    copied = deepcopy(compiled)
    copied.load_state_dict(eager.state_dict(), strict=True)
    torch.testing.assert_close(
        eager.eval()(x, noise), copied.eval()(x, noise), atol=2e-5, rtol=2e-4
    )
