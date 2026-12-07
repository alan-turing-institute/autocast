from pathlib import Path
from typing import Any
from unittest.mock import Mock

import lightning as L
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from autocast.callbacks.grad_norm import GradNormCallback


class _LoggedModule(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))
        self.bias = torch.nn.Parameter(torch.zeros(1))
        self.logged: dict[str, torch.Tensor | float] = {}

    def log_dict(self, dictionary, *args, **kwargs) -> None:
        self.logged.update(dictionary)


@pytest.mark.parametrize("foreach", [False, True])
def test_grad_norm_callback_logs_pre_clip_norms_and_lr(foreach: bool) -> None:
    module = _LoggedModule()
    module.weight.grad = torch.tensor([3.0, 4.0])
    module.bias.grad = torch.tensor([12.0])
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    GradNormCallback(foreach=foreach).on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=0),
        pl_module=module,
        optimizer=optimizer,
    )
    torch.testing.assert_close(module.weight.grad, torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(module.bias.grad, torch.tensor([12.0]))
    torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=1.0)

    assert torch.as_tensor(
        module.logged["grad_2.0_norm_total"]
    ).item() == pytest.approx(13.0)
    assert torch.as_tensor(module.logged["grad_2.0_norm_max"]).item() == pytest.approx(
        12.0
    )
    assert module.logged["lr"] == pytest.approx(0.125)
    assert "grad_2.0_norm/weight" not in module.logged


def test_grad_norm_callback_noops_without_gradients() -> None:
    module = _LoggedModule()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    GradNormCallback().on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=0),
        pl_module=module,
        optimizer=optimizer,
    )

    assert module.logged == {}


def test_grad_norm_callback_logs_per_param_when_enabled() -> None:
    module = _LoggedModule()
    module.weight.grad = torch.tensor([3.0, 4.0])
    module.bias.grad = torch.tensor([12.0])
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    GradNormCallback(log_per_param=True).on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=0),
        pl_module=module,
        optimizer=optimizer,
    )

    assert torch.as_tensor(
        module.logged["grad_2.0_norm/weight"]
    ).item() == pytest.approx(5.0)
    assert torch.as_tensor(module.logged["grad_2.0_norm/bias"]).item() == pytest.approx(
        12.0
    )
    assert torch.as_tensor(
        module.logged["grad_2.0_norm_total"]
    ).item() == pytest.approx(13.0)


@pytest.mark.parametrize("norm_type", [0.5, 1.0, 2.0, 3.5, float("inf")])
@pytest.mark.parametrize("foreach", [False, True])
def test_grad_norm_callback_matches_concatenated_gradient(
    norm_type: float, foreach: bool
) -> None:
    module = _LoggedModule()
    module.weight.grad = torch.tensor([-3.0, 4.0])
    module.bias.grad = torch.tensor([12.0])
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    GradNormCallback(norm_type=norm_type, foreach=foreach).on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=0),
        pl_module=module,
        optimizer=optimizer,
    )

    expected = torch.tensor([-3.0, 4.0, 12.0]).norm(norm_type)
    torch.testing.assert_close(module.logged[f"grad_{norm_type}_norm_total"], expected)


@pytest.mark.parametrize(
    ("global_step", "should_log"),
    [
        (0, False),
        (1, False),
        (2, True),
        (3, False),
        (5, True),
        (100, False),
        (101, True),
    ],
)
def test_grad_norm_callback_uses_global_step_cadence(
    global_step: int, should_log: bool
) -> None:
    module = _LoggedModule()
    module.weight.grad = torch.tensor([3.0, 4.0])
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    GradNormCallback(every_n_steps=3).on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=global_step),
        pl_module=module,
        optimizer=optimizer,
    )

    assert bool(module.logged) == should_log


def test_grad_norm_callback_skips_before_inspecting_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _LoggedModule()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    def fail_if_called():
        pytest.fail("Skipped diagnostics must not inspect parameter gradients.")

    monkeypatch.setattr(module, "named_parameters", fail_if_called)
    GradNormCallback(every_n_steps=64).on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=128),
        pl_module=module,
        optimizer=optimizer,
    )
    assert module.logged == {}


@pytest.mark.parametrize("logger_interval", [0, None])
def test_default_grad_norm_callback_respects_logger_interval(
    REPO_ROOT: Path, logger_interval: int | None
) -> None:
    config = OmegaConf.load(REPO_ROOT / "src/autocast/configs/trainer/default.yaml")
    config.log_every_n_steps = logger_interval
    callback = instantiate(
        next(
            cfg
            for cfg in config.callbacks
            if cfg._target_ == "autocast.callbacks.grad_norm.GradNormCallback"
        )
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        log_every_n_steps=logger_interval,
    )
    interval = getattr(trainer, "log_every_n_steps", None)
    assert isinstance(interval, int)
    module = _LoggedModule()
    module.weight.grad = torch.tensor([3.0, 4.0])
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    for step in (0, max(0, interval - 1)):
        module.logged.clear()
        callback.on_before_optimizer_step(
            trainer=Mock(spec=L.Trainer, global_step=step, log_every_n_steps=interval),
            pl_module=module,
            optimizer=optimizer,
        )
        assert bool(module.logged) == (interval > 0 and (step + 1) % interval == 0)


@pytest.mark.parametrize("interval", [-1, 1.5, True])
def test_grad_norm_callback_rejects_invalid_interval(
    validation_error, interval: Any
) -> None:
    with validation_error(ValueError, match="non-negative integer"):
        GradNormCallback(every_n_steps=interval)


@pytest.mark.parametrize("norm_type", [0.0, -1.0])
def test_grad_norm_callback_rejects_invalid_norm(norm_type: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        GradNormCallback(norm_type=norm_type)


@pytest.mark.parametrize("foreach", [False, True])
def test_grad_norm_callback_promotes_mixed_dtypes_without_host_scalar_reads(
    foreach: bool,
) -> None:
    module = _LoggedModule()
    module.bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    module.weight.grad = torch.tensor([3.0, 4.0])
    module.bias.grad = torch.tensor([12.0], dtype=torch.float64)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        GradNormCallback(foreach=foreach).on_before_optimizer_step(
            trainer=Mock(spec=L.Trainer, global_step=0),
            pl_module=module,
            optimizer=optimizer,
        )

    assert "aten::_local_scalar_dense" not in {
        event.key for event in prof.key_averages()
    }
    torch.testing.assert_close(
        module.logged["grad_2.0_norm_total"], torch.tensor(13.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        module.logged["grad_2.0_norm_max"], torch.tensor(12.0, dtype=torch.float64)
    )


def test_grad_norm_callback_legacy_instance_defaults_to_every_step() -> None:
    callback = GradNormCallback()
    del callback.every_n_steps
    callback.norm_type = 2
    module = _LoggedModule()
    module.weight.grad = torch.tensor([3.0, 4.0])
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)

    callback.on_before_optimizer_step(
        trainer=Mock(spec=L.Trainer, global_step=0),
        pl_module=module,
        optimizer=optimizer,
    )

    assert "grad_2.0_norm_total" in module.logged
