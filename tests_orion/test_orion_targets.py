"""Unit tests for the ORION success head (TD(lambda) targets and loss).

These tests load orion_aux_loss.py directly and stub Habitat's registry,
so they run with only PyTorch installed (no simulator needed).
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
LOSS_FILE = (
    ROOT / "habitat-baselines" / "habitat_baselines" / "rl" / "ppo" / "orion_aux_loss.py"
)


def _load_module():
    registry = types.ModuleType("habitat_baselines.common.baseline_registry")

    class _Registry:
        @staticmethod
        def register_auxiliary_loss(name):
            return lambda cls: cls

    setattr(registry, "baseline_registry", _Registry())
    for name in ("habitat_baselines", "habitat_baselines.common"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["habitat_baselines.common.baseline_registry"] = registry

    spec = importlib.util.spec_from_file_location("orion_aux_loss", LOSS_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


orion = _load_module()


class _FakeNet:
    output_size = 8


def _make_loss(**kwargs):
    torch.manual_seed(0)
    return orion.ORIONSuccessLoss(None, _FakeNet(), **kwargs)


# One env, 9 steps:
#   episode A = steps 0-3, succeeds at step 3
#   episode B = steps 4-6, fails at step 6
#   episode C starts at step 7 and is still running at the end of the rollout
# masks[t] = 0 means observation t is the first step of a new episode.
SUCCESS = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
MASKS = torch.tensor([1, 1, 1, 1, 0, 1, 1, 0, 1], dtype=torch.float32)


def _targets(prob=0.3):
    loss = _make_loss(td_lambda=0.95)
    probs = torch.full((9, 1), prob)
    return loss.compute_targets(probs, SUCCESS.view(9, 1), MASKS.view(9, 1))[:, 0]


def test_targets_shape():
    assert _targets().shape == (8,)


def test_successful_episode_targets_near_one():
    t = _targets()
    assert t[3].item() == pytest.approx(1.0)
    assert all(t[k].item() > 0.85 for k in range(4))


def test_failed_episode_targets_near_zero():
    t = _targets()
    assert t[6].item() == pytest.approx(0.0)
    assert all(t[k].item() < 0.1 for k in (4, 5, 6))


def test_unfinished_episode_bootstraps_from_prediction():
    # Episode C has not ended, so its target comes from the head's own prediction.
    assert _targets(prob=0.3)[7].item() == pytest.approx(0.3)
    assert _targets(prob=0.7)[7].item() == pytest.approx(0.7)


def test_targets_are_valid_probabilities():
    t = _targets()
    assert torch.all((t >= 0) & (t <= 1))


def test_forward_loss_is_finite_and_has_gradients():
    loss = _make_loss(loss_scale=0.05)
    rnn_output = torch.randn(9, 8, requires_grad=True)
    batch = {
        "success_targets": SUCCESS.view(9, 1),
        "masks": MASKS.view(9, 1),
        "orion_num_envs": 1,
    }
    out = loss({"rnn_output": rnn_output}, batch)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert rnn_output.grad is not None
    assert torch.any(rnn_output.grad != 0)


def test_missing_inputs_give_zero_loss():
    loss = _make_loss()
    out = loss({"rnn_output": torch.randn(9, 8)}, {})
    assert out["loss"].item() == 0.0


def test_bad_success_flags_are_rejected():
    loss = _make_loss()
    batch = {
        "success_targets": torch.full((9, 1), 0.5),
        "masks": MASKS.view(9, 1),
        "orion_num_envs": 1,
    }
    with pytest.raises(ValueError):
        loss({"rnn_output": torch.randn(9, 8)}, batch)


def test_shape_mismatch_is_rejected():
    loss = _make_loss()
    batch = {
        "success_targets": SUCCESS.view(9, 1),
        "masks": MASKS.view(9, 1),
        "orion_num_envs": 2,
    }
    with pytest.raises(ValueError):
        loss({"rnn_output": torch.randn(9, 8)}, batch)
