"""Tests for :mod:`musicsim.devices`: one device resolver, and deterministic cuBLAS.

torch is replaced by a stand-in where the answer depends on whether a GPU is
present, so every branch runs on a machine without one; the cuBLAS tests that
need torch itself skip without the deep-learning extra.
"""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

import pytest

from musicsim.config import ConfigError
from musicsim.devices import (
    CUBLAS_WORKSPACE_CONFIG,
    CUBLAS_WORKSPACE_VARIABLE,
    prepare_deterministic_cublas,
    resolve_device,
)


def _fake_torch(monkeypatch: pytest.MonkeyPatch, *, cuda: bool, initialized: bool = False) -> None:
    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda, is_initialized=lambda: initialized)
    )
    monkeypatch.setitem(sys.modules, "torch", fake)


# --- resolve_device -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("requested", "cuda", "expected"),
    [
        ("cpu", False, "cpu"),
        ("cpu", True, "cpu"),
        ("auto", False, "cpu"),
        ("auto", True, "cuda"),
        ("cuda", True, "cuda"),
        ("cuda:0", True, "cuda:0"),
        ("cuda:1", True, "cuda:1"),
        (" CUDA ", True, "cuda"),
        ("Auto", False, "cpu"),
    ],
)
def test_resolve_device(monkeypatch, requested, cuda, expected):
    _fake_torch(monkeypatch, cuda=cuda)
    assert resolve_device(requested) == expected


@pytest.mark.parametrize("requested", ["cuda", "cuda:0"])
def test_cuda_without_a_gpu_is_an_error_not_a_fallback(monkeypatch, requested):
    _fake_torch(monkeypatch, cuda=False)
    with pytest.raises(ConfigError, match=r"runtime\.training_device=.*no CUDA device"):
        resolve_device(requested, key="runtime.training_device")


def test_cuda_without_torch_is_an_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    with pytest.raises(ConfigError, match="needs torch"):
        resolve_device("cuda")


def test_auto_without_torch_is_the_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert resolve_device("auto") == "cpu"


def test_cpu_never_imports_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize(
    "requested", ["tpu", "nvidia", "cuda:", "cuda:x", "cuda0", "mps", "", None]
)
def test_unknown_values_are_rejected_naming_the_setting(monkeypatch, requested):
    _fake_torch(monkeypatch, cuda=True)
    with pytest.raises(ConfigError, match=r"runtime\.training_device must be one of .*'cuda:N'"):
        resolve_device(requested, key="runtime.training_device")


# --- prepare_deterministic_cublas ---------------------------------------------------
@pytest.fixture
def no_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The variable unset, and whatever the test sets undone afterwards."""
    monkeypatch.setenv(CUBLAS_WORKSPACE_VARIABLE, "placeholder")  # records the original
    monkeypatch.delenv(CUBLAS_WORKSPACE_VARIABLE)


def test_sets_the_workspace_when_unset(monkeypatch, no_workspace, caplog):
    _fake_torch(monkeypatch, cuda=True)
    with caplog.at_level(logging.WARNING, logger="musicsim.devices"):
        prepare_deterministic_cublas()

    assert CUBLAS_WORKSPACE_CONFIG == ":4096:8"
    assert os.environ[CUBLAS_WORKSPACE_VARIABLE] == ":4096:8"
    assert not caplog.records


@pytest.mark.parametrize("value", [":4096:8", ":16:8"])
def test_keeps_a_deterministic_workspace_already_set(monkeypatch, value):
    monkeypatch.setenv(CUBLAS_WORKSPACE_VARIABLE, value)
    monkeypatch.setitem(sys.modules, "torch", None)  # never needed in this branch

    prepare_deterministic_cublas()

    assert os.environ[CUBLAS_WORKSPACE_VARIABLE] == value


def test_rejects_a_non_deterministic_workspace(monkeypatch):
    monkeypatch.setenv(CUBLAS_WORKSPACE_VARIABLE, ":0:0")
    with pytest.raises(ConfigError, match=r"':0:0'.*expected one of ':4096:8', ':16:8'"):
        prepare_deterministic_cublas()


def test_warns_when_cuda_is_already_initialised(monkeypatch, no_workspace, caplog):
    _fake_torch(monkeypatch, cuda=True, initialized=True)
    with caplog.at_level(logging.WARNING, logger="musicsim.devices"):
        prepare_deterministic_cublas()

    assert os.environ[CUBLAS_WORKSPACE_VARIABLE] == CUBLAS_WORKSPACE_CONFIG
    assert "after CUDA was initialised" in caplog.text
