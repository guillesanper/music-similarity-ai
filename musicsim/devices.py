"""Which device a computation runs on, decided in one place.

Two settings choose a device: ``extractor.device``, where MERT runs its
forward passes, and ``runtime.training_device``, where the learned models are
trained. Both accept the same values and both are read here, by
:func:`resolve_device`, so that ``auto``, ``cpu``, ``cuda`` and ``cuda:N``
mean the same thing everywhere:

* ``cpu`` is the CPU, and never imports torch;
* ``auto`` is the first CUDA GPU when torch sees one and the CPU otherwise
  (also when torch is not installed: the missing-extra error then surfaces
  where torch is first needed);
* ``cuda`` and ``cuda:N`` are that GPU, and asking for one that is not there
  is an error. Nothing ever falls back to the CPU silently: a run that was
  meant for the GPU and quietly ran on the CPU would take hours longer and
  would not give bit-identical numbers either, so it is better stopped.

Neither setting is part of any cache or checkpoint key (one sits under
``runtime:``; MERT keeps ``extractor.device`` out of its layer-cache key on
purpose): where a computation ran does not change what it means, only, in the
last bits, the numbers it gives. CPU and GPU kernels do not agree bit for bit,
so a model trained on one and on the other differs in the last digits; each
is deterministic on its own device.

**Deterministic cuBLAS.** :func:`torch.use_deterministic_algorithms`, which the
training loop switches on, makes cuBLAS refuse to run unless the environment
variable ``CUBLAS_WORKSPACE_CONFIG`` is ``:4096:8`` or ``:16:8`` (NVIDIA's
requirement for reproducible matrix products), and the value only takes effect
if it is set before the process first uses cuBLAS.
:func:`prepare_deterministic_cublas` sets it; the training loop calls it
before it moves the model to the GPU, and a command that trains can call it
earlier still, before anything else touches CUDA. It is an explicit call,
never a side effect of importing a module.
"""

from __future__ import annotations

import logging
import os
import re

from musicsim.config import ConfigError

__all__ = [
    "CUBLAS_WORKSPACE_CONFIG",
    "CUBLAS_WORKSPACE_VARIABLE",
    "DEVICE_CHOICES",
    "prepare_deterministic_cublas",
    "resolve_device",
]

_LOG = logging.getLogger(__name__)

#: The values a device setting accepts (``N`` is a GPU index).
DEVICE_CHOICES = ("auto", "cpu", "cuda", "cuda:N")

#: Environment variable cuBLAS reads its workspace configuration from.
CUBLAS_WORKSPACE_VARIABLE = "CUBLAS_WORKSPACE_CONFIG"

#: The value :func:`prepare_deterministic_cublas` sets: the larger of the two
#: deterministic workspaces NVIDIA documents, the faster one.
CUBLAS_WORKSPACE_CONFIG = ":4096:8"

#: Every value with which cuBLAS is deterministic.
_DETERMINISTIC_WORKSPACES = (":4096:8", ":16:8")

_CUDA = re.compile(r"cuda(:\d+)?")


def resolve_device(value: object, *, key: str = "device") -> str:
    """``"cpu"`` or a CUDA device string (``"cuda"``, ``"cuda:N"``) for ``value``.

    ``value`` is one of :data:`DEVICE_CHOICES`, in any case; ``key`` names the
    setting it came from, for the error messages. Raises :class:`ConfigError`
    for any other value, and for ``cuda``/``cuda:N`` when torch is missing or
    sees no GPU. An index past the last GPU is left to torch, which refuses it
    the first time the device is used.
    """
    requested = str(value).strip().lower()
    if requested == "cpu":
        return "cpu"
    if requested != "auto" and not _CUDA.fullmatch(requested):
        raise ConfigError(
            f"{key} must be one of {', '.join(map(repr, DEVICE_CHOICES))}, got {requested!r}"
        )
    try:
        import torch
    except ImportError:
        if requested == "auto":
            return "cpu"
        raise ConfigError(
            f"{key}={requested!r} needs torch; install it with `pip install -e '.[dl]'`"
        ) from None
    if not torch.cuda.is_available():
        if requested == "auto":
            return "cpu"
        raise ConfigError(f"{key}={requested!r} but torch reports no CUDA device")
    return "cuda" if requested == "auto" else requested


def prepare_deterministic_cublas() -> None:
    """Set ``CUBLAS_WORKSPACE_CONFIG`` for deterministic cuBLAS, if it is not set.

    A value already in the environment is kept when it is one of the two
    deterministic ones and is an error otherwise (with deterministic
    algorithms on, cuBLAS would refuse to run with it anyway). If CUDA was
    already initialised in this process the variable may come too late to
    change cuBLAS's workspace, so a warning says so; exporting it in the shell
    before starting Python always works.
    """
    current = os.environ.get(CUBLAS_WORKSPACE_VARIABLE)
    if current is not None:
        if current not in _DETERMINISTIC_WORKSPACES:
            raise ConfigError(
                f"{CUBLAS_WORKSPACE_VARIABLE}={current!r} makes cuBLAS non-deterministic; "
                f"expected one of {', '.join(map(repr, _DETERMINISTIC_WORKSPACES))} or unset"
            )
        return
    os.environ[CUBLAS_WORKSPACE_VARIABLE] = CUBLAS_WORKSPACE_CONFIG
    import torch

    if torch.cuda.is_initialized():
        _LOG.warning(
            "%s was set to %r after CUDA was initialised in this process; if cuBLAS already "
            "ran, it may not take effect and GPU training may not be reproducible. Export it "
            "in the shell before starting Python to be sure",
            CUBLAS_WORKSPACE_VARIABLE,
            CUBLAS_WORKSPACE_CONFIG,
        )
