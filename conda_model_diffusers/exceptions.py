"""Errors raised by the diffusers adapter."""

from conda_model_runtime.exceptions import ModelMaterializationError

__all__ = ("DiffusersLayoutError", "DiffusersOffloadError", "GenerationRequestError")


class DiffusersLayoutError(ModelMaterializationError):
    """The verified weights could not be arranged into a loadable, trusted diffusers pipeline tree."""


class DiffusersOffloadError(RuntimeError):
    """Model CPU offload could not be enabled."""


class GenerationRequestError(ValueError):
    """The generation request (CLI flags, the pointer's ``generation`` defaults, the output path) is
    invalid. Raised before anything heavy is imported."""
