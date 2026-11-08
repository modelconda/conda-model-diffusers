"""The generation request: CLI flags over the pointer's ``generation`` defaults, plus the output path.

A model's sensible defaults (Z-Image-Turbo wants 9 steps and no classifier-free guidance; another
pipeline wants 28 steps and guidance 3.5) live in its pointer, not in this adapter::

    "generation": {"num_inference_steps": 9, "guidance_scale": 0.0, "width": 1024, "height": 1024}

so the adapter stays model-agnostic and a new diffusers model is a recipe-only change. The
runtime's validator keeps unknown pointer keys; this module validates this one. A key the pointer
omits falls back to the pipeline's own default (the argument is simply not passed).

Everything here is pure: no torch, no diffusers. It runs before any heavy import, so a typo in a
flag fails in milliseconds.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import os
import secrets

from .exceptions import GenerationRequestError

GENERATION_KEY = "generation"
MAX_SEED = 2**32 - 1
MIN_SIDE, MAX_SIDE, SIDE_MULTIPLE = 64, 4096, 8
MAX_STEPS = 1000
DTYPES = ("auto", "bf16", "fp16", "fp32")


@dataclasses.dataclass(frozen=True)
class Request:
    prompt: str
    output: str
    seed: int
    num_inference_steps: int | None = None
    guidance_scale: float | None = None
    width: int | None = None
    height: int | None = None
    negative_prompt: str | None = None
    explicit_output: bool = False

    def pipeline_kwargs(self) -> dict:
        """Keyword arguments for the pipeline call (unset values are left to the pipeline)."""
        kwargs: dict = {"prompt": self.prompt}
        for field in (
            "num_inference_steps",
            "guidance_scale",
            "width",
            "height",
            "negative_prompt",
        ):
            value = getattr(self, field)
            if value is not None:
                kwargs[field] = value
        return kwargs


def _steps(value: object, label: str) -> int:
    if type(value) is not int or not 1 <= value <= MAX_STEPS:
        raise GenerationRequestError(
            f"{label} must be an integer from 1 to {MAX_STEPS}, got {value!r}"
        )
    return value


def _guidance(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise GenerationRequestError(
            f"{label} must be a finite number >= 0, got {value!r}"
        )
    return float(value)


def _side(value: object, label: str) -> int:
    if (
        type(value) is not int
        or not MIN_SIDE <= value <= MAX_SIDE
        or value % SIDE_MULTIPLE
    ):
        raise GenerationRequestError(
            f"{label} must be an integer from {MIN_SIDE} to {MAX_SIDE} and a multiple of "
            f"{SIDE_MULTIPLE}, got {value!r}"
        )
    return value


def pointer_defaults(pointer: dict) -> dict:
    """Validate and return the pointer's ``generation`` defaults (``{}`` if it declares none)."""
    defaults = pointer.get(GENERATION_KEY, {})
    origin = "the pointer's generation"
    if not isinstance(defaults, dict):
        raise GenerationRequestError(f"{origin} defaults must be a JSON object")
    known = {"num_inference_steps", "guidance_scale", "width", "height"}
    unknown = sorted(set(defaults) - known)
    if unknown:
        raise GenerationRequestError(
            f"{origin} defaults have unknown keys: {', '.join(unknown)}"
        )
    checked: dict = {}
    if "num_inference_steps" in defaults:
        checked["num_inference_steps"] = _steps(
            defaults["num_inference_steps"], f"{origin} num_inference_steps"
        )
    if "guidance_scale" in defaults:
        checked["guidance_scale"] = _guidance(
            defaults["guidance_scale"], f"{origin} guidance_scale"
        )
    for field in ("width", "height"):
        if field in defaults:
            checked[field] = _side(defaults[field], f"{origin} {field}")
    return checked


def default_output(
    model_id: str, seed: int, now: datetime.datetime | None = None
) -> str:
    """``<cwd>/<model>-<UTC yyyymmdd-HHMMSS>-<seed>.png``."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return os.path.abspath(f"{model_id}-{now:%Y%m%d-%H%M%S}-{seed}.png")


def check_output(path: str, *, explicit: bool) -> str:
    """Validate the PNG destination. An explicit ``-o`` may overwrite; a default name never does."""
    path = os.path.abspath(path)
    if not path.lower().endswith(".png"):
        raise GenerationRequestError(f"the output must be a .png file, got {path}")
    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        raise GenerationRequestError(f"the output directory does not exist: {parent}")
    if os.path.isdir(path):
        raise GenerationRequestError(f"the output path is a directory: {path}")
    if not explicit and os.path.lexists(path):
        raise GenerationRequestError(
            f"{path} already exists; pass -o to choose the file name"
        )
    return path


def build(
    pointer: dict,
    prompt: str,
    *,
    output: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
    guidance: float | None = None,
    width: int | None = None,
    height: int | None = None,
    negative_prompt: str | None = None,
    now: datetime.datetime | None = None,
) -> Request:
    """The validated request: flags override the pointer's defaults."""
    if not prompt or not prompt.strip():
        raise GenerationRequestError("the prompt is empty")
    if "\x00" in prompt or (negative_prompt and "\x00" in negative_prompt):
        raise GenerationRequestError("the prompt contains a NUL byte")
    values = pointer_defaults(pointer)
    if seed is None:
        seed = secrets.randbelow(MAX_SEED + 1)
    elif type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise GenerationRequestError(
            f"--seed must be an integer from 0 to {MAX_SEED}, got {seed!r}"
        )
    if steps is not None:
        values["num_inference_steps"] = _steps(steps, "--steps")
    if guidance is not None:
        values["guidance_scale"] = _guidance(guidance, "--guidance")
    if width is not None:
        values["width"] = _side(width, "--width")
    if height is not None:
        values["height"] = _side(height, "--height")
    explicit = output is not None
    target = output if explicit else default_output(pointer["model_id"], seed, now)
    return Request(
        prompt=prompt,
        output=check_output(target, explicit=explicit),
        seed=seed,
        negative_prompt=negative_prompt or None,
        explicit_output=explicit,
        **values,
    )


def png_metadata(request: Request, pointer: dict) -> dict[str, str]:
    """Text chunks written into the PNG, enough to reproduce the image."""
    data = {
        "prompt": request.prompt,
        "seed": str(request.seed),
        "model_id": pointer["model_id"],
        "source_revision": str(pointer.get("source_revision", "")),
        "software": "conda-model-diffusers",
    }
    for field in ("num_inference_steps", "guidance_scale", "width", "height"):
        value = getattr(request, field)
        if value is not None:
            data[field] = str(value)
    if request.negative_prompt:
        data["negative_prompt"] = request.negative_prompt
    return data
