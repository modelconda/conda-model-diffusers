"""diffusers, driven in-process: pick a device, load the prepared pipeline tree, generate, save a PNG.

``prepare_environment`` must run before anything imports diffusers, transformers or huggingface_hub:
it forces hard-offline mode, so the verified local tree is the only source and a missing file fails
loudly instead of quietly downloading from the Hub.

The pipeline is always loaded with ``local_files_only=True`` and ``use_safetensors=True`` and never
with ``custom_pipeline`` or ``trust_remote_code``; ``layout.check_model_index`` has already refused
any component that is not a diffusers or transformers class.

Device: CUDA, then Apple MPS, then CPU. On an accelerator the pipeline uses model CPU offload by
default (each component moves to the device only while it runs), which is what keeps a 6B
transformer plus a 4B text encoder inside a 16 GB card. Loading stops if offload cannot be enabled;
``--no-offload`` explicitly keeps everything resident and needs more GPU memory. The seed drives a CPU
``torch.Generator``, so the same seed gives the same latents on any device.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
import tempfile
from typing import TYPE_CHECKING, Any

from .exceptions import DiffusersLayoutError, DiffusersOffloadError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from .generation import Request


def prepare_environment(verbose: bool = False) -> None:
    """Hard-offline Hugging Face settings; call before diffusers loads anything."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DIFFUSERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    if not verbose:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


@contextlib.contextmanager
def engine_output() -> Iterator[None]:
    """Send library prints to stderr so stdout carries only the written path."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def pick_device(torch: Any) -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(torch: Any, device: str, requested: str = "auto") -> Any:
    """bf16 on an accelerator (fp16 on a CUDA card without bf16), fp32 on CPU, unless overridden."""
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if requested == "fp32":
        return torch.float32
    if device == "cuda":
        supported = getattr(torch.cuda, "is_bf16_supported", lambda: True)
        return torch.bfloat16 if supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


def load(
    tree: str,
    class_name: str,
    device: str,
    dtype: Any,
    offload: bool,
    verbose: bool = False,
) -> Any:
    """Load the pipeline from the prepared tree and place it on ``device``."""
    import diffusers

    if not verbose:
        # The "Loading pipeline components" bar; the status line already says what is happening.
        with contextlib.suppress(AttributeError):
            diffusers.utils.logging.disable_progress_bar()
    if not hasattr(diffusers, class_name):
        raise DiffusersLayoutError(
            f"the installed diffusers {getattr(diffusers, '__version__', '?')} has no "
            f"{class_name}; this model needs a newer diffusers-engine"
        )
    pipe = diffusers.DiffusionPipeline.from_pretrained(
        tree,
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
    )
    if device == "cpu" or not offload:
        return pipe.to(device)
    try:
        pipe.enable_model_cpu_offload(device=device)
    except (TypeError, ValueError, RuntimeError, NotImplementedError) as exc:
        raise DiffusersOffloadError(
            f"could not enable model CPU offload on {device} ({type(exc).__name__}); "
            f"rerun with --no-offload after `--` to keep the whole pipeline on the {device} "
            "(needs more GPU memory)"
        ) from exc
    return pipe


def _call_parameters(pipe: Any) -> set[str]:
    try:
        return set(inspect.signature(pipe.__call__).parameters)
    except (TypeError, ValueError):
        return set()


def generate(
    pipe: Any,
    request: Request,
    on_step: Callable[[int, int | None], None] | None = None,
    verbose: bool = False,
) -> Any:
    """Run the pipeline once; return the first PIL image."""
    import torch

    kwargs = request.pipeline_kwargs()
    accepted = _call_parameters(pipe)
    if request.negative_prompt and accepted and "negative_prompt" not in accepted:
        raise DiffusersLayoutError(
            f"{type(pipe).__name__} does not take a negative prompt"
        )
    kwargs["generator"] = torch.Generator(device="cpu").manual_seed(request.seed)
    total = request.num_inference_steps
    if on_step is not None and "callback_on_step_end" in accepted:

        def _callback(_pipe: Any, step: int, _timestep: Any, tensors: dict) -> dict:
            on_step(step + 1, total)
            return tensors

        kwargs["callback_on_step_end"] = _callback
    with contextlib.suppress(AttributeError):
        pipe.set_progress_bar_config(disable=not verbose)
    result = pipe(**kwargs)
    return result.images[0]


def save_png(image: Any, path: str, metadata: dict[str, str]) -> None:
    """Write ``image`` to ``path`` atomically (temp file in the same directory, then replace)."""
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    for key, value in metadata.items():
        info.add_itxt(key, value)
    directory, name = os.path.split(path)
    handle = tempfile.NamedTemporaryFile(
        dir=directory, prefix=f".{name}.", suffix=".partial", delete=False
    )
    temporary = handle.name
    try:
        with handle:
            image.save(handle, format="PNG", pnginfo=info)
        # NamedTemporaryFile creates 0600; give the image the permissions a plain open() would.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temporary, 0o666 & ~umask)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
