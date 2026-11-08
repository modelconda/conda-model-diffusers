"""The runtime's hand-off into diffusers (the ``text-to-image`` engine).

``dispatch._run_diffusers`` runs this module with the target environment's Python::

    python -I -m conda_model_diffusers generate <prefix> <weights> <prompt> [--output PATH]
        [--seed N] [--steps N] [--width W] [--height H] [--guidance G]
        [--negative-prompt TEXT] [--no-offload] [--dtype auto|bf16|fp16|fp32]

``weights`` is the verified flat weights directory (it holds ``conda-model.json``). The request is
validated (``generation``) and the pipeline tree checked (``layout``) before torch is imported; the
image is written atomically and stdout carries exactly one line, the written path. The status line,
the seed and any library output go to stderr.

Expected failures print ``<prefix>: <message>`` and exit 1, where ``<prefix>`` is the verb the user
typed (``cm`` or ``conda model``). A bad flag exits 2 (argparse). Unexpected failures from diffusers
or torch keep their traceback.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from conda_model_runtime.dispatch import MSG_PREFIX_ENV, verbose_enabled
from conda_model_runtime.ensure import load_pointer
from conda_model_runtime.exceptions import PointerValidationError
from conda_model_runtime.progress import StatusLine, fmt_elapsed

from . import driver, generation, layout
from .exceptions import (
    DiffusersLayoutError,
    DiffusersOffloadError,
    GenerationRequestError,
)

DEFAULT_MSG_PREFIX = "conda model"
EXPECTED_ERRORS = (
    PointerValidationError,
    DiffusersLayoutError,
    DiffusersOffloadError,
    GenerationRequestError,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="conda_model_diffusers",
        description="Generate one image with an installed diffusers model (invoked by `cm run` / "
        "`conda model run`).",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    gen = commands.add_parser("generate", help="write one PNG for a prompt")
    gen.add_argument("prefix", help="the environment prefix the model is installed in")
    gen.add_argument(
        "weights",
        help="the model's verified weights directory (holds conda-model.json)",
    )
    gen.add_argument("prompt", help="the text prompt")
    gen.add_argument(
        "--output",
        "-o",
        default=None,
        help="PNG to write (default: ./<model>-<UTC time>-<seed>.png); an existing file is replaced",
    )
    gen.add_argument(
        "--seed", type=int, default=None, help="random seed (default: random)"
    )
    gen.add_argument("--steps", type=int, default=None, help="denoising steps")
    gen.add_argument("--width", type=int, default=None, help="image width in pixels")
    gen.add_argument("--height", type=int, default=None, help="image height in pixels")
    gen.add_argument("--guidance", type=float, default=None, help="guidance scale")
    gen.add_argument(
        "--negative-prompt", default=None, help="what to steer away from (if supported)"
    )
    gen.add_argument(
        "--no-offload",
        action="store_true",
        help="keep the whole pipeline on the GPU (faster; needs more memory)",
    )
    gen.add_argument(
        "--dtype",
        choices=generation.DTYPES,
        default="auto",
        help="compute dtype (default: bf16 on a GPU, fp32 on CPU)",
    )
    return parser


def _msg_prefix() -> str:
    return os.environ.get(MSG_PREFIX_ENV) or DEFAULT_MSG_PREFIX


def _read_pointer(weights: str) -> dict:
    path = os.path.join(weights, "conda-model.json")
    try:
        return load_pointer(path)
    except OSError as exc:
        raise PointerValidationError(
            f"could not read the model pointer {path}: {exc}"
        ) from exc


def generate(args: argparse.Namespace) -> int:
    """Write one image for ``args.prompt``. Returns the exit status."""
    msg_prefix = _msg_prefix()
    verbose = verbose_enabled()
    try:
        pointer = _read_pointer(args.weights)
        request = generation.build(
            pointer,
            args.prompt,
            output=args.output,
            seed=args.seed,
            steps=args.steps,
            guidance=args.guidance,
            width=args.width,
            height=args.height,
            negative_prompt=args.negative_prompt,
        )
    except EXPECTED_ERRORS as exc:
        print(f"{msg_prefix}: {exc}", file=sys.stderr)
        return 1

    line = StatusLine(pointer["model_id"], sys.stderr, enabled=not verbose)
    started = time.monotonic()
    for problem in layout.sweep_stale():
        print(f"{msg_prefix}: warning: {problem}", file=sys.stderr)
    print(f"{msg_prefix}: seed {request.seed}", file=sys.stderr)
    line.set("starting diffusers…", since=started, force=True)
    line.start()
    try:
        driver.prepare_environment(verbose)
        with (
            driver.engine_output(),
            layout.prepared(args.weights, pointer) as (
                tree,
                class_name,
            ),
        ):
            import torch

            device = driver.pick_device(torch)
            if device == "cpu":
                line.note(
                    f"{msg_prefix}: no CUDA or MPS device found; generating on the CPU (slow)"
                )
            dtype = driver.pick_dtype(torch, device, args.dtype)
            line.set(f"loading model on {device}…", since=started, force=True)
            pipe = driver.load(
                tree, class_name, device, dtype, not args.no_offload, verbose
            )
            step_started = time.monotonic()

            def on_step(done: int, total: int | None) -> None:
                detail = f"step {done}/{total}" if total else f"step {done}"
                line.set(
                    "generating…",
                    done=done,
                    total=total,
                    detail=detail,
                    since=step_started,
                )

            line.set("generating…", since=step_started, force=True)
            image = driver.generate(pipe, request, on_step, verbose)
            driver.save_png(
                image, request.output, generation.png_metadata(request, pointer)
            )
        line.finish(f"image written in {fmt_elapsed(time.monotonic() - started)}")
    except EXPECTED_ERRORS as exc:
        line.clear()
        print(f"{msg_prefix}: {exc}", file=sys.stderr)
        return 1
    finally:
        line.clear()  # no-op after finish(); erases the live line before any traceback
    sys.stdout.write(request.output + "\n")
    sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return generate(args)
