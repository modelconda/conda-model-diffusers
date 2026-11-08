"""diffusers (text-to-image): runtime hand-off, front ends, adapter, layout and the pointer generator."""

from __future__ import annotations

import datetime
import json
import os
import runpy
import stat
import subprocess
import sys
import time
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_diffusers import driver, generation, layout
from conda_model_diffusers.exceptions import (
    DiffusersLayoutError,
    DiffusersOffloadError,
    GenerationRequestError,
)
from conda_model_plugin import subcommand
from conda_model_runtime import cli, dispatch, ensure
from conda_model_runtime.exceptions import InvalidPromptError, PointerValidationError

ROOT = Path(__file__).resolve().parents[2]
REVISION = "4" * 40
MODEL_INDEX = {
    "_class_name": "StubPipeline",
    "_diffusers_version": "0.36.0",
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "transformer": ["diffusers", "StubTransformer"],
    "text_encoder": ["transformers", "Qwen3Model"],
    "safety_checker": [None, None],
}
PAYLOADS = {
    "transformer__diffusion_pytorch_model.safetensors": b"transformer weights",
    "text_encoder__model.safetensors": b"text encoder weights",
    "model_index.json": json.dumps(MODEL_INDEX).encode(),
    "scheduler__scheduler_config.json": b'{"shift": 3.0}',
    "transformer__config.json": b'{"dim": 8}',
    "text_encoder__config.json": b'{"hidden": 8}',
}
LAYOUT = {
    "transformer__diffusion_pytorch_model.safetensors": "transformer/diffusion_pytorch_model.safetensors",
    "text_encoder__model.safetensors": "text_encoder/model.safetensors",
    "scheduler__scheduler_config.json": "scheduler/scheduler_config.json",
    "transformer__config.json": "transformer/config.json",
    "text_encoder__config.json": "text_encoder/config.json",
}
TREE = sorted(
    [
        "model_index.json",
        *(os.path.normpath(path) for path in LAYOUT.values()),
        layout.LOCK_NAME,
    ]
)
GENERATION = {
    "num_inference_steps": 9,
    "guidance_scale": 0.0,
    "width": 64,
    "height": 64,
}
posix_only = pytest.mark.skipif(
    os.name == "nt", reason="fake adapter scripts are POSIX shell"
)


def _file(filename: str) -> dict:
    payload = PAYLOADS[filename]
    return {
        "filename": filename,
        "source_url": f"https://example.invalid/{REVISION}/{filename}",
        "source_sha256": sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _pointer(**overrides) -> dict:
    pointer = {
        "schema_version": 2,
        "model_id": "tiny-image",
        "format": "diffusers",
        "quant": "f32",
        "engine": "diffusers-engine",
        "task": "text-to-image",
        "license": "Apache-2.0",
        "source_revision": REVISION,
        "weights_subpath": "",
        "files": [_file(name) for name in PAYLOADS],
        "layout": dict(LAYOUT),
        "generation": dict(GENERATION),
    }
    pointer.update(overrides)
    return pointer


@pytest.fixture
def weights(tmp_path: Path) -> tuple[Path, dict]:
    """A verified flat weights dir (as the runtime materializes it) and its pointer."""
    directory = tmp_path / "prefix" / "share" / "conda-model" / "tiny-image"
    directory.mkdir(parents=True)
    pointer = _pointer()
    for name, payload in PAYLOADS.items():
        (directory / name).write_bytes(payload)
    (directory / "conda-model.json").write_text(json.dumps(pointer), encoding="utf-8")
    return directory, pointer


# --- dispatch tables ---------------------------------------------------------------------------


def test_text_to_image_resolves_to_the_diffusers_runner_only():
    pointer = {"task": "text-to-image", "engine": "diffusers-engine"}

    assert dispatch._run_handler_for(pointer) is dispatch._run_diffusers
    assert dispatch._serve_handler_for(pointer) is None
    assert "diffusers-engine" not in dispatch._ENGINE_CHAT
    assert "diffusers-engine" not in dispatch._ENGINE_RUNNERS
    # The declared pair, never an inferred engine.
    assert (
        dispatch._run_handler_for(
            {"task": "text-to-image", "engine": "llamacpp-engine"}
        )
        is None
    )
    assert (
        dispatch._run_handler_for(
            {"task": "text-generation", "engine": "diffusers-engine"}
        )
        is None
    )


def test_diffusers_pointer_may_not_declare_python_files():
    pointer = _pointer()
    pointer["files"].append(
        {
            "filename": "pipeline.py",
            "source_url": f"https://example.invalid/{REVISION}/pipeline.py",
            "source_sha256": "0" * 64,
            "size_bytes": 1,
        }
    )
    with pytest.raises(PointerValidationError, match="must not declare Python files"):
        ensure.validate_pointer(pointer)


def test_diffusers_pointer_with_layout_and_generation_validates():
    pointer = ensure.validate_pointer(_pointer())

    assert pointer["generation"] == GENERATION
    assert pointer["layout"] == LAYOUT


# --- runtime hand-off --------------------------------------------------------------------------

_FAKE_ADAPTER = """#!/bin/sh
printf '%s\\n' "$@" > "$DIFFUSERS_FAKE_DIR/argv"
printf '%s' "$CONDA_MODEL_MSG_PREFIX" > "$DIFFUSERS_FAKE_DIR/msg_prefix"
echo /out/image.png
exit "${DIFFUSERS_FAKE_STATUS:-0}"
"""


@pytest.fixture
def fake_adapter(tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    script = prefix / "bin" / "python"
    script.parent.mkdir(parents=True)
    script.write_text(_FAKE_ADAPTER, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    record = tmp_path / "record"
    record.mkdir()
    monkeypatch.setenv("DIFFUSERS_FAKE_DIR", str(record))
    return SimpleNamespace(prefix=prefix, script=script, record=record)


@posix_only
@pytest.mark.parametrize("msg_prefix", ["cm", "conda model"])
def test_run_diffusers_hands_the_prompt_to_the_adapter(
    fake_adapter, monkeypatch, capfd, msg_prefix
):
    monkeypatch.setattr(dispatch, "MSG_PREFIX", msg_prefix)

    status = dispatch._run_diffusers(
        str(fake_adapter.prefix), "/weights", "a red fox", None, None
    )

    assert status == 0
    assert (fake_adapter.record / "argv").read_text().splitlines() == [
        "-I",
        "-m",
        "conda_model_diffusers",
        "generate",
        str(fake_adapter.prefix),
        "/weights",
        "a red fox",
    ]
    assert (fake_adapter.record / "msg_prefix").read_text() == msg_prefix
    assert (
        capfd.readouterr().out == "/out/image.png\n"
    )  # the adapter's stdout, untouched


@posix_only
def test_run_diffusers_passes_an_absolute_output_and_the_passthrough(
    fake_adapter, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)

    status = dispatch._run_diffusers(
        str(fake_adapter.prefix), "/w", "fox", "fox.png", ["--seed", "7"]
    )

    assert status == 0
    argv = (fake_adapter.record / "argv").read_text().splitlines()
    assert argv[-4:] == ["--output", str(tmp_path / "fox.png"), "--seed", "7"]


@posix_only
def test_run_diffusers_forwards_the_adapter_exit_status(
    fake_adapter, monkeypatch, capfd
):
    monkeypatch.setenv("DIFFUSERS_FAKE_STATUS", "2")

    assert dispatch._run_diffusers(str(fake_adapter.prefix), "/w", "fox") == 2
    assert "diffusers adapter failed" in capfd.readouterr().err


def test_run_diffusers_reports_a_missing_adapter(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not exec")),
    )

    assert dispatch._run_diffusers(str(tmp_path), "/w", "fox") == 1
    err = capsys.readouterr().err
    assert f"Python not found in {tmp_path}" in err
    assert "diffusers-engine -> conda-model-diffusers" in err


# --- front ends --------------------------------------------------------------------------------


class _Handler:
    def __init__(self):
        self.calls: list[tuple] = []

    def __call__(self, *args):
        self.calls.append(args)
        return 0


@pytest.fixture
def image_model(monkeypatch):
    pointer = _pointer()
    handler = _Handler()
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("ptr", pointer))
    monkeypatch.setattr(cli, "_pointer_task", lambda prefix, model: "text-to-image")
    monkeypatch.setattr(cli, "_ensure_present", lambda *a, **k: "/w")
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"tiny-image": dict(pointer, _pointer_path="ptr")},
    )
    monkeypatch.setattr(subcommand, "_ensure_weights", lambda ptr, **k: "/w")
    monkeypatch.setitem(
        dispatch._TASK_RUNNERS, ("text-to-image", "diffusers-engine"), handler
    )
    return handler


@pytest.mark.parametrize(
    "argv,output,prompt",
    [
        (["run", "tiny-image", "a", "red", "fox"], None, "a red fox"),
        (["run", "tiny-image", "a", "fox", "-o", "fox.png"], "fox.png", "a fox"),
        (["run", "tiny-image", "--output", "x.png", "fox"], "x.png", "fox"),
        (["run", "tiny-image", "fox", "--output=y.png"], "y.png", "fox"),
    ],
)
def test_cm_run_passes_prompt_and_output(image_model, argv, output, prompt):
    assert cli.main(argv) == 0
    assert image_model.calls == [(cli._self_prefix(), "/w", prompt, output, [])]


def test_cm_run_forwards_the_passthrough(image_model):
    assert cli.main(["run", "tiny-image", "fox", "--", "--seed", "7"]) == 0
    assert image_model.calls[0][-1] == ["--seed", "7"]


@pytest.mark.parametrize(
    "argv,message",
    [
        (["run", "tiny-image", "fox", "-o"], "-o needs a file path"),
        (
            ["run", "tiny-image", "fox", "-o", "a.png", "-o", "b.png"],
            "give -o/--output once",
        ),
        (["run", "tiny-image"], "needs a prompt"),
    ],
)
def test_cm_run_usage_errors(image_model, capsys, argv, message):
    assert cli.main(argv) == 2
    assert message in capsys.readouterr().err
    assert image_model.calls == []


def test_take_output_only_runs_for_image_models_so_text_prompts_keep_their_words(
    monkeypatch,
):
    seen = []
    monkeypatch.setattr(cli, "_pointer_task", lambda prefix, model: "text-generation")
    monkeypatch.setattr(
        cli,
        "_cmd_run",
        lambda prefix, model, prompt, extra, output=None: (
            seen.append((prompt, output)) or 0
        ),
    )

    assert cli.main(["run", "chat-model", "explain", "-o", "flags"]) == 0
    assert seen == [("explain -o flags", None)]


def test_cm_chat_and_serve_refuse_with_a_run_hint(image_model, capsys):
    assert cli.main(["chat", "tiny-image"]) == 2
    err = capsys.readouterr().err
    assert "text-to-image model -- there's no chat mode" in err
    assert 'cm run tiny-image "a red fox in snow"' in err

    assert cli.main(["serve", "tiny-image"]) == 1
    err = capsys.readouterr().err
    assert "has no serve path here" in err
    assert "cm run tiny-image" in err


def test_plugin_run_passes_prompt_and_output(image_model):
    assert subcommand._cmd_run("/p", "tiny-image", text="a fox", output="fox.png") == 0
    assert image_model.calls == [("/p", "/w", "a fox", "fox.png", [])]


def test_plugin_run_needs_a_prompt(image_model, capsys):
    assert subcommand._cmd_run("/p", "tiny-image", text="") == 2
    assert "text-to-image model -- it needs a prompt" in capsys.readouterr().err


def test_plugin_run_refuses_output_for_other_tasks(monkeypatch, capsys):
    pointer = _pointer(task="text-generation", engine="llamacpp-engine")
    monkeypatch.setattr(
        subcommand,
        "_load_pointers",
        lambda prefix: {"tiny-image": dict(pointer, _pointer_path="ptr")},
    )
    monkeypatch.setattr(
        subcommand,
        "_ensure_weights",
        lambda ptr, **k: (_ for _ in ()).throw(AssertionError("must not fetch")),
    )

    assert subcommand._cmd_run("/p", "tiny-image", text="hi", output="x.png") == 2
    assert "only for text-to-image models" in capsys.readouterr().err


def test_plugin_execute_reads_the_output_flag(image_model, monkeypatch):
    monkeypatch.setattr(subcommand, "_target_prefix", lambda args: "/p")
    monkeypatch.setattr(sys, "argv", ["conda", "model", "run", "tiny-image", "fox"])
    args = Namespace(
        cmd="run",
        model="tiny-image",
        prompt=["fox"],
        prompt_opt=None,
        image=None,
        audio=None,
        image_output="out.png",
        model_verbose=False,
    )

    assert subcommand.execute(args) == 0
    assert image_model.calls == [("/p", "/w", "fox", "out.png", [])]


def test_plugin_chat_and_serve_refuse(image_model, capsys):
    assert subcommand._cmd_chat("/p", "tiny-image") == 2
    err = capsys.readouterr().err
    assert "text-to-image model -- there's no chat mode" in err
    assert "vision" not in err

    assert subcommand._cmd_serve("/p", "tiny-image", "127.0.0.1", "8080", None) == 1
    assert "has no serve path" in capsys.readouterr().err


# --- generation requests -----------------------------------------------------------------------

NOW = datetime.datetime(2026, 10, 18, 12, 30, 5, tzinfo=datetime.timezone.utc)


def test_build_uses_pointer_defaults_and_a_default_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    request = generation.build(_pointer(), "a fox", seed=42, now=NOW)

    assert request.pipeline_kwargs() == {"prompt": "a fox", **GENERATION}
    assert request.output == str(tmp_path / "tiny-image-20261018-123005-42.png")
    assert not request.explicit_output


def test_flags_override_pointer_defaults(tmp_path):
    request = generation.build(
        _pointer(),
        "a fox",
        output=str(tmp_path / "fox.png"),
        seed=0,
        steps=4,
        guidance=1.5,
        width=128,
        height=96,
        negative_prompt="blurry",
    )

    assert request.pipeline_kwargs() == {
        "prompt": "a fox",
        "num_inference_steps": 4,
        "guidance_scale": 1.5,
        "width": 128,
        "height": 96,
        "negative_prompt": "blurry",
    }
    assert request.explicit_output


def test_a_pointer_without_defaults_leaves_them_to_the_pipeline(tmp_path):
    pointer = _pointer()
    del pointer["generation"]

    request = generation.build(pointer, "fox", output=str(tmp_path / "a.png"), seed=1)

    assert request.pipeline_kwargs() == {"prompt": "fox"}


def test_the_seed_defaults_to_a_random_value(tmp_path):
    request = generation.build(_pointer(), "fox", output=str(tmp_path / "a.png"))

    assert 0 <= request.seed <= generation.MAX_SEED


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"steps": 0}, "--steps must be an integer from 1"),
        ({"guidance": -1.0}, "--guidance must be a finite number"),
        ({"guidance": float("nan")}, "--guidance must be a finite number"),
        ({"width": 100}, "--width must be an integer from 64 to 4096 and a multiple"),
        ({"height": 32}, "--height must be"),
        ({"seed": -1}, "--seed must be an integer"),
        ({"seed": 2**32}, "--seed must be an integer"),
    ],
)
def test_bad_flags_are_rejected(tmp_path, kwargs, message):
    with pytest.raises(GenerationRequestError, match=message):
        generation.build(_pointer(), "fox", output=str(tmp_path / "a.png"), **kwargs)


@pytest.mark.parametrize(
    "defaults,message",
    [
        ([], "must be a JSON object"),
        ({"steps": 9}, "unknown keys: steps"),
        ({"num_inference_steps": True}, "num_inference_steps must be an integer"),
        ({"guidance_scale": "0"}, "guidance_scale must be a finite number"),
        ({"width": 1001}, "width must be an integer"),
    ],
)
def test_bad_pointer_defaults_are_rejected(tmp_path, defaults, message):
    with pytest.raises(GenerationRequestError, match=message):
        generation.build(
            _pointer(generation=defaults), "fox", output=str(tmp_path / "a.png")
        )


@pytest.mark.parametrize("prompt", ["", "   ", "a\x00b"])
def test_bad_prompts_are_rejected(tmp_path, prompt):
    with pytest.raises(GenerationRequestError):
        generation.build(_pointer(), prompt, output=str(tmp_path / "a.png"))


def test_output_checks(tmp_path):
    with pytest.raises(GenerationRequestError, match="must be a .png file"):
        generation.check_output(str(tmp_path / "a.jpg"), explicit=True)
    with pytest.raises(GenerationRequestError, match="directory does not exist"):
        generation.check_output(str(tmp_path / "missing" / "a.png"), explicit=True)
    (tmp_path / "dir.png").mkdir()
    with pytest.raises(GenerationRequestError, match="is a directory"):
        generation.check_output(str(tmp_path / "dir.png"), explicit=True)
    existing = tmp_path / "taken.png"
    existing.write_bytes(b"old")
    assert generation.check_output(str(existing), explicit=True) == str(existing)
    with pytest.raises(GenerationRequestError, match="already exists"):
        generation.check_output(str(existing), explicit=False)


def test_png_metadata_records_how_to_reproduce(tmp_path):
    request = generation.build(
        _pointer(), "fox", output=str(tmp_path / "a.png"), seed=5
    )

    assert generation.png_metadata(request, _pointer()) == {
        "prompt": "fox",
        "seed": "5",
        "model_id": "tiny-image",
        "source_revision": REVISION,
        "software": "conda-model-diffusers",
        "num_inference_steps": "9",
        "guidance_scale": "0.0",
        "width": "64",
        "height": "64",
    }


# --- layout ------------------------------------------------------------------------------------


def test_placement_needs_model_index_at_the_root():
    pointer = _pointer(layout={**LAYOUT, "model_index.json": "extra/model_index.json"})

    with pytest.raises(
        DiffusersLayoutError, match="model_index.json at the pipeline root"
    ):
        layout.placement(pointer)


def test_check_model_index_returns_the_pipeline_class():
    placed = layout.placement(_pointer())

    assert layout.check_model_index(MODEL_INDEX, placed) == "StubPipeline"


@pytest.mark.parametrize(
    "change,message",
    [
        ({"scheduler": ["my_repo_module", "Sched"]}, "comes from 'my_repo_module'"),
        (
            {"vae": ["diffusers", "AutoencoderKL"]},
            "does not lay out the 'vae' component",
        ),
        ({"scheduler": "diffusers"}, "is not a \\[library, class\\] pair"),
        ({"_class_name": ""}, "names no pipeline class"),
    ],
)
def test_check_model_index_refuses_untrusted_or_missing_components(change, message):
    placed = layout.placement(_pointer())

    with pytest.raises(DiffusersLayoutError, match=message):
        layout.check_model_index({**MODEL_INDEX, **change}, placed)


def test_prepared_builds_and_removes_the_tree(weights, tmp_path, monkeypatch):
    directory, pointer = weights
    monkeypatch.setattr(layout.tempfile, "tempdir", str(tmp_path))

    with layout.prepared(str(directory), pointer) as (tree, class_name):
        found = sorted(
            os.path.relpath(os.path.join(root, name), tree)
            for root, _, names in os.walk(tree)
            for name in names
        )
        assert found == TREE
        assert class_name == "StubPipeline"
        with open(os.path.join(tree, "transformer", "config.json"), "rb") as fh:
            assert fh.read() == PAYLOADS["transformer__config.json"]

    assert not os.path.exists(tree)


def test_prepared_refuses_untrusted_components_before_linking(
    weights, tmp_path, monkeypatch
):
    directory, pointer = weights
    index = {**MODEL_INDEX, "scheduler": ["evil", "Sched"]}
    (directory / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr(layout.tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()

    with pytest.raises(DiffusersLayoutError, match="comes from 'evil'"):
        with layout.prepared(str(directory), pointer):
            pass
    assert list((tmp_path / "tmp").iterdir()) == []


def test_prepared_reports_missing_weights(weights):
    directory, pointer = weights
    (directory / "transformer__config.json").unlink()

    with pytest.raises(DiffusersLayoutError, match="missing transformer__config.json"):
        with layout.prepared(str(directory), pointer):
            pass


def test_sweep_stale_removes_only_old_unlocked_trees(tmp_path):
    old = tmp_path / f"{layout.TEMP_PREFIX}old"
    fresh = tmp_path / f"{layout.TEMP_PREFIX}fresh"
    other = tmp_path / "unrelated"
    for path in (old, fresh, other):
        path.mkdir()
    past = time.time() - 2 * layout.STALE_SECONDS
    os.utime(old, (past, past))
    os.utime(other, (past, past))

    assert layout.sweep_stale(str(tmp_path)) == []
    assert not old.exists() and fresh.exists() and other.exists()


@pytest.fixture
def fake_diffusers(monkeypatch):
    class Pipe:
        def __init__(self):
            self.calls = []
            self.offload_error = None

        def to(self, device):
            self.calls.append(("to", device))
            return self

        def enable_model_cpu_offload(self, device=None):
            self.calls.append(("offload", device))
            if self.offload_error is not None:
                raise self.offload_error

    pipe = Pipe()
    diffusers = SimpleNamespace(
        StubPipeline=object(),
        DiffusionPipeline=SimpleNamespace(from_pretrained=lambda *args, **kwargs: pipe),
    )
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    return pipe


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize(
    "error_type", [TypeError, ValueError, RuntimeError, NotImplementedError]
)
def test_load_fails_without_falling_back_when_offload_fails(
    fake_diffusers, device, error_type
):
    error = error_type("internal failure details")
    fake_diffusers.offload_error = error

    with pytest.raises(DiffusersOffloadError) as caught:
        driver.load("/tree", "StubPipeline", device, "dtype", offload=True)

    assert caught.value.__cause__ is error
    assert str(caught.value) == (
        f"could not enable model CPU offload on {device} ({error_type.__name__}); "
        f"rerun with --no-offload after `--` to keep the whole pipeline on the {device} "
        "(needs more GPU memory)"
    )
    assert fake_diffusers.calls == [("offload", device)]


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_load_without_offload_places_pipeline_on_device(fake_diffusers, device):
    assert (
        driver.load("/tree", "StubPipeline", device, "dtype", offload=False)
        is fake_diffusers
    )
    assert fake_diffusers.calls == [("to", device)]


def test_load_on_cpu_does_not_enable_offload(fake_diffusers):
    assert (
        driver.load("/tree", "StubPipeline", "cpu", "dtype", offload=True)
        is fake_diffusers
    )
    assert fake_diffusers.calls == [("to", "cpu")]


# --- the adapter, run as a process against stub torch/diffusers/PIL packages -------------------

_STUB_TORCH = """
import os

bfloat16, float16, float32 = "bfloat16", "float16", "float32"
_IMPORT_ENV = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE")}


class _Cuda:
    @staticmethod
    def is_available():
        return os.environ.get("STUB_DEVICE") == "cuda"

    @staticmethod
    def is_bf16_supported():
        return True


class _Mps:
    @staticmethod
    def is_available():
        return os.environ.get("STUB_DEVICE") == "mps"


class _Backends:
    mps = _Mps()


cuda = _Cuda()
backends = _Backends()


class Generator:
    def __init__(self, device="cpu"):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self
"""

_STUB_DIFFUSERS = """
import json
import os

import torch

__version__ = "0.0-stub"
_LOG = {}


def _save_log():
    with open(os.environ["DIFFUSERS_STUB_LOG"], "w") as fh:
        json.dump(_LOG, fh)


class _Image:
    def save(self, handle, format=None, pnginfo=None):
        handle.write(b"\\x89PNG\\r\\n\\x1a\\n")
        handle.write(json.dumps({"format": format, "text": pnginfo.text}).encode())


class _Result:
    def __init__(self):
        self.images = [_Image()]


class _Pipe:
    def to(self, device):
        _LOG["placement"] = ["to", device]
        return self

    def enable_model_cpu_offload(self, device=None):
        _LOG["placement"] = ["offload", device]
        if os.environ.get("STUB_OFFLOAD_FAIL") == "1":
            _save_log()
            raise RuntimeError("internal failure details")

    def set_progress_bar_config(self, disable=False):
        _LOG["progress_disabled"] = disable

    def __call__(self, prompt, negative_prompt=None, num_inference_steps=50, guidance_scale=5.0,
                 width=1024, height=1024, generator=None, callback_on_step_end=None):
        print("diffusers notice on stdout")
        steps = num_inference_steps
        for step in range(steps):
            if callback_on_step_end is not None:
                callback_on_step_end(self, step, 0, {})
        _LOG["call"] = {
            "prompt": prompt, "negative_prompt": negative_prompt, "steps": steps,
            "guidance_scale": guidance_scale, "width": width, "height": height,
            "seed": generator.seed, "generator_device": generator.device,
        }
        _save_log()
        return _Result()


class DiffusionPipeline:
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        tree = sorted(
            os.path.relpath(os.path.join(root, name), path)
            for root, _, names in os.walk(path)
            for name in names
        )
        _LOG["load"] = {"tree": tree, "kwargs": {k: str(v) for k, v in kwargs.items()},
                        "import_env": torch._IMPORT_ENV,
                        "load_env": {k: os.environ.get(k) for k in
                                     ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE")}}
        return _Pipe()


class StubPipeline(DiffusionPipeline):
    pass
"""

_STUB_PNG_PLUGIN = """
class PngInfo:
    def __init__(self):
        self.text = {}

    def add_itxt(self, key, value):
        self.text[key] = value
"""


@pytest.fixture
def stub_adapter(weights, tmp_path):
    directory, _ = weights
    stubs = tmp_path / "stubs"
    (stubs / "torch").mkdir(parents=True)
    (stubs / "torch" / "__init__.py").write_text(_STUB_TORCH, encoding="utf-8")
    (stubs / "diffusers").mkdir()
    (stubs / "diffusers" / "__init__.py").write_text(_STUB_DIFFUSERS, encoding="utf-8")
    (stubs / "PIL").mkdir()
    (stubs / "PIL" / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "PIL" / "PngImagePlugin.py").write_text(_STUB_PNG_PLUGIN, encoding="utf-8")
    log = tmp_path / "diffusers.json"
    temp = tmp_path / "tmp"
    temp.mkdir()
    work = tmp_path / "work"
    work.mkdir()

    def run(*args: str, **extra_env):
        environ = dict(
            os.environ,
            PYTHONPATH=str(stubs),
            DIFFUSERS_STUB_LOG=str(log),
            TMPDIR=str(temp),
            TMP=str(temp),
            TEMP=str(temp),
        )
        for name in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "DIFFUSERS_OFFLINE",
            "STUB_DEVICE",
            "STUB_OFFLOAD_FAIL",
            dispatch.MSG_PREFIX_ENV,
        ):
            environ.pop(name, None)
        environ.update(extra_env)
        argv = [
            sys.executable,
            "-m",
            "conda_model_diffusers",
            "generate",
            str(tmp_path / "prefix"),
            str(directory),
            *args,
        ]
        return subprocess.run(
            argv, capture_output=True, text=True, env=environ, cwd=work
        )

    def seen() -> dict:
        return json.loads(log.read_text())

    return SimpleNamespace(run=run, seen=seen, log=log, temp=temp, work=work)


def _png_text(path: Path) -> dict:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    return json.loads(data[8:])


def test_adapter_generates_offline_and_prints_only_the_path(stub_adapter, tmp_path):
    output = tmp_path / "fox.png"

    proc = stub_adapter.run("a red fox", "--output", str(output), "--seed", "7")

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{output}\n"  # only the path on stdout
    assert "diffusers notice on stdout" in proc.stderr
    assert "seed 7" in proc.stderr
    assert "no CUDA or MPS device found" in proc.stderr
    assert "tiny-image  image written in" in proc.stderr
    seen = stub_adapter.seen()
    assert seen["load"]["tree"] == TREE
    assert seen["load"]["kwargs"] == {
        "torch_dtype": "float32",
        "local_files_only": "True",
        "use_safetensors": "True",
    }
    offline = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DIFFUSERS_OFFLINE": "1",
    }
    assert seen["load"]["import_env"] == offline
    assert seen["load"]["load_env"] == offline
    assert seen["placement"] == ["to", "cpu"]
    assert seen["call"] == {
        "prompt": "a red fox",
        "negative_prompt": None,
        "steps": 9,
        "guidance_scale": 0.0,
        "width": 64,
        "height": 64,
        "seed": 7,
        "generator_device": "cpu",
    }
    text = _png_text(output)
    assert text["format"] == "PNG"
    assert text["text"]["prompt"] == "a red fox"
    assert text["text"]["seed"] == "7"
    assert text["text"]["source_revision"] == REVISION
    assert list(stub_adapter.temp.iterdir()) == []  # the temp tree is gone
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".partial")] == []
    if os.name != "nt":  # the umask decides, not the 0600 of a temporary file
        umask = os.umask(0)
        os.umask(umask)
        assert stat.S_IMODE(output.stat().st_mode) == 0o666 & ~umask


def test_adapter_flags_override_the_pointer_defaults(stub_adapter, tmp_path):
    proc = stub_adapter.run(
        "fox",
        "-o",
        str(tmp_path / "a.png"),
        "--steps",
        "3",
        "--width",
        "128",
        "--height",
        "96",
        "--guidance",
        "2.5",
        "--negative-prompt",
        "blurry",
    )

    assert proc.returncode == 0, proc.stderr
    call = stub_adapter.seen()["call"]
    assert (call["steps"], call["width"], call["height"]) == (3, 128, 96)
    assert call["guidance_scale"] == 2.5
    assert call["negative_prompt"] == "blurry"


def test_adapter_default_output_name_is_in_the_working_directory(stub_adapter):
    proc = stub_adapter.run("fox", "--seed", "11")

    assert proc.returncode == 0, proc.stderr
    path = Path(proc.stdout.strip())
    assert path.parent == stub_adapter.work
    assert path.name.startswith("tiny-image-") and path.name.endswith("-11.png")
    assert path.is_file()


@pytest.mark.parametrize(
    "device,offload_args,placement,dtype",
    [
        ("cuda", (), ["offload", "cuda"], "bfloat16"),
        ("cuda", ("--no-offload",), ["to", "cuda"], "bfloat16"),
        ("mps", (), ["offload", "mps"], "bfloat16"),
        ("cuda", ("--dtype", "fp16"), ["offload", "cuda"], "float16"),
    ],
)
def test_adapter_places_the_pipeline_per_device(
    stub_adapter, tmp_path, device, offload_args, placement, dtype
):
    proc = stub_adapter.run(
        "fox", "-o", str(tmp_path / "a.png"), *offload_args, STUB_DEVICE=device
    )

    assert proc.returncode == 0, proc.stderr
    seen = stub_adapter.seen()
    assert seen["placement"] == placement
    assert seen["load"]["kwargs"]["torch_dtype"] == dtype
    assert "no CUDA or MPS device found" not in proc.stderr


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize("msg_prefix", ["cm", "conda model"])
def test_adapter_reports_offload_failure_without_generating(
    stub_adapter, tmp_path, device, msg_prefix
):
    output = tmp_path / "a.png"

    proc = stub_adapter.run(
        "fox",
        "-o",
        str(output),
        STUB_DEVICE=device,
        STUB_OFFLOAD_FAIL="1",
        CONDA_MODEL_MSG_PREFIX=msg_prefix,
    )

    assert proc.returncode == 1
    assert proc.stdout == ""
    assert (
        f"{msg_prefix}: could not enable model CPU offload on {device} (RuntimeError); "
        f"rerun with --no-offload after `--` to keep the whole pipeline on the {device} "
        "(needs more GPU memory)"
    ) in proc.stderr
    assert "internal failure details" not in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not output.exists()
    assert stub_adapter.seen()["placement"] == ["offload", device]
    assert "call" not in stub_adapter.seen()
    assert list(stub_adapter.temp.iterdir()) == []


def test_adapter_can_explicitly_disable_failing_offload(stub_adapter, tmp_path):
    output = tmp_path / "a.png"

    proc = stub_adapter.run(
        "fox",
        "-o",
        str(output),
        "--no-offload",
        STUB_DEVICE="cuda",
        STUB_OFFLOAD_FAIL="1",
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{output}\n"
    assert output.is_file()
    assert stub_adapter.seen()["placement"] == ["to", "cuda"]
    assert stub_adapter.seen()["call"]["prompt"] == "fox"


def test_adapter_rejects_bad_flags_before_loading(stub_adapter, tmp_path):
    proc = stub_adapter.run(
        "fox",
        "-o",
        str(tmp_path / "a.png"),
        "--steps",
        "0",
        CONDA_MODEL_MSG_PREFIX="cm",
    )

    assert proc.returncode == 1
    assert proc.stderr.strip().startswith("cm: --steps must be an integer")
    assert "Traceback" not in proc.stderr
    assert proc.stdout == ""
    assert not stub_adapter.log.exists()


def test_adapter_unknown_flag_is_a_usage_error(stub_adapter):
    proc = stub_adapter.run("fox", "--temp", "0.1")

    assert proc.returncode == 2
    assert "unrecognized arguments: --temp" in proc.stderr


def test_adapter_refuses_an_untrusted_pipeline(stub_adapter, weights, tmp_path):
    directory, _ = weights
    index = {**MODEL_INDEX, "transformer": ["repo_code", "Evil"]}
    (directory / "model_index.json").write_text(json.dumps(index), encoding="utf-8")

    proc = stub_adapter.run("fox", "-o", str(tmp_path / "a.png"))

    assert proc.returncode == 1
    assert "comes from 'repo_code'" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not stub_adapter.log.exists()
    assert not (tmp_path / "a.png").exists()


def test_adapter_reports_a_pipeline_class_missing_from_diffusers(
    stub_adapter, weights, tmp_path
):
    directory, _ = weights
    index = {**MODEL_INDEX, "_class_name": "FuturePipeline"}
    (directory / "model_index.json").write_text(json.dumps(index), encoding="utf-8")

    proc = stub_adapter.run("fox", "-o", str(tmp_path / "a.png"))

    assert proc.returncode == 1
    assert (
        "has no FuturePipeline; this model needs a newer diffusers-engine"
        in proc.stderr
    )


def test_adapter_help_does_not_import_torch_or_diffusers():
    code = (
        "import sys, runpy\n"
        "sys.argv = ['conda_model_diffusers', '--help']\n"
        "try:\n"
        "    runpy.run_module('conda_model_diffusers', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, exc.code\n"
        "assert 'torch' not in sys.modules and 'diffusers' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr
    assert "generate" in proc.stdout


# --- pointer generator -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def make_pointer() -> dict:
    return runpy.run_path(str(ROOT / "scripts" / "make_hf_pointer.py"))


def _tree_entries() -> list[dict]:
    """What ``_tree`` returns: files only (it drops directory entries itself)."""
    entries = []
    for name, payload in PAYLOADS.items():
        path = LAYOUT.get(name, name)
        entry = {"type": "file", "path": path, "size": len(payload)}
        if path.endswith(".safetensors"):
            entry["lfs"] = {"oid": sha256(payload).hexdigest(), "size": len(payload)}
        entries.append(entry)
    entries += [
        {"type": "file", "path": "assets/showcase.webp", "size": 3},
        {"type": "file", "path": "README.md", "size": 3},
    ]
    return entries


def _args(**overrides) -> Namespace:
    args = Namespace(
        repo="org/tiny-image",
        revision=REVISION,
        model_id="tiny-image",
        format="diffusers",
        quant="f32",
        engine="diffusers-engine",
        license="Apache-2.0",
        task="text-to-image",
        exclude=None,
        flatten_layout=True,
        generation=json.dumps(GENERATION),
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.fixture
def hub(make_pointer, monkeypatch):
    build = make_pointer["build_pointer"]
    payload_by_path = {LAYOUT.get(name, name): data for name, data in PAYLOADS.items()}

    def hashed(url):
        path = url.split(f"/resolve/{REVISION}/", 1)[1]
        data = payload_by_path[path]
        return sha256(data).hexdigest(), len(data)

    monkeypatch.setitem(build.__globals__, "_tree", lambda repo, rev: _tree_entries())
    monkeypatch.setitem(build.__globals__, "_hash_download", hashed)
    return SimpleNamespace(build=build, error=make_pointer["PointerGenerationError"])


def test_flatten_maps_nested_paths_to_flat_names(make_pointer):
    names, mapping = make_pointer["flatten"](
        ["model_index.json", "vae/config.json", "transformer/config.json"]
    )

    assert names == {
        "model_index.json": "model_index.json",
        "vae/config.json": "vae__config.json",
        "transformer/config.json": "transformer__config.json",
    }
    assert mapping == {
        "vae__config.json": "vae/config.json",
        "transformer__config.json": "transformer/config.json",
    }


def test_flatten_refuses_deep_or_colliding_paths(make_pointer):
    error = make_pointer["PointerGenerationError"]
    with pytest.raises(error, match="more than one directory deep"):
        make_pointer["flatten"](["a/b/c.json"])
    with pytest.raises(error, match="flatten to the same filename"):
        make_pointer["flatten"](["a/b.json", "a__b.json"])


def test_build_pointer_flattens_a_diffusers_repo(hub):
    pointer = hub.build(_args())

    assert pointer["layout"] == LAYOUT
    assert pointer["generation"] == GENERATION
    filenames = [f["filename"] for f in pointer["files"]]
    assert sorted(filenames) == sorted(PAYLOADS)
    assert filenames[0].endswith(".safetensors")
    assert not any("assets" in name or name == "README.md" for name in filenames)
    by_name = {f["filename"]: f for f in pointer["files"]}
    assert by_name["transformer__config.json"]["source_url"].endswith(
        f"/resolve/{REVISION}/transformer/config.json"
    )
    assert (
        by_name["transformer__config.json"]["source_sha256"]
        == sha256(PAYLOADS["transformer__config.json"]).hexdigest()
    )
    # The adapter accepts what the generator emits.
    assert layout.check_model_index(MODEL_INDEX, layout.placement(pointer))


def test_build_pointer_refuses_nested_files_without_the_flag(hub):
    with pytest.raises(hub.error, match="need --flatten-layout"):
        hub.build(_args(flatten_layout=False, generation=None))


def test_build_pointer_rejects_bad_generation_json(hub):
    with pytest.raises(hub.error, match="--generation is not JSON"):
        hub.build(_args(generation="{nope"))
    with pytest.raises(hub.error, match="must be a JSON object"):
        hub.build(_args(generation="[1]"))


def test_tree_lists_recursively_and_follows_pagination(make_pointer, monkeypatch):
    tree = make_pointer["_tree"]
    pages = {
        "first": ([{"type": "file", "path": "a"}], '<https://hub/next>; rel="next"'),
        "https://hub/next": ([{"type": "file", "path": "b/c"}], ""),
    }
    requested = []

    class _Response:
        def __init__(self, body, link):
            self._body, self.headers = body, {"Link": link}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *a):
            return json.dumps(self._body).encode()

    def get(url, attempts=5):
        requested.append(url)
        body, link = pages["first" if "recursive=true" in url else url]
        return _Response(body, link)

    monkeypatch.setitem(tree.__globals__, "_get", get)

    assert [e["path"] for e in tree("org/repo", REVISION)] == ["a", "b/c"]
    assert "recursive=true" in requested[0]
    assert requested[1] == "https://hub/next"


# --- the checked-in model recipe ---------------------------------------------------------------


def test_z_image_turbo_pointer_is_a_trusted_complete_pipeline():
    path = ROOT / "recipes" / "z-image-turbo" / "conda-model.json"
    pointer = ensure.load_pointer(str(path))

    assert pointer["task"] == "text-to-image"
    assert pointer["engine"] == "diffusers-engine"
    assert pointer["format"] == "diffusers"
    placed = layout.placement(pointer)
    index = {
        "_class_name": "ZImagePipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3Model"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["diffusers", "ZImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    assert layout.check_model_index(index, placed) == "ZImagePipeline"
    assert generation.pointer_defaults(pointer) == {
        "num_inference_steps": 9,
        "guidance_scale": 0.0,
        "width": 1024,
        "height": 1024,
    }


def test_invalid_prompt_from_the_runtime_handler(monkeypatch):
    monkeypatch.setattr(
        dispatch.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not exec")),
    )
    with pytest.raises(InvalidPromptError):
        dispatch._run_diffusers("/p", "/w", "a\x00b")
