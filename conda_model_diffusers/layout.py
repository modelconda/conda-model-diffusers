"""Arrange the verified flat weights into the pipeline tree ``DiffusionPipeline.from_pretrained`` loads.

The runtime materializes every declared file FLAT in ``<prefix>/share/conda-model/<id>/`` (one
hardlink per filename into the shared cache). A diffusers pipeline is a DIRECTORY::

    model_index.json
    scheduler/scheduler_config.json
    text_encoder/config.json
    text_encoder/model-00001-of-00003.safetensors
    ...
    vae/diffusion_pytorch_model.safetensors

Several components share file names (``config.json``), so a pointer declares unique flat names
(``transformer__config.json``) and a ``layout`` map back to ``transformer/config.json``.
``prepared`` builds the tree in a private temp dir (``conda-model-diffusers-*`` under
``tempfile.gettempdir()``) and removes it afterwards. It links, never copies: a symlink first, then a
hardlink (Windows without the symlink privilege), else ``DiffusersLayoutError``.

Before anything is linked, ``check_model_index`` reads ``model_index.json`` and refuses a pipeline
diffusers could only load by running repository code: every component must come from the
``diffusers`` or ``transformers`` library, and every component directory must be laid out (a
missing one would make diffusers fall back to the Hub, or fail late).

A crash can leave a temp tree behind; ``sweep_stale`` (run at adapter start-up) removes this user's
trees older than a day, skipping any whose owner is still running (each live tree holds an OS lock
on its ``.lock`` file).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import sys
import tempfile
import time
from typing import TYPE_CHECKING

from conda_model_runtime.ensure import validate_layout

from .exceptions import DiffusersLayoutError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import IO

TEMP_PREFIX = "conda-model-diffusers-"
LOCK_NAME = ".lock"
STALE_SECONDS = 24 * 60 * 60
MODEL_INDEX = "model_index.json"
# Component libraries diffusers resolves to classes it ships (or transformers ships). Anything else
# in model_index.json names a module diffusers would import from the repository itself.
TRUSTED_LIBRARIES = frozenset({"diffusers", "transformers"})


def placement(pointer: dict) -> dict[str, str]:
    """Map each declared filename to its subpath in the tree; the tree must hold model_index.json."""
    filenames = [file["filename"] for file in pointer["files"]]
    try:
        placed = validate_layout(pointer.get("layout", {}), filenames)
    except ValueError as exc:
        raise DiffusersLayoutError(f"the pointer's layout is invalid: {exc}") from exc
    if MODEL_INDEX not in placed.values():
        raise DiffusersLayoutError(
            f"the pointer does not lay out {MODEL_INDEX} at the pipeline root; "
            "it is not a diffusers pipeline"
        )
    return placed


def check_model_index(index: object, placed: dict[str, str]) -> str:
    """Validate a parsed ``model_index.json`` against the laid-out tree. Returns the pipeline class.

    Raises ``DiffusersLayoutError`` for an untrusted component library or a missing component."""
    if not isinstance(index, dict):
        raise DiffusersLayoutError(f"{MODEL_INDEX} is not a JSON object")
    class_name = index.get("_class_name")
    if not isinstance(class_name, str) or not class_name:
        raise DiffusersLayoutError(
            f"{MODEL_INDEX} names no pipeline class (_class_name)"
        )
    directories = {path.split("/", 1)[0] for path in placed.values() if "/" in path}
    for name, spec in sorted(index.items()):
        if name.startswith("_"):
            continue
        if spec is None or spec == [None, None]:
            continue  # an optional component this pipeline does not use
        if (
            not isinstance(spec, list)
            or len(spec) != 2
            or not all(isinstance(part, str) and part for part in spec)
        ):
            raise DiffusersLayoutError(
                f"{MODEL_INDEX} component {name!r} is not a [library, class] pair: {spec!r}"
            )
        library, _ = spec
        if library not in TRUSTED_LIBRARIES:
            raise DiffusersLayoutError(
                f"{MODEL_INDEX} component {name!r} comes from {library!r}; only components from "
                f"{' or '.join(sorted(TRUSTED_LIBRARIES))} can load without running repository code"
            )
        if name not in directories:
            raise DiffusersLayoutError(
                f"the pointer does not lay out the {name!r} component ({name}/...) named in "
                f"{MODEL_INDEX}; diffusers would look for it on the Hub"
            )
    return class_name


def read_model_index(weights_dir: str, placed: dict[str, str]) -> dict:
    """Parse the verified ``model_index.json`` (found through the layout) from ``weights_dir``."""
    filename = next(name for name, path in placed.items() if path == MODEL_INDEX)
    path = os.path.join(weights_dir, filename)
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise DiffusersLayoutError(
            f"the verified weights are missing {filename} in {weights_dir}; "
            "run `cm fetch` (or `conda model fetch`) for this model"
        ) from exc
    except (OSError, ValueError) as exc:
        raise DiffusersLayoutError(
            f"could not read {MODEL_INDEX} ({path}): {exc}"
        ) from exc


def _link(source: str, target: str) -> None:
    try:
        os.symlink(source, target)
        return
    except OSError as symlink_error:
        try:
            os.link(source, target)
        except OSError as link_error:
            raise DiffusersLayoutError(
                f"could not link {source} into {os.path.dirname(target)} "
                f"(symlink: {symlink_error.strerror}; hardlink: {link_error.strerror}). "
                "On Windows, enable Developer Mode or put TEMP on the same drive as the environment."
            ) from link_error


def _lock(path: str) -> IO[bytes]:
    """Open and exclusively lock ``path``; the lock lasts as long as the returned handle."""
    handle = open(path, "a+b")
    try:
        _try_lock(handle)
    except OSError:
        handle.close()
        raise
    return handle


def _try_lock(handle: IO[bytes]) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _remove(directory: str) -> str | None:
    """Delete a layout tree (links only; the files they point at stay). Returns an error, or None."""
    try:
        shutil.rmtree(directory)
    except OSError as exc:
        return f"could not remove the temporary diffusers layout {directory}: {exc}"
    return None


@contextlib.contextmanager
def prepared(weights_dir: str, pointer: dict) -> Iterator[tuple[str, str]]:
    """Yield ``(tree, pipeline_class)``: a temp dir holding the complete, trusted pipeline tree
    linked to ``weights_dir``, and the pipeline class its ``model_index.json`` names."""
    placed = placement(pointer)
    source_dir = os.path.abspath(weights_dir)
    for filename in placed:
        source = os.path.join(source_dir, filename)
        if not os.path.isfile(source):
            raise DiffusersLayoutError(
                f"the verified weights are missing {filename} in {source_dir}; "
                "run `cm fetch` (or `conda model fetch`) for this model"
            )
    class_name = check_model_index(read_model_index(source_dir, placed), placed)
    directory = tempfile.mkdtemp(prefix=TEMP_PREFIX)
    lock = None
    try:
        lock = _lock(os.path.join(directory, LOCK_NAME))
        for filename, subpath in placed.items():
            target = os.path.join(directory, *subpath.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            _link(os.path.join(source_dir, filename), target)
        yield directory, class_name
    finally:
        if lock is not None:
            lock.close()
        problem = _remove(directory)
        if problem:
            # Not fatal: `sweep_stale` deletes it on a later run. Said out loud, never dropped.
            print(f"warning: {problem}", file=sys.stderr)


def _owned_by_me(entry: os.stat_result) -> bool:
    getuid = getattr(os, "getuid", None)
    return getuid is None or entry.st_uid == getuid()


def _in_use(directory: str) -> bool:
    lock_path = os.path.join(directory, LOCK_NAME)
    if not os.path.isfile(lock_path):
        return False
    try:
        handle = _lock(lock_path)
    except OSError:
        return True
    handle.close()
    return False


def sweep_stale(
    temp_dir: str | None = None,
    *,
    now: float | None = None,
    max_age: float = STALE_SECONDS,
) -> list[str]:
    """Remove this user's abandoned layout trees older than ``max_age``. Returns any failures."""
    temp_dir = tempfile.gettempdir() if temp_dir is None else temp_dir
    now = time.time() if now is None else now
    problems: list[str] = []
    try:
        names = os.listdir(temp_dir)
    except OSError as exc:
        return [f"could not list {temp_dir} for stale diffusers layouts: {exc}"]
    for name in names:
        if not name.startswith(TEMP_PREFIX):
            continue
        path = os.path.join(temp_dir, name)
        try:
            entry = os.lstat(path)
        except FileNotFoundError:
            continue  # another process removed it first
        except OSError as exc:
            problems.append(f"could not inspect {path}: {exc}")
            continue
        if (
            not stat.S_ISDIR(entry.st_mode)
            or not _owned_by_me(entry)
            or now - entry.st_mtime < max_age
            or _in_use(path)
        ):
            continue
        problem = _remove(path)
        if problem:
            problems.append(problem)
    return problems
