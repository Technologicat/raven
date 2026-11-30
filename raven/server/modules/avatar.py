"""AI avatar animator.

This is the animation engine, running on top of the THA3 posing engine.

This module implements the live animation backend, and its server-side API.
For how to use that API, see `raven.server.app`.

If you want to edit THA3 expressions in a standalone GUI app, see `raven.avatar.pose_editor.app`.

If you want to test your AI character and edit postprocessor settings in a GUI app, see `raven.avatar.settings_editor.app`.
"""

__all__ = ["init_module",
           "is_available",
           "get_info",
           "shutdown",
           "load",
           "reload",
           "unload",
           "heartbeat",
           "reap_stale_instances",
           "load_emotion_templates",
           "load_animator_settings",
           "start",
           "stop",
           "start_talking",
           "stop_talking",
           "set_emotion",
           "set_overrides",
           "modify_overrides",
           "start_data_eyes",
           "stop_data_eyes",
           "trigger_animefx",
           "result_feed",
           "Animator",
           "Encoder"]

import atexit
import copy
import functools
import importlib
import io
import contextlib
import json
import logging
import math
import os
import pathlib
import random
import time
import numpy as np
import sys
import threading
from collections.abc import Iterator
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Tuple
import uuid

from colorama import Fore, Style

from unpythonic import timer

import qoi
import PIL

import torch

from flask import Response

from ...avatar import assets_path  # the function, not the package: this module is itself named `avatar`
from ...common.hfutil import maybe_install_models
from ...common import numutils
from ...common.running_average import RunningAverage
from ...common import smoothvalue

from ...common.video import compositor
from ...common.video.postprocessor import Postprocessor
from ...common.video.upscaler import Upscaler

from ...vendor.tha3.poser.modes.load_poser import load_poser
from ...vendor.tha3.poser.poser import Poser
from ...vendor.tha3.util import torch_linear_to_srgb

from ...avatar import cels as avatar_cels

from . import avatarutil

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------
# Global variables

talkinghead_path = pathlib.Path(os.path.join(os.path.dirname(__file__), "..", "..", "vendor")).expanduser().resolve()  # THA3 install location containing the "tha3" folder
emotions_path = assets_path("emotions")  # location containing the emotion template JSON files
animator_settings_path = assets_path("settings")  # location containing the default "animator.json"

module_initialized = False  # call `init_module` to initialize

# These will be set up in `init_module`
_server_config = None
_device = None
_model = None
_poser = None  # THA3 engine instance (as returned by `load_poser`)

_avatar_instances = {}  # {instance_id0: {"animator": <Animator object>, "encoder": <Encoder object>}, ...}
_last_seen_ns = {}  # {instance_id0: time.monotonic_ns() of its last `load` or `heartbeat`, ...}

# How often the reaper looks for instances whose client has stopped checking in. The timeout itself is
# `avatar_session_timeout` in the server config; this only bounds how far past it a reap can land.
_REAPER_INTERVAL = 10.0  # seconds

# --------------------------------------------------------------------------------
# Module startup, status check, and auto-cleanup for server shutdown time.

def init_module(config_module_name: str, device: str, model: str) -> None:
    """Launch the avatar (live mode), served over HTTP.

    device: "cpu" or "cuda"
    model: one of the folder names inside "raven/vendor/tha3/models/"

           Determines the posing and postprocessing dtype.

    If something goes horribly wrong, raise `RuntimeError`.
    """
    global module_initialized
    global _server_config
    global _device
    global _model
    global _poser

    if module_initialized:
        logger.warning("init_module: already initialized. Ignoring.")
        return

    print(f"Initializing {Fore.GREEN}{Style.BRIGHT}avatar{Style.RESET_ALL} on device '{Fore.GREEN}{Style.BRIGHT}{device}{Style.RESET_ALL}' with model '{Fore.GREEN}{Style.BRIGHT}{model}{Style.RESET_ALL}'...")

    _server_config = importlib.import_module(config_module_name)  # contains hf repo name for downloading THA3 models if needed

    sys.path.append(str(talkinghead_path))  # The vendored code from THA3 expects to find the `tha3` module at the top level of the module hierarchy
    print(f"THA3 is installed at '{str(talkinghead_path)}'")

    # Install the THA3 models if needed
    tha3_models_path = str(talkinghead_path / "tha3" / "models")
    maybe_install_models(hf_reponame=_server_config.talkinghead_models, modelsdir=tha3_models_path)

    try:
        logger.info("init_module: loading the Talking Head Anime 3 (THA3) posing engine")
        modelsdir = str(talkinghead_path / "tha3" / "models")
        _poser = load_poser(model, device, modelsdir=modelsdir)
        logger.info("init_module: eagerly loading THA3 neural network modules")
        _poser.get_modules()  # Force eager load; otherwise happens lazily on first pose() call.
        _device = device
        _model = model
        module_initialized = True

        threading.Thread(target=_reaper, name="avatar_reaper", daemon=True).start()

    except RuntimeError:
        print(f"{Fore.RED}{Style.BRIGHT}Internal server error during init of module 'avatar'.{Style.RESET_ALL} See server log for details.")
        logger.exception("init_module: failed")

        _server_config = None
        _poser = None
        _device = None
        _model = None

def is_available() -> bool:
    """Return whether this module is up and running."""
    return _poser is not None

def get_info() -> dict:
    """Return engine metadata as a JSON-serializable dict.

    Current fields:
        `model`: the THA3 model variant loaded, one of the folder names inside "raven/vendor/tha3/models/".
        `repository`: the HuggingFace repository the THA3 models are installed from.
    """
    if _poser is None:
        raise RuntimeError("get_info: module not initialized (did `init_module` succeed?)")
    return {"model": _model, "repository": _server_config.talkinghead_models}

def shutdown() -> None:
    remaining_instances = list(_avatar_instances.keys())
    for instance in remaining_instances:
        unload(instance)
atexit.register(shutdown)

# --------------------------------------------------------------------------------
# Implementations for API endpoints served by `server.py`

def load(stream: BinaryIO, cel_streams: Dict[str, BinaryIO]) -> str:
    """Create a new avatar instance, loading a character image (512x512 RGBA PNG) from `stream`.

    The `stream` is a `flask.request.file.stream` (werkzeug `FileStorage.stream`, typed as `BinaryIO`)
    containing the character's base image.

    `cel_streams` is a dict `{celname: flask.request.file.stream, ...}` containing the add-on cels, if any.
    If there are no add-on cels, you can pass an empty dict.

    Returns the instance ID (important; needed by all other API functions to operate on that specific instance).
    """
    if not module_initialized:
        raise RuntimeError("load: Module not initialized. Please call `init_module` before using the API.")

    try:
        instance_id = str(uuid.uuid4())
        while instance_id in _avatar_instances:  # guarantee no conflict even if UUID generation fails (very low chance)
            instance_id = str(uuid.uuid4())
        assert instance_id is not None
    except Exception:
        logger.exception("load: failed")
        raise

    encoder = None
    animator = None
    try:
        encoder = Encoder(instance_id)  # create encoder first; its output format will be set by `Animator.load_animator_settings`, which is called by `Animator.__init__`
        _avatar_instances[instance_id] = {"encoder": encoder}  # ugh, half-created
        animator = Animator(instance_id, _poser, _device)
        _avatar_instances[instance_id]["animator"] = animator  # ...there, much better.

        animator.start()
        encoder.start()

        reload(instance_id, stream, cel_streams)  # delegate; actually load the image(s)
    except Exception:
        logger.exception("load: failed")

        # Tear down anything that started before the error occurred.
        if encoder:
            try:
                encoder.exit()
            except Exception:
                pass
        if animator:
            try:
                animator.exit()
            except Exception:
                pass
        try:
            _avatar_instances.pop(instance_id)
        except KeyError:
            pass

        raise

    _last_seen_ns[instance_id] = time.monotonic_ns()
    plural_s = "s" if len(_avatar_instances) != 1 else ""
    logger.info(f"load: created avatar instance '{instance_id}' (now have {len(_avatar_instances)} instance{plural_s})")

    return instance_id

def reload(instance_id: str, stream, cel_streams: Dict) -> None:
    """Send a new input image to an existing instance.

    The `stream` is a `flask.request.file.stream` containing the character's base image.

    `cel_streams` is a dict `{celname: flask.request.file.stream, ...}` containing the add-on cels, if any.
    If there are no add-on cels, you can pass an empty dict.
    """
    if not module_initialized:
        raise RuntimeError("reload: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"reload: no such avatar instance '{instance_id}'")
        raise ValueError(f"reload: no such avatar instance '{instance_id}'")

    # Just in case, make a seekable in-memory copy of each `stream`.
    def _stream_to_buffer(stream):
        buffer = io.BytesIO()
        buffer.write(stream.read())
        buffer.seek(0)
        return buffer

    logger.info("reload: loading new input image from stream")
    source_image_buffer = _stream_to_buffer(stream)  # base image
    cel_buffers = {celname: _stream_to_buffer(cel_stream) for celname, cel_stream in cel_streams.items()}  # add-on cels, if any

    animator = _avatar_instances[instance_id]["animator"]
    animator.load_image(source_image_buffer, cel_buffers)

def unload(instance_id: str) -> None:
    """Unload the given instance. Succeeds, and does nothing, if that instance is not loaded.

    This will delete the corresponding animator and encoder instances, and cause the result feed (if any is running) to shut down.

    **Idempotent by design, unlike the rest of this module's per-instance entry points.** Those act *on* an
    instance, so a missing one means the request cannot be carried out and is an error. This one asserts a
    *postcondition* — that the instance is not loaded — and an instance that was never there satisfies it
    already. Reporting that as a failure gives the caller nothing it can act on: the only sensible response
    to "cannot unload, it does not exist" is to carry on as if the unload had worked.

    The case is ordinary rather than hypothetical. A client outlives a server restart — the server comes back
    with an empty registry while the client still holds an instance id from the previous process — and then
    every shutdown path that politely releases its avatar raises a 500 on the way out. Seen 2026-08-04 with a
    `raven-librarian` session left running across a `raven-server` restart.
    """
    if not module_initialized:
        raise RuntimeError("unload: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        # Info, not warning: a client releasing something already gone is tidy behaviour, not a symptom.
        logger.info(f"unload: avatar instance '{instance_id}' is not loaded; nothing to do")
        return

    try:
        encoder = _avatar_instances[instance_id]["encoder"]
        encoder.exit()
    except Exception:
        pass
    try:
        animator = _avatar_instances[instance_id]["animator"]
        animator.exit()
    except Exception:
        pass

    # `None` defaults: the reaper and a client's own unload can arrive together, and both get past the check above.
    _avatar_instances.pop(instance_id, None)
    _last_seen_ns.pop(instance_id, None)

    plural_s = "s" if len(_avatar_instances) != 1 else ""
    logger.info(f"unload: deleted avatar instance '{instance_id}' (now have {len(_avatar_instances)} instance{plural_s})")

def heartbeat(instance_ids: List[str]) -> List[str]:
    """Record that a client still holds `instance_ids`. Return those of them that are not loaded.

    A client that stops calling this for `avatar_session_timeout` seconds has its instances unloaded, which is
    what releases an avatar whose client went away without saying so — a crash, a power loss, a dropped
    network. The unknown ones in the return value are typically from before a server restart.
    """
    if not module_initialized:
        raise RuntimeError("heartbeat: Module not initialized. Please call `init_module` before using the API.")

    now = time.monotonic_ns()
    unknown = []
    for instance_id in instance_ids:
        if instance_id in _avatar_instances:
            _last_seen_ns[instance_id] = now
        else:
            unknown.append(instance_id)
    return unknown

def reap_stale_instances(timeout: float) -> List[str]:
    """Unload every instance not seen for more than `timeout` seconds. Return the IDs unloaded."""
    now = time.monotonic_ns()
    stale = [instance_id for instance_id, seen in list(_last_seen_ns.items())  # a copy: requests mutate it meanwhile
             if now - seen > timeout * 10**9]
    for instance_id in stale:
        logger.warning(f"reap_stale_instances: avatar instance '{instance_id}': no heartbeat for {timeout:0.0f} s, unloading it")
        unload(instance_id)
    return stale

def _forgive_all() -> None:
    """Count every loaded instance as seen just now, after a server stall, so that the heartbeats the server
    could not receive while stalled do not get its clients' avatars unloaded."""
    now = time.monotonic_ns()
    for instance_id in list(_last_seen_ns):
        _last_seen_ns[instance_id] = now

def _reaper() -> None:
    last_tick = time.monotonic_ns()
    while module_initialized:
        time.sleep(_REAPER_INTERVAL)
        now = time.monotonic_ns()
        stalled_for = (now - last_tick) / 10**9 - _REAPER_INTERVAL
        last_tick = now
        try:
            _reaper_step(stalled_for, _server_config.avatar_session_timeout)
        except Exception as exc:  # one bad unload must not end the reaping for the rest of the server's life
            logger.error(f"_reaper: {type(exc)}: {exc}")

def _reaper_step(stalled_for: float, timeout: float) -> None:
    """One wakeup of the reaper, `stalled_for` seconds later than it asked to wake."""
    # A reaper that wakes far later than it asked to was not running, and neither, likely, was the rest of the
    # server: swapping, suspended, stopped in a debugger. The heartbeats missed meanwhile are the server's
    # absence rather than the clients', so they are forgiven rather than acted on.
    if stalled_for > _REAPER_INTERVAL:
        logger.warning(f"_reaper_step: the server was stalled for {stalled_for:0.0f} s; not counting that against any client")
        _forgive_all()
        return
    reap_stale_instances(timeout)

def load_emotion_templates(instance_id: str, emotions: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None) -> None:
    """Load emotion templates. This is the API function that dispatches to the specified animator instance.

    `emotions`: `{emotion0: {"pose": {morph0: value0, ...}, "cels": {cel0: value0, ...}}, ...}`
                Optional dict of custom emotion templates.

                If not given, this loads the templates from the emotion JSON files
                in `raven/avatar/assets/emotions/`.

                If given:
                  - Each emotion NOT supplied is populated from the defaults.
                  - In each emotion that IS supplied, each morph that is NOT mentioned
                    is implicitly set to zero (due to how `apply_emotion_to_pose` works).

                For an example JSON file containing a suitable dictionary, see `raven/avatar/assets/emotions/_defaults.json`.

                For available morph names, see `posedict_keys` in `raven.server.modules.avatarutil`.
                For available cel names, see `supported_cels` in the same module.

                For some more detail, see `raven/vendor/tha3/poser/modes/pose_parameters.py`.
                "Arity 2" means `posedict_keys` has separate left/right morphs.

                If still in doubt, see the GUI panel implementations in `raven.avatar.pose_editor.app`.
    """
    if not module_initialized:
        raise RuntimeError("set_overrides: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"set_overrides: no such avatar instance '{instance_id}'")
        raise ValueError(f"set_overrides: no such avatar instance '{instance_id}'")

    if not emotions:
        emotions = {}  # sending a blank dictionary will load server defaults

    animator = _avatar_instances[instance_id]["animator"]
    animator.load_emotion_templates(emotions)

def load_animator_settings(instance_id: str, settings: Optional[Dict[str, Any]] = None) -> None:
    """Load animator settings. This is the API function that dispatches to the specified animator instance.

    `settings`: `{setting0: value0, ...}`
                Optional dict of settings. The type and semantics of each value depends on each
                particular setting.

    For available settings, see `animator_defaults` in `raven.server.config`.

    Particularly for the setting `"postprocessor_chain"` (pixel-space glitch artistry),
    see `postprocessor.py`.
    """
    if not module_initialized:
        raise RuntimeError("set_overrides: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"set_overrides: no such avatar instance '{instance_id}'")
        raise ValueError(f"set_overrides: no such avatar instance '{instance_id}'")

    if not settings:
        settings = {}  # sending a blank dictionary will load server defaults

    animator = _avatar_instances[instance_id]["animator"]
    animator.load_animator_settings(settings)

def start(instance_id: str) -> str:
    """Start/resume animation."""
    if not module_initialized:
        raise RuntimeError("start: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"start: no such avatar instance '{instance_id}'")
        raise ValueError(f"start: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.animation_running = True

    logger.info("start: done")

def stop(instance_id: str) -> str:
    """Stop animation, but keep the avatar loaded for resuming later (to do that, use `start`)."""
    if not module_initialized:
        raise RuntimeError("stop: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"stop: such avatar instance '{instance_id}'")
        raise ValueError(f"stop: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.animation_running = False

    logger.info("stop: done")

def start_talking(instance_id: str) -> str:
    """Start talking animation (generic, non-lipsync).

    Mouth movement is randomized. This is the fallback for when no timestamped phoneme data exists to
    drive a real lipsync from - which is the common case, since most speech synthesizers do not report
    phoneme timings. Where they do, the client animates the mouth morphs directly and does not use this.
    """
    if not module_initialized:
        raise RuntimeError("start_talking: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"start_talking: no such avatar instance '{instance_id}'")
        raise ValueError(f"start_talking: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.is_talking = True

    logger.debug("start_talking: done")

def stop_talking(instance_id: str) -> str:
    """Stop talking animation (generic, non-lipsync)."""
    if not module_initialized:
        raise RuntimeError("stop_talking: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"stop_talking: no such avatar instance '{instance_id}'")
        raise ValueError(f"stop_talking: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.is_talking = False

    logger.debug("stop_talking: done")

def set_emotion(instance_id: str, emotion: str) -> str:
    """Set the current emotion of the character."""
    if not module_initialized:
        raise RuntimeError("set_emotion: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"set_emotion: no such avatar instance '{instance_id}'")
        raise ValueError(f"set_emotion: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]

    if emotion not in animator.emotions:  # should exist on the animator it's being applied to
        logger.error(f"set_emotion: specified emotion '{emotion}' does not exist")
        raise ValueError(f"set_emotion: specified emotion '{emotion}' does not exist")

    # Announce only an actual change. Setting an emotion is idempotent and clients re-assert it on a timer —
    # `raven.client.avatar_controller`'s autoreset sends "neutral" every few seconds for as long as the
    # avatar sits idle — so logging every call buries a quiet session's real lines under twenty a minute
    # that say nothing happened. Compared against `pending_emotion` rather than `emotion` because that is
    # what this call would change; the two agree from the next rendered frame onward.
    if emotion != animator.pending_emotion:
        logger.info(f"set_emotion: instance '{instance_id}': applying emotion '{emotion}' (was '{animator.pending_emotion}')")
    animator.pending_emotion = emotion  # takes effect at next frame

def set_overrides(instance_id: str, overrides: Dict[str, Any]) -> str:
    """Set manual overrides for morphs and/or cel blends.

    All previous overrides are replaced by the new ones.

    For a full list of animation keys you can override here, see `posedict_key_to_index`
    and `supported_cels`, both in `raven.server.modules.avatarutil`.

    The overrides remain in effect until replaced by new overrides.

    To unset all overrides, use `overrides = {}`.

    Overrides, as the name suggests, override morph and/or cel blend values
    that were computed by the animator. This is particularly useful for lipsyncing,
    but can also be used to disable certain animation features (e.g. eye wink morphs
    for characters with opaque glasses).
    """
    if not module_initialized:
        raise RuntimeError("set_overrides: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"set_overrides: no such avatar instance '{instance_id}'")
        raise ValueError(f"set_overrides: no such avatar instance '{instance_id}'")

    logger.debug("set_overrides: applying overrides")  # too spammy as info (when lipsyncing)
    animator = _avatar_instances[instance_id]["animator"]
    animator.set_overrides(overrides)

def modify_overrides(instance_id: str, action: str, overrides: Dict[str, Any]) -> str:
    """Selectively set manual overrides for morphs and/or cel blends.

    Only the listed overrides are modified.

    Otherwise works like `set_overrides`, which see.

    `action`: one of "set", "unset".
        "set": set the listed overrides to the given value.
        "unset": remove listed overrides (values ignored). No error even if the override was already removed.
    """
    if not module_initialized:
        raise RuntimeError("modify_overrides: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"modify_overrides: no such avatar instance '{instance_id}'")
        raise ValueError(f"modify_overrides: no such avatar instance '{instance_id}'")

    logger.debug("modify_overrides: applying overrides")  # too spammy as info (when lipsyncing)
    animator = _avatar_instances[instance_id]["animator"]
    animator.modify_overrides(action, overrides)

def start_data_eyes(instance_id: str) -> str:
    """Activate the scifi "data eyes" cel effect (LLM tool access indicator).

    The effect switches on instantly. To switch it off (with fadeout), use `stop_data_eyes`.
    Fade duration comes from the animator setting `data_eyes_fadeout_duration`.

    No-op if the character currently loaded has no data eyes cels.
    """
    if not module_initialized:
        raise RuntimeError("start_data_eyes: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"start_data_eyes: no such avatar instance '{instance_id}'")
        raise ValueError(f"start_data_eyes: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.start_data_eyes()

    logger.info(f"start_data_eyes: instance '{instance_id}': done")

def stop_data_eyes(instance_id: str) -> str:
    """Begin fading out the scifi "data eyes" cel effect.

    The fade duration is `data_eyes_fadeout_duration` seconds (from animator settings), and the fade waits
    until the effect has been on for `data_eyes_min_duration` seconds.
    No-op unless the effect is currently on.
    """
    if not module_initialized:
        raise RuntimeError("stop_data_eyes: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"stop_data_eyes: no such avatar instance '{instance_id}'")
        raise ValueError(f"stop_data_eyes: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.stop_data_eyes()

    logger.info(f"stop_data_eyes: instance '{instance_id}': fade started")

def trigger_animefx(instance_id: str, fx_name: str) -> None:
    """Play the anime-style effect `fx_name` from the start, whatever the current emotion.

    `fx_name` is one of the names in the "animefx" animator setting. Raises `ValueError` for one that is not.
    """
    if not module_initialized:
        raise RuntimeError("trigger_animefx: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"trigger_animefx: no such avatar instance '{instance_id}'")
        raise ValueError(f"trigger_animefx: no such avatar instance '{instance_id}'")

    animator = _avatar_instances[instance_id]["animator"]
    animator.trigger_animefx(fx_name)

    logger.info(f"trigger_animefx: instance '{instance_id}': playing '{fx_name}'")

# There are three tasks we must do each frame:
#
#   1) Render an animation frame
#   2) Encode the new animation frame for network transport
#   3) Send the animation frame over the network
#
# Instead of running serially:
#
#   [render1][encode1][send1] [render2][encode2][send2]
# ------------------------------------------------------> time
#
# we get better throughput by parallelizing and interleaving:
#
#   [render1] [render2] [render3] [render4] [render5]
#             [encode1] [encode2] [encode3] [encode4]
#                       [send1]   [send2]   [send3]
# ----------------------------------------------------> time
#
# Despite the global interpreter lock, this increases throughput, as well as improves the timing of the network send
# since the network thread only needs to care about getting the send timing right.
#
# Either there's enough waiting for I/O for the split between render and encode to make a difference, or it's the fact
# that much of the compute-heavy work in both of those is performed inside C libraries that release the GIL (Torch,
# and the PNG encoder in Pillow, respectively).
#
# This is a simplified picture. Some important details:
#
#   - At startup:
#     - The animator renders the first frame on its own.
#     - The encoder waits for the animator to publish a frame, and then starts normal operation.
#     - The network thread waits for the encoder to publish a frame, and then starts normal operation.
#   - In normal operation (after startup):
#     - The animator waits until the encoder has consumed the previous published frame. Then it proceeds to render and publish a new frame.
#       - This communication is handled through the flag `animator.new_frame_available`.
#     - The network thread does its own thing on a regular schedule, based on the desired target FPS.
#       - However, the network thread publishes metadata on which frame is the latest that has been sent over the network at least once.
#         This is stored as an `id` (i.e. memory address) in `encoder.latest_frame_sent` on the avatar instance's encoder.
#       - If the target FPS is too high for the animator and/or encoder to keep up with, the network thread re-sends
#         the latest frame published by the encoder as many times as necessary, to keep the network output at the target FPS
#         regardless of render/encode speed. This handles the case of hardware slower than the target FPS.
#       - On localhost, the network send is very fast, under 0.15 ms.
#     - The encoder uses the metadata to wait until the latest encoded frame has been sent at least once before publishing a new frame.
#       This ensures that no more frames are generated than are actually sent, and syncs also the animator (because the animator is
#       rate-limited by the encoder consuming its frames). This handles the case of hardware faster than the target FPS.
#     - When the animator and encoder are fast enough to keep up with the target FPS, generally when frame N is being sent,
#       frame N+1 is being encoded (or is already encoded, and waiting for frame N to be sent), and frame N+2 is being rendered.
#
def result_feed(instance_id: str) -> Response:
    """Return a Flask `Response` that repeatedly yields the current image as an image file in the configured format."""
    if not module_initialized:
        raise RuntimeError("result_feed: Module not initialized. Please call `init_module` before using the API.")

    if instance_id not in _avatar_instances:
        logger.error(f"result_feed: no such avatar instance '{instance_id}'")
        raise ValueError(f"result_feed: no such avatar instance '{instance_id}'")

    def generate():
        last_frame_send_complete_time = None
        last_report_time = None
        send_duration_sec = 0.0
        send_duration_statistics = RunningAverage()

        while True:
            if instance_id not in _avatar_instances:
                logger.info(f"result_feed.generate (avatar instance '{instance_id}'): Instance has been deleted, shutting down the result feed.")
                return  # Instance has been deleted (by a call to `unload`), so we're done. Shut down the stream.
            animator = _avatar_instances[instance_id]["animator"]
            encoder = _avatar_instances[instance_id]["encoder"]

            # Send the latest available animation frame.
            # Important: grab reference to `current_frame` only once, since it will be atomically updated without a lock.
            current_frame = encoder.current_frame
            if current_frame is not None:
                # How often should we send?
                #  - Excessive spamming can DoS the SillyTavern GUI, so there needs to be a rate limit.
                #  - OTOH, we must constantly send something, or the GUI will lock up waiting.
                # Therefore, send at a target FPS that yields a nice-looking animation.
                frame_duration_target_sec = 1 / animator.target_fps
                if last_frame_send_complete_time is not None:
                    time_now = time.monotonic_ns()
                    this_frame_elapsed_sec = (time_now - last_frame_send_complete_time) / 10**9
                    # The 2* is a fudge factor. It doesn't matter if the frame is a bit too early, but we don't want it to be late.
                    time_until_frame_deadline = frame_duration_target_sec - this_frame_elapsed_sec - 2 * send_duration_sec
                else:
                    time_until_frame_deadline = 0.0  # nothing rendered yet

                if time_until_frame_deadline <= 0.0:
                    time_now = time.monotonic_ns()
                    image_format, image_data, crop_snapshot, full_size = current_frame
                    full_w, full_h = full_size
                    content_type_header = f"Content-Type: image/{image_format.lower()}\r\n".encode()
                    content_length_header = f"Content-Length: {len(image_data)}\r\n".encode()
                    x_crop_header = f"X-Crop: {json.dumps(crop_snapshot, separators=(',', ':'))}\r\n".encode()
                    x_full_size_header = f"X-Full-Size: {full_w} {full_h}\r\n".encode()

                    # Per-phase server-side timing stats, always on and costing the renderer nothing. Clients
                    # may display these alongside their own receive-side FPS.
                    render_avg_sec = animator.render_duration_statistics.average()
                    encode_avg_sec = encoder.encode_duration_statistics.average()
                    wait_avg_sec = encoder.wait_duration_statistics.average()
                    output_avg_sec = send_duration_statistics.average()
                    def _fps_from(sec: float) -> float:
                        return (1.0 / sec) if sec > 0.0 else 0.0
                    server_stats = {
                        "render_ms": round(1000 * render_avg_sec, 1),
                        "render_fps": round(_fps_from(render_avg_sec), 1),
                        "encode_ms": round(1000 * encode_avg_sec, 1),
                        "encode_fps": round(_fps_from(encode_avg_sec), 1),
                        "wait_ms": round(1000 * wait_avg_sec, 1),
                        "output_ms": round(1000 * output_avg_sec, 1),
                        "output_fps": round(_fps_from(output_avg_sec), 1),
                        "target_fps": round(animator.target_fps, 1),
                    }
                    # Where the render time goes, timed by the device itself; see `Animator._choose_phase_clock`.
                    # Left out on a device that cannot time it, so the client shows no breakdown rather than a
                    # wrong one.
                    if animator.breaks_down_render_time:
                        for phase, statistics in animator.phase_duration_statistics.items():
                            avg_sec = statistics.average()
                            server_stats[f"{phase}_ms"] = round(1000 * avg_sec, 1)
                            server_stats[f"{phase}_fps"] = round(_fps_from(avg_sec), 1)
                    x_server_stats_header = f"X-Server-Stats: {json.dumps(server_stats, separators=(',', ':'))}\r\n".encode()

                    yield (b"--frame\r\n" +
                           content_type_header +
                           content_length_header +
                           x_crop_header +
                           x_full_size_header +
                           x_server_stats_header +
                           b'Pragma-directive: no-cache\r\n'
                           b'Cache-directive: no-cache\r\n'
                           b'Cache-control: no-cache\r\n'
                           b'Pragma: no-cache\r\n'
                           b'Expires: 0\r\n'
                           b"\r\n" +  # A second successive CRLF sequence signals the end of the headers for this frame.
                           image_data +
                           b"\r\n")
                    encoder.latest_frame_sent = id(current_frame)  # atomic update, no need for lock
                    send_duration_sec = (time.monotonic_ns() - time_now) / 10**9  # about 0.12 ms on localhost (compress_level=1 or 6, doesn't matter)
                    # print(f"send {send_duration_sec:0.6g}s")  # DEBUG

                    # Update the FPS counter, measuring the time between network sends.
                    time_now = time.monotonic_ns()
                    if last_frame_send_complete_time is not None:
                        this_frame_elapsed_sec = (time_now - last_frame_send_complete_time) / 10**9
                        send_duration_statistics.add_datapoint(this_frame_elapsed_sec)
                    last_frame_send_complete_time = time_now
                else:
                    time.sleep(time_until_frame_deadline)

                # Log the FPS counter in 5-second intervals, at debug level.
                #
                # Debug rather than info because the avatar animates for as long as a session lasts, and
                # three of these counters reporting every five seconds is a couple of thousand lines an
                # hour of a log that is otherwise quiet.
                #
                # Kept rather than deleted, but *not* because the client cannot see this: it can, and does.
                # The same averages go out per frame in the `X-Server-Stats` header a few lines above, and
                # `client.avatar_renderer` reads them into its FPS counter. What the log has that the
                # counter does not is persistence — a readout answers "how is it doing", a log answers "what
                # was it doing ten minutes ago, when the thing I am now investigating happened". That, and
                # being available with no client attached, or with its counter switched off.
                time_now = time.monotonic_ns()
                if animator.animation_running and (last_report_time is None or time_now - last_report_time > 5e9):
                    avg_send_sec = send_duration_statistics.average()
                    msec = round(1000 * avg_send_sec, 1)
                    target_msec = round(1000 * frame_duration_target_sec, 1)
                    fps = round(1 / avg_send_sec, 1) if avg_send_sec > 0.0 else 0.0
                    logger.debug(f"result_feed.generate (avatar instance '{instance_id}'): output {msec:.1f}ms "
                                 f"[{fps:.1f} FPS]; target {target_msec:.1f}ms [{animator.target_fps:.1f} FPS]")
                    last_report_time = time_now

            else:  # first frame not yet available
                time.sleep(0.1)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

# --------------------------------------------------------------------------------
# Internal stuff

# The phases of a frame's render that are timed separately, in the order they run. Each is reported in the
# per-frame `X-Server-Stats` header as `<phase>_ms` and `<phase>_fps`. Between them they are the whole of the
# GPU work in `render_ms`; what is left is the Python bookkeeping around it.
RENDER_PHASES = ("celblend", "pose", "normalize", "animefx", "crop", "upscale", "postprocess",
                 "gamma", "dataformat", "tocpu")

class Animator:
    """uWu Waifu"""

    def __init__(self, instance_id: str, poser: Poser, device: torch.device):
        self.instance_id = instance_id
        self.poser = poser
        self.device = device

        self.target_size = poser.get_image_size()
        self.upscaler = None
        # Serializes the render pipeline's crop→upscale→postprocess region against settings-handler
        # updates. Held for part of each rendered frame — those three of the ten stages the frame log
        # times, with the THA3 inference outside it — so a settings update waits at most that long.
        #
        # **What makes contention negligible is that settings updates are rare, not that the hold is
        # short.** A rare writer meets a continuous reader rarely, however long the reader holds it; and
        # when it does meet it, waiting a fraction of a frame for a settings change is imperceptible.
        self.render_pipeline_lock = threading.Lock()
        self.upscale_factor = None  # Nice to know; but also so that we can re-instantiate the upscaler only when the settings actually change.
        self.upscale_preset = None
        self.upscale_quality = None
        self.postprocessor = Postprocessor(device,
                                           dtype=self.poser.dtype)  # dtype must match `output_image` in `Animator.render_animation_frame`
        self.render_duration_statistics = RunningAverage()  # used for FPS compensation in animation routines
        # Where the render time goes, for the client's debug overlay, per phase in `RENDER_PHASES`: see `_phase_mark`.
        self.phase_duration_statistics = {phase: RunningAverage() for phase in RENDER_PHASES}
        self._phase_clock = None  # how the phases are timed on this device, decided on first use; see `_choose_phase_clock`
        self._phase_events = None  # a start and an end `torch.Event` per phase, reused frame to frame, when that is how
        self._frame_phase_marks = {}  # phase -> (start, end) marks of the frame being rendered; see `_timed_phase`
        self.animator_thread = None

        self.source_image: Optional[torch.tensor] = None
        self.result_image: Optional[np.array] = None
        self.result_crop: Optional[Dict[str, Any]] = None  # snapshot of crop settings applied to `result_image`; consumed by the encoder for the per-frame X-Crop header
        self.result_full_size: Optional[Tuple[int, int]] = None  # (w, h) of the uncropped output; for the per-frame X-Full-Size header so the client can position the cropped image correctly
        self.torch_cels: Dict[str, torch.tensor] = {}  # loaded in `load_image`
        self.new_frame_available = False
        self.last_report_time = None
        self.output_lock = threading.Lock()  # protect from concurrent access to `result_image`, `result_crop`, `result_full_size`, and the `new_frame_available` flag.

        self.animation_running = False  # used in initial bootup state, while loading a new image, and while explicitly paused
        self._warmup_pending = False  # set True by `load_image`; cleared by the first `render_animation_frame` call

        self.reset_animation_state()
        self.load_emotion_templates()
        self.load_animator_settings()

    def reset_animation_state(self):
        """Reset character state trackers for all animation drivers."""
        self.current_pose = None
        self.current_celstack = None

        self.pending_emotion = "neutral"  # used for sending in a new emotion, takes effect at next frame
        self.emotion = "neutral"  # currently active emotion, so that animation drivers can access it
        self.last_emotion = None
        self.last_emotion_change_timestamp = None

        self.last_sway_target_timestamp = None
        self.last_sway_target_pose = None
        self.last_microsway_timestamp = None
        self.sway_interval = None

        self.last_blink_timestamp = None
        self.blink_interval = None

        self.is_talking = False  # generic non-lipsync talking animation (random mouth)
        self.was_talking = False  # state at previous frame
        self.last_talking_timestamp = None
        self.last_talking_target_value = None

        t0 = time.monotonic_ns()
        self.breathing_epoch = t0  # animation cycle start time
        self.waver_epoch = t0  # cel cycle start time
        # Scifi "data eyes" effect state. `start_data_eyes` / `stop_data_eyes` drive these.
        self.data_eyes_epoch = t0  # cel cycle start time
        self.data_eyes_celnames = []
        self.data_eyes_state = "off"  # "off", "on", "fading". The effect switches on instantly; only the switch-off fades.
        self.data_eyes_on_since_ts = t0  # timestamp at which the effect last switched on from "off"; what the minimum duration counts from
        self.data_eyes_fadeout_start_ts = t0  # timestamp at which the current fadeout begins, possibly still ahead; unused when state != "fading"

        self.animefx_epochs = {}
        self.animefx_trigger_timestamps = {}  # {fx_name: t0}, for effects played by `trigger_animefx` rather than by entering an emotion

        # manual overrides, used for lipsync
        self.animation_key_overrides = {}  # {morph_or_cel_name0: value0, ...}

    # --------------------------------------------------------------------------------
    # Management

    def start(self) -> None:
        """Start the animation thread."""
        logger.info(f"Animator.start (avatar instance '{self.instance_id}'): Animator is starting.")
        self._terminated = False
        def animator_update():
            while not self._terminated:
                try:
                    self.render_animation_frame()
                except Exception:
                    logger.exception("Animator.start")
                    raise  # let the animator stop so we won't spam the log
                time.sleep(0.01)  # rate-limit the renderer to 100 FPS maximum (this could be adjusted later)
        self.animator_thread = threading.Thread(target=animator_update, daemon=True)
        self.animator_thread.start()
        logger.info(f"Animator.start (avatar instance '{self.instance_id}'): Animator startup complete.")

    def exit(self) -> None:
        """Terminate the animation thread.

        Called automatically when the process exits.
        """
        logger.info(f"Animator.exit (avatar instance '{self.instance_id}'): Animator is shutting down.")
        self._terminated = True
        if self.animator_thread is not None:
            self.animator_thread.join()
        self.animator_thread = None
        logger.info(f"Animator.exit (avatar instance '{self.instance_id}'): Animator shutdown complete.")

    def load_emotion_templates(self, emotions: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None) -> None:
        """Load emotion templates.

        `emotions`: `{emotion0: {"pose": {morph0: value0, ...}, "cels": {cel0: value0, ...}}, ...}`
                    Optional dict of custom emotion templates.

                    If not given, this loads the templates from the emotion JSON files
                    in `raven/avatar/assets/emotions/`.

                    If given:
                      - Each emotion NOT supplied is populated from the defaults.
                      - In each emotion that IS supplied, each morph that is NOT mentioned
                        is implicitly set to zero (due to how `apply_emotion_to_pose` works).

                    For an example JSON file containing a suitable dictionary, see `raven/avatar/assets/emotions/_defaults.json`.

                    For available morph names, see `posedict_keys` in `raven.server.modules.avatarutil`.
                    For available cel names, see `supported_cels` in the same module.

                    For some more detail, see `raven/vendor/tha3/poser/modes/pose_parameters.py`.
                    "Arity 2" means `posedict_keys` has separate left/right morphs.

                    If still in doubt, see the GUI panel implementations in `editor.py`.
        """
        # Load defaults as a base
        self.emotions, self.emotion_names = avatarutil.load_emotion_presets(emotions_path)

        # Then override defaults, and add any new custom emotions
        if emotions is not None:
            logger.info(f"load_emotion_templates: loading user-specified templates for emotions {list(sorted(emotions.keys()))}")

            # Convert "cels" dict to celstack format (see also `avatarutil.load_emotion_presets`)
            tmp = copy.copy(emotions)
            for emotion in tmp.values():
                if isinstance(emotion["cels"], dict):
                    celstack = list(emotion["cels"].items())
                    emotion["cels"] = celstack

            self.emotions.update(tmp)

            emotion_names = set(self.emotion_names)
            emotion_names.update(emotions.keys())
            self.emotion_names = list(sorted(emotion_names))
        else:
            logger.info("load_emotion_templates: loaded default emotion templates")

    def load_animator_settings(self, settings: Optional[Dict[str, Any]] = None) -> None:
        """Load animator settings.

        `settings`: `{setting0: value0, ...}`
                    Optional dict of settings. The type and semantics of each value depends on each
                    particular setting.

        For available settings, see `animator_defaults` in `raven.server.config`.

        Particularly for the setting `"postprocessor_chain"` (pixel-space glitch artistry),
        see `postprocessor.py`.
        """
        if settings is None:
            settings = {}

        logger.debug(f"load_animator_settings: user settings: {settings}")

        # Load server-side settings
        try:
            with open(animator_settings_path / "animator.json", "r", encoding="utf-8") as json_file:
                server_settings = json.load(json_file)
        except Exception:
            logger.warning("load_animator_settings: caught exception, skipping server settings", exc_info=True)
            server_settings = {}

        # Validation and filling helpers. Each recurses into nested dicts when the corresponding
        # default value is itself a dict — so e.g. the `crop` sub-dict gets the same drop-unknowns,
        # typecheck, and user→server→built-in fill cascade as the top level, without per-key
        # scaffolding. All three are mutating.
        def drop_unrecognized(settings: Dict[str, Any], defaults: Mapping[str, Any], context: str) -> None:
            unknown_fields = [field for field in settings if field not in defaults]
            if unknown_fields:
                logger.warning(f"load_animator_settings: in {context}: unrecognized settings {sorted(unknown_fields)}; ignoring them")
                for field in unknown_fields:
                    settings.pop(field)
            for field, default_value in defaults.items():
                if field in settings and isinstance(default_value, dict) and isinstance(settings[field], dict):
                    drop_unrecognized(settings[field], default_value, f"{context}.{field}")

        def typecheck(settings: Dict[str, Any], defaults: Mapping[str, Any], context: str) -> None:
            for field, default_value in defaults.items():
                if default_value is None:  # Can't infer expected type from a None default; skip.
                    continue
                if field not in settings:
                    continue
                type_match = (int, float) if isinstance(default_value, (int, float)) else type(default_value)
                if not isinstance(settings[field], type_match):
                    logger.warning(f"load_animator_settings: in {context}: incorrect type for '{field}': got {type(settings[field])} with value '{settings[field]}', expected {type_match}")
                    settings.pop(field)  # (safe; this is not the collection we are iterating over)
                    continue
                if isinstance(default_value, dict):
                    typecheck(settings[field], default_value, f"{context}.{field}")

        def aggregate(settings: Dict[str, Any], fallback_settings: Mapping[str, Any], fallback_context: str) -> None:
            filled_fields = []
            for field, fallback_value in fallback_settings.items():
                if field not in settings:
                    filled_fields.append(field)
                    settings[field] = fallback_value
                elif isinstance(fallback_value, dict) and isinstance(settings[field], dict):
                    aggregate(settings[field], fallback_value, f"{fallback_context}.{field}")
            if filled_fields:  # less spammy logging: report everything at one level at a time
                plural_s = "s" if len(filled_fields) != 1 else ""
                logger.info(f"load_animator_settings: filling in field{plural_s} {filled_fields} from {fallback_context}")

        # Now our settings loading strategy is as simple as:
        settings = dict(settings)  # copy to avoid modifying the original, since we'll pop some stuff.
        if settings:
            drop_unrecognized(settings, _server_config.animator_defaults, context="<user>")
            typecheck(settings, _server_config.animator_defaults, context="<user>")
        if server_settings:
            drop_unrecognized(server_settings, _server_config.animator_defaults, context="<server>")
            typecheck(server_settings, _server_config.animator_defaults, context="<server>")
        # both `settings` and `server_settings` are fully valid at this point
        aggregate(settings, fallback_settings=server_settings, fallback_context="<server>")  # first fill in from server-side settings
        aggregate(settings, fallback_settings=_server_config.animator_defaults, fallback_context="<built-in>")  # then fill in from hardcoded defaults

        logger.debug(f"load_animator_settings: final settings (filled in as necessary): {settings}")

        # Some settings must be applied explicitly.
        logger.debug(f"load_animator_settings: Setting target FPS = {settings['target_fps']}")
        self.target_fps = settings.pop("target_fps")  # controls the network send rate.

        logger.debug(f"load_animator_settings: Setting output format = {settings['format']}")
        encoder = _avatar_instances[self.instance_id]["encoder"]
        encoder.output_format = settings.pop("format")

        # Postprocessor chain swap and upscaler re-instantiation both touch pipeline state that the
        # render thread reads mid-frame — serialize against render via `render_pipeline_lock`.
        with self.render_pipeline_lock:
            logger.debug("load_animator_settings: Sending new effect chain to postprocessor")
            self.postprocessor.chain = settings.pop("postprocessor_chain")  # ...and that's where the postprocessor reads its filter settings from.

            if settings["upscale"] != 1.0:
                # Avoid unnecessary hiccup (if the settings are changed while the animator is running) by re-instantiating the upscaler only when we have to.
                if settings["upscale"] == self.upscale_factor and settings["upscale_preset"] == self.upscale_preset and settings["upscale_quality"] == self.upscale_quality:
                    logger.debug(f"load_animator_settings: Upscale factor {settings['upscale']}x, preset {settings['upscale_preset']}, quality {settings['upscale_quality']}; reusing existing upscaler.")
                    # Can only happen when this is the second or later settings load in the same server session, so `self.target_size` has already been initialized.
                else:
                    logger.debug(f"load_animator_settings: Upscale factor {settings['upscale']}x, preset {settings['upscale_preset']}, quality {settings['upscale_quality']}; configuring upscaler.")
                    self.target_size = int(settings["upscale"] * self.poser.get_image_size())
                    self.upscaler = Upscaler(device=self.device,
                                             dtype=self.poser.dtype,
                                             upscaled_width=self.target_size,
                                             upscaled_height=self.target_size,
                                             preset=settings["upscale_preset"],
                                             quality=settings["upscale_quality"])
                self.upscale_factor = settings["upscale"]
                self.upscale_preset = settings["upscale_preset"]
                self.upscale_quality = settings["upscale_quality"]
            else:
                logger.debug(f"load_animator_settings: Upscale factor {settings['upscale']}x; switching upscaler off.")
                self.target_size = self.poser.get_image_size()
                self.upscaler = None
                self.upscale_factor = None
                self.upscale_preset = None
                self.upscale_quality = None

        # The backdrop image is applied at the client end.
        # We just have the settings in the default config so that the server won't complain upon loading an animator settings file that contains them. This is also to document them.
        # Here, we pop them just to keep the settings dictionary clean (as seen by the rest of this animator), since they're not used by this animator.
        if "backdrop_path" in settings:
            settings.pop("backdrop_path")
        if "backdrop_blur" in settings:
            settings.pop("backdrop_blur")

        # The rest of the settings we can just store in an attribute, and let the animation drivers read them from there.
        self._settings = settings

    def load_image(self, filelike, cel_filelikes: Dict) -> None:
        """Load the image file `filelike`, and replace the current character with it.

        `filelike`: str or pathlib.Path to read a file; or a binary stream such as BytesIO to read that.
        """
        _load = functools.partial(avatarutil.torch_load_rgba_image,
                                  target_w=self.poser.get_image_size(),
                                  target_h=self.poser.get_image_size(),
                                  device=self.device,
                                  dtype=self.poser.dtype)  # load to GPU in linear RGB
        old_animation_running = self.animation_running  # TODO: ugh, would be better to use a lock or something. But one animator instance should only be used from one thread anyway.
        self.animation_running = False
        try:
            plural_s = "s" if len(cel_filelikes) != 1 else ""
            cels_str = f" Received cels: {list(cel_filelikes.keys())}." if len(cel_filelikes) else ""
            logger.info(f"load_image: Loading character image with {len(cel_filelikes)} add-on cel{plural_s}.{cels_str}")
            self.source_image = _load(filelike)  # base image
            self.torch_cels = {celname: _load(cel_filelike) for celname, cel_filelike in cel_filelikes.items()}  # add-on cels, if any

            # Count how many cels this character has for the variable-length "data eyes" effect
            self.data_eyes_celnames = []
            for celname in ("data1", "data2", "data3", "data4"):
                if celname not in cel_filelikes:
                    break
                self.data_eyes_celnames.append(celname)
            plural_s = "s" if len(self.data_eyes_celnames) != 1 else ""
            logger.info(f"load_image: This character has {len(self.data_eyes_celnames)} cel{plural_s} for the scifi 'data eyes' effect.")
            self._warmup_pending = True
        except Exception:
            self.source_image = None
            self.torch_cels = {}
            print(f"{Fore.RED}{Style.BRIGHT}ERROR{Style.RESET_ALL} (see server log for details)")
            logger.exception("load_image")
        finally:
            self.animation_running = old_animation_running

    # --------------------------------------------------------------------------------
    # Animation drivers

    def apply_emotion_to_pose(self, emotion_posedict: Dict[str, float], pose: List[float]) -> List[float]:
        """Copy all morphs except breathing from `emotion_posedict` to `pose`.

        If a morph does not exist in `emotion_posedict`, its value is copied from the original `pose`.

        Return the modified pose.
        """
        new_pose = list(pose)  # copy
        for idx, key in enumerate(avatarutil.posedict_keys):
            if key in emotion_posedict and key != "breathing_index":
                new_pose[idx] = emotion_posedict[key]
        return new_pose

    def animate_blinking(self, pose: List[float]) -> List[float]:
        """Eye blinking animation driver.

        Relevant `self._settings` keys:

        `"blink_interval_min"`: float, seconds, lower limit for random minimum time until next blink is allowed.
        `"blink_interval_max"`: float, seconds, upper limit for random minimum time until next blink is allowed.
        `"blink_probability"`: float, at each frame at a reference of `CALIBRATION_FPS`. FPS-corrected automatically.
        `"blink_confusion_duration"`: float, seconds, upon entering "confusion" emotion, during which blinking
                                      quickly in succession is allowed.

        Return the modified pose.
        """
        # Compute FPS-corrected blink probability
        CALIBRATION_FPS = smoothvalue.CALIBRATION_FPS
        p_orig = self._settings["blink_probability"]  # blink probability per frame at CALIBRATION_FPS
        avg_render_sec = self.render_duration_statistics.average()
        if avg_render_sec > 0:
            avg_render_fps = 1 / avg_render_sec
            # Even if render completes faster, the avatar output is rate-limited to `self.target_fps` at most.
            avg_render_fps = min(avg_render_fps, self.target_fps)
        else:  # No statistics available yet; let's assume we're running at `self.target_fps`.
            avg_render_fps = self.target_fps
        # We give an independent trial for each of `n` "normalized frames" elapsed at `CALIBRATION_FPS` during one actual frame at `avg_render_fps`.
        # Note direction: rendering faster (higher FPS) means less likely to blink per frame, to obtain the same blink density per unit of wall time.
        n = CALIBRATION_FPS / avg_render_fps
        # If at least one of the normalized frames wants to blink, then the actual frame should blink.
        # Doesn't matter that `n` isn't an integer, since the power function over the reals is continuous and we just want a reasonable scaling here.
        p_scaled = 1.0 - (1.0 - p_orig)**n
        should_blink = (random.random() <= p_scaled)

        # Prevent blinking too fast in succession.
        time_now = time.monotonic_ns()
        if self.blink_interval is not None:
            # ...except when the "confusion" emotion has been entered recently.
            seconds_since_last_emotion_change = (time_now - self.last_emotion_change_timestamp) / 10**9
            if self.emotion == "confusion" and seconds_since_last_emotion_change < self._settings["blink_confusion_duration"]:
                pass
            else:
                seconds_since_last_blink = (time_now - self.last_blink_timestamp) / 10**9
                if seconds_since_last_blink < self.blink_interval:
                    should_blink = False

        if not should_blink:
            return pose

        # If there should be a blink, set the wink morphs to 1.
        new_pose = list(pose)  # copy
        for morph_name in ["eye_wink_left_index", "eye_wink_right_index"]:
            idx = avatarutil.posedict_key_to_index[morph_name]
            new_pose[idx] = 1.0

        # Typical for humans is 12...20 times per minute, i.e. 5...3 seconds interval.
        self.last_blink_timestamp = time_now
        self.blink_interval = random.uniform(self._settings["blink_interval_min"],
                                             self._settings["blink_interval_max"])  # seconds; duration of this blink before the next one can begin

        return new_pose

    def animate_talking(self, pose: List[float], target_pose: List[float]) -> List[float]:
        """Talking animation driver.

        Relevant `self._settings` keys:

        `"talking_fps"`: float, how often to re-randomize mouth during talking animation.
                         Early 2000s anime used ~12 FPS as the fastest actual framerate of
                         new cels (not counting camera panning effects and such).
        `"talking_morph"`: str, see `posedict_keys` for available values.
                           Which morph to use for opening and closing the mouth during talking.
                           Any other morphs in the mouth-open group are set to zero while
                           talking is in progress.

        Works by randomizing the mouth-open state in regular intervals.

        When talking ends, the mouth immediately snaps to its position in the target pose
        (to avoid a slow, unnatural closing, since most expressions have the mouth closed).

        Return the modified pose.
        """
        MOUTH_OPEN_MORPHS = ["mouth_aaa_index", "mouth_iii_index", "mouth_uuu_index", "mouth_eee_index", "mouth_ooo_index", "mouth_delta"]
        talking_morph = self._settings["talking_morph"]

        if not self.is_talking:
            try:
                if self.was_talking:  # when talking ends, snap mouth to target immediately
                    new_pose = list(pose)  # copy
                    for key in MOUTH_OPEN_MORPHS:
                        idx = avatarutil.posedict_key_to_index[key]
                        new_pose[idx] = target_pose[idx]
                    return new_pose
                return pose  # most common case: do nothing (not talking, and wasn't talking during previous frame)
            finally:  # reset state *after* processing
                self.last_talking_target_value = None
                self.last_talking_timestamp = None
                self.was_talking = False
        assert self.is_talking

        # With 25 FPS (or faster) output, randomizing the mouth every frame looks too fast.
        # Determine whether enough wall time has passed to randomize a new mouth position.
        TARGET_SEC = 1 / self._settings["talking_fps"]  # rate of "actual new cels" in talking animation
        time_now = time.monotonic_ns()
        update_mouth = False
        if self.last_talking_timestamp is None:
            update_mouth = True
        else:
            time_elapsed_sec = (time_now - self.last_talking_timestamp) / 10**9
            if time_elapsed_sec >= TARGET_SEC:
                update_mouth = True

        # Apply the mouth open morph
        new_pose = list(pose)  # copy
        idx = avatarutil.posedict_key_to_index[talking_morph]
        if self.last_talking_target_value is None or update_mouth:
            # Randomize new mouth position
            x = pose[idx]
            x = abs(1.0 - x) + random.uniform(-2.0, 2.0)
            x = max(0.0, min(x, 1.0))  # clamp (not the manga studio)
            self.last_talking_target_value = x
            self.last_talking_timestamp = time_now
        else:
            # Keep the mouth at its latest randomized position (this overrides the interpolator that would pull the mouth toward the target emotion pose)
            x = self.last_talking_target_value
        new_pose[idx] = x

        # Zero out other morphs that affect mouth open/closed state.
        for key in MOUTH_OPEN_MORPHS:
            if key == talking_morph:
                continue
            idx = avatarutil.posedict_key_to_index[key]
            new_pose[idx] = 0.0

        self.was_talking = True
        return new_pose

    def set_overrides(self, overrides: Dict[str, float]) -> None:
        """Set manual overrides for morphs and/or cel blends.

        All previous overrides are replaced by the new ones.

        For a full list of animation keys you can override here, see `posedict_key_to_index`
        and `supported_cels`, both in `raven.server.modules.avatarutil`.

        The overrides remain in effect until replaced by new overrides.

        To unset all overrides, use `data = {}`.

        Overrides, as the name suggests, override morph and/or cel blend values
        that were computed by the animator. This is particularly useful for lipsyncing,
        but can also be used to disable certain animation features (e.g. eye wink morphs
        for characters with opaque glasses).
        """
        logger.debug(f"set_overrides: got data {overrides}")  # too spammy as info (when lipsyncing)
        # Validate
        for key in overrides:
            if key not in avatarutil.posedict_key_to_index and key not in avatar_cels.supported_cels:
                logger.error(f"set_overrides: unknown animation key '{key}', rejecting overrides")
                raise ValueError(f"Unknown animation key '{key}'; see `raven.server.modules.avatarutil` for available morph and cel blend keys.")
        # Save
        logger.debug("set_overrides: data is valid, applying.")
        self.animation_key_overrides = overrides  # atomic replace

    def modify_overrides(self, action: str, overrides: Dict[str, float]) -> None:
        """Selectively set manual overrides for morphs and/or cel blends.

        `action`: one of "set", "unset".
            "set": set the listed overrides to the given value.
            "unset": remove listed overrides (values ignored). No error even if the override was already removed.

        See `set_overrides`.
        """
        logger.debug(f"modify_overrides: got data {overrides}")  # too spammy as info (when lipsyncing)
        # Validate
        if action not in ("set", "unset"):
            logger.error(f"modify_overrides: unknown action '{action}', rejecting overrides. Valid: 'set', 'unset'.")
            raise ValueError(f"Unknown action '{action}', rejecting overrides. Valid: 'set', 'unset'.")
        for key in overrides:
            if key not in avatarutil.posedict_key_to_index and key not in avatar_cels.supported_cels:
                logger.error(f"modify_overrides: unknown animation key '{key}', rejecting overrides")
                raise ValueError(f"Unknown animation key '{key}'; see `raven.server.modules.avatarutil` for available morph and cel blend keys.")
        # Save
        logger.debug("modify_overrides: data is valid, applying.")
        if action == "set":
            current_overrides = copy.copy(self.animation_key_overrides)
            for key, value in overrides.items():
                current_overrides[key] = value
            self.animation_key_overrides = current_overrides  # atomic replace
        else:  # action == "unset":
            current_overrides = copy.copy(self.animation_key_overrides)
            for key in overrides.keys():
                try:
                    current_overrides.pop(key)
                except KeyError:  # didn't exist
                    pass  # it's fine
            self.animation_key_overrides = current_overrides  # atomic replace

    def apply_overrides(self, pose: List[float], celstack: List[Tuple[str, float]]) -> (List[float], List[Tuple[str, float]]):
        """Apply any manual overrides currently in effect.

        This is actual the animation driver, called by `render_animation_frame`.

        Returns `(new_pose, new_celstack)`, without modifying the originals.
        """
        new_pose = list(pose)  # copy
        new_celstack = copy.copy(celstack)
        overrides = self.animation_key_overrides  # get ref so it doesn't matter if it's replaced while we're rendering
        for key, value in overrides.items():
            if key in avatarutil.posedict_key_to_index:
                idx = avatarutil.posedict_key_to_index[key]
                new_pose[idx] = value
            else:  # key in avatar_cels.supported_cels:
                idx = compositor.get_cel_index_in_stack(key, new_celstack)
                new_celstack[idx] = (key, value)
        return new_pose, new_celstack

    def compute_sway_target_pose(self, original_target_pose: List[float]) -> List[float]:
        """History-free sway animation driver.

        `original_target_pose`: emotion pose to modify with a randomized sway target

        Relevant `self._settings` keys:

        `"sway_morphs"`: List[str], which morphs can sway. By default, this is all geometric transformations,
                         but disabling some can be useful for some characters (such as robots).
                         For available values, see `posedict_keys`.
        `"sway_interval_min"`: float, seconds, lower limit for random time interval until randomizing new sway pose.
        `"sway_interval_max"`: float, seconds, upper limit for random time interval until randomizing new sway pose.
                               Note the limits are ignored when `original_target_pose` changes (then immediately refreshing
                               the sway pose), because an emotion pose may affect the geometric transformations, too.
        `"sway_macro_strength"`: float, [0, 1]. In sway pose, max abs deviation from emotion pose target morph value
                                 for each sway morph, but also max deviation from center. The `original_target_pose`
                                 itself may use higher values; in such cases, sway will only occur toward the center.
                                 See the source code of this function for the exact details.
        `"sway_micro_strength"`: float, [0, 1]. Max abs random noise to sway target pose, added each frame, to make
                                 the animation look less robotic. No limiting other than a clamp of final pose to [-1, 1].

        The sway target pose is randomized again when necessary; this takes care of caching internally.

        Return the modified pose.
        """
        # We just modify the target pose, and let the ODE integrator (`interpolate`) do the actual animation.
        # - This way we don't need to track start state, progress, etc.
        # - This also makes the animation nonlinear automatically: a saturating exponential trajectory toward the target.
        #   - If we want a smooth start toward a target pose/morph, we can e.g. save the timestamp when the animation began, and then ramp the rate of change,
        #     beginning at zero and (some time later, as measured from the timestamp) ending at the original, non-ramped value. The ODE itself takes care of
        #     slowing down when we approach the target state.

        # As documented in the original THA tech reports, on the pose axes, zero is centered, and 1.0 = 15 degrees.
        random_max = self._settings["sway_macro_strength"]  # max sway magnitude from center position of each morph
        noise_max = self._settings["sway_micro_strength"]  # amount of dynamic noise (re-generated every frame), added on top of the sway target, no clamping except to [-1, 1]
        SWAYPARTS = self._settings["sway_morphs"]  # some characters might not sway on all axes (e.g. a robot)

        def macrosway() -> List[float]:  # this handles caching and everything
            time_now = time.monotonic_ns()
            should_pick_new_sway_target = True
            if self.emotion == self.last_emotion:  # same emotion as previous frame?
                if self.sway_interval is not None:  # have we created a swayed pose at least once?
                    seconds_since_last_sway_target = (time_now - self.last_sway_target_timestamp) / 10**9
                    if seconds_since_last_sway_target < self.sway_interval:
                        should_pick_new_sway_target = False
            # else, emotion has changed, invalidating the old sway target, because it is based on the old emotion (since emotions may affect the pose too).

            if not should_pick_new_sway_target:
                if self.last_sway_target_pose is not None:  # When keeping the same sway target, return the cached sway pose if we have one.
                    return self.last_sway_target_pose
                else:  # Should not happen, but let's be robust.
                    return original_target_pose

            new_target_pose = list(original_target_pose)  # copy
            for key in SWAYPARTS:
                idx = avatarutil.posedict_key_to_index[key]
                target_value = original_target_pose[idx]

                # Determine the random range so that the swayed target always stays within `[-random_max, random_max]`, regardless of `target_value`.
                # TODO: This is a simple zeroth-order solution that just cuts the random range.
                #       Would be nicer to *gradually* decrease the available random range on the "outside" as the target value gets further from the origin.
                random_upper = max(0, random_max - target_value)  # e.g. if target_value = 0.2, then random_upper = 0.4  => max possible = 0.6 = random_max
                random_lower = min(0, -random_max - target_value)  # e.g. if target_value = -0.2, then random_lower = -0.4  => min possible = -0.6 = -random_max
                random_value = random.uniform(random_lower, random_upper)

                new_target_pose[idx] = target_value + random_value

            self.last_sway_target_pose = new_target_pose
            self.last_sway_target_timestamp = time_now
            self.sway_interval = random.uniform(self._settings["sway_interval_min"],
                                                self._settings["sway_interval_max"])  # seconds; duration of this sway target before randomizing new one
            return new_target_pose

        # Add dynamic noise (re-generated at `CALIBRATION_FPS`) to the target to make the animation look less robotic, especially once we are near the target pose.
        def add_microsway() -> None:  # DANGER: MUTATING FUNCTION
            CALIBRATION_FPS = smoothvalue.CALIBRATION_FPS  # the rate at which randomizing a new microsway target looks good
            time_now = time.monotonic_ns()
            should_microsway = True
            if self.last_microsway_timestamp is not None:
                seconds_since_last_microsway = (time_now - self.last_microsway_timestamp) / 10**9
                if seconds_since_last_microsway < 1 / CALIBRATION_FPS:
                    should_microsway = False

            if should_microsway:
                for key in SWAYPARTS:
                    idx = avatarutil.posedict_key_to_index[key]
                    x = new_target_pose[idx] + random.uniform(-noise_max, noise_max)
                    x = max(-1.0, min(x, 1.0))
                    new_target_pose[idx] = x
                self.last_microsway_timestamp = time_now

        new_target_pose = macrosway()
        add_microsway()
        return new_target_pose

    def animate_breathing(self, pose: List[float]) -> List[float]:
        """Breathing animation driver.

        Relevant `self._settings` keys:

        `"breathing_cycle_duration"`: seconds. Duration of one full breathing cycle.

        Returns the modified pose.
        """
        breathing_cycle_duration = self._settings["breathing_cycle_duration"]  # seconds

        time_now = time.monotonic_ns()
        t = (time_now - self.breathing_epoch) / 10**9  # seconds since breathing-epoch
        cycle_pos = t / breathing_cycle_duration  # number of cycles since breathing-epoch
        if cycle_pos > 1.0:  # prevent loss of accuracy in long sessions
            self.breathing_epoch = time_now  # TODO: be more accurate here, should sync to a whole cycle
        cycle_pos = cycle_pos - float(int(cycle_pos))  # fractional part

        new_pose = list(pose)  # copy
        idx = avatarutil.posedict_key_to_index["breathing_index"]
        new_pose[idx] = math.sin(cycle_pos * math.pi)**2  # 0 ... 1 ... 0, smoothly, with slow start and end, fast middle
        return new_pose

    def start_data_eyes(self) -> None:
        """Activate the scifi "data eyes" cel effect instantly (full opacity).

        No-op-friendly: if the effect is already on, this just keeps it on.
        If it was fading out, the pending fadeout is abandoned and the effect snaps back to full strength.
        """
        if self.data_eyes_state == "off":  # a snap-back from a fade continues the same appearance
            self.data_eyes_on_since_ts = time.monotonic_ns()
        self.data_eyes_state = "on"

    def trigger_animefx(self, fx_name: str) -> None:
        """Play the anime-style effect `fx_name` from the start, whatever the current emotion.

        The effect runs as it would on entering one of its trigger emotions: for its configured duration, with
        its configured animation type. `fx_name` is one of the names in the "animefx" animator setting; see
        `raven.server.config`. Raises `ValueError` for a name that is not there.
        """
        if fx_name not in {name for name, _ in self._settings["animefx"]}:
            raise ValueError(f"Animator.trigger_animefx: no anime effect named '{fx_name}'")
        self.animefx_trigger_timestamps[fx_name] = time.monotonic_ns()

    def stop_data_eyes(self) -> None:
        """Begin fading out the scifi "data eyes" cel effect.

        Fade duration is `data_eyes_fadeout_duration` (from animator settings). The fade begins no sooner than
        `data_eyes_min_duration` after the effect switched on, so a stop that comes earlier holds it at full
        strength until then.

        No-op unless the effect is currently "on". In particular, calling this while already fading
        does not restart the fadeout, and calling it while off does nothing.
        """
        if self.data_eyes_state != "on":
            return
        earliest_fade_ts = self.data_eyes_on_since_ts + int(self._settings["data_eyes_min_duration"] * 10**9)
        self.data_eyes_fadeout_start_ts = max(time.monotonic_ns(), earliest_fade_ts)
        self.data_eyes_state = "fading"

    def animate_data_eyes(self, celstack: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Scifi "data eyes" cel animation driver. This effect is used by Raven-librarian during LLM tool access.

        The effect is controlled by `start_data_eyes` / `stop_data_eyes`. While active, this driver
        cycles the `data[1234]` cels at `data_eyes_fps` frames per second; after `stop_data_eyes`,
        cel cycling continues during the fadeout (`data_eyes_fadeout_duration` seconds) so the
        ramp-down looks alive.

        Returns the modified celstack.
        """
        new_celstack = copy.copy(celstack)

        # Nothing to render if the current character has no data eyes cels.
        if not self.data_eyes_celnames:
            return new_celstack

        # Compute the current effect strength from state.
        if self.data_eyes_state == "off":
            return new_celstack
        elif self.data_eyes_state == "on":
            strength = 1.0
        else:  # "fading", which may not have begun yet: before its start, the minimum duration is still being held
            fadeout_duration = self._settings["data_eyes_fadeout_duration"]
            elapsed = (time.monotonic_ns() - self.data_eyes_fadeout_start_ts) / 10**9
            if elapsed >= fadeout_duration:
                self.data_eyes_state = "off"
                return new_celstack
            r = numutils.clamp(elapsed / fadeout_duration)  # negative `elapsed` clamps to 0, i.e. full strength
            r = numutils.nonanalytic_smooth_transition(r)
            strength = 1.0 - r

        DATA_EYES_FPS = self._settings["data_eyes_fps"]  # frames per second, cel cycle speed
        if DATA_EYES_FPS == 0.0:  # effect disabled?
            return new_celstack
        self.data_eyes_epoch, new_celstack = compositor.animate_cel_cycle(cycle_duration=(len(self.data_eyes_celnames) / DATA_EYES_FPS),  # len = number of cels, i.e. cycle length in frames
                                                                          epoch=self.data_eyes_epoch,
                                                                          strength=strength,
                                                                          cels=self.data_eyes_celnames,
                                                                          celstack=new_celstack)
        return new_celstack

    def animate_eye_waver(self, strength: float, celstack: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Eye-waver (anime style "intense emotion") cel animation driver.

        `strength` is the cel opacity, range [0, 1].

        Returns the modified celstack.
        """
        EYE_WAVER_FPS = self._settings["eye_waver_fps"]  # frames per second, cel cycle speed
        if EYE_WAVER_FPS == 0.0:  # effect disabled?
            new_celstack = copy.copy(celstack)
            return new_celstack
        self.waver_epoch, new_celstack = compositor.animate_cel_cycle(cycle_duration=(2 / EYE_WAVER_FPS),  # 2 = number of cels, i.e. cycle length in frames
                                                                      epoch=self.waver_epoch,
                                                                      strength=strength,
                                                                      cels=["waver1", "waver2"],
                                                                      celstack=celstack)
        return new_celstack

    def animate_animefx(self, celstack: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Apply the optional anime-style effects that hover around the character.

        Relevant `self._settings` keys: "animefx". See `raven.server.config` for details.
        """
        new_celstack = copy.copy(celstack)
        time_now = time.monotonic_ns()  # TODO: use frame start time (`time_render_start`)?
        for fx_name, fx_config in self._settings["animefx"]:
            # Skip if effect disabled
            if not fx_config["enabled"] or fx_config["duration"] == 0.0 or not fx_config["cels"]:
                continue

            # An effect starts either on entering one of its trigger emotions, or on `trigger_animefx`, and runs
            # from whichever of the two happened last. Skip it if neither has, or if it has since ended.
            starts = []
            if self.emotion in fx_config["emotions"] and self.last_emotion_change_timestamp is not None:
                starts.append(self.last_emotion_change_timestamp)
            if (triggered_at := self.animefx_trigger_timestamps.get(fx_name)) is not None:
                starts.append(triggered_at)
            if not starts:
                continue
            t0 = max(starts)
            if (time_now - t0) / 10**9 >= fx_config["duration"]:
                continue

            # Determine which of the requested cels we actually have available for the current character loaded to this animator; build the animation out of what we have
            cels = []
            for celname in fx_config["cels"]:
                idx = compositor.get_cel_index_in_stack(celname, celstack)
                if idx != -1:  # found?
                    cels.append(celname)

            # Animate the effect with the configured type of cel animation driver
            if fx_config["type"] == "cycle":
                new_epoch, new_celstack = compositor.animate_cel_cycle(cycle_duration=(len(fx_config["cels"]) / fx_config["fps"]),
                                                                       epoch=self.animefx_epochs.get(fx_name, time_now),
                                                                       strength=1.0,
                                                                       cels=cels,
                                                                       celstack=new_celstack)
                self.animefx_epochs[fx_name] = new_epoch
            elif fx_config["type"] == "sequence":
                new_celstack = compositor.animate_cel_sequence(t0=t0,
                                                               duration=fx_config["duration"],
                                                               strength=1.0,
                                                               cels=cels,
                                                               celstack=new_celstack)
            elif fx_config["type"] == "cycle_with_fadeout":
                new_epoch, new_celstack = compositor.animate_cel_cycle_with_fadeout(cycle_duration=(len(fx_config["cels"]) / fx_config["fps"]),
                                                                                    epoch=self.animefx_epochs.get(fx_name, time_now),
                                                                                    strength=1.0,
                                                                                    fadeout_t0=t0,
                                                                                    fadeout_duration=fx_config["duration"],
                                                                                    cels=cels,
                                                                                    celstack=new_celstack)
                self.animefx_epochs[fx_name] = new_epoch
            elif fx_config["type"] == "sequence_with_fadeout":
                new_celstack = compositor.animate_cel_sequence_with_fadeout(t0=t0,
                                                                            duration=fx_config["duration"],
                                                                            strength=1.0,
                                                                            cels=cels,
                                                                            celstack=new_celstack)
            else:
                logger.warning(f"animate_animefx: effect '{fx_name}': unknown animation type '{fx_config['type']}'; supported: 'cycle', 'sequence', 'cycle_with_fadeout', 'sequence_with_fadeout'.")  # spammy, on purpose.
        return new_celstack

    def interpolate(self, current: List[float], target: List[float]) -> List[float]:
        """Interpolate a list of floats from `current` toward `target`.

        Uses the same FPS-corrected exponential decay algorithm as `raven.common.smoothvalue`, which see.

        Relevant `self._settings` keys:

        `"pose_interpolator_step"`: [0, 1]; how far toward `target` to interpolate in one frame,
                                            assuming a reference of `CALIBRATION_FPS`. This is FPS-corrected automatically.
                                            0 means just keep `current`, 1 means immediately replace with `target`.

        This is a history-free rate-based formulation, which needs only the current and target vectors, and
        the step size; there is no need to keep track of e.g. the initial values or the progress along the trajectory.

        Note that looping back the output as `current`, while keeping `target` constant, causes the vector
        to approach `target` on a saturating trajectory. This is because `step` is the fraction of the *current*
        difference between `current` and `target`, which obviously becomes smaller after each repeat.

        This is a feature, not a bug!
        """
        # Compute effective FPS for the step correction.
        # Capped to target_fps because the avatar output is rate-limited.
        rate = self._settings["pose_interpolator_step"]
        avg_render_sec = self.render_duration_statistics.average()
        if avg_render_sec > 0:
            avg_render_fps = min(1.0 / avg_render_sec, self.target_fps)
        else:  # No statistics available yet; assume target_fps.
            avg_render_fps = self.target_fps
        dt = 1.0 / avg_render_fps
        step = smoothvalue.fps_corrected_step(rate, dt)

        # NOTE: When interpolation is applied to a pose, this overwrites blinking, talking, and breathing, but that doesn't matter,
        # because we apply this interpolator first. The other animation drivers may then partially overwrite our result.
        EPSILON = 1e-8
        new = list(current)  # copy
        for idx in range(len(current)):
            delta = target[idx] - current[idx]
            new[idx] = current[idx] + step * delta

            # Prevent denormal floats (which are really slow); important when running on CPU and approaching zero.
            # Our ϵ is really big compared to denormals; but there's no point in continuing to compute ever smaller
            # differences in the animated value when it has already almost (and visually, completely) reached the target.
            if abs(new[idx] - target[idx]) < EPSILON:
                new[idx] = target[idx]
        return new

    # --------------------------------------------------------------------------------
    # Animation logic

    def _choose_phase_clock(self) -> str:
        """How this device's render phases can be timed: `"clock"`, `"events"`, or `"none"`."""
        # Events, because on an accelerator the work is queued: the clock around a phase measures how long it
        # took to *queue*, and making each phase wait for the device, to get a true reading, slows the renderer.
        # An event is timestamped by the device as its stream reaches it, and waits for nothing. On the CPU the
        # work is done where it is called, so the clock is exact.
        if torch.device(self.device).type == "cpu":
            return "clock"
        try:
            events = [torch.Event(device=self.device, enable_timing=True) for _ in range(2 * len(RENDER_PHASES))]
            events[0].record()
            events[1].record()
            events[1].synchronize()
            events[0].elapsed_time(events[1])
        except Exception as exc:  # a backend without timed events: report no breakdown rather than a wrong one
            logger.warning(f"Animator._choose_phase_clock: instance '{self.instance_id}': device '{self.device}' cannot time events, so the render time is not broken down: {type(exc)}: {exc}")
            return "none"
        self._phase_events = events
        return "events"

    def _get_breaks_down_render_time(self) -> bool:
        """Whether the render time is being broken down into phases on this device."""
        return self._phase_clock in ("clock", "events")
    breaks_down_render_time = property(fget=_get_breaks_down_render_time,
                                       doc="Whether the per-phase averages mean anything on this device yet. Read-only.")

    @contextlib.contextmanager
    def _timed_phase(self, phase: str) -> Iterator[None]:
        """Time the work in the `with` block as `phase`, one of `RENDER_PHASES`.

        Records its marks for `render_animation_frame` to read, into `self._frame_phase_marks`, once the frame's
        work is done; nothing is waited for here.
        """
        index = RENDER_PHASES.index(phase)
        start = self._phase_mark(2 * index)
        yield
        self._frame_phase_marks[phase] = (start, self._phase_mark(2 * index + 1))

    def _phase_mark(self, index: int) -> torch.Event | float | None:
        """Mark a point in this frame's render. `index` picks one of the reusable events, two per phase.

        Read an interval between two marks with `_phase_seconds`, once the frame's work is done. `None` when
        this device's phases cannot be timed.
        """
        if self._phase_clock is None:
            self._phase_clock = self._choose_phase_clock()
        if self._phase_clock == "clock":
            return time.perf_counter()
        if self._phase_clock == "none":
            return None
        event = self._phase_events[index]
        event.record()
        return event

    @staticmethod
    def _phase_seconds(start: torch.Event | float | None, end: torch.Event | float | None) -> float | None:
        """Seconds between two marks from `_phase_mark`, or `None` if they are not timed.

        For events, call only once the device has reached `end`.
        """
        if start is None or end is None:
            return None
        if isinstance(start, float):
            return end - start
        end.synchronize()  # a no-op once the frame has been copied to the CPU, which is where this is called
        return start.elapsed_time(end) / 1000  # milliseconds -> seconds

    def render_animation_frame(self) -> None:
        """Render an animation frame.

        If the previous rendered frame has not been retrieved yet, do nothing.
        """
        if self.source_image is None:  # if no input image, do nothing.
            return
        if not self.animation_running:  # if paused, do nothing.
            return
        if self.new_frame_available:  # if no one has retrieved the latest rendered frame yet, do nothing.
            return

        # Warmup: on the first frame after loading a new image, run one forward pass through the
        # full pipeline to prime CUDA kernels and allocate intermediate tensors. We do this here
        # (not in `load_image`) so that it runs on the animator thread (correct per-thread CUDA state)
        # and after `load_animator_settings` (correct upscale target size).
        if self._warmup_pending:
            self._warmup_pending = False
            logger.info("render_animation_frame: warming up render pipeline")
            with timer() as tim:
                with torch.inference_mode():
                    warmup_image = self.source_image * 2.0 - 1.0  # [0, 1] -> [-1, 1], same transform as render pipeline
                    warmup_pose = torch.zeros(self.poser.get_num_parameters(), device=self.device, dtype=self.poser.get_dtype())
                    warmup_output = self.poser.pose(warmup_image, warmup_pose)[0]
                    warmup_output.add_(1.0)
                    warmup_output.mul_(0.5)  # [-1, 1] -> [0, 1]
                    if self.upscaler is not None:
                        warmup_output = self.upscaler.upscale(warmup_output)
                    self.postprocessor.render_into(warmup_output)
            logger.info(f"render_animation_frame: warmup complete in {tim.dt:0.6g}s")

        # Snapshot the crop settings for this frame. Taking a copy here (rather than reading `self._settings["crop"]` live later on)
        # ensures the bbox we apply matches the bbox we report in the per-frame `X-Crop` header, even if the settings are updated
        # between the crop step and the encoder stage.
        crop_snapshot = dict(self._settings["crop"])
        do_crop = crop_snapshot["enabled"]

        time_render_start = time.monotonic_ns()

        self.emotion = self.pending_emotion  # update from pending emotion at start of frame (this avoids a race condition between `set_emotion` and `render_animation_frame`)

        current_emotion_template = self.emotions[self.emotion]
        def valid_cels_from_emotion_template():
            # In an emotion template, accept only the known cels for the semi-realistic effects that render on the character itself
            return [(celname, strength) for celname, strength in current_emotion_template["cels"] if celname in avatar_cels.supported_cels]
        if self.current_pose is None:  # initialize character pose at startup
            # `current_pose` and `current_celstack` hold the character's instantaneous state.
            self.current_pose = avatarutil.posedict_to_pose(current_emotion_template["pose"])
            self.current_celstack = valid_cels_from_emotion_template()

        # Some animation drivers need to know when the emotion last changed.
        if self.emotion != self.last_emotion:  # emotion different from previous frame?
            self.last_emotion_change_timestamp = time_render_start

        # Compute target pose and celstack (which we interpolate toward)
        target_posedict = current_emotion_template["pose"]
        target_celstack = valid_cels_from_emotion_template()
        target_pose = self.apply_emotion_to_pose(target_posedict, self.current_pose)
        target_pose = self.compute_sway_target_pose(target_pose)

        # Apply manual overrides. Doing this to *target* pose (not directly to current pose) makes the lipsync overrides take effect smoothly.
        # This looks especially good at pose interpolator step = 0.3.
        target_pose, target_celstack = self.apply_overrides(target_pose, target_celstack)

        # Animate pose
        self.current_pose = self.interpolate(self.current_pose, target_pose)
        self.current_pose = self.animate_blinking(self.current_pose)
        self.current_pose = self.animate_talking(self.current_pose, target_pose)
        self.current_pose = self.animate_breathing(self.current_pose)

        # Animate celstack
        target_cel_strengths = [v for k, v in target_celstack]
        current_cel_strengths = [v for k, v in self.current_celstack]  # TODO: fix unnecessary data conversion back and forth
        current_cel_strengths = self.interpolate(current_cel_strengths, target_cel_strengths)
        self.current_celstack = [(k, v) for (k, _), v in zip(self.current_celstack, current_cel_strengths)]

        # Apply scifi "data eyes" effect (LLM tool access indicator). The driver is state-driven; see `start_data_eyes` / `stop_data_eyes`.
        self.current_celstack = self.animate_data_eyes(self.current_celstack)

        # Apply eye-waver effect (anime-style "intense emotion")
        waver1_idx = compositor.get_cel_index_in_stack("waver1", target_celstack)  # "waver1" in the emotion controls the eye-waver effect strength
        if waver1_idx != -1:  # found?
            _, strength = target_celstack[waver1_idx]
            self.current_celstack = self.animate_eye_waver(strength, self.current_celstack)

        with torch.inference_mode():
            with self._timed_phase("celblend"):
                blended_source_image = compositor.render_celstack(self.source_image, self.current_celstack, self.torch_cels)
                # data range [0, 1] -> [-1, 1], for poser
                blended_source_image.mul_(2.0)
                blended_source_image.sub_(1.0)

            # - [0]: model's output index for the full result image
            # - model's data range is [-1, +1], linear intensity ("gamma encoded")
            with self._timed_phase("pose"):
                pose = torch.tensor(self.current_pose, device=self.device, dtype=self.poser.get_dtype())
                output_image = self.poser.pose(blended_source_image, pose)[0]

            # data range [-1, 1] -> [0, 1], for the rest of processing
            with self._timed_phase("normalize"):
                output_image.add_(1.0)
                output_image.mul_(0.5)

            # Cel-based anime effects that go *around* the character.
            # Note we build an independent celstack (and separately at each frame) for these.
            # Apply these after posing, but before upscaling or postprocessing.
            with self._timed_phase("animefx"):
                if self._settings["animefx_enabled"]:
                    fx_celstack = [(celname, 0.0) for celname in self.torch_cels if celname.startswith("fx_")]  # TODO: do this efficiently
                    fx_celstack = self.animate_animefx(fx_celstack)
                    output_image = compositor.render_celstack(output_image, fx_celstack, self.torch_cels)

            # Crop → upscale → postprocess. The crop goes BEFORE the upscaler so that with an expensive
            # upscaler (Anime4K) and an aggressive crop, the upscaler only processes the kept region —
            # this is what makes Anime4K viable on lower-end hardware when a narrow crop is in effect.
            # The region is protected by `render_pipeline_lock`: mid-frame settings updates (upscaler
            # reconfigure, postprocessor chain swap) wait their turn rather than tearing a frame.
            with self.render_pipeline_lock:
                # Snapshot the uncropped post-upscale size for the client's per-frame header.
                # This is the size the full (non-cropped) upscaled frame *would* have occupied, so the
                # client can position the cropped texture where the full square would have been.
                _, h_poser, w_poser = output_image.shape
                upscale_factor_for_header = self.upscale_factor if self.upscale_factor is not None else 1.0
                full_size = (int(w_poser * upscale_factor_for_header), int(h_poser * upscale_factor_for_header))

                with self._timed_phase("crop"):
                    if do_crop:
                        c, h, w = output_image.shape
                        x1 = int(crop_snapshot["left"] * w)
                        x2 = int(crop_snapshot["right"] * w)
                        y1 = int(crop_snapshot["top"] * h)
                        y2 = int(crop_snapshot["bottom"] * h)
                        output_image = output_image[:, y1:y2, x1:x2]

                with self._timed_phase("upscale"):
                    if self.upscaler is not None:
                        # Track the cropped size through upscale: with crop-before-upscale, the target
                        # is `upscale_factor × cropped_poser_size`, which changes whenever the crop
                        # bbox changes. `reconfigure_output_size` is a cheap attribute update (no NN
                        # re-instantiation) when input size varies, since the pipeline handles
                        # variable input via `AutoDownscalePre`.
                        _, cropped_h, cropped_w = output_image.shape
                        target_w = int(cropped_w * self.upscale_factor)
                        target_h = int(cropped_h * self.upscale_factor)
                        self.upscaler.reconfigure_output_size(target_w, target_h)
                        output_image = self.upscaler.upscale(output_image)

                with self._timed_phase("postprocess"):
                    # Postprocessor re-inits its per-resolution state lazily on first render_into at a
                    # new size, so no explicit reconfigure is needed here even after the crop changes.
                    # (See raven/common/video/postprocessor.py:512.)
                    self.postprocessor.render_into(output_image)  # apply pixel-space glitch artistry

            with self._timed_phase("gamma"):
                output_image[:3, :, :] = torch_linear_to_srgb(output_image[:3, :, :])  # apply gamma correction

            # convert [c, h, w] float -> [h, w, c] uint8
            with self._timed_phase("dataformat"):
                c, h, w = output_image.shape
                output_image = torch.transpose(output_image.reshape(c, h * w), 0, 1).reshape(h, w, c)
                output_image = (255.0 * output_image).byte()

            with self._timed_phase("tocpu"):
                output_image_numpy = output_image.detach().cpu().numpy()

        # Update the last-emotion state last, so that all animation drivers have access to the old emotion, too.
        self.last_emotion = self.emotion

        # Update FPS counter, measuring the complete render process.
        #
        # This is used for FPS compensation by the animation routines, and works regardless of whether metrics are enabled.
        # (CUDA will perform all its pending async operations at the latest when we send the final tensor to the CPU.)
        #
        # This says how fast the renderer *can* run on the current hardware; note we never render more frames than the client consumes.
        time_now = time.monotonic_ns()
        if self.source_image is not None:
            render_elapsed_sec = (time_now - time_render_start) / 10**9
            self.render_duration_statistics.add_datapoint(render_elapsed_sec)
            # The copy to the CPU above has waited for the device, so every mark has been reached by now.
            for phase, (start, end) in self._frame_phase_marks.items():
                seconds = self._phase_seconds(start, end)
                if seconds is not None:
                    self.phase_duration_statistics[phase].add_datapoint(seconds)

        # Set the new rendered frame as the output image, and mark the frame as ready for consumption.
        with self.output_lock:
            self.result_image = output_image_numpy  # atomic replace
            self.result_crop = crop_snapshot  # per-frame snapshot — the bbox that was actually applied (or the full-bbox "disabled" value)
            self.result_full_size = full_size  # (w, h) of the uncropped output, for the client's widget-positioning math
            self.new_frame_available = True

        # Log the FPS counter in 5-second intervals. Note we only reach this when running (not paused).
        if self.last_report_time is None or time_now - self.last_report_time > 5e9:
            avg_render_sec = self.render_duration_statistics.average()
            msec = round(1000 * avg_render_sec, 1)
            fps = round(1 / avg_render_sec, 1) if avg_render_sec > 0.0 else 0.0
            breakdown = ""
            if self.breaks_down_render_time:
                breakdown = "; " + ", ".join(f"{phase} {1000 * statistics.average():.1f}ms"
                                             for phase, statistics in self.phase_duration_statistics.items())
            logger.debug(f"render_animation_frame (avatar instance '{self.instance_id}'): "
                         f"render {msec:.1f}ms [{fps} FPS available]{breakdown}")
            self.last_report_time = time_now

# --------------------------------------------------------------------------------

class Encoder:
    """Network transport encoder.

    We read each frame from the animator as it becomes ready, and keep it available in `self.current_frame`
    until the next frame arrives. The `self.current_frame` reference is replaced atomically, so this needs no lock
    (you always get the latest available frame at the time you access `current_frame`).
    """

    def __init__(self, instance_id: str) -> None:
        self.current_frame = None
        self.encoder_thread = None
        self.output_format = _server_config.animator_defaults["format"]  # default until animator settings are loaded; note `output_format` is writable from other threads!
        self.instance_id = instance_id
        self.latest_frame_sent = None  # for co-operation with `result_feed` (NOTE: only one feed allowed per instance!) (TODO: relax this assumption? A bit difficult to do.)
        # Running averages of encode and wait durations, for the per-frame X-Server-Stats header.
        # Populated by the encoder thread (see `encoder_update`); read by `result_feed.generate`.
        self.encode_duration_statistics = RunningAverage()
        self.wait_duration_statistics = RunningAverage()

    def start(self) -> None:
        """Start the output encoder thread."""
        logger.info(f"Encoder.start (avatar instance '{self.instance_id}'): Encoder is starting.")
        self._terminated = False
        def encoder_update():
            last_report_time = None

            while not self._terminated:
                time_encode_start = time.monotonic_ns()

                # Retrieve a new frame from the animator if available.
                animator = _avatar_instances[self.instance_id]["animator"]
                have_new_frame = False
                with animator.output_lock:
                    if animator.new_frame_available:
                        image_rgba = animator.result_image  # atomic get
                        crop_snapshot = animator.result_crop  # the bbox applied to this specific frame
                        full_size = animator.result_full_size  # uncropped (w, h) for this frame
                        animator.new_frame_available = False  # animation frame consumed; start rendering the next one
                        have_new_frame = True  # This flag is needed so we can release the animator lock as early as possible.

                # If a new frame arrived, pack it for sending (only once for each new frame).
                if have_new_frame:
                    try:
                        # Important: grab reference to `output_format` just once per frame; may be changed (atomic replace) by another thread while we're encoding.
                        output_format = self.output_format

                        # time_now = time.monotonic_ns()
                        if output_format.upper() == "QOI":  # Quite OK Image format - like PNG, but fast
                            # Ugh, we must copy because the data isn't C-contiguous... but this is still faster than the other formats.
                            current_frame = (output_format.upper(), qoi.encode(image_rgba.copy(order="C")), crop_snapshot, full_size)  # input: uint8 array of shape (h, w, c)
                        else:  # use PIL
                            pil_image = PIL.Image.fromarray(np.uint8(image_rgba[:, :, :3]))
                            if image_rgba.shape[2] == 4:
                                alpha_channel = image_rgba[:, :, 3]
                                pil_image.putalpha(PIL.Image.fromarray(np.uint8(alpha_channel)))

                            buffer = io.BytesIO()
                            if output_format == "PNG":
                                kwargs = {"compress_level": 1}
                            elif output_format == "TGA":
                                kwargs = {"compression": "tga_rle"}
                            else:
                                kwargs = {}
                            pil_image.save(buffer,
                                           format=output_format.upper(),
                                           **kwargs)
                            current_frame = (output_format, buffer.getvalue(), crop_snapshot, full_size)
                        # pack_duration_sec = (time.monotonic_ns() - time_now) / 10**9  # DEBUG / benchmarking

                        # We now have a new encoded frame; but first, sync with network send.
                        # This prevents from rendering/encoding more frames than are actually sent.
                        previous_frame = self.current_frame
                        if previous_frame is not None:
                            time_wait_start = time.monotonic_ns()
                            # Wait in 1ms increments until the previous encoded frame has been sent
                            while self.latest_frame_sent != id(previous_frame) and not self._terminated:
                                time.sleep(0.001)
                            time_now = time.monotonic_ns()
                            wait_elapsed_sec = (time_now - time_wait_start) / 10**9
                        else:
                            wait_elapsed_sec = 0.0

                        self.current_frame = current_frame  # atomic replace so no need for a lock
                    except Exception:
                        logger.exception("Encoder.start")
                        raise  # let the encoder shut down so we won't spam the log

                    # Update FPS counter.
                    time_now = time.monotonic_ns()
                    walltime_elapsed_sec = (time_now - time_encode_start) / 10**9
                    encode_elapsed_sec = walltime_elapsed_sec - wait_elapsed_sec
                    self.encode_duration_statistics.add_datapoint(encode_elapsed_sec)
                    self.wait_duration_statistics.add_datapoint(wait_elapsed_sec)

                # Log the FPS counter in 5-second intervals.
                time_now = time.monotonic_ns()
                if animator.animation_running and (last_report_time is None or time_now - last_report_time > 5e9):
                    avg_encode_sec = self.encode_duration_statistics.average()
                    msec = round(1000 * avg_encode_sec, 1)
                    avg_wait_sec = self.wait_duration_statistics.average()
                    wait_msec = round(1000 * avg_wait_sec, 1)
                    fps = round(1 / avg_encode_sec, 1) if avg_encode_sec > 0.0 else 0.0
                    logger.debug(f"encoder_update (avatar instance '{self.instance_id}'): "
                                 f"encode {msec:.1f}ms [{fps} FPS available]; "
                                 f"send sync wait {wait_msec:.1f}ms")
                    last_report_time = time_now

                time.sleep(0.01)  # rate-limit the encoder to 100 FPS maximum (this could be adjusted later)
        self.encoder_thread = threading.Thread(target=encoder_update, daemon=True)
        self.encoder_thread.start()
        logger.info(f"Encoder.start (avatar instance '{self.instance_id}'): Encoder startup complete.")

    def exit(self) -> None:
        """Terminate the output encoder thread.

        Called automatically when the process exits.
        """
        logger.info(f"Encoder.exit (avatar instance '{self.instance_id}'): Encoder is shutting down.")
        self._terminated = True
        if self.encoder_thread is not None:
            self.encoder_thread.join()
        self.encoder_thread = None
        self.current_frame = None
        logger.info(f"Encoder.exit (avatar instance '{self.instance_id}'): Encoder shutdown complete.")
