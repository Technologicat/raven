#!/usr/bin/python
"""WSGI/HTTP server, serving various AI components, mainly to Raven-<app-of-the-day> on localhost.

Customized from `server.py` in the discontinued SillyTavern-extras.

Contains an animated avatar mechanism for an AI character (continued from Talkinghead in ST-Extras).

The `tts` module is new, based on Kokoro-82M. All old TTS options are gone. This gives us lipsync for the avatar.
"""

# TODO: convert prints to use logger where appropriate

import argparse

from .. import __version__
from ..common import replserver

parser = argparse.ArgumentParser(prog="Raven-server", description="Server for specialized local AI models, based on the discontinued SillyTavern-extras")
parser.add_argument('-v', '--version', action='version', version=('%(prog)s ' + __version__))
parser.add_argument("--config", metavar='some.python.module', default="raven.server.config", type=str, help="Python module containing the server config (default is 'raven.server.config')")
parser.add_argument("--port", type=int, help="Specify the port on which the application is hosted (default is set in the server config module)")
parser.add_argument("--listen", action="store_true", help="Host the app on the local network (if not set, the server is visible to localhost only)")
parser.add_argument("--secure", action="store_true", help="Require an API key (will be auto-created first time, and printed to console each time on server startup)")
parser.add_argument("--max-content-length", help="Set the max content length for the Flask app config.")
parser.add_argument("--vram-report", metavar='PATH', default=None,
                    help="Write the per-module VRAM measurement to PATH as JSON (it is printed to the console either way). Measure on an otherwise idle GPU; the figures come from the driver, so anything else using the card lands in whichever module was loading at the time.")
parser.add_argument('--log', metavar='PATH', default=None,
                    help='mirror stderr log to this file (overwritten each run)')
parser.add_argument('--log-level', default='INFO',
                    choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                    help='root logger level (default: INFO)')
replserver.add_argument(parser)
args = parser.parse_args()

import logging
import signal
from ..common import logsetup
from ..common import quitsignal
logsetup.configure(level=getattr(logging, args.log_level),
                   logfile=args.log)
logger = logging.getLogger(__name__)

logger.info(f"Raven-server {__version__} starting.")

logger.info("Loading libraries...")
from unpythonic import timer
with timer() as tim:
    import gc
    import importlib
    import json
    import os
    import pathlib
    import secrets
    import time
    import traceback
    from collections.abc import Callable
    from typing import List, Union

    from colorama import Fore, Style, init as colorama_init
    import markdown

    from flask import Flask, jsonify, request, abort, render_template_string, Response
    from flask_cors import CORS
    from flask_compress import Compress
    from waitress import serve

    from .. import __version__

    from ..common import netutil
    from ..common import text as common_text

    from . import util as serverutil
    # The server modules are imported once the config says which are enabled; see `_server_module`. Most of
    # them load torch or spaCy, which a server running only `websearch` and `webfetch` does not need.
logger.info(f"Libraries loaded in {tim.dt:0.6g}s.")

# --------------------------------------------------------------------------------
# Inits that must run before we proceed any further

colorama_init()

app = Flask(__name__)
CORS(app)  # allow cross-domain requests
# Compress responses, but not streamed ones. A response is streamed so that it arrives as it is produced, and
# the compressor holds the first bytes back to compress them, which delays even the headers until the stream
# ends — measured in `investigations/abort-inflight-request/`. That undoes `serverutil.stream_job`, which
# exists so the client holds the response from the start.
app.config["COMPRESS_STREAMS"] = False
Compress(app)

api_key = None  # secure mode
ignore_auth = []  # endpoints (Python functions) whose web API we want not to require an API key

# --------------------------------------------------------------------------------
# Web API and its support functions

def is_authorize_ignored(request) -> bool:
    """Check whether the API endpoint called by `request` is in `ignore_auth`."""
    view_func = app.view_functions.get(request.endpoint)
    if view_func is not None:
        if view_func in ignore_auth:
            return True
    return False

def is_authorized(request) -> bool:
    """Check whether `request` is authorized.

    - When not in "--secure" mode, all requests are authorized.
    - HTTP OPTIONS requests are always authoriszed.
    - If the API endpoint being called is in the server's `ignore_auth`, the request is always authorized.

    Otherwise: the correct API key must be present in the request for the request to be authorized.
    """
    if not args.secure:
        return True
    if request.method == "OPTIONS":  # The options check is required so CORS doesn't get angry
        return True
    if is_authorize_ignored(request):
        return True
    # Check if an API key is present and valid, otherwise return unauthorized
    return (getattr(request.authorization, "token", "") == api_key)

@app.before_request
def before_request():
    request.start_time = time.monotonic()
    try:
        if not is_authorized(request):
            print(f"{Fore.YELLOW}{Style.NORMAL}WARNING: Unauthorized access (missing or wrong API key) from {request.remote_addr}{Style.RESET_ALL}")
            response = jsonify({"error": "401: Invalid API key"})
            response.status_code = 401
            return response
    except Exception as e:
        print(f"{Fore.RED}{Style.NORMAL}Internal server error during API key check.{Style.RESET_ALL} Details follow.")
        traceback.print_exc()
        return f"500 Internal Server Error\n{e}\n\n", 500

@app.after_request
def after_request(response):
    duration = time.monotonic() - request.start_time
    response.headers["X-Request-Duration"] = str(duration)  # seconds
    return response

# ----------------------------------------
# server metadata endpoints

@app.route("/", methods=["GET"])
def index():
    """Return usage documentation.

    No inputs.

    Output is suitable for rendering in a web browser.
    """
    with open(pathlib.Path(os.path.join(os.path.dirname(__file__), "README.md")).expanduser().resolve(), "r", encoding="utf8") as f:
        content = f.read()
    return render_template_string(markdown.markdown(content, extensions=["tables"]))

@app.route("/health", methods=["GET"])
def health():
    """A simple ping endpoint for clients to check that the server is running.

    No inputs, no outputs - if you get a 200 OK, it means the server heard you.
    """
    return "OK"

@app.route("/api/modules", methods=["GET"])
def get_modules():
    """Get a list of enabled modules.

    No inputs.

    Output format is JSON::

        {"modules": ["modulename0",
                     ...]}
    """
    modules = []
    if avatar.is_available():
        modules.append("avatar")
    if classify.is_available():
        modules.append("classify")
    if embeddings.is_available():
        modules.append("embeddings")
    if imagefx.is_available():
        modules.append("imagefx")
    if natlang.is_available():
        modules.append("natlang")
    if sanitize.is_available():
        modules.append("sanitize")
    if stt.is_available():
        modules.append("stt")
    if translate.is_available():
        modules.append("translate")
    if tts.is_available():
        modules.append("tts")
    if websearch.is_available():
        modules.append("websearch")
    if webfetch.is_available():
        modules.append("webfetch")
    return jsonify({"modules": modules})

# ----------------------------------------
# module: avatar

@app.route("/api/avatar/info", methods=["GET"])
def api_avatar_info():
    """Return metadata about the THA3 posing engine the module loaded.

    No inputs.

    Output is JSON::

        {"model": "<THA3 variant>",
         "repository": "<HF repository the THA3 models are installed from>"}

    A client uses this to say which model served it, which the server's configuration decides.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")
    logger.debug("api_avatar_info: capabilities requested")
    try:
        return jsonify(avatar.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_avatar_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/avatar/load", methods=["POST"])
def api_avatar_load():
    """Start a new avatar instance, and load the avatar sprite posted as a file in the request.

    Input is POST, Content-Type "multipart/form-data", with one file attachment, named "file".

    The file should be an RGBA image in a format that Pillow can read. It will be autoscaled to 512x512.

    Optionally, there may be more file attachments, one for each add-on cel. The attachment name
    for each is the cel name. For supported cels, see `supported_cels` in `raven.server.modules.avatarutil`,
    and for animefx cels, `raven.server.config`.

    Output is JSON::

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID the new avatar instance. Use this instance ID in the
    other avatar API endpoints to target the operations to this instance.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    try:
        stream = request.files["file"].stream  # the base image
        cel_streams = {celname: request.files[celname].stream
                       for celname in request.files
                       if celname not in ("file", "json")}  # add-on cels the client also sent, if any
        logger.debug(f"api_avatar_load: base image plus {len(cel_streams)} add-on cel{common_text.plural_s(len(cel_streams))}: "
                     f"{sorted(cel_streams)}")
        instance_id = avatar.load(stream=stream,
                                  cel_streams=cel_streams)
    except Exception as exc:
        abort(400, f"api_avatar_load: failed, reason: {type(exc)}: {exc}")

    return jsonify({"instance_id": instance_id})

@app.route("/api/avatar/reload", methods=["POST"])
def api_avatar_reload():
    """For an existing avatar instance, load the avatar sprite posted as a file in the request, replacing the current sprite.

    Input is POST, Content-Type "multipart/form-data", with two file attachments, named "file" and "json".

    The "file" attachment should be an RGBA image in a format that Pillow can read. It will be autoscaled to 512x512.

    Optionally, there may be more file attachments, one for each add-on cel. The attachment name
    for each is the cel name. For supported cels, see `supported_cels` in `raven.server.modules.avatarutil`,
    and for animefx cels, `raven.server.config`.

    The "json" attachment should contain the API call parameters as JSON:

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    try:
        parameters = netutil.unpack_parameters_from_json_file_attachment(request.files["json"].stream)
        if "instance_id" not in parameters or not isinstance(parameters["instance_id"], str):
            abort(400, 'api_avatar_reload: "instance_id" is required')

        stream = request.files["file"].stream  # the base image
        cel_streams = {celname: request.files[celname].stream
                       for celname in request.files
                       if celname not in ("file", "json")}  # add-on cels the client also sent, if any

        logger.debug(f"api_avatar_reload: instance '{parameters['instance_id']}', base image plus "
                     f"{len(cel_streams)} add-on cel{common_text.plural_s(len(cel_streams))}: {sorted(cel_streams)}")
        avatar.reload(instance_id=parameters["instance_id"],
                      stream=stream,
                      cel_streams=cel_streams)
    except Exception as exc:
        abort(400, f"api_avatar_reload: failed, reason: {type(exc)}: {exc}")
    return "OK"

@app.route("/api/avatar/unload", methods=["POST"])
def api_avatar_unload():
    """Unload (delete) the given avatar instance.

    This automatically causes the `result_feed` for that instance to shut down.

    Input is JSON::

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID you got from `api_avatar_load`.

    Succeeds whether or not that instance is currently loaded: the point of the call is that the instance is
    gone afterwards, and one that was never here satisfies that already. So a client releasing its avatar
    during shutdown does not have to know whether the server has been restarted underneath it.

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_unload: "instance_id" is required')

    logger.debug(f"api_avatar_unload: instance '{data['instance_id']}'")
    avatar.unload(data["instance_id"])
    return "OK"

@app.route("/api/avatar/heartbeat", methods=["POST"])
def api_avatar_heartbeat():
    """Tell the server that this client still holds the given avatar instances.

    An instance whose client has not checked in for `avatar_session_timeout` seconds (server config) is
    unloaded. `raven.client.api` sends this every 10 s for every instance it has loaded and not unloaded.

    Input is JSON::

        {"instance_ids": ["one_instance_id", "another", ...]}

    Output is JSON::

        {"unknown": [...]}

    listing those of the given IDs that are not loaded here — typically held from before a server restart.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if ("instance_ids" not in data or not isinstance(data["instance_ids"], list)
            or not all(isinstance(x, str) for x in data["instance_ids"])):
        abort(400, 'api_avatar_heartbeat: "instance_ids" is required, as a list of strings')

    # No per-call DEBUG line: every client with an avatar sends this every few seconds.
    return jsonify({"unknown": avatar.heartbeat(data["instance_ids"])})

@app.route("/api/avatar/load_emotion_templates", methods=["POST"])
def api_avatar_load_emotion_templates():
    """Load custom emotion templates for avatar, or reset to defaults.

    Input is JSON::

        {"instance_id": "some_important_string",
         "emotions": {"emotion0": {"morph0": value0,
                                   ...}
                      ...}
        }

    For details, see `Animator.load_emotion_templates` in `raven/server/modules/avatar.py`.

    To reload server defaults, send `"emotions": {}` or omit it.

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_load_emotion_templates: "instance_id" is required')

    instance_id = data["instance_id"]
    emotions = data.get("emotions", {})
    logger.debug(f"api_avatar_load_emotion_templates: instance '{instance_id}', "
                 f"{len(emotions)} template{common_text.plural_s(len(emotions))}" if emotions else
                 f"api_avatar_load_emotion_templates: instance '{instance_id}', resetting to defaults")
    avatar.load_emotion_templates(instance_id, emotions)
    return "OK"

@app.route("/api/avatar/load_animator_settings", methods=["POST"])
def api_avatar_load_animator_settings():
    """Load custom settings for avatar animator and postprocessor, or reset to defaults.

    Input is JSON::

        {"instance_id": "some_important_string",
         "animator_settings": {"name0": value0,
                               ...}
        }

    For details, see `Animator.load_animator_settings` in `animator.py`.

    To reload server defaults, send `"animator_settings": {}` or omit it.

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_load_animator_settings: "instance_id" is required')

    instance_id = data["instance_id"]
    animator_settings = data.get("animator_settings", {})
    logger.debug(f"api_avatar_load_animator_settings: instance '{instance_id}', "
                 f"{len(animator_settings)} setting{common_text.plural_s(len(animator_settings))}" if animator_settings else
                 f"api_avatar_load_animator_settings: instance '{instance_id}', resetting to defaults")
    avatar.load_animator_settings(instance_id, animator_settings)
    return "OK"

@app.route("/api/avatar/start", methods=["POST"])
def api_avatar_start():
    """Start the avatar animation.

    Input is JSON::

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.

    A character must be loaded first; use `/api/avatar/load` to do that.

    To pause, use `/api/avatar/stop`.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_start: "instance_id" is required')

    logger.debug(f"api_avatar_start: instance '{data['instance_id']}'")
    avatar.start(data["instance_id"])
    return "OK"

@app.route("/api/avatar/stop", methods=["POST"])
def api_avatar_stop():
    """Pause the avatar animation.

    Input is JSON::

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.

    To resume, use `/api/avatar/start`.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_stop: "instance_id" is required')

    logger.debug(f"api_avatar_stop: instance '{data['instance_id']}'")
    avatar.stop(data["instance_id"])
    return "OK"

@app.route("/api/avatar/start_talking", methods=["POST"])
def api_avatar_start_talking():
    """Start the mouth animation for talking.

    Input is JSON::

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.

    This is the generic, non-lipsync animation that randomizes the mouth.

    This is useful for applications without actual voiced audio, such as
    an LLM when TTS is offline, or a low-budget visual novel.

    For speech with automatic lipsync, see `tts_speak_lipsynced`.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_start_talking: "instance_id" is required')

    logger.debug(f"api_avatar_start_talking: instance '{data['instance_id']}'")
    avatar.start_talking(data["instance_id"])
    return "OK"

@app.route("/api/avatar/stop_talking", methods=["POST"])
def api_avatar_stop_talking():
    """Stop the mouth animation for talking.

    Input is JSON::

        {"instance_id": "some_important_string"}

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.

    This is the generic, non-lipsync animation that randomizes the mouth.

    This is useful for applications without actual voiced audio, such as
    an LLM when TTS is offline, or a low-budget visual novel.

    For speech with automatic lipsync, see `tts_speak_lipsynced`.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_stop_talking: "instance_id" is required')

    logger.debug(f"api_avatar_stop_talking: instance '{data['instance_id']}'")
    avatar.stop_talking(data["instance_id"])
    return "OK"

@app.route("/api/avatar/set_emotion", methods=["POST"])
def api_avatar_set_emotion():
    """Set avatar emotion to that posted in the request.

    Input is JSON::

        {"instance_id": "some_important_string",
         "emotion_name": "curiosity"}

    where the key "emotion_name" is literal, and the value is the emotion to set.

    Here the important string is the instance ID you got from `api_avatar_load`.

    No outputs.

    There is no getter, by design. If the emotion state is meaningful to you,
    keep a copy in your frontend, and sync that to the server.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")
    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_set_emotion: "instance_id" is required')
    if "emotion_name" not in data or not isinstance(data["emotion_name"], str):
        abort(400, 'api_avatar_set_emotion: "emotion_name" is required')

    instance_id = data["instance_id"]
    emotion_name = data["emotion_name"]
    # No per-call DEBUG line here, unlike the other avatar routes: the client re-asserts the emotion on a
    # timer while the avatar sits idle, so a trace per call is a line every few seconds saying nothing
    # happened. `avatar.set_emotion` logs an actual change, at INFO.
    avatar.set_emotion(instance_id, emotion_name)
    return "OK"

@app.route("/api/avatar/set_overrides", methods=["POST"])
def api_avatar_set_overrides():
    """Directly control the animator's morphs from the client side.

    Useful for lipsyncing.

    Input is JSON::

        {"instance_id": "some_important_string",
         "overrides": {"morph0": value0,
                       ...}
        }

    To unset overrides, set `"overrides": {}` or omit it.

    See `raven.avatar.pose_editor` for available morphs. Value range for most morphs is [0, 1],
    and for morphs taking also negative values, it is [-1, 1].

    No outputs.

    There is no getter, by design. If the override state is meaningful to you,
    keep a copy in your frontend, and sync that to the server.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_set_overrides: "instance_id" is required')

    instance_id = data["instance_id"]
    overrides = data.get("overrides", {})
    logger.debug(f"api_avatar_set_overrides: instance '{instance_id}', {len(overrides)} morph{common_text.plural_s(len(overrides))}")
    avatar.set_overrides(instance_id, overrides)
    return "OK"

@app.route("/api/avatar/modify_overrides", methods=["POST"])
def api_avatar_modify_overrides():
    """Selectively directly control the animator's morphs from the client side.

    Only the listed overrides are modified.

    Otherwise works like `api_avatar_set_overrides`, which see.

    Input is JSON::

        {"instance_id": "some_important_string",
         "action": "set",
         "overrides": {"morph0": value0,
                       ...}
        }

    `action`: one of "set", "unset".
        "set": set the listed overrides to the given value.
        "unset": remove listed overrides (values ignored). No error even if the override was already removed.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_modify_overrides: "instance_id" is required')

    instance_id = data["instance_id"]
    action = data.get("action", "set")
    overrides = data.get("overrides", {})
    logger.debug(f"api_avatar_modify_overrides: instance '{instance_id}', action '{action}', "
                 f"{len(overrides)} morph{common_text.plural_s(len(overrides))}")
    avatar.modify_overrides(instance_id, action, overrides)
    return "OK"

@app.route("/api/avatar/start_data_eyes", methods=["POST"])
def api_avatar_start_data_eyes():
    """Activate the scifi "data eyes" cel effect (LLM tool access indicator).

    The effect switches on instantly. To switch it off (with fadeout), POST to `/api/avatar/stop_data_eyes`.

    Input is JSON::

        {"instance_id": "some_important_string"}

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_start_data_eyes: "instance_id" is required')

    logger.debug(f"api_avatar_start_data_eyes: instance '{data['instance_id']}'")
    avatar.start_data_eyes(data["instance_id"])
    return "OK"

@app.route("/api/avatar/stop_data_eyes", methods=["POST"])
def api_avatar_stop_data_eyes():
    """Begin fading out the scifi "data eyes" cel effect.

    Fade duration is the animator setting `data_eyes_fadeout_duration`, and the fade waits until the effect has
    been on for `data_eyes_min_duration`.

    Input is JSON::

        {"instance_id": "some_important_string"}

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_stop_data_eyes: "instance_id" is required')

    logger.debug(f"api_avatar_stop_data_eyes: instance '{data['instance_id']}'")
    avatar.stop_data_eyes(data["instance_id"])
    return "OK"

@app.route("/api/avatar/trigger_animefx", methods=["POST"])
def api_avatar_trigger_animefx():
    """Play an anime-style effect from the start, whatever the current emotion.

    Input is JSON::

        {"instance_id": "some_important_string",
         "fx_name": "notice"}

    where "fx_name" is one of the names in the "animefx" animator setting.

    No outputs.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")

    data = request.get_json()
    if "instance_id" not in data or not isinstance(data["instance_id"], str):
        abort(400, 'api_avatar_trigger_animefx: "instance_id" is required')
    if "fx_name" not in data or not isinstance(data["fx_name"], str):
        abort(400, 'api_avatar_trigger_animefx: "fx_name" is required')

    logger.debug(f"api_avatar_trigger_animefx: instance '{data['instance_id']}', effect '{data['fx_name']}'")
    avatar.trigger_animefx(data["instance_id"], data["fx_name"])
    return "OK"

@app.route("/api/avatar/result_feed")
def api_avatar_result_feed():
    """Video output.

    Example::

        GET /api/avatar/result_feed?instance_id=some_important_string

    where `some_important_string` is what `/api/avatar/load` gave you.

    The instance ID is an URL parameter to make it trivially easy to display the video stream
    in a web browser. (You still have to get the ID from `/api/avatar/load`; it's an UUID,
    so unfortunately it's not very human-friendly.)

    Output is a "multipart/x-mixed-replace" stream of video frames, each as an image file.
    The payload separator is "--frame".

    The file format can be set in the animator settings. The frames are always sent
    with the Content-Type and Content-Length headers set.
    """
    if not avatar.is_available():
        abort(403, "Module 'avatar' not running")
    logger.debug(f"api_avatar_result_feed: instance '{request.args.get('instance_id')}'")
    return avatar.result_feed(instance_id=request.args.get("instance_id"))  # this will yell if the instance doesn't exist so we don't have to
ignore_auth.append(api_avatar_result_feed)   # TODO: does this make sense?

@app.route("/api/avatar/get_available_filters")
def api_avatar_get_available_filters():
    """Get metadata of all available postprocessor filters and their available parameters.

    The intended audience of this endpoint is developers; this is useful for dynamically
    building an editor GUI for the postprocessor chain.

    No inputs.

    Output is JSON::

        {"filters": [
                      [filter_name, {"defaults": {param0_name: default_value0,
                                                  ...},
                                     "ranges": {param0_name: [min_value0, max_value0],
                                                ...},
                                     "docstring": "Filter description with `param`: notes per param."}],
                       ...
                    ]
        }

    For any given parameter, the format of the parameter range depends on the parameter type:

      - numeric (int or float): [min_value, max_value]
      - bool: [true, false]
      - multiple-choice str: [choice0, choice1, ...]
      - RGB color: ["!RGB"]
      - safe to ignore in GUI: ["!ignore"]

    In the case of an RGB color parameter, the default value is of the form [R, G, B],
    where each component is a float in the range [0, 1].

    You can detect the type from the default value.
    """
    if not (avatar.is_available() or imagefx.is_available()):
        abort(403, "Neither of modules 'avatar' or 'imagefx' is running")
    logger.debug("api_avatar_get_available_filters: capabilities requested")
    from ..common.video.postprocessor import Postprocessor  # noqa: PLC0415 -- torch; only `avatar` and `imagefx` need it
    return jsonify({"filters": Postprocessor.get_filters()})

# ----------------------------------------
# module: classify

@app.route("/api/classify/info", methods=["GET"])
def api_classify_info():
    """Return metadata about the classification model the module loaded.

    No inputs.

    Output is JSON::

        {"model": "joeddav/distilbert-base-uncased-go-emotions-student"}

    A client uses this to say which model served it, which the server's configuration decides.
    """
    if not classify.is_available():
        abort(403, "Module 'classify' not running")
    logger.debug("api_classify_info: capabilities requested")
    try:
        return jsonify(classify.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_classify_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/classify", methods=["POST"])
def api_classify():
    """Perform sentiment analysis (emotion classification) on the text posted in the request. Return the result.

    Input is JSON::

        {"text": "Blah blah blah."}

    Output is JSON::

        {"classification": [{"label": emotion0, "score": confidence0},
                            ...]}

    sorted by score, descending, so that the most probable emotion is first.
    """
    if not classify.is_available():
        abort(403, "Module 'classify' not running")

    data = request.get_json()

    if "text" not in data or not isinstance(data["text"], str):
        abort(400, 'api_classify: "text" is required and must be a string')

    # The text is not logged. This endpoint is fed whatever is being said in the chat, so its input is the
    # conversation itself; the label that comes back is from a fixed vocabulary and says nothing on its own.
    logger.debug(f"api_classify: {len(data['text'])} characters")
    try:
        classification = classify.classify_text(data["text"])
        logger.debug(f"api_classify: top label '{classification[0]['label']}'" if classification else
                     "api_classify: no labels returned")
        gc.collect()
        return jsonify({"classification": classification})
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_classify: failed, reason: {type(exc)}: {exc}")

@app.route("/api/classify/labels", methods=["GET"])
def api_classify_labels():
    """Return the available classifier labels for text sentiment (character emotion).

    No inputs.

    Output is JSON::

        {"labels": [emotion0,
                    ...]}

    The actual labels depend on the classifier model.
    """
    if not classify.is_available():
        abort(403, "Module 'classify' not running")

    logger.debug("api_classify_labels: capabilities requested")
    try:
        classification = classify.classify_text("")
        labels = [x["label"] for x in classification]
        return jsonify({"labels": labels})
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_classify_labels: failed, reason: {type(exc)}: {exc}")

# ----------------------------------------
# module: embeddings

@app.route("/api/embeddings/info")
def api_embeddings_info():
    """Return metadata about the loaded embedding models.

    No inputs.

    Output is JSON::

        {"models": {"default": {"model": "Snowflake/snowflake-arctic-embed-l",
                                "dimension": 1024},
                    ...}}

    The keys of `models` are roles (the keys of `embedding_models` in the server
    config). For each role, `model` is the HuggingFace repo identifier the server
    loaded for that role, and `dimension` is the output vector length. Clients use
    this to size storage and to avoid hardcoding canonical values that might drift
    if the server config changes.
    """
    if not embeddings.is_available():
        abort(403, "Module 'embeddings' not running")
    logger.debug("api_embeddings_info: capabilities requested")
    try:
        return jsonify(embeddings.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_embeddings_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/embeddings/compute", methods=["POST"])
def api_embeddings_compute():
    """Compute the vector embedding of one or more sentences of text.

    Input is JSON::

        {"text": "Blah blah blah.",
         "model": "default"}

    or::

        {"text": ["Blah blah blah.",
                  ...],
         "model": "default"}

    or::

        {"text": ["Blah blah blah.",
                  ...],
         "model": "Snowflake/snowflake-arctic-embed-l"}

    The "model" field is optional. It selects the embedding role, or directly the embedding model:

      - If not specified, "default" is used, thus choosing the default role.

      - If specified, the value must be either:
          - a role: the keys of `embedding_models` in the server config,
          - a HuggingFace model name: the values of `embedding_models`in the server config.

        The default config is `raven.server.config`, but note the server's `--config` command-line
        option, which can be used to specify a different config at server startup.

      - If specified but the model is not present on the server, the request aborts with HTTP error 400.

    This functionality is provided because different models may be good for different use cases;
    e.g. beside a general-purpose embedder, having a separate specialized "qa" embedder that maps
    questions and related answers near each other.

    Output is also JSON::

        {"embedding": array}

    or::

        {"embedding": [array0,
                       ...]}

    respectively.
    """
    if not embeddings.is_available():
        abort(403, "Module 'embeddings' not running")  # this is the only optional module
    data = request.get_json()
    if "text" not in data:
        abort(400, 'api_embeddings_compute: "text" is required')

    sentences: Union[str, List[str]] = data["text"]
    model: str = data.get("model", "default")  # See `embedding_models` in `raven.server.config`. Both the keys (roles) and the values (raw model names) are valid here.

    if not (isinstance(sentences, str) or (isinstance(sentences, list) and all(isinstance(x, str) for x in sentences))):
        abort(400, 'api_embeddings_compute: "text" must be string or array of strings')
    if isinstance(sentences, str):
        nitems = 1
    else:
        nitems = len(sentences)

    logger.debug(f"api_embeddings_compute: {nitems} item{'s' if nitems != 1 else ''} with model '{model}'")
    try:
        vectors = embeddings.embed_sentences(sentences, model=model)
        return jsonify({"embedding": vectors})
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_embeddings_compute: failed, reason: {type(exc)}: {exc}")

# ----------------------------------------
# module: imagefx

@app.route("/api/imagefx/process", methods=["POST"])
def api_imagefx_process():
    """Run an image through a postprocessor chain.

    This can be used e.g. for blurring a client-side background for the AI avatar,
    running the blur filter on the server's GPU.

    Input is POST, Content-Type "multipart/form-data", with two file attachments:

        "file": the actual image file (binary, any supported format)
        "json": the API call parameters, in JSON format.

    The parameters are::

        {"format": "png",
         "filters": [[filter0, {param0_name: value0, ...}],
                     ...]}

    Supported image formats (both input and output) are RGB/RGBA formats supported by Pillow,
    and QOI (Quite OK Image).

    If you need speed, and your client supports it, prefer the QOI format. Especially the
    encoder is dozens of times faster than PNG's, and compresses almost as tightly.

    To get supported filters, call the endpoint `/api/avatar/get_available_filters`.
    Don't mind the name - the endpoint is available whenever at least one of `avatar`
    or `imagefx` is loaded.

    Output is an image with mimetype "image/<format>".
    """
    if not imagefx.is_available():
        abort(403, "Module 'imagefx' not running")

    try:
        file = request.files["file"]
        parameters = netutil.unpack_parameters_from_json_file_attachment(request.files["json"].stream)
        postprocessor_chain = parameters["filters"]
        format = parameters["format"]

        # Filter names, not the image, and not the uploaded filename either -- a user's filename is theirs.
        logger.debug(f"api_imagefx_process: format '{format}', {len(postprocessor_chain)} filter{common_text.plural_s(len(postprocessor_chain))}: "
                     f"{[name for name, _settings in postprocessor_chain]}")
        processed_image = imagefx.process(file.stream,
                                          output_format=format,
                                          postprocessor_chain=postprocessor_chain)
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_imagefx_process: failed, reason: {type(exc)}: {exc}")

    return Response(processed_image, mimetype=f"image/{format.lower()}")

@app.route("/api/imagefx/upscale", methods=["POST"])
def api_imagefx_upscale():
    """Upscale an image with Anime4K.

    Input is POST, Content-Type "multipart/form-data", with two file attachments:

        "file": the actual image file (binary, any supported format)
        "json": the API call parameters, in JSON format.

    The parameters are::

        {"format": "png",
         "upscaled_width": 1920,
         "upscaled_height": 1080,
         "preset": "C",
         "quality": "high"}

    Supported image formats (both input and output) are RGB/RGBA formats supported by Pillow,
    and QOI (Quite OK Image).

    Preset is "A", "B" or "C", corresponding to the Anime4K preset with the same letter;
    for the meanings, see `raven.common.video.upscaler`.

    Quality is "high" or "low".

    If you need speed, and your client supports it, prefer the QOI format. Especially the
    encoder is dozens of times faster than PNG's, and compresses almost as tightly.

    Output is an image with mimetype "image/<format>".
    """
    if not imagefx.is_available():
        abort(403, "Module 'imagefx' not running")

    try:
        file = request.files["file"]
        parameters = netutil.unpack_parameters_from_json_file_attachment(request.files["json"].stream)

        format = parameters["format"]
        upscaled_width = parameters["upscaled_width"]
        upscaled_height = parameters["upscaled_height"]
        preset = parameters["preset"]
        quality = parameters["quality"]

        logger.debug(f"api_imagefx_upscale: format '{format}', target {upscaled_width}x{upscaled_height}, "
                     f"preset '{preset}', quality '{quality}'")
        processed_image = imagefx.upscale(file.stream,
                                          output_format=format,
                                          upscaled_width=upscaled_width,
                                          upscaled_height=upscaled_height,
                                          preset=preset,
                                          quality=quality)
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_imagefx_upscale: failed, reason: {type(exc)}: {exc}")

    return Response(processed_image, mimetype=f"image/{format.lower()}")

# ----------------------------------------
# module: natlang

@app.route("/api/natlang/analyze", methods=["POST"])
def api_natlang_analyze():
    """Perform NLP analysis on the text posted in the request. Return the result as JSON.

    The NLP analysis is done via spaCy using the `spacy_model` set in the server config
    (see `raven.server.config`). Analysis currently includes part-of-speech tagging,
    lemmatization, and named entity recognition.

    Input is JSON::

        {"text": "Blah blah blah."}

    To send multiple texts at once, use a list::

        {"text": ["Blah blah blah.",
                  "The quick brown fox jumps over the lazy dog."]}

    This is more efficient than sending one text at a time, as it allows the spaCy backend
    to batch the texts.

    Optional fields:

        {"text": "...",
         "pipes": ["tok2vec", "parser", "senter"],
         "with_vectors": false}

    "pipes": If provided, enable only the listed pipes. Which ones exist depend on the loaded spaCy
             model. Effectively applies `with nlp.select_pipes(enable=pipes): ...` on the server side.
             Useful to save processing time for partial analysis — e.g. the three pipes shown above
             split text into sentences for "en_core_web_sm" without running POS/lemma/NER.

    "with_vectors": If `true`, each returned doc additionally carries its `doc.tensor` (base64-encoded
                    float32). `token.vector` on the client-reconstructed docs then falls through to
                    `doc.tensor[i]`, giving feature parity with in-process spaCy use. Default `false`
                    to keep the wire small — most consumers don't read vectors.

    Output is a JSON list. Each item describes one analyzed document::

        [{"lang": "en",
          "doc": <spaCy's `Doc.to_json()` output>,
          "lexical": [{"is_alpha": true, "like_num": false}, ...],  # one per token, in order
          "vectors": {"dim": 96, "b64": "..."}}]   # present only when with_vectors=true

    The `lang` field is authoritative per-item (makes the format naturally multilingual-ready).
    The `doc` field is spaCy's own `Doc.to_json()` output unchanged, so non-Python clients can
    consume the endpoint directly — the schema is documented upstream at
    https://spacy.io/api/doc#to_json

    The `lexical` field carries the flags spaCy computes per token by language-specific rules, so a
    client without spaCy reads the tokens as spaCy would.

    Python clients: the most convenient way to call this endpoint is `natlang_analyze`
    in `raven.client.api`, which deserializes the response back into spaCy `Doc` objects via
    `raven.common.spacydocs.deserialize_spacy_docs`, or `natlang_tokens`, which reads the tokens
    without spaCy via `raven.common.spacydocs.tokens_from_json`.
    """
    if not natlang.is_available():
        abort(403, "Module 'natlang' not running")

    data = request.get_json()

    if "text" not in data:
        abort(400, 'api_natlang_analyze: "text" is required')

    text = data["text"]
    if not (isinstance(text, str) or (isinstance(text, list) and all(isinstance(item, str) for item in text))):
        abort(400, 'api_natlang_analyze: "text" must be a string or a list of strings')

    if "pipes" in data:
        pipes = data["pipes"]
        if not (isinstance(pipes, list) and all(isinstance(pipe_name, str) for pipe_name in pipes)):
            abort(400, 'api_natlang_analyze: "pipes", if provided, must be a list of strings')
    else:
        pipes = None  # use the default pipes for the loaded spaCy model

    with_vectors = data.get("with_vectors", False)
    if not isinstance(with_vectors, bool):
        abort(400, 'api_natlang_analyze: "with_vectors", if provided, must be a bool')

    nitems = 1 if isinstance(text, str) else len(text)
    nchars = len(text) if isinstance(text, str) else sum(len(item) for item in text)
    logger.debug(f"api_natlang_analyze: {nitems} item{'s' if nitems != 1 else ''}, {nchars} characters, "
                 f"pipes {pipes if pipes is not None else 'default'}, with_vectors={with_vectors}")
    try:
        return natlang.analyze(text, pipes, with_vectors=with_vectors)
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_natlang_analyze: failed, reason: {type(exc)}: {exc}")

@app.route("/api/natlang/info", methods=["GET"])
def api_natlang_info():
    """Return metadata about the loaded spaCy pipeline.

    No inputs.

    Output is JSON::

        {"model": "en_core_web_sm",
         "version": "3.8.0"}

    `model` is the pipeline's name and `version` the version of it installed on the server, so that a
    client can say which pipeline analyzed its text.
    """
    if not natlang.is_available():
        abort(403, "Module 'natlang' not running")
    logger.debug("api_natlang_info: capabilities requested")
    try:
        return jsonify(natlang.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_natlang_info: failed, reason: {type(exc)}: {exc}")

# ----------------------------------------
# module: sanitize

@app.route("/api/sanitize/info", methods=["GET"])
def api_sanitize_info():
    """Return metadata about the dehyphenation model the module loaded.

    No inputs.

    Output is JSON::

        {"model": "multi"}

    A client uses this to say which model served it, which the server's configuration decides.
    """
    if not sanitize.is_available():
        abort(403, "Module 'sanitize' not running")
    logger.debug("api_sanitize_info: capabilities requested")
    try:
        return jsonify(sanitize.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_sanitize_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/sanitize/dehyphenate", methods=["POST"])
def api_sanitize_dehyphenate():
    """Dehyphenate the text posted in the request, using a small, specialized AI model.

    The AI is a character-level contextual embeddings model from the
    Flair-NLP project.

    This can be used to clean up broken text e.g. as extracted
    from a PDF file:

        Text that was bro-
        ken by hyphenation.

    -->

        Text that was broken by hyphenation.

    If you intend to send the text to an LLM, having it broken
    by hyphenation doesn't matter much in practice, but this
    makes the text much nicer for humans to look at.

    Be aware that this often causes paragraphs to run together,
    because the likely-paragraph-split analyzer is not perfect.
    We could analyze one paragraph at a time, but we currently don't,
    because the broken input text could contain blank lines at
    arbitrary positions, so these are not a reliable indicator
    of actual paragraph breaks. If you have known paragraphs you
    want to preserve, you can send them as a list to process each
    separately.

    The primary use case for this in Raven is English text; but the
    backend (with the "multi" model) does autodetect 300+ languages,
    so give it a try.

    This is based on the `dehyphen` package. The analysis applies a small,
    specialized AI model (not an LLM) to evaluate the perplexity of the
    different possible hyphenation options (in the example, "bro ken",
    "bro-ken", "broken") that could have produced the hyphenated text.
    The engine automatically picks the choice with the minimal perplexity
    (i.e. the most likely according to the model).

    We then apply some heuristics to clean up the output.

    Input is JSON::

        {"text": "Text that was bro-\nken by hyphenation."}

    or

        {"text": ["Text that was bro-\nken by hyphenation.",
                  "Some more hyp-\nhenated text."]}

    Output is also JSON::

        {"text": "Text that was broken by hyphenation."}

    or

        {"text": ["Text that was broken by hyphenation.",
                  "Some more hyphenated text."]}

    respectively.
    """
    if not sanitize.is_available():
        abort(403, "Module 'sanitize' not running")

    data = request.get_json()

    if "text" not in data:
        abort(400, 'api_sanitize_dehyphenate: "text" is required')

    text = data["text"]
    if not (isinstance(text, str) or (isinstance(text, list) and all(isinstance(item, str) for item in text))):
        abort(400, 'api_sanitize_dehyphenate: "text" must be a string or a list of strings')

    try:
        nitems = 1 if isinstance(text, str) else len(text)
        nchars = len(text) if isinstance(text, str) else sum(len(item) for item in text)
        logger.debug(f"api_sanitize_dehyphenate: {nitems} item{'s' if nitems != 1 else ''}, "
                     f"{nchars} characters")
        output_text = sanitize.dehyphenate(text)
        return jsonify({"text": output_text})
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_sanitize_dehyphenate: failed, reason: {type(exc)}: {exc}")

# ----------------------------------------
# module: stt

# TODO: add OpenAI compatible "/api/v1/audio/transcriptions", for other client apps?

@app.route("/api/stt/info")
def api_stt_info():
    """Return metadata about the loaded STT model.

    No inputs.

    Output is JSON::

        {"sample_rate": 16000,
         "model": "openai/whisper-base"}

    `sample_rate` is the model's native input rate in Hz. `model` is the
    HuggingFace repo identifier the server loaded. Clients use this to avoid
    hardcoding canonical values that might drift if the server config changes.
    """
    if not stt.is_available():
        abort(403, "Module 'stt' not running")
    logger.debug("api_stt_info: capabilities requested")
    try:
        return jsonify(stt.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_stt_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/stt/transcribe", methods=["POST"])
def api_stt_transcribe():
    """Transcribe speech audio into text.

    This uses the speech recognition model configured in `raven.server.config`
    (default `whisper-large-v3-turbo`).

    Request: POST, Content-Type "multipart/form-data", with two file attachments:

        "file": the audio file (binary, any format supported by PyAV)
        "json": the API call parameters, in JSON format.

    Parameters in the JSON file::

        {"prompt":   "The following is a discussion on AI, particularly Qwen3.",
         "language": "en"}

    Both fields are optional. `language` is an ISO-639-1 code; omit for
    autodetect. `prompt` conditions the model on text that resembles the
    expected transcription — see `raven.common.audio.speech.stt.transcribe`
    for detailed Whisper-prompting guidance (pattern examples, the 224-token
    limit, the "not an instruction-following model" nuance, further reading).

    Response: JSON::

        {"text": "This is the speech transcribed as text."}
    """
    if not stt.is_available():
        abort(403, "Module 'stt' not running")

    try:
        file = request.files["file"]
        parameters = netutil.unpack_parameters_from_json_file_attachment(request.files["json"].stream)

        prompt = parameters.get("prompt", None)
        language = parameters.get("language", None)

        # Neither the audio nor the transcription is logged, and neither is `prompt`, which is free text
        # the caller wrote to bias the decoding. A recording of someone's voice is personal data outright,
        # and what they said is the whole content of the request.
        logger.debug(f"api_stt_transcribe: language {language or 'autodetect'}, "
                     f"prompt {'given' if prompt else 'none'}")
        result = stt.speech_to_text(file.stream,
                                    prompt=prompt,
                                    language=language)
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_stt_transcribe: failed, reason: {type(exc)}: {exc}")

    return jsonify({"text": result})

# ----------------------------------------
# module: translate

@app.route("/api/translate/info", methods=["GET"])
def api_translate_info():
    """Return metadata about the translation models, and the spaCy pipeline that splits text into sentences the module loaded.

    No inputs.

    Output is JSON::

        {"models": {"<target_lang>": {"<source_lang>": "<HF repo id>", ...}, ...},
         "spacy": {"model": "en_core_web_sm", "version": "3.8.0"}}

    A client uses this to say which model served it, which the server's configuration decides.
    """
    if not translate.is_available():
        abort(403, "Module 'translate' not running")
    logger.debug("api_translate_info: capabilities requested")
    try:
        return jsonify(translate.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_translate_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/translate", methods=["POST"])
def api_translate():
    """Translate the text posted in the request. Return the translation.

    This uses a small, specialized AI model (not an LLM).

    Input is JSON::

        {"text": "The quick brown fox jumps over the lazy dog.",
         "source_lang": "en",
         "target_lang": "fi"}

    Output is also JSON::

        {"translation": "Nopea ruskea kettu hyppää laiskan koiran yli."}

    To send several texts, use a list::

        {"text": ["The quick brown fox jumps over the lazy dog.",
                  "Please translate this text, too."],
         "source_lang": "en",
         "target_lang": "fi"}

    -->

        {"translation": ["Nopea ruskea kettu hyppää laiskan koiran yli.",
                         "Ole hyvä ja käännä tämäkin teksti."]}
    """
    if not translate.is_available():
        abort(403, "Module 'translate' not running")

    data = request.get_json()

    if "text" not in data:
        abort(400, 'api_translate: "text" is required')
    if "source_lang" not in data:
        abort(400, 'api_translate: "source_lang" is required')
    if "target_lang" not in data:
        abort(400, 'api_translate: "target_lang" is required')

    text = data["text"]
    if not (isinstance(text, str) or (isinstance(text, list) and all(isinstance(item, str) for item in text))):
        abort(400, 'api_translate: "text" must be a string or a list of strings')

    source_lang = data["source_lang"]
    if not isinstance(source_lang, str):
        abort(400, 'api_translate: "source_lang" must be a string')

    target_lang = data["target_lang"]
    if not isinstance(target_lang, str):
        abort(400, 'api_translate: "target_lang" must be a string')

    try:
        nitems = 1 if isinstance(text, str) else len(text)
        nchars = len(text) if isinstance(text, str) else sum(len(item) for item in text)
        logger.debug(f"api_translate: {nitems} item{'s' if nitems != 1 else ''}, {nchars} characters, {source_lang} -> {target_lang}")
        translation = translate.translate_text(text=text,
                                               source_lang=source_lang,
                                               target_lang=target_lang)
        return jsonify({"translation": translation})
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_translate: failed, reason: {type(exc)}: {exc}")

# ----------------------------------------
# module: tts

def _list_voices():
    if not tts.is_available():
        abort(403, "Module 'tts' not running")
    logger.debug("_list_voices: capabilities requested")  # shared by /api/tts/list_voices and /v1/audio/voices
    try:
        return jsonify({"voices": tts.get_voices()})
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"_list_voices: failed, reason: {type(exc)}: {exc}")

@app.route("/api/tts/info")
def api_tts_info():
    """Return metadata about the loaded TTS model.

    No inputs.

    Output is JSON::

        {"sample_rate": 24000,
         "model": "hexgrad/Kokoro-82M"}

    `sample_rate` is the model's native output rate in Hz. `model` is the
    HuggingFace repo identifier the server loaded. Clients use this to avoid
    hardcoding canonical values that might drift if the server config changes.
    """
    if not tts.is_available():
        abort(403, "Module 'tts' not running")
    logger.debug("api_tts_info: capabilities requested")
    try:
        return jsonify(tts.get_info())
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_tts_info: failed, reason: {type(exc)}: {exc}")

@app.route("/api/tts/list_voices")
def api_tts_list_voices():
    """Text to speech.

    Get list of voice names from the speech synthesizer.

    No inputs.

    Output is JSON::

        {"voices": [voice0, ...]}

    See:

        https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
    """
    return _list_voices()

@app.route("/api/tts/speak", methods=["POST"])
def api_tts_speak():
    """Text to speech.

    NOTE: `espeak-ng` must be installed manually because it's a non-Python dependency.
    The TTS engine Kokoro-82M uses it as a phonemizer fallback for out-of-dictionary words
    in English, as well as for some non-English languages.

    Input is JSON::

        {"text": "Blah blah blah.",
         "voice": "af_bella",
         "speed": 1.0,
         "format": "flac",
         "get_metadata": true,
         "stream": false}

    Only the "text" field is mandatory.

    For available voices, call the endpoint `/api/tts/list_voices`.

    For available formats, see `tts.text_to_speech`.

    The audio file is returned as the response content. Content-Type is "audio/<format>", e.g. "audio/mp3".

    If "get_metadata" is true, an extra **custom header** "x-word-timestamps" is returned, with JSON data
    containing word-level timestamps and phonemes:

        [{"word": "reasonably" (URL-encoded to ASCII with percent-escaped UTF-8),
          "phonemes": "ɹˈizənəbli" (URL-encoded to ASCII with percent-escaped UTF-8),
          "start_time": 2.15,
          "end_time": 2.75},
         ...]

    The start and end times are measured in seconds from start of audio.

    This data is useful for lipsyncing and captioning.

    Note "get_metadata" currently only works in English (we use a local Kokoro with only English installed).
    """
    if not tts.is_available():
        abort(403, "Module 'tts' not running")

    data = request.get_json()

    if "text" not in data or not isinstance(data["text"], str):
        abort(400, 'api_tts_speak: "text" is required')
    text = data["text"]

    voice = data.get("voice", "af_bella")  # TODO: sane default
    speed = float(data.get("speed", 1.0))
    format = data.get("format", "flac")
    get_metadata = data.get("get_metadata", True)  # bool flag
    stream = data.get("stream", False)  # bool flag

    try:
        speed = float(speed)
    except ValueError:
        abort(400, 'api_tts_speak: "speed", if specified, should be a number')

    # The text is what the character is about to say, so it is chat content and stays out of the log.
    logger.debug(f"api_tts_speak: {len(text)} characters, voice '{voice}', speed {speed}, format "
                 f"'{format}', get_metadata={get_metadata}, stream={stream}")
    try:
        response = tts.text_to_speech(voice=voice,
                                      text=text,
                                      speed=speed,
                                      format=format,
                                      get_metadata=get_metadata,
                                      stream=stream)
        return response
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_tts_speak: failed, reason: {type(exc)}: {exc}")

@app.route("/v1/audio/voices")
def api_v1_audio_voices():
    """OpenAI compatible endpoint, for SillyTavern; does the exact same thing as "/api/tts/list_voices"."""
    return _list_voices()

@app.route("/v1/audio/speech", methods=["POST"])
def api_v1_audio_speech():
    """OpenAI compatible endpoint, for SillyTavern; does the exact same thing as "/api/tts/speak".

    However, this endpoint does not support "get_metadata", because it's not part of the OAI format.
    If you need lipsyncing or captioning, use "/api/tts/speak" instead.

    Input is JSON::

        {"input": "Blah blah blah.",
         "voice": "af_bella",
         "speed": 1.0,
         "response_format": "mp3",
         "stream": false}

    The audio file is returned as the response content. Content-Type is "audio/<format>", e.g. "audio/mp3".
    """
    if not tts.is_available():
        abort(403, "Module 'tts' not running")

    data = request.get_json()

    if "input" not in data or not isinstance(data["input"], str):
        abort(400, 'api_v1_audio_speech: "input" is required')
    text = data["input"]

    voice = data.get("voice", "af_bella")  # TODO: sane default
    speed = float(data.get("speed", 1.0))
    format = data.get("response_format", "mp3")
    stream = data.get("stream", False)  # bool flag
    # Kokoro-FastAPI-like "return_download_link" flag is not supported

    try:
        speed = float(speed)
    except ValueError:
        abort(400, 'api_v1_audio_speech: "speed", if specified, should be a number')

    logger.debug(f"api_v1_audio_speech: {len(text)} characters, voice '{voice}', speed {speed}, "
                 f"format '{format}', stream={stream}")
    try:
        response = tts.text_to_speech(voice=voice,
                                      text=text,
                                      speed=speed,
                                      format=format,
                                      get_metadata=False,
                                      stream=stream)
        return response
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_v1_audio_speech: failed, reason: {type(exc)}: {exc}")

# ----------------------------------------
# module: websearch

def _parse_websearch_request() -> tuple[str, str, int]:
    """Validate the websearch request. Return `(query, engine, max_links)`."""
    data = request.get_json()

    if "query" not in data or not isinstance(data["query"], str):
        abort(400, '"query" is required')
    query = data["query"]
    if not query.strip():
        abort(400, '"query" must not be empty')

    engine = data.get("engine", "duckduckgo")
    max_links = data.get("max_links", 10)

    if engine not in ("duckduckgo", "google"):
        abort(400, '"engine", if provided, must be one of "duckduckgo", "google"')
    if not isinstance(max_links, int) or isinstance(max_links, bool) or max_links < 1:
        abort(400, '"max_links", if provided, must be a positive integer')

    # The query is the user's question in their own words, so its length is logged and it is not.
    # Contrast `api_webfetch`, which does log its URL -- that is the request's identity rather than
    # its content, and a fetch failure cannot be diagnosed without it.
    logger.debug(f"_parse_websearch_request: {len(query)} character query, engine '{engine}', "
                 f"max_links {max_links}")
    return query, engine, max_links

# legacy ST-compatible websearch endpoint
@app.route("/api/websearch", methods=["POST"])
def api_websearch():
    """Perform a web search with the query posted in the request.

    This is the SillyTavern compatible legacy endpoint.
    For new clients, prefer to use "/api/websearch2", which gives
    structured output and has a "max_links" option.

    Input is JSON::

        {"query": "what is the airspeed velocity of an unladen swallow",
         "engine": "duckduckgo"}

    In the input, "engine" is optional. Valid values are "duckduckgo" (default)
    and "google".

    Technically, this endpoint can also accept "max_links" (like in `/api/websearch2`),
    but SillyTavern doesn't send it.

    Output is JSON::

        {"results": preformatted_text,
         "links": [link0, ...]}

    where the "links" field contains a list of all links to the search results.

    Status 503 when the search engine did not answer.
    """
    if not websearch.is_available():
        abort(403, "Module 'websearch' not running")
    query, engine, max_links = _parse_websearch_request()
    try:
        preformatted_text, structured_results = websearch.search(query, engine=engine, max_links=max_links)
    except websearch.EngineUnavailable as exc:
        logger.warning(f"api_websearch: engine '{engine}' did not answer: {exc}")
        abort(503, f"The search engine did not answer: {exc}")
    except Exception as exc:
        traceback.print_exc()
        abort(400, f"api_websearch: failed, reason: {type(exc)}: {exc}")
    output = {"results": preformatted_text,
              "links": [item["link"] for item in structured_results]}
    return jsonify(output)

# for Raven
@app.route("/api/websearch2", methods=["POST"])
def api_websearch2():
    """Perform a web search with the query posted in the request.

    Input is JSON::

        {"query": "what is the airspeed velocity of an unladen swallow",
         "engine": "duckduckgo",
         "max_links": 10}

    In the input, some fields are optional:

      - "engine": valid values are "duckduckgo" (default) and "google".
      - "max_links": default 10.

    The "max_links" field is a hint; the search engine may return more
    results, especially if you set it to a small value (e.g. 3).

    The result is JSON::

        {"results": preformatted_text,
         "data": [{"title": ...,
                   "link": ...,
                   "text": ...}],
                  ...,
         "engineAnswered": true}

    In the output, the title field may be missing; not all search engines return it.

    "engineAnswered" is false when the search engine did not answer — its results page timed out, or
    loaded without results on it — and "results" and "data" are then empty. With it true, empty
    "results" and "data" mean the engine answered and found nothing.

    This format preserves the connection between the text of the result
    and its corresponding link.

    The response is streamed, for two reasons. The client holds it from the start, so it can abandon the
    search by closing the connection, which is also what tells the server to stop; and the server can report
    the search's progress as it goes. So the response opens with a space, which sends the headers at once,
    then carries the progress lines, then the result as `{"result": ...}`. The status has therefore gone out, as 200 OK, before
    the search has run, and a failure of the search itself cannot become one: it arrives in the body, as
    `{"error": "..."}`. A bad request is still refused with a status, being checked first. See
    `serverutil.stream_job`.
    """
    if not websearch.is_available():
        abort(403, "Module 'websearch' not running")
    query, engine, max_links = _parse_websearch_request()

    def job(is_cancelled: Callable[[], bool], report: Callable[[str], None]) -> dict:
        try:
            preformatted_text, structured_results = websearch.search(query, engine=engine, max_links=max_links,
                                                                     is_cancelled=is_cancelled, on_progress=report)
        except websearch.EngineUnavailable as exc:
            logger.warning(f"api_websearch2: engine '{engine}' did not answer: {exc}")
            return {"results": "", "data": [], "engineAnswered": False}
        return {"results": preformatted_text,
                "data": structured_results,
                "engineAnswered": True}
    return serverutil.stream_job(job)

# ----------------------------------------
# module: webfetch

@app.route("/api/webfetch", methods=["POST"])
def api_webfetch():
    """Retrieve a web page's main content as clean text/markdown.

    Input is JSON::

        {"url": "https://example.com/article",
         "format": "markdown"}

    In the input:
      - "url" is required.
      - "format" is optional: "markdown" (default), "text", or "raw" (the response body as sent; see
        `raven.server.modules.webfetch.fetch`).

    The result is JSON::

        {"content": "...",        # extracted text/markdown, or a canonical user-facing message for a refusal/limit
         "url": "...",            # the effective URL after rewriting (e.g. arXiv abstract -> HTML form)
         "fetched": true,         # true if "content" is the page's own content; false for a refusal/limit
         "spaSuspected": false,   # true if neither fetch tier could extract usable content
         "title": "..."}          # the page title on a successful fetch; null for a refusal or a titleless page

    Network-level safety (refusing private-network addresses and non-HTTP(S) schemes) is
    enforced here, server-side. The domain allowlist is enforced client-side, before the call.

    The response is streamed, for two reasons. The client holds it from the start, so it can abandon the
    fetch by closing the connection, which is also what tells the server to stop; and the server can report
    the fetch's progress as it goes. So the response opens with a space, which sends the headers at once,
    then carries the progress lines, then the result as `{"result": ...}`. The status has therefore gone out, as 200 OK, before
    the fetch has run, and a failure of the fetch itself cannot become one: it arrives in the body, as
    `{"error": "..."}`. A bad request is still refused with a status, being checked first. See
    `serverutil.stream_job`.
    """
    if not webfetch.is_available():
        abort(403, "Module 'webfetch' not running")
    data = request.get_json()
    if "url" not in data or not isinstance(data["url"], str):
        abort(400, '"url" is required')
    url = data["url"]
    output_format = data.get("format", "markdown")
    if output_format not in ("markdown", "text", "raw"):
        abort(400, '"format", if provided, must be one of "markdown", "text", "raw"')
    # The URL is logged in full, which is the deliberate exception to logging shape only: it is the
    # request's identity rather than its content, it is already visible to DNS and to the site being
    # fetched, and a failure here cannot be diagnosed without knowing what was asked for. The page that
    # comes back is content and is not logged.
    logger.debug(f"api_webfetch: '{url}' as {output_format}")
    return serverutil.stream_job(lambda is_cancelled, report: webfetch.fetch(url, output_format=output_format,
                                                                             is_cancelled=is_cancelled,
                                                                             on_progress=report))


# --------------------------------------------------------------------------------
# Main program

# NOTE SillyTavern-Extras users: settings for module enable/disable and which compute device to use for each module have been moved to `raven/server/config.py`.

# `args` was parsed at module top, before heavy imports — see top of file.

# Switchable config module, so the user can load different configs e.g. when running with an eGPU vs. just a laptop's internal GPU.
#
# Note the security implications: essentially, this is executing user-provided arbitrary code at server startup.
#   - If the OS user account running the server can run Python (which it needs to, to start the server), it can run arbitrary Python code anyway.
#   - This is done only once per session, at server startup. By design, there is no way to inject code into a running server.
#     - If you want to switch configs, you need to restart the server.
#   - The main risk comes from an attacker replacing the config file with something else; but that can happen with a hardcoded config path, too.
#   - The server is meant to run in a trusted environment only.
config_module_name = args.config
try:
    server_config = importlib.import_module(config_module_name)
    print(f"{Fore.GREEN}{Style.BRIGHT}Server config loaded from '{args.config}'.{Style.RESET_ALL}")
except ModuleNotFoundError:
    print(f"{Fore.RED}{Style.BRIGHT}Server config '{args.config}' (Python module) not found.{Style.RESET_ALL}")
    raise
if not hasattr(server_config, "enabled_modules"):  # very basic sanity check while at it
    print(f"{Fore.RED}{Style.BRIGHT}Server config '{args.config}' (Python module) does not seem to be a Raven server config module.{Style.RESET_ALL}")
    raise AttributeError(f"Server config '{args.config}' has no `enabled_modules`")

# Devices, only when an enabled module runs a model: `deviceinfo` imports torch.
uses_devices = any("device_string" in record for record in server_config.enabled_modules.values())
if uses_devices:
    from ..common import deviceinfo
    deviceinfo.validate(server_config.enabled_modules)  # modifies in-place if CPU fallback needed
    deviceinfo.cuda_sanity_check()  # surfaces broken NVRTC up-front instead of letting it explode mid-request


class _DisabledModule:
    """Stands in for a server module the config leaves out. Every route asks `is_available()` first, which says no."""
    def __init__(self, name: str) -> None:
        self.name = name

    def is_available(self) -> bool:
        return False


def _server_module(name: str):
    """The server module `name` if the config enables it, imported now; else a `_DisabledModule`."""
    if name in server_config.enabled_modules:
        return importlib.import_module(f".modules.{name}", __package__)
    return _DisabledModule(name)


avatar = _server_module("avatar")
classify = _server_module("classify")
embeddings = _server_module("embeddings")
imagefx = _server_module("imagefx")
natlang = _server_module("natlang")
sanitize = _server_module("sanitize")
stt = _server_module("stt")
translate = _server_module("translate")
tts = _server_module("tts")
websearch = _server_module("websearch")
webfetch = _server_module("webfetch")

port = args.port if args.port else server_config.default_port
host = "0.0.0.0" if args.listen else "localhost"

# Read an API key from an already existing file. If that file doesn't exist, create it.
if args.secure:
    server_userdata_dir = pathlib.Path(server_config.server_userdata_dir).expanduser().resolve()

    try:
        with open(server_config.server_api_key_file, "r", encoding="utf-8") as txt:
            api_key = txt.read().replace('\n', '')
    except Exception:
        api_key = secrets.token_hex(5)
        with open(server_config.server_api_key_file, "w", encoding="utf-8") as txt:
            txt.write(api_key)

    print(f"{Fore.YELLOW}{Style.BRIGHT}Your API key is {api_key}{Style.RESET_ALL}")
else:
    print(f"{Fore.YELLOW}{Style.BRIGHT}No API key, accepting all requests.{Style.RESET_ALL} (use --secure to require an API key)")

# Configure Flask
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
max_content_length = args.max_content_length if args.max_content_length else None
if max_content_length is not None:
    print("Setting MAX_CONTENT_LENGTH to", max_content_length, "Mb")
    app.config["MAX_CONTENT_LENGTH"] = int(max_content_length) * 1024 * 1024

# ----------------------------------------
# Initialize enabled modules

# TODO: Maybe clean up the API: pass `config_module_name` to all modules, and let each `init_module` get whatever it needs from there. For implementation, see the modules that already do this.
def init_server_modules():  # keep global namespace clean
    # Which models fit on which card is a per-machine question, so measure it here rather than
    # estimate it elsewhere. Loading only; see `VRAMLedger` for what that does and does not count.
    # Without a module that runs a model there is nothing to measure, and no `deviceinfo`.
    maybe_vram_ledger = deviceinfo.VRAMLedger() if uses_devices else None

    def get_maybe_shared_spacy_device_string(module_name):
        # Seems slightly faster to run sentence-splitting on the CPU, at least for short-ish (chat message) inputs.
        # But if "natlang" is already serving a copy of spaCy, re-use that to save memory.
        if (natlang_record := server_config.enabled_modules.get("natlang", None)) is not None:
            spacy_device_string = natlang_record["device_string"]
            print(f"Initializing {Fore.GREEN}{Style.BRIGHT}{module_name}{Style.RESET_ALL}: reusing {Fore.GREEN}{Style.BRIGHT}natlang{Style.RESET_ALL}'s already loaded spaCy on device '{Fore.GREEN}{Style.BRIGHT}{spacy_device_string}{Style.RESET_ALL}'")
        else:
            print(f"Initializing {Fore.GREEN}{Style.BRIGHT}{module_name}{Style.RESET_ALL}: natlang not enabled, loading spaCy on device '{Fore.GREEN}{Style.BRIGHT}cpu{Style.RESET_ALL}'")
            spacy_device_string = "cpu"
        return spacy_device_string

    if (record := server_config.enabled_modules.get("avatar", None)) is not None:
        device_string, dtype = record["device_string"], record["dtype"]
        # One of 'standard_float', 'separable_float', 'standard_half', 'separable_half'.
        # FP16 boosts the rendering performance by ~1.5x, but is only supported on GPU.
        import torch  # noqa: PLC0415 -- only the avatar's dtype needs it here
        tha3_model_variant = "separable_half" if dtype is torch.float16 else "separable_float"
        with maybe_vram_ledger.measure("avatar", device_string):
            avatar.init_module(config_module_name, device_string, tha3_model_variant)

    if (record := server_config.enabled_modules.get("classify", None)) is not None:
        device_string, dtype = record["device_string"], record["dtype"]
        with maybe_vram_ledger.measure("classify", device_string):
            classify.init_module(server_config.classification_model, device_string, dtype)

    if (record := server_config.enabled_modules.get("embeddings", None)) is not None:
        device_string, dtype = record["device_string"], record["dtype"]
        with maybe_vram_ledger.measure("embeddings", device_string):
            embeddings.init_module(config_module_name, device_string, dtype)

    if (record := server_config.enabled_modules.get("imagefx", None)) is not None:
        device_string, dtype = record["device_string"], record["dtype"]
        with maybe_vram_ledger.measure("imagefx", device_string):
            imagefx.init_module(device_string, dtype)

    if (record := server_config.enabled_modules.get("natlang", None)) is not None:
        device_string = record["device_string"]  # no configurable dtype
        with maybe_vram_ledger.measure("natlang", device_string):
            natlang.init_module(server_config.spacy_model,
                                device_string)

    if (record := server_config.enabled_modules.get("sanitize", None)) is not None:
        device_string = record["device_string"]  # no configurable dtype
        with maybe_vram_ledger.measure("sanitize", device_string):
            sanitize.init_module(server_config.dehyphenation_model, device_string)

    if (record := server_config.enabled_modules.get("stt", None)) is not None:
        device_string, dtype = record["device_string"], record["dtype"]
        with maybe_vram_ledger.measure("stt", device_string):
            stt.init_module(config_module_name, device_string, dtype)

    if (record := server_config.enabled_modules.get("translate", None)) is not None:
        device_string, dtype = record["device_string"], record["dtype"]
        spacy_device_string = get_maybe_shared_spacy_device_string("translate")
        with maybe_vram_ledger.measure("translate", device_string):
            translate.init_module(config_module_name,
                                  device_string,
                                  server_config.spacy_model,
                                  spacy_device_string,
                                  dtype)

    if (record := server_config.enabled_modules.get("tts", None)) is not None:
        device_string = record["device_string"]  # no configurable dtype
        with maybe_vram_ledger.measure("tts", device_string):
            tts.init_module(config_module_name, device_string)

    if (record := server_config.enabled_modules.get("websearch", None)) is not None:  # no device/dtype settings; if a record exists (regardless of whether blank), this module is enabled.
        websearch.init_module(config_module_name)
    if (record := server_config.enabled_modules.get("webfetch", None)) is not None:  # no device/dtype settings; if a record exists (regardless of whether blank), this module is enabled.
        webfetch.init_module(config_module_name)

    if maybe_vram_ledger is None:
        if args.vram_report is not None:
            print(f"{Fore.YELLOW}{Style.BRIGHT}No enabled module runs a model, so there is no VRAM report to write.{Style.RESET_ALL}")
        return
    vram_ledger = maybe_vram_ledger
    print(vram_ledger.format_report())
    if args.vram_report is not None:
        report_path = pathlib.Path(args.vram_report).expanduser().resolve()
        report_path.write_text(json.dumps({"modules": vram_ledger.entries(),
                                           "totals": vram_ledger.totals()},
                                          indent=2) + "\n",
                               encoding="utf-8")
        print(f"{Fore.GREEN}{Style.BRIGHT}Wrote VRAM report to {report_path}{Style.RESET_ALL}")
init_server_modules()

# ----------------------------------------
# Start serving

# Last, so a session opens onto loaded models rather than onto a half-initialized process. This is the
# app the REPL is most obviously for: it runs unattended for hours with several GB of model state that
# nothing else can be asked about, and restarting it to investigate costs a full model reload.
replserver.maybe_start(args.repl, globals(), f"Raven-server {__version__}")

print(f"{Fore.GREEN}{Style.BRIGHT}Starting server{Style.RESET_ALL}")
where = "all IPv4 addresses" if args.listen else "localhost"
print(f"{Fore.GREEN}{Style.BRIGHT}Listening for connections from {where}{Style.RESET_ALL}")

# A `SIGTERM` (what a service manager stops a process with) exits the way Ctrl+C does, by unwinding out of
# `serve`, so that the `atexit` handlers run: they quit the headless browsers of `websearch` and `webfetch`,
# which a terminated process otherwise leaves running, and shut the avatar down. After every module has
# initialized, since anything initializing SDL would replace the handler.
#
# Both say so the moment the signal arrives: the shutdown takes a few seconds, and without a word the
# terminal looks as if it had not heard. Once only, so that a second Ctrl+C cuts the shutdown short quietly.
_exit_announced = False

def _announce_exit() -> None:
    global _exit_announced
    if not _exit_announced:
        _exit_announced = True
        print(f"{Fore.YELLOW}{Style.BRIGHT}Raven-server exiting…{Style.RESET_ALL}", flush=True)

def _exit_on_quit_signal() -> None:
    _announce_exit()
    raise SystemExit(0)

def _exit_on_interrupt() -> None:
    _announce_exit()
    raise KeyboardInterrupt

quitsignal.install(_exit_on_quit_signal)
quitsignal.install(_exit_on_interrupt, signals=(signal.SIGINT,))

# With a request lookahead, a connection stays readable while its request is being served, which is what
# lets `waitress.client_disconnected` see a client that has gone (`serverutil.stream_job` asks it). At
# waitress's default of 0 it never does, measured in `investigations/abort-inflight-request/`.
serve(app, host=host, port=port, channel_request_lookahead=1)

def main():  # TODO: we don't really need this; it's just for console_scripts so that we can provide a command-line entrypoint.
    pass
