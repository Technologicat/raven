"""Utilities for the Python bindings of Raven's web API."""

__all__ = ["api_config",  # configuration namespace
           "initialize_api",
           "require",
           "ServerRefused", "JobFailed",
           "yell_on_error",
           "network_retry", "get", "post",
           "post_streamed_job"]

import logging
logger = logging.getLogger(__name__)

import atexit
import concurrent.futures
import json
import os
import pathlib
import requests
import threading
import traceback
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional, Union

from bs4 import BeautifulSoup  # for error message prettification (strip HTML from server's error response)

from unpythonic import dyn, equip_with_traceback
from unpythonic.env import env as envcls

from ..common import bgtask
from ..common import netutil

if TYPE_CHECKING:
    from .config import Retry, Timeout

api_initialized = False
api_config = envcls(raven_default_headers={})
def initialize_api(*, raven_server_url: str,
                   raven_api_key_file: Optional[Union[pathlib.Path, str]],
                   maybe_network_retry: "Retry | None",
                   executor: Optional[concurrent.futures.Executor] = None,
                   _stacklevel: int = 2):
    """Set up URLs and API keys, and create the client-side background task manager.

    Call this before calling any of the API functions in `raven.client.web`. The rest of `raven.client.api`
    wants `raven.client.api.initialize`, which calls this and also validates the local-mode device settings;
    this alone does not, which is what keeps torch out of a process that only uses `raven.client.web`.

    Suggested values for the `raven_*` arguments are provided in `raven.client.config`.

    `executor`: `concurrent.futures.ThreadPoolExecutor` or something duck-compatible with it.
                Used for client-side background tasks (e.g. backgrounding TTS playback calls
                so they don't block the caller).

                If not provided, an executor is instantiated automatically.

    `maybe_network_retry`: how a request that could not reach Raven-server is tried again, as
                           `raven.client.config.network_retry_interactive` or `network_retry_batch` gives
                           it — the first for an app where a person waits on each answer, the second for a
                           batch run — or `None` not to try again at all.

    Note that audio playback and capture are local resources and live outside this init path.
    Apps that need audio should also call `raven.common.audio.initialize(...)`.
    """
    global api_initialized

    # HACK: Here it is very useful to know where the call came from, to debug mysterious extra initializations (since only the settings sent the first time will take).
    dummy_exc = Exception()
    dummy_exc = equip_with_traceback(dummy_exc, stacklevel=_stacklevel)  # 2 = ignore `equip_with_traceback` itself, and its caller, i.e. us; one more per wrapper, as `raven.client.api.initialize` is
    tb = traceback.extract_tb(dummy_exc.__traceback__)
    top_frame = tb[-1]
    called_from = f"{top_frame[0]}:{top_frame[1]}"  # e.g. "/home/xxx/foo.py:52"
    logger.info(f"initialize_api: called from: {called_from}")

    if api_initialized:  # initialize only once
        logger.info("initialize_api: `raven.client.api` is already initialized. Using existing initialization.")
        return

    logger.info(f"initialize_api: Initializing `raven.client.api` with raven_server_url = '{raven_server_url}', raven_api_key_file = '{str(raven_api_key_file)}', executor = {executor}.")

    if executor is None:
        executor = concurrent.futures.ThreadPoolExecutor()
    task_manager = bgtask.TaskManager(name="raven_client_api",
                                      mode="concurrent",
                                      executor=executor)
    api_config.task_manager = task_manager
    def clear_background_tasks():
        task_manager.clear(wait=False)  # signal background tasks to exit
    atexit.register(clear_background_tasks)

    api_config.raven_server_url = raven_server_url

    if raven_api_key_file is not None and os.path.exists(raven_api_key_file):
        with open(raven_api_key_file, "r", encoding="utf-8") as f:
            maybe_authorization = netutil.maybe_authorization_value(f.read())
        if maybe_authorization is not None:  # the server reads the token of a bearer credential; see `raven.server.app`
            api_config.raven_default_headers["Authorization"] = maybe_authorization

    # Deferred import of `raven.client.config`: importing it at module top-level would cycle via `raven.server.config`.
    from . import config as client_config  # noqa: PLC0415 -- intentional deferred import

    # Network timeouts, sourced from config so `raven.client.api`/`tts` read them from the runtime
    # config namespace rather than importing `client_config` (which would risk the import cycle above).
    api_config.network_timeout = client_config.network_timeout
    api_config.network_timeout_streaming = client_config.network_timeout_streaming
    api_config.maybe_network_retry = maybe_network_retry

    api_initialized = True

def require() -> None:
    """Raise `RuntimeError` if `raven.client.api` has not been initialized yet.

    Intended as a one-liner guard at the top of every API function. Pair with
    `raven.common.audio.player.require` / `raven.common.audio.recorder.require`
    for a consistent fail-fast shape across Raven's client layer.
    """
    if not api_initialized:
        raise RuntimeError("raven.client.util.require: `raven.client.api` has not been initialized. Call `raven.client.api.initialize(...)` first.")

def _strip_html(html: str) -> str:
    try:
        soup = BeautifulSoup(html, features='html.parser')
        return soup.get_text()
    except Exception:
        return html  # used for cleaning error messages; important to see the original text if HTML stripping fails

class ServerRefused(RuntimeError):
    """Raven-server refused a request: it answered with a status other than 200 OK.

    For example, the module is not running, the API key is missing, or the request was malformed.
    """

class JobFailed(RuntimeError):
    """A streamed job started on Raven-server, and failed there. See `post_streamed_job`."""

def yell_on_error(response: requests.Response) -> None:
    """Raise `ServerRefused` if `response` is not 200 OK, logging the server's error message."""
    if response.status_code != 200:
        logger.error(f"Raven-server returned error: {response.status_code} {response.reason}. Content of error response follows.")
        logger.error(_strip_html(response.text))
        raise ServerRefused(f"While calling Raven-server: HTTP {response.status_code} {response.reason}")

# The dynamic variable `network_retry` binds; unbound, the process's policy from `initialize_api` applies.
_NETWORK_RETRY = "raven_client_network_retry"


def network_retry(maybe_retry: "Retry | None"):
    """A context manager: within it, in this thread, requests to Raven-server follow `maybe_retry` while they cannot
    connect, whatever the process's policy from `initialize_api` is.

    `maybe_retry`: a `raven.client.config.Retry`, or `None` for no retries.

    For a piece of work whose waiting differs from its app's: an import run inside a GUI app is batch work, and can
    ride out a network drop that a person waiting on each answer should be told about at once. A thread started
    inside the block does not inherit it (`unpythonic.dyn`), so a background task binds it in its own body.
    """
    return dyn.let(**{_NETWORK_RETRY: maybe_retry})


def get(url: str, **kwargs) -> requests.Response:
    """`requests.get` to Raven-server, tried again while it cannot connect, as `network_retry` or else
    `initialize_api`'s `maybe_network_retry` says."""
    return _send(lambda: requests.get(url, **kwargs), what=f"GET {url}")


def post(url: str, **kwargs) -> requests.Response:
    """`requests.post` to Raven-server, tried again while it cannot connect, as `network_retry` or else
    `initialize_api`'s `maybe_network_retry` says.

    With `stream=True`, only the request that opens the stream is retried; a stream that breaks partway fails.
    """
    return _send(lambda: requests.post(url, **kwargs), what=f"POST {url}")


def _send(send: Callable[[], requests.Response], *, what: str) -> requests.Response:
    maybe_retry = dyn.get(_NETWORK_RETRY, api_config.maybe_network_retry)
    if maybe_retry is None:
        return send()
    return netutil.send_with_retry(send, attempts=maybe_retry.attempts, delay=maybe_retry.delay,
                                   factor=maybe_retry.factor, what=what)


def post_streamed_job(url: str,
                      input_data: dict,
                      timeout: "Timeout",
                      maybe_abort: netutil.Abort | None = None,
                      on_progress: Callable[[str], None] | None = None) -> dict:
    """POST `input_data` to a Raven-server endpoint that answers with a streamed job, and return its result.

    The server side is `raven.server.util.stream_job`: the headers arrive at once, then the job's progress
    lines, then its JSON result.

    `timeout`: a `raven.client.config.Timeout`. Its read timeout bounds the whole job, not only the wait
               between two bytes; past it the call raises `requests.Timeout`. `None` waits as long as it takes.

    `maybe_abort`: A `raven.common.netutil.Abort` handle, if the call should be abandonable from another
                   thread. Firing it closes the connection, which also tells the server to stop the job,
                   and raises `netutil.Aborted` here.

    `on_progress`: Called with each progress line the job reports, such as `"Loading the page…"`, on the
                   thread that made this call.

    Raises `ServerRefused` when the server refuses the request (a bad status), and `JobFailed` when the job
    itself failed (an `"error"` in the body). Both are `RuntimeError`, so a caller to whom they are the same
    event can catch that, and one that must tell them apart can.
    """
    if maybe_abort is not None and maybe_abort.aborted:
        raise netutil.Aborted("post_streamed_job: aborted before the request was sent")
    headers = dict(api_config.raven_default_headers)
    headers["Content-Type"] = "application/json"
    response = post(url, headers=headers, json=input_data, timeout=timeout, stream=True)
    yell_on_error(response)

    # The read timeout is between bytes, and every progress line resets it, so on its own it would no longer
    # bound the job. The deadline closes the response the same way an abort does.
    deadline = netutil.Abort()
    deadline.arm(response)
    maybe_timer = None
    if timeout.read is not None:
        maybe_timer = threading.Timer(timeout.read, deadline.abort)
        maybe_timer.daemon = True
        maybe_timer.start()
    if maybe_abort is not None:
        maybe_abort.arm(response)
    output_data = None
    try:
        for line in response.iter_lines():
            if not line.strip():  # the leading space
                continue
            record = json.loads(line)
            if "progress" in record:
                if on_progress is not None:
                    on_progress(record["progress"])
                continue
            output_data = record
            break
    except requests.RequestException as exc:
        if maybe_abort is not None and maybe_abort.aborted:
            raise netutil.Aborted("post_streamed_job: aborted while waiting for the result") from exc
        if deadline.aborted:
            raise requests.Timeout(f"post_streamed_job: no result within {timeout.read} s") from exc
        raise
    finally:
        if maybe_timer is not None:
            maybe_timer.cancel()
        if maybe_abort is not None:
            maybe_abort.disarm()
        deadline.disarm()
        response.close()
    if output_data is None:  # the stream ended without a result: closed from this side, or the server went away
        if maybe_abort is not None and maybe_abort.aborted:
            raise netutil.Aborted("post_streamed_job: aborted while waiting for the result")
        if deadline.aborted:
            raise requests.Timeout(f"post_streamed_job: no result within {timeout.read} s")
        raise requests.ConnectionError("post_streamed_job: the response ended before the result")
    if "error" in output_data:
        logger.error(f"post_streamed_job: Raven-server reported a failure: {output_data['error']}")
        raise JobFailed(f"While calling Raven-server: {output_data['error']}")
    return output_data["result"]
