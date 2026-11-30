"""Web-tools-only alternative config: `websearch` and `webfetch`, and none of the AI models.

For a server whose only job is web search and page fetch, for example behind `raven-mcp` for an LLM frontend.
Neither module loads an AI model, and the server then imports none of the AI libraries (torch, spaCy and the
rest), since it imports only the modules its config enables.

To use this, start the server with:

  raven-server --config raven.server.config_web_only
"""

from .. import configoverrides
from .config import *  # Use the default config as a base.  # noqa: F401, F403

# We override just this.
enabled_modules = {
    "websearch": {},
    "webfetch": {},
}


# Machine-local overrides (`~/.config/raven/overrides.json`); applied last, so they can name anything above.
#
# Two keys reach this module. `raven.server.config`'s were applied before the star-import above and came
# through it; this call then reads `raven.server.config_web_only`, for anything meant to hold only when
# the server is started on this variant.
configoverrides.apply(__name__, globals())
