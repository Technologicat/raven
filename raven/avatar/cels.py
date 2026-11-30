"""The avatar's add-on cels: which ones exist, and finding a character's on disk.

Shared by the avatar service (`raven.server.modules.avatar`), the pose editor, and the client
(`raven.client.api`, which uploads a character's cels with it). The standard library only, so that a client
can find the files without loading the renderer.
"""

__all__ = ["supported_cels",
           "scan_addon_cels"]

import logging
import os

logger = logging.getLogger(__name__)

# Cel blending. List of cels understood by the character loaders (in `raven.avatar.pose_editor.app` and `raven.server.modules.avatar`).
#
# There are two kinds of cels:
#
# - Semi-realistic effects (blush, sweat) that go on the character itself. These can be set up in the pose editor as part of an emotion. Applied before posing.
#   - Only the cels listed below are supported.
#   - The cels must be supplied separately for each character.
#
# - animefx: Anime-style emotional reaction effects that hover *around* the character. Applied after posing, before upscaling and postprocessing.
#   - Any cel whose name begins with "fx_" is considered supported for animefx. Which cels actually get used depends on animator configuration (see `raven.server.config`).
#   - Both character-specific animefx cels and generic animefx cels are supported. Whenever a character-specific cel exists, it takes priority.
#
# All cels are optional. Any missing cel is automatically ignored.
#
# However, cels come in groups. Below, the cels listed on the same line are a group.
# If you provide one cel from a group, it is recommended to provide all cels from that group,
# or animations may not work as intended.
#
# File naming convention is:
#
#   mycharacter.png               base image of the character
#   mycharacter_blush1.png        "blush1" cel (always character-specific)
#   mycharacter_fx_exclaim1.png   "fx_exclaim1" animefx cel (character-specific, takes priority if exists)
#   fx_exclaim1.png               "fx_exclaim1" animefx cel (generic fallback, usually fine)
#
# The supported semi-realistic effect cels are a hardcoded list for two reasons:
#  - Having a fixed set of cels makes emotion template JSON files compatible between different characters.
#  - If a particular character does not provide some of the cels, simply skipping those blend keys
#    degrades the look gracefully (instead of completely breaking how the character looks,
#    e.g. if their hair or clothing was a custom cel).
#
# This list also defines the canonical render order for the semi-realistic effect cels (bottommost first).
supported_cels = [
    "blush1", "blush2", "blush3",  # cheeks, ears, full face.
    "shadow1",  # darkened upper half of face representing shock; can be used e.g. for an anime-style fear or disgust expression.
    "sweat1", "sweat2", "sweat3",  # sweatdrops
    "tears1", "tears2", "tears3",  # outer eye corners, inner eye corners, whole lower edge of eye.
    "data1", "data2", "data3", "data4",   # scifi "data eyes"; optional, up to 4 cels. Controlled only programmatically, via `raven.client.api.avatar_start_data_eyes` / `avatar_stop_data_eyes`.
    "waver1", "waver2",  # "intense emotion" eye-wavering effect. In `raven.avatar.pose_editor.app`, the "waver1" slider controls the strength.
]


def scan_addon_cels(image_file_name: str) -> dict[str, str]:
    """Given `image_file_name`, scan for its associated add-on cels on disk.

    The cels should have the same basename, followed by an underscore and then the cel name.
    E.g. a character "example.png" may have a cel "example_blush1.png".

    For animefx cels, character-specific cels ("example_fx_notice1.png") have priority, but if not present,
    generic fallback cels ("fx_notice1.png") are automatically tried.

    Returns a dict `{celname0: absolute_filename0, ...}`.

    The result may be empty if there no add-on cels were found for `image_file_name`.
    """
    logger.info(f"scan_addon_cels: Scanning cels for '{image_file_name}'.")
    basename = os.path.basename(image_file_name)  # e.g. "/foo/bar/example.png" -> "example.png"
    stem, ext = os.path.splitext(basename)  # -> "example", ".png"
    cels_filenames = {}
    for root, dirs, files in os.walk(os.path.dirname(image_file_name), topdown=True):
        dirs.clear()  # don't recurse

        # Character-specific cels (first priority)
        for filename in sorted(files):
            if filename.endswith(ext):
                if filename.startswith(f"{stem}_"):
                    base, _ = os.path.splitext(filename)  # "example_blush.png" -> "example_blush"
                    _, celname = base.split("_", maxsplit=1)  # # "example_blush" -> "blush"
                    if celname in supported_cels or celname.startswith("fx_"):
                        logger.info(f"scan_addon_cels: Loading character-specific cel '{filename}' for '{image_file_name}'")
                        cels_filenames[celname] = os.path.join(root, filename)
                    elif celname.endswith("icon"):  # chat icon; accept but ignore
                        logger.info(f"scan_addon_cels: Ignoring chat icon '{filename}' for '{image_file_name}'. (This is normal; it's for the LLM frontend, not for Raven-avatar.)")
                    else:
                        logger.warning(f"scan_addon_cels: Ignoring unknown extra cel '{celname}' for '{image_file_name}'. Known cels are: {supported_cels} (plus any fx_* cels)")

        # Generic animefx cels (fallback)
        for filename in sorted(files):
            if filename.startswith("fx_") and filename.endswith(ext):  # fallback to generic cels for animefx only
                celname, _ = os.path.splitext(filename)  # "fx_notice1.png" -> "fx_notice1", ".png"
                if celname not in cels_filenames:  # fallback only if no character-specific cel
                    logger.info(f"scan_addon_cels: Loading generic animefx cel '{filename}' for '{image_file_name}'")
                    cels_filenames[celname] = os.path.join(root, filename)

    # Sort the results.
    def index_in_supported_cels(item):
        celname, filename = item
        try:
            return supported_cels.index(celname), celname
        except ValueError:  # animefx cels are not listed in `supported_cels`, since which ones are used depends on the server config.
            return float("+inf"), celname  # sort animefx cels to the end, but alphabetically
    cels_filenames = dict(sorted(cels_filenames.items(), key=index_in_supported_cels))

    if cels_filenames:
        plural_s = "s" if len(cels_filenames) != 1 else ""
        logger.info(f"scan_addon_cels: Found {len(cels_filenames)} add-on-cel{plural_s} for '{image_file_name}': {list(cels_filenames.keys())}.")
    else:
        logger.info(f"scan_addon_cels: No add-on cels found for '{image_file_name}'.")

    return cels_filenames
