"""crema: cinematic animations and figures from COFFEE output."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("coffee-crema")
except PackageNotFoundError:  # running from a source tree
    __version__ = "unknown"
