"""Core package for the SpaceQA Artemis A/B experimentation suite."""

from importlib.metadata import PackageNotFoundError, version


try:
    __version__ = version("spaceqa-artemis-abx")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = ["__version__"]
