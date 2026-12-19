"""Compatibility alias: this module moved to `provensor.static.templates`. Import it from there."""
import sys

from .static import templates as _module

sys.modules[__name__] = _module
