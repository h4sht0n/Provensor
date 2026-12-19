"""Compatibility alias: this module moved to `provensor.static.engine`. Import it from there."""
import sys

from .static import engine as _module

sys.modules[__name__] = _module
