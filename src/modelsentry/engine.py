"""Compatibility alias: this module moved to `modelsentry.static.engine`. Import it from there."""
import sys

from .static import engine as _module

sys.modules[__name__] = _module
