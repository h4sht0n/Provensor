"""Compatibility alias: this module moved to `modelsentry.static.textrules`. Import it from there."""
import sys

from .static import textrules as _module

sys.modules[__name__] = _module
