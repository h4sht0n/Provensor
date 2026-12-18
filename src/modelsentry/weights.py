"""Compatibility alias: this module moved to `modelsentry.static.weights`. Import it from there."""
import sys

from .static import weights as _module

sys.modules[__name__] = _module
