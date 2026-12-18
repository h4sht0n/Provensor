"""Compatibility alias: this module moved to `modelsentry.static.fmt_gguf`. Import it from there."""
import sys

from .static import fmt_gguf as _module

sys.modules[__name__] = _module
