"""Compatibility alias: this module moved to `modelsentry.static.fmt_pickle`. Import it from there."""
import sys

from .static import fmt_pickle as _module

sys.modules[__name__] = _module
