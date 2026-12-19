"""Compatibility alias: this module moved to `provensor.static.fmt_other`. Import it from there."""
import sys

from .static import fmt_other as _module

sys.modules[__name__] = _module
