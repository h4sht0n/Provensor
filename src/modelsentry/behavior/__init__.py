"""Engine B: behavioural testing of models inside disposable, isolated virtual machines.

Separate from the static engine by design: it never imports `modelsentry.static`, and the static
engine never imports it (tests/test_boundaries.py). It receives an artifact by content hash and a
test plan, and reports findings in the shared schema (`modelsentry.schema`). Under construction.
"""

ENGINE = "behavioral"
