"""Engine A: static analysis of model files and repositories.

Nothing in this package loads, deserialises, renders or executes the content it inspects. It must
never import the behavioural engine (`modelsentry.behavior`), model runtimes or deserialisers; the
test suite enforces both rules (tests/test_boundaries.py).
"""

ENGINE = "static"
