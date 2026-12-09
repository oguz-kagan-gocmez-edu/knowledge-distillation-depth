"""Shared test settings.

The tests train tiny models on a few images, where one CPU thread per process is faster than many:
the threads mostly wait on each other. It also lets pytest-xdist run tests side by side
(`make test PYTEST_ARGS="-n auto"`, as CI does) without the processes fighting over the cores. The
scripts the tests start inherit the setting.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
