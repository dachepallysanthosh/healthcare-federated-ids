"""Local healthcare flow classification research prototype."""

import os

# The in-process simulation has no external telemetry destination.
os.environ["FLWR_TELEMETRY_ENABLED"] = "0"
