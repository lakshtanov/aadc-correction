"""Deprecated name: the automatic method selection is auto_select.AutoSelectDriver (it chooses among the δ-correction,
the hybrid δ + event time, smoothing and the bump). Kept so that older scripts keep working."""
from auto_select import AutoSelectDriver, detect_families  # noqa: F401

AutoHybridDriver = AutoSelectDriver
