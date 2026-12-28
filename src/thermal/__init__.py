"""Thermal-camera input contracts.

No camera SDK or thermal inference model is selected yet. Keep this package
separate from the frozen RGB driver-monitoring implementation.
"""

from .frame import ThermalFrame, ThermalPreviewFrame, ThermalSource

__all__ = ["ThermalFrame", "ThermalPreviewFrame", "ThermalSource"]
