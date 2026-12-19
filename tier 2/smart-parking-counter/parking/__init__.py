"""Smart Parking Occupancy Counter.

A classical-computer-vision pipeline that counts occupied parking bays from a
fixed overhead/angled camera:

* :mod:`parking.calibration` - JSON polygon bay ROIs (load, save, edit, masks).
* :mod:`parking.detector`    - MOG2 + Canny edge-density hybrid classifier with
  sliding-window majority-vote smoothing.
* :mod:`parking.logger`      - CSV/SQLite time-series logging and chart output.
"""

from parking.calibration import Bay, load_bays, save_bays
from parking.detector import BayReading, DetectorConfig, OccupancyDetector, TemporalSmoother
from parking.logger import OccupancyLogger, plot_occupancy_chart

__all__ = [
    "Bay",
    "BayReading",
    "DetectorConfig",
    "OccupancyDetector",
    "OccupancyLogger",
    "TemporalSmoother",
    "load_bays",
    "plot_occupancy_chart",
    "save_bays",
]

__version__ = "1.0.0"
