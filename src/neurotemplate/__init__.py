"""NeuroTemplate: system identification and control from a plant's time-series record."""
import os

# Start OpenMP with one thread when imported before Torch. Setting Torch's
# thread count at training time alone can leave OpenMP workers spinning.
os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.2.0"
