"""flyover-locate: geolocate an audio recording from propeller-aircraft Doppler curves + ADS-B tracks."""
import os
from pathlib import Path

__version__ = "0.1.0"


def data_root() -> Path:
    """Where downloads and caches live (big files stay out of the repo)."""
    root = os.environ.get("FLYLOC_DATA") or os.path.join(
        os.environ.get("LOCALAPPDATA", str(Path.home())), "flyover-locate")
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p
