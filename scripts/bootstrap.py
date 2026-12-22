"""One-time setup: create .venv with the Python packages, then check the outside apps.

  python scripts/bootstrap.py                 create/refresh .venv and report what is missing
  python scripts/bootstrap.py --install-apps  also install missing apps (Windows: winget; macOS: brew)

Outside apps (all free):
  aria2             required - every download (ADS-B days, terrain and map tiles, clips) goes through aria2c
  ffmpeg            required - decodes video and compressed audio
  QGIS              map of flight tracks and candidate locations (viz/qgis_load.py)
  Google Earth Pro  3D, time-animated view of the matched flights (google_earth_live.kml)
  Audacity          interactive spectrogram (Spectrogram view, 0-600 Hz, large window)
  VS Code + "Audio Preview" extension (sukumo28.wav-preview) - optional waveform/spectrogram in the editor
"""
import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys
import venv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.path.join(REPO, ".venv")
WINDOWS = platform.system() == "Windows"
MAC = platform.system() == "Darwin"

APPS = {
    # name: (how to detect, winget id, brew cask/formula, Linux hint)
    "aria2": (lambda: shutil.which("aria2c"), "aria2.aria2", "aria2", "sudo apt install aria2"),
    "ffmpeg": (lambda: shutil.which("ffmpeg"), "Gyan.FFmpeg", "ffmpeg", "sudo apt install ffmpeg"),
    "QGIS": (lambda: find_qgis(), "OSGeo.QGIS_LTR", "--cask qgis", "see https://qgis.org/download/"),
    "Google Earth Pro": (lambda: find_google_earth(), "Google.EarthPro", "--cask google-earth-pro",
                         "see https://www.google.com/earth/about/versions/"),
    "Audacity": (lambda: find_first([r"C:\Program Files\Audacity\Audacity.exe", "/Applications/Audacity.app"])
                 or shutil.which("audacity"), "Audacity.Audacity", "--cask audacity", "sudo apt install audacity"),
}


def find_first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[-1]
    return None


def find_qgis():
    return find_first([r"C:\Program Files\QGIS*\bin\qgis-ltr-bin.exe", r"C:\Program Files\QGIS*\bin\qgis-bin.exe",
                       r"C:\OSGeo4W\bin\qgis-ltr-bin.exe", r"C:\OSGeo4W\bin\qgis-bin.exe",
                       "/Applications/QGIS*.app/Contents/MacOS/QGIS"]) or shutil.which("qgis")


def find_google_earth():
    return find_first([r"C:\Program Files\Google\Google Earth Pro\client\googleearth.exe",
                       "/Applications/Google Earth Pro.app"]) or shutil.which("google-earth-pro")


def venv_python():
    return os.path.join(VENV, "Scripts" if WINDOWS else "bin", "python.exe" if WINDOWS else "python")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install-apps", action="store_true")
    a = ap.parse_args()

    if sys.version_info < (3, 11):
        sys.exit(f"Python 3.11+ needed, this is {platform.python_version()}")
    if not os.path.exists(venv_python()):
        print(f"creating {VENV}")
        venv.create(VENV, with_pip=True)
    subprocess.run([venv_python(), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([venv_python(), "-m", "pip", "install", "-r", os.path.join(REPO, "requirements.txt")], check=True)
    print("\nPython packages installed in .venv")

    missing = []
    print("\nOutside apps:")
    for name, (detect, winget_id, brew, linux) in APPS.items():
        where = detect()
        print(f"  {'OK     ' if where else 'MISSING'} {name}{'  (' + str(where) + ')' if where else ''}")
        if not where:
            missing.append((name, winget_id, brew, linux))
    for name, winget_id, brew, linux in missing:
        if WINDOWS:
            cmd = ["winget", "install", "--id", winget_id, "-e"]
        elif MAC:
            cmd = ["brew", "install", *brew.split()]
        else:
            print(f"  install {name}: {linux}")
            continue
        if a.install_apps:
            print(f"  installing {name}: {' '.join(cmd)}")
            subprocess.run(cmd)
        else:
            print(f"  to install {name}: {' '.join(cmd)}")
    act = os.path.join(".venv", "Scripts", "Activate.ps1") if WINDOWS else "source .venv/bin/activate"
    print(f"\nNext: activate the environment ({act}), then: python scripts/fetch_data.py all oyster_bay")


if __name__ == "__main__":
    main()
