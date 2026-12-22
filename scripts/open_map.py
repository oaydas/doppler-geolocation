"""Open exported layers (viz/export_layers.py --out DIR) in QGIS and/or Google Earth Pro.

  python scripts/open_map.py DIR            QGIS with satellite basemap + styled, auto-refreshing layers
  python scripts/open_map.py DIR --earth    Google Earth Pro (live network link to google_earth.kml)
  python scripts/open_map.py DIR --both
  python scripts/open_map.py DIR --web      browser viewer: every aircraft that day, animated, plus the funnel
"""
import argparse
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bootstrap import find_google_earth, find_qgis

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def qgis_python(exe):
    """The Python launcher that ships with QGIS (needed to build the project headlessly)."""
    d = os.path.dirname(exe)
    for name in ("python-qgis-ltr.bat", "python-qgis.bat"):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


def build_project(viz_dir):
    """Write viz_dir/flyover.qgz (layers, styles, starting view) and viz_dir/preview.png."""
    exe = find_qgis()
    if not exe:
        sys.exit("QGIS not found - run: python scripts/bootstrap.py --install-apps")
    py = qgis_python(exe)
    qgz = os.path.join(os.path.abspath(viz_dir), "flyover.qgz")
    png = os.path.join(os.path.abspath(viz_dir), "preview.png")
    if py:
        env = dict(os.environ, FLYOVER_VIZ=os.path.abspath(viz_dir), QT_QPA_PLATFORM="offscreen")
        subprocess.run([py, os.path.join(REPO, "viz", "qgis_load.py"), "--project", qgz, "--png", png],
                       env=env, check=True, shell=platform.system() == "Windows")
    return exe, qgz


def open_qgis(viz_dir):
    exe, qgz = build_project(viz_dir)
    if exe.endswith(".app"):
        exe = os.path.join(exe, "Contents", "MacOS", "QGIS")
    if os.path.exists(qgz):
        subprocess.Popen([exe, qgz])                   # the saved project: layers, styles, starting view
    else:                                              # no QGIS Python found: load the layers at start-up
        env = dict(os.environ, FLYOVER_VIZ=os.path.abspath(viz_dir))
        subprocess.Popen([exe, "--code", os.path.join(REPO, "viz", "qgis_load.py")], env=env)
    print(f"QGIS opening {qgz if os.path.exists(qgz) else viz_dir}")


def open_earth(viz_dir):
    kml = os.path.abspath(os.path.join(viz_dir, "google_earth_live.kml"))
    if not os.path.exists(kml):
        sys.exit(f"{kml} not found - export with --kml")
    exe = find_google_earth()
    if not exe:
        sys.exit("Google Earth Pro not found - run: python scripts/bootstrap.py --install-apps")
    if platform.system() == "Darwin":
        subprocess.Popen(["open", "-a", exe, kml])
    else:
        subprocess.Popen([exe, kml])
    print(f"Google Earth Pro opening {kml}")


def open_web(viz_dir, port=8790):
    """Serve the folder on localhost only and open the browser viewer (index.html, from --web)."""
    import time
    import webbrowser
    if not os.path.exists(os.path.join(viz_dir, "index.html")):
        sys.exit(f"{viz_dir}\\index.html not found - export with --web")
    subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
                      "--directory", os.path.abspath(viz_dir)])
    time.sleep(1.5)
    url = f"http://127.0.0.1:{port}/index.html"
    webbrowser.open(url)
    print(f"web viewer at {url} (the server stops when you close this terminal)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("viz_dir")
    ap.add_argument("--earth", action="store_true", help="Google Earth Pro")
    ap.add_argument("--web", action="store_true", help="browser viewer (3D, time slider, funnel)")
    ap.add_argument("--both", action="store_true", help="QGIS and Google Earth Pro")
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    if a.web:
        open_web(a.viz_dir, a.port)
        return
    if not a.earth or a.both:
        open_qgis(a.viz_dir)
    if a.earth or a.both:
        open_earth(a.viz_dir)


if __name__ == "__main__":
    main()
