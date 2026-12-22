"""Download the data this project needs into $FLYOVER_DATA (default ~/flyover-data). Nothing big goes
into the repository.

  python scripts/fetch_data.py clip oyster_bay      test recording (from audio/clips.json), checked by SHA-256,
                                                    plus a 48 kHz mono WAV copy
  python scripts/fetch_data.py adsb 2026-09-08      one UTC day of adsb.lol history (~4 GB, ODbL)
  python scripts/fetch_data.py us 2026-09-08        that day's traces for the continental US (needs `adsb` first)
  python scripts/fetch_data.py types                aircraft type table (tar1090-db, ICAO Doc 8643 codes)
  python scripts/fetch_data.py all oyster_bay       everything for one clip

Layout created:
  $FLYOVER_DATA/audio/<clip>.<ext>, <clip>_48k_mono.wav
  $FLYOVER_DATA/adsb/v<date>-planes-readsb-prod-0/*.tar.aa, *.tar.ab
  $FLYOVER_DATA/adsb_us/<date>/traces/<hex>/trace_full_*.json
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "flyover-locate"))
sys.path.insert(0, os.path.join(REPO, "scripts"))


def data_root():
    root = os.environ.get("FLYOVER_DATA") or os.path.join(os.path.expanduser("~"), "flyover-data")
    os.makedirs(root, exist_ok=True)
    os.environ.setdefault("FLYLOC_DATA", root)     # flyover-locate uses the same folder
    return root


def clips():
    with open(os.path.join(REPO, "audio", "clips.json"), encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_clip(name):
    c = clips()[name]
    out_dir = os.path.join(data_root(), "audio")
    os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(c["file"])[1]
    dst = os.path.join(out_dir, name + ext)
    local = os.path.join(REPO, c["file"])
    if not os.path.exists(dst) and os.path.exists(local):
        shutil.copyfile(local, dst)                      # a private checkout may carry the file
    if not os.path.exists(dst):
        print(f"downloading {c['source']} (format {c.get('youtube_format', 'bestaudio')}) with yt-dlp")
        from flyloc import net
        net.require()                                    # every download goes through aria2c, yt-dlp's too
        subprocess.run([sys.executable, "-m", "yt_dlp", "-f", c.get("youtube_format", "bestaudio"),
                        "--downloader", "aria2c", "--downloader-args", "aria2c:-x 8 -s 8 -k 1M --max-tries=8",
                        "-o", dst, c["source"]], check=True)
    got = sha256(dst)
    if got != c["sha256"]:
        raise SystemExit(f"{dst}: SHA-256 {got} does not match {c['sha256']}. The source may have been "
                         f"re-encoded; results will not be comparable.")
    print(f"{dst}: SHA-256 OK")
    wav = os.path.join(out_dir, f"{name}_48k_mono.wav")
    if not os.path.exists(wav):
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg not found on PATH (see README: Requirements)")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", dst, "-ac", "1", "-ar", "48000", wav],
                       check=True)
    print(f"{wav}: ready")
    return dst, wav


def fetch_adsb(date):
    data_root()
    from flyloc import adsb
    out = adsb.fetch(date)
    print(f"ADS-B archive in {out}")
    return out


def fetch_us(date, workers):
    from extract_traces import CONUS, extract

    from flyloc import adsb
    parts = adsb.parts(date)
    out = os.path.join(data_root(), "adsb_us", date, "traces")
    if os.path.exists(os.path.join(os.path.dirname(out), "DONE")):
        print(f"US traces already extracted: {out}")
        return out
    extract(out, [str(p) for p in parts], CONUS, workers)
    open(os.path.join(os.path.dirname(out), "DONE"), "w").close()
    return out


def fetch_types():
    data_root()
    from flyloc import adsb
    n = len(adsb.type_table())
    print(f"aircraft type table: {n} types")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["clip", "adsb", "us", "types", "all"])
    ap.add_argument("arg", nargs="?", help="clip name (clip/all) or YYYY-MM-DD (adsb/us)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.what == "clip":
        fetch_clip(a.arg or "oyster_bay")
    elif a.what == "adsb":
        fetch_adsb(a.arg)
    elif a.what == "us":
        fetch_us(a.arg, a.workers)
    elif a.what == "types":
        fetch_types()
    else:
        name = a.arg or "oyster_bay"
        date = clips()[name]["date"]
        fetch_clip(name)
        fetch_types()
        fetch_adsb(date)
        fetch_us(date, a.workers)
    print(f"data folder: {data_root()}")


if __name__ == "__main__":
    main()
