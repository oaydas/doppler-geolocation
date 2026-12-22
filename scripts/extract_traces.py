"""Copy, unmodified, every trace_full_*.json from an adsb.lol day archive whose trace has any point
inside a lat/lon box (default: the continental US). The output keeps the archive's <hex>/ layout and
can be read by viz/export_layers.py and by most of the evaluated locators.

  python scripts/extract_traces.py OUT_DIR ARCHIVE_PART [ARCHIVE_PART ...] [--box LAT0,LAT1,LON0,LON1] [--workers 6]

ARCHIVE_PARTs are the split tar files (…tar.aa, …tar.ab) in order. Writes DONE (or FAILED) next to OUT_DIR.
About 7 minutes for one US day on 6 cores.
"""
import argparse
import gzip
import io
import json
import os
import tarfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

CONUS = (24.0, 50.0, -125.0, -66.0)
BOX = CONUS


class Concat(io.RawIOBase):
    """Read the split tar parts back to back as one stream."""

    def __init__(self, paths):
        self.paths, self.f = list(paths), None

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.f is None:
                if not self.paths:
                    return 0
                self.f = open(self.paths.pop(0), "rb")  # noqa: SIM115  (one part stays open across reads)
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f = None


def _init(box):
    global BOX
    BOX = box


def check(item):
    name, raw = item
    lat0, lat1, lon0, lon1 = BOX
    try:
        d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    except (EOFError, OSError, ValueError, zlib.error):
        return name, raw, False
    for p in d.get("trace") or []:
        lat, lon = p[1], p[2]
        if lat is not None and lon is not None and lat0 <= lat <= lat1 and lon0 <= lon <= lon1:
            return name, raw, True
    return name, raw, False


def extract(out_dir, parts, box=CONUS, workers=6):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    seen = kept = 0
    tf = tarfile.open(fileobj=io.BufferedReader(Concat(parts), 1 << 22), mode="r|*")  # noqa: SIM115  (streamed below)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(box,)) as ex:
        def flush(batch):
            nonlocal kept
            for name, raw, ok in ex.map(check, batch, chunksize=64):
                if ok:
                    sub = os.path.join(out_dir, os.path.basename(os.path.dirname(name)))
                    os.makedirs(sub, exist_ok=True)
                    with open(os.path.join(sub, os.path.basename(name)), "wb") as f:
                        f.write(raw)
                    kept += 1

        batch = []
        for m in tf:
            if not m.isfile() or "trace_full_" not in m.name:
                continue
            batch.append((m.name, tf.extractfile(m).read()))
            seen += 1
            if len(batch) >= 2000:
                flush(batch)
                batch = []
                print(f"[{time.strftime('%H:%M:%S')}] {seen} traces scanned, {kept} kept, {time.time() - t0:.0f}s",
                      flush=True)
        if batch:
            flush(batch)
    print(f"DONE {seen} traces scanned, {kept} kept, {time.time() - t0:.0f}s", flush=True)
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--box", default=",".join(str(x) for x in CONUS), help="LAT0,LAT1,LON0,LON1")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    marker_dir = os.path.dirname(os.path.abspath(a.out))
    try:
        extract(a.out, a.parts, tuple(float(x) for x in a.box.split(",")), a.workers)
        open(os.path.join(marker_dir, "DONE"), "w").close()
    except Exception as e:
        with open(os.path.join(marker_dir, "FAILED"), "w") as f:
            f.write(repr(e))
        raise


if __name__ == "__main__":
    main()
