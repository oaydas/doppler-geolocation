"""Step 1: keep every aircraft position over the continental US from the day's world archive.

The archive is adsb.lol's globe_history release for the date (about 4 GB in two or more tar parts). If it is not in
$WALK_DATA/adsb/<tag>/ yet, it is downloaded first (and resumed if a part is incomplete). Once the US positions are
cached, neither the download nor the archive is needed again.

v3.3 PR-E1: the download and the extract are timed apart (the download is network-bound, once per date, and outside
mode A's time budget; the extract is inside). Both are printed, and appended to run.sh's timing file when run.sh set
RUN_TIMING and RUN_ID (status "part": run.sh's own row for the step holds the whole step).
"""
import os
import time

from common import CONUS, DATE

from flyloc import adsb


def timing_rows(rows, environ=None):
    """Append (step, seconds) rows to run.sh's timing file ($RUN_TIMING, run id $RUN_ID) as status "part"; nothing
    when run.sh did not set them (step 1 run by hand)."""
    env = os.environ if environ is None else environ
    path, run_id = env.get("RUN_TIMING"), env.get("RUN_ID")
    if not path or not run_id:
        return
    with open(path, "a") as f:
        for step, s in rows:
            f.write(f"{run_id}\t{step}\t{s:.0f}\tpart\n")


def main():
    t0 = time.time()
    if not adsb.cache_path(DATE, CONUS).exists():
        try:
            print(f"archive for {DATE}: {adsb.fetch(DATE)}")
        except OSError as e:
            try:
                adsb.parts(DATE)                 # complete parts only (an aria2c .part is not one)
            except FileNotFoundError:
                raise e from None
            print(f"could not check the archive online ({e}); using the parts on disk")
    t1 = time.time()
    print(f"cached US positions in {adsb.extract(DATE, CONUS)} ({time.time() - t0:.0f} s)")
    t2 = time.time()
    print(f"time: download {t1 - t0:.0f} s (outside mode A's budget), extract {t2 - t1:.0f} s")
    timing_rows([("extract.download", t1 - t0), ("extract.extract", t2 - t1)])


if __name__ == "__main__":   # flyloc's extract uses a process pool: spawn (Windows, macOS) re-imports this file
    main()
