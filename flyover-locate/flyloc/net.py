"""Every file the pipeline downloads goes through aria2 (aria2c): resumable, several connections per large file,
retries, and many small files in one batch. aria2c is a required dependency; there is no other downloader.

    download(url, dst)              one file (written whole: a file that exists is complete)
    download_many([(url, dst), ...]) many small files at once (terrain and map tiles)
    read(url)                        a small file's bytes (a release listing, a JSON record)
    exists(url)                      True / False when the server says the file is there or not; OSError when it
                                     cannot be asked (offline, proxy, DNS, TLS, a server error)
    require()                        the aria2c path, or Aria2Missing (an OSError) with how to install it

aria2c retries a dropped connection and an HTTP 503 itself (--max-tries, --retry-wait); on top of that a failed
download is tried again TRIES times in all, unless the server said the file does not exist (aria2c's exit 3).

Install aria2: Debian/Ubuntu `sudo apt-get install aria2`, macOS `brew install aria2`, Windows
`winget install aria2.aria2`.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

UA = "aircraft-doppler-geolocation (aria2)"
INSTALL = ("aria2c (aria2) is required for every download and was not found on PATH. Install it: "
           "Debian/Ubuntu `sudo apt-get install aria2`, macOS `brew install aria2`, Windows `winget install "
           "aria2.aria2`.")
NOT_FOUND = 3                  # aria2c's exit status for "the server has no such file" (HTTP 404, S3's 403)
TRIES = 3                      # whole downloads, a few seconds apart, on top of aria2c's own retries


class Aria2Missing(OSError):
    """aria2c is not installed. An OSError, so a download that has a fallback (afg's built-in type table, the web
    copy of MathJax) still falls back; everything else stops with the install hint."""


class NotFound(OSError):
    """The server answered that the file does not exist (aria2c exit 3)."""


def require():
    """The aria2c executable, or Aria2Missing with how to install it."""
    exe = shutil.which("aria2c")
    if exe is None:
        raise Aria2Missing(INSTALL)
    return exe


def _common(connections, tries=8):
    args = [require(), "--continue=true", "--allow-overwrite=true", "--auto-file-renaming=false",
            f"--max-tries={tries}", "--retry-wait=5", "--timeout=60", "--connect-timeout=30",
            f"--max-connection-per-server={connections}", f"--split={connections}", "--min-split-size=20M",
            "--file-allocation=none", f"--user-agent={UA}", "--console-log-level=warn", "--download-result=hide"]
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE")
    if ca and Path(ca).exists():                       # a proxy with its own certificate authority (aria2's GnuTLS
        args.append(f"--ca-certificate={ca}")          # does not read these variables itself)
    return args


def _why(r):
    """aria2c's own words for a failure (it writes them to standard output): its errorCode lines, which name the
    cause ("errorCode=3 Resource not found"), else the end of what it printed."""
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    causes = list(dict.fromkeys(m.group(0).strip() for m in re.finditer(r"errorCode=\d+ (?!URI=)[^\n]+", out)))
    text = "; ".join(causes[:3]) or " ".join(out.split())[-300:]
    return f"aria2c exit {r.returncode}" + (f": {text}" if text else "")


def _part(dst, resume):
    """The file aria2c writes into until the download is complete. resume=True: one fixed name, so a later call
    continues a dropped download (large files); else a name of this process and thread, so runs and threads that
    fetch the same small file at once never write into one file."""
    if resume:
        return dst.with_name(dst.name + ".part")
    return dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.part")


def _clean(part):
    for f in (part, Path(str(part) + ".aria2")):
        f.unlink(missing_ok=True)


def download(url, dst, connections=8, progress=False, headers=(), resume=False):
    """Download url to dst with aria2c and return dst; dst itself appears only when the file is complete. With
    resume=True a dropped download is continued on the next call (and a part file already there is checked
    against the server: aria2c continues it, or finds it complete). Raises NotFound when the server has no such
    file, OSError when the download fails TRIES times."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = _part(dst, resume)
    cmd = _common(connections) + [f"--dir={part.parent}", f"--out={part.name}",
                                  f"--summary-interval={30 if progress else 0}"]
    cmd += [f"--header={h}" for h in headers]
    for attempt in range(TRIES):
        # progress: aria2c's progress lines go to the terminal, so its error text is in that output, not here
        r = subprocess.run(cmd + [url], stdout=None if progress else subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True)
        if r.returncode == 0 and part.exists() and not Path(str(part) + ".aria2").exists():
            os.replace(part, dst)
            return dst
        if not resume:
            _clean(part)
        if r.returncode == NOT_FOUND:
            raise NotFound(f"{url}: not on the server ({_why(r)})")
        if attempt < TRIES - 1:
            time.sleep(2.0 * (attempt + 1))
    raise OSError(f"aria2c could not download {url} ({_why(r)})")


def download_many(items, connections=16):
    """Download [(url, dst), ...] in one aria2c run, up to `connections` at a time; files already present are left
    alone, and the ones that fail are tried again (TRIES runs in all). Returns the destinations. Raises OSError
    naming the first file that still failed."""
    left = list({Path(d): u for u, d in items if not Path(d).exists()}.items())     # each file once
    r = None
    for attempt in range(TRIES):
        if not left:
            break
        with tempfile.NamedTemporaryFile("w", suffix=".aria2-input", delete=False) as f:
            for d, u in left:
                d.parent.mkdir(parents=True, exist_ok=True)
                f.write(f"{u}\n  dir={d.parent}\n  out={_part(d, False).name}\n")
            listing = f.name
        try:
            cmd = _common(1) + [f"--max-concurrent-downloads={connections}", "--summary-interval=0",
                                f"--input-file={listing}"]
            r = subprocess.run(cmd, capture_output=True, text=True)
        finally:
            os.unlink(listing)
        failed = []
        for d, u in left:
            part = _part(d, False)
            if part.exists() and not Path(str(part) + ".aria2").exists():
                os.replace(part, d)
            else:
                failed.append((d, u))
                _clean(part)
        left = failed
        if left and attempt < TRIES - 1:
            time.sleep(2.0 * (attempt + 1))
    if left:
        raise OSError(f"aria2c could not download {len(left)} of {len(items)} files, first {left[0][1]} ({_why(r)})")
    return [Path(d) for _u, d in items]


def read(url, headers=()):
    """The bytes of a small file at url, downloaded with aria2c into a temporary folder."""
    with tempfile.TemporaryDirectory() as d:
        return download(url, Path(d) / "file", connections=1, headers=headers).read_bytes()


def exists(url):
    """True when the server has the file, False when it says it has none (aria2c --dry-run: nothing is written).
    Raises OSError when the server cannot be asked (offline, proxy, DNS, TLS, a server error), so that an outage is
    never taken for a missing file."""
    for attempt in range(TRIES):
        r = subprocess.run(_common(1, tries=3) + ["--dry-run=true", url], capture_output=True, text=True)
        if r.returncode == 0:
            return True
        if r.returncode == NOT_FOUND:
            return False
        if attempt < TRIES - 1:
            time.sleep(2.0 * (attempt + 1))
    raise OSError(f"cannot tell whether {url} exists ({_why(r)})")
