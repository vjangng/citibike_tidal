"""Download Citi Bike September 2025 trip data with resume + integrity checks."""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/tripdata/202509-citibike-tripdata.zip"
DEST = Path(__file__).resolve().parent / "data" / "202509-citibike-tripdata.zip"
EXPECTED = 1_032_411_368  # bytes, from HTTP Content-Range probe
CHUNK = 8 * 1024 * 1024


def human(n: float) -> str:
    return f"{n / 1024**3:.2f} GiB" if n >= 1024**3 else f"{n / 1024**2:.1f} MiB"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    existing = DEST.stat().st_size if DEST.exists() else 0
    if existing == EXPECTED:
        print(f"Already complete: {DEST} ({human(existing)})")
        return 0
    if existing > EXPECTED:
        print("Local file is larger than expected; remove it first.", file=sys.stderr)
        return 2

    headers = {"User-Agent": "Mozilla/5.0 (course-project data fetch)"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(URL, headers=headers)
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = getattr(resp, "status", 200)
            if existing and status != 206:
                print("Server ignored Range; restarting from zero.", file=sys.stderr)
                existing = 0
                mode = "wb"
            else:
                mode = "ab" if existing else "wb"
            total = EXPECTED
            print(f"HTTP {status}; writing {DEST} from byte {existing:,}; total {human(total)}", flush=True)
            with open(DEST, mode) as fh:
                downloaded = existing
                last = 0.0
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last >= 10:
                        pct = downloaded / total * 100
                        speed = (downloaded - existing) / max(now - started, 1e-6)
                        print(f"{pct:6.2f}%  {human(downloaded):>9}  {human(speed)}/s", flush=True)
                        last = now
    except Exception as exc:
        print(f"Download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if DEST.exists():
            print(f"Partial file kept at {human(DEST.stat().st_size)}; rerun to resume.", file=sys.stderr)
        return 1

    size = DEST.stat().st_size
    print(f"Finished: {human(size)} in {time.time() - started:.1f}s")
    if size != EXPECTED:
        print(f"Size mismatch: expected {EXPECTED:,}, got {size:,}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
