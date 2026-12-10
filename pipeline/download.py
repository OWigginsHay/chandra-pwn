"""Download Chandra level 2 event files for the Vela pulsar monitoring observations.

Source: Chandra Data Archive public FTP mirror (https://cxc.cfa.harvard.edu/cdaftp/).
"""
import re
import sys
from pathlib import Path

import requests

# ACIS-S imaging (no grating, timed exposure) observations centred on the Vela pulsar.
OBSIDS = [
    128, 1987,                                        # 2000 early looks
    2813, 2814, 2815, 2816, 2817, 2818, 2819, 2820,   # 2001-2002 monitoring (Pavlov)
    3861,                                             # 2003 short exposure
    10132, 10133, 10134, 10135, 10136, 10137,         # 2009-2010 monitoring (Pavlov)
    10138, 10139, 12073, 12074, 12075,
    24711,                                            # 2022 deep look
]

BASE = "https://cxc.cfa.harvard.edu/cdaftp/byobsid/{d}/{o}/primary/"
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"


def fetch(obsid: int) -> Path | None:
    url = BASE.format(d=obsid % 10, o=obsid)
    listing = requests.get(url, timeout=60).text
    names = re.findall(r'href="(acisf\d+N\d+_evt2\.fits\.gz)"', listing)
    if not names:
        print(f"{obsid}: no evt2 file found", file=sys.stderr)
        return None
    name = names[0]
    (CACHE / str(obsid)).mkdir(parents=True, exist_ok=True)
    dest = CACHE / str(obsid) / name
    if dest.exists():
        print(f"{obsid}: already have {name}")
        return dest
    with requests.get(url + name, stream=True, timeout=300) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    print(f"{obsid}: downloaded {name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


if __name__ == "__main__":
    for o in OBSIDS:
        fetch(o)
