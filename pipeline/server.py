"""Local API for searching the Chandra archive and building time-lapse sets.

Run:  .venv\\Scripts\\python -m uvicorn pipeline.server:app --port 8000
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import queue
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from astropy.coordinates import SkyCoord
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from scipy.ndimage import gaussian_filter

from . import chandra as cx

SETS = cx.ROOT / "data" / "sets"
SETS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Chandra time-lapse builder")
pool = ThreadPoolExecutor(max_workers=8)
jobs: dict[str, dict] = {}


def _coord(ra: float, dec: float) -> SkyCoord:
    return SkyCoord(ra, dec, unit="deg")


@app.get("/api/search")
def api_search(q: str, radius: float = 20.0):
    try:
        c = cx.parse_coord(q)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not understand '{q}' as coordinates or an object name: {e}")
    try:
        rows = cx.search(c, radius)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"Archive search failed: {e}")
    return dict(query=q, ra=c.ra.deg, dec=c.dec.deg, radius=radius,
                ra_hms=c.ra.to_string(unit="hourangle", sep=":", precision=2),
                dec_dms=c.dec.to_string(sep=":", precision=1, alwayssign=True), results=rows)


@lru_cache(maxsize=4096)
def _fov(obsid: int, ra: float, dec: float):
    return cx.fov_check(obsid, _coord(ra, dec))


@app.get("/api/fov")
def api_fov(ra: float, dec: float, obsids: str):
    ids = [int(s) for s in obsids.split(",") if s.strip()]
    return list(pool.map(lambda o: _fov(o, round(ra, 6), round(dec, 6)), ids))


# ---------- full-field preview ----------

_GOLD = np.array([[0, 0, 0], [45, 12, 50], [120, 35, 45], [200, 95, 30], [250, 175, 70], [255, 235, 180], [255, 255, 255]], float)


def _colour(img: np.ndarray) -> np.ndarray:
    v = gaussian_filter(img.astype(float), 1.0)
    nz = v[v > 0]
    lo = np.percentile(nz, 30) if nz.size else 0
    hi = np.percentile(nz, 99.7) if nz.size else 1
    t = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1)
    t = np.arcsinh(10 * t) / np.arcsinh(10)
    pos = t * (len(_GOLD) - 1)
    k = np.minimum(pos.astype(int), len(_GOLD) - 2)
    f = (pos - k)[..., None]
    return (_GOLD[k] * (1 - f) + _GOLD[k + 1] * f).astype(np.uint8)


@lru_cache(maxsize=64)
def _preview(obsid: int, ra: float, dec: float):
    img, meta = cx.full_field(obsid, _coord(ra, dec))
    buf = io.BytesIO()
    Image.fromarray(_colour(img)).save(buf, format="PNG")
    meta["png"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return meta


@app.get("/api/preview/{obsid}")
def api_preview(obsid: int, ra: float, dec: float):
    try:
        return _preview(obsid, round(ra, 6), round(dec, 6))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}")


# ---------- building sets ----------

class BuildReq(BaseModel):
    ra: float
    dec: float
    obsids: list[int]
    size_arcmin: float = 3.0
    align: str = "none"
    title: str = ""


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "set"


def _reusable_frames(req: BuildReq, n: int, pix: float) -> dict[int, tuple]:
    """Frames already built with the same centre, grid and alignment mode: {obsid: (set_dir, frame)}."""
    found: dict[int, tuple] = {}
    for fj in SETS.glob("*/frames.json"):
        try:
            d = json.loads(fj.read_text())
        except Exception:  # noqa: BLE001  (a set being written right now)
            continue
        if (d.get("ra") is None or abs(d["ra"] - req.ra) > 1e-6 or abs(d["dec"] - req.dec) > 1e-6
                or d.get("size") != n or abs(d.get("pixel_arcsec", 0) - pix) > 1e-9
                or d.get("align", "none") != req.align or not d.get("exposure_maps")):
            continue
        for f in d["frames"]:
            if f.get("exposure_file") and (fj.parent / f["file"]).exists() and (fj.parent / f["exposure_file"]).exists():
                found.setdefault(f["obsid"], (fj.parent, f))
    return found


def _safe_size(obsid: int) -> int:
    try:
        return cx.remote_size(obsid)
    except Exception:  # noqa: BLE001  (unknown size: treat as small, fetch will report problems)
        return 1


class Cancelled(Exception):
    """Raised inside a download when the user stops the build. The .part file stays, so it can resume."""


DOWNLOAD_WORKERS = 4  # the archive caps each connection at ~1.4 MB/s; 4 at once gave ~3x the speed
BIG_WORKERS = 2       # of those, slots that take the largest files first; the rest take the smallest first
PROCESS_WORKERS = 3   # frames processed at once, so one huge file doesn't hold up the small ones


def _run(job_id: str, req: BuildReq):
    job = jobs[job_id]
    spec = cx.CutoutSpec(req.ra, req.dec, req.size_arcmin, req.align)
    set_id = job["set_id"]
    out = SETS / set_id
    out.mkdir(parents=True)
    c = _coord(req.ra, req.dec)
    n, pix = spec.grid()
    frames: list[dict] = []
    t0 = time.time()
    active: dict[int, list] = {}   # obsid -> [bytes so far, total]
    fresh = [0]                    # bytes downloaded by this job
    samples: list[tuple[float, int]] = []  # (time, fresh bytes) over the last 20 s, for the speed
    last_status = [0.0]
    todo = [0]                     # bytes this job has to download in total

    def save():
        info = dict(
            id=set_id, title=req.title or "Chandra time-lapse", target=req.title, ra=req.ra, dec=req.dec,
            ra_hms=c.ra.to_string(unit="hourangle", sep=":", precision=2),
            dec_dms=c.dec.to_string(sep=":", precision=1, alwayssign=True),
            size=n, pixel_arcsec=pix, size_arcmin=req.size_arcmin, align=req.align,
            bands=cx.BAND_NAMES, dtype="uint16", layout="band,row,col (row 0 = south)",
            exposure_maps=True, created=time.strftime("%Y-%m-%d %H:%M"),
            frames=sorted(frames, key=lambda f: f["mjd"]),
        )
        tmp = out / "frames.json.tmp"
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(out / "frames.json")

    def status(extra=""):
        now = time.time()
        samples.append((now, fresh[0]))
        while samples and now - samples[0][0] > 20:
            samples.pop(0)
        dt = now - samples[0][0]
        rate = (fresh[0] - samples[0][1]) / dt / 1e6 if dt > 1 else 0.0
        left = max(0, todo[0] - fresh[0]) / 1e9
        if active:
            dl = f"downloading {len(active)} files at {rate:.1f} MB/s · {left:.1f} GB left"
            if rate > 0.05:
                mins = left * 1e3 / rate / 60
                dl += f" (about {mins:.0f} min)" if mins >= 1 else " (under a minute)"
        else:
            dl = "no downloads running"
        job["message"] = f"{len(frames)} built · {dl}" + (f" · {extra}" if extra else "")
        if job.get("cancel"):
            job["message"] = f"Stopping: {len(frames)} built" + (f" · finishing {extra}" if extra else "")
        job["processing"] = extra

    def download(obsid: int):
        def prog(got, total):
            if job.get("cancel"):
                raise Cancelled()
            if obsid in active:
                fresh[0] += got - active[obsid][0]
            active[obsid] = [got, total]
            if time.time() - last_status[0] > 1:  # refresh the status line about once a second
                last_status[0] = time.time()
                status(job.get("processing", ""))
        try:
            p = cx.fetch(obsid, "evt2", prog)
            cx.fetch(obsid, "bpix1")
            return p
        finally:
            active.pop(obsid, None)

    # Copy frames already built with identical settings in another set: no download, no processing.
    reuse = _reusable_frames(req, n, pix)
    keep_keys = ("obsid", "date", "mjd", "year", "livetime", "frametime", "counts", "shift_arcsec",
                 "file", "exposure_file", "exposure_coverage", "instrument")
    reused = 0
    for o in list(req.obsids):
        if o in reuse:
            src, f = reuse[o]
            shutil.copyfile(src / f["file"], out / f["file"])
            shutil.copyfile(src / f["exposure_file"], out / f["exposure_file"])
            frames.append({k: f[k] for k in keep_keys if k in f})
            reused += 1
    if reused:
        save()
        job.update(built=len(frames), done=reused)
        job["log"].append(f"Reused {reused} frames already built with the same settings")
    req = req.model_copy(update={"obsids": [o for o in req.obsids if o not in reuse]})

    # Look up every file's size first, so big and small files can be downloaded side by side.
    job["message"] = f"Checking the size of {len(req.obsids)} files"
    with ThreadPoolExecutor(max_workers=16) as p:
        sizes = dict(zip(req.obsids, p.map(lambda o: 1 if job.get("cancel") else _safe_size(o), req.obsids)))
    todo[0] = sum(v for v in sizes.values() if v > 0)
    job["bytes_total"] = todo[0]

    # Cached files first, then: BIG_WORKERS slots take the largest files first,
    # the others take the smallest first. Whichever list runs out, slots help with the other.
    cached = [o for o, v in sizes.items() if v == 0]
    remote = [o for o, v in sizes.items() if v != 0]
    partial = {o for o in remote if list((cx.CACHE / str(o)).glob("*_evt2.fits.gz.part"))}
    lock = threading.Lock()
    ready: "queue.Queue[tuple[int, object]]" = queue.Queue()
    for o in cached:
        ready.put((o, None))

    def take(big: bool):
        # Big slots: half-finished downloads first, then the largest. Small slots: the smallest.
        with lock:
            if not remote or job.get("cancel"):
                return None
            pick = max(remote, key=lambda o: (o in partial, sizes[o])) if big else min(remote, key=lambda o: sizes[o])
            remote.remove(pick)
            return pick

    def worker(big: bool):
        while (o := take(big)) is not None:
            try:
                ready.put((o, download(o)))
            except Cancelled:
                ready.put((o, None))
                return
            except Exception as e:  # noqa: BLE001
                ready.put((o, e))

    threads = [threading.Thread(target=worker, args=(i < BIG_WORKERS,), daemon=True) for i in range(DOWNLOAD_WORKERS)]
    for t in threads:
        t.start()
    status()

    processed = [reused]

    def process(obsid: int, res):
        try:
            if isinstance(res, Exception):
                raise res
            if res is None and sizes[obsid] != 0:
                raise FileNotFoundError("event file not available")
            cube, expo, meta, _, _ = cx.cutout(obsid, spec)
        except Exception as e:  # noqa: BLE001
            job["log"].append(f"ObsID {obsid} skipped: {e}")
            traceback.print_exc()
            return
        if sum(meta["counts"]) == 0 or meta["exposure_coverage"] == 0:
            job["log"].append(f"ObsID {obsid} has no exposure in the cutout (target off the chips); skipped")
            return
        cube.astype("<u2").tofile(out / f"obs_{obsid}.bin")
        np.round(expo * 65535).astype("<u2").tofile(out / f"obs_{obsid}_exp.bin")
        with lock:
            frames.append(dict(
                obsid=obsid, date=meta["date"], mjd=meta["mjd"], year=meta["year"], livetime=meta["livetime"],
                frametime=0.0, counts=meta["counts"], shift_arcsec=meta["shift_arcsec"], file=f"obs_{obsid}.bin",
                exposure_file=f"obs_{obsid}_exp.bin", exposure_coverage=meta["exposure_coverage"],
                instrument=meta["instrument"],
            ))
            save()
            job["built"] = len(frames)

    in_progress: set[int] = set()

    def processor():
        while True:
            item = ready.get()
            if item is None:
                return
            obsid, res = item
            if job.get("cancel"):  # stopped: leave the rest unprocessed
                continue
            with lock:
                in_progress.add(obsid)
            status("processing " + ", ".join(map(str, sorted(in_progress))))
            try:
                process(obsid, res)
            finally:
                with lock:
                    in_progress.discard(obsid)
                    processed[0] += 1
                    job.update(done=processed[0], current=obsid)
                status("processing " + ", ".join(map(str, sorted(in_progress))) if in_progress else "")

    procs = [threading.Thread(target=processor, daemon=True) for _ in range(PROCESS_WORKERS)]
    for t in procs:
        t.start()
    for t in threads:
        t.join()
    for _ in procs:
        ready.put(None)
    for t in procs:
        t.join()
    if not frames and out.exists() and not any(out.iterdir()):
        out.rmdir()  # nothing was built: don't leave an empty set behind
    if job.get("cancel"):
        job.update(status="cancelled", message=(
            f"Stopped. Kept the {len(frames)} frames built so far; building again reuses them and resumes partial downloads."
            if frames else "Stopped before any frames were built. Partial downloads are kept and will resume."))
        return
    job.update(done=job["total"], status="done" if frames else "failed",
               message=f"Built {len(frames)} frames in {(time.time() - t0) / 60:.0f} min" if frames else "No usable frames")


@app.post("/api/build")
def api_build(req: BuildReq):
    if not req.obsids:
        raise HTTPException(400, "No observations selected")
    job_id = uuid.uuid4().hex[:10]
    set_id = f"{_slug(req.title)}-{time.strftime('%Y%m%d-%H%M%S')}"
    jobs[job_id] = dict(id=job_id, status="running", done=0, total=len(req.obsids), current=None,
                        message="Starting", log=[], set_id=set_id, built=0)
    threading.Thread(target=_run, args=(job_id, req), daemon=True).start()
    return jobs[job_id]


def _run_align(job_id: str, set_id: str):
    """Measure frame-to-frame offsets and save them in frames.json. The viewer applies them."""
    from . import align

    job = jobs[job_id]
    set_dir = SETS / set_id
    t0 = time.time()

    def prog(it, i, total):
        job.update(message=f"Measuring offsets, pass {it + 1} of 2: frame {i + 1} of {total}",
                   done=it * total + i + 1, total=2 * total)

    try:
        info, shifts = align.measure_shifts(set_dir, progress=prog)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job.update(status="failed", message=f"Alignment failed: {e}")
        return
    by_id = {s_["obsid"]: s_ for s_ in shifts}
    for f in info["frames"]:
        s_ = by_id[f["obsid"]]
        f["align_shift_px"] = [s_["dx_px"], s_["dy_px"]]
        f["align_correlation"] = s_["correlation"]
        f["align_reliable"] = s_["reliable"]
    mags = [np.hypot(s_["dx_arcsec"], s_["dy_arcsec"]) for s_ in shifts if s_["reliable"]] or [0.0]
    poor = sum(not s_["reliable"] for s_ in shifts)
    info["registered"] = dict(when=time.strftime("%Y-%m-%d %H:%M"), median_shift_arcsec=round(float(np.median(mags)), 3),
                              max_shift_arcsec=round(float(np.max(mags)), 3), poor_match=poor)
    tmp = set_dir / "frames.json.tmp"
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(set_dir / "frames.json")
    job.update(status="done", done=job["total"],
               message=f"Aligned {len(shifts)} frames in {time.time() - t0:.0f} s. "
                       f"Typical correction {np.median(mags):.2f}\", largest {np.max(mags):.2f}\"."
                       + (f" {poor} frames matched poorly (usually far off-axis and blurred) and were left unshifted." if poor else ""))


@app.post("/api/sets/{set_id}/align")
def api_align(set_id: str):
    set_dir = SETS / set_id
    if not (set_dir / "frames.json").exists():
        raise HTTPException(404, "unknown set")
    info = json.loads((set_dir / "frames.json").read_text())
    if "ra" not in info or "size_arcmin" not in info or info.get("id") == "vela-pulsar-curated":
        raise HTTPException(400, "This set was made by a different script and can't be re-aligned here")
    if any(j.get("set_id") == set_id and j["status"] == "running" for j in jobs.values()):
        raise HTTPException(409, "This set is still being built or aligned")
    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = dict(id=job_id, status="running", done=0, total=len(info["frames"]), current=None,
                        message="Starting", log=[], set_id=set_id, built=0, kind="align")
    threading.Thread(target=_run_align, args=(job_id, set_id), daemon=True).start()
    return jobs[job_id]


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel(job_id: str):
    """Stop a build: no new downloads or processing. Frames already built stay in the set."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    if job["status"] == "running":
        job["cancel"] = True
        job["message"] = "Stopping: finishing the frames being processed now…"
    return job


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return jobs[job_id]


class RegionsIn(BaseModel):
    regions: list[dict]
    box_align: dict | None = None  # per-frame transforms fitted to the reference boxes
    stack_exclude: list[int] | None = None  # ObsIDs left out of the full stack


def _set_dir(set_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", set_id) or not (SETS / set_id / "frames.json").exists():
        raise HTTPException(404, "unknown set")
    return SETS / set_id


@app.get("/api/sets/{set_id}/regions")
def api_regions_get(set_id: str):
    """Boxes the user marked on this set (sky position plus grid position, size, name, reference flag)."""
    p = _set_dir(set_id) / "regions.json"
    return json.loads(p.read_text()) if p.exists() else {"regions": []}


@app.put("/api/sets/{set_id}/regions")
def api_regions_put(set_id: str, body: RegionsIn):
    if len(body.regions) > 500:
        raise HTTPException(400, "too many regions")
    p = _set_dir(set_id) / "regions.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"regions": body.regions, "box_align": body.box_align, "stack_exclude": body.stack_exclude, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    tmp.replace(p)
    return {"ok": True, "count": len(body.regions)}


@app.get("/api/sets")
def api_sets():
    out = []
    for f in sorted(SETS.glob("*/frames.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        fr = d.get("frames", [])
        out.append(dict(id=f.parent.name, title=d.get("title", f.parent.name), ra_hms=d.get("ra_hms"),
                        ra=d.get("ra"), dec=d.get("dec"), align=d.get("align"), registered=bool(d.get("registered")),
                        dec_dms=d.get("dec_dms"), frames=len(fr), created=d.get("created"),
                        size_arcmin=d.get("size_arcmin"),
                        years=[fr[0]["date"][:4], fr[-1]["date"][:4]] if fr else None))
    return out


app.mount("/sets", StaticFiles(directory=SETS), name="sets")
