"""Writes work/progress.json so the run can be followed from outside (percent done).

Code provenance: written for this project.
Weights: preprocessing 0-5 %, training 5-90 % (equal share per network, per epoch),
evaluation 90-98 % (per test patient), tables/figures/demo 98-100 %.
"""
import json
import os
import time

_START = time.time()


def update(work_dir, percent, message):
    os.makedirs(work_dir, exist_ok=True)
    elapsed = time.time() - _START
    info = {"percent": round(float(percent), 1), "message": message,
            "elapsed_min": round(elapsed / 60, 1),
            "eta_min": round(elapsed / percent * (100 - percent) / 60, 0) if percent > 1 else None,
            "status": "running", "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = os.path.join(work_dir, "progress.json.tmp")
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1)
    os.replace(tmp, os.path.join(work_dir, "progress.json"))
    print(f"[progress {info['percent']:5.1f}%] {message}", flush=True)


def wait_if_paused(work_dir):
    """Block while a file named PAUSE exists in work_dir (remote pause switch)."""
    flag = os.path.join(work_dir, "PAUSE")
    if not os.path.exists(flag):
        return
    print("[pause] PAUSE file found - waiting (delete it to continue)", flush=True)
    t0 = time.time()
    while os.path.exists(flag):
        _note(work_dir, f"paused for {int((time.time() - t0) / 60)} min")
        time.sleep(20)
    _note(work_dir, "resumed")
    print("[pause] resumed", flush=True)


def rest(work_dir, minutes, reason="cooling break"):
    """Planned break, e.g. between networks to let the laptop cool down."""
    end = time.time() + 60 * minutes
    while time.time() < end:
        _note(work_dir, f"{reason}: {int((end - time.time()) / 60) + 1} min left")
        time.sleep(20)
        wait_if_paused(work_dir)
    _note(work_dir, "break finished")


def _note(work_dir, message):
    """Add a status note to progress.json without changing the percentage."""
    path = os.path.join(work_dir, "progress.json")
    try:
        info = json.load(open(path))
    except (OSError, ValueError):
        info = {"percent": 0}
    info.update({"status": message, "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(info, f, indent=1)
    os.replace(tmp, path)
