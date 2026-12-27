"""Attach the registered pairs of synthetic views to a frozen domain study.
Usage: python3 -B -m scripts.domain_camera <calibration-id>
"""

import argparse
import fcntl
import re
from runner import folder_for
from records import get, put, ROOT
from domain.study import BOOK, PLAN, signature
from scripts.place_study import digest
from perception.runner import wait, camera_request, media_files

CALIBRATION_SEED = 39468


def sensor_manifest(key, request):
    d = folder_for(key)
    if get(d / "state.json", {}).get("status") != "completed":
        raise ValueError("unverified camera run " + key)
    if get(d / "config.json") != dict(
        mode="domain_media", task="domain_media", **request
    ):
        raise ValueError("camera config mismatch")
    if get(d / "versions.json")["perception"] != media_files():
        raise ValueError("camera code mismatch")
    audit = get(d / "audit.json", {})
    if (
        not audit.get("verified")
        or audit["frames"] != request["envs"]
        or audit["measurements"] != digest(d / "measurements.npz")
    ):
        raise ValueError("camera observations changed")
    return {
        f: digest(d / f)
        for f in (
            "audit.json",
            "colors.json",
            "config.json",
            "measurements.npz",
            "observations.json",
            "result.json",
            "state.json",
        )
    }


def baseline(calibration):
    request = camera_request(CALIBRATION_SEED, 32)
    return dict(
        id=calibration,
        protocol=digest(ROOT / "research/level4_camera.md"),
        files=media_files(),
        hashes=sensor_manifest(calibration, request),
    )


def check(book):
    cal = book["calibration"]["id"]
    if book["calibration"] != baseline(cal):
        raise ValueError("calibration changed")
    for seed in PLAN["camera"]:
        name = str(seed)
        f = sensor_manifest(book["sensors"][name], camera_request(seed, 128, cal))
        if f != book["digests"]["sensors/" + name]:
            raise ValueError("camera records changed")


def collect(path, key):
    book = get(path)
    if book["files"] != signature() or book["plan"] != PLAN:
        raise ValueError("wrong study")
    b = baseline(key)
    if book.get("calibration", b) != b:
        raise ValueError("calibration has already been frozen")
    book["calibration"] = b
    put(path, book)
    for seed in PLAN["camera"]:
        if baseline(key) != b:
            raise ValueError("calibration changed")
        name, tag = str(seed), "sensors/" + str(seed)
        request = camera_request(seed, 128, key)
        result = book["sensors"].get(name)
        if not result:
            result = wait(request)
        hashes = sensor_manifest(result, request)
        if book["digests"].get(tag, hashes) != hashes:
            raise ValueError("camera records changed")
        book["digests"][tag] = hashes
        book["sensors"][name] = result
        put(path, book)
        print(result, "verified", seed, flush=True)
    check(book)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration")
    p.add_argument("--name", default="domain")
    a = p.parse_args()
    if not re.fullmatch(r"domain[a-zA-Z0-9_-]{0,26}", a.name):
        p.error("study name")
    path = BOOK.with_name(a.name + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(path, a.calibration)
