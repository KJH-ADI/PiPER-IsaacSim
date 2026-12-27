"""Reproduce the v4.1 machine-readable results and independently inspect raw traces.
Use --quick to skip recomputing physics events and rereading camera pixels.
This check is read-only on experimental evidence and does not launch Kit.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from domain import audit, study
from domain.audit import require
from perception.audit import audit as media_audit
from records import get, ROOT
from runner import folder_for
from scripts.domain_report import inputs, PARTS, generate
from scripts.domain_breakdown import study_results
from scripts.place_study import digest


def verify(book, parts, quick):
    jobs = inputs(book, parts)
    if not quick:
        for group, j in jobs.items():
            for _, key, _ in j:
                d = folder_for(key)
                original = get(d / "audit.json")
                computed = audit.audit(d)
                require(computed == original, "audit metadata changed " + key)
        if "camera" in parts:
            for key in [book["calibration"]["id"], *book["sensors"].values()]:
                d = folder_for(key)
                require(
                    media_audit(d) == get(d / "audit.json"),
                    "camera audit changed " + key,
                )
                print(key, "camera verified")
    if tuple(parts) == PARTS:
        with TemporaryDirectory(dir=ROOT / ".runtime") as temp:
            out = Path(temp)
            summary = generate(out, book, parts)
            study_results(out)
            for f in sorted(out.iterdir()):
                path = ROOT / "research" / f.name
                require(
                    path.is_file()
                    and not path.is_symlink()
                    and digest(path) == digest(f),
                    "report differs " + path.name,
                )
            print(
                "Verified",
                len(summary["stage_sha256"]),
                "test groups,",
                summary["episodes"],
                "physical episodes,",
                summary["learning_episodes"],
                "learning episodes,",
                len(summary["csv_sha256"]),
                "CSV files.",
            )
    else:
        print("Verified", sum(len(j) for j in jobs.values()), "runs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--parts", nargs="+", choices=PARTS)
    a = p.parse_args()
    verify(get(study.BOOK), tuple(a.parts or PARTS), a.quick)
