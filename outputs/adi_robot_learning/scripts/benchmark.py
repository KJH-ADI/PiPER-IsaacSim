"""Bounded paired development benchmark. Same evaluation placements for each run."""

from records import get
from runner import launch, stop, folder_for
import argparse


def run(**config):
    key, worker = launch(config)
    print(key, config, flush=True)
    try:
        code = worker.wait()
    except KeyboardInterrupt:
        stop(key)
        worker.wait()
        raise
    if code or get(folder_for(key) / "state.json")["status"] != "completed":
        raise SystemExit(f"중단됨 {key}")
    return key


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--spans", type=int, nargs="+", default=[12, 32])
    args = parser.parse_args()
    if not (
        len(set(args.seeds)) == len(args.seeds) <= 3
        and all(0 <= x <= 999999 for x in args.seeds)
        and len(set(args.spans)) == len(args.spans) <= 2
        and all(12 <= v <= 32 for v in args.spans)
    ):
        parser.error("서로 다른 시드 최대 3개, 반폭 최대 2개")
    for seed in args.seeds:
        for span in args.spans:
            model = run(mode="train", envs=64, iterations=20, seed=seed, span_mm=span)
            probe = run(mode="evaluate", envs=64, seed=2718, source=model)
            result = get(folder_for(probe) / "result.json")
            print(
                "probe",
                result["successes"],
                {k: v["successes"] for k, v in result["diagnostics"].items()},
                flush=True,
            )
