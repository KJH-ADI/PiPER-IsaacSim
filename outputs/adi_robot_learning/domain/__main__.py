import argparse
from .launch import launch
from .config import BASE, TASKS, validate
from runner import stop


def main():
    p = argparse.ArgumentParser(
        description="PiPER 물성·상자 무작위화 · 시뮬레이션 전용"
    )
    p.add_argument("action", choices=TASKS)
    p.add_argument("--plan", action="store_true")
    for k, v in BASE.items():
        if k != "action":
            p.add_argument("--" + k, type=type(v), default=v)
    opts = vars(p.parse_args())
    if opts.pop("plan"):
        print(validate(opts))
        return
    key, job = launch(opts)
    print(key, flush=True)
    try:
        raise SystemExit(job.wait())
    except KeyboardInterrupt:
        if job.poll() is None:
            stop(key)
        job.wait()
        raise


if __name__ == "__main__":
    main()
