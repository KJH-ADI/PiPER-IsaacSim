#!/usr/bin/env python3
"""One local entry point for the ADI simulation experiments."""

import argparse, json, sys
from records import get
from goals import plan
from runner import MODES, DEFAULTS, launch, stop, state, folder_for


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "domain":
        from domain.__main__ import main as domain_cli

        del sys.argv[1]
        return domain_cli()
    parser = argparse.ArgumentParser(description="ADI Lab · PiPER simulation only")
    sub = parser.add_subparsers(dest="action", required=True)
    server = sub.add_parser("dashboard")
    server.add_argument("--port", type=int, default=8740)
    sub.add_parser("domain", help="크기·물성 PPO 학습과 비교")
    sub.add_parser("list")
    sub.add_parser("stop").add_argument("id")
    for mode in (*MODES, "plan"):
        p = sub.add_parser(mode)
        if mode == "plan":
            p.add_argument("target")
            p.add_argument(
                "--run",
                action="store_true",
                help="제안된 시뮬레이션 설정으로 새 실험을 시작합니다.",
            )
        p.add_argument("--config", type=argparse.FileType("r"))
        p.add_argument("--background", action="store_true")
        for key, default in DEFAULTS.items():
            if key == "mode":
                continue
            kind = (
                int
                if key
                in (
                    "envs",
                    "iterations",
                    "seed",
                    "rounds",
                    "span_mm",
                    "place_version",
                    "batches",
                    "replay_index",
                )
                else str
                if isinstance(default, str)
                else float
            )
            p.add_argument("--" + key.replace("_", "-"), dest=key, type=kind)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "dashboard":
        from webapp import serve

        serve(args["port"])
    elif action == "list":
        for r in state()["runs"]:
            print(
                r["id"],
                r["mode"],
                r["status"],
                r["result"].get("success_rate", r["result"].get("success", "")),
            )
    elif action == "stop":
        stop(args["id"])
    else:
        file = args.pop("config")
        bg = args.pop("background")
        data = json.load(file) if file else {}
        if type(data) != dict:
            raise ValueError("설정 파일은 JSON 객체여야 합니다.")
        preset = {"mode": action}
        run = True
        if action == "plan":
            preset = plan(args.pop("target"))
            run = args.pop("run")
        setup = data | {k: v for k, v in args.items() if v is not None} | preset
        if preset["mode"] == "domain":
            from domain.launch import launch as start_domain
            from domain.config import validate as check_domain

            setup.pop("mode")
            setup.pop("goal")
            if not run:
                if setup["action"] in ("compare", "guard") and not setup.get("source"):
                    print(
                        "python3 -B adi.py domain "
                        + setup["action"]
                        + " --source <물성 학습 ID>"
                    )
                else:
                    print(json.dumps(check_domain(setup), ensure_ascii=False, indent=2))
                return
            key, proc = start_domain(setup)
        elif not run:
            from runner import validated

            print(json.dumps(validated(setup), ensure_ascii=False, indent=2))
            return
        else:
            key, proc = launch(setup)
        print(key, flush=True)
        if not bg:
            try:
                code = proc.wait()
            except KeyboardInterrupt:
                stop(key)
                code = proc.wait()
            out = folder_for(key)
            print(get(out / "state.json"))
            print(get(out / "result.json", {}))
            return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as e:
        sys.exit(str(e))
