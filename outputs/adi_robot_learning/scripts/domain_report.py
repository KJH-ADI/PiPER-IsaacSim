"""Deterministic, checked summaries of piper-domain-v4.1. Never picks a model.

All rates in machine-readable files are fractions unless the name ends in
_pp (percentage points). Run with the local Kit python, no AppLauncher.
"""

import argparse
from collections import defaultdict
import csv
import io
import json
import math
import numpy as np
from records import ROOT, get, put
from runner import folder_for
from domain import study, cases
from domain.audit import require, NAMES, FAIL, REASONS
from scripts.place_study import digest
from scripts.domain_camera import check as check_camera
from perception.measure import deviations, scores

PARTS = ("train", "primary", "stress", "faults", "factorial", "camera")
METHODS = ("geometry", "ppo", "nominal", "legacy", "initial")
SEEDS = study.PLAN["seeds"]
BOOT = study.PLAN["bootstrap"]
FAULT_AT = {
    "none": None,
    "miss": 96,
    "short": 144,
    "lift_slip": 173,
    "slip": 286,
    "lower_slip": 395,
}
TYPES = (
    "code",
    "abort",
    "abort_tick",
    "lift_height_mm",
    "grip_force_n",
    "carried_fraction",
    "landing_error_mm",
    "rim_margin_mm",
    "release_bottom_mm",
    "release_margin_mm",
    "table_peak_n",
    "tray_peak_n",
    "arm_peak_n",
    "end_speed_mm_s",
)
LABELS = (
    "side_mm",
    "tray_width_mm",
    "tray_depth_mm",
    "rim_mm",
    "x_mm",
    "y_mm",
    "yaw_deg",
    "mass_g",
    "mu_s",
    "mu_d",
)


def scalar(v):
    if isinstance(v, np.generic):
        v = v.item()
    return v


def mean(x):
    return float(np.asarray(x, dtype="f8").mean()) if np.size(x) else None


def quant(x, p):
    return float(np.percentile(np.asarray(x, dtype="f8"), p)) if np.size(x) else None


def written(out, key, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    handle = io.StringIO()
    w = csv.DictWriter(handle, fields, lineterminator="\n")
    w.writeheader()

    def val(v):
        v = scalar(v)
        if isinstance(v, float):
            require(np.isfinite(v), "nonfinite value")
            return format(v, ".9g")
        return v

    for row in rows:
        w.writerow({k: val(v) for k, v in row.items()})
    path = out / f"domain_{key}.csv"
    temp = path.with_suffix(".new")
    temp.write_text(handle.getvalue(), encoding="utf-8-sig")
    temp.replace(path)


def wilson(hits, n):
    """Scene-wise Wilson interval, for one arm on one set of independent scenes."""
    if not n:
        return [None, None]
    p = hits / n
    z = 1.95996398454
    a = p + z * z / (2 * n)
    b = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    c = 1 + z * z / n
    return [max(0.0, (a - b) / c), min(1.0, (a + b) / c)]


def with_pairs(x, y, cluster=1):
    """Crossed bootstrap, keeping A and B on the same scene and training seed.

    Each paired set is reduced to one value per independent base scene.
    A deterministic reference has one row, broadcast over training seeds.
    """
    a, b = np.broadcast_arrays(
        np.atleast_2d(np.asarray(x, dtype="f8")),
        np.atleast_2d(np.asarray(y, dtype="f8")),
    )
    m, n = a.shape
    require(0 < cluster <= n and n % cluster == 0, "bad cluster size")
    delta = (a - b).reshape(m, n // cluster, cluster).mean(-1)
    rng = np.random.default_rng(BOOT["seed"])
    draws = BOOT["draws"]
    stats = []
    for start in range(0, draws, 128):
        k = min(128, draws - start)
        seeds = rng.integers(0, m, size=(k, m))
        cols = rng.integers(0, delta.shape[1], size=(k, delta.shape[1]))
        stats.append(delta[seeds[:, :, None], cols[:, None, :]].mean((1, 2)))
    low, high = np.percentile(np.concatenate(stats), [2.5, 97.5])
    return dict(
        seeds=m,
        base_scenes=delta.shape[1],
        paired_trials=m * n,
        a_more=int((a > b).sum()),
        b_more=int((a < b).sum()),
        both_success=int(((a == 1) & (b == 1)).sum()),
        both_failed=int(((a == 0) & (b == 0)).sum()),
        rate_a=mean(a),
        rate_b=mean(b),
        difference_pp=float(delta.mean() * 100),
        low_pp=float(low * 100),
        high_pp=float(high * 100),
        per_seed_min_pp=float(delta.mean(1).min() * 100),
        per_seed_max_pp=float(delta.mean(1).max() * 100),
    )


def ordered(book, part):
    expected = study.design() if part == "train" else study.testdesign(book, part)
    seen = set()
    for label, cfg in expected:
        tag = part + "/" + label
        key = book[part][label]
        require(
            study.check(key, cfg) == book["digests"][tag], "changed evidence " + key
        )
        require(key not in seen, "duplicated experiment")
        seen.add(key)
        yield label, key, cfg
    require(len(book[part]) == len(seen), "unexpected experiment count")


def inputs(book, parts):
    require(
        book["plan"] == study.PLAN and book["files"] == study.signature(),
        "study design changed",
    )
    if "camera" in parts:
        check_camera(book)
    runs = {}
    for part in parts:
        runs[part] = list(ordered(book, part))
    return runs


def budget_row(part, label, key):
    folder = folder_for(key)
    st = get(folder / "state.json")
    r = get(folder / "result.json")
    audit = get(folder / "audit.json")
    return dict(
        part=part,
        label=label,
        id=key,
        created=st["created"],
        wall_s=round(st["end"] - st["start"], 3),
        gpu_peak_system_mib=st["peak_gpu_total_used_mib"],
        torch_peak_mib=r.get("torch_peak_mib"),
        train_s=r.get("training_seconds"),
        train_episodes=r.get("training_episodes", 0),
        evaluated_episodes=audit.get("episodes", 0),
        max_action_difference=audit.get("max_actor_error"),
        frames=audit.get("frames", 0),
        verified=int(audit["verified"]),
    )


def learning(runs):
    allsteps = []
    checkpoints = []
    dev = None
    for label, key, c in runs:
        path = folder_for(key)
        r = get(path / "result.json")
        metrics = {
            m["iteration"]: m
            for m in map(json.loads, (path / "metrics.jsonl").read_text().splitlines())
        }
        vals = {
            m["checkpoint_iteration"]: m
            for m in map(
                json.loads, (path / "validation.jsonl").read_text().splitlines()
            )
        }
        chosen = r["checkpoint_iteration"]
        require(
            len(metrics) == 65 and list(vals) == list(range(0, 66, 5)),
            "invalid learning curves",
        )

        def priority(step):
            v = vals[step]
            n = v["counts"]
            return (
                v["successes"],
                -n["collision"],
                -n["drop"],
                n["transport"],
                n["lift"],
                -v["mean_landing_error_mm"],
            )

        require(max(vals, key=priority) == chosen, "wrong checkpoint")
        require(
            r["successes"] == vals[chosen]["successes"],
            "replayed development count changed",
        )
        with np.load(path / "stage_000.npz", allow_pickle=False) as f:
            data = f["cases"]
            if dev is None:
                dev = data
            require(np.array_equal(data, dev), "different validation scenes")
        rec = dict(id=key, variant=c["variant"], seed=c["seed"])
        checkpoints.append(
            rec
            | dict(
                selected=chosen,
                initial=vals[0]["successes"],
                best=vals[chosen]["successes"],
                final=vals[65]["successes"],
                episodes=r["episodes"],
                sha256=r["policy_sha256"],
            )
        )
        for i in range(66):
            m = metrics.get(i, {})
            v = vals.get(i, {})
            allsteps.append(
                rec
                | dict(
                    iteration=i,
                    train_episodes=i * 96,
                    train_reward=m.get("reward"),
                    train_success=m.get("success_rate"),
                    train_grasp=m.get("grasp_rate"),
                    train_lift=m.get("lift_rate"),
                    train_transport=m.get("transport_rate"),
                    train_drop=m.get("drop_rate"),
                    train_collision=m.get("collision_rate"),
                    train_stop=m.get("aborted_rate"),
                    dev_successes=v.get("successes"),
                    dev_rate=v.get("success_rate"),
                    dev_mean_error_mm=v.get("mean_landing_error_mm"),
                    selected=int(chosen == i),
                    train_elapsed_s=m.get("elapsed_s"),
                )
            )
    return allsteps, checkpoints


def original(row):
    d, w, h, z, x, y, r, m, mu, dyn, cc, bc = row.astype("f8")
    return dict(
        zip(
            LABELS,
            [
                d * 1000,
                w * 1000,
                h * 1000,
                z * 1000,
                300 + x * 1000,
                -130 + y * 1000,
                np.rad2deg(r),
                m * 1000,
                mu,
                dyn,
            ],
        )
    ) | dict(
        cube_color=int(cc),
        tray_color=int(bc),
        cube_name=cases.PALETTE[int(cc)][0],
        tray_name=cases.PALETTE[int(bc)][0],
        same_color=int(cc == bc),
    )


def matching(s, seed, depth=False, guard=True, fault="none"):
    return (s, seed, depth, guard, fault)


def metrics(data):
    """Return trial totals and explicitly condition landing errors on placement."""
    hits = data["success"].astype(bool)
    n = hits.size
    settled = data["stable"].astype(bool)
    coll = data["collision"].astype(bool)
    a = dict(episodes=n, successes=int(hits.sum()), rate=mean(hits))
    for name in NAMES:
        if name != "success":
            a[name] = int(data[name].sum())
    for key in ("table", "tray", "arm"):
        a[key + "_contacts"] = int((data[key + "_peak_n"] > 0.1).sum())
    a.update(
        stable_fail=int((settled & ~hits).sum()),
        stable_collision=int((settled & coll).sum()),
        mean_lift_mm=mean(data["lift_height_mm"]),
        mean_landing_mm_all=mean(data["landing_error_mm"]),
        landing_mm=mean(data["landing_error_mm"][hits]),
        landing_p95_mm=quant(data["landing_error_mm"][hits], 95),
        landing_mm_settled=mean(data["landing_error_mm"][settled]),
        mean_grip_n=mean(data["grip_force_n"]),
        mean_rim_mm=mean(data["rim_margin_mm"][data["transfer_started"].astype(bool)]),
    )
    for i, name in enumerate(FAIL[1:], 1):
        a["first_" + name] = int((data["code"] == i).sum())
    for i, name in enumerate(REASONS[1:], 1):
        a["halt_" + name] = int((data["abort"] == i).sum())
    require(
        sum(a["first_" + k] for k in FAIL[1:]) + a["successes"] == n, "missing outcomes"
    )
    return a


class Bank:
    """One physical row per scene, one matrix per measurement and agent."""

    def __init__(self, part, jobs):
        self.part = part
        self.scenes = []
        self.outcomes = []
        self.by_key = {}
        self.worst_drift = 0.0
        self.worst_actor = 0.0
        self.hashes = {}
        self.jobs = jobs
        self.cluster = {"factorial": 4, "camera": 2}.get(part, 1)
        allrows = []
        cache = defaultdict(list)
        for label, key, cfg in jobs:
            directory = folder_for(key)
            result = get(directory / "result.json")
            audit = get(directory / "audit.json")
            self.worst_actor = max(self.worst_actor, audit["max_actor_error"])
            goals = cases.evaluation_data(cfg)
            allrows.append(goals)
            self.scenes.extend(
                dict(
                    part=part,
                    id=key,
                    scene_seed=cfg["seed"],
                    index=i,
                    base_index=i // self.cluster,
                    condition=i % self.cluster,
                    **original(r),
                )
                for i, r in enumerate(goals)
            )
            groups = result["groups"]
            require(
                len(groups) == len(audit["groups"]) == len(cfg["schedule"]),
                "wrong number of groups",
            )
            for group, (arm, spec, ver) in enumerate(
                zip(groups, cfg["schedule"], audit["groups"])
            ):
                tag = matching(
                    arm["method"],
                    arm["seed"],
                    arm.get("vision", False),
                    arm["guard"],
                    arm["fault"],
                )
                f = directory / (arm["stem"] + ".npz")
                require(
                    arm["episodes"] == len(goals)
                    and arm["stem"] == f"stage_{group:03d}"
                    and all(arm[k] == v for k, v in spec.items()),
                    "arm or order changed",
                )
                require(
                    ver["verified"]
                    and not f.is_symlink()
                    and ver["sha256"] == digest(f),
                    "stage changed " + str(f),
                )
                self.hashes[key + "/" + f.name] = ver["sha256"]
                with np.load(f, allow_pickle=False) as blob:
                    require(
                        np.array_equal(blob["cases"], goals), "different scene bank"
                    )
                    values = {k: blob[k] for k in NAMES + TYPES}
                    if part == "faults":
                        self.contact_timing(values, blob)
                self.worst_drift = max(self.worst_drift, ver["max_xy_after_stop_mm"])
                values["drift_mm"] = np.array(ver["drift_mm"])
                require(
                    len(cache[tag]) == len(allrows) - 1, "duplicated comparison arm"
                )
                require(
                    int(values["success"].sum()) == arm["successes"]
                    and all(int(values[k].sum()) == arm["counts"][k] for k in NAMES),
                    "summary totals",
                )
                cache[tag].append(values)
                head = dict(
                    part=part,
                    id=key,
                    scene_seed=cfg["seed"],
                    group=group,
                    method=tag[0],
                    model_seed=tag[1],
                    depth=int(tag[2]),
                    guard=int(tag[3]),
                    fault=tag[4],
                )
                for i in range(len(goals)):
                    line = {k: scalar(a[i]) for k, a in values.items()}
                    for field in NAMES:
                        line[field] = int(line[field])
                    line["code"] = FAIL[line["code"]]
                    line["abort"] = REASONS[line["abort"]]
                    self.outcomes.append(head | dict(index=i) | line)
        for k, lst in cache.items():
            require(len(lst) == len(allrows), "missing condition or seed")
            self.by_key[k] = {
                name: np.concatenate([r[name] for r in lst]) for name in lst[0]
            }
        self.rows = np.concatenate(allrows)
        self.n = len(self.rows)
        self.base_scenes = self.n // self.cluster
        self.methods = [m for m in METHODS if any(key[0] == m for key in cache)]
        n_arms = sum(1 if m == "geometry" else len(SEEDS) for m in self.methods)
        require(
            len(self.outcomes)
            == self.n * n_arms * {"faults": 12, "camera": 2}.get(part, 1),
            "wrong cohort size",
        )
        require(
            len(np.unique(self.rows[:, :10], axis=0))
            == self.n // (2 if self.part == "camera" else 1),
            "duplicated environment",
        )
        if self.cluster > 1:
            sub = self.rows.copy()
            if part == "factorial":
                sub[:, 7:10] = 0
            if part == "camera":
                sub[:, 10:12] = 0
            require(
                np.array_equal(
                    sub, np.repeat(sub[:: self.cluster], self.cluster, axis=0)
                ),
                "unmatched intervention",
            )
            require(
                len(np.unique(sub, axis=0)) == self.base_scenes, "duplicated cluster"
            )

    @staticmethod
    def contact_timing(values, blob):
        """Samples between the first physical loss in a terminal run and the stop.
        The first loss and fifth sample are four 120 Hz intervals apart."""
        t = blob["states"]
        side = blob["sensed"][:, 0]
        gap = t[..., 6] - t[..., 7]
        ok = (
            (blob["force_n"][:, :, :2].min(2) > 0.02)
            & (gap > side - 0.003)
            & (gap < np.sqrt(2) * side + 0.003)
        )
        stop = values["abort_tick"]
        lost = np.full_like(stop, -1)
        for i in np.where(np.isin(values["abort"], [2, 4, 5]))[0]:
            if ok[stop[i], i]:
                continue
            k = stop[i]
            while k > 145 and not ok[k - 1, i]:
                k -= 1
            lost[i] = k
        values["loss_tick"] = lost
        values["loss_delay_ticks"] = np.where(lost >= 0, stop - lost, -1)
        require((values["loss_delay_ticks"] <= 4).all(), "delayed contact check")
        cmd = blob["command"]
        # Independent check for each channel, including the gripper, after triggering.
        vel = blob["command_velocity"]
        for j in np.flatnonzero(stop >= 0):
            k = stop[j]
            require(
                np.all(cmd[k:, j] == cmd[k - 1, j]) and not np.any(vel[k:, j]),
                "target updated after stop",
            )

    def series(self, method, depth=False, guard=True, fault="none", seeds=None):
        if seeds is None:
            seeds = [None] if method == "geometry" else SEEDS
        group = [self.by_key[matching(method, s, depth, guard, fault)] for s in seeds]
        return {k: np.stack([a[k] for a in group]) for k in group[0]}

    def summary(self):
        methods = []
        seeds = []
        contrasts = []
        info = dict(
            base_scenes=self.base_scenes,
            scenes=self.n,
            episodes=len(self.outcomes),
            max_action_difference=self.worst_actor,
            max_drift_mm=self.worst_drift,
        )
        for depth in [False, True] if self.part == "camera" else [False]:
            cam = "depth" if depth else "state"
            base = dict(part=self.part, observation=cam)
            data = {m: self.series(m, depth) for m in self.methods}
            for m, d in data.items():
                s = metrics(d)
                rates = d["success"].mean(axis=1)
                label = base | dict(method=m)
                methods.append(
                    label
                    | s
                    | dict(
                        base_scenes=self.base_scenes,
                        seed_low=min(rates),
                        seed_high=max(rates),
                    )
                )
                for i, seed in enumerate([None] if m == "geometry" else SEEDS):
                    a = metrics({k: v[i] for k, v in d.items()})
                    # No binomial interval across repeated conditions of a common scene.
                    ci = (
                        wilson(a["successes"], a["episodes"])
                        if self.cluster == 1
                        else [None, None]
                    )
                    delta = 100 * (a["rate"] - data["geometry"]["success"][0].mean())
                    seeds.append(
                        label
                        | dict(
                            seed=seed,
                            vs_geometry_pp=delta,
                            wilson_low=ci[0],
                            wilson_high=ci[1],
                        )
                        | a
                    )
            pairs = [("ppo", m) for m in self.methods if m != "ppo"]
            if "nominal" in data:
                pairs.append(("nominal", "geometry"))
            for a, b in pairs:
                result = with_pairs(
                    data[a]["success"], data[b]["success"], self.cluster
                )
                contrasts.append(base | dict(method_a=a, method_b=b) | result)
                if a == "ppo" and b == "geometry":
                    info.update(
                        difference_pp=result["difference_pp"],
                        ci=[result["low_pp"], result["high_pp"]],
                        methods={m: metrics(d) for m, d in data.items()},
                    )
            if self.part == "camera" and depth:
                for m, d in data.items():
                    result = with_pairs(
                        d["success"], self.series(m, False)["success"], self.cluster
                    )
                    contrasts.append(
                        dict(
                            part="camera",
                            observation="depth_vs_state",
                            method_a=m + "_depth",
                            method_b=m + "_state",
                        )
                        | result
                    )
        return methods, seeds, contrasts, info


def sliced(d, mask):
    return {k: v[:, mask] for k, v in d.items()}


def factors(bank):
    """Descriptive stratification. No independent causal attribution within strata."""
    a = bank.rows.astype("f8")
    bins = []
    raw = np.array([[s[k] for k in LABELS] for s in bank.scenes])
    extra = [
        ("yaw_fold_abs_deg", abs((raw[:, 6] + 45) % 90 - 45)),
        ("jaw_room_mm", raw[:, 2] - raw[:, 0]),
        ("tray_min_side_mm", np.minimum(raw[:, 1], raw[:, 2])),
    ]
    for key, values in list(zip(LABELS, raw.T)) + extra:
        for j, idx in enumerate(np.array_split(np.argsort(values, kind="stable"), 4)):
            mask = np.zeros(len(a), dtype=bool)
            mask[idx] = True
            bins.append(
                (
                    key,
                    "Q" + str(j + 1),
                    mask,
                    float(values[mask].min()),
                    float(values[mask].max()),
                )
            )
    for key, col in [("cube_color", 10), ("tray_color", 11)]:
        for i, (name, code) in enumerate(cases.PALETTE):
            bins.append((key, name, a[:, col] == i, None, None))
    same = a[:, 10] == a[:, 11]
    for key, mask in [("same", same), ("different", ~same)]:
        bins.append(("color_pair", key, mask, None, None))
    data = {
        m: bank.series(m) for m in bank.methods if m in ("ppo", "geometry", "nominal")
    }
    result = []
    for factor, level, mask, lo, hi in bins:
        line = dict(
            part=bank.part,
            factor=factor,
            level=level,
            min=lo,
            max=hi,
            scenes=int(mask.sum()),
        )
        if not mask.any():
            continue
        for m, d in data.items():
            t = metrics(sliced(d, mask))
            for k in [
                "successes",
                "episodes",
                "rate",
                "aborted",
                "drop",
                "collision",
                "tray_contacts",
                "stable",
                "landing_mm",
            ]:
                line[m + "_" + k] = t[k]
        line["ppo_vs_geometry_pp"] = 100 * (line["ppo_rate"] - line["geometry_rate"])
        result.append(line)
    return result


def guards(bank):
    """Matched guard-on/off diagnostic. Keep normal failures in the denominator."""
    output = []
    summary = dict(max_drift_mm=bank.worst_drift, blocked=[], held_after_all_stops=True)
    for fault, at in FAULT_AT.items():
        expected = dict(none=0, miss=1, lift_slip=2, short=3, slip=4, lower_slip=5)[
            fault
        ]
        for m in ["geometry", "ppo", "all"]:

            def select(enabled):
                if m != "all":
                    return bank.series(m, guard=enabled, fault=fault)
                d = [
                    bank.series(mode, guard=enabled, fault=fault)
                    for mode in bank.methods
                ]
                return {k: np.concatenate([r[k] for r in d]) for k in d[0]}

            on = select(True)
            off = select(False)
            require(not np.any(off["aborted"]), "unexpected comparator stop")
            require(
                not np.any(on["preblocked"] & on["transfer_started"]),
                "started after preflight abort",
            )
            stop = on["abort_tick"]
            loss = on["loss_delay_ticks"]
            valid = loss >= 0
            after = on["abort"] == expected
            elapsed = (
                (stop[after] - at) * 1000 / 120 if at is not None else np.array([])
            )
            row = dict(
                method=m,
                fault=fault,
                each=stop.size,
                requested_tick=at,
                stop=int((stop >= 0).sum()),
                expected=REASONS[expected],
                expected_count=int(after.sum()),
                other_stops=int(((stop >= 0) & ~after).sum()),
                started_despite_block=int(
                    (on["preblocked"] & on["transfer_started"]).sum()
                ),
                stop_tick_first=int(stop[stop >= 0].min())
                if (stop >= 0).any()
                else None,
                stop_tick_last=int(stop.max()) if (stop >= 0).any() else None,
                time_from_injected_cmd_ms=mean(elapsed),
                max_loss_delay_ms=quant(loss[valid] * 1000 / 120, 100),
                stop_despite_off_success=int(((stop >= 0) & off["success"]).sum()),
                both_success=int((on["success"] & off["success"]).sum()),
                drift_mm_max=quant(on["drift_mm"][stop >= 0], 100),
                drift_p95_mm=quant(on["drift_mm"][stop >= 0], 95),
            )
            for tag, group in [("on", on), ("off", off)]:
                for name in NAMES:
                    row[tag + "_" + name] = int(group[name].sum())
            output.append(row)
            if m == "all":
                summary["blocked"].append(row)
    all_rows = summary["blocked"]
    summary.update(
        nominal_trials=all_rows[0]["each"],
        fault_trials=sum(v["each"] for v in all_rows[1:]),
        fault_stops=sum(v["stop"] for v in all_rows[1:]),
        normal_stops=all_rows[0]["stop"],
        empty_on=sum(v["on_empty_start"] for v in all_rows),
        empty_off=sum(v["off_empty_start"] for v in all_rows),
    )
    return output, summary


def factorial(bank):
    rows = []
    info = []
    effects = []
    groups = [(25, 0.20), (25, 1.15), (160, 0.20), (160, 1.15)]
    for j, (m, mu) in enumerate(groups):
        record = dict(mass_g=m, mu_s=mu, mu_d=round(mu * 0.8, 3))
        ix = np.arange(j, bank.n, 4)
        require(
            np.allclose(bank.rows[ix, 7:10], [m * 0.001, mu, mu * 0.8]),
            "wrong physical intervention",
        )
        fixed = record.copy()
        for method in bank.methods:
            d = sliced(bank.series(method), ix)
            v = metrics(d)
            rows.append(record | dict(method=method, base_scenes=bank.base_scenes) | v)
            fixed[method] = dict(
                rate=v["rate"], landing_mm=v["landing_mm"], lift_mm=v["mean_lift_mm"]
            )
        info.append(fixed)
    for method in bank.methods:
        d = bank.series(method)
        x = d["success"]
        for left, right in ((1, 0), (3, 2), (2, 0), (3, 1)):
            hit_a, hit_b = x[:, left::4], x[:, right::4]
            res = with_pairs(hit_a, hit_b)
            fixed = hit_a & hit_b
            shift = (
                d["landing_error_mm"][:, left::4] - d["landing_error_mm"][:, right::4]
            )
            lift = d["lift_height_mm"][:, left::4] - d["lift_height_mm"][:, right::4]
            a, b = groups[left], groups[right]
            effects.append(
                dict(
                    part="factorial",
                    observation="paired_kg_mu",
                    method_a=f"{method}_{a[0]}g_{a[1]:.2f}",
                    method_b=f"{method}_{b[0]}g_{b[1]:.2f}",
                    lift_shift_mm=mean(lift),
                    landing_shift_mm_both_success=mean(shift[fixed]),
                )
                | res
            )
    return rows, info, effects


def vision(book, bank):
    all_x = []
    all_labels = []
    detail = []
    grouped = []
    contrasts = []
    for label, key, cfg in bank.jobs:
        source = folder_for(book["sensors"][label])
        result = get(source / "result.json")
        measurements = get(source / "observations.json")
        with np.load(source / "measurements.npz", allow_pickle=False) as f:
            observed = f["observations"]
            truth = f["cases"]
        require(
            np.array_equal(truth, cases.evaluation_data(cfg)),
            "rendering and evaluation differ",
        )
        labels = np.array(result["classes"])
        all_labels.append(labels)
        all_x.append(observed)
        values = deviations(truth, observed)
        for i, (obs, errs) in enumerate(zip(observed, values)):
            c = measurements[i]
            delta_xy = np.linalg.norm(np.asarray(c["tray_xy"]) - cases.TARGET) * 1000
            detail.append(
                dict(
                    id=key,
                    sensor_id=source.name,
                    scene_seed=cfg["seed"],
                    index=i,
                    same_color=int(i % 2 == 0),
                    side_est_mm=obs[0] * 1000,
                    box_width_est_mm=obs[1] * 1000,
                    box_depth_est_mm=obs[2] * 1000,
                    rim_est_mm=obs[3] * 1000,
                    cube_x_mm=300 + obs[4] * 1000,
                    cube_y_mm=-130 + obs[5] * 1000,
                    yaw_est_deg=np.rad2deg(obs[6]),
                    side_error_mm=errs[0],
                    width_error_mm=errs[1],
                    depth_error_mm=errs[2],
                    rim_error_mm=errs[3],
                    xy_error_mm=errs[4],
                    yaw_error_deg=errs[5],
                    box_xy_error_mm=delta_xy,
                    cube_color=int(truth[i, 10]),
                    cube_pred=labels[i, 0],
                    tray_color=int(truth[i, 11]),
                    tray_pred=labels[i, 1],
                    cube_pixels=c["cube_pixels"],
                    rim_pixels=c["rim_pixels"],
                )
            )
    x = np.concatenate(all_x)
    labels = np.concatenate(all_labels)
    s = scores(bank.rows, x)
    cam = {k: v["mean"] for k, v in s.items()}
    cam.update(
        all_errors=s,
        views=len(x),
        pairs=len(x) // 2,
        box_center_mm=mean([v["box_xy_error_mm"] for v in detail]),
        cube_correct=int((labels[:, 0] == bank.rows[:, 10]).sum()),
        tray_correct=int((labels[:, 1] == bank.rows[:, 11]).sum()),
        depth_estimates_identical_pairs=int(np.all(x[::2] == x[1::2], axis=1).sum()),
        mean_absolute_dim_delta_mm=mean(np.abs(x[::2, :4] - x[1::2, :4]) * 1000),
    )
    for axis, levels in [
        (
            "pair",
            [
                ("same", np.arange(bank.n) % 2 == 0),
                ("different", np.arange(bank.n) % 2 == 1),
            ],
        ),
        *[
            (
                tag,
                [
                    (name, bank.rows[:, col] == i)
                    for i, (name, _) in enumerate(cases.PALETTE)
                ],
            )
            for tag, col in [("cube", 10), ("tray", 11)]
        ],
    ]:
        for level, mask in levels:
            v = scores(bank.rows[mask], x[mask])
            row = dict(
                axis=axis,
                level=level,
                images=int(mask.sum()),
                cube_correct=int((labels[mask, 0] == bank.rows[mask, 10]).sum()),
                tray_correct=int((labels[mask, 1] == bank.rows[mask, 11]).sum()),
            )
            row.update({k: value["mean"] for k, value in v.items()})
            for depth in [False, True]:
                tag = "depth" if depth else "state"
                for m in bank.methods:
                    y = bank.series(m, depth)["success"][:, mask]
                    row.update(
                        {
                            f"{m}_{tag}_{k}": a
                            for k, a in dict(
                                success=int(y.sum()), episodes=y.size, rate=mean(y)
                            ).items()
                        }
                    )
            grouped.append(row)
    for depth in [False, True]:
        for m in bank.methods:
            v = bank.series(m, depth)["success"]
            contrasts.append(
                dict(
                    part="camera",
                    observation=("depth" if depth else "state") + "_same_vs_different",
                    method_a=m + "_same",
                    method_b=m + "_different",
                )
                | with_pairs(v[:, ::2], v[:, 1::2])
            )
    return detail, grouped, cam, contrasts


def generate(out, book, parts):
    complete = tuple(parts) == PARTS
    design = inputs(book, parts)
    tables = defaultdict(list)
    r = dict(
        version=cases.VERSION,
        verified=complete,
        run_ids={p: book[p] for p in parts},
        panels={},
        bootstrap=BOOT,
        stage_sha256={},
    )
    tables["learning"], r["training"] = learning(design["train"])
    unique = set()
    for part, jobs in design.items():
        print(part, len(jobs), "verified jobs", flush=True)
        for label, key, _ in jobs:
            tables["budget"].append(budget_row(part, label, key))
        if part == "train":
            continue
        bank = Bank(part, jobs)
        if part == "camera":
            tables["budget"].extend(
                budget_row("sensors", s, k) for s, k in book["sensors"].items()
            )
        for row in bank.rows[:: bank.cluster]:
            key = row[:7].tobytes()
            require(key not in unique, "scene used twice")
            unique.add(key)
        tables["scenes"].extend(bank.scenes)
        tables["outcomes"].extend(bank.outcomes)
        r["stage_sha256"].update(bank.hashes)
        methods, seeds, comparisons, info = bank.summary()
        r["panels"][part] = info
        tables["methods"].extend(methods)
        tables["seeds"].extend(seeds)
        tables["contrasts"].extend(comparisons)
        if part in ("primary", "stress"):
            tables["factors"].extend(factors(bank))
        elif part == "faults":
            tables["guards"], r["guard"] = guards(bank)
        elif part == "factorial":
            tables["sweep"], r["sweep"], comp = factorial(bank)
            tables["contrasts"].extend(comp)
        elif part == "camera":
            tables["vision"], tables["colors"], r["camera"], comp = vision(book, bank)
            tables["contrasts"].extend(comp)
    r["unique_scenes"] = len(unique)
    r["episodes"] = len(tables["outcomes"])
    r["learning_episodes"] = sum(x["train_episodes"] for x in tables["budget"])
    r["gpu_peak_system_mib"] = max(x["gpu_peak_system_mib"] for x in tables["budget"])
    r["wall_s"] = round(sum(x["wall_s"] for x in tables["budget"]), 3)
    r["rows"] = {name: len(rows) for name, rows in tables.items()}
    if complete:
        require(
            r["unique_scenes"] == 1920
            and r["episodes"] == 42496
            and r["learning_episodes"] == 62400,
            "trial budget changed",
        )
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        written(out, name, rows)
    r["csv_sha256"] = {name: digest(out / f"domain_{name}.csv") for name in tables}
    put(out / "domain_summary.json", r)
    print(r["rows"])
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview",
        nargs="+",
        choices=PARTS[1:],
        help="only these parts plus training into .runtime",
    )
    args = parser.parse_args()
    out = (
        ROOT / "research" if not args.preview else ROOT / ".runtime" / "domain_preview"
    )
    generate(
        out,
        get(study.BOOK),
        PARTS if not args.preview else ("train", *dict.fromkeys(args.preview)),
    )
