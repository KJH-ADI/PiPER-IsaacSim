"""Korean scientific figures. Data are read only from the verified experiment reports."""

import csv
import numpy as np
from records import ROOT, get
from scripts.place_study import digest
from scripts.place_figures import (
    font,
    new,
    grid,
    finish,
    INK,
    MUTED,
    GREEN,
    BLUE,
    ORANGE,
    GRAY,
)
from domain.audit import require

DATA = ROOT / "research"
METHODS = ("geometry", "ppo", "nominal")
NAMES = ("기하 제어", "무작위 학습 PPO", "고정 학습 PPO")
COLORS = (BLUE, GREEN, ORANGE)


def read(key, r):
    fn = DATA / f"domain_{key}.csv"
    if key in r["csv_sha256"]:
        require(digest(fn) == r["csv_sha256"][key], "mismatched table " + key)
    with fn.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def text(ax, x, y, label, color=INK, size=11, ha="left", bold=False):
    return ax.text(
        x,
        y,
        label,
        ha=ha,
        va="center",
        fontproperties=font(size, bold),
        color=color,
        clip_on=False,
    )


def axis(ax, dim="y"):
    ticks = [0, 25, 50, 75, 100]
    getattr(ax, "set_" + dim + "ticks")(ticks, [f"{t}%" for t in ticks])


def comparison(r):
    curve = read("learning", r)
    fig, label = new(
        "크기와 물성이 변할 때의 이송 성공률",
        "왼쪽은 모델을 고를 때 사용한 개발 장면입니다. 오른쪽은 모델을 고른 뒤 별도로 생성한 시험 장면입니다.",
    )
    label(0.045, 0.79, "개발 장면 32개에서의 학습 경과", 15, True)
    label(0.52, 0.79, "처음 보는 장면에서의 전 과정 성공률", 15, True)
    ax = fig.add_axes([0.093, 0.218, 0.350, 0.444])
    steps = np.arange(0, 66, 5)
    for j, (tag, c, lbl, sym) in enumerate(
        [
            ("mixed", GREEN, "크기·물성 무작위", "o"),
            ("nominal", ORANGE, "크기·물성 고정", "s"),
        ]
    ):
        values = np.array(
            [
                [
                    100 * float(v["dev_rate"])
                    for v in curve
                    if v["variant"] == tag and int(v["iteration"]) == step
                ]
                for step in steps
            ]
        )
        require(values.shape == (14, 5), "incomplete training curves")
        ax.fill_between(steps, values.min(1), values.max(1), color=c, alpha=0.12, lw=0)
        ax.plot(
            steps, values.mean(1), color=c, linewidth=2.6, marker=sym, ms=4.5, label=lbl
        )
    ax.set_xlim(-1.5, 66.5)
    ax.set_ylim(-2, 104)
    axis(ax)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 65])
    grid(ax)
    ax.set_xlabel("학습 회차", fontproperties=font(11), color=MUTED, labelpad=9)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.06, 1.015),
        frameon=False,
        ncol=2,
        prop=font(10.7),
        labelcolor=INK,
    )
    label(
        0.52,
        0.715,
        "같은 초기 장면을 두 학습군의 다섯 시드와 기하 제어에 적용",
        10.7,
        False,
        MUTED,
    )
    ax = fig.add_axes([0.628, 0.218, 0.320, 0.455])
    ax.set_ylim(-0.75, 6.85)
    ax.set_xlim(0, 124)
    axis(ax, "x")
    yt = []
    yl = []
    for j, (part, title) in enumerate([("primary", "표준"), ("stress", "범위 밖")]):
        a = r["panels"][part]
        y = 5.8 - j * 4
        text(
            ax,
            -39,
            y + 0.78,
            f"{title}  ·  {a['base_scenes']:,}개",
            size=11.5,
            bold=True,
        )
        for h, (key, name, c) in enumerate(zip(METHODS, NAMES, COLORS)):
            v = a["methods"][key]
            rate = 100 * v["rate"]
            z = y - h * 0.83
            yt.append(z)
            yl.append(name)
            ax.barh(z, rate, height=0.43, color=c)
            text(ax, rate + 2, z, f"{rate:.2f}%", color=c, size=11, bold=True)
    ax.set_yticks(yt, yl)
    grid(ax, "x")
    finish(
        fig,
        label,
        "실선은 학습 시드 5개의 평균이며 음영은 최솟값과 최댓값입니다. 고정 학습군도 위치, 방향과 색은 매 회차 바꿨습니다.",
        "domain_scores",
    )


def factors(r):
    rows = read("factors", r)
    ranges = get(ROOT / "configs/domain.json")["profiles"]["stress"]
    fig, label = new(
        "어떤 장면에서 이송에 자주 실패했을까?",
        "범위 밖 시험 512개 장면을 각 조건별로 4등분했습니다. 구간마다 기하 제어 128회와 무작위 학습 PPO 640회를 비교합니다.",
    )
    labels = [
        ("side_mm", "큐브 한 변", "mm"),
        ("mass_g", "질량", "g"),
        ("mu_s", "정지 마찰계수", ""),
        ("tray_width_mm", "상자 가로", "mm"),
        ("tray_depth_mm", "상자 세로", "mm"),
        ("rim_mm", "상자 턱 높이", "mm"),
    ]
    for j, (key, title, unit) in enumerate(labels):
        col = j % 3
        row = j // 3
        left = 0.081 + 0.307 * col
        bottom = 0.536 - 0.37 * row
        label(
            left - 0.006,
            bottom + 0.245,
            title + (f"  ({unit})" if unit else ""),
            13,
            True,
        )
        ax = fig.add_axes([left, bottom, 0.244, 0.195])
        selected = [v for v in rows if v["part"] == "stress" and v["factor"] == key]
        require(
            len(selected) == 4 and all(int(v["scenes"]) == 128 for v in selected),
            "uneven strata",
        )
        for m, c, marker, ls, desc in zip(
            METHODS, COLORS, ("s", "o"), ("--", "-"), NAMES
        ):
            y = np.array([float(v[m + "_rate"]) * 100 for v in selected])
            ax.plot(
                np.arange(4),
                y,
                color=c,
                marker=marker,
                ms=6 if m == "geometry" else 5.3,
                ls=ls,
                lw=1.9,
                label=desc,
                zorder=2,
            )
            if m == "ppo":
                for a, v in enumerate(y):
                    text(
                        ax,
                        a,
                        v - 4.8,
                        f"{v:.1f}",
                        color=c,
                        ha="center",
                        bold=True,
                        size=10.4,
                    )
        lo, hi = ranges[key.removeprefix("tray_")]
        ticks = np.linspace(lo, hi, 5)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(56, 104)
        ax.set_yticks([60, 80, 100], ["60%", "80%", "100%"])
        ax.set_xticks(np.arange(5) - 0.5, [f"{x:g}" for x in ticks])
        grid(ax)
        ax.tick_params(axis="x", labelsize=10)
        if j == 2:
            ax.legend(
                loc="lower right",
                bbox_to_anchor=(1.07, 1.13),
                ncol=2,
                columnspacing=1.1,
                handlelength=1.8,
                frameon=False,
                prop=font(10),
                labelcolor=INK,
            )
    finish(
        fig,
        label,
        "가로축 숫자는 각 구간의 경계이고, 녹색 숫자는 PPO 성공률(%)입니다. 여러 조건이 동시에 바뀌므로 이 차이만으로 인과관계를 판단할 수 없습니다.",
        "domain_factors",
    )


def stop_plot(r):
    extra = get(DATA / "domain_bias.json")
    require(extra["source"] and extra["verified"], "missing bias diagnostic")
    rows = [t for t in extra["results"] if t["method"] == "all"]
    cases = r["guard"]["blocked"]
    fig, label = new(
        "파지를 확인하지 못한 뒤의 운반 여부",
        "기하 제어와 무작위 학습 PPO 5개를 함께 집계했습니다. 보호를 켠 실행과 끈 실행은 물리 조건이 같습니다.",
    )
    label(0.045, 0.788, "고장 지령과 중단 시점", 15, True)
    label(0.535, 0.788, "출발 위치를 잘못 읽었을 때", 15, True)
    label(
        0.045,
        0.722,
        "각 조건 768회  ·  회색 눈금은 고장 지령, 녹색 점은 중단 시점",
        11,
        False,
        MUTED,
    )
    label(
        0.535,
        0.722,
        "파지 미확인 후 수평 운반을 시작한 횟수  ·  각 조건 1,536회",
        11,
        False,
        MUTED,
    )
    ax = fig.add_axes([0.163, 0.22, 0.302, 0.44])
    names = {
        "miss": "닫지 않음",
        "short": "인양 부족",
        "lift_slip": "인양 중 유실",
        "slip": "운반 중 유실",
        "lower_slip": "하강 중 유실",
    }
    arm = sorted(
        [z for z in cases if z["fault"] != "none"], key=lambda z: z["stop_tick_first"]
    )
    ax.set_xlim(0, 4.62)
    ax.set_ylim(-0.65, 4.7)
    for i, z in enumerate(arm):
        y = 4 - i
        first = z["stop_tick_first"] / 120
        last = z["stop_tick_last"] / 120
        ax.plot([z["requested_tick"] / 120, first], [y, y], color=GRAY, lw=1.5)
        ax.plot(z["requested_tick"] / 120, y, marker="|", ms=12, color=GRAY, mew=2.2)
        ax.plot([first, last], [y, y], color=GREEN, lw=5, solid_capstyle="round")
        ax.plot(first, y, color=GREEN, marker="o", ms=7)
        caption = f"{first:.2f}초" if last == first else f"{first:.2f}~{last:.2f}초"
        text(ax, last + 0.12, y, caption, color=GREEN, bold=True)
    ax.set_yticks(range(4, -1, -1), [names[z["fault"]] for z in arm])
    ax.set_xticks(range(5), [f"{n}초" for n in range(5)])
    grid(ax, "x")
    ax = fig.add_axes([0.612, 0.22, 0.306, 0.44])
    maximum = max(z["off_start_if_unconfirmed"] for z in rows)
    scale = max(100, 100 * int(np.ceil(maximum / 100)))
    for j, z in enumerate(rows):
        for i, (k, c) in enumerate([("off", ORANGE), ("on", GREEN)]):
            y = 2 - j + 0.15 - 0.3 * i
            v = z[k + "_start_if_unconfirmed"]
            ax.barh(y, v, color=c, height=0.185)
            text(ax, v + 0.024 * scale, y, f"{v:,}건", color=c, bold=True, size=11)
    ax.set_xlim(0, scale * 1.19)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0], [f"+{n['bias_mm']} mm" for n in rows])
    ax.set_xticks(
        np.linspace(0, scale, 5), [f"{v:,.0f}" for v in np.linspace(0, scale, 5)]
    )
    grid(ax, "x")
    label(0.80, 0.647, "보호 끔", 11, True, ORANGE)
    label(0.874, 0.647, "보호 켬", 11, True, GREEN)
    severe = max(rows, key=lambda row: row["bias_mm"])
    finish(
        fig,
        label,
        "오른쪽은 닫을 때 파지에 실패한 경우를 셉니다. 운반 시작 시점의 빈손 출발은 "
        f"{severe['bias_mm']} mm에서 보호 끔 {severe['off_empty_start']:,}건, 켬 {severe['on_empty_start']:,}건입니다.",
        "domain_guard",
    )


if __name__ == "__main__":
    data = get(DATA / "domain_summary.json")
    require(data["verified"], "unverified data")
    comparison(data)
    factors(data)
    stop_plot(data)
