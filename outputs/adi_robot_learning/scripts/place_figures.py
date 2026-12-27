"""Draw the two lab figures from verified public tables. No simulated or example scores."""

import argparse
import csv
import os
from pathlib import Path

from records import ROOT, get

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

FONTS = Path("/usr/share/fonts/opentype/noto")
DATA = ROOT / "research"
OUT = ROOT / "docs"
INK = "#122F37"
MUTED = "#455F67"
GRID = "#DCE5E6"
GREEN = "#006B58"
BLUE = "#365FAD"
ORANGE = "#B85912"
GRAY = "#596874"
COLORS = [GREEN, BLUE, ORANGE, GRAY]
KEYS = ["xy_yaw", "xy", "yaw", "fixed"]
NAMES = ["위치 + 방향", "위치만", "방향만", "고정"]
MARKERS = ["o", "s", "^", "D"]


def font(size, bold=False):
    family = "Bold" if bold else "Regular"
    return FontProperties(fname=str(FONTS / f"NotoSansCJK-{family}.ttc"), size=size)


def read(name):
    with (DATA / f"placement_{name}.csv").open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def new(title, description):
    fig = plt.figure(figsize=(15.8, 8.4), dpi=140, facecolor="white")

    def label(x, y, text, size=12, bold=False, col=INK, ha="left"):
        return fig.text(
            x, y, text, va="center", ha=ha, color=col, fontproperties=font(size, bold)
        )

    label(0.045, 0.942, title, 23, True)
    label(0.955, 0.94, "ADI Lab  /  PiPER    ·    Isaac Lab", 12, True, GREEN, "right")
    label(0.045, 0.878, description, 12, False, MUTED)
    return fig, label


def grid(ax, axis="y"):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.85)
    ax.tick_params(axis="both", length=0, pad=8, colors=MUTED)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font(11))


def finish(fig, label, note, name):
    label(0.045, 0.059, note, 11, False, MUTED)
    fig.canvas.draw()
    if any(not np.isfinite(o.get_window_extent().bounds).all() for o in fig.texts):
        raise ValueError("invalid label")
    target = OUT / (name + ".png")
    fig.savefig(target, facecolor="white", dpi=140)
    plt.close(fig)
    print(target)


def series(rows, k, seeds):
    result = np.empty((len(seeds), 9))
    for j, s in enumerate(seeds):
        subset = [r for r in rows if r["condition"] == k and int(r["seed"]) == s]
        subset.sort(key=lambda r: int(r["step"]))
        if [int(r["step"]) for r in subset] != list(range(0, 41, 5)):
            raise ValueError("incomplete development series")
        result[j] = [100 * int(r["dev_successes"]) / int(r["dev_n"]) for r in subset]
    return result


def chart_learning(ax, rows, seeds):
    for j, k in enumerate(KEYS):
        ys = series(rows, k, seeds)
        x = np.arange(0, 41, 5)
        c = COLORS[j]
        ax.fill_between(x, ys.min(0), ys.max(0), color=c, alpha=0.1, linewidth=0)
        ax.plot(
            x,
            ys.mean(0),
            lw=2.4,
            marker=MARKERS[j],
            markersize=6.5,
            color=c,
            markeredgewidth=1.1,
            markeredgecolor="white",
            zorder=6 - j,
            label=NAMES[j],
        )
    ax.set_xticks(np.arange(0, 41, 5))
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set(xlim=(-1.2, 41.4), ylim=(-3, 104))
    grid(ax)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.025, 1.006),
        ncol=4,
        prop=font(11),
        frameon=False,
        columnspacing=1.4,
        handlelength=1.65,
        handletextpad=0.5,
        borderpad=0,
    )
    ax.set_xlabel(
        "PPO 갱신 회차    ·    1회당 훈련 128건",
        labelpad=13,
        fontproperties=font(11),
        color=MUTED,
    )


def rates(ax, rates_by_key, keys, names, colors):
    ticks = list(range(len(keys)))
    for y, (k, c) in enumerate(zip(keys, colors)):
        rate = rates_by_key[k]
        v = float(rate["mean_pct"])
        each = 100 * np.asarray(rate["by_seed"]) / rate["n"]
        if not np.isclose(each.mean(), v):
            raise ValueError("mean error")
        ax.barh(y, v, height=0.5, color=c, alpha=0.22, edgecolor="none")
        ax.plot([0, v], [y, y], color=c, linewidth=1.5, zorder=2)
        ax.scatter(
            each,
            y + np.linspace(-0.145, 0.145, len(each)),
            color="white",
            edgecolors=c,
            linewidths=1.3,
            s=33,
            zorder=4,
        )
        ax.text(
            123,
            y,
            f"{v:.1f}%",
            color=c,
            ha="right",
            va="center",
            fontproperties=font(13, True),
        )
    ax.set_yticks(ticks, names)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set(xlim=(-2.5, 124), ylim=(len(keys) - 0.48, -0.52))
    grid(ax, "x")


def primary(report):
    fig, label = new(
        "큐브의 위치와 방향을 함께 바꿔 학습한 효과",
        "한 변 40 mm  ·  X ±40 mm, Y ±45 mm, 수직축 회전 ±40°  ·  모델당 5,120회 훈련  ·  학습 시드 5개  ·  정확한 상태 관측",
    )
    label(0.045, 0.788, "개발 배치 128개에서의 학습 과정", 16, True)
    label(0.536, 0.788, "새 자세 384개에서의 이송 성공률", 16, True)
    label(
        0.536,
        0.727,
        "오른쪽 숫자는 평균, 빈 점은 각 학습 시드의 결과",
        11,
        False,
        MUTED,
    )
    chart_learning(
        fig.add_axes([0.091, 0.226, 0.372, 0.445]),
        read("learning"),
        report["plan"]["seeds"],
    )
    ax = fig.add_axes([0.638, 0.214, 0.32, 0.465])
    rates(
        ax,
        report["rates"],
        KEYS + ["initial", "geometry"],
        NAMES + ["학습 전", "기하 제어"],
        COLORS + [GRAY, GRAY],
    )
    ax.axhline(3.5, color=GRID, lw=1.1, ls="--")
    diff = report["contrasts"]["full_minus_fixed"]
    label(
        0.536,
        0.121,
        f"동시 무작위화와 고정 학습의 차이   {diff['delta_pp']:+.1f}%p",
        13,
        True,
        GREEN,
    )
    finish(
        fig,
        label,
        "선은 시드 평균, 음영은 최솟값부터 최댓값까지입니다. 개발 배치는 저장점 선택용이며, 별도 시험에서는 모든 모델에 같은 자세를 사용했습니다.",
        "learning",
    )


def sensitivity(report, edges):
    fig, label = new(
        "큐브의 회전과 관측 오차가 이송에 미치는 영향",
        "왼쪽은 미사용 시험을 기준별로 다시 채점한 결과입니다. 오른쪽은 작업 범위의 가장자리에서 관측값에 오차를 준 별도 물리 실험입니다.",
    )
    label(0.045, 0.788, "위치만 학습한 PPO의 초기 회전별 결과", 16, True)
    label(0.537, 0.788, "위치와 방향을 함께 학습한 PPO", 16, True)
    label(
        0.537,
        0.727,
        "가장자리 16곳 × 회전 8가지   ·   오차는 X·Y 각 축 및 회전의 크기",
        11,
        False,
        MUTED,
    )
    rows = [
        r
        for r in read("gap_angles")
        if r["condition"] == "xy" and r["method"] == "policy"
    ]
    ax = fig.add_axes([0.09, 0.225, 0.38, 0.445])
    x = np.arange(4)
    groups = [[r for r in rows if int(r["min_deg"]) == 10 * j] for j in x]
    denom = [sum(int(r["n"]) for r in g) for g in groups]
    if sum(denom) != len(report["plan"]["seeds"]) * 384:
        raise ValueError("angle sample size")
    for i, (k, name, c) in enumerate(
        [
            ("original", "기본 판정", BLUE),
            ("diagonal", "대각 파지 허용", ORANGE),
            ("settled", "최종 정착만", GREEN),
        ]
    ):
        v = [100 * sum(int(r[k]) for r in g) / n for g, n in zip(groups, denom)]
        ax.bar(
            x + (i - 1) * 0.254, v, width=0.225, label=name, color=c, edgecolor="none"
        )
        for j, pct in enumerate(v):
            ax.text(
                x[j] + (i - 1) * 0.254,
                pct + 1,
                "100" if pct == 100 else f"{pct:.1f}",
                fontproperties=font(9, True),
                va="bottom",
                ha="center",
                color=c,
            )
    ax.set_xticks(
        x, [f"{i * 10}–{i * 10 + 10}°\n{n // 5}개" for i, n in enumerate(denom)]
    )
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set(ylim=(0, 110))
    grid(ax)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.025, 1.006),
        ncol=3,
        prop=font(11),
        frameon=False,
        columnspacing=1.1,
        handlelength=1.3,
        handletextpad=0.5,
        borderpad=0,
    )
    ax.set_xlabel(
        "초기 회전의 절댓값과 시드당 자세 수",
        fontproperties=font(11),
        color=MUTED,
        labelpad=9,
    )
    order = ["xy_yaw", "xy5", "yaw5", "both5", "both10", "both20"]
    inputs = {}
    for k in order:
        v = edges["totals"][k]
        inputs[k] = dict(
            mean_pct=100 * v["success"] / v["n"], n=128, by_seed=v["by_seed"]
        )
    rates(
        fig.add_axes([0.657, 0.215, 0.298, 0.465]),
        inputs,
        order,
        [
            "정확한 입력",
            "위치만 5 mm",
            "회전만 5°",
            "5 mm · 5°",
            "10 mm · 10°",
            "20 mm · 20°",
        ],
        [GREEN, BLUE, BLUE, ORANGE, ORANGE, ORANGE],
    )
    label(
        0.537,
        0.13,
        "숫자는 이송 통과율의 평균, 빈 점은 시드별 결과입니다.",
        11,
        False,
        MUTED,
    )
    finish(
        fig,
        label,
        "대각 파지 허용 시 최대 폭만 54 mm에서 58.57 mm로 바꿨습니다. 정착만으로는 운반·분리 성공을 판정할 수 없습니다. 오른쪽의 오차는 실측값이 아닙니다.",
        "sensitivity",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", action="store_true")
    args = p.parse_args()
    record = get(DATA / "placement_summary.json", {})
    if not record.get("verified"):
        raise ValueError("finish the study and its checks first")
    primary(record)
    if not args.primary:
        supplement = get(DATA / "placement_edges.json", {})
        if not supplement.get("verified"):
            raise ValueError("check edge results first")
        sensitivity(record, supplement)
