"""Operator-triggered preparation. No device creation or automatic retry."""

from hardware.device import require, MOVE_J_SPEEDS
from piper_a.settings import HOME, OPEN_MM
from piper_a.checks import validate, bin_walls, scene
import numpy as np


def prepare_empty(arm, pct, report, *, width_only=False, arm_only=False):
    require(arm.limits is not None and pct in MOVE_J_SPEEDS, "상태 및 제한 조회 필요")
    q, w = arm.stationary()
    at_home = max(abs(q - HOME)) <= 0.2
    at_center = max(abs(q)) <= 0.2
    ready_width = abs(w - OPEN_MM) <= 0.6
    require(-0.10 <= w <= 70, "현재 폭 오류")
    if width_only:
        require(
            at_center or at_home, "빈 그리퍼 폭 조절은 센터 또는 준비 자세에서만 가능"
        )
    if arm_only:
        require(
            not width_only and (at_center or at_home), "준비 자세만 · 센터 출발 필요"
        )
        require(ready_width, "그리퍼 폭 37 mm 확인 필요 · 빈 그리퍼 조절은 별도 버튼")
    move = not width_only and not at_home
    single = move and at_center
    if move:
        require(pct in (1, 2, 3, 5), "준비 이동은 최대 5%로 설정하세요")
    if move or not ready_width:
        validate([q, HOME if move else q], arm.limits, transit=True, opening=OPEN_MM)
    if single:
        # Check combinations of J1 and J5 positions even when one leads.
        grid = np.array(
            [
                [j1, *q[1:4], j5, q[5]]
                for j1 in np.linspace(q[0], HOME[0], 17)
                for j5 in np.linspace(q[4], HOME[4], 77)
            ]
        )
        grid[-1] = HOME
        validate([q, HOME], arm.limits, transit=True, opening=OPEN_MM, samples=grid)
    if not ready_width:
        walls = bin_walls()
        start = max(0.0, w)
        for width in np.linspace(
            start, OPEN_MM, int(np.ceil(abs(OPEN_MM - start))) + 1
        ):
            gap, z = scene.check(
                q, q, samples=[q], walls=walls, half_width=width / 2000
            )
            require(gap > 0.004 and z + 0.009 > 0.055, "그리퍼 여유 공간 부족")
        report(f"빈 그리퍼 {w:.2f} → {OPEN_MM:g} mm 조절 중")
        arm.execute(q, q, w, 1, "open", False)
    actual, width = arm.stationary()
    require(
        max(abs(actual - q)) <= 0.2 and abs(width - OPEN_MM) <= 0.6,
        "그리퍼 폭 또는 팔 정지 확인 실패",
    )
    if move:
        report(f"폭 {width:.1f} mm 확인 · 준비 자세 MOVE J {pct}%")
        arm.execute(q, HOME, width, pct, "arm", False, ready_only=single)
    final, width = arm.stationary()
    require(
        max(abs(final - (HOME if move else q))) <= 0.2 and abs(width - OPEN_MM) <= 0.6,
        "최종 자세 또는 그리퍼 폭 확인 실패",
    )
    return final, width
