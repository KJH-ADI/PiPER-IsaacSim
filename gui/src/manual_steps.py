"""V4.2: one confirmed step or one confirmed seven-stage cycle."""
import time
import struct
import numpy as np
from core import FLOW, HOME, OPEN_MM, estimate, preflight, MAX_CUBE_YAW, yaw_distance
from pose_file import KEYS
from hardware.device import Left, require, cube_grip, cube_width, GripUnconfirmed, hold_result
from env import W

from hardware.device import MOVE_J_SPEEDS as WORK_SPEEDS, LONG_SPEEDS


def move_speed(step, base, long_pct, *, returning=False, repeat_goal=False):
    require(type(base) is int and base in WORK_SPEEDS, "작업 속도 설정 오류")
    require(type(long_pct) is int and long_pct in LONG_SPEEDS, "긴 이동 속도 설정 오류")
    if repeat_goal:
        require(step == 0 and long_pct == 1 and not returning, "반복 송신은 검증 접근 1% 전용")
        return 1
    if returning or step in (0, len(FLOW)-1):
        return long_pct
    return base if isinstance(FLOW[step], int) else 1


STAGES = ("큐브 위 접근", "집는 위치로 하강", "그리퍼 닫기", "큐브 들어 올리기",
          "상자 위 이동", "상자 위에서 그리퍼 열기", "준비 자세 복귀")


def endpoints(goals, step):
    src = next((goals[a] for a in reversed(FLOW[:step]) if isinstance(a, int)), HOME)
    a = FLOW[step]
    return src, goals[a] if isinstance(a, int) else src, "arm" if isinstance(a, int) else a


def check_scene(points, stats, report=None):
    if not stats.get("table_ok"):
        return "작업대 깊이 확인 필요"
    if stats.get("bias") is not None and report is None:
        return "깊이 보정 추정값 · 실측 XY로 자동 검증 10회 필요"
    if len(points) != 1 or stats.get("pending") or stats.get("inside") != [True]:
        return "작업 영역 내 큐브 1개만 허용 · 가림 확인"
    if stats.get("votes", [0])[0] < 4:
        return "인식 4장 이상 필요"
    if not np.isfinite(points).all() or abs(points[0, 2]) > MAX_CUBE_YAW:
        return f"큐브 회전 ±{MAX_CUBE_YAW:g}° 범위 확인"
    if report is not None:
        from verify_pose import MAX_DEVIATION_MM
        if (report["reasons"] or report["valid"] != 10 or not report["deviation_ok"]
                or not report["max_absolute_error_mm"] <= MAX_DEVIATION_MM
                or "approach_model" not in report):
            return "실측 검증 미통과"
        if (stats["labels"] != report["samples"][0]["labels"]
                or (stats["bias"] is not None) != report["depth_corrected"]
                or np.linalg.norm(points[0,:2]*1000-report["reference_mm"]) > MAX_DEVIATION_MM
                or np.linalg.norm(points[0,:2]*1000-report["center_mm"]) > 2
                or yaw_distance(points[0,2], report["yaw_deg"]) > 3):
            return "검증한 대상 또는 위치 변경 · 재검증 필요"
    return ""


def execute_step(arm, goals, step, permit, *, returning=False, repeat_goal=False, pct=1, long_pct=1):
    """No motion on a failed start check. Left.execute monitors the transaction."""
    src, dst, action = endpoints(goals, step)
    if returning:
        require(step == 1, "복귀 단계 오류")
        dst = HOME
    loaded = 3 <= step <= 5
    q, width = arm.stationary()
    require(max(abs(q-src)) <= .2, "실측 시작 자세 불일치")
    if loaded:
        require(not getattr(arm, "grip_block", ""), "파지 재확인 필요")
        _, width, effort, _, _ = arm.read(stationary=True)
        require(cube_grip(width, effort), "파지 상태 확인 실패")
    else:
        require(abs(width-OPEN_MM) <= .6, "열림 폭 확인 실패")
    require(permit(), "제어권 변경 · 송신 차단")
    actual = move_speed(step, pct, long_pct, returning=returning, repeat_goal=repeat_goal)
    arm.execute(src, dst, width, actual, action, loaded, task_b=action == "arm",
                repeat_goal=repeat_goal)
    try:
        if (step == len(FLOW)-1 or returning) and np.array_equal(dst, HOME):
            q, width = arm.stationary(home_arrival=True)
        else:
            q, width = arm.stationary()
        require(max(abs(q-dst)) <= .2, "도착 자세 불일치")
        if 2 <= step < 5:
            _, width, effort, _, _ = arm.read(stationary=True)
            if step == 2 and not cube_grip(width, effort) and cube_width(width) and abs(effort) < 440:
                if not getattr(arm, "grip_block", ""):
                    arm.grip_block = f"최종 확인 effort {effort} · 인양 보류"
                return q, width
            require(cube_grip(width, effort), "파지 유지 실패")
        else:
            require(abs(width-OPEN_MM) <= .6, "열림 확인 실패")
        return q, width
    except GripUnconfirmed:
        raise
    except Exception:
        arm.halt()
        raise


class ManualSteps:
    def recheck_hold(self):
        if self.busy or self.step != 3 or not self.recheck.isEnabled():
            return
        arm = self.arm
        src = self.approved_goals[1].copy()
        initial = self.widthmm

        def run():
            samples = []
            last = -1
            for _ in range(15):
                time.sleep(.02)
                q, width, effort, _, _ = arm.read(stationary=True)
                require(arm.gripper_stamp > last, "그리퍼 피드백 갱신 확인 필요")
                last = arm.gripper_stamp
                require(max(abs(q-src)) <= .2 and abs(width-initial) < .4,
                        "파지 위치 변화 · 인양 보류")
                samples.append((width, effort))
            return hold_result(samples), samples

        def done(result):
            reason, samples = result
            if self.arm is not arm or self.step != 3:
                return
            arm.grip_block = reason
            self.note(reason or "유지 신호 15회 확인 · 인양은 별도 확인")
            self.j3_result.setText(f"파지 재확인 · 폭 {samples[-1][0]:.2f} mm · effort {samples[-1][1]} · 이동 없음")
        self.job("파지 재확인 · 수신만 진행", run, done)

    def manual_reason(self):
        if not self.poses or self.preview_rows is not None:
            return "촬영 → 인식 → 자세 계산"
        if self.sim_step:
            return "모의 화면 · 실물 작업 잠금"
        if self.session_readonly or not isinstance(self.arm, Left) or self.arm.limits is None:
            return "실물 제어 준비 필요"
        if self.sharing or self.child or self.locked or self.arm.stop.is_set():
            return "송신 잠금"
        if getattr(self.arm, "grip_block", ""):
            return self.arm.grip_block
        if self.live:
            return "촬영본 보기로 전환"
        if self.approved_goals is None or not np.array_equal(self.goals, self.approved_goals):
            return "수정한 목표 · 다시 계산 필요"
        if self.verified_trial:
            arm, report = self.verified_trial
            if (arm is not self.arm or not np.array_equal(arm.limits, report["limits"])
                    or not np.array_equal(self.goals, [report["target_deg"][k] for k in KEYS])):
                return "검증 조건 변경 · 재검증 필요"
            return check_scene(self.points, self.vision_stats, report)
        return check_scene(self.points, self.vision_stats)

    def manual_sync(self):
        pct = self.work_speed.currentData()
        long_pct = self.long_speed.currentData()
        returning = bool(self.verified_trial and self.step == 1)
        repeat = bool(self.verified_trial and self.step == 0 and self.repeat_goal.isChecked())
        speed_text = f"긴 이동 {long_pct}% · 짧은 이동 {pct}%"
        if self.step < len(FLOW) and isinstance(FLOW[self.step], int):
            actual = move_speed(self.step, pct, long_pct, returning=returning, repeat_goal=repeat)
            speed_text = f"이번 이동 {actual}% · {speed_text}"
        blocked = self.busy or self.locked or bool(self.child) or self.preview_rows is not None
        reason = self.manual_reason()
        if self.step == len(FLOW):
            reason = "복귀 완료 · 왼쪽 위 ‘다음 큐브 · 재촬영’ 선택"
        reasons = [reason] if reason else []
        if self.sim_step and self.poses:
            reasons = ["모의 종료 필요"]
            scene = check_scene(self.points, self.vision_stats, self.verified_trial[1] if self.verified_trial else None)
            if scene:
                reasons.append(scene)
        if self.busy:
            reasons.insert(0, "작업 중")
        message = "  /  ".join(reasons) or "단계별 확인 후 실행"
        self.control_hint.setVisible(bool(self.arm and self.poses))
        self.control_hint.setText(("실물 잠금" if reasons else "실물 대기") +
                                  f"  |  {speed_text}  ·  " + message)
        self.control_hint.setStyleSheet("color:#ffbe79" if reasons else "")
        waiting = self.step == 3 and bool(getattr(self.arm, "grip_block", ""))
        self.recheck.setVisible(waiting)
        self.recheck.setEnabled(waiting and not blocked and not self.sharing
                                and not self.arm.stop.is_set() and not self.session_readonly)
        self.manual.setEnabled(not blocked and not reason)
        self.cycle_button.setEnabled(not blocked and not reason and self.step == 0 and not self.verified_trial)
        self.cycle_button.setToolTip("접근 검증 전용 · 자동 실행 불가" if self.verified_trial else
                                     reason or "한 번 확인 후 집기부터 준비 자세 복귀까지 실행")
        self.manual.setText("실물  " + (f"{self.step+1}/{len(FLOW)}  {STAGES[self.step]}" if self.step < len(FLOW) else "완료"))
        if self.verified_trial and self.step < len(FLOW):
            self.manual.setText("실물 · 준비 자세 복귀" if self.step else "실물 · 큐브 위 접근")
            self.edit.setEnabled(False)
        self.manual.setToolTip(message + f" · {speed_text}")
        self.sim_reset.setVisible(bool(self.sim_step))
        self.sim_reset.setEnabled(not blocked)
        self.rehearse.setEnabled(bool(self.poses) and not blocked and self.step == 0)
        self.rehearse.setText(f"모의  {self.sim_step+1}/{len(FLOW)}  {STAGES[self.sim_step]}" if self.sim_step < len(FLOW) else "모의 초기화")
        if self.poses:
            self.legend.setText(reason or f"실물 {speed_text}")
            if not blocked:
                self.status.setText(reason or self.manual.text())
        if self.sim_step:
            for control in (self.ready, self.arm_only, self.jawprep, self.query, self.off_button,
                            self.transfer, self.edit, self.speed):
                control.setEnabled(False)
        if self.step:
            self.transfer.setEnabled(False)
            self.switch.setEnabled(False)
            self.video.setEnabled(False)
            if self.verified_trial:
                self.progress.setText("접근 완료 · 복귀 대기" if self.step == 1 else "복귀 완료")
            else:
                self.progress.setText(f"실물 완료  {self.step} / {len(FLOW)}")

    def end_simulation(self):
        self.cancel_playback()
        self.sim_step = 0
        self.view.simulation = None
        self.sync()

    def simulate_next(self):
        if not self.rehearse.isEnabled() or self.step or not self.poses:
            return
        if self.sim_step == len(FLOW):
            self.end_simulation()
            return
        i = self.sim_step
        _, dst, _ = endpoints(self.goals, i)
        self.sim_step += 1
        self.sync()
        self.view.simulation = (dst.copy(), 25 if 2 <= i < 5 else OPEN_MM, 2 <= i < 5, i >= 5)
        self.view.update()
        self.note(f"모의 {i+1}/{len(FLOW)} · {STAGES[i]} · 실물 송신 없음")
        self.status.setText("모의 미리보기 · 실물 송신 없음")

    def manual_next(self, *, automatic=False, continuation=None):
        if automatic and (self.verified_trial or (continuation is None and self.step != 0)):
            self.note("자동 실행은 일반 작업 첫 단계에서만 가능")
            return
        if self.busy or self.step >= len(FLOW) or self.manual_reason() or not self.permit():
            self.note("실물 단계 차단 · 조건 확인")
            return
        i, arm = self.step, self.arm
        pct = self.work_speed.currentData()
        long_pct = self.long_speed.currentData()
        goals = self.approved_goals.copy()
        if continuation is not None:
            prev_arm, expected, speed, targets, limits = continuation
            if (not automatic or prev_arm is not arm or i != expected or (pct, long_pct) != speed
                    or not np.array_equal(targets, goals) or not np.array_equal(limits, arm.limits)):
                self.note("자동 실행 종료 · 작업 조건 변경")
                return
        limits = arm.limits.copy()
        src, dst, action = endpoints(goals, i)
        trial = self.verified_trial
        report = trial[1] if trial else None
        returning = bool(trial and i == 1)
        repeat = bool(trial and i == 0 and self.repeat_goal.isChecked())
        actual = move_speed(i, pct, long_pct, returning=returning, repeat_goal=repeat)
        if returning:
            dst = HOME
        title = ("검증 복귀" if returning else "검증 접근") if trial else f"{i+1}/{len(FLOW)} · {STAGES[i]}"
        text = f"실물 왼팔 {title}\n"
        if trial:
            text += f"실측 XY {report['reference_mm']} mm · 하강 및 파지 없음\n"
        if action == "arm":
            text += ("동일 목표 반복 송신 · 실물 미검증 · 경로 이탈 시 비상정지 후 팔이 내려갈 수 있습니다.\n"
                     if repeat else "목표 1회 송신\n")
            text += f"MOVE J {actual}% · J1–J6 (°)\n" + "  ".join(f"{v:.2f}" for v in dst)
        else:
            text += "그리퍼를 닫습니다." if action == "close" else "상자 위에서 하강 없이 그리퍼를 37 mm로 엽니다."
        try:
            current = arm.read_joints()
        except RuntimeError as exc:
            self.note(f"실물 확인 차단 · {exc}")
            return
        text += (f"\nJ3 실측 {current[2]:+.3f}° → 목표 {dst[2]:+.3f}°"
                 f"  |  상한 {arm.limits[2,1]:g}°")
        if action == "arm":
            text += "\n이동 중 J3 상한 단독 초과는 경고만 표시합니다. 관절별 범위·역행 검사는 유지합니다. 관절 간 진행률은 비교하지 않습니다."
        if automatic:
            title = "자동 " + title
            text = (f"실물 왼팔 · {self.vision_stats['labels'][0]} 큐브 1개 · 회전 {self.points[0,2]:+.1f}°\n"
                    f"접근·복귀 {long_pct}% · 하강·인양·상자 이동 {pct}%\n"
                    + " → ".join(STAGES)
                    + "\n추가 확인 없이 7단계를 실행합니다. 파지 확인 실패 시 인양하지 않습니다."
                    + "\n공간을 비우고 작업 종료까지 지켜보세요.")
        elif i == 0 and not trial:
            text += "\n이번 단계는 큐브 위에서 정지합니다. 하강은 별도 확인이 필요합니다."
        if actual > 10:
            text += f"\n주의 · 긴 이동 {actual}%는 기존 기본값 10%를 초과합니다. 이 속도에서 실물 검증되지 않았습니다."
        text += "\n실물 검증 전입니다. 대상과 고정 상자 위치, 파지 상태, 이동 공간 및 물리 비상정지를 확인했습니까?"
        if continuation is None and W.QMessageBox.question(
                self, "실물 자동 1회 실행" if automatic else "실물 한 단계 실행", text,
                                  W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No) != W.QMessageBox.Yes:
            return
        if self.busy or self.verified_trial is not trial or not np.array_equal(arm.limits, limits) or self.work_speed.currentData() != pct or self.long_speed.currentData() != long_pct or self.arm is not arm or self.step != i or self.manual_reason() or not np.array_equal(goals, self.approved_goals) or not self.permit():
            self.note("상태 변경 · 실행 취소")
            return
        self.sim_step = 0
        self.view.carried, self.view.placed = 3 <= i <= 5, i >= 6
        def run():
            if trial:
                from verify_pose import approach_check
                approach_check(arm.stationary()[0], dst, arm.limits)
            if i == 0:
                preflight(dict(zip(KEYS, goals)), arm.limits)
                data = self.snapshot()
                stats = {}
                points = estimate(*data, depth_first=True, stats=stats)
                reason = check_scene(points, stats, report)
                require(not reason, reason)
                require(stats["labels"] == self.vision_stats["labels"]
                        and np.linalg.norm(points[0,:2]-self.points[0,:2]) <= .002
                        and yaw_distance(points[0,2], self.points[0,2]) <= 3,
                        "대상 변경 · 다시 촬영하세요")
            arm.goal_batches = 0
            arm.trace = []
            upper = arm.limits[2, 1]
            capture = []
            outcome = "중단"
            arm.joint_buffer.j3_capture = capture
            try:
                result = execute_step(arm, goals, i, self.permit, returning=returning, repeat_goal=repeat, pct=pct, long_pct=long_pct)
                if action == "close":
                    outcome = "폭 안정 · 인양 보류" if getattr(arm, "grip_block", "") else "파지 확인"
                else:
                    outcome = "도착 확인"
                return result
            except GripUnconfirmed:
                outcome = "접촉 후 대기"
                raise
            finally:
                arm.joint_buffer.j3_capture = None
                samples = [(t, struct.unpack_from(">i", raw)[0]) for t, raw in capture.copy()]
                name = f"manual_{time.time_ns()}_{i+1}"
                summary = f"실물 {title} {outcome}  |  J3 원본 없음"
                if samples:
                    values = np.array([v for _, v in samples]) / 1000
                    summary = (f"실물 {title} {outcome}  |  J3 최대 {max(values):+.3f}°"
                               f"  ·  상한 {upper:g}° 초과 {sum(values > upper)}/{len(values)}개"
                               f"  ·  마지막 {values[-1]:+.3f}°")
                    try:
                        np.savetxt(self.logdir / f"{name}_j3.csv", samples,
                                   fmt="%.9f,%d", header="monotonic_s,J3_mdeg", comments="")
                    except OSError:
                        summary += " · J3 저장 실패"
                if action == "close" and arm.trace:
                    summary += f" · 폭 {arm.trace[-1][7]:.3f} mm · effort {arm.trace[-1][8]}"
                if repeat:
                    summary += f" · 목표 전송 {arm.goal_batches}회"
                self.verification.emit(summary)
                if arm.trace:
                    try:
                        np.savetxt(self.logdir / f"{name}.csv",
                                   arm.trace, delimiter=",",
                                   header="monotonic_s,J1,J2,J3,J4,J5,J6,width_mm,effort,status")
                    except OSError as exc:
                        self.preparing.emit(f"관절 기록 저장 실패 · {exc}")

        def arrived(result):
            self.q, self.widthmm = result
            self.step = len(FLOW) if returning else i+1
            if self.step == len(FLOW) and getattr(arm, "home_j2_min", 0) < 0:
                self.note(f"복귀 경고 · J2 최소 {arm.home_j2_min:+.3f}° · 원본 유지")
            self.view.carried, self.view.placed = 2 <= i < 5, i >= 5
            if i == 2 and getattr(arm, "grip_block", ""):
                self.view.carried = False
                self.note(arm.grip_block)
                return
            self.note(f"실물 {title} 확인 · 오차 {max(abs(self.q-dst)):.3f}° · 폭 {self.widthmm:.1f} mm")
            if automatic:
                if self.step == len(FLOW):
                    self.note("실물 자동 1회 완료 · 준비 자세 복귀 · 다음 촬영 대기")
                else:
                    self.manual_next(automatic=True, continuation=(arm, i+1, (pct, long_pct), goals, limits))
        if action == "arm":
            self.note(f"실물 작업 MOVE J {actual}% · " + ("반복 송신 선택" if repeat else "단일 송신 선택"))
        self.job(f"실물 {title} 확인 중", run, arrived)
