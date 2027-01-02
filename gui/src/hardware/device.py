"""Left PiPER only. Read-only until an explicit operator action. No drive enable, reset or automatic retry."""

import fcntl
import os
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from hardware.feedback import JOINT_IDS, JointBuffer, joint_sample
from pathlib import Path
import numpy as np
from piper_a.settings import CONFIG, OPEN_MM, HOME

clock = time.monotonic
MOVE_J_SPEEDS = (1, 2, 3, 5)
LONG_SPEEDS = (1, 2, 3, 4, 5, 6, 10, 20)
DEFAULT_MOVE_J = 5
HOME_J2_WARNING_DEG = 0.5


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class GripUnconfirmed(RuntimeError):
    """Close target has been arrested. Do not proceed to lift."""


CUBE_MM = float(CONFIG["side_mm"])
MIN_CUBE_WIDTH = CUBE_MM - 2.2


def cube_width(width):
    # Provisional lower bound from the observed 22.89 mm grasp.
    return MIN_CUBE_WIDTH <= width < CUBE_MM + 2.5


def cube_grip(width, effort):
    return cube_width(width) and -440 < effort < -20


def hold_result(samples):
    """Classify stationary contact separately from permission to lift."""
    widths, efforts = np.asarray(samples, float).T
    if len(widths) < 15 or np.ptp(widths) >= .4 or not all(map(cube_width, widths)):
        raise GripUnconfirmed("접촉 후 폭 불안정 · 인양 차단")
    passed = np.array([cube_grip(w, e) for w, e in samples])
    # One earlier low-torque reading may recover. Never disregard overload,
    # loss of closing torque, a trailing miss or a width excursion.
    recovered = (len(samples) == 15 and passed.sum() == 14 and passed[-5:].all()
                 and np.all((-440 < efforts) & (efforts < 0)))
    if passed.all() or recovered:
        return ""
    return (f"폭 안정 {np.median(widths):.2f} mm · 유지 effort 중앙값 "
            f"{np.median(efforts):.0f} · 기준 충족 {passed.sum()}/{len(samples)} · 인양 보류")


class Camera:
    def __init__(self):
        self.buf = deque(maxlen=10)
        self.end = threading.Event()
        self.error = ""
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        pipe = None
        try:
            import pyrealsense2 as rs

            serial = os.environ.get("PIPER_WRIST_SERIAL")
            if not serial:
                raise RuntimeError("PIPER_WRIST_SERIAL required")
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            pipe = rs.pipeline()
            pr = pipe.start(cfg)
            dev = pr.get_device()
            require(
                dev.get_info(rs.camera_info.serial_number) == serial
                and "D435" in dev.get_info(rs.camera_info.name),
                "D435 장치 불일치",
            )
            align = rs.align(rs.stream.color)
            prev = None
            while not self.end.is_set():
                frames = pipe.wait_for_frames(1500)
                c, d = frames.get_color_frame(), frames.get_depth_frame()
                if not c or not d:
                    continue
                if prev and any(
                    a.get_frame_number() <= b.get_frame_number()
                    or not 0 < a.get_timestamp() - b.get_timestamp() < 300
                    for a, b in zip((c, d), prev)
                ):
                    self.buf.clear()
                prev = (c, d)
                if (
                    c.get_frame_timestamp_domain() != d.get_frame_timestamp_domain()
                    or abs(c.get_timestamp() - d.get_timestamp()) > 33.4
                ):
                    continue
                depth = align.process(frames).get_depth_frame()
                if not depth:
                    continue
                k = c.profile.as_video_stream_profile().intrinsics
                K = np.array([k.fx, k.fy, k.ppx, k.ppy])
                require(
                    np.allclose(K, CONFIG["fx_fy_cx_cy"], atol=0.1, rtol=0),
                    "카메라 보정값 불일치",
                )
                self.buf.append(
                    (
                        clock(),
                        np.asarray(c.get_data()).copy(),
                        np.asarray(depth.get_data()).astype("f") * depth.get_units(),
                        K,
                    )
                )
        except Exception as e:
            self.error = str(e)
        finally:
            if pipe:
                try:
                    pipe.stop()
                except Exception:
                    pass

    def fresh(self):
        require(
            not self.error and self.buf and clock() - self.buf[-1][0] < 0.45,
            self.error or "손목 카메라 지연",
        )

    def burst(self):
        self.fresh()
        start = clock()
        while clock() - start < 1:
            frames = list(self.buf)[-5:]
            if (
                len(frames) == 5
                and frames[0][0] > start
                and frames[-1][0] - frames[0][0] < 0.3
            ):
                return (
                    np.stack([f[1] for f in frames]),
                    np.stack([f[2] for f in frames]),
                    frames[-1][3],
                )
            time.sleep(0.01)
        raise RuntimeError("새 RGB-D 5장 수집 실패")

    def close(self):
        self.end.set()
        self.thread.join(2)


class Buffer:
    class CAN_STATUS:
        SEND_MESSAGE_SUCCESS = object()

    def __init__(self):
        self.frames = []

    def SendCanMessage(self, k, data):
        self.frames.append((k, bytes(data)))
        return self.CAN_STATUS.SEND_MESSAGE_SUCCESS


class Encoder:
    """Use the lab's V3 SDK as a packet encoder. Reject SDK clamping and incomplete frame sets."""

    def __init__(self):
        from piper_sdk import C_PiperInterface_V3

        self.arm = C_PiperInterface_V3(
            "can0",
            can_auto_init=False,
            start_sdk_joint_limit=True,
            start_sdk_gripper_limit=True,
        )
        self.arm._arm_can = Buffer()

    def encode(self, method, *args):
        out = self.arm._arm_can.frames
        out.clear()
        getattr(self.arm, method)(*args)
        return out.copy()

    def teach_off(self):
        frames = self.encode("MotionCtrl_1", 0, 0, 0)
        require(frames == [(0x150, bytes(8))], "티칭 OFF 명령 형식 오류")
        return frames

    def mode_only(self, pct):
        require(type(pct) is int and pct in MOVE_J_SPEEDS, "속도 제한")
        mode = self.encode("ModeCtrl", 1, 1, pct, 0)
        require(
            mode == [(0x151, bytes([1, 1, pct, 0, 0, 0, 0, 0]))], "MOVE J 형식 오류"
        )
        return mode

    def goal(self, q, pct):
        require(type(pct) is int and pct in MOVE_J_SPEEDS, "속도 제한")
        q = np.asarray(q)
        require(q.shape == (6,) and np.isfinite(q).all(), "관절 목표 오류")
        vals = np.rint(q * 1000).astype(int).tolist()
        mode = self.mode_only(pct)
        frames = self.encode("JointCtrl", *vals)
        require(
            frames
            == [
                (0x155 + i, struct.pack(">ii", *vals[2 * i : 2 * i + 2]))
                for i in range(3)
            ],
            "SDK 관절 제한 또는 인코딩 오류",
        )
        return mode, frames

    def controller_b_goal(self, q, pct):
        """Capture the copied controller's output. Only Left.send owns the CAN socket."""
        from scripts.joint_control_window import JointControlWindow

        require(type(pct) is int and pct in LONG_SPEEDS, "속도 제한")
        q = np.asarray(q, dtype=float)
        require(q.shape == (6,) and np.isfinite(q).all(), "관절 목표 오류")
        vals = np.rint(q * 1000).astype(int).tolist()
        sink = self.arm._arm_can
        require(isinstance(sink, Buffer), "B 전용 메모리 버퍼 오류")
        sink.frames.clear()
        JointControlWindow.command_one(self.arm, vals, pct)
        frames = list(sink.frames)
        expected = [(0x151, bytes([1, 1, pct, 0, 0, 0, 0, 0]))]
        expected.extend(
            (0x155 + i, struct.pack(">ii", *vals[2 * i : 2 * i + 2])) for i in range(3)
        )
        require(frames == expected, "B 목표값 변경 또는 프레임 불일치")
        return frames[:1], frames[1:]

    def finger(self, width):
        require(0 <= width <= 70, "폭 제한")
        raw = round(width * 1000)
        frames = self.encode("GripperCtrl_V3", raw, 300, 1, 0)
        require(
            frames == [(0x159, struct.pack(">iHBB", raw, 300, 1, 0))],
            "그리퍼 인코딩 오류",
        )
        return frames


CAN = Path("/sys/class/net/can0")
SERIAL = os.environ.get("PIPER_CAN_SERIAL")


def identity():
    require(
        (CAN / "device/../serial").read_text().strip() == SERIAL,
        "왼팔 CAN 어댑터 불일치",
    )
    require(
        subprocess.run(
            ["pgrep", "-f", r"^(/[^ ]*/)?python[^ ]* .*[/](shared_ui|piper_ui)\.py"]
        ).returncode
        == 1,
        "PiPER Controller 실행 중",
    )


def tx():
    return int((CAN / "statistics/tx_packets").read_text())


READY = bytes([1, 0, 1, 0, 0, 0, 0, 0])


def mode_description(raw):
    ctrl = {0: "대기", 1: "CAN", 2: "티칭"}.get(raw[0], f"제어 {raw[0]:02X}")
    feed = {0: "P", 1: "J", 2: "L", 3: "C", 5: "CPV", 6: "MIT"}.get(raw[2], "?")
    teach = {0: "OFF", 1: "기록 중", 2: "기록 종료"}.get(raw[3], f"0x{raw[3]:02X}")
    return f"{ctrl} · MOVE {feed} · 티칭 {teach}"


def transition_block(raw):
    if raw[1] or raw[5:] != bytes(3):
        return f"정지 또는 오류 · {raw.hex()}"
    if raw[4]:
        return "목표 미도달 · 모드 전환 차단"
    if raw[3] not in (0, 2):
        return "티칭 기록·재생 상태를 현장에서 먼저 종료하세요"
    if raw[0] not in (0, 1, 2) or raw[2] not in (0, 1):
        return "지원하지 않는 제어 모드"
    return ""


def range_error(q, limits):
    issues = []
    for i, (v, (lo, hi, _)) in enumerate(zip(q, limits, strict=True), 1):
        if not lo <= v <= hi:
            issues.append(
                f"J{i} {v:+.3f}° (최소 {lo:g}°)"
                if v < lo
                else f"J{i} {v:+.3f}° (최대 {hi:g}°)"
            )
    return " · ".join(issues)


def controller_feedback(status):
    # V3 0x2A1 carries the controller state and the 16-bit error field.
    if len(status) != 8:
        return "로봇 상태 수신 불완전"
    state = {0: "정상 보고", 1: "비상정지", 4: "목표 각도 초과", 7: "충돌 보고"}.get(
        status[1], f"상태 0x{status[1]:02X}"
    )
    return f"로봇 {state} · 오류 코드 0x{status[6:].hex().upper()}"


class JointLimitFault(RuntimeError):
    """Preserve the rejected sample, not a later reading after stopping."""

    def __init__(self, q, limits, width, effort, status, times):
        self.sample = (q, width, effort, status[4], min(times))
        self.row = [clock(), *q, width, effort, status[4]]
        ages = ",".join(f"{1000 * (self.row[0] - t):.1f}" for t in times)
        super().__init__(
            f"GUI 실측 한계 초과 · {range_error(q, limits)} · {controller_feedback(status)} · "
            f"상태 {status.hex()} · J12/34/56 수신 후 경과(ms) {ages}"
        )


def home_j2_warning(q, status, limits):
    """Only an isolated J2 undershoot at a reported HOME arrival."""
    inside = (q >= limits[:, 0]) & (q <= limits[:, 1])
    return (status == 0 and limits[1, 0] == HOME[1] == 0
            and -HOME_J2_WARNING_DEG <= q[1] < 0 and np.count_nonzero(~inside) == 1
            and np.all(np.delete(np.abs(q - HOME), 1) <= 0.2))


class Left:
    def __init__(self, cam):
        identity()
        self.lockfile = open(f"/run/user/{os.getuid()}/piper-left-v1.lock", "w")
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.encoder = Encoder()
        self.cam = cam
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind(("can0",))
        self.sock.settimeout(0.05)
        self.latest = {}
        self.joint_buffer = JointBuffer()
        self.error = ""
        self.stop = threading.Event()
        self.shutdown = threading.Event()
        self.expected = tx()
        self.guard = threading.Lock()
        self.thread = threading.Thread(target=self.listen, daemon=True)
        self.thread.start()
        self.limits = None
        self.trace = []

    def listen(self):
        try:
            while not self.shutdown.is_set():
                try:
                    k, n, b = struct.unpack("=IB3x8s", self.sock.recv(16))
                except socket.timeout:
                    continue
                # Default CAN_RAW excludes frames sent by this socket.
                if 0x150 <= k <= 0x15F or k in (0x471,0x472,0x474,0x475,0x477):
                    self.external_at = clock()
                if (
                    k in (0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8, 0x473)
                    or 0x261 <= k <= 0x266
                ):
                    require(n == 8, "CAN 프레임 길이 오류")
                    stamp = clock()
                    self.latest[k] = (stamp, b)
                    if k in JOINT_IDS:
                        self.joint_buffer.append(stamp, k, b)
        except Exception as e:
            self.error = str(e)

    def read_joints(self):
        require(not self.error, self.error)
        return joint_sample(self.latest.copy(), clock())[0]

    def read(self, ready=True, stationary=False, *, checking_teach_off=False):
        d = self.latest.copy()
        t = clock()
        require(not self.error, self.error)
        q, times = joint_sample(d, t)
        for i in (0x2A1, 0x2A8):
            require(i in d and t - d[i][0] < 0.05, "CAN 피드백 지연")
        raw, eff, stat, mode = struct.unpack(">ihBB", d[0x2A8][1])
        s = d[0x2A1][1]
        if ready:
            self.control_status_stamp = d[0x2A1][0]
            self.gripper_stamp = d[0x2A8][0]
            self._validate_control(d, t, q, times, raw, eff, stat, mode, s,
                                   stationary, checking_teach_off)
        return q, raw / 1000, eff, s[4], min(times)

    def _validate_control(self, d, t, q, times, raw, eff, stat, mode, s,
                          stationary, checking_teach_off):
        require(not self.stop.is_set(), "정지 잠금")
        require(
            s[:3] == bytes([1, 0, 1]) and s[4] in (0, 1) and s[5:] == bytes(3),
            "CAN MOVE J 상태 아님 또는 이상 발생 " + s.hex(),
        )
        require(
            s[3] == 0 or (checking_teach_off and stationary and s[3] == 2),
            f"티칭 상태 0x{s[3]:02X} · OFF 0x00 확인 필요",
        )
        require(not stationary or s[4] == 0, "목표 미도달")
        require(stat in (64, 192) and mode == 0, "그리퍼 상태 불일치")
        require(
            all(
                i in d and t - d[i][0] < 0.12 and d[i][1][5] == 64
                for i in range(0x261, 0x267)
            ),
            "모터 상태 확인 필요",
        )
        self.cam.fresh()
        require(tx() == self.expected, "외부 CAN 송신 감지")
        if self.limits is not None:
            if not np.all((q >= self.limits[:, 0]) & (q <= self.limits[:, 1])):
                raise JointLimitFault(q, self.limits, raw / 1000, eff, s, times)

    def stationary(self, *, home_arrival=False):
        identity()
        rows = []
        for _ in range(10):
            try:
                q, w, *_ = self.read(stationary=True)
            except JointLimitFault as fault:
                q, w, _, st, _ = fault.sample
                if not home_arrival or abs(q[1]) > 0.2 or not home_j2_warning(q, st, self.limits):
                    raise
                self.home_j2_min = min(self.home_j2_min, q[1])
            rows.append([*q, w])
            time.sleep(0.01)
        require(np.ptp(rows, axis=0).max() <= 0.15, "정지 상태 확인 실패")
        return q, w

    def send(self, frames):
        require(tx() == self.expected, "다른 프로그램의 송신 발생")
        for i, b in frames:
            with self.guard:
                require(not self.stop.is_set(), "정지됨")
                require(
                    self.sock.send(struct.pack("=IB3x8s", i, 8, b)) == 16, "송신 실패"
                )
            self.expected += 1
        until = clock() + 0.02
        while clock() < until and tx() < self.expected:
            time.sleep(0.0005)
        require(tx() == self.expected, "송신 건수 불일치")

    def prepare_control(self, pct, report):
        """Operator-confirmed handover only. No enable, reset, joint or jaw targets."""
        self.limits = None
        identity()
        require(not self.stop.is_set(), "정지 잠금")
        baseline = tx()
        mode = self.encoder.mode_only(pct)
        verified = None
        origin = None
        last_stamp = 0.0

        def check():
            nonlocal origin, last_stamp
            require(not self.stop.is_set(), "정지 잠금")
            self.cam.fresh()
            q, w, _, _, joint_stamp = self.read(False)
            d = self.latest.copy()
            stamp, raw = d[0x2A1]
            now = clock()
            require(
                now - stamp < 0.05 and now - joint_stamp < 0.05,
                "관절 또는 상태 갱신 중단",
            )
            reason = transition_block(raw)
            require(not reason, reason)
            require(
                all(
                    i in d and now - d[i][0] < 0.12 and d[i][1][5] == 64
                    for i in range(0x261, 0x267)
                ),
                "모터 상태 확인 필요",
            )
            require(
                d[0x2A8][1][6:] in (bytes([64, 0]), bytes([192, 0])),
                "그리퍼 상태 확인 필요",
            )
            pose = np.r_[q, w]
            if origin is None:
                origin = pose
            require(max(abs(pose - origin)) <= 0.15, "정지 자세 변화 · 전환 중단")
            require(-0.1 <= w <= 70, "그리퍼 폭 수신값 오류")
            if verified is not None:
                error = range_error(q, verified)
                require(not error, "관절 한계 밖 · " + error)
            last_stamp = stamp
            return raw

        raw = check()
        report(mode_description(raw) + " · 외부 송신과 정지 상태 확인 중")
        until = clock() + 2.0
        while clock() < until:
            time.sleep(0.02)
            require(tx() == baseline, "외부 CAN 송신 중 · 다른 제어기를 종료하세요")
            require(check() == raw, "전환 전 상태 변경")
        identity()
        require(check() == raw and tx() == baseline, "외부 제어 또는 상태 변화")
        # Only this explicit handover can renew a stale TX snapshot, after silence.
        with self.guard:
            require(not self.stop.is_set() and tx() == baseline, "전송 직전 상태 변경")
            self.expected = baseline

        report("현재 자세에서 6축 한계 확인 중")
        verified = self._query_rows()
        self.last_read_limits = verified.copy()
        require(check() == raw, "제한 조회 중 상태 변경")
        if raw[:3] != READY[:3]:
            from piper_a.checks import validate, scene, bin_walls

            require(pct <= 5, "모드 전환은 5% 이하로 설정하세요")
            q = origin[:6]
            validate([q, q], verified, transit=True, opening=OPEN_MM)
            gap, z = scene.check(
                q,
                q,
                samples=[q],
                walls=bin_walls(),
                half_width=max(0.0, origin[6]) / 2000,
            )
            require(gap > 0.004 and z + 0.009 > 0.055, "현재 자세 여유 공간 부족")
            require(check() == raw and tx() == self.expected, "전환 전 상태 변경")

        def once(frames, prior, ok, label):
            identity()
            require(check() == prior, "전송 전 상태 변경")
            self.send(frames)
            sent = clock()
            report(label + " 1회 요청 · 수신 확인 중")
            seen = 0
            after = sent
            while clock() - sent < 1.5:
                time.sleep(0.01)
                require(tx() == self.expected, "전환 중 외부 CAN 송신 감지")
                current = check()
                if last_stamp <= after:
                    continue
                after = last_stamp
                seen = seen + 1 if ok(current) else 0
                if seen >= 10:
                    return current
            raise RuntimeError(label + " 미확인 · " + mode_description(current))

        if raw[3] == 2:
            raw = once(self.encoder.teach_off(), raw, lambda r: r[3] == 0, "티칭 OFF")
        if raw != READY:
            raw = once(mode, raw, lambda r: r == READY, "CAN MOVE J")
        require(check() == READY and tx() == self.expected, "CAN MOVE J 최종 확인 실패")
        self.stationary()
        self.limits = verified
        try:
            self.stationary()
        except Exception:
            self.limits = None
            raise
        return verified

    def request_teach_off(self):
        """Only clear a latched END indication while stationary, never resume/reset."""
        identity()
        self.limits = None
        frames = self.encoder.teach_off()

        def sample():
            q, w, *_ = self.read(stationary=True, checking_teach_off=True)
            stamp, s = self.latest[0x2A1]
            require(
                s in (bytes([1, 0, 1, 2, 0, 0, 0, 0]), bytes([1, 0, 1, 0, 0, 0, 0, 0])),
                "티칭 OFF 요청 불가 · " + s.hex(),
            )
            return stamp, s[3], np.r_[q, w]

        stamp, state, initial = sample()
        if state == 0:
            return "이미 티칭 OFF 0x00 · 미전송"
        for _ in range(20):
            time.sleep(0.01)
            now, state, row = sample()
            require(
                now > stamp and max(abs(row - initial)) <= 0.15,
                "정지 또는 갱신 확인 실패",
            )
            if state == 0:
                return "티칭 OFF 0x00 · 미전송"
            stamp = now
        identity()
        stamp, state, row = sample()
        require(state == 2 and max(abs(row - initial)) <= 0.15, "전송 전 상태 변경")
        self.send(frames)
        stamp = clock()
        end = stamp + 1.5
        seen = 0
        while clock() < end:
            time.sleep(0.01)
            now, state, row = sample()
            require(max(abs(row - initial)) <= 0.15, "티칭 요청 후 자세 변화 확인 필요")
            if now <= stamp:
                continue
            stamp = now
            seen = seen + 1 if state == 0 else 0
            if seen >= 10:
                return "OFF 1회 전송 · 0x00 연속 10회 확인"
        raise RuntimeError(f"OFF 1회 전송 · 전환 미확인, 수신 0x{state:02X}")

    def halt(self):
        with self.guard:
            if self.stop.is_set():
                return
            self.stop.set()
            self.sock.send(struct.pack("=IB3x8s", 0x150, 8, bytes([1]) + bytes(7)))

    def _query_rows(self):
        rows = []
        for i in range(1, 7):
            t = clock()
            self.send([(0x472, bytes([i, 1]) + bytes(6))])
            while clock() - t < 0.5:
                stamp, b = self.latest.get(0x473, (0, b""))
                if stamp > t and b[0] == i:
                    break
                time.sleep(0.005)
            else:
                raise RuntimeError("관절 제한 응답 없음")
            _, hi, lo, speed, _ = struct.unpack(">BhhHB", b)
            require(lo < hi and speed > 0, "제한 응답 오류")
            rows.append((lo / 10, hi / 10, speed * 0.001))
        return np.array(rows)

    def query(self):
        self.stationary()
        self.limits = self._query_rows()
        try:
            self.stationary()
        except Exception:
            self.limits = None
            raise
        return self.limits.copy()

    def execute(
        self, src, dst, width, pct, action, loaded, *, ready_only=False, task_b=False, repeat_goal=False
    ):
        require(
            not task_b or (action == "arm" and not ready_only), "B 작업 이동 구분 오류"
        )
        require(not repeat_goal or (task_b and pct == 1 and not loaded),
                "반복 송신은 빈 그리퍼 작업 MOVE J 1% 전용")
        self.goal_batches = 0
        self.home_j2_min = 0.0
        returning_home = task_b and not loaded and np.array_equal(dst, HOME)
        if task_b:
            long_move = not loaded and (np.array_equal(src, HOME) or returning_home)
            allowed = LONG_SPEEDS if long_move else MOVE_J_SPEEDS
            require(type(pct) is int and pct in allowed, f"작업 구간 속도 제한 · 최대 {max(allowed)}%")
        if ready_only:
            require(
                action == "arm"
                and not loaded
                and max(abs(src)) <= 0.2
                and np.array_equal(dst, HOME)
                and np.array_equal(HOME, [-4, 0, 0, 0, 19, 0])
                and pct in (1, 2, 3, 5),
                "센터 → 준비 자세 전용 · 최대 5%",
            )
        require(self.limits is not None, "제한값 조회 필요")
        self.trace = []
        q, w = self.stationary()
        require(
            max(abs(q - src)) <= 0.2 and abs(w - width) <= 0.6,
            "시작 관절각 또는 폭 변경",
        )
        require(
            np.all((dst >= self.limits[:, 0]) & (dst <= self.limits[:, 1])),
            "목표 제한 초과 · " + range_error(dst, self.limits),
        )

        if action == "open":
            require(-0.10 <= w <= 70 and -0.10 <= width <= 70, "현재 폭 오류")
            # Only clip the first commanded opening. Never rewrite feedback or zero.
            width = max(0.0, w)

        def sample(*, in_motion=False):
            try:
                q, w, eff, st, stamp = self.read()
            except JointLimitFault as fault:
                # Keep the raw sample for independent path and reversal checks.
                q, w, eff, st, stamp = fault.sample
                inside = (q >= self.limits[:, 0]) & (q <= self.limits[:, 1])
                j3_warning = (st == 1 and q[2] > self.limits[2, 1]
                              and np.count_nonzero(~inside) == 1)
                if in_motion and returning_home and home_j2_warning(q, st, self.limits):
                    self.home_j2_min = min(self.home_j2_min, q[1])
                elif not (in_motion and j3_warning):
                    self.trace.append(fault.row)
                    raise
            self.trace.append([clock(), *q, w, eff, st])
            if action == "arm":
                require(abs(w - width) <= 0.8, "폭 변동")
                if loaded:
                    require(cube_grip(w, eff), "파지 피드백 이탈")
            else:
                require(max(abs(q - src)) <= 0.25, "손가락 동작 중 팔 이동")
            return q, w, eff, st, stamp

        # Validate locally before entering a motion transaction.
        if action == "arm":
            encode = self.encoder.controller_b_goal if task_b else self.encoder.goal
            mode, goal = encode(dst, pct)
        try:
            if action == "arm":
                q, w, _, st, last = sample()
                if ready_only:
                    require(max(abs(q)) <= 0.2 and st == 0, "센터 정지 확인 실패")
                require(max(abs(q - src)) <= 0.2 and st == 0, "시작 자세 변화")
                # Repeat the exact validated frames only on new moving feedback.
                batch = mode + goal
                self.send(batch)
                self.goal_batches = 1
                t0 = last_batch = clock()
                settled = 0
                j2_transients = 0
                best = np.abs(dst - src)
                while clock() - t0 < (30 if ready_only else 120):
                    time.sleep(0.01)
                    q, w, eff, st, stamp = sample(in_motion=True)
                    require(
                        stamp > last and clock() - stamp < 0.025, "관절값 갱신 중단"
                    )
                    last = stamp
                    # A larger isolated undershoot never counts as arrival.
                    if returning_home and q[1] < -0.2:
                        j2_transients += 1
                        require(j2_transients < 10, "복귀 J2 미정착 · 0.2° 초과 10회")
                    # Bound each joint separately, including fixed axes and reversals.
                    distance = abs(q - dst)
                    excess = np.maximum.reduce(
                        [
                            np.minimum(src, dst) - q,
                            q - np.maximum(src, dst),
                            distance - best,
                        ]
                    )
                    if max(excess) > 0.6:
                        j = int(np.argmax(excess))
                        raise RuntimeError(
                            f"이동 범위 이탈 또는 역행 J{j + 1} · 실측 {q[j]:.3f}° · 초과 {excess[j]:.3f}°"
                        )
                    best = np.minimum(best, distance)
                    settled = settled + 1 if max(abs(q - dst)) <= 0.2 and st == 0 else 0
                    if settled >= 10:
                        return q, w
                    if clock() - t0 > 1.5:
                        require(max(abs(q - src)) > 0.05, "동작 시작 미확인")
                    if (repeat_goal and st == 1 and max(distance) > 0.2
                            and self.control_status_stamp > last_batch and stamp > last_batch
                            and q[2] <= self.limits[2, 1] and clock()-t0 < 120):
                        self.send(batch)
                        self.goal_batches += 1
                        last_batch = clock()
                raise RuntimeError("도착 시간 초과")
            require(action in ("close", "open"), "그리퍼 작업 오류")
            if action == "close":
                require(CUBE_MM == 25 and width > MIN_CUBE_WIDTH, "25 mm 큐브 전용 설정 확인")
                self.grip_block = ""
            target = MIN_CUBE_WIDTH if action == "close" else OPEN_MM
            contact = None
            previous_contact = None
            for g in np.linspace(
                width, target, int(np.ceil(abs(target - width) / 0.30)) + 1
            ):
                q, w, eff, *_ = sample()
                if action == "close":
                    require(abs(eff) < 440, "그리퍼 과부하")
                    candidate = cube_grip(w, eff) and eff <= -250 and w > g
                    stopped = (candidate and previous_contact is not None
                               and abs(w - previous_contact) <= 0.1)
                    previous_contact = w if candidate else None
                    if stopped or (w - g > 2.5 and cube_width(w)):
                        # Supersede the narrower target. Silence alone leaves it active.
                        self.send(self.encoder.finger(w))
                        contact = w
                        break
                require(abs(w - g) <= 2.5, "그리퍼 저항 이상")
                self.send(self.encoder.finger(g))
                time.sleep(0.02)
            # Feedback can lag the last width command. Observe without closing further.
            if action == "close" and contact is None:
                for _ in range(10):
                    q, w, eff, *_ = sample()
                    require(abs(eff) < 440, "그리퍼 과부하")
                    candidate = cube_grip(w, eff) and eff <= -250 and w >= target
                    if candidate and previous_contact is not None and abs(w-previous_contact) <= .1:
                        self.send(self.encoder.finger(w))
                        contact = w
                        break
                    previous_contact = w if candidate else None
                    time.sleep(.02)
                if contact is None:
                    raise GripUnconfirmed("닫힘 한계 도달 · 접촉 미확인 · 인양 차단")
            holding = []
            for i in range(30):
                time.sleep(0.02)
                q, w, eff, *_ = sample()
                if action == "close":
                    require(abs(eff) < 440, "그리퍼 과부하")
                if contact is not None:
                    if abs(w-contact) >= 0.4:
                        raise GripUnconfirmed(f"접촉 후 폭 변화 · {w:.3f} mm · 인양 차단")
                if i >= 15:
                    holding.append((w, eff))
                    if action == "open":
                        require(abs(w - target) <= 0.6, "개방 확인 실패")
            if action == "close":
                self.grip_block = hold_result(holding)

            else:
                require(np.ptp([v for v, _ in holding]) < 0.4, "그리퍼 불안정")
            return q, w
        except GripUnconfirmed as exc:
            self.grip_block = str(exc)
            raise
        except BaseException:
            self.halt()
            raise

    def close(self):
        self.shutdown.set()
        self.thread.join(0.5)
        self.sock.close()
        self.lockfile.close()


class Monitor:
    """Receive-only interface. No encoder, drive methods or transmit path."""

    limits = None
    listen = Left.listen
    read_joints = Left.read_joints

    def __init__(self):
        require(
            (CAN / "device/../serial").read_text().strip() == SERIAL,
            "왼팔 CAN 어댑터 불일치",
        )
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind(("can0",))
        self.sock.settimeout(0.05)
        self.shutdown = threading.Event()
        self.latest = {}
        self.joint_buffer = JointBuffer()
        self.error = ""
        self.thread = threading.Thread(target=self.listen, daemon=True)
        self.thread.start()

    def read(self, ready=False):
        require(not ready, "수신 전용")
        return Left.read(self, False)

    def close(self):
        self.shutdown.set()
        self.thread.join(0.5)
        self.sock.close()
