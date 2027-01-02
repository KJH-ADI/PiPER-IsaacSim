"""Controller B with V1 live camera and guarded manual preparation."""

import sys, subprocess, time, os
from pathlib import Path

import json, hashlib, socket
offline = any(x in sys.argv for x in ("--offline","--demo-transfer","--test"))
if offline:
    if "--monitor" in sys.argv:
        sys.argv.remove("--monitor")
    def block_can(event,args):
        if event=="socket.__new__" and args[1]==socket.AF_CAN:
            raise PermissionError("offline V4")
    sys.addaudithook(block_can)
HERE = Path(__file__).resolve().parent
V1 = HERE
sys.path.insert(0, str(V1))
from app import App, W, C, button, HOME, OPEN_MM, np, tcp, Monitor

from pose_file import parse, KEYS, NAMES, ORDER
from scripts.joint_control_window import JointControlWindow


from bus_probe import Probe

from manual_steps import ManualSteps, WORK_SPEEDS, LONG_SPEEDS

from playback import Playback

class Combined(Playback, ManualSteps, App):
    verification = C.pyqtSignal(str)

    def __init__(self):
        self.sim_step = 0
        self.verified_trial = None
        self.approved_goals = None
        self.preview_rows = None
        self.child = None
        self.accepted = self.passed = False
        self.session_readonly = offline or "--view-only" in sys.argv or "--test" in sys.argv
        self.probe = Probe()
        self.block_reason = "can0 확인 중"
        self.sharing = True
        self.next_check = 0.0
        self.ui_ready = False
        super().__init__()
        self.setWindowTitle("PiPER V4   /   손목 카메라와 수동 제어")
        self.findChild(W.QLabel, "title").setText("PiPER   /   V4.2")
        for l in self.findChildren(W.QLabel):
            if "MANUAL V1" in l.text():
                l.hide()
            if "목표 1회 전송" in l.text():
                self.legend = l
        self.ready.setText("② 준비 자세 + 37 mm")
        self.advanced.setText("개별 조작")
        self.sample.setVisible(not self.arm)
        row = self.layout().itemAt(1).layout()
        self.load_b = button("저장 자세 미리보기", self.choose_file)
        row.insertWidget(4, self.load_b)
        self.exit_b = button("미리보기 종료", self.clear_preview)
        row.insertWidget(5, self.exit_b)
        self.range_ref = JointControlWindow(None)
        self.range_ref.hide()
        self.transfer=button("04   복사본에 전달 · 모의",self.handoff,"go")
        row.insertWidget(4,self.transfer)
        self.setWindowTitle("PiPER V4.2   /   자동 모의 · 실물 한 사이클 / 단계별 제어")
        self.table.setColumnHidden(10,True)
        for b in [*self.moves,self.openjaw,self.closejaw,self.review]:
            b.hide()
        if offline:
            self.link.hide()
            self.mode.setText("오프라인 · 저장 영상")
        self.ready.setText("② 준비 자세 + 37 mm")
        self.home_compare = button("준비 자세 비교 · 모의", self.show_home_compare)
        self.extra.layout().insertWidget(3,self.home_compare)
        self.home_window = None
        self.reference_xy = W.QLineEdit()
        self.reference_xy.setPlaceholderText("실측 X,Y (mm) · 빈칸은 측정 전용")
        self.reference_xy.setClearButtonEnabled(True)
        self.reference_xy.setMinimumWidth(260)
        self.reference_xy.setToolTip("로봇 베이스 기준으로 직접 측정한 큐브 중심입니다. 화면 추정값을 복사하지 마세요. 큐브를 옮기면 새로 입력하세요.")
        self.reference_xy.textChanged.connect(self.reference_changed)
        self.link.clicked.connect(self.reference_xy.clear)
        self.verify = button("자동 검증 10회", self.verify_coordinates, "go")
        self.verify.setToolTip("준비 자세에서 큐브 하나를 촬영하고 인식 부족 시 최대 2회 재촬영합니다. 이동 명령은 보내지 않습니다.")
        verify_row = W.QHBoxLayout()
        verify_row.addWidget(W.QLabel("베이스 기준 실측"))
        verify_row.addWidget(self.reference_xy)
        verify_row.addWidget(self.verify)
        self.long_speed = W.QComboBox()
        self.work_speed = W.QComboBox()
        for box, label, choices, default, hint in (
            (self.long_speed, "긴 이동", LONG_SPEEDS, 10, "첫 접근 · 최종 복귀 · 기본 10% · 최대 20% (실물 미검증)"),
            (self.work_speed, "짧은 이동", WORK_SPEEDS, 5, "하강 · 인양 · 상자 위 이동 · 최대 5%"),
        ):
            for pct in choices:
                box.addItem(f"{pct} %", pct)
            box.setCurrentIndex(box.findData(default))
            box.setToolTip(hint)
            box.currentIndexChanged.connect(lambda _: self.sync())
            verify_row.addWidget(W.QLabel(label))
            verify_row.addWidget(box)
        self.repeat_goal = W.QCheckBox("검증 접근 · 1% 반복 송신")
        self.repeat_goal.toggled.connect(lambda _: self.manual_sync() if self.ui_ready else None)
        self.repeat_goal.setToolTip("실측 검증을 통과한 첫 접근만 적용 · 새 이동 피드백마다 같은 목표 전송 · 실기 미검증")
        verify_row.addWidget(self.repeat_goal)
        verify_row.addStretch()
        verify_row.addWidget(W.QLabel("큐브를 옮기면 실측값을 갱신하세요 · 검증 중 이동 없음"))
        self.layout().insertLayout(self.layout().indexOf(self.last_fault), verify_row)
        self.init_playback()
        self.auto_preview = button("자동 모의", self.toggle_playback, "go")
        self.rehearse = button("모의", self.simulate_next)
        self.sim_reset = button("모의 종료", self.end_simulation)
        self.manual = button("실물", self.manual_next, "manual")
        self.cycle_button = button("실물 자동 1회", lambda: self.manual_next(automatic=True), "manual")
        self.cycle_button.setAutoDefault(False)
        for control in (self.auto_preview, self.rehearse, self.sim_reset, self.manual, self.cycle_button):
            self.manual_row.addWidget(control)
        self.recheck = button("파지 재확인 · 이동 없음", self.recheck_hold)
        self.recheck.setToolTip("15개 중 14개 이상, 마지막 5개 모두 기준 충족 필요 · 폭 이탈과 과부하는 허용하지 않습니다. 닫기나 인양 명령은 보내지 않습니다.")
        verify_row.addWidget(self.recheck)
        self.control_hint = W.QLabel()
        self.control_hint.setWordWrap(True)
        self.layout().insertWidget(self.layout().indexOf(self.last_fault), self.control_hint)
        self.j3_result = W.QLabel("실물 검증  |  단계별 J3 원본 대기")
        self.j3_result.setObjectName("muted")
        self.j3_result.setWordWrap(True)
        self.layout().insertWidget(self.layout().indexOf(self.last_fault), self.j3_result)
        self.verification.connect(self.j3_result.setText)
        self.verification.connect(self.note)
        self.ui_ready = True
        self.sync()
        # A saved scene must be requested explicitly, never armed on startup.
        self.load_b.setToolTip(
            "이전 촬영 목표는 검증 전용입니다. 준비 이동은 미리보기 밖에서 사용합니다."
        )

    def show_home_compare(self):
        if self.busy or self.step or self.sim_step:
            return
        if self.home_window is None:
            from study_home34.view import Compare
            self.home_window = Compare()
            self.home_window.setParent(self, C.Qt.Window)
        self.home_window.show()
        self.home_window.raise_()

    def photo(self, preview=False):
        from core import FLOW
        if self.arm and self.step == len(FLOW):
            if self.busy or self.locked or self.child or self.sharing:
                return
            self.reference_xy.clear()
            self.note("다음 큐브 · 준비 자세에서 새 촬영 및 자세 계산")
            preview = True
        super().photo(preview=preview)

    def reference_changed(self):
        if self.verified_trial and not self.busy and self.step == 0:
            self.clear_plan()
            self.coords.setText("실측값 변경 · 자동 검증 필요")
            self.sync()

    def verify_coordinates(self):
        from verify_pose import measure, summary, save_report
        if not self.verify.isEnabled() or not self.arm:
            return
        text = self.reference_xy.text()
        try:
            reference = [float(v) for v in text.split(",")] if text.strip() else None
            if reference is not None and (len(reference) != 2 or not np.isfinite(reference).all()):
                raise ValueError
        except ValueError:
            W.QMessageBox.warning(self, "입력 확인", "X,Y 두 숫자를 쉼표로 구분하세요.")
            return
        self.clean()
        self.live = True
        self.coords.setText("반복 측정 중 · 실물 이동 없음")
        arm = self.arm
        last = []
        def frames():
            for i in range(10):
                if self.locked:
                    raise RuntimeError("정지 잠금")
                self.preparing.emit(f"좌표 검증 {i+1}/10")
                data, q = self.snapshot(include_pose=True)
                last[:] = [data]
                yield data, q
        def retry(index, attempt):
            if self.locked or self.arm is not arm:
                raise RuntimeError("정지 또는 연결 변경")
            self.preparing.emit(f"좌표 검증 {index}/10 · 인식 재촬영 {attempt}/2")
            data, q = self.snapshot(include_pose=True)
            last[:] = [data]
            return data, q
        def run():
            report = measure(frames(), self.limits, reference, retry=retry)
            report["limit_source"] = "기본 설정" if self.arm.limits is None else "현재 조회값"
            if arm.limits is None or self.session_readonly:
                report["reasons"].append("실물 제어 준비 후 재검증 필요")
            if not report["reasons"]:
                from manual_steps import check_scene
                from core import estimate
                stats = {}
                points = estimate(*last[0], depth_first=True, stats=stats)
                reason = check_scene(points, stats, report)
                if reason:
                    report["reasons"].append(reason)
                else:
                    return report, save_report(report, self.logdir), (points, stats)
            return report, save_report(report, self.logdir), None
        def done(result):
            report, path, scene = result
            self.coords.setText(f"좌표 검증 완료 · 3D 인식 {report['valid']}/10 · 이동 없음")
            self.note(f"자동 검증 · 재촬영 {len(report['retries'])}회 · {path.name}")
            if scene is not None and self.arm is arm and self.permit():
                self.show_data(last[0])
                self.points, self.vision_stats = scene
                self.view.cubes = self.points
                self.view.cube_labels = self.vision_stats["labels"]
                self.select(0)
                poses = {k: np.asarray(report["target_deg"][k]) for k in KEYS}
                self.original = np.array([tcp(q) for q in poses.values()])
                self.approved_goals = np.array(list(poses.values()))
                self.verified_trial = (arm, report)
                self.display_plan(poses)
                self.info.setText("실측 XY 적용 · 실물은 큐브 위 접근 및 준비 자세 복귀만 가능")
                self.note("실측 검증 통과 · 실물 접근 대기 · 미전송")
                verdict = "검증 통과 · 실물 접근 버튼에서 별도 확인"
            else:
                verdict = "실물 접근 미승인 · 조건 확인 후 재검증"
                self.note("접근 차단 · " + (" · ".join(report["reasons"]) or "제어권 확인 필요"))
            W.QMessageBox.information(self, verdict, summary(report)+"\n"+path.name)
        self.job("좌표 검증 중", run, done)

    def finish(self, result, error):
        if error and self.verified_trial and self.step == 0:
            self.clear_plan()
            self.coords.setText("접근 검증 취소 · 실측 XY로 다시 검증하세요")
        super().finish(result, error)

    def clear_plan(self):
        if self.ui_ready:
            self.cancel_playback()
        self.sim_step = 0
        self.verified_trial = None
        self.approved_goals = None
        self.preview_rows = None
        self.view.simulation = None
        super().clear_plan()

    def clear_preview(self):
        self.clear_plan()
        self.view.q = self.q
        self.coords.setText("준비 자세에서 촬영 후 인식하세요")
        self.sync()

    def choose_file(self):
        path, _ = W.QFileDialog.getOpenFileName(
            self, "저장된 목표 4개 · 미리보기 전용", str(V1 / "logs"), "JSON (*.json)"
        )
        if path:
            self.load_preview(Path(path))

    def load_preview(self, path):
        if self.busy or self.step or self.locked:
            return
        self.clean()
        self.live = bool(self.arm)
        try:
            rows = parse(path.read_bytes(), self.range_ref.joint_ranges)
            self.preview_rows = np.asarray(rows, dtype=float) / 1000.0
            self.order = 0
            self.view.routes = []
            prev = HOME
            for i, q in enumerate(self.preview_rows):
                self.show_pose(i, q)
            for j in ORDER:
                q = self.preview_rows[j]
                self.view.routes.append(
                    np.array([tcp(x) for x in np.linspace(prev, q, 36)])
                )
                prev = q
            self.info.setText(
                f"{path.name[:32]}   ·   {time.strftime('%m/%d %H:%M:%S', time.localtime(path.stat().st_mtime))}   ·   저장 당시 목표     ① → ② → ① → ③ → ④"
            )
            self.coords.setText(
                "실시간 영상과 저장 좌표는 별개입니다."
                if self.arm
                else "저장 좌표 미리보기"
            )
            self.note("B · 저장 자세 4개 로드 · 실물 송신 없음")
        except Exception as e:
            self.clear_plan()
            self.note(f"파일 확인 필요 · {e}")
        self.sync()

    def permit(self):
        return (
            self.child is None and not self.session_readonly
            and not self.sharing
            and not self.probe.check(self.arm)
            and self.preview_rows is None
        )

    def ask_control(self):
        if not self.permit():
            self.note("다른 제어기 또는 저장 자세 미리보기 · 제어 준비 차단")
            return
        super().ask_control()

    def acquire_left(self):
        if not self.permit():
            self.note("다른 제어기 확인 필요 · 송신 차단")
            return False
        return super().acquire_left()

    def prepare(self, arm_only=False):
        if not self.permit():
            return
        return super().prepare(arm_only)

    def prepare_width(self):
        if self.permit():
            return super().prepare_width()

    def handoff(self):
        if self.step or self.busy or self.locked or self.child or not self.poses or self.preview_rows is not None:
            return
        try:
            data=json.dumps({k:self.poses[k].tolist() for k in KEYS},allow_nan=False).encode()
            self.expected=parse(data,self.range_ref.joint_ranges)
            path=self.logdir/f"offline_{time.time_ns()}.json"
            with path.open("xb") as f:
                f.write(data)
        except Exception as e:
            self.note(f"전달 차단 · {e}")
            return
        self.accepted=self.passed=False
        proc=self.child=C.QProcess(self)
        proc.setProcessChannelMode(C.QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self.read_ack)
        proc.finished.connect(self.finish_transfer)
        proc.errorOccurred.connect(lambda err: self.finish_transfer(-1) if err==C.QProcess.FailedToStart else None)
        self.sync()
        proc.start(str(HERE/"controller_copy/launch.sh"),[str(path),hashlib.sha256(data).hexdigest()]+(["--self-test"] if "--test" in sys.argv else []))

    def read_ack(self):
        while self.child and self.child.canReadLine():
            line=bytes(self.child.readLine()).decode(errors="replace").strip()
            print(line,flush=True)
            if line.startswith("RECEIVED "):
                if line[9:]!=json.dumps(self.expected):
                    self.note("전달된 관절값 불일치")
                    self.child.terminate()
                    return
                self.accepted=True
                self.note("Controller 복사본 · 4개 자세 24개 값 일치 · 모의 전용")
                self.sync()
            if line=="PASS 5":
                self.passed=True

    def finish_transfer(self,code):
        if not self.child:
            return
        self.read_ack()
        self.child.deleteLater()
        self.child=None
        self.accepted=self.accepted and code==0
        self.note("모의 검증 창 종료" if self.accepted else "전달 실패 · 목표 파일 및 복사본 확인")
        self.sync()

    def closeEvent(self,e):
        if self.child:
            self.note("Controller 모의 창을 먼저 닫아 주세요")
            e.ignore()
            return
        super().closeEvent(e)

    def sync(self):
        super().sync()
        if not self.ui_ready:
            return
        preview = self.preview_rows is not None
        self.load_b.setEnabled(not self.busy and not self.locked and self.step == 0)
        self.exit_b.setVisible(preview)
        self.exit_b.setEnabled(not self.busy)
        self.sample.setVisible(not self.arm)
        active=self.child is not None
        self.legend.setText("실물 한 사이클 또는 단계별 확인")
        self.progress.setText("4개 전달 완료" if active and self.accepted else "목표 4개 계산" if self.poses else "촬영 및 인식")
        self.transfer.setEnabled(bool(self.poses) and not (active or preview or self.busy or self.locked))
        for b in [*self.moves,self.openjaw,self.closejaw,self.review]:
            b.setEnabled(False)
        self.video.setEnabled(not active)
        self.home_compare.setEnabled(not (self.busy or active or self.step or self.sim_step))
        self.work_speed.setEnabled(bool(self.arm) and not (
            self.busy or active or self.sim_step or self.locked or self.sharing
            or preview or self.session_readonly or self.step == 7))
        self.long_speed.setEnabled(self.work_speed.isEnabled())
        self.repeat_goal.setEnabled(self.long_speed.currentData() == 1 and bool(self.verified_trial) and not (
            self.busy or self.step or active or self.sim_step or self.locked or self.sharing))
        if not self.verified_trial or self.step or self.long_speed.currentData() != 1:
            self.repeat_goal.setChecked(False)
        self.reference_xy.setEnabled(not (self.busy or self.step or active))
        self.verify.setEnabled(bool(self.arm) and not (self.busy or self.locked or active or preview or self.step or self.sim_step))
        self.manual_sync()
        self.playback_sync()
        if active:
            for b in [self.link,self.sample,self.load_b,self.exit_b,self.reset,self.switch,self.edit,self.calc,self.capture,self.find]:
                b.setEnabled(False)
            self.status.setText("Controller 복사본에서 단계별 모의 검증" if self.accepted else "목표값 수신 확인 중")

        if active or preview or self.session_readonly or self.sharing:
            for b in [self.query,self.off_button,self.arm_only,self.ready,self.jawprep,self.speed]:
                b.setEnabled(False)
        if preview:
            self.status.setText("저장 목표 미리보기 · 전달 불가")

    def tick(self):
        super().tick()
        if not self.ui_ready or not self.arm:
            return
        if not self.busy and time.monotonic() > self.next_check:
            self.next_check = time.monotonic() + 0.4
            self.block_reason = self.probe.check(self.arm)
            state = bool(self.block_reason)
            self.mode.setText("왼팔 · 확인 필요" if state else "왼팔 · 외부 송신 미감지")
            if state != self.sharing:
                self.sharing = state
                self.sync()
        if self.sim_step or self.child or self.session_readonly or self.sharing or self.preview_rows is not None:
            self.off_button.setEnabled(False)
        if self.child:
            self.status.setText("별도 창에서 모의 검증 중 · V4 조작 잠금")
        elif self.sharing:
            self.status.setText(self.block_reason + " · 송신 차단")
        elif self.session_readonly:
            self.status.setText("수신 전용 실행 · 실물 명령 잠금")
        if self.cam.error:
            self.coords.setText("카메라 확인 필요 · " + str(self.cam.error)[:60])


if __name__ == "__main__":
    app = W.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet((V1 / "style.qss").read_text())
    win = Combined()
    win.show()
    if "--scan-once" in sys.argv and isinstance(win.arm, Monitor):
        monitor = win.arm
        def scan_once():
            if win.arm is monitor and not win.busy and win.live and win.data is None:
                win.photo(preview=True)
        C.QTimer.singleShot(4500, scan_once)
    if "--test" in sys.argv or "--demo-transfer" in sys.argv:
        timer=C.QTimer()
        started=[]
        def poll():
            if not started and win.transfer.isEnabled():
                started.append(True)
                win.transfer.click()
                assert win.child and not win.ready.isEnabled() and not win.transfer.isEnabled()
                assert all(b.isHidden() and not b.isEnabled() for b in win.moves)
                if "--test" not in sys.argv:
                    timer.stop()
            elif started and not win.child and "--test" in sys.argv:
                app.exit(0 if win.accepted and win.passed else 1)
        timer.timeout.connect(poll)
        timer.start(150)
        if "--test" in sys.argv:
            C.QTimer.singleShot(25000,lambda:app.exit(3))
    sys.exit(app.exec_())
