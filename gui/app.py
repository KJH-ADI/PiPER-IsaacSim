from env import C, W, G, sys, ROOT, cv2
from core import *
from scene3d import View
from hardware.device import (
    MOVE_J_SPEEDS,
    mode_description,
    controller_feedback,
    range_error,
    transition_block,
    DEFAULT_MOVE_J,
    Monitor,
    Left,
    Camera,
    require,
)
from preparation import prepare_empty
from hardware.feedback import JointLog
from concurrent.futures import ThreadPoolExecutor
import time, threading, traceback


def label(t, kind=""):
    w = W.QLabel(t)
    w.setObjectName(kind)
    return w


def button(t, fn, kind=""):
    w = W.QPushButton(t)
    w.setObjectName(kind)
    w.clicked.connect(lambda: fn())
    return w


def line(layout, *items):
    row = W.QHBoxLayout()
    layout.addLayout(row)
    for w in items:
        if w is None:
            row.addStretch()
        else:
            row.addWidget(w)
    return row


def panel(row, stretch=1):
    f = W.QFrame()
    f.setObjectName("card")
    row.addWidget(f, stretch)
    l = W.QVBoxLayout(f)
    l.setContentsMargins(16, 12, 16, 12)
    l.setSpacing(8)
    return l


class Screen(W.QLabel):
    picked = C.pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setAlignment(C.Qt.AlignCenter)
        self.setStyleSheet("background:#101923")
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.im = None
        self.pix = []

    def render_rgb(self, rgb, pts=(), selected=0, faces=None, live=False, info=None):
        a = rgb.copy()
        self.pix = pts
        info = info or {}
        if faces is not None:
            pending = info.get("pending", [])
            amber = (255, 194, 65)
            for name, (x, y, w, h) in pending:
                cv2.rectangle(a, (x, y), (x+w, y+h), amber, 2)
                for c, t in [((9, 20, 31), 4), (amber, 1)]:
                    cv2.putText(a, name+" 2D", (min(x,545), y-6), 0, .46, c, t, cv2.LINE_AA)
            green = (63, 255, 175)
            for i, (pt, poly, yaw) in enumerate(faces):
                poly = np.asarray(poly, np.int32)
                col = green if live or i == selected else (171, 220, 207)
                name = info["labels"][i] if info.get("labels") else "Cube"
                outside = info.get("inside") and not info["inside"][i]
                if outside:
                    col = amber
                title = name + (" OUT" if outside else f" {yaw:+.1f}")
                cv2.polylines(a, [poly], True, col, 2, cv2.LINE_AA)
                cv2.drawMarker(a, tuple(pt), (255, 255, 255), 0, 16, 2)
                pos = (max(1, min(535, pt[0] - 39)), max(48, int(poly[:, 1].min()) - 7))
                for c, t in [((9, 20, 31), 4), (col, 1)]:
                    cv2.putText(a, title, pos, 0, 0.46, c, t, cv2.LINE_AA)
            cv2.rectangle(a, (0, 0), (640, 34), (16, 29, 44), -1)
            mode = "LIVE" if live else "SNAPSHOT"
            if not info.get("table_ok", True):
                mode = "CHECK DEPTH"
            elif info.get("bias") is not None:
                mode = "ESTIMATED"
            cv2.putText(
                a,
                f"{mode}   |   3D: {len(faces)}    RGB only: {len(pending)}    OUT: {info.get('inside', []).count(False)}",
                (12, 24),
                0,
                0.64,
                green,
                2,
                cv2.LINE_AA,
            )
        for i, p in enumerate(pts if faces is None else ()):
            color = (255, 191, 59) if i == selected else (65, 240, 195)
            cv2.circle(a, p, 24, color, 2, cv2.LINE_AA)
            cv2.drawMarker(a, p, color, 0, 14, 2)
            cv2.putText(
                a, str(i + 1), (p[0] + 19, p[1] - 19), 0, 0.65, color, 2, cv2.LINE_AA
            )
        self.im = G.QPixmap.fromImage(
            G.QImage(a.data, 640, 480, 1920, G.QImage.Format_RGB888)
        )
        self.fit()

    def fit(self):
        if self.im:
            self.setPixmap(
                self.im.scaled(
                    self.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation
                )
            )

    def resizeEvent(self, e):
        self.fit()

    def mousePressEvent(self, e):
        if len(self.pix):
            scale = min(self.width() / 640, self.height() / 480)
            pos = np.array(
                [e.x() - self.width() / 2, e.y() - self.height() / 2]
            ) / scale + [320, 240]
            d = np.linalg.norm(self.pix - pos, axis=1)
            if min(d) < 30:
                self.picked.emit(int(d.argmin()))


class App(W.QWidget):
    done = C.pyqtSignal(object, object)
    preparing = C.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PiPER   /   MOVE J     •     Manual V1")
        self.resize(1560, 995)
        self.f_worker = None
        self.f_preview = None
        self.f_after = 0.0
        self.cam = self.arm = None
        self.busy = False
        self.locked = False
        self.live = False
        self.limits = LIMITS.copy()
        self.q = HOME.copy()
        self.widthmm = OPEN_MM
        self.done.connect(self.finish)
        self.preparing.connect(self.note)
        self.joint_log = JointLog()
        self.joint_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="joint-log")
        self.joint_write = None
        self.logdir = ROOT / "logs"
        self.logdir.mkdir(exist_ok=True)
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(22, 16, 22, 16)
        outer.setSpacing(12)
        self.mode = label("모의 실행   /   장치 미연결", "tag")
        self.link = button("실물 연결", self.connect_arm)
        self.query = button("상태 · 제한 조회", self.read_limits)
        self.off_button = button("① 제어 준비", self.ask_control, "go")
        self.jawprep = button("빈 그리퍼 37 mm", self.prepare_width)
        self.ready = button("② 준비 이동 + 37 mm", self.prepare, "go")
        self.arm_only = button("준비 자세만", lambda: self.prepare(arm_only=True))
        self.arm_only.setToolTip("센터 출발 · 그리퍼 폭 37 mm 유지 · 6축 목표 1회")
        self.home_text = "준비 자세   " + "   ".join(
            f"J{i}  {angle:g}°" for i, angle in enumerate(HOME, 1)
        )
        self.ready.setToolTip(self.home_text + "\n빈 그리퍼 37 mm 확인 후 MOVE J")
        self.stop = button("■   정지", self.halt, "stop")
        line(
            outer,
            label("PiPER   /   MOVE J", "title"),
            label("LEFT    •    MANUAL V1", "muted"),
            None,
            self.mode,
            self.link,
            self.off_button,
            self.ready,
            self.stop,
        )
        self.sample = W.QComboBox()
        self.sample.addItems([f"Isaac Sim    {i:02}" for i in range(1, 11)])
        self.capture = button("01   촬영", self.photo)
        self.find = button("02   큐브 인식", self.detect)
        self.calc = button("03   자세 4개 계산", self.calculate)
        self.teach_label = label("티칭 —", "muted")
        self.advanced = button("개별 조작", self.toggle_advanced)
        self.extra = W.QWidget()
        extras = W.QHBoxLayout(self.extra)
        extras.setContentsMargins(0, 0, 0, 0)
        for btn in (self.query, self.jawprep, self.arm_only):
            extras.addWidget(btn)
        extras.addStretch()
        self.extra.hide()
        self.status = label("", "accent")
        self.preparing.connect(self.status.setText)
        line(
            outer,
            self.sample,
            self.capture,
            self.find,
            self.calc,
            self.teach_label,
            self.advanced,
            None,
            self.status,
        )
        outer.addWidget(self.extra)
        self.alert = label("", "accent")
        self.alert.setStyleSheet("color:#ffbe79")
        self.alert.hide()
        outer.addWidget(self.alert)
        self.last_fault = label("", "muted")
        self.last_fault.setStyleSheet("color:#ffca96")
        self.last_fault.setWordWrap(True)
        self.last_fault.hide()
        outer.addWidget(self.last_fault)
        views = W.QHBoxLayout()
        outer.addLayout(views, 1)
        a = panel(views)
        b = panel(views)
        self.video = Screen()
        self.video.picked.connect(self.select)
        self.switch = button("실시간 보기", self.toggle)
        self.source = label("저장된 RGB-D", "muted")
        self.camera_row = line(a, label("손목 카메라", "head"), self.source, None, self.switch)
        a.addWidget(self.video, 1)
        self.coords = label("", "accent")
        a.addWidget(self.coords)
        self.view = View(GEO[3])
        self.view.setMinimumSize(320, 220)
        line(
            b,
            label("예상 이동 경로", "head"),
            None,
            label("드래그로 회전  ·  휠로 확대", "muted"),
        )
        b.addWidget(self.view, 1)
        b.addWidget(
            label(
                "청록  전체 경로      주황  다음 이동      /      관절 보간 예시 · 실제 궤적과 다를 수 있음",
                "muted",
            )
        )
        lower = W.QHBoxLayout()
        outer.addLayout(lower)
        a = panel(lower, 7)
        b = panel(lower, 3)
        self.edit = button("선택 좌표 수정", self.edit_target)
        line(
            a,
            label("목표 자세", "head"),
            label("베이스 기준   /   mm · °", "muted"),
            None,
            label(self.home_text, "accent"),
            self.edit,
        )
        self.table = t = W.QTableWidget(len(NAMES), 11)
        a.addWidget(t)
        t.setHorizontalHeaderLabels(
            ["자세", "X", "Y", "Z"] + [f"J{i}" for i in range(1, 7)] + ["명령"]
        )
        t.verticalHeader().hide()
        t.setShowGrid(False)
        t.setAlternatingRowColors(True)
        t.setSelectionBehavior(t.SelectRows)
        t.setSelectionMode(t.SingleSelection)
        t.setEditTriggers(t.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        for i, w in [(0, 120), (10, 100)]:
            t.horizontalHeader().setSectionResizeMode(i, W.QHeaderView.Fixed)
            t.setColumnWidth(i, w)
        self.moves = []
        for i, name in enumerate(NAMES):
            t.setRowHeight(i, 40)
            for j in range(10):
                x = W.QTableWidgetItem(f"{i + 1}   {name}" if j == 0 else "—")
                x.setTextAlignment(C.Qt.AlignCenter)
                t.setItem(i, j, x)
            move = button("이동", lambda i=i: self.action(i), "go")
            self.moves.append(move)
            t.setCellWidget(i, 10, move)
        t.setFixedHeight(204)
        t.selectRow(0)
        self.info = label("", "muted")
        a.addWidget(self.info)
        self.speed = W.QComboBox()
        for percent in MOVE_J_SPEEDS:
            self.speed.addItem(f"{percent} %", percent)
        self.speed.setCurrentIndex(self.speed.findData(DEFAULT_MOVE_J))
        self.speed.setToolTip("제어 준비와 준비 자세에만 적용")
        self.progress = label("", "head")
        self.review = button("기록 비교", self.review_path)
        line(b, self.progress, None, self.review, label("준비 속도"), self.speed)
        self.current = label("", "accent")
        b.addWidget(self.current)
        self.closejaw = button("집기  ·  닫기", lambda: self.action("close"), "go")
        self.openjaw = button("놓기  ·  열기", lambda: self.action("open"), "go")
        line(b, self.closejaw, self.openjaw)
        self.manual_row = W.QHBoxLayout()
        b.addLayout(self.manual_row)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(120)
        self.log.setFixedHeight(104)
        b.addWidget(self.log)
        self.reset = button("모의 초기화", self.photo)
        line(b, label("목표 1회 전송 · 도착 확인", "muted"), None, self.reset)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(70)
        self.sample.currentIndexChanged.connect(self.photo)
        if "--monitor" in sys.argv and "--test" not in sys.argv:
            self.clean()
            self.sync()
            self.start_monitor()
        else:
            self.photo()
            self.detect(True)

    def note(self, msg):
        m = time.strftime("%H:%M:%S  ") + msg
        self.log.appendPlainText(m)
        with open(self.logdir / "events.txt", "a") as f:
            print(time.strftime("%F"), ("REAL" if self.arm else "DEMO"), m, file=f)

    def job(self, msg, fn, ok):
        if self.busy:
            return
        self.busy = True
        self.ok = ok
        self.note(msg)
        self.status.setText(msg)
        self.sync()

        def go():
            try:
                self.done.emit(fn(), None)
            except Exception as e:
                traceback.print_exc()
                self.done.emit(None, str(e) or type(e).__name__)

        threading.Thread(target=go, daemon=True).start()

    def finish(self, result, error):
        self.busy = False
        if isinstance(self.arm, Left) and self.arm.stop.is_set():
            self.locked = True
        if error:
            if self.coords.text().startswith("반복 측정 중"):
                self.coords.setText("좌표 검증 중단 · " + error[:65])
            if self.arm and error.startswith("GUI 실측 한계 초과"):
                self.last_fault.setText("중단 당시  |  " + error.split(" · 상태 ")[0])
                self.last_fault.show()
            self.note("중단  " + error)
        elif not self.locked:
            self.ok(result)
        self.sync()

    def clear_plan(self):
        self.poses = {}
        self.step = 0
        self.goals = []
        self.original = None
        self.view.routes = []
        self.view.carried = self.view.placed = False
        self.show_pose(len(NAMES)-1, HOME)
        for i in range(len(NAMES)-1):
            for j in range(1, 10):
                self.table.item(i, j).setText("—")
                self.table.item(i, j).setToolTip("")
        self.info.setText("자세 계산 후 아래에서 모의 또는 실물 한 단계 선택")

    def clean(self):
        self.vision_stats = {}
        self.clear_plan()
        self.data = None
        self.points = []
        self.sel = 0
        self.view.cube_labels = []
        self.view.cubes = []
        self.pixels = []
        self.coords.setText("촬영 후 큐브를 인식하세요")

    def photo(self, preview=False):
        if self.busy:
            return
        self.clean()
        if not self.arm:
            self.q = HOME.copy()
            self.widthmm = OPEN_MM
            self.data = saved(self.sample.currentIndex() + 1)
            self.show_data(self.data)
            return

        def got(data):
            self.show_data(data)
            if preview:
                self.detect(initial=True)

        self.job("RGB-D 촬영 중", self.snapshot, got)

    def snapshot(self, *, include_pose=False):
        def read_pose():
            if self.arm.limits is None:
                q, w, _, st, _ = self.arm.read(False)
                require(st == 0, "정지 확인 필요")
                return q, w
            return self.arm.stationary()

        def snap():
            q, w = read_pose()
            require(
                max(abs(q - HOME)) <= 0.2 and abs(w - OPEN_MM) <= 0.6,
                "준비 자세 및 그리퍼 폭 확인 필요",
            )
            rgb, d, k = self.cam.burst()
            end, _ = read_pose()
            require(max(abs(end - q)) < 0.1, "촬영 중 관절 움직임")
            data = rgb, d, GEO[1](q) @ GEO[2], k
            return (data, q.copy()) if include_pose else data

        return snap()

    def show_data(self, data):
        self.data = data
        self.live = False
        self.video.render_rgb(data[0][-1])
        self.note("RGB-D 5장 확보")
        self.sync()

    def detect(self, initial=False):
        if self.busy or self.data is None:
            return
        refresh = bool(self.arm and (self.live or self.vision_stats))
        self.clear_plan()
        self.points = []
        self.view.cube_labels = []
        self.view.cubes = []
        self.video.render_rgb(self.data[0][-1])
        self.live = False
        self.coords.setText("인식 중")
        self.vision_stats = {}
        self.pixels = []

        def analyze():
            data = self.snapshot() if refresh else self.data
            for attempt in range(3):
                stats = {}
                points = estimate(*data, pixel_offset=0 if self.arm else 0.5,
                                  depth_first=bool(self.arm), stats=stats)
                # Keep a single coherent burst. Never merge old and new scenes.
                if not self.arm or (stats["table_ok"] and not stats["pending"] and len(points)):
                    break
                if attempt < 2:
                    data = self.snapshot()
            if self.arm and (not len(points) or stats.get("pending")):
                path = self.logdir / "vision_failed_latest.npz"
                tmp = path.with_suffix(".tmp.npz")
                try:
                    np.savez(tmp, rgb=data[0], depth=data[1], pose=data[2], k=data[3])
                    tmp.replace(path)
                    stats["archive"] = path.name
                except OSError as exc:
                    stats["archive"] = f"저장 실패 · {exc}"
            return data, points, stats, attempt

        def found(result):
            self.data, p, self.vision_stats, retries = result
            if retries:
                self.note(f"깊이 재확인 · 새 촬영 {retries}회 · 마지막 촬영 결과 표시")
            counts = self.vision_stats["counts"]
            if self.arm:
                bias = self.vision_stats.get("bias")
                self.note(f"작업대 검사 {self.vision_stats.get('table_ok')} · 역깊이 보정 {bias} · 색상 {self.vision_stats.get('labels')} · 2D {self.vision_stats.get('pending')}")
            self.note(
                f"{'F + 작업대 보정' if self.arm else '모의'} · 프레임별 후보 {counts} · 최종 {len(p)}개"
            )
            if self.arm:
                votes = zip(self.vision_stats["labels"], self.vision_stats["votes"])
                details = [f"{name} {n}/5" for name, n in votes]
                details += [f"{name} 2D만" for name, _ in self.vision_stats["pending"]]
                if details:
                    self.note("색상별 3D 확정  ·  " + "  ·  ".join(details))
                if "archive" in self.vision_stats:
                    self.note("최근 미확정 RGB-D · " + self.vision_stats["archive"])
            self.points = p
            self.view.cube_labels = self.vision_stats.get("labels", [])
            self.view.cubes = p
            if len(p):
                inside = self.vision_stats.get("inside", [])
                self.select(inside.index(True) if True in inside else 0)
                if initial and (not inside or any(inside)):
                    self.calculate()
            else:
                self.video.render_rgb(self.data[0][-1], faces=self.vision_stats.get("faces"), info=self.vision_stats)
                self.coords.setText(
                    "작업대 깊이 확인 실패 · 색상만 표시 · 좌표 계산 차단"
                    if not self.vision_stats.get("table_ok", True) else
                    "3D 확정 큐브 없음 · 가림과 깊이 확인 후 재촬영"
                )

        self.job("새로 촬영 후 인식 중" if refresh else "큐브 인식 중", analyze, found)

    def select(self, i):
        if self.busy or self.step or self.live or i >= len(self.points):
            return
        self.clear_plan()
        self.sel = i
        self.view.selected = i
        rgb, _, T, k = self.data
        pix = []
        for x, y, _ in self.points:
            p = np.linalg.inv(T) @ np.array([x, y, Z + SIDE / 2, 1.0])
            pix.append(tuple(np.rint(p[:2] / p[2] * k[:2] + k[2:]).astype(int)))
        self.pixels = pix
        self.video.render_rgb(rgb[-1], pix, i, self.vision_stats.get("faces"), info=self.vision_stats)
        x, y, yaw = self.points[i]
        flag = ""
        if self.arm:
            flag = self.vision_stats["labels"][i]
            if self.vision_stats.get("bias") is not None:
                flag += " · 깊이 보정 추정값"
            if not self.vision_stats["inside"][i]:
                flag += " · 집기 범위 밖"
            if self.vision_stats["pending"]:
                flag += " · RGB only는 깊이 미확인"
        self.coords.setText(
            f"{flag or 'SIM'}  {self.vision_stats['votes'][i]}/5장    선택  {i + 1} / {len(pix)}      X  {x * 1000:.1f}     Y  {y * 1000:.1f} mm     회전  {yaw:+.1f}°     ·     영상에서 클릭"
        )
        self.sync()

    def calculate(self):
        self.clear_plan()

        def made(res):
            poses, turn, dz = res
            self.original = np.array([tcp(q) for q in poses.values()])
            self.note(f"자세 4개 계산 완료   회전 {turn:+}°   높이 {dz:+} mm")
            self.approved_goals = np.array(list(poses.values()), copy=True)
            self.display_plan(poses)

        self.job(
            "목표 관절값 계산 중",
            lambda: compute(self.points[self.sel], self.limits),
            made,
        )

    def show_pose(self, i, q):
        for j, n in enumerate(np.r_[tcp(q) * 1000, q], 1):
            cell = self.table.item(i, j)
            cell.setText(f"{n:.2f}" if j <= 3 else f"{n:.3f}")
            if j > 3:
                lo, hi = self.limits[j - 4, :2]
                cell.setToolTip(f"J{j - 3} 목표 {n:.3f}°  ·  범위 {lo:g}° ~ {hi:g}°")

    def display_plan(self, p):
        self.poses = p
        self.goals = list(p.values())
        for i, q in enumerate(self.goals):
            self.show_pose(i, q)
        self.view.routes = []
        start = HOME
        for a in FLOW:
            if isinstance(a, int):
                self.view.routes.append(
                    np.array([tcp(x) for x in np.linspace(start, self.goals[a], 36)])
                )
                start = self.goals[a]
        self.info.setText(
            "상자 위치 고정 · 모의와 실물은 별도 진행 · 04는 복사본 검증 전용"
        )
        filename = "real.json" if self.arm else "demo.json"
        if self.arm and self.vision_stats.get("bias") is not None:
            filename = "estimated_preview.json"
        (self.logdir / filename).write_text(
            json.dumps({k: v.tolist() for k, v in p.items()}, indent=2)
        )
        self.sync()

    def edit_target(self):
        i = self.table.currentRow()
        if i not in range(len(NAMES)-1):
            self.note("수정할 자세 1~3 중 하나를 선택하세요")
            return
        d = W.QDialog(self)
        d.setWindowTitle(NAMES[i] + "  /  mm")
        l = W.QFormLayout(d)
        boxes = []
        for j, s in enumerate("XYZ"):
            b = W.QDoubleSpinBox()
            o = self.original[i, j] * 1000
            b.setRange(o - 2, o + 2)
            b.setSingleStep(0.1)
            b.setValue(tcp(self.goals[i])[j] * 1000)
            if i in (0, 2) and s == "Z":
                b.setValue(CARRY_Z * 1000)
                b.setEnabled(False)
                s = "Z (공통 이송 높이)"
            l.addRow(s, b)
            boxes.append(b)
        l.addRow(button("관절값 다시 계산", d.accept, "go"))
        if d.exec_():
            xyz = np.array([b.value() for b in boxes]) / 1000
            self.job(
                "좌표 수정 중",
                lambda: adjust(self.poses, i, xyz, self.limits),
                self.display_plan,
            )

    def review_path(self):
        if self.busy:
            return
        from path_review import Review

        self.review_window = Review(self)
        self.review_window.setAttribute(C.Qt.WA_DeleteOnClose)
        self.review_window.show()

    def sync(self):
        self.review.setEnabled(not self.busy)
        idle = not self.busy and not self.locked
        start = idle and self.step == 0
        hw = bool(self.arm)
        ready = not hw or self.arm.limits is not None
        self.link.setEnabled(idle and (not hw or self.step in (0, len(FLOW))))
        self.sample.setEnabled(idle and not hw)
        self.jawprep.setEnabled(start and hw and ready)
        self.query.setEnabled(start and hw)
        if not hw:
            self.alert.hide()
            self.teach_label.setText("티칭 —")
        self.off_button.setEnabled(False)
        self.ready.setEnabled(start and hw and ready)
        self.arm_only.setEnabled(start and hw and ready)
        self.stop.setEnabled(isinstance(self.arm, Left) and not self.locked)
        self.capture.setText("다음 큐브 · 재촬영" if hw and self.step == len(FLOW) else "01   촬영")
        self.capture.setEnabled(idle and (not hw or self.step in (0, len(FLOW))))
        self.reset.setVisible(not hw)
        self.reset.setEnabled(idle)
        self.find.setText("02   다시 촬영·인식" if hw and (self.live or self.vision_stats) else "02   큐브 인식")
        self.find.setEnabled(start and self.data is not None)
        inside = getattr(self, "vision_stats", {}).get("inside", [])
        self.calc.setEnabled(start and len(self.points) > 0 and (not inside or inside[self.sel]))
        self.edit.setEnabled(start and bool(self.poses))
        self.speed.setEnabled(start and hw)
        self.switch.setEnabled(hw and idle and self.data is not None)
        self.switch.setText("촬영본 보기" if self.live else "F 실시간 보기")
        self.source.setText(
            ("실시간" if self.live else "촬영본") if hw else "저장된 RGB-D"
        )
        a = FLOW[self.step] if self.poses and self.step < len(FLOW) else None
        allowed = not hw or (
            len(self.points) == 1 and bool(abs(self.points[self.sel][2]) <= MAX_CUBE_YAW)
        )
        for i, b in enumerate(self.moves + [self.closejaw, self.openjaw]):
            problem = (
                range_error(self.goals[i], self.limits)
                if hw and self.poses and i < len(NAMES)
                else ""
            )
            b.setToolTip("목표 한계 초과 · " + problem if problem else "")
            b.setEnabled(
                idle
                and not problem
                and ready
                and allowed
                and a == ([0, 1, 2, 3, "close", "open"][i])
            )
        self.view.highlight = (
            sum(isinstance(x, int) for x in FLOW[: self.step])
            if isinstance(a, int)
            else -1
        )
        self.view.q = self.q
        self.view.width_mm = self.widthmm
        self.view.update()
        self.progress.setText(f"진행   {self.step} / {len(FLOW)}")
        if not self.busy:
            if self.locked:
                msg = "정지 잠금 · 현장 확인 필요"
            elif hw and not ready and self.poses:
                msg = "수신 전용 · 경로 미리보기"
            elif hw and not self.poses and inside and not inside[self.sel]:
                msg = "집기 범위 밖 · 다른 큐브를 선택하세요"
            elif hw and self.vision_stats and not len(self.points):
                msg = "깊이 미확인 · 02로 다시 촬영·인식"
            elif len(self.points) and not self.poses:
                msg = "다음   /   03 자세 4개 계산"
            elif hw and not ready:
                msg = "① 제어 준비를 눌러 주세요"
            elif self.step == len(FLOW):
                msg = "복귀 완료"
            elif not self.poses:
                msg = (
                    "② 준비 이동 후 촬영"
                    if hw and max(abs(self.q - HOME)) > 0.2
                    else "촬영 → 인식 → 자세 계산"
                )
            elif not allowed:
                msg = f"미리보기 전용 · 실물은 단일 큐브 ±{MAX_CUBE_YAW:g}° 이내"
            else:
                msg = "다음   /   " + (
                    NAMES[a] + " 이동"
                    if isinstance(a, int)
                    else {"close": "집기", "open": "놓기"}[a]
                )
            self.status.setText(msg)

    def toggle_advanced(self):
        self.extra.setVisible(not self.extra.isVisible())
        self.advanced.setText(
            "개별 조작 닫기" if self.extra.isVisible() else "개별 조작"
        )

    def toggle(self):
        self.live = not self.live
        if not self.live:
            self.video.render_rgb(
                self.data[0][-1],
                self.pixels if len(self.points) else (),
                self.sel,
                getattr(self, "vision_stats", {}).get("faces"), info=getattr(self, "vision_stats", {}),
            )
        self.sync()

    def preview_f(self, status):
        # Display only. Never update the selected snapshot or motion plan.
        cam = self.cam
        now = time.monotonic()
        if self.busy or status != 0 or max(abs(self.q - HOME)) > 0.2:
            self.f_after = now
            self.f_preview = None
            self.video.render_rgb(cam.buf[-1][1])
            return
        frames = list(cam.buf)[-5:]
        if (
            len(frames) == 5
            and frames[0][0] > self.f_after
            and now - frames[0][0] < 0.35
            and (self.f_worker is None or not self.f_worker.is_alive())
        ):
            q = self.q.copy()

            def run():
                stats = {}
                try:
                    estimate(
                        np.stack([f[1] for f in frames]),
                        np.stack([f[2] for f in frames]),
                        GEO[1](q) @ GEO[2],
                        frames[-1][3],
                        depth_first=True,
                        stats=stats,
                    )
                    faces = stats
                except Exception as exc:
                    faces = None
                    if not isinstance(exc, ValueError):
                        traceback.print_exc()
                self.f_preview = (cam, frames[0][0], frames[-1][0], faces)

            self.f_worker = threading.Thread(target=run, daemon=True)
            self.f_worker.start()
        result = self.f_preview
        faces = None
        if (
            result
            and result[0] is cam
            and result[1] > self.f_after
            and now - result[2] < 0.3
        ):
            faces = result[3]
        self.video.render_rgb(cam.buf[-1][1], faces=faces.get("faces") if faces else None, live=True, info=faces)

    def flush_joints(self, final=False):
        buf = getattr(self.arm, "joint_buffer", None)
        if buf is None:
            return
        if self.joint_write and not self.joint_write.done() and not final:
            return
        self.joint_write = self.joint_writer.submit(self.joint_log.flush, self.logdir, buf)
        def report_error(f):
            try:
                warning = f.result()
            except Exception as exc:
                warning = "원본 관절 기록 오류 · " + str(exc)
            if warning:
                self.preparing.emit(warning)
        self.joint_write.add_done_callback(report_error)

    def tick(self):
        if self.arm:
            self.flush_joints()
            try:
                self.cam.fresh()
                self.q, self.widthmm, _, status, _ = self.arm.read(False)
                if self.live:
                    self.preview_f(status)
                else:
                    self.f_after = time.monotonic()
                raw = self.arm.latest[0x2A1][1]
                self.teach_label.setText(mode_description(raw))
                self.teach_label.setToolTip(controller_feedback(raw))
                reason = transition_block(raw)
                verified = getattr(self.arm, "last_read_limits", None)
                message = range_error(self.q, LIMITS if verified is None else verified)
                if message:
                    source = "저장 기준" if verified is None else "조회한 한계"
                    self.alert.setText(
                        f"현재 실측 · {source} 밖   {message}   |   {controller_feedback(raw)}"
                    )
                self.alert.setVisible(bool(message))
                self.off_button.setToolTip(
                    reason or "정지 확인 → 제한 조회 → 필요 시 티칭 OFF 및 CAN MOVE J"
                )
                self.off_button.setEnabled(
                    not self.busy and not self.locked and self.step == 0 and not reason
                )
                if reason and not self.busy and not self.locked:
                    self.status.setText(reason)
                self.view.q = self.q
                self.view.width_mm = self.widthmm
                self.view.update()
            except Exception as e:
                self.off_button.setEnabled(False)
                self.f_after = time.monotonic()
                if self.live and self.cam.buf:
                    self.video.render_rgb(self.cam.buf[-1][1])
                self.teach_label.setText("티칭 수신 대기")
                try:
                    measured = self.arm.read_joints()
                except Exception:
                    self.current.setText("관절 수신 확인 필요 · " + str(e)[:28])
                else:
                    self.current.setText("원본 관절각 (°) · " + str(e)[:28] + "\n"
                                         + "  ".join(f"{x:+.3f}" for x in measured))
                if self.live and (
                    self.cam.error
                    or not self.cam.buf
                    or time.monotonic() - self.cam.buf[-1][0] > 0.45
                ):
                    self.video.clear()
                    self.video.im = None
                    self.video.setText("영상 수신 중단")
                return
        self.current.setText(
            ("원본 실측" if self.arm else "모의")
            + f"   J1 – J6  (°)      폭  {self.widthmm:.1f} mm\n"
            + "  ".join(f"{x:+.3f}" for x in self.q)
        )

    def connect_arm(self):
        if self.arm:
            self.arm.close()
            self.flush_joints(final=True)
            self.cam.close()
            self.arm = self.cam = None
            self.live = False
            self.mode.setText("모의 실행   /   장치 미연결")
            self.link.setText("실물 연결")
            self.limits = LIMITS.copy()
            self.photo()
            return
        self.start_monitor()

    def start_monitor(self):
        cam = Camera()
        try:
            self.arm = Monitor()
        except Exception as e:
            cam.close()
            self.note(str(e))
            return
        self.cam = cam
        self.clean()
        self.live = True
        self.mode.setText("실물   /   왼팔")
        self.link.setText("연결 해제")
        self.video.clear()
        self.video.im = None
        self.note(f"수신 전용 · MOVE J 설정 {self.speed.currentData()}% · 미전송")

        def report():
            if not self.arm or self.arm.limits is not None:
                return
            try:
                self.cam.fresh()
                q, w, _, st, _ = self.arm.read(False)
                buf = list(self.cam.buf)
                require(len(buf) > 1 and buf[-1][0] > buf[0][0], "영상 갱신 대기")
                self.note(
                    f"RGB-D {len(buf)}장 갱신 · J1~6 {q.round(2)} · 폭 {w:.1f} mm"
                )
            except Exception as e:
                self.note("수신 확인 필요  " + str(e))

        if "--vision-preview" in sys.argv:

            def preview_once():
                if (
                    isinstance(self.arm, Monitor)
                    and not self.busy
                    and self.data is None
                    and not self.locked
                ):
                    self.photo(preview=True)

            C.QTimer.singleShot(4100, preview_once)
        for ms in (3500, 8000):
            C.QTimer.singleShot(ms, report)
        self.sync()

    def ask_control(self):
        if self.busy or self.step or self.locked or not self.arm:
            return
        pct = self.speed.currentData()
        if (
            W.QMessageBox.question(
                self,
                "CAN 제어 준비",
                f"왼팔 단독, 외부 제어기 종료, 빈 그리퍼, 작업 공간과 비상정지를 확인했습니까?\n모드 변경 시 팔의 유지력이 달라질 수 있습니다.\n관절 한계를 먼저 읽고 필요할 때만 티칭 OFF와 CAN MOVE J({pct}%)를 요청합니다. 이동 목표는 보내지 않습니다.",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        self.clean()
        self.live = True
        if not self.acquire_left():
            self.sync()
            return

        def handover():
            time.sleep(0.25)
            require(self.permit(), "외부 제어 프로그램 감지")
            return self.arm.prepare_control(pct, self.preparing.emit)

        self.job("현재 자세에서 제어 준비 중", handover, self.apply_limits)

    def apply_limits(self, limits):
        self.limits = limits
        self.note("제어 준비 완료 · CAN MOVE J / 티칭 OFF / 6축 제한 수신")
        (self.logdir / "limits.json").write_text(json.dumps(limits.tolist()))

    def read_limits(self):
        if (
            W.QMessageBox.question(
                self,
                "실물 제어 전 확인",
                "실물 동작 미검증 버전입니다. 왼팔 단독, 외부 제어기 종료, 빈 그리퍼, 고정 상자와 보정 위치, 주변 및 물리 비상정지를 확인했습니까?\n확인 후 관절 제한만 조회합니다. 이동은 별도 버튼으로 실행합니다.",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        self.clean()
        self.live = True
        if not self.acquire_left():
            return

        def query():
            time.sleep(0.25)
            return self.arm.query()

        self.job("기기 제한 조회 중", query, self.apply_limits)

    def acquire_left(self):
        if isinstance(self.arm, Monitor):
            try:
                self.cam.fresh()
                active = Left(self.cam)
            except Exception as e:
                self.note("조회 차단 · " + str(e))
                return False
            self.arm.close()
            self.flush_joints(final=True)
            self.arm = active
        self.arm.limits = None

        return True

    def prepare_width(self):
        if (
            W.QMessageBox.question(
                self,
                "빈 그리퍼",
                "센터 또는 준비 자세에서 빈 그리퍼를 37 mm로 조절합니다. 손가락 사이와 주변이 비어 있습니까?",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        self.clean()
        self.live = True

        self.job(
            "빈 그리퍼 조절",
            lambda: prepare_empty(self.arm, 1, self.preparing.emit, width_only=True),
            lambda res: self.note(f"폭 조절 완료 · {res[1]:.1f} mm"),
        )

    def confirm_speed(self, pct, title):
        if pct <= 3:
            return True
        return (
            W.QMessageBox.question(
                self,
                "실물 MOVE J 속도 확인",
                f"{title} · 명령 설정값 {pct}%\n기존 3% 시험 범위를 초과합니다. 이 경로와 속도에서 단계별 실물 검증을 마치고 현장 안전을 확인한 경우에만 실행하세요.\n이동을 실행할까요?",
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            == W.QMessageBox.Yes
        )

    def prepare(self, arm_only=False):
        if (
            W.QMessageBox.question(
                self,
                "준비 자세",
                (
                    "센터에서 준비 자세로 관절 목표만 1회 전송합니다. 그리퍼는 유지됩니다."
                    if arm_only
                    else "빈 그리퍼 폭을 37 mm로 맞춘 후 준비 자세로 이동합니다."
                )
                + "\n그리퍼 안과 주변, 이동 공간이 비어 있습니까?\n"
                + self.home_text,
                W.QMessageBox.Yes | W.QMessageBox.No,
                W.QMessageBox.No,
            )
            != W.QMessageBox.Yes
        ):
            return
        pct = self.speed.currentData()
        if not self.confirm_speed(pct, "준비 자세"):
            return
        self.clean()
        self.live = True

        def prepare_recorded():
            self.arm.trace = []
            try:
                require(self.permit(), "외부 제어 프로그램 감지")
                return prepare_empty(
                    self.arm, pct, self.preparing.emit, arm_only=arm_only
                )
            finally:
                if self.arm.trace:
                    try:
                        np.savetxt(
                            self.logdir / f"ready_{time.time_ns()}_{pct}pct.csv",
                            self.arm.trace,
                            delimiter=",",
                            header="monotonic_s,J1,J2,J3,J4,J5,J6,width_mm,effort,status",
                        )
                    except OSError as e:
                        self.preparing.emit(f"기록 저장 실패 {e}")

        self.job(
            "준비 자세 및 그리퍼 확인 중",
            prepare_recorded,
            lambda res: self.note(f"준비 완료 · 폭 {res[1]:.1f} mm · 촬영 가능"),
        )

    def action(self, a):
        self.note("작업 이동은 V4에서 실행하지 않습니다.")

    def halt(self):
        if not self.arm:
            return
        self.locked = True
        try:
            self.arm.halt()
            self.note("정지 요청 전송 · 물리 정지 확인 필요")
        except Exception as e:
            self.note("정지 전송 실패 " + str(e))
        self.sync()

    def closeEvent(self, e):
        if self.busy:
            e.ignore()
            return
        if self.arm:
            if self.view.carried and not self.locked:
                self.note("파지 중 · 놓기 전 종료 차단")
                e.ignore()
                return
            self.arm.close()
            self.flush_joints(final=True)
            self.cam.close()
        self.joint_writer.shutdown(wait=True)
        e.accept()


if __name__ == "__main__":
    raise SystemExit("V4는 combined.sh로 실행하세요")
