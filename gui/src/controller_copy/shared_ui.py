"""Offline-only extension of the installed Joint Control window."""

import json, math, socket, struct, sys, time, hashlib
from datetime import datetime
from pathlib import Path


def offline(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise PermissionError("Controller B is offline")


sys.addaudithook(offline)

from PyQt5 import QtCore as C, QtWidgets as W
from scripts.joint_control_window import JointControlWindow
from piper_sdk import C_PiperInterface_V2

ROOT = Path(__file__).resolve().parent
from pose_file import KEYS, NAMES, ORDER, parse

class Memory:
    class CAN_STATUS:
        SEND_MESSAGE_SUCCESS = object()

    def __init__(self):
        self.rows = []

    def SendCanMessage(self, k, data):
        self.rows.append((k, bytes(data)))
        return self.CAN_STATUS.SEND_MESSAGE_SUCCESS


class OfflineGoals(JointControlWindow):
    def __init__(self):
        super().__init__(None)
        self.center_button.hide()
        self.random_button.hide()
        for s in self.sliders:
            s.valueChanged.disconnect()
            s.setEnabled(False)
        self.sdk = C_PiperInterface_V2(
            "offline-controller-b", False, can_auto_init=False
        )
        self.memory = Memory()
        self.sdk._C_PiperInterface_V2__arm_can = self.memory
        self.setMinimumWidth(300)
        self.setStyleSheet(
            "QLabel{color:#b9cde2} QSlider::groove:horizontal{height:5px;background:#30455d;border-radius:2px} QSlider::handle:horizontal{width:13px;margin:-4px 0;background:#58dfc0;border-radius:6px}"
        )

    def show_angles(self, values):
        for i, (s, l, v) in enumerate(zip(self.sliders, self.value_labels, values)):
            s.setValue(round(math.radians(v / 1000) * 1000))
            l.setText(f"J{i + 1}     {v / 1000:+.3f}°")

    def check_goal(self, values):
        self.memory.rows.clear()
        self.sdk.MotionCtrl_2(1, 1, 5, 0)
        self.sdk.JointCtrl(*values)
        frames = self.memory.rows
        if (
            [k for k, _ in frames] != [0x151, 0x155, 0x156, 0x157]
            or frames[0][1] != bytes([1, 1, 5, 0, 0, 0, 0, 0])
            or any(len(b) != 8 for _, b in frames)
            or struct.unpack(">6i", b"".join(b for _, b in frames[1:])) != values
        ):
            raise ValueError("SDK 출력과 목표 불일치")
        return tuple(frames)


def line(parent, *items):
    box = W.QHBoxLayout()
    parent.addLayout(box)
    for w in items:
        if w is None:
            box.addStretch()
        else:
            box.addWidget(w)


def label(text, kind=""):
    obj = W.QLabel(text)
    obj.setObjectName(kind)
    obj.setTextFormat(C.Qt.PlainText)
    return obj


class Window(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PiPER Controller B    /    Joint Control    ·    오프라인")
        self.resize(1190, 690)
        self.joints = OfflineGoals()
        root = W.QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 20)
        root.setSpacing(14)
        line(
            root,
            label("PiPER   /   Controller B", "title"),
            label("   JOINT CONTROL"),
            None,
            label(
                ("수신 전용" if "--monitor" in sys.argv else "오프라인")
                + "   •   실물 전송 차단",
                "badge",
            ),
        )
        self.source = label("")
        line(root,self.source,None,label("V3에서 받은 자세 4개","head"))
        row = W.QHBoxLayout()
        root.addLayout(row, 1)
        left = W.QVBoxLayout()
        row.addLayout(left, 5)
        right = W.QVBoxLayout()
        row.addLayout(right, 2)
        self.heading = label("준비 자세", "head")
        right.addWidget(self.heading)
        right.addWidget(self.joints, 1)
        right.addWidget(label("목표각 °   /   눈금 rad   •   실측값 아님"))
        left.addWidget(label("목표 자세 4개   /   관절각 (°)", "head"))
        t = self.table = W.QTableWidget(len(NAMES), 8)
        t.setHorizontalHeaderLabels(
            ["목표 자세", *[f"J{i}" for i in range(1, 7)], "모의 실행"]
        )
        t.verticalHeader().hide()
        t.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        t.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.Fixed)
        t.setColumnWidth(0, 122)
        t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        t.setSelectionMode(W.QAbstractItemView.SingleSelection)
        t.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        t.setFocusPolicy(C.Qt.NoFocus)
        t.setShowGrid(False)
        t.setAlternatingRowColors(True)
        t.verticalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        t.setMinimumHeight(276)
        self.buttons = []
        for i, name in enumerate(NAMES):
            t.setItem(i, 0, W.QTableWidgetItem(f"  {i + 1:02}   {name}"))
            b = W.QPushButton("이동")
            b.setObjectName("move")
            b.clicked.connect(lambda _, i=i: self.move(i))
            self.buttons.append(b)
            t.setCellWidget(i, 7, b)
        t.cellClicked.connect(lambda i, j: self.preview(i) if j < 7 else None)
        left.addWidget(t, 1)
        self.next = label("", "head")
        reset = W.QPushButton("순서 초기화")
        reset.clicked.connect(self.reset)
        line(left, self.next, None, reset)
        left.addWidget(
            label("권장 순서    ① → ② → ① → ③ → ④     ·     집기와 놓기는 제외")
        )
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(60)
        self.log.setFixedHeight(114)
        left.addWidget(self.log)
        self.status = label("", "badge")
        root.addWidget(self.status)
        self.load(Path(sys.argv[1]))

    def load(self, path):
        self.poses = None
        self.table.clearSelection()
        self.joints.memory.rows.clear()
        self.joints.hide()
        self.heading.setText("목표 없음")
        self.log.clear()
        for i, b in enumerate(self.buttons):
            b.setEnabled(False)
            for j in range(1, 7):
                self.table.setItem(i, j, W.QTableWidgetItem("—"))
        self.source.setText("불러온 파일 없음")
        self.next.setText("목표 확인 필요")
        try:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=sys.argv[2]: raise ValueError("목표 파일 변경")
            poses = parse(data, self.joints.joint_ranges)
            stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime(
                "%Y-%m-%d  %H:%M:%S"
            )
        except (ValueError, OSError, OverflowError) as e:
            self.status.setText("불러오기 차단   ·   " + str(e)[:95])
            return
        self.poses = poses
        self.source.setText(f"{path.name[:36]}    /    {stamp}    ·    저장된 목표")
        self.source.setToolTip(str(path))
        self.joints.show()
        for i, values in enumerate(poses):
            for j, v in enumerate(values, 1):
                item = W.QTableWidgetItem(f"{v / 1000:.3f}")
                item.setTextAlignment(C.Qt.AlignCenter)
                self.table.setItem(i, j, item)
            self.buttons[i].setEnabled(True)
        self.status.setText(
            "이동 버튼은 목표값만 검증합니다. 저장된 목표와 실측값은 별개이며 실물 송신은 차단됩니다."
        )
        self.reset()

    def reset(self):
        self.step = 0
        if self.poses:
            self.preview(len(NAMES)-1)
            self.log.appendPlainText(
                "준비 자세 기준   /   MOVE J 5% 모의 검증   ·   자동 실행 없음"
            )
            self.guide()

    def guide(self):
        for i,b in enumerate(self.buttons):
            b.setEnabled(self.step<len(ORDER) and ORDER[self.step]==i)
        self.next.setText(
            f"다음   {self.step + 1} / 5    ·    {NAMES[ORDER[self.step]]}"
            if self.step < len(ORDER)
            else "5 / 5    모의 순서 완료"
        )

    def preview(self, i):
        if self.poses:
            self.table.selectRow(i)
            self.joints.show_angles(self.poses[i])
            self.heading.setText("목표 미리보기   /   " + NAMES[i])

    def move(self, i):
        if not self.poses or self.step>=len(ORDER) or ORDER[self.step]!=i:
            return
        self.preview(i)
        try:
            frames = self.joints.check_goal(self.poses[i])
        except Exception as e:
            self.status.setText("모의 검증 실패   ·   " + str(e))
            return
        seq = self.step < len(ORDER) and i == ORDER[self.step]
        if seq:
            self.step += 1
        self.guide()
        self.log.appendPlainText(
            f"{datetime.now():%H:%M:%S}   {NAMES[i]}   /   {'순서 진행' if seq else '개별 검증'}   ·   목표 1세트   ·   6축 일치"
        )
        self.status.setText(
            f"검증 완료    /    {NAMES[i]}     •     SDK 프레임 {len(frames)}개    /    실물 송신 0건    /    실제 도착 미확인"
        )


if __name__ == "__main__":
    app = W.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet((ROOT / "style.qss").read_text())
    win = Window()
    if not win.poses:
        sys.exit(2)
    win.show()
    print("RECEIVED",json.dumps(win.poses),flush=True)
    if "--self-test" in sys.argv:
        assert not win.joints.memory.rows
        win.move(1)
        assert win.step==0
        for n,i in enumerate(ORDER,1):
            assert [j for j,b in enumerate(win.buttons) if b.isEnabled()]==[i]
            win.buttons[i].click()
            assert win.step==n
        assert not any(b.isEnabled() for b in win.buttons)
        print("PASS 5",flush=True)
        sys.exit(0)
    sys.exit(app.exec_())
