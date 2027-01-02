"""Read-only review of the recorded MOVE J approach. No robot interface."""

from pathlib import Path
import csv, json, sys
from PyQt5 import QtWidgets as W

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "samples/incident_125111"


def within(q, start, goal):
    lo, hi = 0.0, 1.0
    for measured, a, b in zip(q, start, goal):
        if abs(b - a) <= 1e-9:
            continue  # fixed-axis limits are a separate check
        l, h = sorted(((measured - a - 0.6) / (b - a), (measured - a + 0.6) / (b - a)))
        lo, hi = max(lo, l), min(hi, h)
    return lo <= hi + 1e-12


class Review(W.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PiPER   /   경로 검사 비교   ·   오프라인")
        box = W.QVBoxLayout(self)
        box.setSpacing(12)
        box.setContentsMargins(22, 20, 22, 20)
        box.addWidget(
            W.QLabel("12:51:11   준비 자세 → 큐브 위    |    저장된 관절 기록")
        )
        box.addWidget(
            W.QLabel(
                "실물 경로 검사 ON 고정   ·   이 창은 로봇에 명령을 보내지 않습니다."
            )
        )
        self.switch = W.QPushButton()
        self.switch.setCheckable(True)
        self.switch.setChecked(True)
        self.switch.setObjectName("go")
        box.addWidget(self.switch)
        poses = json.loads((DATA / "real.json").read_text())
        with (DATA / "1798689071746988085.csv").open() as f:
            rows = [list(map(float, r)) for r in list(csv.reader(f))[1:]]
        self.rows = [[(r[0] - rows[0][0]) * 1000, *r[1:7]] for r in rows]
        self.ok = [within(r[1:], poses["home"], poses["above_pick"]) for r in self.rows]
        self.table = W.QTableWidget(len(rows), 8)
        self.table.setHorizontalHeaderLabels(
            ["경과 ms", *[f"J{i} °" for i in range(1, 7)], "판정"]
        )
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        box.addWidget(self.table)
        self.result = W.QLabel()
        self.result.setObjectName("accent")
        box.addWidget(self.result)
        box.addWidget(
            W.QLabel(
                "기록은 급정지 시점에서 끝납니다. 이후 경로와 도착 여부는 확인할 수 없습니다."
            )
        )
        self.switch.toggled.connect(self.refresh)
        self.refresh(True)
        self.resize(810, 620)

    def refresh(self, on):
        self.switch.setText("저장 기록 경로 검사    " + ("ON" if on else "OFF"))
        for i, row in enumerate(self.rows):
            label = ("범위 내" if self.ok[i] else "이탈") if on else "미검사"
            for j, v in enumerate(
                [f"{row[0]:.0f}", *[f"{x:.3f}" for x in row[1:]], label]
            ):
                self.table.setItem(i, j, W.QTableWidgetItem(v))
        self.result.setText(
            f"0.6° 경로 기준 초과   ·   {self.ok.count(False)} / {len(self.rows)}개 표본"
            if on
            else "경로 판정 생략   ·   실측 관절값만 표시"
        )


if __name__ == "__main__":
    app = W.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet((ROOT / "style.qss").read_text())
    w = Review()
    if "--test" in sys.argv:
        assert w.ok == [True] * 10 + [False]
        for label in ["미검사", "이탈"]:
            w.switch.click()
            assert w.table.item(10, 7).text() == label
        print("PASS ON/OFF/ON")
    else:
        w.show()
        sys.exit(app.exec_())
