"""Read-only 7-stage playback. No device calls or motion transactions."""
import time
import numpy as np
from env import C
from core import FLOW, OPEN_MM, GEO
from manual_steps import endpoints, STAGES


class Playback:
    def init_playback(self):
        self.play_timer = C.QTimer(self)
        self.play_timer.setInterval(33)
        self.play_timer.timeout.connect(self.play_frame)
        self.play_index = None

    def cancel_playback(self):
        self.play_timer.stop()
        self.play_index = None
        self.view.preview_cube = None

    def toggle_playback(self):
        if self.busy or self.child or self.locked or self.step or not self.poses:
            return
        now = time.monotonic()
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.pause_time = now
        else:
            if self.play_index is None:
                self.play_index = 0
                self.play_goals = np.asarray(self.goals).copy()
                self.play_start = now
                self.sim_step = 1
                x, y, self.pick_yaw = self.points[self.sel]
                from piper_a.settings import Z
                wrist = GEO[1](self.play_goals[1])
                self.grasp = np.linalg.solve(wrist, [x,y,Z,1])
                self.pick_rot = wrist[:3,:3].copy()
                self.note("자동 모의 시작 · 실물 명령 없음")
            else:
                self.play_start += now - self.pause_time
            self.play_timer.start()
        self.sync()
        self.play_frame()

    def playback_sync(self):
        active = self.play_index is not None
        running = self.play_timer.isActive()
        self.auto_preview.setText(("일시정지" if running else "계속 재생") if active else "자동 모의")
        self.auto_preview.setEnabled(bool(self.poses) and not (self.busy or self.locked or self.child or self.step or self.preview_rows is not None))
        if not active:
            return
        for control in (self.rehearse,self.capture,self.find,self.calc,self.video,self.sample,
                        self.reset,self.switch,self.load_b,self.link,self.manual):
            control.setEnabled(False)
        self.sim_reset.setEnabled(True)
        self.legend.setText("자동 모의 · 실물 송신 없음 · 모의 종료로 복귀")
        self.show_stage()

    def show_stage(self):
        i = self.play_index
        self.progress.setText(f"모의 {i+1}/7 · {STAGES[i]}")
        self.status.setText(("재생 중" if self.play_timer.isActive() else "일시정지") + " · " + STAGES[i])

    def play_frame(self):
        i = self.play_index
        if i is None or not self.play_timer.isActive():
            return
        if self.locked or self.step or self.busy or self.child or not self.poses:
            self.end_simulation()
            return
        now = time.monotonic()
        src, dst, kind = endpoints(self.play_goals, i)
        seconds = np.clip(np.max(abs(dst-src))/45, .95, 3.) if kind == "arm" else .85
        if i in (0, len(FLOW)-1):
            seconds *= .5
        elapsed = now - self.play_start
        u = min(1., elapsed/seconds)
        t = u**3 * (10 - 15*u + 6*u*u)
        q = src + (dst-src)*t
        closed = t if i == 2 else 1-t if i == 5 else float(3 <= i <= 4)
        width = OPEN_MM + (25-OPEN_MM)*closed
        self.view.simulation = (q,width,False,False)
        self.view.preview_cube = None
        if i >= 2:
            wrist = GEO[1](q if i <= 5 else self.play_goals[2])
            position = (wrist @ self.grasp)[:3]
            rotation = wrist[:3,:3] @ self.pick_rot.T
            yaw = self.pick_yaw + np.degrees(np.arctan2(rotation[1,0],rotation[0,0]))
            if i >= 5:
                drop_time = max(0., elapsed-.15) if i == 5 else 1.
                position[2] = max(self.view.bin[2]+.0145, position[2]-4.905*drop_time**2)
            self.view.preview_cube = (position, yaw)
        self.view.update()
        if elapsed < seconds+.18:
            return
        if i == len(FLOW)-1:
            self.play_timer.stop()
            self.play_index = None
            self.sim_step = len(FLOW)
            self.sync()
            self.status.setText("자동 모의 완료 · 실물 송신 없음")
            self.note("자동 모의 7/7 완료 · 실물 송신 없음")
        else:
            self.play_index += 1
            self.sim_step = self.play_index+1
            self.play_start = now
            self.show_stage()
