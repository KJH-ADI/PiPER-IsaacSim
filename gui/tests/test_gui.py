from env import C, ROOT
from core import FLOW, HOME, np


def run(win, app):
    from hardware.device import Encoder, MOVE_J_SPEEDS

    encoder = Encoder()
    assert not win.arm_only.isEnabled()
    assert win.speed.currentData() == 5
    for i, pct in enumerate(MOVE_J_SPEEDS):
        win.speed.setCurrentIndex(i)
        mode, goal = encoder.goal(HOME, win.speed.currentData())
        assert int(win.speed.currentText().split()[0]) == mode[0][1][2] == pct
    win.speed.setCurrentIndex(win.speed.findData(5))
    mode, _ = encoder.goal(HOME, win.speed.currentData())
    assert mode[0][1][2] == 5
    print("PASS GUI -> V3 0x151 ModeCtrl", mode[0][1].hex())
    t = C.QTimer(win)

    def next_step():
        if win.busy:
            return
        assert win.arm is None and win.cam is None
        if not win.poses:
            app.exit(2)
            return
        if win.step == 0:
            win.grab().save(str(ROOT / "preview.png"))
        keys = [*range(4), "close", "open"]
        buttons = win.moves + [win.closejaw, win.openjaw]
        enabled = [key for key, b in zip(keys, buttons) if b.isEnabled()]
        if win.step == 7:
            assert not enabled and np.allclose(win.q, HOME)
            win.photo()
            assert not win.poses
            assert np.allclose(
                [float(win.table.item(3, j).text()) for j in range(4, 10)], HOME
            )
            assert "J5  19°" in win.ready.toolTip()
            assert not any(b.isEnabled() for b in buttons)
            print("PASS 7 manual steps + persistent ready values")
            app.quit()
            return
        assert enabled == [FLOW[win.step]]
        buttons[keys.index(enabled[0])].click()
        assert not any(b.isEnabled() for b in buttons)

    t.timeout.connect(next_step)
    t.start(350)
    C.QTimer.singleShot(25000, lambda: app.exit(3))
