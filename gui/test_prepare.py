from core import HOME, LIMITS, OPEN_MM, np
from hardware.device import Left, Encoder, clock
from preparation import prepare_empty
import struct


class Mock(Left):
    def __init__(self):
        self.encoder = Encoder()
        self.limits = LIMITS.copy()
        self.q = np.zeros(6)
        self.w = -0.07
        self.sent = []
        self.stuck = False
        self.stopped = False

    def stationary(self):
        return self.q, self.w

    def read(self):
        return self.q, self.w, 0, 0, clock()

    def halt(self):
        self.stopped = True

    def send(self, frames):
        self.sent.extend(frames)
        if frames[0][0] == 0x159:
            v, eff, code, zero = struct.unpack(">iHBB", frames[0][1])
            assert 0 <= v <= 37000 and (eff, code, zero) == (300, 1, 0)
            if not self.stuck:
                self.w = v / 1000
        if len(frames) in (3, 4):
            frames = frames[-3:]
            assert abs(self.w - 37) <= 0.6
            self.q = (
                np.array(struct.unpack(">6i", b"".join(b for _, b in frames))) / 1000
            )


def run():
    m = Mock()
    q, w = prepare_empty(m, 5, print)
    assert np.allclose(q, HOME) and w == 37
    assert [a for a, _ in m.sent[-4:]] == [0x151, 0x155, 0x156, 0x157]
    assert m.sent[-4][1][2] == 5 and not m.stopped
    assert all(a == 0x159 for a, b in m.sent[:-4])
    m.sent.clear()
    prepare_empty(m, 5, print)
    assert not m.sent
    m = Mock()
    m.stuck = True
    try:
        prepare_empty(m, 1, print)
    except RuntimeError:
        pass
    assert m.stopped and all(a == 0x159 for a, b in m.sent)
    m = Mock()
    m.w = -0.2
    try:
        prepare_empty(m, 1, print)
    except RuntimeError:
        pass
    else:
        raise AssertionError
    assert not m.sent
    m = Mock()
    m.w = 37
    prepare_empty(m, 1, print)
    assert len(m.sent) == 4
    m = Mock()
    m.q = HOME.copy()
    m.w = 36
    prepare_empty(m, 1, print)
    assert m.w == 37 and all(a == 0x159 for a, b in m.sent)
    print("PASS preparation")


if __name__ == "__main__":
    run()


class Independent(Mock):
    def __init__(self):
        super().__init__()
        self.w = 36.68
        self.path = []
        self.calls = 0

    def send(self, frames):
        self.calls += 1
        assert [k for k, _ in frames] == [0x151, 0x155, 0x156, 0x157]
        assert frames[0][1] == bytes([1, 1, 5, 0, 0, 0, 0, 0])
        assert struct.unpack(">6i", b"".join(b for _, b in frames[1:])) == (
            -4000,
            0,
            0,
            0,
            19000,
            0,
        )

    def read(self):
        if self.calls:
            self.q = np.array(self.path.pop(0)) if self.path else HOME.copy()
        return self.q, self.w, 0, int(bool(self.calls and self.path)), clock()


a = Independent()
a.path = [[-1, 0, 0, 0, 9.5, 0], [-2, 0, 0, 0, 17, 0]]
prepare_empty(a, 5, print, arm_only=True)
assert a.calls == 1 and not a.stopped
for bad in [[0, 0, 0, 0, 27, 0], [0, 0, 0, 1, 0, 0]]:
    a = Independent()
    a.path = [bad]
    try:
        prepare_empty(a, 5, print, arm_only=True)
    except RuntimeError as e:
        assert a.stopped and a.calls == 1
        print("PASS", e)
    else:
        raise AssertionError
for width, pct in [(0, 5), (37, 20)]:
    a = Independent()
    a.w = width
    try:
        prepare_empty(a, pct, print, arm_only=True)
    except RuntimeError:
        assert a.calls == 0
    else:
        raise AssertionError
print("PASS single 5% MOVE J; no gripper command")
