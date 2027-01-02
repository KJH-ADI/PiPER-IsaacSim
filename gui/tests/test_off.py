import env
from hardware import device as d
from unittest.mock import patch
import threading, struct


class Stub(d.Left):
    def __init__(self, teach, ack=True):
        self.encoder = d.Encoder()
        self.teach = teach
        self.ack = ack
        self.sent = []
        self.stop = threading.Event()
        self.error = ""
        self.cam = type("Camera", (), {"fresh": lambda self: None})()
        self.limits = None
        self.expected = 10
        self.status = 0

    def read(self, *a, **kw):
        t = d.clock()
        self.latest = {i: (t, bytes(8)) for i in range(0x2A5, 0x2A8)}
        self.latest[0x2A1] = (t, bytes([1, self.status, 1, self.teach, 0, 0, 0, 0]))
        self.latest[0x2A8] = (t, struct.pack(">ihBB", 36680, 0, 64, 0))
        for i in range(0x261, 0x267):
            self.latest[i] = (t, bytes([0] * 5 + [64, 0, 0]))
        return super().read(*a, **kw)

    def send(self, frames):
        self.sent.extend(frames)
        if self.ack:
            self.teach = 0


with patch.object(d, "identity", lambda: None), patch.object(d, "tx", lambda: 10):
    for code in (0, 1, 2, 3, 4, 5, 6, 7):
        m = Stub(code)
        try:
            m.read(stationary=True)
        except RuntimeError:
            assert code != 0
        else:
            assert code == 0
        try:
            print(m.request_teach_off())
        except RuntimeError:
            assert code not in (0, 2)
        else:
            assert code in (0, 2)
        assert m.sent == ([(0x150, bytes(8))] if code == 2 else [])
    m = Stub(2)
    m.status = 1
    try:
        m.request_teach_off()
    except RuntimeError:
        pass
    assert not m.sent
    m = Stub(2, False)
    try:
        m.request_teach_off()
    except RuntimeError as e:
        assert "전환 미확인" in str(e)
    else:
        raise AssertionError()
    assert len(m.sent) == 1
    print("PASS")
