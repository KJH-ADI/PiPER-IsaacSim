from test_off import Stub, patch, d
import numpy as np


class Arm(Stub):
    def __init__(self, raw):
        super().__init__(raw[3])
        self.raw = raw
        self.guard = d.threading.Lock()
        self.expected = 5

    def read(self, *args, **kwargs):
        result = super().read(*args, **kwargs)
        self.latest[0x2A1] = (d.clock(), self.raw)
        return result

    def send(self, frames):
        self.sent.extend(frames)
        if frames[0][0] == 0x150:
            self.raw = self.raw[:3] + bytes(5)
            self.teach = 0
        elif frames[0][0] == 0x151:
            self.raw = d.READY
        else:
            raise AssertionError

    def _query_rows(self):
        return np.array(
            [
                [-150, 150, 0.3],
                [0, 180, 0.3],
                [-170, 0, 0.3],
                [-100, 100, 0.3],
                [-70, 70, 0.3],
                [-170, 170, 0.3],
            ]
        )

    def query(self):
        self.stationary()
        assert self.raw == d.READY
        return "OK"


def test():
    now = [0]

    def sleep(t):
        now[0] += t

    with (
        patch.object(d, "identity", lambda: None),
        patch.object(d, "tx", lambda: 10),
        patch.object(d, "clock", lambda: now[0]),
        patch.object(d.time, "sleep", sleep),
    ):
        for h, seq in [
            ("0100010200000000", [336]),
            ("0100010000000000", []),
            ("0200000200000000", [336, 337]),
            ("0000000000000000", [337]),
        ]:
            arm = Arm(bytes.fromhex(h))
            assert arm.prepare_control(5, print).shape == (6, 3)
            assert [i for i, _ in arm.sent] == seq
        for h in [
            "0200000100000000",
            "0101010200000000",
            "0100010201000000",
            "0100010200000001",
        ]:
            arm = Arm(bytes.fromhex(h))
            try:
                arm.prepare_control(20, print)
            except RuntimeError:
                pass
            else:
                raise AssertionError
            assert not arm.sent
        with patch.object(d, "tx", side_effect=[10, 11]):
            arm = Arm(bytes.fromhex("0100010200000000"))
            try:
                arm.prepare_control(20, print)
            except RuntimeError:
                pass
            else:
                raise AssertionError
            assert not arm.sent

        class OffCenter(Arm):
            q = np.array([0.4, 1, -1, -2, 25, 5])

            def read(self, *a, **kw):
                r = super().read(*a, **kw)
                return (self.q, 69.65, *r[2:])

        trial = OffCenter(bytes.fromhex("0200000200000000"))
        trial.prepare_control(5, print)
        assert [i for i, b in trial.sent] == [336, 337]
        trial = OffCenter(bytes.fromhex("0200000200000000"))
        trial.q = np.array([0.407, -0.173, 0.242, -2.677, 25.879, 5.853])
        try:
            trial.prepare_control(5, print)
        except RuntimeError as e:
            assert "J2" in str(e) and "J3" in str(e)
            print(e)
        else:
            raise AssertionError
        assert not trial.sent
        print("PASS handover")


test()
