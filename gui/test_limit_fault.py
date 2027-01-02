from core import HOME, OPEN_MM, np
from hardware import device as d
from unittest.mock import patch, Mock
import struct, threading

class Fake(d.Left):
    def __init__(self):
        self.cam = Mock()
        self.expected = 0
        self.error = ""
        self.stop = threading.Event()
        self.encoder = d.Encoder()
        self.limits = np.array([[-150,150,.3],[0,180,.3],[-170,0,.3],[-100,100,.3],[-70,70,.3],[-170,170,.3]])
        self.calls = 0
    def stationary(self):
        return HOME,OPEN_MM
    def send(self, frames):
        self.calls += 1
    def halt(self):
        self.stop.set()
    def read(self):
        t=d.clock()
        bad=self.calls>0
        self.latest={0x2a1:(t,bytes([1,0,1,0,int(bad),0,0,0])),
                     0x2a8:(t,struct.pack(">ihBB",37000,0,64,0)),
                     0x2a5:(t,struct.pack(">ii",-4000,-865 if bad else 0)),
                     0x2a6:(t,struct.pack(">ii",1062 if bad else 0,0)),
                     0x2a7:(t,struct.pack(">ii",19000,0))}
        self.latest.update({i:(t,bytes(5)+b'@'+bytes(2)) for i in range(0x261,0x267)})
        return super().read()

with patch.object(d,'tx',return_value=0):
    fake=Fake()
    try:
        fake.execute(HOME, HOME+[0,2,-2,0,0,0],OPEN_MM,5,'arm',False,task_b=True)
    except d.JointLimitFault as e:
        assert 'J2 -0.865' in str(e) and 'J3 +1.062' in str(e)
        assert fake.calls==1 and fake.stop.is_set()
        assert len(fake.trace)==2 and fake.trace[-1][2:4]==[-.865,1.062]
        print('PASS mock',e)
    else:
        raise AssertionError

# Replay the incident through the actual read checks, using synthetic CAN frames.
class Incident(Fake):
    def read(self):
        t=d.clock()
        self.latest={0x2a1:(t,bytes.fromhex('0100010001000000')),
                     0x2a8:(t,struct.pack(">ihBB",37030,-4,64,0)),
                     0x2a5:(t,struct.pack(">ii",-3931,1145)),
                     0x2a6:(t,struct.pack(">ii",33,0)),
                     0x2a7:(t,struct.pack(">ii",19018,0))}
        self.latest.update({i:(t,bytes(5)+b'@'+bytes(2)) for i in range(0x261,0x267)})
        return d.Left.read(self)

with patch.object(d,'tx',return_value=0):
    arm=Incident()
    try:
        arm.read()
    except d.JointLimitFault as e:
        assert e.row[3]==.033 and 'J3 +0.033°' in str(e) and '로봇 정상 보고' in str(e)
        print('PASS incident',e)
    else:
        raise AssertionError
    assert d.range_error(HOME,arm.limits)==''
    assert 'J3' in d.range_error(HOME+[0,0,.033,0,0,0],arm.limits)
    assert '비상정지' in d.controller_feedback(bytes.fromhex('0001010001000000'))

class Moving(Fake):
    def __init__(self, j3):
        super().__init__()
        self.j3 = j3

    def read(self):
        if not self.calls:
            return HOME, OPEN_MM, 0, 0, d.clock()
        if len(self.trace) == 1:
            q = np.array([-3.959, 1.145, self.j3, 0, 19.021, 0])
            raise d.JointLimitFault(q, self.limits, OPEN_MM, 0,
                                    bytes.fromhex('0100010001000000'), [d.clock()]*3)
        return dst, OPEN_MM, 0, 0, d.clock()

dst = np.array([-7., 117.59, -98.77, 0., 67.18, -11.])
for angle in (.031, .033, .043, .7, -171):
    arm = Moving(angle)
    try:
        arm.execute(HOME, dst, OPEN_MM, 5, 'arm', False, task_b=True)
    except RuntimeError as exc:
        assert arm.stop.is_set()
        assert (angle == .7 and '역행' in str(exc)) or (
            angle == -171 and isinstance(exc, d.JointLimitFault)), exc
    else:
        assert 0 < angle < .05 and not arm.stop.is_set()
    assert arm.calls == 1 and arm.trace[1][3] == angle
print('PASS moving J3 warning, raw trace, reversal and lower limit')

# Replay the observed return up to the first fault. Only the settling tail is synthetic.
from core import ROOT
recorded = np.loadtxt(ROOT/'logs/manual_1798889727285792341_9.csv', delimiter=',')
class ReturnArm(Fake):
    def __init__(self):
        super().__init__()
        self.path = iter(recorded)
        self.q = recorded[-1,1:7].copy()
    def stationary(self, *, home_arrival=False):
        if home_arrival:
            return d.Left.stationary(self, home_arrival=True)
        return recorded[0,1:7], recorded[0,7]
    def read(self, **kwargs):
        row = next(self.path, None)
        q, st = (self.q, 0) if row is None else (row[1:7], int(row[-1]))
        if d.range_error(q, self.limits):
            raise d.JointLimitFault(q,self.limits,36.68,85,bytes([1,0,1,0,st,0,0,0]),[d.clock()]*3)
        return q,36.68,85,st,d.clock()

with patch.object(d,'identity'), patch.object(d.time,'sleep',lambda _:None):
    arm = ReturnArm()
    result = arm.execute(recorded[0,1:7],HOME,36.68,5,'arm',False,task_b=True)
    assert result[0][1] == arm.home_j2_min == -.036 and arm.calls == 1 and not arm.stop.is_set()
    assert arm.stationary(home_arrival=True)[0][1] == -.036
    assert not d.home_j2_warning(arm.q,1,arm.limits)
    for value in (-.052, -.2, -.5):
        sample = arm.q.copy()
        sample[1] = value
        assert d.home_j2_warning(sample,0,arm.limits)
        assert not d.home_j2_warning(sample,1,arm.limits)
    for offset in ([0,-.465,0,0,0,0],[0,0,.001,0,0,0],[1,0,0,0,0,0]):
        assert not d.home_j2_warning(arm.q+offset,0,arm.limits)
    arm.q[1] = -2.053
    try:
        arm.stationary(home_arrival=True)
    except d.JointLimitFault:
        pass
    else:
        raise AssertionError("J2 lower limit bypassed")
print("PASS recorded HOME arrival, synthetic settling, isolated warning and hard limits")

with patch.object(d,'identity'), patch.object(d.time,'sleep',lambda _:None):
    recorded = np.loadtxt(ROOT/'logs/manual_1798895567007920438_7.csv', delimiter=',')
    assert recorded[-1,2] == -.052
    for transient, stable, ok in ((-.052,-.052,True),(-.5,0,True),(-.501,0,False),(-.3,-.3,False)):
        arm = ReturnArm()
        trace = recorded.copy()
        trace[-1,2] = transient
        arm.path = iter(trace)
        arm.q[1] = stable
        try:
            q, _ = arm.execute(trace[0,1:7],HOME,trace[0,7],20,'arm',False,task_b=True)
        except RuntimeError as e:
            assert not ok and arm.stop.is_set(), e
            assert isinstance(e,d.JointLimitFault) if transient < -.5 else '미정착' in str(e)
        else:
            assert ok and not arm.stop.is_set() and abs(q[1]) <= .2
            assert arm.home_j2_min == transient
print("PASS historical 30% trace replayed with 20% mock command, approach to HOME, simulated tails and J2 boundaries")
