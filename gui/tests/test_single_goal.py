from core import HOME, OPEN_MM, np, ROOT
from hardware.device import Left, Encoder, clock
import json, struct
from unittest.mock import patch

base=ROOT/'history/v2/before_single_goal'
poses={k:np.array(v) for k,v in json.loads((base/'real.json').read_text()).items()}
limits=np.array(json.loads((base/'limits.json').read_text()))
start=HOME.copy()
target=poses['above_pick']
rows=np.loadtxt(ROOT/'history/v2/1798688532766809164.csv',delimiter=',')
ready=np.loadtxt(ROOT/'history/v2/ready_1798687615472842734_5pct.csv',delimiter=',')
class Replay(Left):
    def __init__(self,path):
        self.encoder=Encoder()
        self.limits=limits.copy()
        self.path=iter(path)
        self.calls=[]
        self.stopped=False
    def stationary(self):
        return self.src,OPEN_MM
    def read(self):
        if not self.calls: return self.src,OPEN_MM,0,0,clock()
        q,st=next(self.path)
        return q,OPEN_MM,0,st,clock()
    def halt(self): self.stopped=True
    def send(self,frames): self.calls.append(frames)

def check(path,src=start,dst=target,ready_only=False,fail=None):
    arm=Replay(path)
    arm.src=src
    try:
        result=arm.execute(src,dst,OPEN_MM,5,'arm',False,ready_only=ready_only)
        assert not fail and not arm.stopped and max(abs(result[0]-dst))<=.2
    except RuntimeError as e:
        assert fail and fail in str(e) and arm.stopped,(fail,e)
    assert len(arm.calls)==1
    frames=arm.calls[0]
    assert [k for k,b in frames]==[0x151,0x155,0x156,0x157]
    assert frames[0][1][2]==5
    assert np.array_equal(struct.unpack('>6i',b''.join(b for k,b in frames[1:])),np.rint(dst*1000))
    return len(arm.trace)-1

with patch('hardware.device.time.sleep',lambda _:None):
    print('ready replay',check([(r[1:7],r[-1]) for r in ready],np.zeros(6),HOME,True))
    first=rows[-1,1:7]
    # Only the first post-command sample is real. The rest is synthetic.
    path=[(first,1)]+[(q,1) for q in np.linspace(start,target,101)[1:]]
    path += [(target,0)]*9+[(target,1)]+[(target,0)]*10
    assert check(path)==len(path)
    print('PASS incident sample, synthetic completion and ten consecutive arrivals')
    assert check([(start+[0,5,0,0,0,0],1)]+[(target,0)]*10)==11
    check([(start+[0,0,0,1,0,0],1)],fail='이동 범위')
    check([((start+target)/2,1),(start,1)],fail='역행')
    print('PASS unequal progress accepted, fixed axis and reversal stops')
    src=start
    for name in ['above_pick','pick','above_pick','above_bin','release','above_bin','home']:
        dst=poses[name]
        check([(q,1) for q in np.linspace(src,dst,101)]+[(dst,0)]*10,src,dst)
        src=dst
    print('PASS seven simulated joint moves, single batch per leg')

# Same production loop, simulated CAN writes and status timestamps.
class Repeated(Replay):
    def read(self):
        q,w,e,st,t = super().read()
        if not self.calls or not self.freeze:
            self.control_status_stamp = t
        return q,w,e,st,t

def repeat(path, dst, *, pct=1, freeze=False, fail=None):
    arm = Repeated(path)
    arm.src = HOME
    arm.freeze = freeze
    try:
        arm.execute(HOME,dst,OPEN_MM,pct,"arm",False,task_b=True,repeat_goal=True)
        assert fail is None
    except RuntimeError as exc:
        assert fail and fail in str(exc), exc
    assert all(batch == arm.calls[0] and batch[0][1][2] == 1 for batch in arm.calls)
    assert not arm.calls or len(arm.calls) == arm.goal_batches
    return arm

with patch('hardware.device.time.sleep',lambda _:None):
    path = [((HOME+target)/2,1),(target,1)] + [(target,0)]*10
    assert len(repeat(path,target).calls)==2
    assert len(repeat(path,target,freeze=True).calls)==1
    assert not repeat(path,target,pct=5,fail="1%").calls
    incidents = {
        "1798881812394596136": [-9.68629250874308,116.55039603652716,-97.28620720898047,
                               .00023186308772555684,68.73483924238982,7.31344933809139],
        "1798887839948712511": [-9.678784069853767,116.45295955921416,-97.12579226773582,
                               .00023197595613547907,68.6718607784591,7.320957499919156],
    }
    for ident, goal in incidents.items():
        recorded = np.loadtxt(ROOT/f"logs/manual_{ident}_1.csv",delimiter=",")
        for streaming in (False, True):
            arm = Repeated([(r[1:7],r[-1]) for r in recorded[1:]])
            arm.src, arm.freeze = HOME, False
            try:
                arm.execute(HOME,np.array(goal),OPEN_MM,1,"arm",False,
                            task_b=True,repeat_goal=streaming)
            except StopIteration:
                # Reached the end of recorded motion, with no evidence of arrival.
                assert len(arm.trace)==len(recorded)
                assert np.allclose(np.array(arm.trace)[1:,1:7],recorded[1:,1:7])
            else:
                raise AssertionError("Unexpected arrival on incomplete trace")
            print("PASS recorded prefix", ident, len(recorded), "repeat", streaming)
