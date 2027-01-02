"""Offline comparison of installed Controller and lab SDK. CAN sockets prohibited."""
import sys, socket, json, math, struct, subprocess, os
from pathlib import Path

def no_can(event, args):
    if event == "socket.__new__" and args[1] == socket.AF_CAN:
        raise PermissionError("offline comparison")

sys.addaudithook(no_can)
root = Path(__file__).resolve().parents[1] / "src"

def original():
    sys.path.insert(0,str(root.parents[1]/"PiPER_Controller"))
    from scripts.joint_control_window import JointControlWindow
    from PyQt5.QtWidgets import QApplication
    from piper_sdk import C_PiperInterface_V2
    class Sink:
        class CAN_STATUS:
            SEND_MESSAGE_SUCCESS = object()
        def __init__(self):
            self.rows=[]
        def SendCanMessage(self,key,data):
            self.rows.append([key,bytes(data).hex()])
            return self.CAN_STATUS.SEND_MESSAGE_SUCCESS
    app=QApplication([])
    sdk=C_PiperInterface_V2("offline-audit",False,can_auto_init=False)
    sink=Sink()
    sdk._C_PiperInterface_V2__arm_can=sink
    w=JointControlWindow(sdk)
    out={}
    for name,angles in json.load(sys.stdin).items():
        sink.rows=[]
        for slider,value in zip(w.sliders,angles,strict=True):
            slider.setValue(round(math.radians(value)*1000))
        updates=len(sink.rows)//4
        sink.rows=[]
        w.control_arm()
        slider_frames=sink.rows
        sink.rows=[]
        sdk.MotionCtrl_2(1,1,1,0)
        sdk.JointCtrl(*(round(v*1000) for v in angles))
        out[name]=dict(slider=slider_frames,exact=sink.rows,updates=updates)
    import can,csv
    incidents={}
    for ident in ('1798689814798012827','1798690195565724811','1798692738929980614'):
        with (root/'history/v1'/f'{ident}.csv').open() as f:
            rows=list(csv.reader(f))[1:]
        values=[round(float(x)*1000) for x in rows[-1][1:7]]
        for i in range(3):
            msg=can.Message(arbitration_id=0x2a5+i,is_extended_id=False,
                            data=struct.pack(">ii",*values[2*i:2*i+2]))
            sdk.ParseCANFrame(msg)
        state=sdk.GetArmJointMsgs().joint_state
        assert [getattr(state,f"joint_{i}") for i in range(1,7)] == values
        incidents[ident]=dict(mdeg=values,elapsed_ms=1000*(float(rows[-1][0])-float(rows[0][0])))
    out["incidents"]=incidents
    print(json.dumps(out))

def audit():
    from core import np
    from hardware.device import Encoder
    from pose_file import KEYS
    from piper_a.targets import preflight
    poses=json.loads((root/'logs/estimated_preview.json').read_text())
    limits=np.array(json.loads((root/'logs/limits.json').read_text()))
    preflight({k:np.round(poses[k],3) for k in KEYS},limits)
    env={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','QT_','LD_LIBRARY_PATH'))}
    env['QT_QPA_PLATFORM']='offscreen'
    data=json.loads(subprocess.check_output(['/opt/piper/venv/bin/python','-Bs',__file__,'--original'],
                                           text=True,input=json.dumps(poses),env=env))
    enc=Encoder()
    report={}
    for k in KEYS:
        mode,goal=enc.controller_b_goal(np.array(poses[k]),1)
        frames=[[key,b.hex()] for key,b in mode+goal]
        assert frames==data[k]['exact'],(k,frames,data[k])
        s=data[k]['slider']
        assert [x[0] for x in s]==[0x151,0x155,0x156,0x157]
        assert bytes.fromhex(s[0][1])[2]==50
        def decode(f):
            return np.array(struct.unpack('>6i',b''.join(bytes.fromhex(b) for _,b in f[1:])))
        delta=(decode(s)-decode(frames))/1000
        print(k,'slider minus V3 (degrees)',delta,'updates',data[k]['updates'])
        report[k]=dict(target_deg=poses[k],raw_frames_identical=True,slider_delta_deg=delta.tolist(),
                       lab=frames,controller=data[k])
    from hardware import device as hw
    import threading
    from unittest.mock import patch
    report["incidents"]=data["incidents"]
    for ident,row in data["incidents"].items():
        # Only joint fields are replayed. Other fields emulate fresh, healthy feedback.
        arm=object.__new__(hw.Left)
        arm.limits=limits
        arm.stop=threading.Event()
        arm.error=""
        arm.expected=0
        arm.cam=type("Fresh",(),{"fresh":lambda self: None})()
        t=hw.clock()
        arm.latest={0x2A1:(t,bytes.fromhex("0100010001000000")),
                    0x2A8:(t,struct.pack(">ihBB",37000,0,64,0))}
        for i in range(3):
            arm.latest[0x2a5+i]=(t,struct.pack(">ii",*row["mdeg"][2*i:2*i+2]))
        arm.latest.update({i:(t,bytes(5)+b"@"+bytes(2)) for i in range(0x261,0x267)})
        with patch.object(hw,"tx",return_value=0):
            assert np.array_equal(np.rint(arm.read(False)[0]*1000),row["mdeg"])
            try:
                arm.read(True)
            except hw.JointLimitFault as exc:
                assert exc.row[3]==row["mdeg"][2]/1000
                row["reason"]=hw.range_error(np.array(row["mdeg"])/1000,limits)
                print(ident,round(row["elapsed_ms"],2),"ms",row["reason"])
            else:
                raise AssertionError("Expected boundary rejection")
    (root/'logs/controller_parity.json').write_text(json.dumps(report,indent=2))
    print('PASS 4 poses, identical raw inputs, V2 vs V3, CAN disabled')

if __name__=='__main__':
    original() if '--original' in sys.argv else audit()
