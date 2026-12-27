"""Standalone still comparison viewer. No physics steps or hardware I/O."""
import sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
work=here.parent.parent/'work'
path=here/'scene.usda'
keys=['current','angle','cross','upper','low','front','tilt','home']
sys.argv=[sys.argv[0],"--portable-root",str(work/'servo-gui'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension=","--/persistent/app/viewport/displayOptions=0"]
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=False,window_width=1800,window_height=1000,multi_gpu=False,limit_cpu_threads=6))
import omni.usd
try:
    omni.usd.get_context().open_stage(str(path))
    for _ in range(35): app.update()
    stage=omni.usd.get_context().get_stage()
    from omni.kit.viewport.utility import (
        get_active_viewport_window,
        create_viewport_window,
        capture_viewport_to_file,
    )
    import omni.ui as ui
    from pxr import Sdf

    for _ in range(40):
        app.update()
    main = get_active_viewport_window()
    print("MAIN", main.title, flush=True)
    wrist = create_viewport_window(
        "PiPER | Residual RL | Wrist RGB",
        width=720,
        height=540,
        position_x=830,
        position_y=150,
        camera_path=Sdf.Path("/World/Piper/link6/WideRGB"),
    )
    for _ in range(10):
        app.update()
    wrist.dock_in(ui.Workspace.get_window(main.title), ui.DockPosition.RIGHT, 0.36)
    for _ in range(20):
        app.update()
    wrist.viewport_api.updates_enabled=True
    main.viewport_api.updates_enabled=True
    print("DOCKED",wrist.docked,flush=True)
    wrist.viewport_api.fill_frame = False
    wrist.viewport_api.resolution = (800, 450)
    wrist.viewport_api.camera_path = Sdf.Path("/World/Piper/link6/WideRGB")
    main.viewport_api.fill_frame = False
    main.viewport_api.resolution = (1080, 720)
    main.viewport_api.camera_path = Sdf.Path("/World/Overview")
    for _ in range(60):
        app.update()

    ref=ui.Window("Phase 4 | PhysX replay",width=520,height=285)
    from pxr import Usd
    import carb
    for vp in [main.viewport_api,wrist.viewport_api]:
        carb.settings.get_settings().set_bool(f"/persistent/app/viewport/{vp.id}/guide/grid/visible",False)
    import omni.timeline,json
    from pxr import Gf
    tl=omni.timeline.get_timeline_interface()
    tl.set_auto_update(False)
    sys.path.insert(0,str(here))

    from sim.mirror_kinematics import apply_recorded_pose
    from pxr import UsdGeom,UsdPhysics
    stage.SetEditTarget(stage.GetSessionLayer())
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.IsA(UsdPhysics.Joint):UsdPhysics.Joint(p).CreateJointEnabledAttr(False)
    block=stage.GetPrimAtPath('/World/Block')
    xf=UsdGeom.Xformable(block);xf.ClearXformOpOrder()
    op=xf.AddTransformOp(opSuffix='shown')
    import numpy as np
    cases=json.loads((here/'schedule.json').read_text())
    st=dict(j=0,f=0.,rate=2.,play=True)
    def select(j):
        j=j%len(cases);c=cases[j]
        while not (here/'trials'/f"{c['scene']:02}_1"/'result.json').exists():
            j=(j+1)%len(cases);c=cases[j]
        d=here/'trials'/f"{c['scene']:02}_1"
        data=json.loads((d/'trace.json').read_text())
        result=json.loads((d/'result.json').read_text())
        st["dir"]=d
        st.update(j=j,f=0.,play=True,data=data,result=result)
        print('SHOW',j,c['group'],result['success'],flush=True)
    def seek(key):
        t=st['data']
        st.update(f=next((i for i,r in enumerate(t) if r['phase']==key),len(t)-1),play=False)
    with ref.frame:
        with ui.VStack(spacing=4):
            stat=ui.Label('Loading',height=26,style={'font_size':18})
            info=ui.Label('',height=22)
            detail=ui.Label('',height=22)
            with ui.HStack(height=29):
                ui.Button('Prev scene',clicked_fn=lambda:select(st['j']-1))
                ui.Button("Restart",clicked_fn=lambda:select(st["j"]))
                ui.Button('Next scene',clicked_fn=lambda:select((st["j"]+1)%len(cases)))
            with ui.HStack(height=29):
                ui.Button('Play / Pause',clicked_fn=lambda:st.update(play=not st['play']))
                ui.Button('Speed',clicked_fn=lambda:st.update(rate={1.:2.,2.:.5,.5:1.}[st['rate']]))
                for name in ["observe","approach","grasp","carry","settle"]:
                    ui.Button(name.title(),clicked_fn=lambda v=name:seek(v))
    for _ in range(10):app.update()
    ref.dock_in(ui.Workspace.get_window(wrist.title),ui.DockPosition.BOTTOM,.41)
    def draw():
        j=st['j'];i=min(len(st['data'])-1,int(st['f']))
        r=st['data'][i];a=st['result']
        apply_recorded_pose(stage,r['q'])
        for attr,v in zip((op,),r['objects']):
            m=Gf.Matrix4d(1).SetRotate(Gf.Quatd(v[3],Gf.Vec3d(*v[4:]))).SetTranslateOnly(Gf.Vec3d(*v[:3]))
            attr.Set(Gf.Matrix4d().SetScale(.025)*m)
        updates=[u for u in a['updates'] if u['tick']<=i and 'delta' in u]
        shift=1000*np.sum([u['delta'] for u in updates],axis=0) if updates else [0.,0.]
        stat.text=f"Trial {j+1:02} / 36  |  Slot {cases[j]['slot']}  |  Yaw {cases[j]['yaw']:.1f} deg"
        if time.monotonic()-st.get('sync',0)>.25:
            (here/'selected').write_text(str(st['dir']))
            st['sync']=time.monotonic()
        info.text=a['group'].upper()+f" | XY correction {shift[0]:+.2f}, {shift[1]:+.2f} mm"
        detail.text=f"PhysX replay   {st['rate']}x   |   {r['phase'].upper()}   |   "+('PASS' if a['success'] else 'STOP')
    jobs=[]
    select(0)
    for phase in ["observe","grasp","carry","settle"]:
        seek(phase);st['f']+=40;draw()
        for _ in range(18):app.update()
        for title,vp in [('arm',main),('cam',wrist)]:
            jobs.append(capture_viewport_to_file(vp.viewport_api,file_path=str(here/f'{phase}_{title}.png')))
        for _ in range(5):app.update()
    print('SERVO_READY',ref.docked,flush=True)
    select(0);last=time.monotonic()
    while app.is_running():
        now=time.monotonic()
        if st['play']:
            st['f']+=120*st['rate']*min(.08,now-last)
            if st['f']>=len(st['data']):select((st["j"]+1)%len(cases))
        last=now
        draw();app.update();time.sleep(.018)
except BaseException:
    import traceback
    traceback.print_exc()
finally:app.close()
