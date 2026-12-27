"""Standalone still comparison viewer. No physics steps or hardware I/O."""
import sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
work=here.parent.parent/'work'
path=here/'replay.usdc'
keys=['current','angle','cross','upper','low','front','tilt','home']
sys.argv=[sys.argv[0],"--portable-root",str(work/'p3-gui'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension=","--/persistent/app/viewport/displayOptions=0"]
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
        "PiPER | Phase 3 | Wrist RGB",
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

    ref=ui.Window("Phase 3 | Random trays | RGB-D",width=520,height=285)
    from pxr import Usd
    import carb
    for vp in [main.viewport_api,wrist.viewport_api]:
        carb.settings.get_settings().set_bool(f"/persistent/app/viewport/{vp.id}/guide/grid/visible",False)
    import omni.timeline,json
    from pxr import Gf
    tl=omni.timeline.get_timeline_interface()
    tl.set_auto_update(False)
    cases=json.loads((here/'index.json').read_text())
    st=dict(j=0,f=0.,rate=1.,play=True)
    def select(j):
        st.update(j=j%len(cases),f=0.,play=True)
    def seek(name):
        a=cases[st['j']]
        st.update(f=a['phases'].get(name,a['n']-1),play=False)
    with ref.frame:
        with ui.VStack(spacing=4):
            stat=ui.Label('Loading',height=26,style={'font_size':18})
            info=ui.Label('PhysX',height=22)
            with ui.HStack(height=28):
                ui.Button('Previous',clicked_fn=lambda:select(st['j']-1))
                ui.Button('Play / Pause',clicked_fn=lambda:st.update(play=not st['play']))
                ui.Button('Next',clicked_fn=lambda:select(st['j']+1))
                ui.Button('Speed',clicked_fn=lambda:st.update(rate={1.:2.,2.:.5,.5:1.}[st['rate']]))
            with ui.HStack(height=26):
                for name in ['tray_scan','observe','approach']:
                    ui.Button(name.replace('_',' ').title(),clicked_fn=lambda v=name:seek(v))
            with ui.HStack(height=26):
                for name in ['grasp','lift','carry','settle']:
                    ui.Button(name.title(),clicked_fn=lambda v=name:seek(v))
            detail=ui.Label('Tray pose',height=24)
    for _ in range(10):app.update()
    ref.dock_in(ui.Workspace.get_window(wrist.title),ui.DockPosition.BOTTOM,.43)
    for _ in range(20):app.update()
    def draw():
        a=cases[st['j']];i=min(a['n']-1,int(st['f']))
        tl.set_current_time((a['t']+i)/120)
        phase=next((k for k,v in a['phases'].items() if i<=v),'end')
        stat.text=f"Trial {a['id']:02d} / 27     {a['color_name'].title()} tray  {1000*a['edges'][0]:.0f} x {1000*a['edges'][1]:.0f} mm    {a['tray_angle']:.1f} deg"
        detail.text=f"RGB-D    X {a['box'][0]*1000:.1f}    Y {a['box'][1]*1000:.1f}    Height {(a['rim']-a['table'])*1000:.1f} mm    |   Cube {1000*a['size']:.1f} mm"
        info.text=f"{phase.upper()}     {i/120:.1f} s     {st['rate']}x     Recorded result: "+('PASS' if a['success'] else 'FAIL')
    print('GRID_READY',ref.docked,flush=True)
    select(1)
    jobs=[]
    for phase in ['tray_scan','observe','grasp','carry','settle']:
        seek(phase);draw()
        for _ in range(12):app.update()
        for title,vp in [('arm',main),('cam',wrist)]:
            jobs.append(capture_viewport_to_file(vp.viewport_api,file_path=str(here/f'{phase}_{title}.png')))
        for _ in range(5):app.update()
    print('PHASE3_READY',flush=True)
    select(0)
    last=time.monotonic()
    while app.is_running():
        now=time.monotonic()
        if st['play']:
            st['f']+=120*st['rate']*min(.08,now-last)
            if st['f']>=cases[st['j']]['n']:select(st['j']+1)
        last=now
        draw()
        app.update()
        time.sleep(.018)
except BaseException:
    import traceback
    traceback.print_exc()
finally:app.close()
