"""PiPER simulation workbench, no hardware access."""
import sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
work=here.parent.parent/'work'
path=here/'default.usda'
sys.argv=[sys.argv[0],"--portable-root",str(work/'bench-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension=","--/persistent/app/viewport/displayOptions=0"]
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
        "PiPER | Top or wrist",
        width=720,
        height=540,
        position_x=830,
        position_y=150,
        camera_path=Sdf.Path("/World/Piper/link6/WideRGB"),
    )
    for _ in range(10):
        app.update()
    wrist.dock_in(ui.Workspace.get_window(main.title), ui.DockPosition.RIGHT, 0.37)
    for _ in range(20):
        app.update()
    wrist.viewport_api.updates_enabled=True
    main.viewport_api.updates_enabled=True
    print("DOCKED",wrist.docked,flush=True)
    wrist.viewport_api.fill_frame = False
    wrist.viewport_api.resolution = (960, 540)
    wrist.viewport_api.camera_path = Sdf.Path("/World/Piper/link6/WideRGB")
    main.viewport_api.fill_frame = False
    main.viewport_api.resolution = (1080, 720)
    main.viewport_api.camera_path = Sdf.Path("/World/Overview")
    for _ in range(60):
        app.update()

    ref=ui.Window("PiPER | Add objects",width=520,height=320)
    from pxr import Usd
    import carb
    for vp in [main.viewport_api,wrist.viewport_api]:
        carb.settings.get_settings().set_bool(f"/persistent/app/viewport/{vp.id}/guide/grid/visible",False)
    from pxr import Gf,UsdGeom
    import omni.timeline
    sys.path.insert(0,str(here))
    import layout
    tl=omni.timeline.get_timeline_interface()
    layer=stage.GetSessionLayer()
    with Usd.EditContext(stage,layer):
        cam=UsdGeom.Camera.Define(stage,'/World/PlacementView')
        cam.CreateClippingRangeAttr((.01,4.))
        cam.CreateFocalLengthAttr(26.)
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.386,0,.65),Gf.Vec3d(.386,0,0),Gf.Vec3d(1,0,0)).GetInverse())
    def view(top):
        wrist.viewport_api.camera_path=Sdf.Path('/World/PlacementView' if top else '/World/Piper/link6/WideRGB')
    view(False)
    items=[]
    def change(new):
        if not tl.is_stopped():
            status.text='Stop the timeline first'
            return
        with Usd.EditContext(stage,layer):
            for k in ['/World/Block','/World/Cubes']:
                if layer.GetPrimAtPath(k):stage.RemovePrim(k)
            for item in new:layout.add(stage,item)
        items[:]=new
        active={x[0] for x in items}
        for i,b in enumerate(buttons,1):
            b.text=str(i)+('   [x]' if i in active else '')
        status.text=f'{len(items)} objects   |   Click a numbered spot to add or remove'
    def toggle(i):
        if any(x[0]==i for x in items):change([x for x in items if x[0]!=i]);return
        a=shapes[shape.model.get_item_value_model().as_int]
        c=colors[color.model.get_item_value_model().as_int]
        try:change(items+[(i,a,c,size.model.as_int,mass.model.as_int,yaw.model.as_int)])
        except ValueError as ex:status.text=str(ex)
    def save():
        try:status.text='Saved   layouts/'+layout.write(items).name
        except Exception as ex:status.text=str(ex)
    shapes=['Cube','Cylinder','Sphere'];colors=list(layout.colors)
    buttons=[]
    with ref.frame:
        with ui.VStack(spacing=4):
            with ui.HStack(height=27,spacing=4):
                ui.Button('Top view',clicked_fn=lambda:view(True))
                ui.Button('Wrist',clicked_fn=lambda:view(False))
                ui.Button('Observed cube',clicked_fn=lambda:change(observed))
                ui.Button('5 cubes',clicked_fn=lambda:change(layout.preset))
            with ui.HStack(height=25,spacing=4):
                shape=ui.ComboBox(0,*shapes)
                color=ui.ComboBox(0,*colors)
            with ui.HStack(height=20):
                for label in ['Size (mm)','Mass (g)','Yaw (deg)']:ui.Label(label)
            with ui.HStack(height=25,spacing=4):
                size=ui.IntDrag(min=10,max=45);size.model.set_value(25)
                mass=ui.IntDrag(min=1,max=200);mass.model.set_value(10)
                yaw=ui.IntDrag(min=-180,max=180);yaw.model.set_value(0)
            for row in range(3):
                with ui.HStack(height=28,spacing=4):
                    for col in range(3):
                        i=3*row+col+1
                        buttons.append(ui.Button(str(i),clicked_fn=lambda n=i:toggle(n)))
            with ui.HStack(height=27,spacing=4):
                ui.Button('Remove last',clicked_fn=lambda:change(items[:-1]))
                ui.Button('Clear',clicked_fn=lambda:change([]))
                ui.Button('Save layout',clicked_fn=save)
            status=ui.Label('Ready',height=21)
    for _ in range(10):app.update()
    ref.dock_in(ui.Workspace.get_window(wrist.title),ui.DockPosition.BOTTOM,0.51)
    import os,json
    observed=[(5,"Observed","Red",25,10,json.loads((here/"settings.json").read_text())["cube"][2])]
    change(observed if os.getenv("PREVIEW")=="1" else [])
    for _ in range(30):app.update()
    print('WORKBENCH_READY',ref.docked,flush=True)
    while app.is_running():
        app.update()
        time.sleep(.05)
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    app.close()
