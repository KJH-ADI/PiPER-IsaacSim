"""Standalone still comparison viewer. No physics steps or hardware I/O."""
import sys,time
from pathlib import Path
here=Path(__file__).resolve().parent
work=here.parent.parent/'work'
path=here/'empty.usda'
keys=['current','angle','cross','upper','low','front','tilt','home']
sys.argv=[sys.argv[0],"--portable-root",str(work/'empty-kit'),"--/app/enableTelemetry=false","--/isaac/startup/ros_bridge_extension=","--/persistent/app/viewport/displayOptions=0"]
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
        "Left PiPER | Empty table",
        width=720,
        height=540,
        position_x=830,
        position_y=150,
        camera_path=Sdf.Path("/World/Piper/link6/WristRGB"),
    )
    for _ in range(10):
        app.update()
    wrist.dock_in(ui.Workspace.get_window(main.title), ui.DockPosition.RIGHT, 0.45)
    for _ in range(20):
        app.update()
    wrist.viewport_api.updates_enabled=True
    main.viewport_api.updates_enabled=True
    print("DOCKED",wrist.docked,flush=True)
    wrist.viewport_api.fill_frame = False
    wrist.viewport_api.resolution = (640, 480)
    wrist.viewport_api.camera_path = Sdf.Path("/World/Piper/link6/WristRGB")
    main.viewport_api.fill_frame = False
    main.viewport_api.resolution = (1080, 720)
    main.viewport_api.camera_path = Sdf.Path("/World/Overview")
    for _ in range(60):
        app.update()

    ref=ui.Window("D435 | Real snapshots",width=520,height=390)
    from pxr import Usd
    import carb
    for vp in [main.viewport_api,wrist.viewport_api]:
        carb.settings.get_settings().set_bool(f"/persistent/app/viewport/{vp.id}/guide/grid/visible",False)
    views=[Usd.Stage.Open(str(here/f)) for f in ['empty_'+k+'.usda' for k in keys]]
    def show(index):
        for j,img in enumerate(images): img.visible=j==index
        wrist.viewport_api.resolution=(1280,720)
        wrist.viewport_api.camera_path=Sdf.Path("/World/Piper/link6/"+"WideRGB")
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            key="/World/Piper/camera_link.xformOp:transform:recorded"
            stage.GetAttributeAtPath(key).Set(views[index].GetAttributeAtPath(key).Get())
            for i in range(1,9):
                key=f"/World/Piper/link{i}.xformOp:transform:recorded"
                stage.GetAttributeAtPath(key).Set(views[index].GetAttributeAtPath(key).Get())
            for i in range(1,7):
                key=f"/World/Piper/joints/joint{i}.drive:angular:physics:targetPosition"
                stage.GetAttributeAtPath(key).Set(views[index].GetAttributeAtPath(key).Get())
    with ref.frame:
        with ui.VStack():
            for row in range(2):
                with ui.HStack(height=25):
                    for j in range(row*4,row*4+4):
                        ui.Button(['Right','Angle','Middle','Upper','Low','Front','Tilt','Home'][j],clicked_fn=lambda i=j:show(i))
            with ui.ZStack():
                images=[ui.Image(str(here/f),fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT) for f in [k+'.png' for k in keys]]
    for _ in range(12): app.update()
    ref.dock_in(ui.Workspace.get_window(wrist.title),ui.DockPosition.BOTTOM,0.5)
    for _ in range(20): app.update()
    print("REFERENCE",ref.docked,ref.visible,flush=True)
    for index in [7,6,5,4,0,1,2,3]:
        show(index)
        for _ in range(45): app.update()
        tasks = []
        for win, name in [(main, "main"), (wrist, "wrist")]:
            print(
                "DISPLAY",
                name,
                win.visible,
                win.width,
                win.height,
                win.viewport_api.camera_path,
                win.viewport_api.resolution,
                flush=True,
            )
            try:
                tasks.append(
                    capture_viewport_to_file(
                        win.viewport_api,
                        file_path=str(
                            here / (keys[index]+"_" + name + ".png")
                        ),
                    )
                )
            except Exception as e:
                print(e)
        print("DUAL_READY", flush=True)
        for _ in range(12): app.update()
    while app.is_running():
        app.update()
        time.sleep(.075)
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
finally:
    app.close()
