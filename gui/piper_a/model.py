"""USD geometry, forward and inverse kinematics."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from pxr import Gf, Usd, UsdGeom
from .settings import CONFIG, SCENE

B = '/World/piper_camera/'


def planner(s):
    """Read joint frames once and return the IK solver and forward model."""
    frames = []
    for i in range(1, 7):
        j = s.GetPrimAtPath(B + 'joints/joint' + str(i))

        def frame(k):
            get = lambda n: j.GetAttribute('physics:local' + n + str(k)).Get()
            return np.array(Gf.Matrix4d(1).SetRotate(Gf.Quatd(get('Rot')).GetNormalized()).SetTranslateOnly(Gf.Vec3d(*get('Pos')))).T
        frames.append((frame(0), np.linalg.inv(frame(1))))

    def fk(q):
        m = np.eye(4)
        for (a, b), angle in zip(frames, q):
            r = np.eye(4)
            r[:3, :3] = R.from_euler('z', angle, degrees=True).as_matrix()
            m = m @ a @ r @ b
        return m

    def solve(pos, yaw, seed, tilt=0):
        goal = R.from_euler('zx', [0, 180], degrees=True).as_matrix()
        goal = R.from_euler('z', yaw, degrees=True).as_matrix() @ goal
        radial = np.arctan2(pos[1], pos[0])
        goal = R.from_rotvec(np.array([np.sin(radial), -np.cos(radial), 0]) * np.radians(tilt)).as_matrix() @ goal

        def err(q):
            m = fk(q)
            return np.r_[m[:3, 3] + m[:3, 2] * 0.125 - pos, 0.15 * R.from_matrix(m[:3, :3] @ goal.T).as_rotvec()]
        r = least_squares(err, seed, bounds=([-149, 0, -154, -104, -69.8, -119], [149, 179, 0, 104, 69.8, 119]), gtol=1e-11)
        return (r.x, np.linalg.norm(r.fun))
    return (solve, fk)


def model(stage=None):
    if stage is None:
        stage = Usd.Stage.Open(str(SCENE))
    camera = stage.GetPrimAtPath(CONFIG["camera"])
    link = camera.GetParent().GetParent()
    if link.GetName() != "link6":
        raise ValueError("Unexpected wrist camera parent")
    local = UsdGeom.XformCache().ComputeRelativeTransform(camera, link)[0]
    mount = np.array(local).T @ np.diag([1, -1, -1, 1])
    box = np.array(stage.GetPrimAtPath("/World/OpenBin").GetAttribute("xformOp:translate").Get())
    solve, fk = planner(stage)
    return solve, fk, mount, box
