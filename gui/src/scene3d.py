import ctypes as ct
import math
import numpy as np
from pxr import Usd, UsdGeom
from env import W, C, G
from piper_a import clearance as geo
from piper_a.settings import HOME, Z
from scipy.spatial.transform import Rotation

gl = ct.CDLL("libGL.so.1")


def fun(name, args):
    f = getattr(gl, "gl" + name)
    f.argtypes = [
        dict(i=ct.c_int, f=ct.c_float, d=ct.c_double, p=ct.c_void_p)[a] for a in args
    ]
    return f


for n, fmt in dict(
    ClearColor="ffff",
    Clear="i",
    Enable="i",
    Disable="i",
    MatrixMode="i",
    LoadIdentity="",
    LoadMatrixd="p",
    MultMatrixd="p",
    PushMatrix="",
    PopMatrix="",
    Ortho="dddddd",
    VertexPointer="iiip",
    ColorPointer="iiip",
    DrawArrays="iii",
    EnableClientState="i",
    DisableClientState="i",
    Color3f="fff",
    LineWidth="f",
    PointSize="f",
    Begin="i",
    End="",
    Vertex3d="ddd",
    Viewport="iiii",
).items():
    globals()[n] = fun(n, fmt)


def matrix(m):
    return np.ascontiguousarray(m.T, dtype="d")


def vertices(pts, colors):
    EnableClientState(32884)
    EnableClientState(32886)
    VertexPointer(3, 5126, 0, pts.ctypes.data)
    ColorPointer(3, 5126, 0, colors.ctypes.data)
    DrawArrays(4, 0, len(pts))
    DisableClientState(32886)
    DisableClientState(32884)


def meshdata(v, c):
    v = np.ascontiguousarray(v, dtype="f").reshape(-1, 3, 3)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.maximum(1e-10, np.linalg.norm(n, axis=1)[:, None])
    light = 0.60 + 0.37 * np.abs(n @ np.array([0.35, -0.45, 0.82]))
    return v.reshape(-1, 3), np.repeat(light[:, None] * np.array(c), 3, axis=0).astype(
        "f"
    )


def make_meshes():
    models = []
    for i, name in enumerate(
        ["arm_base"] + [f"link{j}" for j in range(1, 9)] + ["camera_link"]
    ):
        root = geo.s.GetPrimAtPath("/World/piper_camera/" + name)
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh) and "/visuals/" in str(p.GetPath()):
                m = np.asarray(geo.cache.ComputeRelativeTransform(p, root)[0])
                v = np.asarray(p.GetAttribute("points").Get()) @ m[:3, :3] + m[3, :3]
                v = v[np.asarray(p.GetAttribute("faceVertexIndices").Get())]
                col = (
                    (0.24, 0.31, 0.38) if i in (0, 1, 4, 6, 7, 8) else (0.84, 0.9, 0.96)
                )
                models.append((i, *meshdata(v, col)))
    return models


unit = np.array(
    [[x, y, z] for x in [-0.5, 0.5] for y in [-0.5, 0.5] for z in [-0.5, 0.5]]
)
faces = np.array(
    [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
)[:, [0, 1, 2, 2, 3, 0]]


def box(center, size, col, yaw=0):
    v = (unit * size) @ Rotation.from_euler(
        "z", yaw, degrees=True
    ).as_matrix().T + center
    vertices(*meshdata(v[faces], col))


def line(arr, col, width=2, mode=3):
    LineWidth(width)
    Color3f(*col)
    Begin(mode)
    for p in arr:
        Vertex3d(*p)
    End()


def transforms(q, opening):
    out = [np.eye(4)]
    for i, (a, b) in enumerate(geo.frames):
        m = np.eye(4)
        if i < 6:
            m[:3, :3] = Rotation.from_euler("z", q[i], degrees=True).as_matrix()
        elif i in (6, 7):
            m[2, 3] = (1 if i == 6 else -1) * opening / 2000
        out.append((out[-1] if i < 6 else out[6]) @ a @ m @ b)
    return out


class View(W.QOpenGLWidget):
    def __init__(self, binpos):
        super().__init__()
        self.setMinimumSize(410, 300)
        self.bin = binpos
        self.models = make_meshes()
        self.angle = -1.10
        self.elev = 0.60
        self.zoom = 0.86
        self.preview_cube = None
        self.simulation = None
        self.q = HOME
        self.width_mm = 37.0
        self.routes = []
        self.cube_labels = []
        self.cubes = []
        self.selected = 0
        self.carried = False
        self.placed = False
        self.highlight = -1
        self.setToolTip("드래그로 회전  ·  휠로 확대  ·  더블클릭으로 시점 복원")

    def mousePressEvent(self, e):
        self.last = e.pos()

    def mouseMoveEvent(self, e):
        delta = e.pos() - self.last
        self.last = e.pos()
        self.angle -= delta.x() * 0.009
        self.elev = min(1.54, max(0.08, self.elev + delta.y() * 0.008))
        self.update()

    def wheelEvent(self, e):
        self.zoom = np.clip(
            self.zoom * (0.9 if e.angleDelta().y() > 0 else 1.11), 0.3, 1.8
        )
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.angle = -1.10
        self.elev = 0.60
        self.zoom = 0.86
        self.update()

    def paintGL(self):
        ClearColor(0.91, 0.94, 0.95, 1)
        Clear(16640)
        Enable(2929)
        d = self.devicePixelRatioF()
        Viewport(0, 0, round(self.width() * d), round(self.height() * d))
        MatrixMode(5889)
        LoadIdentity()
        h = self.zoom * 0.5
        u = h * self.width() / max(self.height(), 1)
        Ortho(-u, u, -h, h, -4.0, 4.0)
        MatrixMode(5888)
        a, e = self.angle, self.elev
        x = np.array([-math.sin(a), math.cos(a), 0])
        z = np.array(
            [math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]
        )
        m = np.eye(4)
        m[:3, :3] = [x, np.cross(z, x), z]
        m[:3, 3] = -m[:3, :3] @ np.array([0.24, 0, 0.185])
        mat = matrix(m)
        LoadMatrixd(mat.ctypes.data)
        box([0.26, 0, -0.025], [0.96, 0.76, 0.032], [0.99, 1, 1])
        for t in np.arange(-0.35, 0.36, 0.05):
            line([[-0.22, t, -0.0088], [0.74, t, -0.0088]], (0.77, 0.82, 0.85), 1)
        for t in np.arange(-0.2, 0.74, 0.05):
            line([[t, -0.38, -0.0088], [t, 0.38, -0.0088]], (0.77, 0.82, 0.85), 1)
        box([0, 0, -0.004], [0.16, 0.16, 0.009], [0.51, 0.59, 0.65])
        x, y, bz = self.bin
        box([x, y, bz + 0.001], [0.145, 0.092, 0.002], [0.8, 0.86, 0.91])
        for sign in [-1, 1]:
            box([x + 0.071 * sign, y, bz + 0.025], [0.003, 0.092, 0.05], [1, 1, 1])
            box([x, y + 0.045 * sign, bz + 0.025], [0.145, 0.003, 0.05], [1, 1, 1])
        q, width, carried, placed = self.simulation or (self.q, self.width_mm, self.carried, self.placed)
        ts = transforms(q, width)
        for i, v, c in self.models:
            PushMatrix()
            mat = matrix(ts[i])
            MultMatrixd(mat.ctypes.data)
            vertices(v, c)
            PopMatrix()
        palette = {"Red": [0.92, 0.17, 0.12], "Yellow": [1, 0.82, 0.07],
                   "Green": [0.12, 0.75, 0.33], "Blue": [0.07, 0.42, 0.92]}
        for j, (x, y, yaw) in enumerate(self.cubes):
            pos = [x, y, Z]
            if j == self.selected:
                if self.preview_cube is not None:
                    pos, yaw = self.preview_cube
                if carried:
                    pos = ts[6][:3, 3] + ts[6][:3, 2] * 0.1285
                if placed:
                    pos = self.bin + [0, 0, 0.0145]
            label = self.cube_labels[j] if j < len(self.cube_labels) else ""
            fallback = [1, 0.49, 0.09] if j == self.selected else [0.44, 0.56, 0.59]
            box(pos, [0.025] * 3, palette.get(label, fallback), yaw)
            if j == self.selected and label in palette:
                ring = [[pos[0]+.022*math.cos(t), pos[1]+.022*math.sin(t), pos[2]-.011]
                        for t in np.linspace(0, 2*math.pi, 40)]
                line(ring, (0.12, 0.25, 0.35), 2)
        Disable(2929)
        for j, path in enumerate(self.routes):
            line(
                path,
                (1, 0.45, 0.05) if j == self.highlight else (0.01, 0.52, 0.54),
                3 if j == self.highlight else 2,
            )
            PointSize(8)
            line(path[-1:], (0.01, 0.29, 0.35), 1, 0)
