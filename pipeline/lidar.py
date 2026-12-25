"""Lecture du LiDAR 2025 par fenêtre, dans le repère local."""
import numpy as np

from config import ORIGIN, RAW


def read_window(x0, y0, x1, y1, classes=None, step=1):
    """Dictionnaire de tableaux x, y, z, cls, rgb pour la fenêtre (mètres, repère local)."""
    import laspy
    from laspy.copc import Bounds

    out = []
    X0, Y0, X1, Y1 = x0 + ORIGIN[0], y0 + ORIGIN[1], x1 + ORIGIN[0], y1 + ORIGIN[1]
    for f in sorted((RAW / "lidar2025").glob("*.copc.laz")):
        tx, ty = map(int, f.name.split(".")[0].split("_"))
        if tx >= X1 or tx + 500 <= X0 or ty >= Y1 or ty + 500 <= Y0:
            continue
        with laspy.CopcReader.open(str(f)) as r:
            q = r.query(bounds=Bounds(mins=np.array([X0, Y0]), maxs=np.array([X1, Y1])))
            out.append(tuple(np.asarray(a)[::step] for a in (
                q.x, q.y, q.z, q.classification,
                np.stack([q.red, q.green, q.blue], 1) >> 8)))
    x, y, z, c, rgb = (np.concatenate(a) for a in zip(*out))
    m = np.ones(len(x), bool) if classes is None else np.isin(c, classes)
    return dict(x=x[m] - ORIGIN[0], y=y[m] - ORIGIN[1], z=z[m] - ORIGIN[2], cls=c[m], rgb=rgb[m].astype("uint8"))
