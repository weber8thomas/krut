"""Position exacte du photographe et mesures au mètre sur une photo d'archive.

    python pipeline/pose.py lire   <image> x0 y0 x1 y1 [--k 3]           agrandit une zone, avec les pixels gradués (pour relever des points)
    python pipeline/pose.py caler  <image> [--ecrire]                    calcule la prise de vue depuis data/poses/<image>.json
    python pipeline/pose.py mesure <image> ax ay bx by px,py [px,py ...] pixel -> (u, z) sur le mur a-b, u depuis a
    python pipeline/pose.py dresse <image> ax ay bx by z0 z1 [--ppm 90]  façade redressée, quadrillée tous les mètres

data/poses/<image>.json : {"points": [{"px": [u, v], "xyz": [x, y, z], "nom": "...", "poids": 1}], "libre": ["roll", "cy"]}
  z = null : seule la direction compte (arête verticale vue sans repère de hauteur). v = null : idem.
  Repères sûrs : angles et égouts de bâtiments encore debout (LiDAR), angles du cadastre au sol, flèche de la cathédrale.
Repère image : u vers la droite, v vers le bas, pixels du fichier. fov = angle horizontal, comme dans data/images.json.
"""
import argparse
import json
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from config import ROOT, WORK

KEYS = ("x", "y", "z", "heading", "pitch", "roll", "fov", "cx", "cy")
PRIOR = dict(x=6, y=6, z=0.5, heading=15, pitch=6, roll=2, fov=8, cx=60, cy=60)  # écarts plausibles autour du départ


def images():
    d = json.loads((ROOT / "data" / "images.json").read_text())
    return d.get("images", d)


def load(i):
    return cv2.imread(str(ROOT / images()[i]["file"]))


def camera(i):
    """Prise de vue : celle calée ici si elle existe, sinon celle du relevé."""
    c = dict(images()[i].get("camera") or {})
    f = ROOT / "data" / "poses" / f"{i}.json"
    if f.exists():
        c.update(json.loads(f.read_text()).get("camera", {}))
    return {k: float(c.get(k, 0)) for k in KEYS} if c else None


def axes(c):
    """Droite, haut, avant de l'appareil dans le repère local."""
    h, p, r = (math.radians(c[k]) for k in ("heading", "pitch", "roll"))
    f = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    s = np.array([math.cos(h), -math.sin(h), 0.0])
    t = np.cross(s, f)
    return math.cos(r) * s + math.sin(r) * t, -math.sin(r) * s + math.cos(r) * t, f


def project(c, X, size):
    w, h = size
    R, U, F = axes(c)
    d = np.asarray(X, float) - (c["x"], c["y"], c["z"])
    k = w / 2 / math.tan(math.radians(c["fov"]) / 2)
    q = np.maximum(d @ F, 1e-3)
    return np.stack([w / 2 + c["cx"] + k * (d @ R) / q, h / 2 + c["cy"] - k * (d @ U) / q], -1)


def ray(c, px, size):
    w, h = size
    R, U, F = axes(c)
    k = w / 2 / math.tan(math.radians(c["fov"]) / 2)
    d = F + R * (px[0] - w / 2 - c["cx"]) / k - U * (px[1] - h / 2 - c["cy"]) / k
    return d / np.linalg.norm(d)


def on_wall(c, px, a, b, size):
    """Pixel -> (u, z) sur le plan vertical a-b."""
    a, b = np.array(a, float), np.array(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    n = np.array([t[1], -t[0]])
    d = ray(c, px, size)
    s = (a - (c["x"], c["y"])) @ n / (d[:2] @ n)
    q = np.array([c["x"], c["y"], c["z"]]) + s * d
    return float((q[:2] - a) @ t), float(q[2])


def solve(i):
    f = ROOT / "data" / "poses" / f"{i}.json"
    d = json.loads(f.read_text())
    h, w = load(i).shape[:2]
    start = {**dict(roll=0, cx=0, cy=0, pitch=0), **{k: v for k, v in (d.get("depart") or images()[i].get("camera") or {}).items() if k in KEYS}}
    free = [k for k in KEYS if k in ("x", "y", "z", "heading", "pitch", "fov") or k in d.get("libre", ["roll"])]
    pts = d["points"]
    X = np.array([[*p["xyz"][:2], p["xyz"][2] if p["xyz"][2] is not None else start["z"]] for p in pts], float)

    def res(v, prior=True):
        c = {**start, **dict(zip(free, v))}
        uv = project(c, X, (w, h))
        r = []
        for p, q in zip(pts, uv):
            k = p.get("poids", 1)
            r.append(k * (q[0] - p["px"][0]) / 6)
            r.append(k * (q[1] - p["px"][1]) / 6 if p["px"][1] is not None and p["xyz"][2] is not None else 0)
        return np.array(r + ([(c[k] - start[k]) / PRIOR[k] for k in free] if prior else []))

    s = least_squares(res, [start[k] for k in free], loss="soft_l1", x_scale=[PRIOR[k] for k in free])
    c = {**start, **{k: float(v) for k, v in zip(free, s.x)}}
    cov = np.linalg.pinv(s.jac.T @ s.jac)
    e = res(s.x, False).reshape(-1, 2) * 6
    for p, q in zip(pts, e):
        print(f"  {p['nom'][:46]:46s} écart {q[0] / p.get('poids', 1):+7.1f} {q[1] / p.get('poids', 1):+7.1f} px")
    print("  prise de vue", {k: round(v, 2) for k, v in c.items()})
    print("  incertitude ", {k: round(float(v), 2) for k, v in zip(free, np.sqrt(np.diag(cov)))}, "| écart moyen", round(float(np.sqrt((e**2).sum(1)).mean()), 1), "px sur", w)
    return f, d, c, e


def grid(im, x0, y0, k, step):
    for x in range(-(-x0 // step) * step, x0 + im.shape[1] // k + 1, step):
        cv2.line(im, ((x - x0) * k, 0), ((x - x0) * k, im.shape[0]), (0, 255, 255), 1)
        cv2.putText(im, str(x), ((x - x0) * k + 2, 12), 0, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
    for y in range(-(-y0 // step) * step, y0 + im.shape[0] // k + 1, step):
        cv2.line(im, (0, (y - y0) * k), (im.shape[1], (y - y0) * k), (0, 255, 255), 1)
        cv2.putText(im, str(y), (2, (y - y0) * k - 2), 0, 0.42, (0, 0, 255), 1, cv2.LINE_AA)
    return im


def rectify(i, a, b, z0, z1, ppm=90):
    im = load(i)
    c, size = camera(i), (im.shape[1], im.shape[0])
    L = math.dist(a, b)
    H, W = round((z1 - z0) * ppm), round(L * ppm)
    t = (np.array(b) - a) / L
    u, z = np.meshgrid((np.arange(W) + 0.5) / ppm, z1 - (np.arange(H) + 0.5) / ppm)
    P = np.stack([a[0] + u * t[0], a[1] + u * t[1], z], -1)
    q = project(c, P.reshape(-1, 3), size).reshape(H, W, 2).astype("f4")
    out = cv2.remap(im, q[..., 0], q[..., 1], cv2.INTER_CUBIC, borderValue=(60, 60, 60))
    for x in range(int(L) + 1):
        cv2.line(out, (round(x * ppm), 0), (round(x * ppm), H), (0, 220, 255), 1)
        cv2.putText(out, f"{x}", (round(x * ppm) + 2, 12), 0, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    for y in range(math.ceil(z0), int(z1) + 1):
        cv2.line(out, (0, round((z1 - y) * ppm)), (W, round((z1 - y) * ppm)), (0, 220, 255), 1)
        cv2.putText(out, f"z{y}", (2, round((z1 - y) * ppm) - 2), 0, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["lire", "caler", "mesure", "dresse"])
    a.add_argument("id")
    a.add_argument("v", nargs="*")
    a.add_argument("--k", type=int, default=3)
    a.add_argument("--ppm", type=int, default=90)
    a.add_argument("--ecrire", action="store_true")
    a.add_argument("--out")
    o = a.parse_args()
    out = o.out or str(WORK / "check" / f"{o.cmd}_{o.id}.jpg")
    if o.cmd == "lire":
        im = load(o.id)
        x0, y0, x1, y1 = map(int, o.v) if o.v else (0, 0, im.shape[1], im.shape[0])
        k = o.k if o.v else 1
        q = cv2.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(out, grid(q, x0, y0, k, 50 if (x1 - x0) > 300 else 20))
        print(out)
    elif o.cmd == "caler":
        f, d, c, e = solve(o.id)
        if o.ecrire:
            d["camera"] = {k: round(v, 3) for k, v in c.items()}
            d["ecart_px"] = round(float(np.sqrt((e**2).sum(1)).mean()), 1)
            f.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    elif o.cmd == "mesure":
        h, w = load(o.id).shape[:2]
        A = [float(x) for x in o.v[:4]]
        for p in o.v[4:]:
            u, z = on_wall(camera(o.id), [float(x) for x in p.split(",")], A[:2], A[2:], (w, h))
            print(f"{p} -> u {u:.2f}  z {z:.2f}")
    else:
        A = [float(x) for x in o.v]
        cv2.imwrite(out, rectify(o.id, A[:2], A[2:4], A[4], A[5], o.ppm), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(out)
