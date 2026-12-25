"""Position exacte d'un groupe de panoramas, calculée ensemble par photogrammétrie puis posée sur le LiDAR.

    PYTHONPATH=pipeline python pipeline/calage.py x0 y0 x1 y1 [--depuis 2024-10] [--pas 3]

Sortie : data/work/calage/poses.json, {id: {"R": 3x3 local -> caméra, "c": [x, y, z], "date", "hd"}}.
Repère caméra du panorama : x à droite, y vers le bas, z devant (centre de l'image). `project` et `perspective` s'en servent.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from config import WORK

OUT = WORK / "calage"
SIDE, FOV = 1100, 80.0
YAWS, PITCHES = range(0, 360, 60), (0, 38)  # degrés ; la seconde couronne voit les étages


def pano(p):
    """Panorama en pleine définition, gardé sur le disque."""
    f = WORK / "panos" / f"{p['id']}.jpg"
    if not f.exists():
        from fetch import download

        f.parent.mkdir(parents=True, exist_ok=True)
        download(p["hd"], f)
    return cv2.imread(str(f))


def rot(yaw, pitch):
    """Rotation panorama -> vue plane : lacet vers la droite, tangage vers le haut."""
    y, p = math.radians(yaw), math.radians(pitch)
    Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    return Rx @ Ry


def sample(im, d):
    """Lit le panorama dans les directions d (..., 3), repère caméra."""
    H, W = im.shape[:2]
    lon, lat = np.arctan2(d[..., 0], d[..., 2]), np.arctan2(-d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    return cv2.remap(im, (((lon / (2 * np.pi) + 0.5) % 1) * W - 0.5).astype("f4"), ((0.5 - lat / np.pi) * H - 0.5).astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def flat(im, R, w, h, fov):
    f = w / 2 / math.tan(math.radians(fov) / 2)
    x, y = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    return sample(im, np.stack([x, y, np.full_like(x, f)], -1) @ R)


def project(pose, X):
    """Points locaux (..., 3) -> pixels normalisés (u, v) du panorama et distance."""
    d = (np.asarray(X) - np.asarray(pose["c"])) @ np.asarray(pose["R"]).T
    r = np.linalg.norm(d, axis=-1)
    return np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5, 0.5 + np.arcsin(d[..., 1] / r) / np.pi, r


def rectify(im, pose, a, b, z0, z1, px, depth=0.0):
    """Vue redressée du plan vertical a-b (a à gauche vu de la rue), reculé de `depth` mètres vers l'intérieur
    (nombre, ou tableau à la taille de l'image, ligne 0 en haut)."""
    a, b = np.asarray(a, "f8"), np.asarray(b, "f8")
    L = np.linalg.norm(b - a)
    t = (b - a) / L
    n = np.array([t[1], -t[0]])
    u, z = np.meshgrid((np.arange(round(L * px)) + 0.5) / px, z1 - (np.arange(round((z1 - z0) * px)) + 0.5) / px)
    X = np.dstack([a[0] + t[0] * u - n[0] * depth, a[1] + t[1] * u - n[1] * depth, z])
    return sample(im, (X - np.asarray(pose["c"])) @ np.asarray(pose["R"]).T)


def perspective(im, pose, az, el, fov, w, h):
    """Vue plane depuis le panorama. az : degrés depuis le nord ; el : degrés vers le haut."""
    a, e = math.radians(az), math.radians(el)
    f = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    r = np.array([math.cos(a), -math.sin(a), 0])
    M = np.stack([r, np.cross(f, r), f])  # local -> vue ; y vers le bas
    return flat(im, M @ np.asarray(pose["R"]).T, w, h, fov)


def reconstruct(P):
    import pycolmap

    imgs, db, masks = OUT / "vues", OUT / "base.db", OUT / "masques"
    for d in (imgs, masks):
        d.mkdir(parents=True, exist_ok=True)
    db.unlink(missing_ok=True)
    views = [(y, p) for p in PITCHES for y in YAWS]

    def cut(p):
        if all((imgs / f"c{k:02d}" / f"{p['id']}.jpg").exists() for k in range(len(views))):
            return
        im = pano(p)
        for k, (y, q) in enumerate(views):
            d = imgs / f"c{k:02d}"
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"{p['id']}.jpg"), flat(im, rot(y, q), SIDE, SIDE, FOV), [1, 93])

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(cut, P))
    f = SIDE / 2 / math.tan(math.radians(FOV) / 2)
    rig = pycolmap.RigConfig(cameras=[pycolmap.RigConfigCamera(
        ref_sensor=k == 0, image_prefix=f"c{k:02d}/",
        cam_from_rig=None if k == 0 else pycolmap.Rigid3d(pycolmap.Rotation3d(rot(*v) @ rot(*views[0]).T), np.zeros(3)))
        for k, v in enumerate(views)])
    ro = pycolmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE", camera_params=f"{f},{SIDE / 2},{SIDE / 2}")
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = 3000
    pycolmap.extract_features(db, imgs, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=ro, extraction_options=eo)
    with pycolmap.Database.open(db) as d:
        pycolmap.apply_rig_config([rig], d)
    # Paires : panoramas proches, vues tournées du même côté.
    pairs = []
    for i, p in enumerate(P):
        near = sorted((math.hypot(p["x"] - q["x"], p["y"] - q["y"]), j) for j, q in enumerate(P) if j != i)
        for dist, j in near[:12]:
            if dist > 16 or (j < i and (math.hypot(p["x"] - P[j]["x"], p["y"] - P[j]["y"]), i) in
                             sorted((math.hypot(P[j]["x"] - r["x"], P[j]["y"] - r["y"]), m) for m, r in enumerate(P) if m != j)[:12]):
                continue
            for k, (y, e) in enumerate(views):
                for m, (y2, e2) in enumerate(views):
                    if abs((p["heading"] + y - P[j]["heading"] - y2 + 180) % 360 - 180) < 40 and e == e2:
                        pairs.append(f"c{k:02d}/{p['id']}.jpg c{m:02d}/{P[j]['id']}.jpg")
    (OUT / "paires.txt").write_text("\n".join(pairs))
    print(len(P), "panoramas,", len(pairs), "paires", flush=True)
    pycolmap.match_image_pairs(db, pairing_options=pycolmap.ImportedPairingOptions(match_list_path=str(OUT / "paires.txt")))
    o = pycolmap.IncrementalPipelineOptions(ba_refine_focal_length=False, ba_refine_principal_point=False, ba_refine_extra_params=False,
                                            ba_refine_sensor_from_rig=False)
    (OUT / "modele").mkdir(exist_ok=True)
    return max(pycolmap.incremental_mapping(db, imgs, OUT / "modele", o).values(), key=lambda r: r.num_reg_images()), views


def lidar(x0, y0, x1, y1):
    import glob

    import laspy
    from config import ORIGIN, RAW

    out = []
    for f in glob.glob(str(RAW / "lidar2025" / "*.laz")):
        with laspy.open(f) as h:
            lo, hi = h.header.mins, h.header.maxs
        if lo[0] < x1 + ORIGIN[0] and hi[0] > x0 + ORIGIN[0] and lo[1] < y1 + ORIGIN[1] and hi[1] > y0 + ORIGIN[1]:
            q = laspy.read(f)
            X = np.c_[q.x, q.y, q.z] - ORIGIN
            k = (X[:, 0] > x0) & (X[:, 0] < x1) & (X[:, 1] > y0) & (X[:, 1] < y1)
            out.append(np.c_[X[k], np.asarray(q.classification)[k]])
    return np.vstack(out)


def umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, S, V = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
    R = U @ D @ V
    s = np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("box", type=float, nargs=4)
    ap.add_argument("--depuis", default="2024-10")
    ap.add_argument("--pas", type=float, default=3.0, help="écart minimal entre deux vues d'une même campagne, en mètres")
    a = ap.parse_args()
    x0, y0, x1, y1 = a.box
    P = []
    for p in sorted(json.loads((WORK / "panos.json").read_text()), key=lambda p: (p["date"], p["seq"], p["id"])):
        if p["pano"] and p["date"] >= a.depuis and x0 < p["x"] < x1 and y0 < p["y"] < y1 and p["heading"] is not None and \
                all(q["date"][:7] != p["date"][:7] or math.hypot(q["x"] - p["x"], q["y"] - p["y"]) >= a.pas for q in P):
            P.append(p)
    rec, views = reconstruct(P)
    by, C = {p["id"]: p for p in P}, {}
    for im in rec.images.values():
        if im.has_pose:
            k, name = int(im.name[1:3]), im.name[4:-4]
            T = im.cam_from_world()
            C.setdefault(name, []).append((rot(*views[k]).T @ T.rotation.matrix(), im.projection_center()))
    ids = list(C)
    A = np.array([np.mean([c for _, c in C[i]], 0) for i in ids])
    B = np.array([[by[i]["x"], by[i]["y"], 0] for i in ids])
    alt = np.array([by[i]["alt"] if by[i]["alt"] is not None else np.nan for i in ids])
    from panoramax import GEOID
    from config import ORIGIN
    B[:, 2] = alt - GEOID - ORIGIN[2]
    B[np.isnan(B[:, 2]), 2] = np.nanmedian(B[:, 2])
    keep = np.ones(len(A), bool)
    for _ in range(6):
        s, R, t = umeyama(A[keep], B[keep])
        e = np.linalg.norm(s * A @ R.T + t - B, axis=1)
        keep = e < max(2.5 * np.median(e), 0.3)
    print(f"{len(ids)}/{len(P)} panoramas calés, écart au GPS médian {np.median(e):.2f} m, échelle {s:.4f}")
    # Derniers centimètres : points 3D posés sur le LiDAR (déplacement et rotation seuls).
    from scipy.spatial import cKDTree
    X = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 4 and p.error < 1.5]) @ R.T * s + t
    Q = lidar(x0 - 25, y0 - 25, x1 + 25, y1 + 25)
    np.save(OUT / "lidar.npy", Q.astype("f4"))
    tree = cKDTree(Q[:, :3])
    X0, G, g = X.copy(), np.eye(3), np.zeros(3)
    for r in (1.5, 1.0, 0.6, 0.4, 0.3, 0.3, 0.2, 0.2):
        d, i = tree.query(X, distance_upper_bound=r)
        ok = np.isfinite(d)
        # Point à plan : normale locale du LiDAR.
        _, nn = tree.query(Q[i[ok], :3], k=10)
        N = Q[nn, :3] - Q[nn, :3].mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", N, N))
        n = v[:, :, 0]
        good = w[:, 0] < 0.02 * w[:, 1]
        x, q, n = X[ok][good], Q[i[ok], :3][good], n[good]
        m = X.mean(0)
        J = np.c_[np.cross(x - m, n), n]
        sol = np.linalg.lstsq(J, -((x - q) * n).sum(1), rcond=None)[0]
        dR = cv2.Rodrigues(sol[:3])[0]
        G, g = dR @ G, dR @ (g - m) + m + sol[3:]
        X = X0 @ G.T + g
    res = np.abs(((x - q) * n).sum(1))
    print(f"LiDAR : {len(x)} points, écart médian {np.median(res) * 100:.1f} cm ; correction {np.round(g + (G - np.eye(3)) @ X0.mean(0), 3)} m")
    R, t = G @ R, G @ t + g
    out = {}
    for i, c in zip(ids, A):
        M = sum(r for r, _ in C[i])
        U, _, V = np.linalg.svd(M)
        out[i] = dict(R=np.round(U @ V @ R.T, 7).tolist(), c=np.round(s * R @ c + t, 4).tolist(), date=by[i]["date"], hd=by[i]["hd"], id=i)
    (OUT / "poses.json").write_text(json.dumps(out, indent=0))
    np.save(OUT / "points.npy", (X0 @ G.T + g).astype("f4"))


if __name__ == "__main__":
    main()
