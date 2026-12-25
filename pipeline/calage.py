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


def plans(Q):
    """Points du LiDAR (x, y, z, classe) posés sur une surface plane, hors végétation, avec leur normale."""
    from scipy.spatial import cKDTree

    Q = Q[~np.isin(Q[:, 3], (4, 5))][:, :3].astype("f8")
    tree, P, N = cKDTree(Q), [], []
    for j in range(0, len(Q), 200_000):
        q = Q[j:j + 200_000]
        V = Q[tree.query(q, k=12, workers=2)[1]]
        V -= V.mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", V, V))
        k = (w[:, 0] < 0.02 * w[:, 1]) & (w[:, 1] > 0.1 * w[:, 2])
        P.append(q[k]), N.append(v[k, :, 0])
    return np.vstack(P), np.vstack(N)


def pas_icp(X, tree, P, N, r, egal):
    """Un pas point à plan avec échelle. egal : le sol et les murs pèsent autant. -> (dR, k, centre, décalage), écarts, sol ?"""
    d, i = tree.query(X, distance_upper_bound=r, workers=2)
    ok = np.isfinite(d)
    x, n = X[ok], N[i[ok]]
    e = ((x - P[i[ok]]) * n).sum(1)
    w = 1 / (1 + (e / (r / 4)) ** 2)
    sol = np.abs(n[:, 2]) > 0.9
    if egal:
        for g in (sol, ~sol):
            w[g] *= 0.5 / max(w[g].sum(), 1e-9)
    c = x.mean(0)
    J = np.c_[np.cross(x - c, n), n, ((x - c) * n).sum(1)]
    s = np.linalg.lstsq(J * w[:, None] ** 0.5, -e * w**0.5, rcond=None)[0]
    return (cv2.Rodrigues(s[:3])[0], 1 + s[6], c, s[3:6]), np.abs(e), sol


def hauteurs(C, Q):
    """Hauteur de chaque caméra au-dessus du sol du LiDAR (classe 2)."""
    from scipy.spatial import cKDTree

    g = Q[Q[:, 3] == 2]
    return C[:, 2] - np.median(g[cKDTree(g[:, :2]).query(C[:, :2], k=20)[1], 2], 1)


def dispersion(h, dates):
    """{campagne: (moyenne, écart type, nombre)} : la caméra est fixée sur la voiture, sa hauteur ne doit pas varier."""
    jours = np.array([d[:10] for d in dates])
    return {j: (h[jours == j].mean(), h[jours == j].std(), int((jours == j).sum())) for j in np.unique(jours)}


def pose_lidar(X0, C0, dates, Q):
    """Similitude (s, R, t) qui pose les points 3D sur le LiDAR.

    L'altitude GPS peut être fausse d'un mètre, et un seul départ s'arrête alors sur une mauvaise surface : on part de
    plusieurs hauteurs et échelles, et on garde le départ où le plus de points touchent un plan et où la hauteur de caméra
    est la plus constante par campagne."""
    from scipy.spatial import cKDTree

    P, N = plans(Q)
    tree, m = cKDTree(P), X0.mean(0)

    def suit(s, R, t, rayons, egal):
        for r in rayons:
            (dR, k, c, d), e, sol = pas_icp(s * X0 @ R.T + t, tree, P, N, r, egal)
            s, R, t = s * k, dR @ R, k * dR @ (t - c) + c + d
        return s, R, t, e, sol

    essais = []
    for dz in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        for k in (0.95, 1.0, 1.05):
            s, R, t, *_ = suit(k, np.eye(3), m - k * m + [0, 0, dz], [1.5] * 6 + [1] * 6 + [0.6] * 8 + [0.4] * 8 + [0.25] * 12, False)
            X = s * X0 @ R.T + t
            d, i = tree.query(X, workers=2)
            part = ((np.abs(((X - P[i]) * N[i]).sum(1)) < 0.05) & (d < 1)).mean()
            ecart = max(v[1] for v in dispersion(hauteurs(s * C0 @ R.T + t, Q), dates).values())
            essais.append((part - ecart, s, R, t))
            print(f"départ {dz:+.1f} m, échelle {k} : {part:.0%} des points à moins de 5 cm, hauteur de caméra à {ecart * 100:.1f} cm près", flush=True)
    _, s, R, t = max(essais, key=lambda v: v[0])
    s, R, t, e, sol = suit(s, R, t, [0.4] * 10 + [0.25] * 10 + [0.15] * 15 + [0.1] * 15, True)
    print(f"LiDAR : {len(e)} points, écart médian {np.median(e[sol]) * 100:.1f} cm au sol, {np.median(e[~sol]) * 100:.1f} cm aux murs ; échelle {s:.4f}, "
          f"rotation {np.round(np.degrees(cv2.Rodrigues(R)[0].ravel()), 2)}°, déplacement {np.round((s * C0 @ R.T + t - C0).mean(0), 3)} m")
    return s, R, t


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
    pose(rec, views, P, a.box, OUT)


def pose(rec, views, P, cadre, sortie):
    """Modèle photogrammétrique -> poses dans le repère local, calées sur le LiDAR. Échec si la hauteur de caméra varie de plus de 5 cm."""
    x0, y0, x1, y1 = cadre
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
    # Points 3D posés sur le LiDAR.
    X = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 4 and p.error < 1.5]) @ R.T * s + t
    Q = lidar(x0 - 25, y0 - 25, x1 + 25, y1 + 25)
    np.save(sortie / "lidar.npy", Q.astype("f4"))
    dates, C1 = [by[i]["date"] for i in ids], s * A @ R.T + t
    k, G, g = pose_lidar(X, C1, dates, Q)
    D = dispersion(hauteurs(k * C1 @ G.T + g, Q), dates)
    for j, (moy, ecart, n) in D.items():
        print(f"campagne {j} : {n} caméras à {moy:.2f} m du sol, dispersion {ecart * 100:.1f} cm")
    if not all(1.6 < v[0] < 2.6 for v in D.values()):  # un décalage vertical constant ne change pas la dispersion
        print("ATTENTION : hauteur de caméra moyenne hors de 1,6 à 2,6 m, le calage est peut-être décalé en hauteur")
    if max(v[1] for v in D.values()) > 0.05:
        raise SystemExit("ÉCHEC : la hauteur de caméra varie de plus de 5 cm dans une campagne, calage faux, rien n'est écrit")
    s, R, t = k * s, G @ R, k * G @ t + g
    out = {}
    for i, c in zip(ids, A):
        M = sum(r for r, _ in C[i])
        U, _, V = np.linalg.svd(M)
        out[i] = dict(R=np.round(U @ V @ R.T, 7).tolist(), c=np.round(s * R @ c + t, 4).tolist(), date=by[i]["date"], hd=by[i]["hd"], id=i)
    (sortie / "poses.json").write_text(json.dumps(out, indent=0))
    np.save(sortie / "points.npy", (k * X @ G.T + g).astype("f4"))


if __name__ == "__main__":
    main()
