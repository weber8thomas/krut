"""Datation des bâtiments d'après les vues anciennes : recalage, planches par îlot, contrôles.

    PYTHONPATH=pipeline python pipeline/datation.py recaler            # une fois : images sur une grille commune
    PYTHONPATH=pipeline python pipeline/datation.py planche B099 B100  # la même fenêtre à chaque date
    PYTHONPATH=pipeline python pipeline/datation.py ecart              # recalage de chaque image, en mètres
    PYTHONPATH=pipeline python pipeline/datation.py controle           # accord avec les fiches et la BD TOPO
    PYTHONPATH=pipeline python pipeline/datation.py disparus 1932 -70 240 65 350   # disparus sur la vue de 1932

La décision est prise à l'œil sur les planches et notée dans data/dates.json et data/disparus.json.
Les planches restent hors du dépôt (KRUT_DATES) : le cadastre allemand n'a pas de licence écrite.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon, box

import shell
from config import ORIGIN, RAW, ROOT, WORK

DIR = Path(os.environ.get("KRUT_DATES", "/home/user/krut-work/dates"))
IGN = Path(os.environ.get("KRUT_IGN", "/home/user/krut-work/inventaire/ign"))
SRC = DIR / "src"
DATES, GONE = ROOT / "data" / "dates.json", ROOT / "data" / "disparus.json"
EPOCHS = ("1895", "1913", "1932", "1945", "1978")

# Grille commune : coin nord-ouest en repère local, pas de 0,2 m.
X0, Y1, RES, W, H = -560, 935, 0.2, 7450, 6225
EMS = {"cad1840": "EMS_Cadastre_napoleonien_1840", "cad1895": "EMS_cadastre_allemand", "o1932": "EMS_Ortho_1932",
       "o1964": "EMS_Ortho_1964", "o1978": "EMS_Ortho_1978", "o1986": "EMS_Ortho_1986"}
# Photos IGN verticales : (fragment du nom, réduction, images de référence, points lus à l'œil).
# Points : (colonne, ligne) sur la photo ramenée à 1500 px de grand côté, et (X, Y) local du même lieu :
# bouts sud-est des ponts Saint-Guillaume, de l'Abreuvoir, Sainte-Madeleine et du Corbeau, angle de la Manufacture.
G, AB, SM, CO = (22, 470), (-108, 352), (-215, 255), (-386, 130)
PVA = {
    "p1944": ("1944-08-25", "3070", 1, ("o1932", "o1964"), [((412, 310), G), ((312, 488), SM), ((235, 603), CO)]),
    "p1947": ("1947-09-05", "DUR_21_0266", 1, ("o1964", "o1932"), [((1045, 142), G), ((905, 326), AB), ((785, 478), SM), ((612, 702), CO)]),
    "p1950": ("1950-07-13", "_1042", .5, ("o1964",), [((840, 498), AB), ((918, 610), SM), ((1058, 760), CO)]),
    "p1958": ("1958-05-29", "_0801", .5, ("o1964",), [((942, 681), AB), ((1056, 598), SM), ((1230, 487), CO), ((765, 597), (95, 269)), ((815, 788), G)]),
    "p1974": ("1974-04-11", "_8160", .25, ("o1978", "o1964"), [((392, 902), AB), ((608, 1240), SM), ((105, 505), G)]),
}
TITLES = {"lidar": "2025 relief", "cad1840": "cadastre 1840", "cad1895": "cadastre 1895 corrige", "o1932": "1932", "p1944": "25 aout 1944",
          "p1947": "5 sept. 1947", "p1950": "1950", "p1958": "1958", "v1932": "1932", "p1932b": "1932 IGN b", "p1932c": "1932 IGN c", "o1964": "1964", "p1974": "1974", "o1978": "1978", "o1986": "1986"}


# --- images sur la grille commune -------------------------------------------------------------------------------

def _ems(name, gray):
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(RAW / "historique" / f"{name}.tif") as r:
        a = r.transform.a
        win = rasterio.windows.Window((X0 + ORIGIN[0] - r.transform.c) / a, (r.transform.f - Y1 - ORIGIN[1]) / a, W * RES / a, H * RES / a)
        im = r.read(boundless=True, window=win, out_shape=(r.count, H, W), resampling=Resampling.average, fill_value=0)
    return im[1] if gray else im.transpose(1, 2, 0)[..., ::-1]


def _flat(a):
    """Contraste local ramené à un niveau constant : comparer des contours malgré des éclairages différents."""
    a = a.astype("f4")
    a -= cv2.GaussianBlur(a, (0, 0), 12)
    return a / (np.sqrt(cv2.GaussianBlur(a * a, (0, 0), 12)) + 4)


def _register(key, q=0.4):
    """Homographie d'une photo IGN : points lus à l'œil, puis corrélation fenêtre par fenêtre contre les orthophotos."""
    import rasterio
    from rasterio.enums import Resampling

    _, frag, k, refs, pts = PVA[key]
    f = next(p for p in sorted(IGN.glob("*.tif")) if frag in p.name)
    with rasterio.open(f) as r:
        s = max(r.width, r.height) / 1500 * k
        im = r.read(1, out_shape=(int(r.height * k), int(r.width * k)), resampling=Resampling.average)
    A = np.array([p for p, _ in pts], float) * s
    B = np.array([((x - X0) / q, (Y1 - y) / q) for _, (x, y) in pts], float)
    M = np.vstack([cv2.estimateAffinePartial2D(A, B, method=cv2.LMEDS)[0], [0, 0, 1]])
    size = int(W * RES / q), int(H * RES / q)
    ref = [cv2.resize(np.load(SRC / f"{n}.npy"), size, interpolation=cv2.INTER_AREA) for n in refs]
    ref = [(_flat(a), (a > 0).astype("u1")) for a in ref]
    for ps, sr, tol in ((180, 60, 14), (150, 30, 8), (120, 16, 5), (100, 10, 3.5), (90, 8, 3)):  # mètres / q, tolérance en m
        w = cv2.warpPerspective(im, M, size, flags=cv2.INTER_AREA)
        L, ok, h, a, b = _flat(w), w > 0, ps // 2, [], []
        for cy in range(ps + sr, size[1] - ps - sr, int(ps * .7)):
            for cx in range(ps + sr, size[0] - ps - sr, int(ps * .7)):
                if ok[cy - h:cy + h, cx - h:cx + h].mean() < .95:
                    continue
                for g, m in ref:
                    z = np.s_[cy - h - sr:cy + h + sr, cx - h - sr:cx + h + sr]
                    if m[z].mean() < .95:
                        continue
                    c = cv2.matchTemplate(g[z], L[cy - h:cy + h, cx - h:cx + h], cv2.TM_CCOEFF_NORMED)
                    _, top, _, (px, py) = cv2.minMaxLoc(c)
                    cv2.circle(c, (px, py), 8, -1, -1)
                    if top > .12 and top - c.max() > .02:  # pic net
                        a.append((cx, cy))
                        b.append((cx + px - sr, cy + py - sr))
        a = cv2.perspectiveTransform(np.array([a], float), np.linalg.inv(M))[0]
        b = np.array(b, float)
        M, keep = cv2.findHomography(a, b, cv2.USAC_MAGSAC, tol / q / 2, maxIters=50000, confidence=.9999)
        keep = keep.ravel() > 0
    e = np.hypot(*(cv2.perspectiveTransform(a[None], M)[0] - b)[keep].T) * q
    print(f"{key} : {keep.sum()} fenêtres, écart médian {np.median(e):.2f} m, neuf sur dix sous {np.percentile(e, 90):.2f} m", flush=True)
    return cv2.warpPerspective(im, np.diag([q / RES, q / RES, 1.]) @ M, (W, H), flags=cv2.INTER_AREA)


def _relief():
    """Relief ombré du bâti d'aujourd'hui (LiDAR 2025) : montre les toits actuels."""
    z = np.load(WORK / "rasters.npz")
    e, b, r = z["extent"], z["bati"], float(z["res"])
    h = cv2.GaussianBlur(np.where(np.isfinite(b), b, 3).astype("f4"), (0, 0), 1)
    gy, gx = np.gradient(h, r)
    s = np.clip((.55 * gx + .55 * gy + .63) / np.sqrt(1 + gx * gx + gy * gy), 0, 1) * 200 + 40
    s[~np.isfinite(b)] = 25
    M = np.array([[r / RES, 0, (e[0] - X0) / RES], [0, r / RES, (Y1 - e[3]) / RES], [0, 0, 1.]])
    return cv2.warpPerspective(s.astype("u1"), M, (W, H), flags=cv2.INTER_LINEAR)


def _best1932():
    """Vue de 1932 : partout la plus nette de l'orthophoto et des photos IGN de la même campagne, éclairage égalisé."""
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    best = im = None
    for k in ("o1932", "p1932b", "p1932c"):
        if not (SRC / f"{k}.npy").exists():
            continue
        raw = np.load(SRC / f"{k}.npy")
        a, ok = raw.astype("f4"), blur((raw > 0).astype("f4"), 30) > .985
        s = blur(a, 1.3)
        mid, lo = s - blur(a, 12), s - blur(a, 70)
        snr = np.sqrt(blur(mid * mid, 40)) / (np.sqrt(blur((a - s) ** 2, 40)) + .8) * ok
        snr *= 1 - np.minimum(blur(((a > 250) | (a < 4)).astype("f4"), 40) * 4, 1)
        out = np.clip(lo / (np.sqrt(blur(lo * lo, 130)) + 1) * 46 + 112, 1, 255).astype("u1")
        if best is None:
            best, im = snr, out
            continue
        m = blur((snr * .9 > best * 1.25).astype("f4"), 30) > .5  # à qualité voisine, l'orthophoto, mieux redressée, l'emporte
        im[m], best[m] = out[m], snr[m] * .9
    im[np.load(SRC / "o1932.npy") == 0] = 0
    return im


def recaler():
    SRC.mkdir(parents=True, exist_ok=True)
    for k, name in EMS.items():
        np.save(SRC / f"{k}.npy", _ems(name, k[0] == "o"))
    np.save(SRC / "lidar.npy", _relief())
    for k in PVA:
        np.save(SRC / f"{k}.npy", _register(k))
    np.save(SRC / "v1932.npy", _best1932())


# --- planches ---------------------------------------------------------------------------------------------------

def layer(key, win, ppm):
    """Image BGR de la fenêtre locale (x0, y0, x1, y1), à ppm pixels par mètre, contraste relevé ; None si peu couverte."""
    a = np.load(SRC / f"{key}.npy", mmap_mode="r")
    x0, y0, x1, y1 = win
    i0, i1, j0, j1 = (Y1 - y1) / RES, (Y1 - y0) / RES, (x0 - X0) / RES, (x1 - X0) / RES
    w, h = round((x1 - x0) * ppm), round((y1 - y0) * ppm)
    M = np.array([[ppm * RES, 0, 0], [0, ppm * RES, 0]], float)
    m, (I0, J0) = 60, (max(int(i0) - 60, 0), max(int(j0) - 60, 0))
    a = np.array(a[I0:int(i1) + m, J0:int(j1) + m])
    M[:, 2] = (J0 - j0) * ppm * RES, (I0 - i0) * ppm * RES
    if key[0] in "opv":
        v = a[a > 0]
        if len(v) < .5 * a.size:
            return None
        lo, hi = np.percentile(v, (1, 99))
        a = np.clip((a.astype("f4") - lo) * 255 / max(hi - lo, 1), 0, 255).astype("u1")
        if key[0] != "v":  # la vue composée de 1932 est déjà égalisée
            a = cv2.createCLAHE(2.5, (max(a.shape[0] // 220, 1), max(a.shape[1] // 220, 1))).apply(a)
    elif key.startswith("cad"):  # plan pâli : contraste et teintes relevés, pour lire les ajouts en rose
        lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(3, (max(a.shape[0] // 200, 1), max(a.shape[1] // 200, 1))).apply(lab[..., 0])
        c = lab[..., 1:].astype("f4")
        m = np.median(c.reshape(-1, 2), 0)
        lab[..., 1:] = np.clip((c - m) * 2 + (131, 136), 0, 255)
        a = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC if ppm * RES > 1 else cv2.INTER_AREA)
    return a if a.ndim == 3 else cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)


def short(bid):
    return bid[-4:] if bid[0] == "2" else bid


def draw(im, win, ppm, geoms, color, labels=None, width=1):
    x0, _, _, y1 = win
    for bid, g in geoms.items():
        for p in getattr(g, "geoms", [g]):
            for ring in (p.exterior, *p.interiors):
                q = np.round((np.array(ring.coords)[:, :2] - (x0, y1)) * (ppm, -ppm) * 8).astype(int)
                cv2.polylines(im, [q], True, color, width, cv2.LINE_AA, 3)
    for bid, g in (labels or {}).items():
        c = g.representative_point()
        s = .42 if g.area > 60 else .32
        (tw, th), _ = cv2.getTextSize(short(bid), 0, s, 1)
        o = int((c.x - x0) * ppm - tw / 2), int((y1 - c.y) * ppm + th / 2)
        cv2.putText(im, short(bid), o, 0, s, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, short(bid), o, 0, s, (90, 255, 255) if g.area > 60 else (200, 200, 200), 1, cv2.LINE_AA)


def grid(im, win, ppm, step):
    """Repères de coordonnées : croix tous les `step` mètres, valeurs au bord."""
    x0, y0, x1, y1 = win
    for x in range(int(np.ceil(x0 / step)) * step, int(x1) + 1, step):
        i = int((x - x0) * ppm)
        cv2.putText(im, str(x), (i - 8, im.shape[0] - 3), 0, .33, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(im, str(x), (i - 8, im.shape[0] - 3), 0, .33, (120, 255, 120), 1, cv2.LINE_AA)
        for y in range(int(np.ceil(y0 / step)) * step, int(y1) + 1, step):
            cv2.drawMarker(im, (i, int((y1 - y) * ppm)), (80, 255, 80), cv2.MARKER_CROSS, 5, 1)
    for y in range(int(np.ceil(y0 / step)) * step, int(y1) + 1, step):
        cv2.putText(im, str(y), (1, int((y1 - y) * ppm) + 3), 0, .33, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(im, str(y), (1, int((y1 - y) * ppm) + 3), 0, .33, (120, 255, 120), 1, cv2.LINE_AA)


def sheet(out, win, panels=None, ppm=4.8, ids=None, gone=None, cols=3, step=20):
    """Planche : la même fenêtre à chaque date, emprises actuelles en trait fin."""
    t = shell.table()
    near = t[t.intersects(box(*win))]
    sel = {i: g for i, g in near.geometry.items() if ids is None or i in ids}
    oth = {i: g for i, g in near.geometry.items() if i not in sel}
    after = next((k for k in ("p1947", "p1950") if layer(k, win, 1) is not None and (layer(k, win, 1).max(2) > 0).mean() > .93), "p1944")
    ims = []
    for k in panels or ("lidar", "cad1895", "v1932", after, "p1958", "o1978"):
        im = layer(k, win, ppm)
        if im is None:
            im = np.zeros((round((win[3] - win[1]) * ppm), round((win[2] - win[0]) * ppm), 3), "u1")
        c = (210, 60, 0) if k.startswith("cad") else (60, 230, 255)
        if k != "lidar":
            grid(im, win, ppm, step)
        draw(im, win, ppm, oth, (150, 150, 150))
        draw(im, win, ppm, sel, c, sel if k == "lidar" else None)
        draw(im, win, ppm, gone or {}, (255, 0, 255), gone if k == "lidar" else None)
        cv2.rectangle(im, (0, 0), (12 + 9 * len(TITLES.get(k, k)), 21), (0, 0, 0), -1)
        cv2.putText(im, TITLES.get(k, k), (5, 15), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
        ims.append(cv2.copyMakeBorder(im, 0, 3, 0, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def groups():
    """Une planche par groupe d'îlots voisins : {"K01": [ids]} pour le quartier détaillé, "F01" pour le fond."""
    f = DIR / "groupes.json"
    if f.exists():
        return json.loads(f.read_text())
    t = shell.table()
    box_ = {i: np.array(g.bounds) for i, g in t.geometry.items()}

    def span(ids):
        b = np.array([box_[i] for i in ids])
        return np.r_[b[:, :2].min(0), b[:, 2:].max(0)]

    def split(ids, lim):
        b = span(ids)
        k = (b[2:] - b[:2]) / lim
        if k.max() <= 1.06 or len(ids) == 1:
            return [ids]
        ax = int(k.argmax())
        left = [i for i in ids if box_[i][ax] + box_[i][ax + 2] <= b[ax] + b[ax + 2]]
        right = [i for i in ids if i not in left]
        return split(left, lim) + split(right, lim) if left and right else [ids]

    out, detail = {}, set(t.block[t.detail.astype(bool)])
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    for name, lim in (("K", np.array((170, 142))), ("F", np.array((245, 204)))):
        u = [p for k, g in t.groupby("block") if (k in detail) == (name == "K") for p in split(list(g.index), lim)]
        while True:  # réunit les voisins tant que la fenêtre reste lisible
            best = None
            for i in range(len(u)):
                for j in range(i):
                    b = span(u[i] + u[j])
                    if (b[2:] - b[:2] <= lim).all():
                        w = area(b) - area(span(u[i])) - area(span(u[j]))
                        best = min(best or (w, i, j), (w, i, j))
            if not best:
                break
            u[best[2]] += u.pop(best[1])
        u.sort(key=lambda g: (-round((span(g)[1] + span(g)[3]) / 240), span(g)[0]))
        out |= {f"{name}{n:02d}": sorted(g) for n, g in enumerate(u, 1)}
    f.write_text(json.dumps(out))
    return out


def planche(names):
    """Planches demandées (groupes de groups(), ou îlots) ; les surfaces seules sont données, pas les dates : l'œil juge d'abord."""
    t = shell.table()
    for n in names:
        ids = groups().get(n) or list(t.index[t.block == n])
        b = t.loc[ids].total_bounds
        win = (b[0] - 5, b[1] - 5, b[2] + 5, b[3] + 5)
        sheet(DIR / f"{n}.jpg", win, ids=set(ids), ppm=3.4 if n[0] == "F" else 4.8)
        for k, g in t.loc[ids].groupby("block"):
            print(n, k, " ".join(f"{short(i)}:{a:.0f}" for i, a in g.geometry.area.items()))


def indices(names, hints=DIR / "indices.json"):
    """Indices écrits de chaque bâtiment, lus après la planche : BD TOPO, adresses, Archi-Wiki, Maisons de Strasbourg."""
    h, t = json.loads(Path(hints).read_text()), shell.table()
    for n in names:
        for bid in groups().get(n) or list(t.index[t.block == n]):
            r = t.loc[bid]
            d = str(r.bt_date_d_apparition or "")[:4]
            aw = "; ".join(f"[{a['t']}: {', '.join(a['ev'])}]" for a in h["aw"].get(bid, []))
            md = "; ".join(f"<{m['t']}>" for m in h["md"].get(bid, []))
            print(f"{short(bid)} {r.block} {r.geometry.area:.0f}m2 h{r.zmax - r.zmin:.0f} bt={d if d.isdigit() else '-'} "
                  f"{'FICHE ' if fiche(bid) else ''}{', '.join(h['adr'].get(bid, [])[:3])} {aw} {md}".rstrip())


# --- contrôles --------------------------------------------------------------------------------------------------

def fiche(bid):
    f = ROOT / "data" / "buildings" / f"{bid}.json"
    return json.loads(f.read_text()) if f.exists() else None


def ecart(side=120, step=60, reach=8.0):
    """Décalage de chaque image contre les emprises actuelles des bâtiments anciens sûrs (avant 1896), en mètres.

    Par fenêtre de 120 m tenant au moins six de ces bâtiments, on glisse leurs contours sur ceux de l'image et on garde la
    position la plus nette. Témoins : le relief de 2025 (doit donner presque zéro) et le hasard, avec des emprises retournées.
    Sur les photos, l'écart comprend l'inclinaison des toits, pas seulement le recalage.
    """
    t, d = shell.table(), json.loads(DATES.read_text())
    old = t[[d[i]["present"]["1895"] is True and d[i]["certainty"] >= 3 for i in t.index]].geometry
    n, r = int(side / RES), int(reach / RES)
    wins = []
    for x in range(X0 + 20, X0 + int(W * RES) - side - 20, step):
        for y in range(Y1 - int(H * RES) + side + 20, Y1 - 20, step):
            q = old[old.within(box(x, y - side, x + side, y))]
            if len(q) >= 6:
                m = np.zeros((n, n), "f4")
                for g in q:
                    for k in getattr(g, "geoms", [g]):
                        cv2.polylines(m, [np.round((np.array(k.exterior.coords)[:, :2] - (x, y)) / (RES, -RES)).astype(int)], True, 1.0, 3)
                wins.append((x, y, cv2.GaussianBlur(m, (0, 0), 1.5)))
    for f in sorted(SRC.glob("*.npy")):
        if f.stem not in TITLES or f.stem == "v1932":
            continue
        a, got, luck = np.load(f, mmap_mode="r"), [], []
        for x, y, m in wins:
            c0, r0 = int((x - X0) / RES), int((Y1 - y) / RES)
            if min(c0, r0) < r or c0 + n + r > W or r0 + n + r > H:
                continue
            im = np.array(a[r0 - r:r0 + n + r, c0 - r:c0 + n + r])
            im = (im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)).astype("f4")
            if (im == 0).mean() > .02:
                continue
            im = cv2.GaussianBlur(im, (0, 0), 1.5)
            g = np.hypot(cv2.Sobel(im, 5, 1, 0), cv2.Sobel(im, 5, 0, 1))
            g = np.minimum(g, np.percentile(g, 97)).astype("f4")
            for out, k in ((got, m), (luck, m[::-1, ::-1].copy())):
                _, top, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(g, k, cv2.TM_CCOEFF_NORMED))
                out.append(((px - r) * RES, (r - py) * RES, top))
        if got:
            v, u = np.array(got), np.array(luck)
            e, eu = np.hypot(v[:, 0], v[:, 1]), np.hypot(u[:, 0], u[:, 1])
            print(f"{TITLES[f.stem]:24s} {len(v):3d} fenêtres, décalage médian est {np.median(v[:, 0]):+.1f} nord {np.median(v[:, 1]):+.1f} m, "
                  f"écart médian {np.median(e):.1f} m, neuf sur dix sous {np.percentile(e, 90):.1f} m (hasard : {np.median(eu):.1f} m)")


def controle():
    """Accord de data/dates.json avec les fiches existantes et avec la BD TOPO."""
    d, t = json.loads(DATES.read_text()), shell.table()
    year = dict(zip(EPOCHS, (1895, 1913, 1932, 1945, 1978)))
    n = {"ok": 0, "faux": 0, "null": 0}
    for i in d:
        for y in EPOCHS if fiche(i) else ():
            was = any((s["from"] or -9999) <= year[y] < (s["to"] or 9999) and not s.get("ruin") for s in fiche(i)["states"])
            k = "null" if d[i]["present"][y] is None else "ok" if d[i]["present"][y] == was else "faux"
            n[k] += 1
            if k == "faux":
                print(i, y, "fiche :", was, "| dates :", d[i]["present"][y])
    print(f"fiches : {n['ok']} accords sur {n['ok'] + n['faux']}, {n['null']} sans réponse")
    for y in EPOCHS:
        c = [0, 0, 0]
        for i, v in d.items():
            b = str(t.bt_date_d_apparition[i] or "")[:4]
            if v["present"][y] is not None and v["certainty"] > 1:
                c[2 if not b.isdigit() else int((int(b) <= year[y]) == v["present"][y])] += 1
        print(f"{y} : BD TOPO d'accord {c[1]}, contredite {c[0]}, muette {c[2]}")


def disparus(year, *win, ppm=6):
    """Emprises de data/disparus.json sur la vue d'une année : trait plein, présent ; trait fin, absent."""
    key = {"1895": "cad1895", "1913": "cad1895", "1932": "v1932", "1945": "p1947", "1978": "o1978"}[year]
    win = tuple(map(float, win))
    im = layer(key, win, ppm)
    g = json.loads(GONE.read_text())
    for on, width in ((True, 2), (False, 1), (None, 1)):
        q = {o["id"]: Polygon(o["footprint"]) for o in g if o["present"][year] is on}
        draw(im, win, ppm, q, (255, 0, 255) if on else (120, 120, 255), q, width)
    grid(im, win, ppm, 20)
    cv2.imwrite(str(DIR / f"disparus-{year}.jpg"), im)


if __name__ == "__main__":
    cmd, *arg = sys.argv[1:]
    dict(recaler=recaler, planche=lambda: planche(arg), indices=lambda: indices(arg), ecart=ecart, controle=controle,
         disparus=lambda: disparus(*arg))[cmd]()
