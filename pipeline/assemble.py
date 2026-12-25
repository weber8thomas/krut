"""Assemble un îlot à une époque, calcule sa lumière et l'exporte.

    PYTHONPATH=pipeline:blender python pipeline/assemble.py 2026 B099 [B114 ...] [--fast] [--lod 0,1,2]

Sorties : web/public/models/<époque>/<îlot>_lod{0,1,2}.glb, <îlot>_lm.webp, <îlot>_sun.webp, <îlot>.json,
puis web/public/models/index.json.
"""
from __future__ import annotations

import argparse
import fcntl
import functools
import importlib
import json
import subprocess
import time

import cv2
import geopandas as gpd
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import MultiPoint, box
from shapely.ops import unary_union

import shell
from config import ROOT, WORK
from glb import Writer, gltfpack
from krut.mesh import Mesh
from period import age, back, old_roof, old_state, plaster

OUT = ROOT / "web" / "public" / "models"
# Même lumière à toutes les époques : le rideau compare des bâtiments, pas des ambiances.
# Rapport soleil sur ciel : environ 4 pour 1 au sol une fois le remplissage du site appliqué, comme un midi clair.
LIGHT = dict(sun=dict(az=196, el=47, strength=4.9, angle=0.5, color=(1.0, 0.94, 0.86)), sky=dict(color=(0.62, 0.73, 0.94), strength=1.0))
EPOCHS = {
    "1895": dict(year=1895, label=dict(fr="1895", de="1895"), **LIGHT),
    "1913": dict(year=1913, label=dict(fr="1913", de="1913"), **LIGHT),
    "1932": dict(year=1932, label=dict(fr="Années 1930", de="1930er Jahre"), **LIGHT),
    "1945": dict(year=1945, label=dict(fr="1944-47", de="1944-47"), **LIGHT),
    "1978": dict(year=1978, label=dict(fr="1978", de="1978"), **LIGHT),
    "2026": dict(year=2026, label=dict(fr="Aujourd'hui", de="Heute"), **LIGHT),
}


def kit(name):
    """Module de construction, ou None tant qu'il n'est pas livré."""
    try:
        k = importlib.import_module(f"krut.{name}")
        return k if hasattr(k, "build") else None
    except ModuleNotFoundError as e:
        if e.name != f"krut.{name}":
            raise
        return None


def cells():
    """Partage du sol entre îlots : chaque point va à l'îlot le plus proche."""
    f = WORK / "cells.gpkg"
    if f.exists():
        return gpd.read_file(f).set_index("block")
    b = gpd.read_file(WORK / "blocks.gpkg")
    pts, own = [], []
    for _, r in b.iterrows():
        p = np.array(shapely.segmentize(r.geometry.exterior, 3).coords)[:-1]
        pts.append(p)
        own += [r.block] * len(p)
    xy = np.round(np.vstack(pts), 3)
    zone = box(*b.total_bounds).buffer(25, join_style="mitre")
    v = shapely.voronoi_polygons(MultiPoint(xy), extend_to=zone)
    g = gpd.GeoDataFrame(geometry=list(v.geoms))
    s = gpd.GeoDataFrame(dict(block=own), geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1]))
    g = gpd.sjoin(g, s, predicate="contains").drop_duplicates("index_right")
    c = g.dissolve("block").geometry.intersection(zone)
    # Un îlot appartient toujours entier à sa cellule.
    o = b.set_index("block").geometry
    c = gpd.GeoSeries({k: unary_union([c[k], o[k]]).difference(unary_union([q for j, q in o.items() if j != k and q.distance(o[k]) < 60])) for k in c.index})
    c = border(c, o, set(b.block[b.detail.astype(bool)]))
    d = gpd.GeoDataFrame(dict(block=c.index, detail=[bool(b.set_index("block").detail[k]) for k in c.index]), geometry=c.values)
    d.to_file(f, driver="GPKG")
    return d.set_index("block")


def border(c, blocks, fine, reach=35.0):
    """Les rues, quais et places qui bordent le quartier vont en entier à ses îlots : ceux des alentours n'ont que le niveau lointain,
    où un arbre à trois mètres de l'œil n'est qu'une poignée de grandes cartes."""
    near = unary_union([blocks[k] for k in fine]).buffer(reach)
    take = {k: c[k].intersection(near).difference(blocks[k].buffer(0.05)) for k in c.index if k not in fine and c[k].intersects(near)}
    names = sorted(fine)
    edge = [np.array(shapely.segmentize(blocks[k].exterior, 3).coords)[:-1] for k in names]
    own, xy = np.repeat(np.arange(len(names)), [len(e) for e in edge]), np.round(np.vstack(edge), 3)
    v = list(shapely.voronoi_polygons(MultiPoint(xy), extend_to=unary_union(list(c)).envelope.buffer(50)).geoms)
    i, j = shapely.STRtree(v).query(shapely.points(xy), predicate="within")
    zones = [unary_union([v[q] for q in j[own[i] == n]]) for n in range(len(names))]
    out = {k: c[k].difference(take[k]) if k in take else c[k] for k in c.index}
    strip = unary_union(list(take.values()))
    add = {k: strip.intersection(z) for k, z in zip(names, zones)}
    out |= {k: unary_union([c[k], a]) for k, a in add.items() if a.area > 1}
    # Un seul tenant par îlot : un morceau isolé revient au voisin avec qui il a la plus longue limite.
    for _ in range(4):
        loose = []
        for k, g in out.items():
            parts = sorted((q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon"), key=lambda q: -q.area)
            out[k] = parts[0]
            loose += [(k, q) for q in parts[1:]]
        for k, q in loose:
            j = max((j for j in out if j != k), key=lambda j: out[j].intersection(q.buffer(0.02)).area)
            out[j] = unary_union([out[j], q])
        if not loose:
            break
    return gpd.GeoSeries({k: out[k] for k in c.index})


def record(bid):
    f = ROOT / "data" / "buildings" / f"{bid}.json"
    return json.loads(f.read_text()) if f.exists() else None


@functools.cache
def vanished():
    """Fiches détaillées des bâtiments disparus."""
    return [json.loads(f.read_text()) for f in sorted((ROOT / "data" / "buildings").glob("H*.json"))]


@functools.cache
def dates():
    """Présence à chaque époque des bâtiments sans fiche, lue sur les vues anciennes (data/dates.json)."""
    return json.loads((ROOT / "data" / "dates.json").read_text())


@functools.cache
def gone():
    """Bâtiments disparus sans fiche (data/disparus.json) : volumes simples, hauteur supposée quand les étages sont inconnus."""
    out, done = {}, {d for r in vanished() for d in r.get("replaces", ())}
    for g in json.loads((ROOT / "data" / "disparus.json").read_text()):
        if g["id"] in done:
            continue
        z = g["ground"] if g["ground"] is not None else 3.4
        roof = {"dents_de_scie": "plat", None: "deux_pans"}.get(g["roof"], g["roof"])
        mass = dict(type="param", footprint=g["footprint"], ground=z, eaves=round(z + 0.8 + 3.1 * (g["floors"] or 3), 2), roof=roof)
        st = {"from": g["from"][0], "to": g["to"][1], "certainty": min(g["certainty"], 2 if g["floors"] else 1), "sources": g["sources"], "mass": mass}
        out.setdefault(g["block"], []).append((g, st))
    return out


def topo(bid):
    """Année de construction de la BD TOPO, ou None."""
    d = shell.table().loc[bid].get("bt_date_d_apparition")
    return int(str(d)[:4]) if d and str(d)[:4].isdigit() else None


def built(bid):
    """Année de construction indicative d'un bâtiment sans fiche : la BD TOPO si les vues anciennes l'admettent, sinon leur borne haute."""
    (lo, hi), y = dates()[bid]["from"], topo(bid)
    return y if hi is None or y is not None and (lo or 0) <= y <= hi else hi


def here(bid, year):
    """(debout cette année-là ?, certitude) pour un bâtiment sans fiche."""
    if year >= 2020:
        return True, 4
    d = dates()[bid]
    lo, hi = d["from"]
    p = d["present"].get(str(year))
    if p is None:
        p = True if hi is not None and hi <= year else False if lo is not None and lo > year else None
    if p is not None:
        return p, min(d["certainty"], 2)
    if lo is None and hi is not None:  # déjà au cadastre allemand et vu ensuite : juste 82 fois sur 89 pour 1895
        return True, 1
    y = topo(bid)
    return y is not None and y <= year, 1


def present(block, year):
    """[(id, fiche ou None, état)] des bâtiments de l'îlot présents l'année donnée."""
    t = shell.table()
    out = []
    for bid in t[t.block == block].index:
        r = record(bid)
        if r is None:
            on, c = here(bid, year)
            if on:
                out.append((bid, None, dict(mass=dict(type="lod2"), certainty=c)))
            continue
        for s in r["states"]:
            if (s["from"] or -9999) <= year < (s["to"] or 9999):
                out.append((bid, r, s))
    for r in vanished():
        if r["block"] == block:
            out += [(r["id"], r, s) for s in r["states"] if (s["from"] or -9999) <= year < (s["to"] or 9999)]
    for g, s in gone().get(block, ()):
        p = g["present"].get(str(year))
        if p or p is None and (g["from"][0] or -9999) <= year < g["to"][1]:
            out.append((g["id"], g, s))
    return out


def genuine(state, year):
    """Menuiseries qui peuvent être celles de la construction : aucun PVC avant 1970."""
    return year >= 1970 or not any((o.get("sash") or {}).get("material") == "pvc" for f in state.get("facades", []) for o in f.get("openings", []))


def across(block, year):
    """[(id, état)] des bâtiments d'un autre îlot qui touchent celui-ci, présents l'année donnée."""
    t = shell.table()
    own = t[t.block == block]
    if own.empty:
        return []
    near = t[(t.block != block) & t.geometry.intersects(unary_union(own.geometry.values).buffer(1.0))]
    return [(bid, st) for k in near.block.dropna().unique() for bid, _, st in present(k, year) if bid in near.index]


def fine(block, year):
    """Îlot détaillé en entier : dans le secteur test, et partout où une façade a été relevée pour cette date."""
    return bool(cells().detail[block]) or any(st.get("facades") for _, _, st in present(block, year))


def compose(block, epoch, lod, ground=True, year=None, keep=None):
    """Géométrie de l'îlot. Renvoie (Mesh, table des bâtiments).

    year : année exacte, sinon celle de l'époque. keep(id) : ne garde que certains bâtiments (contrôle)."""
    m, table = Mesh(), [None]
    m.epoch = epoch  # le kit des toits y prend le sol au pied des murs
    F, R, Q, A = kit("facade"), kit("roof"), kit("param"), kit("facade_auto")
    year = year or EPOCHS[epoch]["year"]
    rows, level, whole = [], lod, fine(block, year)
    for bid, rec, st in present(block, year):
        if rec and bid[0] == "2" and st["to"] is None and year < 2000 and not ((st["from"] or 0) >= year - 5 and genuine(st, year)):
            st = age(st, bid, year)  # bâti récent à cette date : laissé tel quel, sauf menuiseries d'aujourd'hui
        elif rec is None and year < 1970:
            st = {**st, "roof": old_roof(None, bid, year, built(bid) or 0), "enduit": plaster(bid)}
        else:
            st = old_state(st, bid, year)
        if rec and year < 1970:
            st = {**st, "enduit": back(st, bid)}
        rows.append((bid, st))
    # Voisins tels qu'ils sont construits à cette date : avec ceux de la maquette 2022, un mur mitoyen manquerait derrière une maison
    # qui n'existait pas encore, ou qu'une fiche a mise en retrait.
    near = R.epoch_context(rows + across(block, year)) if R else lambda _: None
    for bid, st in rows:
        if keep and not keep(bid):
            continue
        m.bati = len(table)
        fs = st.get("facades", [])
        table.append(dict(id=bid, certainty=st["certainty"], facades=max((f["certainty"] for f in fs), default=0)))
        ctx, roofs = near(bid), []
        lod = level if whole or st["mass"].get("module") else 2  # autour d'un monument isolé, les voisins restent simples
        old, first = built(bid) if bid in dates() else None, len(m.P)
        if A:  # murs sans relevé : fenêtres lues sur la maquette 2022 ; les façades de la fiche gardent la priorité
            st = A.dress(st, block, bid, year, epoch, old, lod)
            fs = st.get("facades", [])
        if st["mass"].get("module"):  # monument modelé à part
            kit(st["mass"]["module"]).build(m, st, lod, year)
        elif st["mass"]["type"] == "lod2":
            sh = shell.load(st["mass"].get("of", bid))
            if R:
                roofs.append(R.build(m, sh, st, lod, ctx))
            else:
                for i, f in enumerate(sh["faces"]):
                    m.poly(sh["v"][f], "enduit_lisse", shell.face_color(sh, i))
        elif Q:
            roofs.append(Q.build(m, st, lod, ctx or ()))
        if Q:
            for x in st.get("extra_masses", []):
                roofs.append(Q.build(m, {**st, "mass": x}, lod, ctx or ()))
        if kit("turret"):
            kit("turret").cut_out(m, st)
        if F and lod < 2:
            i0 = len(m.P)
            F.build_all(m, fs, lod)  # ensemble : les façades qui se suivent partagent leurs angles
            if R:
                R.follow(m, i0, [r for r in roofs if r is not None], fs, lod)  # le haut des murs suit un égout fléchi
        if kit("turret"):
            kit("turret").build(m, st, lod)
        if A:
            A.build(m, first, block, bid, st, year, epoch, old, lod, roofs, ctx)  # vu de loin : deux triangles par fenêtre
    m.bati, lod = 0, level if whole else 2
    if ground:
        cell = cells().geometry[block]
        for name in ("ground", "trees", "furniture"):
            k = kit(name)
            if k and (lod < 2 or name != "furniture"):
                k.build(m, cell, epoch, lod)
    return m, table


def clean(a, name):
    """Écarte les triangles dégénérés ou non finis, et le signale."""
    ok = np.isfinite(a["P"]).all((1, 2)) & np.isfinite(a["UV"]).all((1, 2)) & np.isfinite(a["N"]).all((1, 2))
    if not ok.all():
        print(f"  {name} : {int((~ok).sum())} triangles non finis écartés")
    a = {k: v[ok] for k, v in a.items()}
    from krut.ornament import matter

    names = {m: matter(m) for m in set(a["M"])}  # une fiche peut écrire « bois » pour « bois_peint »
    a["M"] = np.array([names[m] for m in a["M"]])
    a["UV"] = near_zero(a)
    return a


def near_zero(a, far=60.0):
    """Coordonnées de texture ramenées près de zéro, par multiples entiers de la taille de la matière.

    Sur un pan très raide elles dépassent le kilomètre, et la compression y perd plus d'un centimètre. La nuance à grande échelle suit
    les mêmes coordonnées : on décale donc d'un bloc chaque morceau continu, et seulement ceux qui sont loin."""
    sizes, uv = tile_sizes(), a["UV"]
    name, m = np.unique(a["M"], return_inverse=True)
    step = np.array([sizes.get(x, 0) for x in name], float)[m]
    mean, move = uv.mean(1), np.zeros((len(uv), 2))
    k = np.flatnonzero((np.abs(uv).max((1, 2)) > far) & (step > 0) & (a["B"] > 0))  # le sol reste en place : il se poursuit d'un îlot à l'autre
    if not len(k):
        return uv
    key = np.c_[np.repeat(m[k], 3), np.round(a["P"][k].reshape(-1, 3) * 500), np.round(uv[k].reshape(-1, 2) * 100)].astype(np.int64)
    _, v = np.unique(key, axis=0, return_inverse=True)
    v = v.reshape(-1, 3)
    n = v.max() + 1
    link = coo_matrix((np.ones(2 * len(k), "i1"), (np.r_[v[:, 0], v[:, 1]], np.r_[v[:, 1], v[:, 2]])), (n, n))
    g = connected_components(link, directed=False)[1][v[:, 0]]
    c = np.bincount(g)
    mid = np.stack([np.bincount(g, mean[k, i]) / np.maximum(c, 1) for i in (0, 1)], 1)[g]
    cell = (step[k] * np.ceil(2 * far / step[k]))[:, None]  # grandes cases : les tuiles voisines, posées une à une, se décalent ensemble
    move[k] = np.round(mid / cell) * cell
    return uv - move[:, None]


@functools.cache
def tile_sizes():
    d = json.loads((ROOT / "data" / "materials.json").read_text())
    return {k: v.get("size") or 0 for k, v in d.get("materials", d).items() if isinstance(v, dict)}


def encode(lin, path, gray=False):
    """Lightmap linéaire -> WebP sRGB de valeur / 4."""
    x = np.clip(lin / 4, 0, 1)
    x = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255
    x = np.round(x).astype("u1")
    x = x.max(-1) if gray else x[..., ::-1]
    cv2.imwrite(str(path), x, [cv2.IMWRITE_WEBP_QUALITY, 88])


def context(block, epoch, radius=45):
    """Voisins simplifiés : masquent le ciel et renvoient la lumière."""
    zone = cells().geometry[block].buffer(radius)
    b = gpd.read_file(WORK / "blocks.gpkg")
    m = Mesh()
    for k in b[b.intersects(zone)].block:
        if k != block:
            for bid, _, st in present(k, EPOCHS[epoch]["year"]):
                if st["mass"]["type"] == "lod2":
                    sh = shell.load(st["mass"].get("of", bid))
                    for i, f in enumerate(sh["faces"]):
                        m.poly(sh["v"][f], "voisin", np.clip(np.array(shell.face_color(sh, i)) * 1.25, 0, 0.9))
                elif kit("param"):
                    kit("param").build(m, st, 2)
    return m.arrays()


SPLIT = {"B097": 2}  # îlots trop lourds pour un seul fichier : 25 Mo au plus chez l'hébergeur, et un chargement par moitié


def shares(block, epoch, table):
    """Part de fichier de chaque bâtiment de la table, le même partage à tous les niveaux : l'îlot est coupé en travers de sa longueur,
    à nombre égal de baies. Le sol, les arbres et le mobilier restent ensemble, dans la première part."""
    out, n = np.zeros(len(table), int), SPLIT.get(block, 1)
    if n > 1:
        rows, C, w = {b: st for b, _, st in present(block, EPOCHS[epoch]["year"])}, [], []
        for t in table[1:]:
            st = rows[t["id"]]
            v = shell.load(st["mass"].get("of", t["id"]))["v"] if st["mass"]["type"] == "lod2" else st["mass"]["footprint"]
            C.append(np.asarray(v, "f8")[:, :2].mean(0))
            w.append(4 + sum(len(f.get("openings") or ()) for f in st.get("facades") or ()))
        C = np.array(C) - np.mean(C, 0)
        s = C @ np.linalg.svd(C, full_matrices=False)[2][0]
        o = np.argsort(s, kind="stable")
        k = np.cumsum(np.array(w)[o])
        out[1 + o] = np.minimum((k - np.array(w)[o] / 2) * n / k[-1], n - 1).astype(int)
    return out


def named(block, k):
    return f"{block}p{k}" if k else block


def export(block, epoch, lod, a, res, part=0, mine=None):
    """Écrit un niveau. mine : triangles de cette part de l'îlot, tous si l'îlot n'est pas partagé."""
    w = Writer()
    big = a["LM"]
    mine = np.ones(len(big), bool) if mine is None else mine
    vx = (res["vx"]["ciel"] + res["vx"]["rebond"]) if res and res["vx"] else np.full((len(big), 3, 3), 0.6)
    sun = res["vx"]["soleil"].max(-1, keepdims=True) if res and "soleil" in res["vx"] else np.zeros((len(big), 3, 1))
    light = np.concatenate([vx, sun], -1)
    for mat in sorted(set(a["M"])):
        for lm in (True, False):
            s = (a["M"] == mat) & (big == lm) & mine
            if not s.any():
                continue
            use_lm = lm and res is not None and bool(res["lm"])
            w.add(mat if use_lm else mat + "__v", mat, a["P"][s].reshape(-1, 3), a["N"][s].reshape(-1, 3), a["UV"][s].reshape(-1, 2),
                  a["C"][s].reshape(-1, 3) if "C" in a else np.repeat(a["T"][s], 3, 0), np.repeat(a["B"][s], 3), LUV=res["uv"][s].reshape(-1, 2) if use_lm else None,
                  light=None if use_lm else light[s].reshape(-1, 4))
    name = named(block, part)
    raw = ROOT / "build" / epoch / f"{name}_lod{lod}.glb"
    w.save(raw, dict(block=name, epoch=epoch, lod=lod))
    out = OUT / epoch / f"{name}_lod{lod}.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Positions sur 16 bits (1,5 mm sur 100 m), teintes et lumière sur 8 bits ; garde nœuds, matières, extras.
    # -vtf : sans lui, l'échelle des UV est rangée dans des textures que nos modèles n'ont pas, et se perd.
    subprocess.run([str(gltfpack()), "-i", str(raw), "-o", str(out), "-cc", "-kn", "-km", "-ke", "-kv", "-vp", "16", "-vt", "16", "-vtf", "-vc", "8"],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["node", str(ROOT / "tools" / "check-glb.mjs"), str(raw), str(out)], check=True, stdout=subprocess.DEVNULL)
    return out


def build(block, epoch, lods=(0, 1, 2), fast=False):
    from krut import bake

    e, t0 = EPOCHS[epoch], time.time()
    files, a0, table, part = {}, None, None, None
    ctx = context(block, epoch)
    detail = fine(block, e["year"]) or any(st["mass"].get("module") for _, _, st in present(block, e["year"]))
    for lod in lods if detail else [2]:
        m, table = compose(block, epoch, lod)
        a = m.arrays()
        if a is None:
            return None
        a = clean(a, f"{block} lod{lod}")
        t1 = time.time()
        if lod == 2:
            a["LM"] = np.zeros(len(a["LM"]), bool)
        size = {0: 2048, 1: 1024, 2: 64}[lod] // (2 if fast else 1)
        res = bake.bake(a, ctx, size=size, samples=8 if fast else {0: 24, 1: 16, 2: 16}[lod], sun=e["sun"], sky=e["sky"])
        part = shares(block, epoch, table)
        # Un îlot partagé reste éclairé d'un seul tenant : ses parts ont la même lightmap.
        paths = [export(block, epoch, lod, a, res, k, part[a["B"]] == k if part.any() else None) for k in range(part.max() + 1)]
        files[lod] = [f"{epoch}/{p.name}" for p in paths]
        if res["lm"]:
            encode(res["lm"]["ciel"] + res["lm"]["rebond"], OUT / epoch / f"{block}_lod{lod}_lm.webp")
            encode(res["lm"]["soleil"], OUT / epoch / f"{block}_lod{lod}_sun.webp", gray=True)
        if a0 is None:
            a0 = a
        print(f"  {block} {epoch} lod{lod} : {len(a['P'])} triangles, {' + '.join(f'{p.stat().st_size / 1e6:.2f}' for p in paths)} Mo, "
              f"géométrie {t1 - t0:.0f} s, lumière {time.time() - t1:.0f} s, {res['tpm']:.1f} texels/m", flush=True)
        t0 = time.time()
    share = part[a0["B"]]
    out = [write(block, epoch, k, detail, a0["P"][share == k].reshape(-1, 3), {i: f[k] for i, f in files.items()},
                 [t if part[i] == k else None for i, t in enumerate(table)]) for k in range(part.max() + 1)]
    return out[0]


def write(block, epoch, part, detail, P, files, table):
    """Notice d'un îlot, ou d'une de ses parts : le site traite chaque part comme un îlot."""
    name = named(block, part)
    info = dict(id=name, detail=detail, bbox=[round(float(v), 2) for v in (*P.min(0), *P.max(0))], lod=files,
                lightmap={k: f"{epoch}/{block}_lod{k}_lm.webp" for k in files if (OUT / epoch / f"{block}_lod{k}_lm.webp").exists()},
                sunmap={k: f"{epoch}/{block}_lod{k}_sun.webp" for k in files if (OUT / epoch / f"{block}_lod{k}_sun.webp").exists()},
                lightmapScale=4, buildings=table)
    f = OUT / epoch / f"{name}.json"
    with open(f.with_suffix(".lock"), "w") as lock:  # les niveaux peuvent être calculés séparément
        fcntl.flock(lock, fcntl.LOCK_EX)
        if f.exists():
            old = json.loads(f.read_text())
            for k in ("lod", "lightmap", "sunmap"):
                info[k] = {**old[k], **{str(i): v for i, v in info[k].items()}}
            if min(files) > min(map(int, old["lod"])):  # le niveau le plus fin fait foi
                info["bbox"], info["buildings"] = old["bbox"], old["buildings"]
        f.write_text(json.dumps(info, ensure_ascii=False))
    return info


def index():
    d = dict(epochs={k: dict(label=v["label"], sun=dict(az=v["sun"]["az"], el=v["sun"]["el"], strength=v["sun"]["strength"], color=v["sun"]["color"]),
                             sky=v["sky"]) for k, v in EPOCHS.items() if (OUT / k).exists()}, blocks={})
    for k in d["epochs"]:
        d["blocks"][k] = [json.loads(f.read_text()) for f in sorted((OUT / k).glob("B*.json"))]
    (OUT / "index.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    print({k: len(v) for k, v in d["blocks"].items()}, "îlots indexés")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("epoch")
    p.add_argument("blocks", nargs="+")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--lod", default="0,1,2")
    o = p.parse_args()
    for b in o.blocks:
        build(b, o.epoch, tuple(map(int, o.lod.split(","))), o.fast)
    index()
