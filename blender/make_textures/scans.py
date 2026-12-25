"""Scans CC0 de Poly Haven et d'ambientCG : téléchargement, lecture, opérations simples.

    s = ph("plastered_wall_03", "2k")      s = acg("Grass004", "2K")

Un scan est un dictionnaire de cartes (voir outils.py). Les fichiers bruts restent hors du dépôt.
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests

from .outils import lin

RAW = Path(os.environ.get("KRUT_MAT_RAW", "/home/user/krut-work/materials/raw"))
UA = {"User-Agent": "krutenau-3d/0.1"}
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"


def _get(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            try:
                r = requests.get(url, headers=UA, timeout=180)
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                break
            except requests.RequestException:
                if i == 4:
                    raise
                time.sleep(2**i)
    return dest


def _read(data):
    im = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_UNCHANGED)
    im = im.astype("f4") / (65535 if im.dtype == np.uint16 else 255)
    return im[..., [2, 1, 0]] if im.ndim == 3 and im.shape[2] == 3 else im[..., [2, 1, 0, 3]] if im.ndim == 3 else im


def _grey(a):
    return a if a.ndim == 2 else a[..., 0]


def _scan(A, N, O, R, H, M=None, alpha=None):
    n = A.shape[0]
    one = np.ones(A.shape[:2], "f4")
    N = (N[..., :3] * 2 - 1).astype("f4")
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    s = dict(A=lin(A[..., :3]), N=N, O=one if O is None else _grey(O), R=one * 0.8 if R is None else _grey(R),
             M=one * 0 if M is None else _grey(M), H=one * 0.5 if H is None else _grey(H))
    if alpha is not None:
        s["alpha"] = _grey(alpha)
    return {k: v if v.shape[0] == n else cv2.resize(v, (A.shape[1], n), interpolation=cv2.INTER_AREA) for k, v in s.items()}


def ph_info(i):
    return json.loads(_get(f"https://api.polyhaven.com/files/{i}", RAW / "ph" / i / "files.json").read_text())


def ph(i, res="2k"):
    """Scan Poly Haven. H : relief 0..1, sans unité."""
    f = ph_info(i)

    def m(*names):
        for name in names:
            if name in f:
                d = f[name].get(res) or f[name][sorted(f[name], key=lambda r: int(r[:-1]))[0]]
                u = d["jpg"]["url"] if "jpg" in d else d["png"]["url"]
                return _read(_get(u, RAW / "ph" / i / u.rsplit("/", 1)[1]).read_bytes())
        return None

    return _scan(m("Diffuse", "diffuse", "col_01", "coll1", "col_1"), m("nor_gl"), m("AO"), m("Rough"), m("Displacement", "Bump"), m("Metal"))


def acg(i, res="2K"):
    """Scan ambientCG. L'archive est lue en mémoire, seules les images attendues sont ouvertes."""
    z = zipfile.ZipFile(io.BytesIO(_get(f"https://ambientcg.com/get?file={i}_{res}-JPG.zip", RAW / "acg" / f"{i}_{res}.zip").read_bytes()))

    def m(name):
        for q in z.namelist():
            if q.lower().endswith((f"_{name}.jpg", f"_{name}.png")):
                return _read(z.read(q))
        return None

    return _scan(m("color"), m("normalgl"), m("ambientocclusion"), m("roughness"), m("displacement"), m("metalness"), m("opacity"))


def source(kind, i):
    if kind == "ph":
        return dict(id=i, site="Poly Haven", url=f"https://polyhaven.com/a/{i}", license="CC0-1.0", license_url=CC0)
    return dict(id=i, site="ambientCG", url=f"https://ambientcg.com/a/{i}", license="CC0-1.0", license_url=CC0)


# --- opérations -------------------------------------------------------------------------------

def turn(s):
    """Quart de tour : ce qui montait suit maintenant u."""
    s = {k: np.rot90(v).copy() for k, v in s.items()}
    x, y = s["N"][..., 0].copy(), s["N"][..., 1].copy()
    s["N"][..., 0], s["N"][..., 1] = -y, x
    return s


def flip_v(s):
    s = {k: v[::-1].copy() for k, v in s.items()}
    s["N"][..., 1] *= -1
    return s


def resize(s, n):
    out = {}
    for k, v in s.items():
        q = cv2.INTER_AREA if v.shape[0] > n else cv2.INTER_CUBIC
        out[k] = cv2.resize(v, (n, n), interpolation=q) if v.shape[0] != n else v
    out["N"] = out["N"] / np.maximum(np.linalg.norm(out["N"], axis=-1, keepdims=True), 1e-6)
    return out


def tile(s, k):
    """Répète le scan k fois dans chaque sens."""
    return {q: np.tile(v, (k, k) + (1,) * (v.ndim - 2)) for q, v in s.items()}


def bend(s, k):
    """Accentue (k > 1) ou adoucit le relief."""
    n = s["N"].copy()
    n[..., :2] *= k
    return {**s, "N": n / np.linalg.norm(n, axis=-1, keepdims=True)}
