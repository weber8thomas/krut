"""Reteinte pièce par pièce d'un scan répété (pavés, briques) : la répétition ne se voit plus."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .outils import blur


def reteinte(s, seed, part=0.7, val=0.09, chaud=0.05, pct=40, lim=(-0.13, 0.18)):
    """-> albédo reteinté, masque des pièces.

    Les pièces sont les zones en relief du scan. part : part de l'écart propre au scan effacée ; val : écart de clarté
    tiré au hasard ; chaud : écart de chaleur ; pct : part de la surface prise par les joints, en centièmes."""
    h = blur(s["H"], 2) - blur(s["H"], 40)
    m = h > np.percentile(h, pct)
    lab, n = ndimage.label(m)
    for a, b in ((lab[0], lab[-1]), (lab[:, 0], lab[:, -1])):  # pièces à cheval sur le bord : une seule teinte
        for i, j in {(int(i), int(j)) for i, j in zip(a, b) if i and j and i != j}:
            lab[lab == j] = i
    q = np.pad(lab, 48, mode="wrap")
    near = ndimage.distance_transform_edt(q == 0, return_distances=False, return_indices=True)
    I = q[near[0], near[1]][48:-48, 48:-48]
    w = m.astype("f4")
    area = np.maximum(np.bincount(I.ravel(), w.ravel(), n + 1), 1)
    own = np.stack([np.bincount(I.ravel(), (s["A"][..., c] * w).ravel(), n + 1) / area for c in range(3)], -1)
    ref = (s["A"] * w[..., None]).sum((0, 1)) / w.sum()
    rng = np.random.default_rng(seed)
    v, t = rng.normal(0, val, n + 1).clip(*lim), rng.uniform(-chaud, chaud, n + 1)
    gain = (ref / np.maximum(own, 1e-3)) ** part * (1 + v)[:, None] * (1 + t[:, None] * np.array([1.0, 0.0, -0.9]))
    w = blur(w, 2)
    return s["A"] * (1 + (np.clip(gain, 0.55, 1.8)[I] - 1) * w[..., None]).astype("f4"), w
