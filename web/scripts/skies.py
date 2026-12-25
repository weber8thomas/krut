"""Prépare les ciels du site à partir de panoramas HDR Poly Haven (CC0).

    python web/scripts/skies.py <dossier des .hdr>

Écrit web/public/sky/<époque>.webp (demi-sphère haute, 4096 x 1024), <époque>_s.webp (petits
appareils) et sky.json. Valeurs ramenées à une unité commune : 1 = lumière reçue du ciel, soleil
exclu, par un sol horizontal dégagé. Codage : (valeur / 8) ^ (1 / 2,4).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SRC = {
    "1895": "sunflowers",
    "1913": "kloofendal_38d_partly_cloudy",
    "1932": "kloppenheim_03",
    "1945": "mud_road",
    "1978": "qwantani_late_afternoon",
    "2026": "kloofendal_48d_partly_cloudy",
}
OUT = Path(__file__).resolve().parent.parent / "public" / "sky"


def read_hdr(path):
    b = path.read_bytes()
    i = b.index(b"\n\n") + 2
    j = b.index(b"\n", i)
    _, h, _, w = b[i:j].split()
    h, w, p = int(h), int(w), j + 1
    a = np.frombuffer(b, "u1")
    out = np.empty((h, 4, w), "u1")
    for y in range(h):
        assert a[p] == 2 and a[p + 1] == 2
        p += 4
        for c in range(4):
            x = 0
            row = out[y, c]
            while x < w:
                n = int(a[p])
                if n > 128:
                    row[x:x + n - 128] = a[p + 1]
                    x += n - 128
                    p += 2
                else:
                    row[x:x + n] = a[p + 1:p + 1 + n]
                    x += n
                    p += 1 + n
    e = out[:, 3].astype("i4")
    return out[:, :3].transpose(0, 2, 1) * np.ldexp(1.0, e - 136)[..., None]


def main():
    src = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for epoch, name in SRC.items():
        im = read_hdr(src / f"{name}.hdr").astype("f4")
        h, w = im.shape[:2]
        top = im[: h // 2]
        lum = top @ np.array([0.2126, 0.7152, 0.0722], "f4")
        el = np.pi / 2 - (np.arange(h // 2) + 0.5) / h * np.pi
        # Soleil : barycentre des pixels les plus lumineux.
        k = np.argsort(lum.ravel())[-60:]
        sy, sx = np.unravel_index(k, lum.shape)
        s_el = float(np.degrees(np.average(el[sy], weights=lum[sy, sx])))
        s_u = float(np.median(sx) + 0.5) / w
        # Éclairement horizontal, soleil écrêté.
        cap = np.percentile(lum, 99.7)
        clip = top * np.minimum(1, cap / np.maximum(lum, 1e-6))[..., None]
        wgt = (np.sin(el) * np.cos(el))[:, None]
        E = float(((clip @ np.array([0.2126, 0.7152, 0.0722])) * wgt).sum() / (wgt.sum() * w))
        horizon = (clip[-40:] / E).mean((0, 1))
        enc = np.clip(top / E / 8, 0, 1) ** (1 / 2.4)
        img = Image.fromarray((enc * 255 + 0.5).astype("u1"))
        img.save(OUT / f"{epoch}.webp", quality=90, method=6)
        img.resize((2048, 512), Image.LANCZOS).save(OUT / f"{epoch}_s.webp", quality=86, method=6)
        meta[epoch] = {"file": f"{epoch}.webp", "small": f"{epoch}_s.webp", "sunU": round(s_u, 4), "sunEl": round(s_el, 1),
                       "horizon": [round(float(v), 3) for v in horizon],
                       "source": f"https://polyhaven.com/a/{name}_puresky", "licence": "CC0 1.0"}
        print(epoch, name, meta[epoch]["sunEl"], s_u, "horizon", meta[epoch]["horizon"], "max", float(lum.max() / E))
    (OUT / "sky.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")


main()
