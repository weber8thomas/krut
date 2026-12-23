"""Superpose une fiche à ses photos de façade pour vérifier le relevé.

    python pipeline/check_facade.py 2B813065 [année]  -> data/work/check/<clé>.jpg
"""
import json
import math
import sys

import cv2
import numpy as np

from config import ROOT, WORK
from facades import grid


def main(bid, year=2026):
    b = json.loads((ROOT / "data" / "buildings" / f"{bid}.json").read_text())
    meas = {m["key"]: m for m in json.loads((WORK / "facades" / f"{bid}.json").read_text())}
    st = next(s for s in b["states"] if (s["from"] or -9999) <= year < (s["to"] or 9999))
    out = WORK / "check"
    out.mkdir(exist_ok=True)
    for f in st.get("facades", []):
        m = meas.get(f.get("key"))
        if not m:
            print("sans planche :", f.get("key"))
            continue
        px, z1 = m["px"], m["image_z1"]
        ims = [cv2.imread(str(WORK / "facades" / n)) for n in (f"{f['key']}_ref.jpg", *[v["file"] for v in m["views"][:2]])]
        L = math.dist(f["a"], f["b"])

        def P(u, z):
            return int(u * px), int((z1 - z) * px)

        res = []
        for im in ims:
            def rect(u, z, w, h, col, th=3):
                cv2.rectangle(im, P(u, z + h), P(u + w, z), col, th)
            for o in f.get("openings", []):
                col = (0, 0, 255) if "porte" not in o["t"] else (255, 0, 200)
                rect(o["u"] - o["w"] / 2, o["z"], o["w"], o["h"], col)
            for q in f.get("bands", []) + f.get("zones", []):
                rect(q.get("u", 0), q["z"], q.get("w", L), q["h"], (0, 200, 0), 2)
            for q in f.get("balconies", []):
                rect(q["u"], q["z"], q["w"], 1.0, (255, 120, 0), 2)
            for q in f.get("oriel", []):
                rect(q["u"], q["z"], q["w"], q["h"], (200, 200, 0), 4)
            for q in f.get("signs", []):
                rect(q["u"], q["z"], q["w"], q["h"], (0, 140, 255), 2)
            for t in f.get("timber", {}).get("members", []):
                cv2.line(im, P(t[0], t[1]), P(t[2], t[3]), (0, 255, 255), 3)
            for z in (f["z0"], f["z1"]):
                cv2.line(im, P(0, z), P(L, z), (255, 0, 0), 3)
            s = min(45, 1500 * px / im.shape[0], 2400 * px / (len(ims) * im.shape[1]))
            r = cv2.resize(im, (int(im.shape[1] * s / px), int(im.shape[0] * s / px)), interpolation=cv2.INTER_AREA)
            res += [grid(r, m["image_z0"], z1, m["length"], s), np.full((r.shape[0], 8, 3), 255, "u1")]
        cv2.imwrite(str(out / f"{f['key']}.jpg"), np.hstack(res), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out / f"{f['key']}.jpg")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2026)
