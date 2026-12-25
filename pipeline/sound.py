"""Ambiances sonores des six époques : boucles de 75 s recomposées à partir d'enregistrements libres.

Ce ne sont pas des archives : les sons sont récents ou tirés d'une bibliothèque de bruitages, aucun n'a été
pris à Strasbourg aux dates montrées. Sources et licences : data/sources.json (clés « son-… »).

    python pipeline/sound.py --fetch    télécharge les enregistrements dans data/raw/sound
    python pipeline/sound.py [époque…]  mélange, règle le niveau et écrit web/public/sound et data/sounds.json

Le mélange est circulaire : ce qui dépasse la fin revient au début, la boucle n'a donc pas de couture. Le fichier
porte une demi-seconde de plus à chaque bout ; le lecteur (web/src/sound.ts) boucle entre ces deux marges, et le
décalage ajouté par le codage AAC ne s'entend pas.
"""
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, LISTE = ROOT / "data/raw/sound", ROOT / "web/public/sound", ROOT / "data/sounds.json"
SR, L, MARGE, NIVEAU = 48000, 75.0, 0.5, -24.0  # LUFS, le même pour toutes les époques
N = int(L * SR)

# clé de data/sources.json : (page d'archive.org, fichier, premiers octets suffisants)
R = "Red_Library_"
FICHIERS = {
    "son-gallia": ("aporee_50893_58060", "strasbourgamquaibeigaliaguterpegel.mp3", None),
    "son-cloches": ("aporee_48275_54906", "BellscathedralchurchesfromtherearwindowStrasbourg.mp3", None),
    "son-botanique": ("aporee_22147_25714", "bota.mp3", None),
    "son-corbeaux": ("aporee_51452_58709", "strasbourgplaceausterlitzraben.mp3", None),
    "son-chevaux": ("aporee_58646_67294", "MIXPRE273.mp3", None),
    "son-tram": ("aporee_64345_74261", "240529FFOalteTatraschnelleVorbeifahrt.mp3", None),
    "son-merle": ("aporee_49155_56018", "merel1kuipersstraat1mei19997930.mp3", 14_000_000),
    "son-feuillage": ("aporee_45007_51137", "CAPSValleyTraoueroWindinthetreesleaves.mp3", None),
    "son-velos": ("aporee_60638_69681", "03Wegrand.mp3", None),
    "son-moineaux": ("aporee_43899_49959", "cphchristianiamoineaux150416h00.mp3", None),
    "son-cheval-paves": (R + "Animals_Horses_3", "R14-26-Horse on Cobblestone.wav", None),
    "son-cheval-trot": (R + "Animals_Horses_2", "R13-53-Horse Trotting on Stone.wav", None),
    "son-voiture-a-cheval": (R + "Animals_Horses_4", "R23-54-Horse Carriage in Distance.wav", None),
    "son-chariot": (R + "Wagons", "R22-06-Horse and Wagon Pass By Hard Road.wav", None),
    "son-chariot-lent": (R + "Wagons", "R12-53-Horse-drawn Wagon In and Out.wav", None),
    "son-eau-bois": (R + "Water_2", "R23-43-Water Against Wood.wav", None),
    "son-auto-ancienne": (R + "Cars_1", "R03-10-Large Auto Drive by.wav", None),
    "son-auto-ancienne-2": (R + "Cars_2", "R03-50-Auto Drive By.wav", None),
    "son-camion-ancien": (R + "Trucks", "R03-26-Large Old Truck By.wav", None),
    "son-circulation": (R + "Ambience_2", "R20-05-Distant Traffic in City.wav", None),
    "son-voiture-1": (R + "Cars_3", "R20-18-Car approach and By.wav", None),
    "son-voiture-2": (R + "Cars_3", "R20-14-Car Passes By in Low Gear.wav", None),
    "son-cyclomoteur": (R + "Motorcycles", "R16-61-Small Motorbike.wav", None),
}

# fond : (source, [débuts des extraits], durée d'un extrait, niveau dB, passe-haut Hz, passe-bas Hz)
# passage : (source, début, durée, instant dans la boucle, niveau dB, passe-haut, passe-bas, de gauche à droite, fondus s, écho)
# Les bandes de la bibliothèque de bruitages s'ouvrent sur une annonce parlée : les débuts d'extrait la laissent de côté.
AIR = ("son-feuillage", [178.0], 80.0)
MOINEAUX = ("son-moineaux", [1.0], 56.0)
RECETTES = {
    "1895": (
        [(*AIR, -47, 150, 3000), ("son-eau-bois", [1.0], 46.0, -45, 250, 5000), (*MOINEAUX, -46, 2300, None)],
        [("son-cheval-paves", 3.0, 14.0, 3.0, -31, 180, 7000, (-0.8, 0.6), (2, 3), 0.25),
         ("son-chariot", 1.9, 21.3, 20.0, -35, 90, 4200, (0.7, -0.7), (5, 7), 0.3),
         ("son-cloches", 3.5, 46.0, 24.0, -41, 180, 1500, (0.3, 0.3), (1.5, 8), 0.5),
         ("son-voiture-a-cheval", 4.4, 14.6, 45.0, -36, 200, 5000, (-0.5, 0.8), (2, 3), 0.3),
         ("son-chevaux", 4.0, 26.0, 55.0, -38, 450, 6000, (0.8, -0.2), (6, 9), 0.35)]),
    "1913": (
        [(*AIR, -47, 150, 3000), (*MOINEAUX, -48, 2300, None), ("son-merle", [2.0], 78.0, -45, 1500, None), ("son-eau-bois", [2.0], 45.0, -49, 250, 5000)],
        [("son-chariot-lent", 1.0, 21.0, 0.0, -34, 90, 5000, (0.8, -0.5), (4, 4), 0.3),
         ("son-tram", 22.0, 34.0, 18.0, -34, 90, 3200, (-0.9, 0.9), (6, 8), 0.3),
         ("son-cheval-trot", 0.1, 14.0, 43.0, -33, 180, 6500, (0.0, 0.9), (0.6, 4), 0.25),
         ("son-cloches", 598.0, 44.0, 40.0, -42, 180, 1400, (-0.4, -0.4), (6, 8), 0.5),
         ("son-voiture-a-cheval", 4.4, 14.6, 57.0, -36, 200, 5000, (0.6, -0.8), (3, 3), 0.3)]),
    "1932": (
        [(*AIR, -46, 120, 3000), (*MOINEAUX, -49, 2300, None)],
        [("son-auto-ancienne", 1.2, 20.0, 1.0, -32, 70, 5000, (-0.9, 0.9), (4, 6), 0.25),
         ("son-tram", 22.0, 34.0, 15.0, -34, 90, 3000, (0.9, -0.9), (6, 8), 0.3),
         ("son-cheval-paves", 3.0, 14.0, 41.0, -37, 180, 5000, (0.7, -0.4), (3, 4), 0.35),
         ("son-cloches", 49.0, 23.0, 50.0, -42, 180, 1500, (0.4, 0.4), (1.5, 5), 0.5),
         ("son-auto-ancienne-2", 1.8, 14.0, 52.0, -34, 70, 4500, (0.8, -0.8), (3, 4), 0.25),
         ("son-camion-ancien", 1.0, 32.0, 56.0, -38, 70, 2000, (-0.6, 0.2), (8, 10), 0.4)]),
    "1945": (
        [(*AIR, -48, 150, 2500), ("son-merle", [2.0], 78.0, -47, 1500, None)],
        [("son-corbeaux", 0.8, 26.0, 4.0, -40, 900, 5000, (-0.5, -0.3), (1.5, 2), 0.5),
         ("son-cloches", 49.0, 23.0, 32.0, -38, 200, 1400, (0.4, 0.4), (1.5, 6), 0.7),
         ("son-chevaux", 30.0, 24.0, 52.0, -40, 500, 4000, (0.9, 0.1), (8, 9), 0.6)]),
    "1978": (
        [("son-circulation", [3.0], 96.0, -37, 60, 5000), (*MOINEAUX, -50, 2300, None)],
        [("son-voiture-1", 5.0, 38.0, 0.0, -31, 60, 6000, (-0.9, 0.9), (8, 8), 0.2),
         ("son-cyclomoteur", 0.1, 7.2, 30.0, -34, 120, 4000, (0.9, -0.9), (1, 1), 0.3),
         ("son-voiture-2", 1.0, 40.0, 38.0, -33, 60, 5500, (0.8, -0.8), (8, 10), 0.2),
         ("son-cloches", 21.8, 27.0, 14.0, -45, 200, 1300, (0.3, 0.3), (0.6, 8), 0.5)]),
    "2026": (
        [("son-gallia", [3.0], 42.0, -42, 150, 5000), ("son-feuillage", [84.0], 80.0, -46, 1200, None), ("son-botanique", [0.8], 59.0, -44, 1700, None), ("son-merle", [70.0], 78.0, -47, 1500, None)],
        [("son-velos", 11.5, 6.0, 6.0, -38, 1300, None, (-0.9, 0.9), (2.8, 2.8), 0.1),
         ("son-gallia", 100.0, 28.5, 15.0, -38, 70, 1500, (0.7, 0.1), (3, 4), 0.35),
         ("son-velos", 30.0, 6.0, 42.0, -38, 1300, None, (0.9, -0.9), (2.8, 2.8), 0.1),
         ("son-velos", 79.0, 5.6, 56.0, -39, 1300, None, (-0.7, 0.8), (2.6, 2.6), 0.1),
         ("son-cloches", 598.0, 40.0, 38.0, -45, 200, 1500, (-0.3, -0.3), (6, 8), 0.5)]),
}


def fetch():
    H = {"User-Agent": "sound-research/1.0"}
    RAW.mkdir(parents=True, exist_ok=True)
    for k, (page, f, octets) in FICHIERS.items():
        o = RAW / (k + Path(f).suffix)
        if o.exists():
            continue
        h = {**H, "Range": f"bytes=0-{octets}"} if octets else H
        time.sleep(1.5)  # une requête à la fois
        with urllib.request.urlopen(urllib.request.Request(f"https://archive.org/download/{page}/{urllib.parse.quote(f)}", headers=h), timeout=400) as r:
            o.write_bytes(r.read())
        print(k, o.stat().st_size // 1024, "ko")


def lire(k, t0, d):
    f = next(RAW.glob(k + ".*"))
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(d), "-i", str(f), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
    x = np.frombuffer(r.stdout, "f4").reshape(-1, 2).T.astype("f8")
    assert abs(x.shape[1] / SR - d) < 0.15, (k, t0, d, x.shape[1] / SR)
    return x


def filtre(x, bas, haut):
    if bas:
        x = sosfiltfilt(butter(3, bas, "highpass", fs=SR, output="sos"), x)
    if haut:
        x = sosfiltfilt(butter(2, haut, "lowpass", fs=SR, output="sos"), x)
    return x


def niveau(x, db):
    """Met à `db` le niveau des moments forts : 90e centile de l'énergie par tranches de 0,4 s."""
    n = int(0.4 * SR)
    e = (x[:, : x.shape[1] // n * n] ** 2).mean(0).reshape(-1, n).mean(1)
    return x * 10 ** (db / 20) / np.sqrt(np.percentile(e, 90) + 1e-12)


def adoucir(x, db, taux=3.0):
    """Au-dessus de `db`, le niveau ne monte plus qu'au tiers : un passage proche reste un passage au loin."""
    n = int(0.5 * SR)
    w = np.hanning(n)
    e = np.sqrt(np.maximum(np.fft.irfft(np.fft.rfft((x ** 2).mean(0), x.shape[1] + n) * np.fft.rfft(w / w.sum(), x.shape[1] + n), x.shape[1] + n), 0)[n // 2 : n // 2 + x.shape[1]])
    return x * np.minimum(1, (10 ** (db / 20) / np.maximum(e, 1e-9)) ** (1 - 1 / taux))


def cyclomoteur(x):
    """Moteur au ralenti de la bibliothèque, enchaîné deux fois, puis mis en mouvement : approche, passage, éloignement."""
    f = SR
    a, b = fondu(x, 0, 1.0), fondu(x, 1.0, 0)
    y = np.zeros((2, 2 * x.shape[1] - f))
    y[:, : x.shape[1]] += a
    y[:, x.shape[1] - f :] += b
    t = np.linspace(-1, 1, y.shape[1])
    q = np.cumsum(1.18 - 0.05 * np.tanh(6 * t))  # plus aigu à l'approche qu'à l'éloignement
    q = q[q < y.shape[1] - 1]
    y = np.stack([np.interp(q, np.arange(y.shape[1]), c) for c in y])
    t = np.linspace(-1, 1, y.shape[1])
    return y / (1 + (t / 0.16) ** 2) * (1 - t ** 4)


def poser(b, x, t):
    i = (int(t * SR) + np.arange(x.shape[1])) % N
    np.add.at(b, (slice(None), i), x) if x.shape[1] > N else b.__setitem__((slice(None), i), b[:, i] + x)


def fondu(x, a, b):
    a, b = int(a * SR), int(b * SR)
    x = x.copy()
    x[:, :a] *= np.sin(np.linspace(0, np.pi / 2, a))
    x[:, x.shape[1] - b:] *= np.cos(np.linspace(0, np.pi / 2, b))
    return x


def melange(ep):
    fonds, passages = RECETTES[ep]
    sec, mouille = np.zeros((2, N)), np.zeros((2, N))
    for k, debuts, d, db, bas, haut in fonds:
        n = max(len(debuts), int(np.ceil(L / (d - 4.0))))  # extraits enchaînés par des fondus de 4 s au moins, sur tout le tour
        pas = L / n
        x = min(d - pas, 6.0)
        for i in range(n):
            s = niveau(filtre(lire(k, debuts[i % len(debuts)], pas + x), bas, haut), db)
            poser(sec, fondu(s if i % 2 == 0 else s[::-1], x, x), i * pas)
    for k, t0, d, t, db, bas, haut, (p0, p1), (a, b), echo in passages:
        x = lire(k, t0, d)
        m = adoucir(niveau(filtre(cyclomoteur(x) if k == "son-cyclomoteur" else x, bas, haut), db), db - 2).mean(0)
        th = (np.linspace(p0, p1, len(m)) + 1) * np.pi / 4
        s = fondu(np.stack([m * np.cos(th), m * np.sin(th)]) * 2 ** 0.5, a, b)
        poser(sec, s, t)
        poser(mouille, s * echo, t)
    rng = np.random.default_rng(1895)  # écho de rue : 1,1 s, sourd
    t = np.arange(int(1.4 * SR)) / SR
    h = filtre(rng.standard_normal((2, len(t))) * 10 ** (-3 * t / 1.1) * (t > 0.012), 200, 3000)
    h /= np.sqrt((h ** 2).sum(1, keepdims=True))
    y = sec + np.fft.irfft(np.fft.rfft(mouille, N) * np.fft.rfft(h, N), N)
    return y


def mesure(args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    r = r[r.rindex("Summary:"):]
    return float(re.search(r"I:\s+(-?[\d.]+) LUFS", r)[1]), float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", r)[1])


def brut(x):
    return ["-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", str(x)]


def ecrire(ep, y, tmp):
    pcm = Path(tmp) / f"{ep}.f32"
    for _ in range(3):  # niveau, puis crêtes adoucies, puis niveau à nouveau
        np.concatenate([y, y], 1).T.astype("f4").tofile(pcm)
        y = y * 10 ** ((NIVEAU - mesure(brut(pcm))[0]) / 20)
        s = 0.35
        a = np.abs(y)
        y = np.where(a > s, np.sign(y) * (s + (0.62 - s) * np.tanh((a - s) / (0.62 - s))), y)
    m = int(MARGE * SR)
    np.concatenate([y[:, -m:], y, y[:, :m]], 1).T.astype("f4").tofile(pcm)
    OUT.mkdir(parents=True, exist_ok=True)
    o = OUT / f"{ep}.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *brut(pcm), "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", "-map_metadata", "-1", "-fflags", "+bitexact", str(o)], check=True)
    pcm.unlink()
    lufs, crete = mesure(["-i", str(o)])
    return {"file": o.name, "seconds": L, "lufs": lufs, "peak": crete, "sources": sorted({x[0] for p in RECETTES[ep] for x in p})}


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        sys.exit(fetch())
    import tempfile

    liste = json.loads(LISTE.read_text()) if LISTE.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        for ep in [a for a in sys.argv[1:] if a in RECETTES] or RECETTES:
            liste[ep] = ecrire(ep, melange(ep), tmp)
            print(ep, liste[ep], (OUT / f"{ep}.m4a").stat().st_size // 1000, "ko", flush=True)
    LISTE.write_text(json.dumps({k: liste[k] for k in RECETTES if k in liste}, ensure_ascii=False, indent=1) + "\n")
