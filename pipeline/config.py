"""Constantes communes : emprise, repère local, chemins.

Repère local du projet : EPSG:3948 (CC48) moins ORIGIN, en mètres,
X vers l'est, Y vers le nord, Z = altitude NGF-IGN69 moins ORIGIN[2].
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"

CRS = "EPSG:3948"
ORIGIN = (2050700.0, 7275100.0, 136.0)

# Emprise du quartier détaillé (lon/lat) et emprise de travail en EPSG:3948.
BBOX_WGS84 = (7.7505, 48.5765, 7.7680, 48.5852)

# Krutenau historique, modélisée finement (repère local) : de l'Ill au boulevard
# de la Victoire et à la place d'Austerlitz. Le reste de l'emprise est un fond simple.
DETAIL = [(-450, 95), (-300, 232), (-200, 312), (-100, 402), (0, 488), (55, 560), (80, 660), (300, 655), (470, 610),
          (478, 400), (440, 180), (400, 40), (290, 45), (205, 60), (215, -45), (190, -110), (130, -185), (45, -130),
          (-25, -115), (-80, -95), (-170, -115), (-260, -95), (-330, -90), (-390, -20), (-440, 45)]


def detail_polygon():
    from shapely.geometry import Polygon

    return Polygon(DETAIL)


def bbox_cc48(margin: float = 0.0):
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    x0, y0, x1, y1 = t.transform_bounds(*BBOX_WGS84)
    return x0 - margin, y0 - margin, x1 + margin, y1 + margin


def to_local(x, y, z=None):
    if z is None:
        return x - ORIGIN[0], y - ORIGIN[1]
    return x - ORIGIN[0], y - ORIGIN[1], z - ORIGIN[2]
