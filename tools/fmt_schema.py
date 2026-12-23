"""Remet data/schema/building.schema.json dans sa présentation : tout objet qui tient sur une ligne y reste. python tools/fmt_schema.py"""
import json
from pathlib import Path

P = Path(__file__).parents[1] / "data" / "schema" / "building.schema.json"


def fmt(o, n=0, lim=170):
    one = json.dumps(o, ensure_ascii=False)
    if n and len(one) + n <= lim or not isinstance(o, (dict, list)):
        return one
    pad, end = "  " * (n // 2 + 1), "  " * (n // 2)
    items = o.items() if isinstance(o, dict) else ((None, v) for v in o)
    rows = [f"{pad}{json.dumps(k, ensure_ascii=False) + ': ' if k is not None else ''}{fmt(v, n + 2, lim)}" for k, v in items]
    a, b = "{}" if isinstance(o, dict) else "[]"
    return a + "\n" + ",\n".join(rows) + "\n" + end + b


if __name__ == "__main__":
    P.write_text(fmt(json.loads(P.read_text())) + "\n")
