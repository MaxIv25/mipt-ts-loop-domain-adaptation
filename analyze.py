"""Produce the descriptive baseline figure and paired tests from verified data."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

from verify import verify

NAMES = {"medqa": "MedQA", "aqua": "AQuA-RAT", "arc": "ARC-Challenge"}


def wilson(hits, n):
    z = NormalDist().inv_cdf(0.975)
    p = hits / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center - half, center + half]


def paired(rows):
    """Two-sided exact McNemar test on the last two exits, one vote per item."""
    fixed = sum(r["l3"] != r["gold"] == r["l4"] for r in rows)
    lost = sum(r["l3"] == r["gold"] != r["l4"] for r in rows)
    n = fixed + lost
    tail = sum(math.comb(n, i) for i in range(min(fixed, lost) + 1)) / 2**n
    return dict(fixed=fixed, lost=lost, delta_pp=100*(fixed-lost)/len(rows),
                exact_p=min(1.0, 2*tail))


def figure(data):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 382" width="1050" height="382">',
             '<title>Ouro-1.4B. Точность выбора буквы на четырёх выходах в процентах</title>',
             '<rect width="1050" height="382" fill="#fff"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#19283b">']

    def text(x, y, value, size=14, anchor="start", weight=400, color="#19283b"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'font-weight="{weight}" fill="{color}">{value}</text>')

    text(30, 34, "Ouro-1.4B  /  Точность выбора буквы, %", 21, weight=700)
    text(1022, 33, "Zero-shot  ·  без генерации объяснения", 14, "end")
    for col, ((key, name), color) in enumerate(zip(NAMES.items(), ["#0b766d", "#a34410", "#304db4"])):
        d = data[key]
        x = 63 + 341*col
        text(x, 79, name, 18, weight=700, color=color)
        text(x+255, 79, f'n = {d["n"]}', 14, "end")
        for value in (0, 25, 50, 75, 100):
            y = 303 - 1.92*value
            lines.append(f'<path d="M{x-8} {y}h271" stroke="#dce3ea"/>')
            text(x-16, y+5, value, 12, "end", color="#49596b")
        chance_y = 303 - 192*d["chance"]
        lines.append(f'<path d="M{x-8} {chance_y}h271" stroke="#697686" stroke-dasharray="5 5"/>')
        points = [(x+12+77*i, 303-192*p) for i, p in enumerate(d["accuracy"])]
        path = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
        lines.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3"/>')
        for i, (a, b) in enumerate(points):
            lines.append(f'<circle cx="{a}" cy="{b}" r="5" fill="{color}" stroke="#fff" stroke-width="2"/>')
            text(a, b-12, f'{100*d["accuracy"][i]:.1f}'.replace(".", ","), 14, "middle", 700, color)
            text(a, 326, i+1, 14, "middle")
    text(30, 363, "Номер прохода по горизонтали. Пунктир показывает точность равномерного угадывания.", 14)
    return "\n".join([*lines, "</g></svg>"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    verify(folder)
    data = json.loads((folder / "metrics.json").read_text())["datasets"]
    with (folder / "predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    analysis = {}
    for name, d in data.items():
        group = [r for r in rows if r["dataset"] == name]
        comparison = paired(group)
        if (comparison["fixed"], comparison["lost"]) != (d["fixed"][-1], d["lost"][-1]):
            raise ValueError("Transition count mismatch")
        analysis[name] = dict(wilson95_exit4=wilson(d["correct"][-1], d["n"]),
                              exit3_to_4=comparison)
    (folder / "statistics.json").write_text(json.dumps(analysis, indent=2) + "\n")
    (folder / "accuracy.svg").write_text(figure(data))


if __name__ == "__main__":
    main()
