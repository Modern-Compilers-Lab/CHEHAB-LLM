"""Tabulate best costs across regimes per benchmark."""
import csv

m = {}
with open("results/_manifest.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        key = (r["benchmark"], r["regime"])
        cost = ""
        bi = ""
        if r["best"] and "cost=" in r["best"]:
            try:
                cost = float(r["best"].split("cost=")[1].split()[0])
            except Exception:
                pass
            try:
                bi = int(r["best"].split("best_iter=")[1])
            except Exception:
                pass
        m[key] = (cost, bi)

benches = sorted({k[0] for k in m if k[1] == "c3"})
b_h = "benchmark"
print(f"{b_h:24} {'c3':>16} {'c4':>16} {'c5':>16} {'c45':>16} {'c6':>16}")
for b in benches:
    c = [m.get((b, r), ("", ""))[0] for r in ("c3", "c4", "c5", "c45", "c6")]
    bi = [m.get((b, r), ("", ""))[1] for r in ("c3", "c4", "c5", "c45", "c6")]
    if any(x != "" for x in c[1:]):  # at least one of c4/c5/c45/c6 ran
        cells = [f"{c[i]}@{bi[i]}" if c[i] != "" else "-" for i in range(5)]
        print(f"{b:24} {cells[0]:>16} {cells[1]:>16} {cells[2]:>16} {cells[3]:>16} {cells[4]:>16}")
