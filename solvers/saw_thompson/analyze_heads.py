"""Fit chirp run lengths and export portable binary prefixes and CPU input."""
from itertools import groupby
import json
from math import sqrt
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
seeds = {}
profiles = {}
for row in (ROOT / "data/seeds_2026.tsv").read_text().splitlines():
    if row.startswith("#") or not row.strip():
        continue
    length, energy, merit, skew, source, bits = row.split("\t")
    length = int(length)
    if skew == "1" and 451 <= length <= 585:
        seeds[length] = bits
        profiles[length] = [len(list(group)) for _, group in groupby(bits)]

# Fit intact long heads in the stated training range. Shifted continuations
# retain their raw run profiles in the export but do not define a fit at bit 0.
training = [n for n, p in profiles.items() if 500 <= n <= 573 and p[0] >= 20]
weights = [median(profiles[n][i] / sqrt(n) for n in training) for i in range(10)]
residuals = [median(abs(profiles[n][i] - w * sqrt(n)) for n in training)
             for i, w in enumerate(weights)]
templates = {}
cpu = []
for n in [*range(537, 567, 2), *range(587, 616, 2)]:
    templates[n] = []
    for name, runs in [("pooled", [max(1, round(w * sqrt(n))) for w in weights]),
                       *((str(src), [max(1, round(r * sqrt(n / src)))
                         for r in profiles[src][:14]]) for src in (501, 527, 573))]:
        bits = "".join(("1" if i % 2 == 0 else "0") * r for i, r in enumerate(runs))
        for h in (48, 68, 88):
            prefix = bits[:h]
            assert len(prefix) == h
            templates[n].append(dict(model=name, H=h, prefix01=prefix))
            cpu.append(f"{n}\t{name}\t{prefix}\n")
export = dict(model="r_i(L) = median(r_i(n)/sqrt(n))*sqrt(L); rounded per run",
              training_lengths=training, coefficients=weights, median_abs_residual=residuals,
              input_encoding="raw TSV orientation, first bit at index 0",
              seed_profiles={n: dict(first_bit=seeds[n][0], runs=r)
                             for n, r in profiles.items()}, templates=templates)
(HERE / "chirp_prefixes.json").write_text(json.dumps(export, indent=2) + "\n")
(HERE / "prefixes.tsv").write_text("".join(cpu))
for n in (451, 455, 461, 501, 527, 573):
    print(n, profiles[n][:8])
print("fit lengths", training, "median absolute residual (bits)", residuals[:5])
