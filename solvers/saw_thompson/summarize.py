"""Check the record history and write the best result for each length."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield line.split("\t")


baseline = {int(n): int(e) for n, e, *_ in rows(ROOT / "data/sota_baseline_2026.tsv")
            if e.isdigit()}
best = {}
for n, e, reported, bits in rows(ROOT / "results/saw_thompson_records.tsv"):
    n, e = int(n), int(e)
    assert len(bits) == n and set(bits) <= {"0", "1"}
    assert abs(n*n/(2*e) - float(reported)) < 1e-9
    assert e < best.get(n, (baseline[n], None))[0]
    best[n] = e, bits

report = ["L\tbaseline_E\tbest_E\tenergy_reduction\tbaseline_F\tbest_F\tskew\tseq01"]
for n, (e, bits) in sorted(best.items()):
    c = n//2
    skew = n%2 == 1 and all((bits[c+j] != bits[c-j]) == bool(j%2) for j in range(1, c+1))
    report.append(f"{n}\t{baseline[n]}\t{e}\t{baseline[n]-e}\t"
                  f"{n*n/(2*baseline[n]):.8f}\t{n*n/(2*e):.8f}\t{int(skew)}\t{bits}")
(HERE / "best_by_length.tsv").write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"{len(best)} improved lengths")
