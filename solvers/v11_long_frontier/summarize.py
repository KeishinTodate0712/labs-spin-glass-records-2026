"""Validate every result row and print per-length bests against the frozen audit."""
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield line.split("\t")


def main():
    refs = {int(n): int(e) for n, e, _, _ in rows(HERE / "audited_long_525_670.tsv")}
    winners = {int(r[0]): int(r[1]) for r in rows(ROOT / "data/new_records_verified.tsv")}
    assert set(refs) == set(range(525, 671))
    best, seen, counts = {}, set(), Counter()
    for n, e, merit, bits in rows(ROOT / "results/v11_long_frontier_records.tsv"):
        n, e = int(n), int(e)
        assert len(bits) == n and set(bits) == {"0", "1"} and bits not in seen
        word, mask = int(bits, 2), (1 << n) - 1
        corr = (n-k-2*((word ^ (word >> k)) & (mask >> k)).bit_count() for k in range(1, n))
        assert e == sum(c*c for c in corr) and e < refs[n]
        assert abs(Decimal(merit) - Decimal(n*n)/(2*e)) <= Decimal("0.00000000005")
        seen.add(bits)
        counts[n] += 1
        best[n] = min(e, best.get(n, e))
    print("L\taudited_ref_E\tv1_winner_E\tbest_E\tdecrease\trows")
    for n, e in sorted(best.items()):
        print(n, refs[n], winners.get(n, "-"), e, refs[n]-e, counts[n], sep="\t")
    print(f"# {len(seen)} exact distinct sequences, {len(best)} improved lengths")


if __name__ == "__main__":
    main()
