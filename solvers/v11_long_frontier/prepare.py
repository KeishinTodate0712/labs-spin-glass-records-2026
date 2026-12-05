"""Build the fixed comparator and seed list before starting the search."""
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "solvers/audit_polish"
audit = run_path(str(OLD / "audit_sources.py"))
energy = audit["energy"]
bound = audit["bound_from_print"]
references = {}
seeds = {}


def rows(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line and line[0].isdigit():
            yield line.split()


def offer(n, e, source):
    if 525 <= n <= 670 and (n not in references or e < references[n][0]):
        references[n] = (e, source)


def verify(row):
    n, e = map(int, row[:2])
    bits = next((x for x in reversed(row) if len(x) == n and not set(x) - {"0", "1"}), "")
    if len(bits) != n or set(bits) - {"0", "1"} or energy(bits) != e:
        raise ValueError(f"Invalid witness at {n=}, {e=}")
    return n, e, bits


def seed(n, e, bits, source):
    seeds.setdefault((n, bits), (e, source))


def main():
    winners = list(rows(ROOT / "data/new_records_verified.tsv"))
    for row in winners:
        n, e, bits = verify(row)
        seed(n, e, bits, "v1-winner")
        offer(n, e, "v1.0.0 verified winner")
    by_family = defaultdict(dict)
    for path in [OLD / "character_final.tsv", HERE / "char_631_670.tsv"]:
        for row in rows(path):
            if int(row[0]) < 525 and row[5] != "N":
                continue
            n, e, bits = verify(row)
            key = (n, row[2])
            if key in by_family and by_family[key] != row:
                raise ValueError(f"Overlapping audits disagree at {key}")
            by_family[key] = row
            offer(n, e, " ".join(row[2:-1]))
            if row[5] == "N" or n >= 631:
                seed(n, e, bits, f"character-{row[5]}")
    assert all(sum(k[0] == n for k in by_family) == 5 for n in range(525, 671))
    for n in range(525, 631):
        row = min((r for (length, _), r in by_family.items() if n == length),
                  key=lambda r: int(r[1]))
        seed(n, int(row[1]), row[-1], "best-character")

    for filename in ["_dl_all_best_this_work.tsv", "seeds_2026.tsv"]:
        coverage = set()
        for row in rows(ROOT / "data" / filename):
            n = int(row[0])
            if 525 <= n <= 670:
                n, e, bits = verify(row)
                coverage.add(n)
                offer(n, e, filename)
                if filename == "seeds_2026.tsv" and e <= references[n][0]:
                    seed(n, e, bits, "public-seed")
        assert set(range(631, 671)) <= coverage
    for row in rows(OLD / "public_legendre_baseline.tsv"):
        if 525 <= int(row[0]) <= 670:
            n, e, _ = verify(row)
            offer(n, e, "public Legendre witness")
    known = set()
    for row in rows(ROOT / "data/_dl_best_previously_known.tsv"):
        n = int(row[0])
        if 525 <= n <= 670:
            offer(n, bound(n, row[1]), "published printed F=" + row[1])
            known.add(n)
    assert set(range(631, 671)) <= known
    for row in rows(OLD / "audit_comparison.tsv"):
        offer(int(row[0]), int(row[-1]), "prior audit comparison")
    for row in rows(ROOT / "data/audited_baseline_2026.tsv"):
        n, e = map(int, row[:2])
        desc = " ".join(row[3:])
        if e % 4 != (n // 2) % 4:
            desc = "conservative rounded-F threshold: " + desc
        offer(n, e, desc)
    # Check the frozen v1 solver outputs, including lengths omitted from the release.
    for name in ["gpu_mts", "gpu_v2", "legendre_escape", "midlength",
                 "relaxed_cont", "saw_thompson", "wave2_cpu"]:
        path = ROOT / "results" / f"{name}_records.tsv"
        for row in rows(path):
            n, e = map(int, row[:2])
            if 525 <= n <= 670 and e < references[n][0]:
                n, e, bits = verify(row)
                offer(n, e, "v1 solver " + name)
                seed(n, e, bits, name)
    assert set(references) == set(range(525, 671))
    with (HERE / "audited_long_525_670.tsv").open("w", newline="\n") as f:
        f.write("# L\tbest_E\tbest_F\tsource\n")
        for n, (e, source) in sorted(references.items()):
            f.write(f"{n}\t{e}\t{n*n/(2*e):.10f}\t{source}\n")
    with (HERE / "seeds.tsv").open("w", newline="\n") as f:
        f.write("# L\tE\tsource\tseq01\n")
        for (n, bits), (e, source) in sorted(seeds.items()):
            f.write(f"{n}\t{e}\t{source}\t{bits}\n")
    print("Verified v1 winners:", len(winners), "seed counts:",
          dict(Counter(source for _, source in seeds.values())))


if __name__ == "__main__":
    main()
