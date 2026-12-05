"""Audit cached primary results and assemble independently rescored search seeds."""

from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from itertools import combinations
from pathlib import Path
import re
import runpy
import tarfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MID = ROOT / "solvers/midlength"
AUDIT = ROOT / "solvers/audit_polish"
FIRST, LAST = 195, 455

worker = runpy.run_path(str(MID / "prepare.py"))
previous = runpy.run_path(str(AUDIT / "audit_sources.py"))
energy = worker["energy"]
bounds = defaultdict(dict)
seeds = defaultdict(dict)


def register(n, e, source, seq=None):
    if not FIRST <= n <= LAST:
        return
    assert e > 0 and e % 4 == (n // 2) % 4, (n, e, source)
    bounds[n][source] = min(e, bounds[n].get(source, e))
    if seq is not None:
        add_seed(n, e, seq)


def canonical(seq):
    alternate = "".join(str(int(bit) ^ (i % 2)) for i, bit in enumerate(seq))
    variants = (seq, seq[::-1], alternate, alternate[::-1])
    return min(v if v[0] == "0" else v.translate(str.maketrans("01", "10"))
               for v in variants)


def add_seed(n, e, seq):
    assert len(seq) == n and set(seq) <= {"0", "1"} and energy(seq) == e, (n, e)
    if FIRST <= n <= LAST:
        seeds[n][canonical(seq)] = e


def unique_printed_energy(n, factor):
    factor = Decimal(factor)
    half_unit = Decimal("0.5").scaleb(factor.as_tuple().exponent)
    min_e = Decimal(n * n) / (2 * (factor + half_unit))
    max_e = Decimal(n * n) / (2 * (factor - half_unit))
    residue = n // 2 % 4
    first = 4 * int(((min_e - residue) / 4).to_integral_value(rounding=ROUND_CEILING)) + residue
    return first if first <= max_e < first + 4 else None


def brest_versions():
    from pypdf import PdfReader

    with tarfile.open(HERE / "arxiv_2011.00068v1_src.tar") as package:
        table = package.extractfile("tb_best.tex").read().decode("utf-8")
    preprint_rows = re.findall(r"(?m)^(\d+)\s*&\s*(\d\.\d+)\s*&\s*([0-9A-F ]+)\s*\\", table)
    assert [int(row[0]) for row in preprint_rows] == list(range(301, 402, 2))

    journal = PdfReader(HERE / "brest_boskovic_mendel_2022.pdf")
    table = journal.pages[4].extract_text(extraction_mode="layout")
    journal_rows = re.findall(
        r"(?m)^\s*(\d+)\s+(\d\.\d{4})\s*†?\s+([0-9A-F]+)\s+\d+\s*$", table)
    assert [int(row[0]) for row in journal_rows] == list(range(201, 304, 2))

    for source, rows in (("arXiv:2011.00068v1 Table I", preprint_rows),
                         ("MENDEL 2022 Table 1", journal_rows)):
        discrepancies = []
        for length, factor, hex_seq in rows:
            n = int(length)
            seq = previous["decode"](n, hex_seq)
            decoded = energy(seq)
            printed = unique_printed_energy(n, factor)
            register(n, decoded, source, seq)
            if printed != decoded:
                discrepancies.append((n, decoded, printed))
                if printed is not None:
                    register(n, printed, source + " (printed F; hex disagrees)")
        print(f"{source}: {len(rows)} sequences rescored; discrepancies {discrepancies}")


def check_erk_calibration():
    from pypdf import PdfReader
    from pypdf.generic import ContentStream

    reader = PdfReader(MID / "erk2025.pdf")
    chart = reader.pages[3]["/Resources"]["/XObject"]["/Im2"].get_object()
    commands = ContentStream(chart, reader).operations
    heights = [float(commands[i + 3][0][1]) for i, (args, op) in enumerate(commands)
               if op == b"RG" and list(args) == [1, 0, 0]]
    assert len(heights) == 51
    anchors = {n: n*n/(2*bounds[n]["ERK 2025 Table 3"])
               for n in (405, 422, 433, 441, 450)}
    max_residual = 0
    for a, b in combinations(anchors, 2):
        p, q = heights[a - 400], heights[b - 400]
        for n, y in enumerate(heights, 400):
            interpolated = anchors[a] + (anchors[b] - anchors[a]) * (y - p) / (q - p)
            estimated = n*n/(2*interpolated)
            exact = bounds[n]["ERK 2025 Figure 2"]
            assert round(estimated) == exact, (a, b, n, estimated, exact)
            max_residual = max(max_residual, abs(estimated - exact))
    print(f"ERK 2025: all 10 anchor pairs recover the same 51 integer energies "
          f"(largest residual {max_residual:.6f})")


def published():
    with tarfile.open(MID / "arxiv_2206.12070_src.tar") as package:
        wrapper = package.extractfile("bare_jrnl.tex").read().decode("utf-8-sig")
    assert re.sub(r"\s+", "", wrapper) == re.sub(
        r"\s+", "", (MID / "bare_jrnl.tex").read_text(encoding="utf-8-sig"))
    for name in ("paper_2022", "git_labs", "more_short_sources", "erk_2025",
                 "published_campaign_tables"):
        worker[name]()
    for n, rows in worker["BOUNDS"].items():
        for e, source in rows:
            # The v2 parser rounds the 281 misprint to the witness energy.
            # The witness itself provides exact evidence at that length.
            if n == 281 and source == "arXiv:2011.00068 Table 2 printed merit factor":
                continue
            register(n, e, source)
    for n, rows in worker["SEEDS"].items():
        for seq, e in rows.items():
            if FIRST <= n <= LAST:
                add_seed(n, e, seq)
    check_erk_calibration()

    previous["knauer"](register)
    table = previous["ArchiveTable"]()
    table.feed((MID / "git_labs/results-2016/2004-Knauer-original.html")
               .read_text(encoding="utf-8"))
    for cells in table.rows:
        if len(cells) < 4 or not re.fullmatch(r"\d+\*?", cells[0]) or not cells[1].isdigit():
            continue
        n, e = int(cells[0].rstrip("*")), int(cells[1])
        if FIRST <= n <= LAST:
            runs = map(int, cells[3].split(",", 1)[0].split())
            seq = "".join(str(i % 2) * k for i, k in enumerate(runs))
            register(n, e, "Knauer 2004 HTML", seq)

    papers = [
        ("arXiv:2003.07057 PSL tables", (MID / "arxiv_2003.07057.tex").read_text(
            encoding="utf-8-sig"),
         r"(?m)^\s*(\d+)\s*&\s*\d+\s*&\s*\d+\s*&\s*([a-f\d ]+)\s*&\s*-\d+\.\d+\s*&"),
        ("arXiv:2104.10477 PSL tables", previous["extract_tex"]("2104.10477"),
         r"(?m)^\s*(\d+)\s*&\s*([a-f\d ]{12,})\s*&\s*\d+(?:\$|\s)"),
        ("arXiv:2106.03377 Table II", previous["extract_tex"]("2106.03377"),
         r"(?m)^\s*(\d+)\s*&\s*([a-f\d\s]{12,}?)\s*&\s*\d+\.\d+"),
    ]
    for source, tex, pattern in papers:
        count = 0
        for length, hex_seq in re.findall(pattern, tex):
            n = int(length)
            if FIRST <= n <= LAST:
                seq = previous["decode"](n, hex_seq)
                register(n, energy(seq), source, seq)
                count += 1
        assert count > 0, source
        print(f"{source}: {count} sequences rescored in {FIRST}..{LAST}")
    brest_versions()


def existing_seeds():
    best_v10 = {}
    for path in (
        ROOT / "results/midlength_records.tsv",
        AUDIT / "character_final.tsv",
        AUDIT / "unified_seeds.tsv",
        AUDIT / "enriched_seeds.tsv",
        MID / "candidates.tsv",
        MID / "candidates_followup.tsv",
        ROOT / "data/seeds_2026.tsv",
    ):
        for fields in previous["rows"](path):
            n, e = map(int, fields[:2])
            if not FIRST <= n <= LAST:
                continue
            seq = next(s for s in reversed(fields[2:]) if len(s) == n and set(s) <= {"0", "1"})
            add_seed(n, e, seq)
            if path.name == "midlength_records.tsv":
                best_v10[n] = min(e, best_v10.get(n, e))
    assert len(best_v10) == 16
    return best_v10


def write_tsv(name, header, rows):
    body = "".join("\t".join(map(str, row)) + "\n" for row in rows)
    (HERE / name).write_text(f"#{header}\n{body}", encoding="utf-8", newline="\n")


def check_character_sweep(base):
    path = HERE / "character_mid.tsv"
    if not path.exists():
        return
    witnesses = defaultdict(dict)
    for length, value, family, seq in previous["rows"](path):
        n, e = int(length), int(value)
        assert n in base and family not in witnesses[n] and len(seq) == n and energy(seq) == e
        witnesses[n][family] = e
    assert set(witnesses) == set(base) and all(len(rows) == 5 for rows in witnesses.values())
    smallest_gap, n = min((min(rows.values()) - base[n][0], n) for n, rows in witnesses.items())
    assert smallest_gap >= 0, (n, smallest_gap)
    print(f"Character sweep: {sum(map(len, witnesses.values()))} witnesses verified; "
          f"minimum energy gap to literature is +{smallest_gap} at L={n}")


def main():
    import sys

    published()
    v10 = existing_seeds()
    thresholds = {}
    for line in (MID / "thresholds.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            n, e, _, source = line.split("\t")
            thresholds[int(n)] = int(e), source
    # The older comparison column often has too few digits to establish E.
    base = {}
    dimitrov_tables = ((243, "IV"), (278, "V"), (312, "VI"), (345, "VII"),
                       (380, "VIII"), (414, "IX"), (441, "X"), (464, "XI"))
    for n in range(200, 450):
        table_e, table_source = thresholds[n]
        evidence = bounds[n]
        if table_source != "arXiv:2206.12070 old column":
            assert evidence.get(table_source) == table_e, (n, table_e, table_source)
        e = min(evidence.values())
        if e < table_e:
            print(f"Tightened L={n}: {table_e} -> {e}: "
                  f"{[source for source, value in evidence.items() if value == e]}")
        witnesses = sorted(source for source, value in evidence.items() if value == e)
        if not any(source != "arXiv:2206.12070 old column" for source in witnesses):
            print(f"Excluded L={n}: strongest printed prior factor has ambiguous precision")
            continue
        if "arXiv:2206.12070 new column" in witnesses:
            index = witnesses.index("arXiv:2206.12070 new column")
            number = next(label for maximum, label in dimitrov_tables if n <= maximum)
            witnesses[index] = f"arXiv:2206.12070 Table {number}"
            if n in range(260, 269):
                witnesses[index] += " (printed F; hex disagrees)"
        if "2018-labs-skew.txt" in witnesses and "git_labs/2018-labs-skew.txt" in witnesses:
            witnesses.remove("2018-labs-skew.txt")
        if "arXiv:2011.00068 Table 2 printed merit factor" in witnesses:
            witnesses[witnesses.index("arXiv:2011.00068 Table 2 printed merit factor")] += " (hex disagrees)"
        if "ERK 2025 Figure 2" in witnesses and "ERK 2025 Table 3" not in witnesses:
            witnesses[witnesses.index("ERK 2025 Figure 2")] += " (vector-recovered E)"
        base[n] = e, "; ".join(witnesses).replace("arXiv:2011.00068 Table 2", "arXiv:2011.00068v2 Table 1")

    write_tsv("audited_mid_200_449.tsv", " L\tbest_E\tbest_F\tsource",
              ((n, e, f"{n*n/(2*e):.12f}", source) for n, (e, source) in base.items()))
    write_tsv("prior_v10.tsv", " L\tE", sorted(v10.items()))
    write_tsv("evidence.tsv", " L\tE\tsource", (
        (n, e, source.replace("arXiv:2011.00068 Table 2", "arXiv:2011.00068v2 Table 1"))
        for n, evidence in sorted(bounds.items()) if 200 <= n <= 449
        for source, e in sorted(evidence.items(), key=lambda row: (row[1], row[0]))))
    for name in sys.argv[1:]:
        for n, e, _, seq in previous["rows"](Path(name)):
            add_seed(int(n), int(e), seq)
    seed_filename = "resume_seeds.tsv" if len(sys.argv) > 1 else "seeds.tsv"
    write_tsv(seed_filename, " L\tE\tseq01", (
        (n, e, s) for n, entries in sorted(seeds.items())
        for s, e in sorted(entries.items(), key=lambda row: (row[1], row[0]))))
    print(f"Audited {len(base)}/250 targets, with seeds at {len(seeds)}/261 lengths")
    print("Winning provenance:", Counter(source for _, source in base.values()))
    check_character_sweep(base)


if __name__ == "__main__":
    main()
