"""Cross-check source energy bounds and prepare the 4-thread search inputs."""

from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = defaultdict(dict)
BOUNDS = defaultdict(list)


def energy(seq):
    n = len(seq)
    bits = int(seq, 2)
    return sum(
        (n - lag - 2 * ((bits ^ (bits >> lag)) & ((1 << (n - lag)) - 1)).bit_count()) ** 2
        for lag in range(1, n)
    )


def merit(n, e):
    return n * n / (2 * e)


def register(n, e, source, seq=None):
    BOUNDS[n].append((e, source))
    if seq and 110 <= n <= 576:
        assert len(seq) == n and energy(seq) == e, (source, n, e)
        SEEDS[n][seq] = e


def paper_2022():
    path = HERE / "bare_jrnl.tex"
    source = "\n".join(line.split("%", 1)[0] for line in path.read_text(encoding="utf-8").splitlines())
    pattern = r"\$(\d+)\$\s*&[^&]*?&\s*([a-fA-F\d\s]+?)\s*&\s*([\d.]+|-)\s*&\s*([\d.]+)\\\\"
    rows = re.findall(pattern, source)
    seen = set()
    mismatches = []
    for length, hex_seq, old, new in rows:
        n = int(length)
        seen.add(n)
        f = Decimal(new)
        e = round(Decimal(n * n) / (2 * f))
        assert abs(Decimal(n * n) / (2 * e) - f) < Decimal("0.0000000001"), (n, e, new)
        assert e % 4 == (n // 2) % 4, (n, e)
        if old != "-":
            # Round toward the better energy if the historical merit factor is ambiguous.
            old_f = Decimal(old) + Decimal("0.5") * Decimal(10) ** Decimal(old).as_tuple().exponent
            old_q = Decimal(n * n) / (2 * old_f)
            old_e = int(old_q // 4) * 4 + (n // 2) % 4
            if old_e < old_q:
                old_e += 4
            register(n, old_e, "arXiv:2206.12070 old column")
        hex_seq = "".join(hex_seq.split())
        bits = format(int(hex_seq, 16), f"0{n}b")
        if len(bits) != n or energy(bits) != e:
            mismatches.append(n)
            bits = None
        register(n, e, "arXiv:2206.12070 new column", bits)
    assert set(range(226, 528)) <= seen
    print(f"arXiv:2206.12070 Tables IV–XV: {len(rows)} rows, {len(seen)} lengths")
    print(f"arXiv:2206.12070 sequence/merit discrepancies, printed bounds retained: {mismatches}")
    return seen, set(mismatches)


def git_labs():
    repo = HERE / "git_labs"
    lengths = set()
    for file in sorted(repo.glob("results-*/*.txt")):
        rows = 0
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
            if "Knauer" in file.name:
                match = re.match(r"^(\d+)\*?\s+(\d+)\s+[\d.]+\s+([\d ]+)", line)
                if not match:
                    continue
                length, value = map(int, match.groups()[:2])
                runs = map(int, match[3].split())
                seq = "".join(str(i % 2) * count for i, count in enumerate(runs))
            else:
                match = re.fullmatch(r"(\d+)\s+[\d.]+\s+(\d+)\s+([01]+)", line)
                if not match:
                    continue
                length, value = map(int, match.groups()[:2])
                seq = match[3]
            register(length, value, "git_labs/" + file.name,
                     seq if len(seq) == length and energy(seq) == value else None)
            lengths.add(length)
            rows += 1
        print(f"git_labs {file.name}: {rows} rows")
    return lengths


def published_campaign_tables():
    for version, expected in (("2409.07222", 78), ("2607.09688", 35)):
        path = HERE / f"arxiv_{version}_records.tex"
        count = 0
        tex = path.read_text(encoding="utf-8-sig").replace("\\\nallowbreak", r"\allowbreak")
        for line in tex.splitlines():
            fields = line.split("&")
            if len(fields) != 4 or not re.fullmatch(r"\$?\d+\$?", fields[0].strip()):
                continue
            n = int(fields[0].strip().strip("$"))
            factors = re.findall(r"\d\.\d+", fields[2])
            assert len(factors) == 1, (version, n, fields[2])
            value = float(factors[0])
            raw_hex = fields[3].split(r"\\")[0].replace(r"\allowbreak", "")
            hex_seq = re.sub(r"\s", "", raw_hex)
            assert re.fullmatch(r"[0-9a-fA-F]+", hex_seq), (version, n, hex_seq[:50])
            seq = format(int(hex_seq, 16), f"0{n}b")
            e = energy(seq)
            assert len(seq) == n and abs(merit(n, e) - value) < 0.000101, (version, n, e, value)
            register(n, e, "arXiv:" + version + " direct source table", seq)
            count += 1
        assert count == expected, (version, count)
        print(f"arXiv:{version} direct TeX: {count} sequence energies verified")


def more_short_sources():
    path = HERE / "tb_best201-303--PSL.tex"
    pattern = r"(?m)^\s*(\d+)\s*&\s*([\d.]+)[^&]*&\s*([0-9A-F]+)\s*&"
    rows = re.findall(pattern, path.read_text(encoding="utf-8"))
    assert len(rows) == 52
    for length, value, hex_seq in rows:
        n = int(length)
        seq = format(int(hex_seq, 16), f"0{n}b")
        e = energy(seq)
        register(n, e, "arXiv:2011.00068 Table 2", seq)
        if abs(merit(n, e) - float(value)) >= 0.000101:
            assert n in {281, 283}, (n, e, value)
            quoted_e = n * n / (2 * float(value))
            residue = (n // 2) % 4
            bound = 4 * round((quoted_e - residue) / 4) + residue
            register(n, bound, "arXiv:2011.00068 Table 2 printed merit factor")
    path = HERE / "arxiv_2210.15962.tex"
    pattern = r"(?m)^\s*(\d+)\s*&\s*(\d+)\s*&[^&]*&[^&]*&\s*\\texttt\{0x([0-9a-fA-F]+)\}"
    rows = re.findall(pattern, path.read_text(encoding="utf-8-sig"))
    assert len(rows) == 17
    for length, value, hex_half in rows:
        n, e = int(length), int(value)
        half = format(int(hex_half, 16), f"0{n // 2 + 1}b")
        seq = half + "".join(str(int(bit) ^ (offset % 2))
                             for offset, bit in enumerate(half[-2::-1], 1))
        register(n, e, "arXiv:2210.15962 Table 1", seq)
    print("Additional short sources: 52 energies from arXiv:2011.00068 and 17 from arXiv:2210.15962")


def erk_2025():
    from pypdf import PdfReader
    from pypdf.generic import ContentStream

    reader = PdfReader(HERE / "erk2025.pdf")
    page = reader.pages[3]
    text = page.extract_text(extraction_mode="layout")
    pattern = r"(?m)^\s*(\d{3})\s+(\d\.\d{4})\s+\d\.\d{4}\s+([0-9a-f]+)\n\s+([0-9a-f]+)\s*$"
    anchors = {}
    for length, value, first, second in re.findall(pattern, text):
        n = int(length)
        seq = format(int(first + second, 16), f"0{n}b")
        e = energy(seq)
        assert abs(merit(n, e) - float(value)) < 0.000101
        register(n, e, "ERK 2025 Table 3", seq)
        anchors[n] = e
    assert anchors.keys() == {405, 422, 433, 441, 450}
    # The vector figure encodes the old and new values as the endpoints of
    # 51 dashed vertical red strokes, ordered by L. Their upper endpoints
    # resolve to unique integer energies even with paper's rounded F values.
    chart = page["/Resources"]["/XObject"]["/Im2"].get_object()
    operations = ContentStream(chart, reader).operations
    upper = []
    for i, (args, op) in enumerate(operations):
        if op != b"RG" or list(args) != [1, 0, 0]:
            continue
        (x0, y0), move = operations[i + 2]
        (x1, y1), line = operations[i + 3]
        assert move == b"m" and line == b"l" and x0 == x1 and y0 <= y1
        upper.append((float(x1), float(y1)))
    assert len(upper) == 51
    x0, y0 = upper[5]
    x1, y1 = upper[33]
    f0, f1 = (merit(n, anchors[n]) for n in (405, 433))
    for n, (x, y) in enumerate(upper, 400):
        assert abs((x - x0) / (x1 - x0) * 28 - (n - 405)) < 0.00001
        estimate = (n * n) / (2 * (f0 + (f1 - f0) * (y - y0) / (y1 - y0)))
        e = round(estimate)
        assert abs(estimate - e) < 0.2 and e % 4 == (n // 2) % 4, (n, estimate)
        assert n not in anchors or anchors[n] == e, (n, e)
        register(n, e, "ERK 2025 Figure 2")
    print("ERK 2025: 5 exact sequences, all 51 thresholds recovered from Figure 2")


def campaign():
    data = ROOT / "data"
    base = {}
    for line in (data / "sota_baseline_2026.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        length, value, factor, source = line.split("\t")
        n = int(length)
        if value.isdigit():
            base[n] = int(value)
            register(n, int(value), source)
    files = ["seeds_2026.tsv", "_dl_published_arXiv2409.07222_verified.tsv",
             "_dl_published_arXiv2607.09688_verified.tsv", "_dl_new_records.tsv",
             "_dl_all_best_this_work.tsv"]
    for name in files:
        sizes = Counter()
        for line in (data / name).read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                continue
            parts = line.split()
            n, e = map(int, parts[:2])
            if not 450 <= n <= 576:
                continue
            seq = next(token for token in parts[2:] if len(token) == n and set(token) <= {"0", "1"})
            register(n, e, name, seq)
            sizes[n] += 1
        print(f"{name}: {sum(sizes.values())} exact sequences in L=450..576")
    return base


def rank(n, best):
    factor = merit(n, best[n])
    neighbors = [merit(n + d, best[n + d]) for d in (-2, -1, 1, 2) if n + d in best]
    return sum(neighbors) / len(neighbors) - factor


def table(path, rows):
    (HERE / path).write_text("\n".join("\t".join(map(str, row)) for row in rows) + "\n",
                             encoding="ascii")


def main():
    paper, mismatches = paper_2022()
    archive = git_labs()
    published_campaign_tables()
    more_short_sources()
    erk_2025()
    base = campaign()
    best = {n: min(rows)[0] for n, rows in BOUNDS.items()}
    print("Campaign thresholds tightened by cross-check:",
          [(n, base[n], best[n]) for n in range(450, 528) if best[n] < base[n]])
    ranking = sorted(range(450, 528), key=lambda n: (-rank(n, best), n))
    lower = [n for n in range(121, 450) if n in best]
    lower.sort(key=lambda n: (-rank(n, best), n))
    # The latest archive and 2022 paper were both checked for all lengths;
    # a length can be absent from one source's results tables.
    table("dip_audit.tsv", [("# L", "strict_E", "F", "mean_neighbor_F_minus_F",
                             "git_labs_has_row", "arxiv_2206_has_row", "arxiv_2206_discrepancy")]
          + [(n, best[n], f"{merit(n, best[n]):.9f}", f"{rank(n, best):.9f}",
              int(n in archive), int(n in paper), int(n in mismatches))
             for n in ranking + lower])
    lower_targets = [n for n in lower if n >= 200 and n in SEEDS][:12]
    lengths = list(dict.fromkeys(ranking[:20] + [527, 451, 455, 450, 463] + lower_targets))
    table("targets_audited.tsv", [("# L", "strict_baseline_E")] + [(n, best[n]) for n in lengths])
    table("thresholds.tsv", [("# L", "strict_baseline_E", "F", "strongest_source")] +
          [(n, best[n], f"{merit(n, best[n]):.9f}", min(BOUNDS[n])[1])
           for n in range(121, 528) if n in best])
    table("search_seeds.tsv", [("# L", "E", "seq01")] +
          [(n, e, seq) for n, rows in sorted(SEEDS.items()) for seq, e in sorted(rows.items())])
    print("Primary top 20:", ranking[:20])
    print("Short-range target candidates:", [(n, round(rank(n, best), 4)) for n in lower_targets])
    print("Available baselines in 121..449:", sum(n in best for n in range(121, 450)), "of 329")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
