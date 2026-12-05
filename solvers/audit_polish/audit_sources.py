from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from html.parser import HTMLParser
import re
import runpy
import tarfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MID = ROOT / "solvers/midlength"
SHORT = {204, 218, 232, 242, 248, 256, 270, 272, 274, 278, 280, 282, 286, 288, 361, 449}
WAVE1_FILES = ["gpu_mts_records", "relaxed_cont_records", "saw_thompson_records", "legendre_escape_records"]


def energy(bits):
    length = len(bits)
    binary = int(bits, 2)
    mask = (1 << length) - 1
    shifts = (length - k - 2 * ((binary ^ (binary >> k)) & (mask >> k)).bit_count()
              for k in range(1, length))
    return sum(c*c for c in shifts)


def decode(length, hex_bits):
    bits = format(int("".join(hex_bits.split()), 16), f"0{length}b")
    assert len(bits) == length, (length, hex_bits)
    return bits


def rows(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line and not line.startswith("#"):
            yield line.split()


def seq_file(path):
    for fields in rows(path):
        length, claimed = map(int, fields[:2])
        bits = next(s for s in fields[2:] if len(s) == length and not set(s) - {"0", "1"})
        actual = energy(bits)
        assert claimed == actual, (path, length, claimed, actual)
        yield length, actual, bits


def best(paths):
    result = {}
    for path in paths:
        for n, e, s in seq_file(path):
            if n not in result or e < result[n][0]:
                result[n] = e, s
    return result


def bound_from_print(length, value):
    factor = Decimal(value)
    # Lowest parity-admissible energy consistent with the printed rounding.
    high_factor = factor + Decimal("0.5").scaleb(factor.as_tuple().exponent)
    lower_e = Decimal(length * length) / (2 * high_factor)
    minimum = int(lower_e // 4) * 4 + (length // 2) % 4
    return minimum if minimum >= lower_e else minimum + 4


class ArchiveTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.row = None
        self.cell = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag == "td":
            self.cell = []

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if tag == "td" and self.row is not None and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def knauer(add):
    base = MID / "git_labs"
    original = (base / "results-2016/2004-Knauer-original.txt").read_text(encoding="utf-8", errors="replace")
    archive = ArchiveTable()
    archive.feed((base / "results-2016/2004-Knauer-original.html").read_text(encoding="utf-8"))
    originals = {}
    for n, e, runs in re.findall(r"(?m)^(\d+)\*?\t(\d+)\t[\d.]+\t([\d ]+)", original):
        length, claimed = int(n), int(e)
        bits = "".join(str(i % 2) * int(count) for i, count in enumerate(runs.split()))
        if len(bits) == length:
            actual = energy(bits)
            if actual != claimed:
                print("Knauer run-length discrepancy", length, claimed, actual)
                add(length, actual, "Knauer 2004 decoded")
        originals[length] = claimed
        add(length, claimed, "Knauer 2004")
    html = {}
    for row in archive.rows:
        if len(row) < 3 or not re.fullmatch(r"\d+\*?", row[0]) or not row[1].isdigit():
            continue
        n, e = int(row[0].rstrip("*")), int(row[1])
        html[n] = e
        add(n, e, "Knauer 2004 HTML")
        if n in SHORT:
            runs = row[3].split(",", 1)[0].split()
            bits = "".join(str(i % 2) * int(count) for i, count in enumerate(runs))
            assert len(bits) == n, (n, len(bits))
            add(n, energy(bits), "Knauer 2004 HTML decoded")
    print("Knauer TXT/HTML counts, bounds and targeted differences", len(originals), len(html),
          min(originals), max(originals), min(html), max(html),
          [(n, originals.get(n), html.get(n)) for n in sorted(SHORT) if originals.get(n) != html.get(n)])
    for folder, file in [("results-2016", "2016-labs-skew.txt"), ("results-2018", "2018-labs-skew.txt")]:
        lengths = []
        for n, _, e, s in list(rows((base / folder) / file))[1:]:
            length, claimed = int(n), int(e)
            assert energy(s) == claimed and len(s) == length and length % 2, (file, length)
            lengths.append(length)
            add(length, claimed, file)
        print(file, len(lengths), min(lengths), max(lengths))
    for name, path, array in [
        ("lMAts/lRRts", "lMAts-lRRts/src/LABS.c", "labsOpts"),
        ("lssMAts/lssRRts", "lssMAts-lssRRts/src/LABS.c", "labsOpts"),
        ("lssOrel", "lssOrel/src/main.cpp", "bestT"),
    ]:
        source = (base / "solvers" / path).read_text(encoding="utf-8")
        block = re.search(fr"{array}\[[^\]]+\]\s*=\s*\{{([^}}]+)\}}", source)[1]
        values = list(map(int, re.findall(r"\d+", block)))
        assert len(values) == 305
        print(name, "embedded target values", [(n, values[n]) for n in sorted(SHORT) if n < len(values) and values[n]])
        for n, e in enumerate(values):
            if n > 2 and e:
                add(n, e, f"git_labs {name} embedded target")


def dimitrov_2022(add):
    text = (MID / "bare_jrnl.tex").read_text(encoding="utf-8")
    text = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    pattern = r"\$(\d+)\$\s*&[^&]*&\s*([0-9a-fA-F\s]+?)\s*&\s*([\d.]+|-)\s*&\s*([\d.]+)\s*\\\\"
    mismatches = []
    matches = re.findall(pattern, text)
    assert len(matches) == 336
    for n, hex_bits, old, new in matches:
        length = int(n)
        factor = Decimal(new)
        accepted = round(Decimal(length * length) / (2 * factor))
        assert accepted % 4 == (length // 2) % 4
        assert abs(Decimal(length * length) / (2 * accepted) - factor) < Decimal("1e-10")
        decoded = energy(decode(length, hex_bits))
        add(length, accepted, "Dimitrov 2022 reported")
        add(length, decoded, "Dimitrov 2022 decoded")
        if old != "-":
            add(length, bound_from_print(length, old), "Dimitrov 2022 prior column")
        if accepted != decoded:
            mismatches.append((length, accepted, decoded))
    print("Dimitrov 2022 decoding discrepancies", mismatches)


def extract_tex(code):
    with tarfile.open(HERE / f"arxiv_{code}_src.tar") as package:
        return package.extractfile("bare_jrnl.tex").read().decode("utf-8-sig")


def other_papers(add):
    sources = [
        ("Dimitrov et al. 2020 PSL", (MID / "arxiv_2003.07057.tex").read_text(encoding="utf-8-sig"),
         r"(?m)^(\d+)\s*&\s*\d+\s*&\s*\d+\s*&\s*([a-f\d ]+)\s*&\s*-\d+\.\d+\s*&"),
        ("Dimitrov et al. 2021 PSL", extract_tex("2104.10477"),
         r"(?m)^(\d+)\s*&\s*([a-f\d ]{12,})\s*&\s*\d+(?:\$|\s)"),
        ("Dimitrov skew Table II", extract_tex("2106.03377"),
         r"(449)\s*&\s*([a-f\d\s]+)\s*&\s*6\.5319"),
    ]
    for name, text, pattern in sources:
        parsed = [(int(n), s) for n, s in re.findall(pattern, text) if int(n) in SHORT]
        print(name, "short target rows", len(parsed))
        for n, s in parsed:
            add(n, energy(decode(n, s)), name)

    # Read the campaign's stored primary TeX and PDF via Worker 5's parsers.
    # These helpers do not modify the workspace unless their main() is called.
    original = runpy.run_path(str(MID / "prepare.py"))
    original["more_short_sources"]()
    original["erk_2025"]()
    original["published_campaign_tables"]()
    for n, bounds in original["BOUNDS"].items():
        for e, source in bounds:
            add(n, e, source)


def main():
    evidence = defaultdict(dict)

    def add(n, e, source):
        evidence[n][source] = min(evidence[n].get(source, e), e)

    knauer(add)
    dimitrov_2022(add)
    other_papers(add)
    public_sources = [
        "all_best_this_work", "legendre_baseline", "new_records",
        "published_arXiv2409.07222_verified", "published_arXiv2607.09688_verified",
    ]
    for source in public_sources:
        parsed = list(seq_file(HERE / f"public_{source}.tsv"))
        print("mdayan8", source, len(parsed), min(n for n, _, _ in parsed), max(n for n, _, _ in parsed))
        for n, e, _ in parsed:
            add(n, e, f"mdayan8/{source}")
    base = {int(x[0]): int(x[1]) for x in rows(ROOT / "data/sota_baseline_2026.tsv") if x[1].isdigit()}
    for length in range(450, 636):
        assert length in base
    short = best([ROOT / "results/midlength_records.tsv"])
    assert set(short) == SHORT
    wave1 = best([ROOT / f"results/{source}.tsv" for source in WAVE1_FILES])
    wave2 = best([ROOT / "results/wave2_cpu_records.tsv"])
    character = defaultdict(dict)
    for n, e, fam, modulus, fill, mod, rotation, bits in rows(HERE / "character_final.tsv"):
        l, value = int(n), int(e)
        assert len(bits) == l and value == energy(bits)
        character[l][fam] = value
    families = ["Legendre", "modified-Legendre", "JKS-Jacobi", "modified-Jacobi", "Legendre-endpoint"]
    assert set(character) == SHORT | set(range(450, 636))
    output = HERE / "audit_comparison.tsv"
    with output.open("w", newline="\n", encoding="utf-8") as out:
        out.write("# L\tlocal_baseline_E\tbest_public_E\tbest_public_source\t"
                  + "\t".join(f + "_E" for f in families)
                  + "\tshort_candidate_E\twave1_E\twave2_E\tbest_verified_reference_E\n")
        for n in sorted(character):
            e, source = min((e, s) for s, e in evidence[n].items()) if evidence[n] else ("-", "-")
            algebras = [character[n][family] for family in families]
            prior = min([*algebras, *evidence[n].values()])
            data = [n, base.get(n, "-"), e, source, *algebras,
                    short.get(n, ("-",))[0], wave1.get(n, ("-",))[0], wave2.get(n, ("-",))[0], prior]
            out.write("\t".join(map(str, data)) + "\n")
            if n in SHORT:
                print("SHORT", n, short[n][0], f"{n*n/(2*short[n][0]):.8f}", prior,
                      sorted(evidence[n].items(), key=lambda x: x[1])[:6])
    tighter_pub = [(n, base[n], min(evidence[n].values())) for n in range(450, 636)
                   if evidence[n] and min(evidence[n].values()) < base[n]]
    print("Public sequence or printed claim better than local baseline", tighter_pub)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
