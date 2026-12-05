from pathlib import Path

import argparse

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCES = [
    "data/seeds_2026.tsv",
    "results/gpu_mts_records.tsv",
    "results/relaxed_cont_records.tsv",
    "results/saw_thompson_records.tsv",
    "results/legendre_escape_records.tsv",
]


def main():
    parser = argparse.ArgumentParser(description="Merge campaign seeds by exact bit string")
    parser.add_argument("--characters", type=Path, help="Add witnesses from a character sweep TSV")
    args = parser.parse_args()
    seeds = {}
    for source in SOURCES:
        count = 0
        for line in (ROOT / source).read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            length, energy, *_ = fields = line.split()
            length, energy = int(length), int(energy)
            bits = fields[-1]
            if len(bits) != length or set(bits) - {"0", "1"}:
                raise ValueError(f"Invalid seed in {source} at L={length}")
            previous_energy, sources = seeds.setdefault((length, bits), (energy, []))
            if energy != previous_energy:
                raise ValueError(f"Conflicting energies in {source} at L={length}")
            sources.append(Path(source).stem)
            count += 1
        print(f"{source}: {count} input rows")
    seeds = dict(sorted(seeds.items(), key=lambda item: (item[0][0], item[1][0], item[0][1])))
    output_name = "unified_seeds.tsv"
    if args.characters:
        output_name = "enriched_seeds.tsv"
        for line in args.characters.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            length, energy, *origin, bits = line.split()
            length, energy = int(length), int(energy)
            if 525 <= length <= 635:
                previous_energy, sources = seeds.setdefault((length, bits), (energy, []))
                if energy != previous_energy:
                    raise ValueError(f"Conflicting character energy at L={length}")
                sources.append("/".join(origin))
    with (HERE / output_name).open("w", encoding="utf-8", newline="\n") as output:
        output.write("# L\tE\tF\tsources\tseq01\n")
        for (length, bits), (energy, sources) in seeds.items():
            output.write(f"{length}\t{energy}\t{length**2/(2*energy):.10f}\t{','.join(sources)}\t{bits}\n")
    print(f"{len(seeds)} exact-distinct seeds across all lengths")


if __name__ == "__main__":
    main()
