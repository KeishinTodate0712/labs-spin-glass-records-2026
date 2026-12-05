"""Publish every distinct campaign candidate below the independently audited threshold."""

from collections import Counter
from pathlib import Path
import os
import sys

from prepare import HERE, ROOT, energy, merit


def main(paths):
    thresholds = {}
    for line in (HERE / "thresholds.tsv").read_text(encoding="ascii").splitlines():
        if line.startswith("#"):
            continue
        n, e, _, _ = line.split("\t")
        thresholds[int(n)] = int(e)
    records = {}
    rejected = Counter()
    for path in paths:
        with Path(path).open(encoding="ascii") as stream:
            for line in stream:
                if line.startswith("#"):
                    continue
                length, value, _, _, method, seq = line.rstrip().split("\t")
                n, e = int(length), int(value)
                if e >= thresholds[n]:
                    rejected[n] += 1
                    continue
                key = n, e, seq
                if key in records:
                    continue
                if len(seq) != n or set(seq) - {"0", "1"} or energy(seq) != e:
                    raise ValueError(f"Invalid improving candidate in {path}: L={n}, E={e}")
                records[key] = method
    stage = HERE / "midlength_records_staged.tsv"
    best = {}
    with stage.open("w", encoding="ascii") as stream:
        stream.write("# L\tE\tF\tstrict_baseline_E\tmethod\tseq01\n")
        for n, e, seq in sorted(records):
            stream.write(f"{n}\t{e}\t{merit(n, e):.9f}\t{thresholds[n]}\t{records[n, e, seq]}\t{seq}\n")
            best.setdefault(n, e)
    os.replace(stage, ROOT / "results/midlength_records.tsv")
    for n, e in best.items():
        print(f"L={n} E={e} previous={thresholds[n]} F={merit(n, e):.9f}")
    print(f"Published {len(records)} rows across {len(best)} lengths")
    print(f"Rejected against stronger independent baseline: {dict(rejected)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: publish.py CANDIDATES.tsv [MORE_CANDIDATES.tsv ...]")
    main(sys.argv[1:])
