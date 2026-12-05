"""Check all traced witnesses, then publish one strict v1.1.0 improvement per length."""

from collections import Counter
from fractions import Fraction
from html import escape
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from verify import exact_energy, load_baseline, parse_seq01


def data_rows(path):
    with path.open(encoding="utf-8") as stream:
        for row in stream:
            if row.strip() and not row.startswith("#"):
                yield row.rstrip("\n").split("\t")


def chart(top, gains, best, ref):
    maximum = gains[top[0]]
    bars = []
    for n in top:
        e, _, method = best[n]
        gain = float(gains[n])
        width = 100 * float(gains[n] / maximum)
        bars.append(
            f'<div class="row" title="L={n}, E {ref[n][0]} to {e}, {escape(method)}">'
            f'<b>{n}</b><div class="track"><div class="fill" style="width:{width:.3f}%"></div></div>'
            f'<span>+{gain:.4f}</span></div>')
    return """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LABS v1.1.0 merit-factor gains</title>
<style>
body {margin: 0; color: var(--foreground); font: 16px var(--font-sans, system-ui)}
main {max-width: 760px; margin: auto; padding: 12px 0}
h1 {font-size: 21px; margin: 0 0 6px}
p {color: var(--muted-foreground, var(--foreground)); margin: 0 0 14px}
.row {display: grid; grid-template-columns: 2.8rem 1fr 4.6rem; gap: 12px;
      align-items: center; min-height: 24px; font-variant-numeric: tabular-nums}
.track {background: var(--border); height: 12px}
.fill {background: var(--chart-1, var(--primary)); height: 100%}
.row span {text-align: right}
</style>
<main>
<h1>LABS v1.1.0 · Top 20 merit-factor gains</h1>
<p>Sequence length L and increase in F over the audited literature baseline</p>
""" + "\n".join(bars) + "\n</main>\n</html>\n"


def main(paths):
    ref = load_baseline(str(HERE / "audited_mid_200_449.tsv"))
    prior = {int(n): int(e) for n, e in data_rows(HERE / "prior_v10.tsv")}
    if set(ref) != set(range(200, 450)) or len(prior) != 16:
        raise ValueError("Unexpected reference or v1.0.0 coverage")
    best = {}
    for path in paths:
        for length, value, method, seq in data_rows(Path(path)):
            n, e = int(length), int(value)
            if n not in ref or n != len(seq) or exact_energy(parse_seq01(seq)) != e:
                raise ValueError(f"Invalid sequence at L={n} in {path}")
            if e >= ref[n][0] or (n in prior and e >= prior[n]):
                raise ValueError(f"Non-improving sequence at L={n} in {path}")
            if n not in best or e < best[n][0]:
                best[n] = e, seq, method
    if not best:
        raise ValueError("No improvements found")

    output = ROOT / "results/v11_mid_sweep_records.tsv"
    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("# L\tE\tF\tseq01\n")
        for n, (e, seq, _) in sorted(best.items()):
            stream.write(f"{n}\t{e}\t{n*n/(2*e):.12f}\t{seq}\n")

    gains = {n: Fraction(n*n, 2*e) - Fraction(n*n, 2*ref[n][0])
             for n, (e, _, _) in best.items()}
    top = sorted(best, key=lambda n: (-gains[n], n))[:20]
    (HERE / "top20_gains.html").write_text(chart(top, gains, best, ref),
                                           encoding="utf-8", newline="\n")
    for first, last in ((200, 289), (290, 399), (400, 449), (290, 448)):
        subset = [n for n in best if first <= n <= last]
        print(f"L={first}..{last}: total={len(subset)}, even={sum(n % 2 == 0 for n in subset)}")
    print(f"Total={len(best)}, even={sum(n % 2 == 0 for n in best)}, "
          f"new_lengths={len(best.keys() - prior.keys())}, improved_v10={len(best.keys() & prior.keys())}")
    print("| L | Reference E | New E | New F | Gain in F |")
    print("|---:|---:|---:|---:|---:|")
    for n in top:
        e = best[n][0]
        print(f"| {n} | {ref[n][0]} | {e} | {n*n/(2*e):.6f} | +{float(gains[n]):.6f} |")
    print("v1.0.0 advances:", [(n, prior[n], best[n][0]) for n in sorted(best.keys() & prior.keys())])
    print("Strongest method at each length:", dict(Counter(best[n][2] for n in best)))


if __name__ == "__main__":
    main(sys.argv[1:])
