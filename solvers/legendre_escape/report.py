"""Verify the result file and summarize the best independently checked row per length."""
from pathlib import Path
import subprocess
import sys

work = Path(__file__).resolve().parent
root = work.parents[1]
records = root / "results/legendre_escape_records.tsv"
baseline = root / "data/sota_baseline_2026.tsv"
rows = [line.split("\t") for line in records.read_text().splitlines() if not line.startswith("#")]
base = {int(row[0]): int(row[1]) for row in
        (line.split("\t") for line in baseline.read_text(encoding="utf-8").splitlines() if not line.startswith("#"))
        if row[1].isdigit()}
best = {}
for row in rows:
    n, energy = map(int, row[:2])
    if energy >= base[n]:
        raise ValueError(f"Non-improvement for L={n}: {energy} vs {base[n]}")
    if n not in best or energy < int(best[n][1]):
        best[n] = row
checked = subprocess.run([sys.executable, "src/verify.py", "--check", "results/legendre_escape_records.tsv"],
                         cwd=root, capture_output=True, text=True, check=True)
summary = checked.stdout.splitlines()[-1]
if f"errors=0, STRICT_WORLD_RECORDS={len(best)}" not in summary:
    raise ValueError(summary)
(work / "verified.log").write_text(checked.stdout, encoding="utf-8")
targets = set(range(537, 567)) | set(range(587, 631))
out = [
    "# Legendre escape results", "",
    f"The repository integer verifier confirmed {len(rows)} distinct symmetry classes below the supplied baseline at {len(best)} of the 74 target lengths.",
    "", "## Best verified sequence at each improved length", "",
    "The energy reduction compares the best sequence saved for each length against the integer threshold in the supplied 2026 baseline.",
    "", "| Length | Baseline energy | Best energy | Energy reduction | Merit factor | First method to find this sequence |",
    "|---:|---:|---:|---:|---:|---|",
]
for n, row in sorted(best.items()):
    e = int(row[1])
    out.append(f"| {n} | {base[n]} | {e} | {base[n]-e} | {n*n/(2*e):.8f} | `{row[3]}` |")
out += ["", "Lengths with no verified improvement in this run include " +
        ", ".join(map(str, sorted(targets-set(best)))) + ".", "",
        "## Reproducing the run", "",
        "From the project root, build with `cmd /c solvers\\legendre_escape\\build.cmd`. "
        "Use the resulting executable from the project root with the following arguments in order. "
        "Each algebraic pass saves the seed pool for the next pass. Physics and splice passes append symmetry-distinct improvements. "
        "The OpenMP limit is four threads. All search energy arithmetic uses integers.",
        "", "```text", "test", "algebra", "expanded", "phase", "physics 1", "interleave", "splice 5",
        "physics 2", "blocks 48", "mask", "physics 3", "gap", "interval", "```", "",
        "The Legendre sweep includes every prime in the specified interval and both zero signs. "
        "The exhaustive six-bit suffix includes all shorter suffixes. Reversal maps each modified Legendre prefix to a suffix with a possible global sign and zero-sign change. "
        "The sweep uses exact energy lower bounds to skip suffixes that cannot improve a retained seed or beat the baseline. "
        "Rotation updates evaluate the algebraic families directly. The phase variants multiply Legendre symbols by a period-four binary mask and can assign distinct signs to the zero positions. "
        "The reservoir retains ten sequences per length after removing global-sign, reversal and alternating-sign equivalents.",
        "", "For all 64 physics target lengths, the replica temperatures span 15 to 250. "
        "Search also uses randomized tabu tenure, best-improvement single and pair flips, and segment crossover with a different prime-period donor. "
        "Supplementary searches include exact 16-site neighborhoods, one-bit insertion/deletion and block duplication/deletion using nearby algebraic or supplied seeds, and signed interval reversals of the four leading candidates per length.",
        "", "The per-length winners are relative to the supplied baseline. Verification establishes each sequence's energy. "
        "This run did not audit independent record catalogs.", "", "```text", summary, "```", ""]
(work / "report.md").write_text("\n".join(out), encoding="utf-8")
print(summary)
print("Largest E decrease:", max((base[n]-int(row[1]), n) for n,row in best.items()))
print("Largest F:", max((n*n/(2*int(row[1])), n) for n,row in best.items()))
