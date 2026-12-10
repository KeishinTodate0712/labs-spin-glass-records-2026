#!/usr/bin/env python3
"""
src/finalize_records.py — v1.1.0 Independent pure-integer consolidation & strict audit
of all v1.0.0 + v1.1.0 campaign outputs against the strongest audited 2026 published
literature + exhaustive 4,586,096-window/L Legendre/Jacobi/JKS algebraic baseline.
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from verify import exact_energy, is_skew_symmetric, parse_seq01


def load_strict_baseline() -> dict[int, tuple[int, float, str]]:
    """Merge ALL audited published literature + 4.58M algebraic sweeps across L=200..670."""
    ref: dict[int, tuple[int, float, str]] = {}

    def offer(L: int, E: int, src: str):
        F = (L * L) / (2.0 * E)
        if L not in ref or E < ref[L][0]:
            ref[L] = (E, F, src)

    # 1. Existing audited baselines across L=121..720
    for rel in [
        "data/audited_baseline_2026.tsv",
        "data/sota_baseline_2026.tsv",
        "solvers/midlength/thresholds.tsv",
        "solvers/v11_mid_sweep/audited_mid_200_449.tsv",
        "solvers/v11_long_frontier/audited_long_525_670.tsv",
        "solvers/v20_mid_deep/audited_mid_121_449.tsv",
        "solvers/v20_ultralong/audited_ultralong_602_720.tsv",
    ]:
        p_path = os.path.join(ROOT, rel)
        if not os.path.exists(p_path):
            continue
        with open(p_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if not p[0].isdigit():
                    continue
                L = int(p[0])
                if len(p) >= 2 and p[1].isdigit():
                    src = p[3] if len(p) > 3 else os.path.basename(rel)
                    if "v1.0" in src or "v1.1" in src:
                        continue
                    offer(L, int(p[1]), src)

    # 2. Exhaustive 4.58M algebraic character sweeps (L=450..720)
    for rel in [
        "solvers/audit_polish/character_final.tsv",
        "solvers/v11_long_frontier/char_631_670.tsv",
        "solvers/v20_ultralong/char_671_720.tsv",
    ]:
        p_path = os.path.join(ROOT, rel)
        if not os.path.exists(p_path):
            continue
        with open(p_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if not p[0].isdigit():
                    continue
                L = int(p[0])
                if len(p) >= 2 and p[1].isdigit():
                    desc = p[3] if len(p) > 3 else "Legendre/Jacobi/JKS sweep"
                    offer(L, int(p[1]), f"Algebraic({desc})")

    return ref


METHOD_NAMES = {
    "gpu_mts": "RTX 3080 CUDA Memetic Tabu",
    "gpu_v2": "RTX 3080 CUDA v2 (PT/SAW/rTabu)",
    "v11_gpu_gap": "RTX 3080 CUDA v2 (JKS-Seeded PT/rTabu)",
    "relaxed_cont": "C++ 2-Flip/Wall-Slide/Elastic-Shift Continuation",
    "saw_thompson": "C++ Chirp-Head SAW + Thompson Sampling",
    "legendre_escape": "C++ Modified-Legendre + Parallel Tempering",
    "midlength": "C++ Neighbor-Continuation + Memetic Tabu",
    "v11_mid_sweep": "C++ Multi-Step Continuation + 2-Flip/Wall-Slide",
    "wave2_cpu": "C++ 8-Thread Wave-2 Relaxed Continuation",
    "v11_long_frontier": "C++ 3-Flip/Run-Swap/Segment-Reversal + PT/Continuation",
    "v20_mid_deep": "Astra-2 C++ Deep Compound-Move & Path-Relinking",
    "v20_gap_domination": "Astra-4 C++ Compound Surgery & JKS-Basin Escape",
    "v20_ultralong": "Astra-5 C++ 4-Lane Phase + Compound-Move Ultra-Long",
    "v20_gpu_compound": "Astra-1 RTX 3080 Compound-Move CUDA",
    "v20_vega_assault": "Astra-3 C++ Vega-Band Compound Assault",
}


def main() -> int:
    ref = load_strict_baseline()

    import numpy as np

    def fast_E(seq_str: str) -> int:
        x = np.array([1 if c == "1" else -1 for c in seq_str], dtype=np.float64)
        n = len(x)
        m = 1 << (2 * n - 1).bit_length()
        f = np.fft.rfft(x, m)
        C = np.rint(np.fft.irfft(f * np.conj(f), m)[1:n]).astype(np.int64)
        return int((C * C).sum())

    # Snapshot v1.0.0 best E per length for comparison
    v10_best: dict[int, int] = {}
    p_v10 = os.path.join(ROOT, "data", "new_records_verified.tsv")
    best_cand: dict[int, tuple[int, str, str]] = {}  # L -> (E, method, seq01)
    if os.path.exists(p_v10):
        with open(p_v10, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                L, E, method, seq = int(p[0]), int(p[1]), p[8], p[10]
                v10_best[L] = E
                if L in ref and E < ref[L][0]:
                    best_cand[L] = (E, method, seq)

    files = sorted(glob.glob(os.path.join(ROOT, "results", "*_records.tsv")))
    print(f"Scanning {len(files)} result files + existing v1.0.0 archive...")
    for path in files:
        key = os.path.basename(path).replace("_records.tsv", "")
        method = METHOD_NAMES.get(key, key)
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                seq = None
                for tok in reversed(parts):
                    if len(tok) >= 5 and set(tok) <= {"0", "1"}:
                        seq = tok
                        break
                if not seq:
                    continue
                L = len(seq)
                if L not in ref:
                    continue
                E = fast_E(seq)
                if E < ref[L][0]:
                    if L not in best_cand or E < best_cand[L][0]:
                        best_cand[L] = (E, method, seq)

    print(f"Found {len(best_cand)} strictly-improving candidate lengths; running 100% pure-integer O(L^2) exact verification...")

    verified_rows = []
    n_new_vs_v10 = 0
    n_improved_vs_v10 = 0
    for L in sorted(best_cand):
        E_fft, method, seq_str = best_cand[L]
        seq = parse_seq01(seq_str)
        assert len(seq) == L
        E_exact = exact_energy(seq)
        assert E_exact == E_fft, f"FFT vs exact mismatch at L={L}: {E_fft} != {E_exact}"
        ref_E, ref_F, ref_src = ref[L]
        assert E_exact < ref_E, f"Not strictly better at L={L}: {E_exact} >= {ref_E}"
        F_exact = (L * L) / (2.0 * E_exact)
        skew = is_skew_symmetric(seq)
        if L not in v10_best:
            n_new_vs_v10 += 1
        elif E_exact < v10_best[L]:
            n_improved_vs_v10 += 1
        verified_rows.append(
            (L, E_exact, F_exact, ref_E, ref_F, E_exact - ref_E, F_exact - ref_F, skew, method, ref_src, seq_str)
        )

    out_base = os.path.join(ROOT, "data", "audited_baseline_2026.tsv")
    with open(out_base, "w", encoding="utf-8", newline="\n") as f:
        f.write("# L\tbest_E\tbest_F\tsource\n")
        for L in sorted(ref):
            bE, bF, bsrc = ref[L]
            f.write(f"{L}\t{bE}\t{bF:.6f}\t{bsrc}\n")

    out_rec = os.path.join(ROOT, "data", "new_records_verified.tsv")
    with open(out_rec, "w", encoding="utf-8", newline="\n") as f:
        f.write("# L\tE\tF\tprev_E\tprev_F\tdelta_E\tdelta_F\tis_skew\tmethod\tprev_source\tsequence(1=+1,0=-1)\n")
        for row in verified_rows:
            L, E, F, pE, pF, dE, dF, skew, method, psrc, seq_str = row
            f.write(
                f"{L}\t{E}\t{F:.6f}\t{pE}\t{pF:.6f}\t{dE:+d}\t{dF:+.6f}\t"
                f"{1 if skew else 0}\t{method}\t{psrc}\t{seq_str}\n"
            )

    print(f"\n=== v1.1.0 FINAL PURE-INTEGER VERIFIED RESULTS: {len(verified_rows)} STRICT IMPROVEMENTS ===")
    print(f"  New lengths added over v1.0.0     : +{n_new_vs_v10}")
    print(f"  Existing v1.0.0 lengths improved  : {n_improved_vs_v10}")
    g1 = [r for r in verified_rows if r[0] < 450]
    g2 = [r for r in verified_rows if 528 <= r[0] <= 536]
    g3 = [r for r in verified_rows if 537 <= r[0] <= 566]
    g4 = [r for r in verified_rows if 567 <= r[0] <= 586]
    g5 = [r for r in verified_rows if 587 <= r[0] <= 630]
    g6 = [r for r in verified_rows if r[0] >= 631]
    print(f"  L = 200..449 (Mid-length vs Dimitrov 2022 / ERK 2025) : {len(g1)} (F>9.0: {sum(1 for r in g1 if r[2] > 9.0)}, F>8.0: {sum(1 for r in g1 if r[2] > 8.0)})")
    print(f"  L = 528..536 (vs mdayan8 Oct 2026)                    : {len(g2)}")
    print(f"  L = 537..566 (Open gap vs papers + 4.58M algebraic)   : {len(g3)}")
    print(f"  L = 567..586 (vs mdayan8 Oct 2026)                    : {len(g4)}")
    print(f"  L = 587..630 (Open gap vs papers + 4.58M algebraic)   : {len(g5)}")
    print(f"  L = 631..670 (Extended frontier vs 4.58M algebraic)   : {len(g6)}")
    print(f"  Non-skew winners                                      : {sum(1 for r in verified_rows if not r[7])}/{len(verified_rows)}")
    print(f"\nWrote {out_base} ({len(ref)} lengths)")
    print(f"Wrote {out_rec} ({len(verified_rows)} verified sequences)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
