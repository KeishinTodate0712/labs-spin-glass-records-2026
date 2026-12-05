#!/usr/bin/env python3
"""
src/finalize_records.py — Independent pure-integer consolidation & strict audit
of all campaign outputs against the strongest 2026 published + exhaustive
4.58M-window Legendre/Jacobi/JKS algebraic construction baseline.
"""
import glob
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from verify import exact_energy, is_skew_symmetric, parse_seq01


def load_strict_baseline() -> dict[int, tuple[int, float, str]]:
    """Merge published papers + mdayan8 + W5 audited L<450 + W8 4.58M algebraic sweep."""
    # L -> (best_E, best_F, source)
    ref: dict[int, tuple[int, float, str]] = {}

    def offer(L: int, E: int, src: str):
        F = (L * L) / (2.0 * E)
        if L not in ref or E < ref[L][0]:
            ref[L] = (E, F, src)

    # 1. Local unified 2026 baseline (L >= 450)
    p_base = os.path.join(ROOT, "data", "sota_baseline_2026.tsv")
    with open(p_base, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            L = int(p[0])
            if p[1] not in ("", "-", "None"):
                offer(L, int(p[1]), p[3])

    # 2. W5 audited thresholds (Dimitrov 2022 + borkob/git_labs + ERK 2025)
    p_mid = os.path.join(ROOT, "solvers", "midlength", "thresholds.tsv")
    if os.path.exists(p_mid):
        with open(p_mid, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                L = int(p[0])
                if p[1] not in ("", "-", "None"):
                    offer(L, int(p[1]), p[3] if len(p) > 3 else "Dimitrov 2022 / ERK 2025")

    # 3. W8 audited per-length comparison (includes exact rescored papers & 4.58M character sweep!)
    p_char = os.path.join(ROOT, "solvers", "audit_polish", "character_final.tsv")
    if os.path.exists(p_char):
        with open(p_char, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if not p[0].isdigit():
                    continue
                L = int(p[0])
                # Find integer E column (second column) and description
                E = int(p[1])
                desc = p[3] if len(p) > 3 else "Legendre/Jacobi/JKS sweep"
                offer(L, E, f"Algebraic({desc})")

    # 4. Also check audit_comparison.tsv if it has any strictly lower reference E
    p_ac = os.path.join(ROOT, "solvers", "audit_polish", "audit_comparison.tsv")
    if os.path.exists(p_ac):
        with open(p_ac, encoding="utf-8") as f:
            header = None
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if header is None:
                    header = line.lstrip("#").strip().split("\t")
                    continue
                p = line.split("\t")
                if not p[0].isdigit():
                    continue
                row = dict(zip(header, p))
                L = int(row["L"])
                for k in ("ref_E", "strict_ref_E", "best_ref_E", "audited_ref_E", "pub_E", "char_E"):
                    if k in row and row[k].isdigit():
                        src = row.get("ref_source", row.get("source", k))
                        offer(L, int(row[k]), src)

    return ref


METHOD_NAMES = {
    "gpu_mts": "RTX 3080 CUDA Memetic Tabu",
    "gpu_v2": "RTX 3080 CUDA v2 (PT/SAW/rTabu)",
    "relaxed_cont": "C++ 2-Flip/Wall-Slide/Elastic-Shift Continuation",
    "saw_thompson": "C++ Chirp-Head SAW + Thompson Sampling",
    "legendre_escape": "C++ Modified-Legendre + Parallel Tempering",
    "midlength": "C++ Neighbor-Continuation + Memetic Tabu",
    "wave2_cpu": "C++ 8-Thread Wave-2 Relaxed Continuation",
}


def main() -> int:
    ref = load_strict_baseline()

    # Collect fastest pre-filter via numpy FFT, then 100% PURE-INTEGER O(L^2) verification on all winners!
    import numpy as np

    def fast_E(seq_str: str) -> int:
        x = np.array([1 if c == "1" else -1 for c in seq_str], dtype=np.float64)
        n = len(x)
        m = 1 << (2 * n - 1).bit_length()
        f = np.fft.rfft(x, m)
        C = np.rint(np.fft.irfft(f * np.conj(f), m)[1:n]).astype(np.int64)
        return int((C * C).sum())

    best_cand: dict[int, tuple[int, str, str]] = {}  # L -> (E, method, seq01)
    files = sorted(glob.glob(os.path.join(ROOT, "results", "*_records.tsv")))
    print(f"Scanning {len(files)} result files...")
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
        verified_rows.append(
            (L, E_exact, F_exact, ref_E, ref_F, E_exact - ref_E, F_exact - ref_F, skew, method, ref_src, seq_str)
        )

    # Write final audited baseline
    out_base = os.path.join(ROOT, "data", "audited_baseline_2026.tsv")
    with open(out_base, "w", encoding="utf-8", newline="\n") as f:
        f.write("# L\tbest_E\tbest_F\tsource\n")
        for L in sorted(ref):
            bE, bF, bsrc = ref[L]
            f.write(f"{L}\t{bE}\t{bF:.6f}\t{bsrc}\n")

    # Write final certified new records
    out_rec = os.path.join(ROOT, "data", "new_records_verified.tsv")
    with open(out_rec, "w", encoding="utf-8", newline="\n") as f:
        f.write("# L\tE\tF\tprev_E\tprev_F\tdelta_E\tdelta_F\tis_skew\tmethod\tprev_source\tsequence(1=+1,0=-1)\n")
        for row in verified_rows:
            L, E, F, pE, pF, dE, dF, skew, method, psrc, seq_str = row
            f.write(
                f"{L}\t{E}\t{F:.6f}\t{pE}\t{pF:.6f}\t{dE:+d}\t{dF:+.6f}\t"
                f"{1 if skew else 0}\t{method}\t{psrc}\t{seq_str}\n"
            )

    print(f"\n=== FINAL PURE-INTEGER VERIFIED RESULTS: {len(verified_rows)} STRICT IMPROVEMENTS ===")
    g1 = [r for r in verified_rows if r[0] < 450]
    g2 = [r for r in verified_rows if 528 <= r[0] <= 536]
    g3 = [r for r in verified_rows if 537 <= r[0] <= 566]
    g4 = [r for r in verified_rows if 567 <= r[0] <= 586]
    g5 = [r for r in verified_rows if r[0] >= 587]
    print(f"  L = 204..449 (Mid-length vs Dimitrov 2022 / ERK 2025) : {len(g1)}")
    print(f"  L = 528..536 (vs mdayan8 Oct 2026)                    : {len(g2)}")
    print(f"  L = 537..566 (Previously open gap vs papers + 4.58M)  : {len(g3)}")
    print(f"  L = 567..586 (vs mdayan8 Oct 2026)                    : {len(g4)}")
    print(f"  L = 587..630 (Previously open gap vs papers + 4.58M)  : {len(g5)}")
    print(f"  Skew-symmetric winners                                : {sum(1 for r in verified_rows if r[7])}/{len(verified_rows)}")
    print(f"\nWrote {out_base} ({len(ref)} lengths)")
    print(f"Wrote {out_rec} ({len(verified_rows)} verified sequences)")

    print("\n--- ALL VERIFIED STRICT IMPROVEMENTS ---")
    for r in verified_rows:
        L, E, F, pE, pF, dE, dF, skew, method, psrc, _ = r
        print(f"  L={L:4d}  E: {pE:5d} -> {E:5d} ({dE:+5d})  F: {pF:.4f} -> {F:.4f} ({dF:+.4f})  skew={int(skew)}  [{method}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
