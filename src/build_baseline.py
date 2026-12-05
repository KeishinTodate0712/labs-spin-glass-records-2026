#!/usr/bin/env python3
"""
src/build_baseline.py — Build unified, verified 2026-12-05 LABS SOTA baseline
and verified seed archive from all downloaded 2026 sources + Legendre baseline.
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from verify import parse_seq01, is_skew_symmetric


def fft_energy(seq_str: str) -> int:
    x = np.array([1 if c == "1" else -1 for c in seq_str], dtype=np.float64)
    n = len(x)
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, m)
    C = np.rint(np.fft.irfft(f * np.conj(f), m)[1:n]).astype(np.int64)
    return int((C * C).sum())


def primes(n: int) -> np.ndarray:
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i :: i] = False
    return np.nonzero(s)[0]


def legendre_best(L: int, P: np.ndarray) -> tuple[int, str, int, int]:
    best_e = 1 << 62
    best_x = None
    best_pr = (0, 0)
    for p in P[(P >= max(3, int(L / 1.25))) & (P <= int(L * 1.15) + 2)]:
        p = int(p)
        chi = -np.ones(p, dtype=np.int64)
        chi[(np.arange(1, p, dtype=np.int64) ** 2) % p] = 1
        chi[0] = 1
        idx = (np.arange(p)[:, None] + np.arange(L)[None, :]) % p
        X = chi[idx]
        m = 1 << (2 * L - 1).bit_length()
        f = np.fft.rfft(X, m, axis=1)
        C = np.rint(np.fft.irfft(f * np.conj(f), m, axis=1)[:, 1:L]).astype(np.int64)
        es = (C * C).sum(1)
        r = int(es.argmin())
        if int(es[r]) < best_e:
            best_e = int(es[r])
            best_x = X[r]
            best_pr = (p, r)
    seq01 = "".join("1" if v > 0 else "0" for v in best_x)
    return best_e, seq01, best_pr[0], best_pr[1]


def main():
    # best_rec[L] = (best_E_or_None, best_F, source)
    best_rec: dict[int, tuple[int | None, float, str]] = {}
    # seeds[L] = (E, F, is_skew, source, seq01)
    seeds: dict[int, tuple[int, float, bool, str, str]] = {}

    def offer_seq(L: int, seq01: str, source: str):
        assert len(seq01) == L, f"Length mismatch {L} vs {len(seq01)} from {source}"
        E = fft_energy(seq01)
        F = (L * L) / (2.0 * E)
        skew = is_skew_symmetric(parse_seq01(seq01))
        if L not in seeds or E < seeds[L][0]:
            seeds[L] = (E, F, skew, source, seq01)
        if L not in best_rec or (best_rec[L][0] is not None and E < best_rec[L][0]) or (best_rec[L][0] is None and F > best_rec[L][1] + 1e-6):
            best_rec[L] = (E, F, source)

    def offer_F(L: int, F: float, source: str):
        if L not in best_rec or F > best_rec[L][1] + 1e-6:
            # Infer integer E if close to L^2/(2F)
            est_E = round(L * L / (2.0 * F))
            best_rec[L] = (None, F, source)

    # 1. Published previously known table (Dimitrov 2206.12070 + 2409.07222 + 2607.09688 + Legendre)
    p_prev = os.path.join(ROOT, "data", "_dl_best_previously_known.tsv")
    with open(p_prev, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            L = int(parts[0])
            F = float(parts[1])
            src = parts[2] if len(parts) > 2 else "published"
            offer_F(L, F, src)

    # 2. Verified sequences from arXiv:2409.07222
    p24 = os.path.join(ROOT, "data", "_dl_published_arXiv2409.07222_verified.tsv")
    with open(p24, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4 and parts[0].isdigit():
                offer_seq(int(parts[0]), parts[3], "arXiv:2409.07222")

    # 3. Verified sequences from arXiv:2607.09688 (Vega A100, Jul 2026)
    p26 = os.path.join(ROOT, "data", "_dl_published_arXiv2607.09688_verified.tsv")
    with open(p26, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4 and parts[0].isdigit():
                offer_seq(int(parts[0]), parts[3], "arXiv:2607.09688")

    # 4. mdayan8/labs-continuation (Oct 2026): new_records.tsv & all_best_this_work.tsv
    p_md_new = os.path.join(ROOT, "data", "_dl_new_records.tsv")
    with open(p_md_new, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            L = int(parts[0])
            seq01 = parts[6].strip()
            offer_seq(L, seq01, "mdayan8/labs-continuation (Oct 2026)")

    p_md_all = os.path.join(ROOT, "data", "_dl_all_best_this_work.tsv")
    with open(p_md_all, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4 and parts[0].isdigit():
                offer_seq(int(parts[0]), parts[3], "mdayan8/labs-continuation (all_best)")

    # 5. _dl_best_previously_known.tsv already covers L=450..1100 including exact rotated/extended Legendre baseline.
    # Also compute exact Legendre seeds for open gaps (537..566 and 587..610) quickly using nearest primes.
    print("Adding nearest-prime Legendre seeds for L=537..566 and 587..610...")
    P = primes(800)
    for L in list(range(537, 567)) + list(range(587, 611)):
        # Fast check on 5 closest primes around L (p in [0.92L, 1.05L])
        subP = P[(P >= int(L * 0.92)) & (P <= int(L * 1.05))]
        if len(subP) == 0:
            continue
        e_leg, seq_leg, p_val, r_val = legendre_best(L, subP)
        f_leg = (L * L) / (2.0 * e_leg)
        src_leg = f"Legendre(p={p_val},r={r_val})"
        if L not in seeds or e_leg < seeds[L][0]:
            seeds[L] = (e_leg, f_leg, is_skew_symmetric(parse_seq01(seq_leg)), src_leg, seq_leg)
        if L not in best_rec or (best_rec[L][0] is not None and e_leg < best_rec[L][0]) or (best_rec[L][0] is None and f_leg > best_rec[L][1] + 1e-6):
            best_rec[L] = (e_leg, f_leg, src_leg)

    # Backfill exact E where seed matches best_F closely
    for L, (bE, bF, bsrc) in list(best_rec.items()):
        if bE is None and L in seeds:
            sE, sF, _, _, _ = seeds[L]
            if abs(sF - bF) < 2e-4:
                best_rec[L] = (sE, sF, bsrc)
            else:
                # Conservative integer E ceiling corresponding to bF (strictest E to beat!)
                # To strictly beat bF, we need L^2 / (2*E) > bF + 0.00005
                est_E = int(np.floor(L * L / (2.0 * (bF + 0.00005))))
                best_rec[L] = (est_E, bF, bsrc)

    # Write canonical files
    out_base = os.path.join(ROOT, "data", "sota_baseline_2026.tsv")
    with open(out_base, "w", encoding="utf-8", newline="\n") as f:
        f.write("# L\tbest_E\tbest_F\tsource\n")
        for L in sorted(best_rec):
            bE, bF, bsrc = best_rec[L]
            f.write(f"{L}\t{bE if bE is not None else '-'}\t{bF:.6f}\t{bsrc}\n")

    out_seeds = os.path.join(ROOT, "data", "seeds_2026.tsv")
    with open(out_seeds, "w", encoding="utf-8", newline="\n") as f:
        f.write("# L\tE\tF\tis_skew\tsource\tseq01\n")
        for L in sorted(seeds):
            E, F, skew, src, seq01 = seeds[L]
            f.write(f"{L}\t{E}\t{F:.6f}\t{1 if skew else 0}\t{src}\t{seq01}\n")

    print(f"Wrote {len(best_rec)} baseline rows -> {out_base}")
    print(f"Wrote {len(seeds)} verified seeds -> {out_seeds}")

    # Print key gap highlights
    print("\n=== KEY 2026 WORLD RECORD FRONTIER ===")
    for label, lo, hi in [
        ("F>8.0 frontier (450-465)", 450, 465),
        ("High-F middle (466-527, lowest 8)", 466, 527),
        ("Open gap (535-568)", 535, 568),
        ("F>7.0 frontier (572-600)", 572, 600),
    ]:
        rows = [(L, best_rec[L]) for L in range(lo, hi + 1) if L in best_rec]
        if "lowest 8" in label:
            rows = sorted(rows, key=lambda x: x[1][1])[:8]
        print(f"\n--- {label} ---")
        for L, (bE, bF, bsrc) in rows:
            print(f"  L={L:4d}  best_E={str(bE):6s}  best_F={bF:.4f}  src={bsrc}")


if __name__ == "__main__":
    main()
