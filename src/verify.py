#!/usr/bin/env python3
"""
src/verify.py — Standalone, zero-dependency, pure-integer verifier for LABS
(Low-Autocorrelation Binary Sequences / Bernasconi Ising Spin Glass).

Definition:
    s_i in {+1, -1}  (encoded as '1' -> +1, '0' -> -1), i = 0 .. L-1
    C_k = sum_{i=0}^{L-1-k} s_i * s_{i+k}             (k = 1 .. L-1)
    E(s) = sum_{k=1}^{L-1} C_k^2                      (EXACT INTEGER)
    F(s) = L^2 / (2 * E(s))                           (Golay merit factor)

Skew-symmetry (odd L = 2m - 1, center c = m - 1):
    s[c + j] = (-1)^j * s[c - j]   for all j = 1 .. c
    Guarantees C_k == 0 for every odd lag k.

Usage:
    py src/verify.py --selftest
    py src/verify.py --check <tsv_file> [--baseline data/sota_baseline_2026.tsv]
    py src/verify.py --seq <01string>
"""
import argparse
import os
import sys
from fractions import Fraction


def parse_seq01(seq_str: str) -> list[int]:
    s = seq_str.strip()
    if not s or any(ch not in ("0", "1") for ch in s):
        raise ValueError(f"Invalid binary sequence (expected only '0'/'1'): {s[:32]!r}")
    return [1 if ch == "1" else -1 for ch in s]


def exact_energy(seq: list[int]) -> int:
    """Exact pure-integer O(L^2) sidelobe energy E = sum_{k=1}^{L-1} C_k^2."""
    L = len(seq)
    E = 0
    for k in range(1, L):
        c = 0
        for i in range(L - k):
            c += seq[i] * seq[i + k]
        E += c * c
    return E


def exact_autocorr(seq: list[int]) -> list[int]:
    L = len(seq)
    out = []
    for k in range(1, L):
        c = 0
        for i in range(L - k):
            c += seq[i] * seq[i + k]
        out.append(c)
    return out


def is_skew_symmetric(seq: list[int]) -> bool:
    L = len(seq)
    if L % 2 == 0:
        return False
    c = L // 2
    for j in range(1, c + 1):
        expected = seq[c - j] if (j % 2 == 0) else -seq[c - j]
        if seq[c + j] != expected:
            return False
    return True


def merit_factor(L: int, E: int) -> tuple[Fraction, float]:
    frac = Fraction(L * L, 2 * E)
    return frac, (L * L) / (2.0 * E)


def load_baseline(path: str) -> dict[int, tuple[int | None, float, str]]:
    """Returns dict[L] -> (best_E_or_None, best_F, source)."""
    base = {}
    if not os.path.exists(path):
        return base
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            L = int(parts[0])
            best_E = None if parts[1] in ("", "-", "None") else int(parts[1])
            best_F = float(parts[2])
            src = parts[3] if len(parts) > 3 else ""
            base[L] = (best_E, best_F, src)
    return base


def extract_record_fields(line: str) -> tuple[int, int | None, str]:
    """Flexible parser accepting tab or space separated `L E F ... seq01`."""
    parts = line.strip().split()
    if len(parts) < 2:
        raise ValueError(f"Too few columns: {line[:60]!r}")
    # Find the binary sequence token (longest all-0/1 token of length >= 5)
    seq_tok = None
    for tok in reversed(parts):
        if len(tok) >= 5 and set(tok) <= {"0", "1"}:
            seq_tok = tok
            break
    if seq_tok is None:
        raise ValueError(f"No binary sequence found in line: {line[:80]!r}")
    L = int(parts[0])
    claimed_E = int(parts[1]) if parts[1].isdigit() else None
    return L, claimed_E, seq_tok


def check_file(tsv_path: str, baseline_path: str | None = None, verbose: bool = True) -> int:
    base = load_baseline(baseline_path) if baseline_path else {}
    n_total = 0
    n_err = 0
    n_beats = 0
    best_by_L = {}

    with open(tsv_path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            n_total += 1
            try:
                L, claimed_E, seq_str = extract_record_fields(line)
                seq = parse_seq01(seq_str)
            except Exception as exc:
                print(f"[ERROR] line {lineno}: {exc}", file=sys.stderr)
                n_err += 1
                continue
            if len(seq) != L:
                print(f"[ERROR] line {lineno}: claimed L={L} != len(seq)={len(seq)}", file=sys.stderr)
                n_err += 1
                continue
            E = exact_energy(seq)
            if claimed_E is not None and E != claimed_E:
                print(f"[ERROR] line {lineno} L={L}: claimed E={claimed_E} != exact E={E}", file=sys.stderr)
                n_err += 1
                continue
            _, F = merit_factor(L, E)
            skew = is_skew_symmetric(seq)

            if L not in best_by_L or E < best_by_L[L][0]:
                best_by_L[L] = (E, F, skew, seq_str)

    for L in sorted(best_by_L):
        E, F, skew, _ = best_by_L[L]
        if L in base:
            bE, bF, bsrc = base[L]
            strictly_better = (bE is not None and E < bE) or (bE is None and F > bF + 1e-4)
            if strictly_better:
                n_beats += 1
                gain = F - bF
                if verbose:
                    tag = "skew" if skew else "full"
                    print(
                        f"VERIFIED IMPROVEMENT  L={L:4d}  E={E:6d} (prev E={bE})  "
                        f"F={F:.6f} (prev {bF:.4f}, +{gain:.6f})  [{tag}]  vs {bsrc}"
                    )
            elif verbose and len(best_by_L) <= 50:
                print(f"  verified            L={L:4d}  E={E:6d}  F={F:.6f}  (baseline {bF:.4f})")
        elif verbose:
            print(f"  verified            L={L:4d}  E={E:6d}  F={F:.6f}  (no baseline)")

    print(
        f"SUMMARY {tsv_path}: rows={n_total}, unique_L={len(best_by_L)}, "
        f"errors={n_err}, VERIFIED_IMPROVEMENTS={n_beats}"
    )
    return 1 if n_err > 0 else 0


def selftest() -> int:
    # 1. Barker-13: +++++--++-+-+ has E = 6, F = 169/12 = 14.0833...
    b13 = "1111100110101"
    s13 = parse_seq01(b13)
    e13 = exact_energy(s13)
    assert e13 == 6, f"Barker-13 expected E=6, got {e13}"
    assert is_skew_symmetric(s13), "Barker-13 must be skew-symmetric"
    ac13 = exact_autocorr(s13)
    assert all(ac13[k - 1] == 0 for k in range(1, 13, 2)), "Odd lags must be 0 for skew sequence"
    print("selftest 1/3 PASS: Barker-13 E=6, F=14.083333, skew=True, odd lags=0")

    # 2. Verify seeds_2026.tsv if present
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seeds_path = os.path.join(root, "data", "seeds_2026.tsv")
    base_path = os.path.join(root, "data", "sota_baseline_2026.tsv")
    if os.path.exists(seeds_path):
        rc = check_file(seeds_path, baseline_path=None, verbose=False)
        assert rc == 0, "seeds_2026.tsv failed exact verification!"
        print(f"selftest 2/3 PASS: all sequences in {seeds_path} verified bit-exact")
    else:
        print("selftest 2/3 SKIP: data/seeds_2026.tsv not yet generated")

    # 3. Verify baseline monotonicity/sanity
    if os.path.exists(base_path):
        base = load_baseline(base_path)
        assert 451 in base and base[451][0] == 12625, f"L=451 sanity failed: {base.get(451)}"
        assert 577 in base and base[577][1] > 7.01, f"L=577 sanity failed: {base.get(577)}"
        print(f"selftest 3/3 PASS: baseline loaded ({len(base)} lengths, L=451 E=12625, L=577 F={base[577][1]:.4f})")
    else:
        print("selftest 3/3 SKIP: data/sota_baseline_2026.tsv not yet generated")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-integer exact LABS verifier")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check", help="TSV file of candidate sequences to verify")
    ap.add_argument(
        "--baseline",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "sota_baseline_2026.tsv",
        ),
    )
    ap.add_argument("--seq", help="Single 0/1 sequence string to verify")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if args.seq:
        seq = parse_seq01(args.seq)
        E = exact_energy(seq)
        frac, F = merit_factor(len(seq), E)
        print(f"L={len(seq)} E={E} F={F:.8f} ({frac}) skew={is_skew_symmetric(seq)}")
        return 0
    if args.check:
        return check_file(args.check, baseline_path=args.baseline, verbose=True)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
