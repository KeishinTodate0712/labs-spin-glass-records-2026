#!/usr/bin/env python3
"""Run the RTX 3080 LABS campaign and retain exact baseline improvements."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from heapq import nsmallest
from itertools import groupby
import json
from math import isqrt
from pathlib import Path
import random
import re
import subprocess
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULT = ROOT / "results/gpu_v2_records.tsv"
SOLVER = ROOT / "solvers/gpu_saw_pt/labs_gpu_v2.exe"
GAPS = (531, 540, 541, 542, 545, 602, 603, 604, 606, 608, 609, 610, 611,
        612, 613, 614, 615, 616, 617, 618, 619, 620)
HEADLINES = (578, 579, 455, 453, 574, 575, 576, 577, 580, 581)
WATCH = (578, 579, 455, 453)
TARGETS = set(range(528, 567)) | set(range(587, 631)) | set(HEADLINES)
INVERT = str.maketrans("01", "10")


def open_text(path):
    with path.open("rb") as probe:
        utf16 = probe.read(2) in (b"\xff\xfe", b"\xfe\xff")
    return path.open(encoding="utf-16" if utf16 else "utf-8-sig")


def read_tsv(path):
    with open_text(path) as stream:
        for line in stream:
            fields = line.split()
            if fields and fields[0].isdigit():
                yield fields


def energy(bits):
    """Compute every autocorrelation with exact XOR and population counts."""
    word = int(bits, 2)
    length = len(bits)
    total = 0
    for lag in range(1, length):
        overlap = length - lag
        mismatches = (((word >> lag) ^ word) & ((1 << overlap) - 1)).bit_count()
        total += (overlap - 2 * mismatches) ** 2
    return total


def skew(bits):
    left = bits[:len(bits) // 2 + 1]
    return left + "".join(bit.translate(INVERT) if j % 2 else bit
                          for j, bit in enumerate(left[-2::-1], 1))


@cache
def canonical(bits):
    reverse = bits[::-1]
    alternate = "".join(a if j % 2 == 0 else a.translate(INVERT)
                        for j, a in enumerate(bits))
    variants = (bits, reverse, alternate, alternate[::-1])
    return min(a if a[0] == "0" else a.translate(INVERT) for a in variants)


def fit_ends(bits, length):
    delta = len(bits) - length
    if delta >= 0:
        for offset in range(delta + 1):
            yield bits[offset:offset + length]
    else:
        delta = -delta
        for left in range(delta + 1):
            for padding in range(1 << delta):
                ends = f"{padding:0{delta}b}"
                yield ends[:left] + bits + ends[left:]


def fit_skew(bits, length):
    source_left = bits[:len(bits) // 2 + 1]
    target_left = length // 2 + 1
    delta = len(source_left) - target_left
    if delta >= 0:
        for start in range(delta + 1):
            left = source_left[start:start + target_left]
            yield skew(left + "0" * (target_left - 1))
    else:
        for padding in range(1 << -delta):
            ends = f"{padding:0{-delta}b}"
            yield skew(ends + source_left + "0" * (target_left - 1))


@cache
def rank(bits):
    return energy(bits), bits


@cache
def legendre(length):
    """Sample rotations around L and 2p~L, then keep each family's best."""
    primes = [p for p in range(length // 3, 4 * length // 3)
              if all(p % q for q in range(2, isqrt(p) + 1))]
    families = (sorted(primes, key=lambda p: abs(p - 0.94 * length))[:9],
                sorted(primes, key=lambda p: abs(p - 0.50 * length))[:9])
    selected = []
    for mod4, family in enumerate(families):
        candidates = []
        for prime in family:
            residues = {i * i % prime for i in range(1, prime)}
            for zero in "01":
                period = zero + "".join("1" if i in residues else "0"
                                        for i in range(1, prime))
                repeated = period * (length // prime + 2)
                stride = 1 if length == 620 and prime == 311 else max(1, prime // 24)
                for rotation in range(0, prime, stride):
                    bits = repeated[rotation:rotation + length]
                    if mod4:
                        for offset in range(2):
                            candidates.append("".join(bit.translate(INVERT) if (j + offset) % 4 >= 2
                                                      else bit for j, bit in enumerate(bits)))
                    else:
                        candidates.append(bits)
        selected.extend(nsmallest(12, set(candidates), key=rank))
    return selected


@dataclass(frozen=True)
class Job:
    length: int
    algorithm: str
    seconds: float
    mode: str = "full"
    freeze: int = 0
    scratch: bool = False
    hot: int = 110


def closure_jobs():
    for length in GAPS:
        yield Job(length, "pt", 2.4)
        yield Job(length, "rtabu", 2.0)
        if length % 2:
            yield Job(length, "saw", 1.6, "skew")


def headline_jobs():
    for length in HEADLINES:
        seconds = 12 if length in WATCH else 5
        yield Job(length, "pt", seconds, hot=75)
        if 574 <= length <= 581:
            yield Job(length, "rtabu", 6 if length in WATCH else 4)
        if length in (453, 455, 579, 581):
            yield Job(length, "pt", 6, "skew", hot=80)
            for freeze in (55, 68, 72):
                yield Job(length, "saw", 5 if length in WATCH else 4,
                          "skew", freeze, True)
            yield Job(length, "saw", 5, "skew", 60)
    for length in WATCH:
        yield Job(length, "pt", 10, hot=150)


def depth_jobs():
    priority = (537, 539, 561, 562, 563, 564, 565, 566, 538)
    band = (*priority, *(n for n in range(540, 561) if n not in priority))
    for length in band:
        yield Job(length, "pt", 1.9, hot=88)
        yield Job(length, "saw", 1.8)
        if length % 2:
            yield Job(length, "saw", 2.1, "skew", 60 if length % 4 == 1 else 76, True)
    for length in (*GAPS[5:], *(n for n in range(587, 631) if n not in GAPS)):
        yield Job(length, "pt", 1.4, hot=86)
        yield Job(length, "saw", 1.1)


def completed_jobs(path):
    pattern = re.compile(r"^(A|B|C|retry) #\d+ .* L=(\d+) mode=(\w+) algo=(\w+) freeze=(\d+) ")
    with open_text(path) as stream:
        matches = filter(None, map(pattern.match, stream))
        return {(stage, int(n), mode, algorithm, int(freeze)) for stage, n, mode, algorithm, freeze in
                (match.groups() for match in matches)}


class Campaign:
    def __init__(self, seed, topk):
        self.rng = random.Random(seed)
        self.topk = topk
        self.base = {int(row[0]): int(row[1]) for row in
                     read_tsv(ROOT / "data/sota_baseline_2026.tsv") if row[1].isdigit()}
        self.pool = defaultdict(dict)
        sources = [ROOT / "data/seeds_2026.tsv", *sorted(RESULT.parent.glob("*_records.tsv"))]
        for path in sources:
            if path == RESULT:
                continue
            for row in read_tsv(path):
                length, bits = int(row[0]), row[-1]
                if row[1].isdigit() and len(bits) == length and set(bits) <= {"0", "1"}:
                    self.pool[length][bits] = int(row[1])
        self.previous = {length: min(group.values()) for length, group in self.pool.items()}
        self.chirp = json.loads((ROOT / "solvers/saw_thompson/chirp_prefixes.json").read_text())
        self.records = set()
        self.best = {}
        if RESULT.exists():
            for row in read_tsv(RESULT):
                length, value, bits = int(row[0]), int(row[1]), row[-1]
                self.records.add(bits)
                self.pool[length][bits] = value
                if length not in self.best or value < self.best[length][0]:
                    self.best[length] = value, bits
        if not RESULT.exists():
            RESULT.write_text("# L\tE\tF\tseq01\n", encoding="ascii")
        self.job_number = 0

    def add_seed_file(self, path):
        for row in read_tsv(path):
            length, claimed, bits = int(row[0]), int(row[1]), row[-1]
            if length in TARGETS:
                if len(bits) != length or set(bits) - {"0", "1"}:
                    raise ValueError(f"Invalid seed from {path}: L={length}, E={claimed}")
                self.save(length, bits, claimed)

    def compact_output(self):
        rows = {(int(row[0]), int(row[1]), row[-1]) for row in read_tsv(RESULT)}
        archive = HERE / "records.pending.tsv"
        with archive.open("w", encoding="ascii") as out:
            out.write("# L\tE\tF\tseq01\n")
            for length, value, bits in sorted(rows):
                out.write(f"{length}\t{value}\t{length * length / (2 * value):.12f}\t{bits}\n")
        archive.replace(RESULT)

    def save(self, length, bits, claimed=None):
        measured = energy(bits)
        if claimed is not None and claimed != measured:
            raise ValueError(f"L={length}: claimed E={claimed}, exact E={measured}")
        self.pool[length][bits] = measured
        if measured < self.best.get(length, (float("inf"), ""))[0]:
            self.best[length] = measured, bits
        if measured < self.base[length] and bits not in self.records:
            with RESULT.open("a", encoding="ascii") as out:
                out.write(f"{length}\t{measured}\t{length * length / (2 * measured):.12f}\t{bits}\n")
            self.records.add(bits)

    def best_pool(self, length, count):
        rows = self.pool[length]
        seeds = []
        classes = set()
        for bits in sorted(rows, key=lambda b: (rows[b], b)):
            key = canonical(bits)
            if key not in classes:
                classes.add(key)
                seeds.append(bits)
                if len(seeds) == count:
                    break
        return seeds

    def continuations(self, length, mode):
        candidates = set()
        for nearby in range(length - 4, length + 5):
            if nearby == length:
                continue
            for bits in self.best_pool(nearby, 2):
                candidates.update(fit_ends(bits, length))
                if mode == "skew" and nearby % 2 and skew(bits) == bits:
                    candidates.update(fit_skew(bits, length))
        if mode == "skew":
            candidates = {skew(bits) for bits in candidates}
        return nsmallest(24, candidates, key=rank)

    def chirp_seeds(self, job):
        length, freeze = job.length, job.freeze
        templates = self.chirp["templates"].get(str(length), [])
        prefixes = [item["prefix01"][:freeze] for item in templates if item["H"] >= freeze]
        models = (573,) if length > 500 else (451, 455)
        for model in models:
            profile = self.chirp["seed_profiles"][str(model)]
            runs = [max(1, round(run * (length / model) ** 0.5)) for run in profile["runs"]]
            if model == 573 and length in HEADLINES:
                runs[:5] = [31, 16, 12, 9, 7]
            for _ in range(14):
                trial = runs.copy()
                for j in range(5):
                    trial[j] += self.rng.choice((-1, 0, 0, 0, 1))
                head = "".join(str((int(profile["first_bit"]) + j) % 2) * run
                               for j, run in enumerate(trial))
                prefixes.append(head[:freeze])
        half = length // 2 + 1
        seeds = []
        for prefix in dict.fromkeys(prefixes):
            for _ in range(10):
                tail = f"{self.rng.getrandbits(half - freeze):0{half-freeze}b}"
                seeds.append(skew(prefix + tail + "0" * (half - 1)))
        return seeds

    def seeds(self, job):
        if job.scratch:
            return self.chirp_seeds(job)
        length = job.length
        own = self.best_pool(length, 20)
        neighbors = self.continuations(length, job.mode)
        algebra = []
        if length in GAPS:
            algebra.extend(legendre(length))
            wave = ROOT / f"solvers/legendre_escape/seeds_{length}.tsv"
            if wave.exists():
                lines = wave.read_text().splitlines()
                algebra.extend(line.split()[-1] for line in lines[:30])
        if job.mode == "skew":
            own = [skew(bits) for bits in own] + [skew(bits[::-1]) for bits in own]
            algebra = [skew(bits) for bits in algebra]
        group = own + neighbors[:12] + algebra[:24] + neighbors[12:] + algebra[24:]
        equivalent = set()
        seeds = []
        for bits in group:
            key = canonical(bits)
            if key not in equivalent:
                equivalent.add(key)
                seeds.append(bits)
        # Seed PT's cold and hot replicas with nearby candidates while retaining diversity.
        return sorted(seeds[:72], key=rank)

    def run(self, job, stage):
        self.job_number += 1
        seeds = self.seeds(job)
        if not seeds:
            raise ValueError(f"No seeds for {job}")
        for bits in seeds:
            if rank(bits)[0] < self.base[job.length]:
                self.save(job.length, bits)
        seed_file = HERE / "current_seeds.txt"
        seed_file.write_text("\n".join(seeds) + "\n", encoding="ascii")
        args = [str(SOLVER), "--algo", job.algorithm, "--mode", job.mode,
                "--L", str(job.length), "--seconds", str(job.seconds),
                "--seed-file", str(seed_file), "--topk", str(self.topk),
                "--freeze-prefix", str(job.freeze), "--rng-seed", str(self.rng.getrandbits(32))]
        if job.algorithm == "pt":
            args += ["--temp-min", "2", "--temp-max", str(job.hot), "--batch-steps", "64"]
        else:
            args += ["--stall", "640" if job.scratch else "450", "--kick", "6" if job.scratch else "3"]
        started = time.monotonic()
        proc = subprocess.run(args, cwd=ROOT, text=True, capture_output=True,
                              timeout=max(30, 3 * job.seconds + 5))
        if proc.returncode:
            raise RuntimeError(f"{args!r}\n{proc.stderr}")
        best = None
        for line in proc.stdout.splitlines():
            length, claimed, _, bits = line.split()
            if int(length) != job.length or len(bits) != job.length or set(bits) - {"0", "1"}:
                raise ValueError(f"Invalid GPU output: {line!r}")
            self.save(job.length, bits, int(claimed))
            best = int(claimed) if best is None else min(best, int(claimed))
        if best is None:
            raise RuntimeError(f"GPU returned no candidates for {job}")
        print(f"{stage} #{self.job_number:03} E={best} overall={self.best[job.length][0]} "
              f"base={self.base[job.length]} seeds={len(seeds)} wall={time.monotonic()-started:.2f}s "
              f"{proc.stderr.strip()}", flush=True)

    def summarize(self):
        for first, last in ((528, 566), (587, 630)):
            was_closed = {n for n in range(first, last + 1)
                          if self.previous.get(n, float("inf")) < self.base[n]}
            now_closed = was_closed | {n for n, (e, _) in self.best.items()
                                      if first <= n <= last and e < self.base[n]}
            print(f"closure {first}-{last} previous={len(was_closed)} final={len(now_closed)} "
                  f"new={sorted(now_closed - was_closed)} "
                  f"open={sorted(set(range(first, last + 1)) - now_closed)}", flush=True)
        for length, (e, _) in sorted(self.best.items()):
            print(f"best L={length} E={e} F={length*length/(2*e):.10f} "
                  f"wave1={self.previous.get(length)} baseline={self.base[length]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, default=715, help="Campaign wall seconds")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--topk", type=int, default=24)
    parser.add_argument("--stages", nargs="+", choices=("A", "B", "C", "retry"),
                        default=("A", "C", "B", "retry"))
    parser.add_argument("--lengths", nargs="+", type=int, help="Restrict GPU jobs to these lengths")
    parser.add_argument("--extra-seeds", nargs="+", type=Path, default=(), help="Read extra TSV seed pools")
    parser.add_argument("--completed-log", type=Path, help="Resume without repeating logged jobs")
    parser.add_argument("--ingest-only", action="store_true", help="Verify and merge seed pools without GPU jobs")
    parser.add_argument("--compact-output", action="store_true", help="Sort and deduplicate the records archive")
    args = parser.parse_args()
    start = time.monotonic()
    campaign = Campaign(args.seed, args.topk)
    completed = completed_jobs(args.completed_log) if args.completed_log else set()
    for path in args.extra_seeds:
        campaign.add_seed_file(path)
    schedules = {"A": closure_jobs, "B": depth_jobs, "C": headline_jobs}
    for stage in () if args.ingest_only else args.stages:
        if stage == "retry":
            jobs = (Job(n, "pt", 3, hot=350) for n in (*GAPS, *WATCH)
                    if campaign.best.get(n, (float("inf"),))[0] >= campaign.base[n])
        else:
            jobs = schedules[stage]()
        for job in jobs:
            if args.lengths and job.length not in args.lengths:
                continue
            if (stage, job.length, job.mode, job.algorithm, job.freeze) in completed:
                continue
            if time.monotonic() - start + job.seconds > args.budget:
                break
            campaign.run(job, stage)
    if args.compact_output:
        campaign.compact_output()
    campaign.summarize()


if __name__ == "__main__":
    main()
