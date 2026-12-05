#!/usr/bin/env python3
"""Seeded RTX 3080 LABS campaign with exact verification before publication."""

import argparse
from collections import Counter, defaultdict, deque
from functools import cache
from itertools import product, zip_longest
from pathlib import Path
import random
import subprocess
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT / "data" / "sota_baseline_2026.tsv"
SEEDS = ROOT / "data" / "seeds_2026.tsv"
OUTPUT = ROOT / "results" / "gpu_mts_records.tsv"
GROUPS = (
    (578, 579, 580, 581, 582, 583, 584, 585, 586, 577, 576, 575, 574, 573),
    (455, 452, 453, 454, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465),
    (528, *range(529, 537), *range(567, 573), *range(520, 528)),
)
TARGETS = frozenset(length for group in GROUPS for length in group)
ANCHORS = TARGETS | {450, 451, 466, 519, 537, 566, 587}
POOL_LIMIT = 36
FOCUS_GROUPS = ((578, 579, 580, 581, 577, 576, 575, 574, 573),
                (455, 452, 453, 454, 456, 457, 458, 460, 461),
                (528, 529, 530, 531, 532, 533, 534, 535, 536, 567, 568, 569, 570, 571, 572))
ENDPOINT_TARGETS = {451: (452, 453, 454, 455), 455: (453, 454, 455, 456),
                    573: (576, 577, 578, 579), 575: (577, 578, 579, 580),
                    577: (577, 578, 579, 580), 578: (578, 579, 580, 581)}


def rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip() and not line.lstrip().startswith("#"):
                yield line.strip().split("\t")


def energy(sequence):
    """Integer autocorrelation via Hamming distances of overlapping bit strings."""
    length = len(sequence)
    bits = int(sequence, 2)
    result = 0
    for lag in range(1, length):
        mismatches = ((bits ^ (bits >> lag)) & ((1 << (length - lag)) - 1)).bit_count()
        correlation = length - lag - 2 * mismatches
        result += correlation * correlation
    return result


def skewed(sequence):
    center = len(sequence) // 2
    tail = "".join(str(int(sequence[center - offset]) ^ (offset & 1))
                   for offset in range(1, center + 1))
    return sequence[:center + 1] + tail


def symmetries(sequence):
    mask = alternating_mask(len(sequence))
    bits = int(sequence, 2)
    reverse = int(sequence[::-1], 2)
    inverse = (1 << len(sequence)) - 1
    return (bits, reverse, bits ^ mask, reverse ^ mask, bits ^ inverse,
            reverse ^ inverse, bits ^ mask ^ inverse, reverse ^ mask ^ inverse)


@cache
def alternating_mask(length):
    return int(("01" * ((length + 1) // 2))[:length], 2)


def endpoint_variants(sequence):
    """Exhaust all ways to add or drop one or two spins at the ends."""
    length = len(sequence)
    for difference in (1, 2):
        for left in range(difference + 1):
            right = difference - left
            yield sequence[left:length - right]
            for addition in product("01", repeat=difference):
                yield "".join(addition[:left]) + sequence + "".join(addition[left:])


def structural_variants(sequence, thorough):
    """Continue runs by inserting or removing spins near an end or a run boundary."""
    length = len(sequence)
    if thorough:
        sites = range(1, length)
    else:
        sites = {*range(1, 9), *range(length - 8, length)}
        sites.update(i for i in range(1, length) if sequence[i - 1] != sequence[i])
    for site in sites:
        yield sequence[:site] + sequence[site + 1:]
        for bit in "01":
            yield sequence[:site] + bit + sequence[site:]
        if not thorough or site < 12 or site > length - 12:
            yield sequence[:site] + sequence[site + 2:]
            for pair in ("00", "01", "10", "11"):
                yield sequence[:site] + pair + sequence[site:]


def skew_continuations(sequence):
    """Insert or delete one free spin, then mirror around the new center."""
    def mirror(free):
        return skewed(free + "0" * (len(free) - 1))

    center = len(sequence) // 2
    for free in {sequence[:center + 1], sequence[::-1][:center + 1]}:
        for site in range(len(free)):
            yield mirror(free[:site] + free[site + 1:])
        for site in range(len(free) + 1):
            for bit in "01":
                yield mirror(free[:site] + bit + free[site:])


def complete_endpoints(sequence, length):
    """Keep a fixed core and optimize up to seven spins across the two ends."""
    for left_drop, right_drop in product(range(3), repeat=2):
        core = sequence[left_drop:len(sequence) - right_drop]
        missing = length - len(core)
        if not 0 <= missing <= 7:
            continue
        for bits in product("01", repeat=missing):
            padding = "".join(bits)
            for prefix in range(missing + 1):
                yield padding[:prefix] + core + padding[prefix:]


class Campaign:
    def __init__(self, options):
        self.options = options
        self.random = random.Random(options.seed_rng)
        self.baseline = {int(length): int(value) for length, value, *_ in rows(BASELINE)
                         if value.isdecimal()}
        self.pools = defaultdict(dict)
        self.best = {}
        self.visits = Counter()
        self.records = {}
        self.pending = deque()
        self.structural = set()
        self.fringe = set()
        self.written = []
        self.batches = 0

    def add(self, sequence, value):
        length = len(sequence)
        if length not in self.baseline:
            return
        if value < self.baseline[length] and sequence not in self.records:
            self.records[sequence] = value
            self.written.append((length, value, sequence))
            self.pending.append(sequence)
            if length not in TARGETS and any(abs(length - target) <= 2 for target in TARGETS):
                self.fringe.add(length)
        if length not in self.best or value < self.best[length]:
            self.best[length] = value

        self.add_to_pool(sequence, value, "full")
        if length % 2 and length >= 3:
            from_left = skewed(sequence)
            if from_left == sequence:
                self.add_to_pool(sequence, value, "skew")
            else:
                from_right = skewed(sequence[::-1])[::-1]
                for projected in sorted({from_left, from_right}):
                    projected_value = energy(projected)
                    self.add_to_pool(projected, projected_value, "skew")
                    if projected_value < self.baseline[length]:
                        self.add(projected, projected_value)

    def add_to_pool(self, sequence, value, mode):
        length = len(sequence)
        pool = self.pools[length, mode]
        if len(pool) >= POOL_LIMIT and value > max(item[0] for item in pool.values()):
            return
        key = min(symmetries(sequence))
        if key in pool:
            return
        pool[key] = (value, sequence)
        if len(pool) > POOL_LIMIT:
            del pool[max(pool, key=lambda item: (pool[item][0], item))]

    def continue_from(self, sequence, structural=False, thorough=False):
        candidates = set(endpoint_variants(sequence))
        if structural:
            candidates.update(structural_variants(sequence, thorough))
            if self.options.focused and len(sequence) % 2:
                candidates.update(skew_continuations(sequence))
        for candidate in sorted(candidates):
            length = len(candidate)
            if length not in self.baseline:
                continue
            if length not in TARGETS and not any(abs(length - target) <= 2 for target in TARGETS):
                continue
            self.retain(candidate)

    def retain(self, candidate):
        length = len(candidate)
        value = energy(candidate)
        # Near-frontier variants are retained for the next GPU continuation.
        pool = self.pools[length, "full"]
        if (value < self.baseline[length] or len(pool) < POOL_LIMIT
                or value <= max(item[0] for item in pool.values())):
            self.add(candidate, value)

    def drain(self):
        while self.pending:
            sequence = self.pending.popleft()
            self.continue_from(sequence)
            # Intensify continuation around each new length leader, once per basin.
            length = len(sequence)
            signature = (length, min(symmetries(sequence)))
            if self.records[sequence] <= self.best[length] and signature not in self.structural:
                self.structural.add(signature)
                self.continue_from(sequence, structural=True)
        self.flush()

    def flush(self):
        if self.written:
            self.write(self.written)
            self.written.clear()

    @staticmethod
    def write(entries):
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        header = not OUTPUT.exists() or OUTPUT.stat().st_size == 0
        with OUTPUT.open("a", encoding="utf-8", newline="") as output:
            if header:
                output.write("# L\tE\tF\tseq01\n")
            for length, value, sequence in sorted(entries):
                output.write(f"{length}\t{value}\t{length * length / (2 * value):.12f}\t{sequence}\n")

    def initialize(self):
        if OUTPUT.exists():
            for length, value, _, sequence in rows(OUTPUT):
                length, value = int(length), int(value)
                if len(sequence) != length or energy(sequence) != value or value >= self.baseline[length]:
                    raise ValueError(f"invalid saved record at L={length}")
                self.records[sequence] = value
                self.pending.append(sequence)
                self.add(sequence, value)
        anchors = {}
        for length, value, _, _, _, sequence in rows(SEEDS):
            length, value = int(length), int(value)
            if length not in ANCHORS:
                continue
            if len(sequence) != length or energy(sequence) != value:
                raise ValueError(f"invalid baseline seed at L={length}")
            self.add(sequence, value)
            if length not in anchors or value < anchors[length][0]:
                anchors[length] = (value, sequence)
        for length, (_, sequence) in anchors.items():
            self.continue_from(sequence, structural=length in {451, 455, 528, 572, 573, 575, 577, 578},
                               thorough=length in {451, 455, 573, 575, 577, 578})
        if self.options.focused:
            for length, targets in ENDPOINT_TARGETS.items():
                sequence = min(self.pools[length, "full"].values())[1]
                for target in targets:
                    for candidate in sorted(set(complete_endpoints(sequence, target))):
                        self.retain(candidate)
        self.drain()
        if not OUTPUT.exists():
            self.write([])
        print(f"Loaded {len(anchors)} lengths, {len(self.records)} verified records", flush=True)

    def population(self, length, mode):
        ranked = sorted(self.pools[length, mode].values())
        if not ranked:
            raise RuntimeError(f"no seed population for L={length} ({mode})")
        anchor = int(ranked[0][1], 2)
        # Keep the strongest parents, and sample the remainder of the elite pool.
        extras = ranked[10:]
        selected = ranked[:10] + self.random.sample(extras, min(6, len(extras)))
        aligned = (min(symmetries(sequence), key=lambda bits: (bits ^ anchor).bit_count())
                   for _, sequence in selected)
        return [format(bits, f"0{length}b") for bits in aligned]

    def run_batch(self, length, mode, iterations, stall, seed_path):
        self.visits[length, mode] += 1
        rng_seed = self.random.getrandbits(32)
        seed_path.write_text("\n".join(self.population(length, mode)) + "\n", encoding="ascii")
        args = [str(HERE / "labs_gpu_mts.exe"), "--mode", mode, "--seed-file", str(seed_path),
                "--L", str(length), "--iters", str(iterations), "--stall-limit", str(stall),
                "--seed-rng", str(rng_seed), "--blocks", str(self.options.blocks),
                "--top", "24", "--record-below", str(self.baseline[length])]
        if self.options.focused:
            args.append("--focused-starts")
        started = time.monotonic()
        completed = subprocess.run(args, capture_output=True, text=True, check=False,
                                   timeout=90, cwd=HERE)
        if completed.returncode:
            raise RuntimeError(f"CUDA search failed for {length}/{mode}: {completed.stderr}")
        verified = {}
        for line in completed.stdout.splitlines():
            kind, out_length, value, _, sequence = line.split("\t")
            value = int(value)
            if kind not in {"record", "elite"} or int(out_length) != length or len(sequence) != length:
                raise ValueError("invalid CUDA output row")
            if kind == "record" and value >= self.baseline[length]:
                raise ValueError("CUDA record falls outside the requested energy cutoff")
            if sequence not in verified:
                verified[sequence] = energy(sequence)
            if verified[sequence] != value:
                raise ValueError(f"independent energy verification failed for {length}/{mode}")
        previous = self.best[length]
        record_count = len(self.records)
        for sequence, value in sorted(verified.items(), key=lambda item: (item[1], item[0])):
            self.add(sequence, value)
        self.flush()
        self.drain()
        self.batches += 1
        print(f"batch={self.batches} {completed.stderr.strip()} seed={rng_seed} "
              f"iters={iterations} stall={stall} E={previous}->{self.best[length]} "
              f"new={len(self.records) - record_count} wall={time.monotonic() - started:.2f}s",
              flush=True)

    @staticmethod
    def pairs(group):
        return [(length, mode) for length in group
                for mode in (("full", "skew") if length % 2 else ("full",))]

    def run(self):
        started = time.monotonic()
        deadline = started + self.options.seconds
        self.initialize()
        groups = [self.pairs(group) for group in (FOCUS_GROUPS if self.options.focused else GROUPS)]
        with tempfile.TemporaryDirectory(prefix="campaign_", dir=HERE) as temporary:
            seed_path = Path(temporary) / "seeds.txt"
            for menu in zip_longest(*groups):
                for pair in menu:
                    if time.monotonic() >= deadline:
                        return self.summarize(started)
                    if pair is not None:
                        self.run_batch(*pair, 360, 32, seed_path)

            # Assign more sustained rounds to A while revisiting B and C throughout the run.
            tickets = (0, 1, 0, 2, 0, 1, 0, 2, 0, 0)
            position = 0
            while time.monotonic() < deadline:
                group_index = tickets[position % len(tickets)]
                menu = groups[group_index]
                if self.fringe and position % 13 == 12:
                    menu = [pair for pair in self.pairs(sorted(self.fringe)) if pair in self.pools]
                position += 1
                def priority(pair):
                    length, _ = pair
                    visits = self.visits[pair]
                    if group_index == 0 and length in {578, 579, 580}:
                        visits *= 0.6
                    if group_index == 1 and length in {452, 453, 454, 455}:
                        visits *= 0.65
                    return visits
                length, mode = min(menu, key=priority)
                visit = self.visits[length, mode]
                iterations = (680, 1120, 1440)[visit % 3]
                stall = (22, 47, 86, 36, 66)[visit % 5]
                self.run_batch(length, mode, iterations, stall, seed_path)
        self.summarize(started)

    def summarize(self, started):
        print(f"Campaign complete after {time.monotonic() - started:.1f}s "
              f"with {self.batches} batches and {len(self.records)} distinct verified sequences",
              flush=True)
        best = {}
        for sequence, value in self.records.items():
            length = len(sequence)
            best[length] = min(value, best.get(length, value))
        for length, value in sorted(best.items()):
            old = self.baseline[length]
            old_factor = length * length / (2 * old)
            factor = length * length / (2 * value)
            milestones = ", ".join(f"F>{threshold}" for threshold in (7, 8)
                                   if 2 * threshold * value < length * length <= 2 * threshold * old)
            print(f"L={length} E={old}->{value} delta_E={value - old:+d} "
                  f"F={old_factor:.8f}->{factor:.8f} delta_F={factor - old_factor:+.8f} "
                  f"{milestones}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=540)
    parser.add_argument("--seed-rng", type=int, default=20261205)
    parser.add_argument("--blocks", type=int, default=408)
    parser.add_argument("--focused", action="store_true",
                        help="revisit frontier and soft lengths with systematic two-flip starts")
    options = parser.parse_args()
    if options.seconds <= 0 or not 1 <= options.blocks <= 4096:
        parser.error("seconds must be positive and blocks must be in 1..4096")
    Campaign(options).run()


if __name__ == "__main__":
    main()
