#!/usr/bin/env python3
"""Explore simultaneous edits around low-energy GPU campaign seeds."""

from itertools import combinations
from pathlib import Path
import argparse

import numpy as np

from run_blitz import Campaign, GAPS, HEADLINES, ROOT, canonical, energy, fit_ends, skew


OUT = Path(__file__).with_name("neighborhood.tsv")
BATCH = 1024


class Neighborhood:
    def __init__(self, bits, mirrored):
        self.length = len(bits)
        self.size = self.length // 2 + 1 if mirrored else self.length
        self.base = np.frombuffer(bits.encode("ascii"), dtype=np.int8) * 2 - 97
        self.mirrored = mirrored
        self.fft_size = 1 << (2 * self.length - 1).bit_length()

    def apply(self, moves):
        rows = np.repeat(self.base[None, :], len(moves), axis=0)
        row = np.arange(len(moves))[:, None]
        rows[row, moves] *= -1
        if self.mirrored:
            mirror = self.length - 1 - moves
            rows[row, mirror] *= np.where(moves != mirror, -1, 1).astype(np.int8)
        return rows

    def measure(self, rows):
        sidelobes = self.correlations(rows)[:, 1:]
        return np.einsum("ij,ij->i", sidelobes, sidelobes)

    def correlations(self, rows):
        spectrum = np.fft.rfft(rows, n=self.fft_size, axis=1)
        corr = np.fft.irfft(spectrum.real**2 + spectrum.imag**2, axis=1)
        return np.rint(corr[:, :self.length]).astype(np.int32)

    @staticmethod
    def decode(row):
        return ((row + 97) // 2).tobytes().decode("ascii")

    def select(self, moves, count):
        candidates = []
        for first in range(0, len(moves), BATCH):
            rows = self.apply(moves[first:first + BATCH])
            scores = self.measure(rows)
            for index in np.argsort(scores, kind="stable")[:count]:
                bits = self.decode(rows[index])
                candidates.append((int(scores[index]), bits))
        return sorted(candidates)[:count]

    def search(self):
        singles = self.measure(self.apply(np.arange(self.size)[:, None]))
        sites = np.argsort(singles, kind="stable")
        for picks, count in ((sites[:76], 2), (sites[:42], 3), (sites[:26], 4)):
            yield from self.select(np.array(list(combinations(picks, count))), 5)
        # Enumerate whole end neighborhoods, including coordinated edits with poor single-flip scores.
        ends = list(range(7)) + list(range(self.size - 7, self.size))
        for count in range(1, len(ends) + 1):
            yield from self.select(np.array(list(combinations(ends, count))), 2)

    def interaction(self, first, second, target):
        members_first = [(first, np.ones(len(first), dtype=bool))]
        members_second = [(second, np.ones(len(second), dtype=bool))]
        if self.mirrored:
            reflected_first, reflected_second = self.length - 1 - first, self.length - 1 - second
            members_first.append((reflected_first, first != reflected_first))
            members_second.append((reflected_second, second != reflected_second))
        for i, valid_i in members_first:
            for j, valid_j in members_second:
                indexes = np.flatnonzero(valid_i & valid_j & (i != j))
                a, b = i[indexes], j[indexes]
                target[indexes, abs(a - b)] += 4 * self.base[a] * self.base[b]

    def block_table(self, sites, constant, linear):
        width = len(sites)
        first, second = np.triu_indices(width, k=1)
        terms = np.zeros((1 + width + len(first), self.length), dtype=np.float32)
        terms[0] = constant
        terms[1:1 + width] = linear[sites]
        self.interaction(sites[first], sites[second], terms[1 + width:])
        terms[:, 0] = 0
        gram = terms @ terms.T
        masks = 1 << np.arange(width)
        masks = np.concatenate(([0], masks, masks[first] | masks[second]))
        unions = masks[:, None] | masks
        table = np.bincount(unions.ravel(), gram.ravel(), minlength=1 << width).astype(np.int32)
        for step in 1 << np.arange(width):
            slab = table.reshape(-1, 2 * step)
            slab[:, step:] += slab[:, :step]
        return table

    def blocks(self, trials, rng):
        sites = np.arange(self.size)
        constant = self.correlations(self.base[None, :])[0]
        linear = self.correlations(self.apply(sites[:, None])) - constant
        single = self.measure(self.apply(sites[:, None]))
        base_energy = np.dot(constant[1:], constant[1:])
        preferred = np.argsort(single, kind="stable")[:20]
        width = min(self.size, 20)
        tried = set()
        for trial in range(trials):
            ranks = single.copy()
            if trial:
                anchor = rng.choice(preferred)
                paired = linear + linear[anchor] + constant
                self.interaction(np.full(self.size, anchor), sites, paired)
                pair_score = np.einsum("ij,ij->i", paired[:, 1:], paired[:, 1:])
                affinity = pair_score - single - single[anchor] + base_energy
                ranks += affinity + rng.integers(0, 80 + 55 * (trial % 10), size=self.size)
                ranks[anchor] = np.min(ranks) - 1
            block = np.sort(np.argsort(ranks, kind="stable")[:width])
            key = tuple(block)
            if key in tried:
                continue
            tried.add(key)
            table = self.block_table(block, constant, linear)
            for mask in np.argpartition(table, 5)[:5]:
                flips = block[(mask & (1 << np.arange(width))) != 0]
                yield int(table[mask]), self.decode(self.apply(flips[None, :])[0])


def find_roots(campaign, length, width):
    roots = campaign.best_pool(length, width)
    algebra = ROOT / f"solvers/legendre_escape/seeds_{length}.tsv"
    if algebra.exists():
        roots.extend(line.split()[-1] for line in algebra.read_text().splitlines()[:width])
    if not roots:
        return roots
    for nearby in range(length - 3, length + 4):
        if nearby == length:
            continue
        roots.extend(bits for seed in campaign.best_pool(nearby, 1) for bits in fit_ends(seed, length))
    order = sorted(set(roots), key=lambda bits: (energy(bits), bits))
    classes = set()
    unique = []
    for bits in order:
        key = canonical(bits)
        if key not in classes:
            classes.add(key)
            unique.append(bits)
            if len(unique) >= width:
                break
    return unique


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=(*HEADLINES, *GAPS))
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=0, help="Number of exact 20-site block searches per seed")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    campaign = Campaign(20261205, 24)
    emitted = set()
    rng = np.random.default_rng(20261205)
    with args.output.open("w", encoding="ascii") as out:
        for length in dict.fromkeys(args.lengths):
            roots = find_roots(campaign, length, args.width)
            results = []
            for bits in roots:
                results.append((energy(bits), bits))
                full = Neighborhood(bits, False)
                results.extend(full.blocks(args.blocks, rng) if args.blocks else full.search())
                if length % 2 and skew(bits) == bits:
                    mirrored = Neighborhood(bits, True)
                    results.extend(mirrored.blocks(args.blocks, rng) if args.blocks else mirrored.search())
            if not results:
                continue
            best, _ = min(results)
            print(f"L={length} E={best} base={campaign.base[length]}", flush=True)
            for claimed, bits in sorted(set(results))[:24]:
                if bits in emitted:
                    continue
                measured = energy(bits)
                if claimed != measured:
                    raise ValueError(f"L={length}: rounded E={claimed}, exact E={measured}")
                out.write(f"{length}\t{measured}\t{length*length/(2*measured):.12f}\t{bits}\n")
                emitted.add(bits)
            out.flush()


if __name__ == "__main__":
    main()
