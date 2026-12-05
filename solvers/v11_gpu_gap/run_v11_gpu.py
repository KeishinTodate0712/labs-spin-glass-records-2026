#!/usr/bin/env python3
"""Run full-mode LABS GPU waves and keep exactly verified records."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from heapq import nsmallest
from itertools import product
from pathlib import Path
import random
import re
import subprocess
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GPU = ROOT / 'solvers/gpu_saw_pt/labs_gpu_v2.exe'
HOST = HERE / 'host_search.exe'
OUTPUT = ROOT / 'results/v11_gpu_gap_records.tsv'
GAP_A = (531, 540, 541, 542, 543, 544, 545, 555, 556)
GAP_B = (*range(621, 631), 602, 603, 604, 606, *range(608, 621))
NEIGHBORS = (536, 537, 538, 539, 546, 547, 554, 557, 558)
INVERT = str.maketrans('01', '10')


def rows(path):
    with path.open('rb') as stream:
        utf16 = stream.read(2) in (b'\xff\xfe', b'\xfe\xff')
    for line in path.read_text(encoding='utf-16' if utf16 else 'utf-8-sig').splitlines():
        fields = line.split()
        if fields and fields[0].isdigit() and fields[1].isdigit():
            yield int(fields[0]), int(fields[1]), fields[-1], fields


@cache
def masks(length):
    return tuple((1 << overlap) - 1 for overlap in range(length - 1, 0, -1))


def energy(bits):
    word = int(bits, 2)
    length = len(bits)
    return sum((length - lag - 2 * (((word >> lag) ^ word) & mask).bit_count()) ** 2
               for lag, mask in enumerate(masks(length), 1))


def rank(bits):
    return energy(bits), bits


@cache
def equivalences(length):
    return int('01' * (length // 2) + '0' * (length % 2), 2), (1 << length) - 1


def canonical(bits):
    alternate, complement = equivalences(len(bits))
    a, b = int(bits, 2), int(bits[::-1], 2)
    return min(x ^ y for x in (a, b, a ^ alternate, b ^ alternate) for y in (0, complement))


def distinct(seqs):
    seen = set()
    for bits in seqs:
        identifier = canonical(bits)
        if identifier not in seen:
            seen.add(identifier)
            yield bits


def host_outputs(length):
    return [path for path in (HERE / f'host_{length}.tsv', *HERE.glob(f'host_*_{length}.tsv'))
            if path.is_file()]


def completed_jobs(paths):
    pattern = re.compile(r'^job=\d+ round=(\d+) .* L=(\d+) mode=', re.MULTILINE)
    return {(int(length), int(round_no)) for path in paths
            for round_no, length in pattern.findall(path.read_text(encoding='ascii'))}


def end_edits(bits, length):
    gap = length - len(bits)
    if gap < 0:
        for offset in range(1 - gap):
            yield bits[offset:offset + length]
    elif gap > 0:
        for fill in product('01', repeat=gap):
            padding = ''.join(fill)
            for offset in range(gap + 1):
                yield padding[:offset] + bits + padding[offset:]
    else:
        yield bits


@cache
def rotations(length, prime, modified):
    residues = {i * i % prime for i in range(1, prime)}
    candidates = set()
    for fill in '01':
        period = fill + ''.join('1' if i in residues else '0' for i in range(1, prime))
        expanded = period * ((length + 4 * prime - 1) // prime + 1)
        if modified:
            phase = int(('0011' * ((len(expanded) + 3) // 4))[:len(expanded)], 2)
            expanded = f'{int(expanded, 2) ^ phase:0{len(expanded)}b}'
        limit = 2 * prime if modified else prime
        candidates.update(expanded[offset:offset + length] for offset in range(limit))
    return nsmallest(24, distinct(sorted(candidates)), key=rank)


def align(anchor, other):
    word = int(anchor, 2)
    alternate, complement = equivalences(len(anchor))
    forward, backward = int(other, 2), int(other[::-1], 2)
    choices = (x ^ mask for x in (forward, backward) for mask in
               (0, alternate, complement, alternate ^ complement))
    near = min(choices, key=lambda x: ((word ^ x).bit_count(), x))
    return f'{near:0{len(anchor)}b}'


def children(parents, rng, count):
    if len(parents) < 2:
        return
    length = len(parents[0])
    for trial in range(count):
        a = rng.choice(parents[:max(2, len(parents) // 2)])
        b = align(a, rng.choice(parents))
        left, right = sorted(rng.sample(range(1, length), 2))
        mode = trial % 4
        if mode == 0:
            child = a[:left] + b[left:]
        elif mode == 1:
            child = a[:left] + b[left:right] + a[right:]
        elif mode == 2:
            child = ''.join(x if rng.getrandbits(1) else y for x, y in zip(a, b))
        else:
            shift = rng.choice((-2, -1, 1, 2))
            block = a[left:right]
            child = a[:left] + block[shift:] + block[:shift] + a[right:]
        if trial % 7 < 3:
            pos = rng.randrange(length)
            child = child[:pos] + child[pos].translate(INVERT) + child[pos + 1:]
        yield child


class Campaign:
    def __init__(self, seed, seconds, host=HOST, write=True):
        self.rng = random.Random(seed)
        self.deadline = time.monotonic() + seconds
        self.host_binary = host
        self.baseline = {n: e for n, e, _, _ in rows(ROOT / 'data/audited_baseline_2026.tsv')}
        self.winners = {n: (e, bits) for n, e, bits, _ in rows(ROOT / 'data/new_records_verified.tsv')}
        self.algebra = defaultdict(list)
        self.standard_prime = {}
        self.known = defaultdict(dict)
        self.pool = defaultdict(dict)
        self.saved = defaultdict(dict)
        self.generated = set()
        self.job = 0
        self.best_seen = {}
        self.seed_cache = {}
        for n, e, bits, fields in rows(ROOT / 'solvers/audit_polish/character_final.tsv'):
            self.algebra[n].append((e, bits, fields[5]))
            if fields[2] == 'Legendre':
                self.standard_prime[n] = int(fields[3])
        for path in ('data/seeds_2026.tsv', 'solvers/audit_polish/enriched_seeds.tsv',
                     'solvers/midlength/mdayan8_latest.tsv', 'data/new_records_verified.tsv'):
            for n, e, bits, _ in rows(ROOT / path):
                if len(bits) == n and set(bits) <= {'0', '1'}:
                    self.known[n][bits] = e
        if OUTPUT.exists():
            for n, e, bits, _ in rows(OUTPUT):
                self.offer(n, bits, e)
        if write:
            self.flush()

    def offer(self, length, bits, claimed=None):
        if len(bits) != length or set(bits) - {'0', '1'}:
            raise ValueError(f'Invalid bit sequence for L={length}')
        value = self.pool[length].get(bits)
        if value is None:
            value = energy(bits)
            self.pool[length][bits] = value
        if claimed is not None and value != claimed:
            raise ValueError(f'Energy mismatch at {length}: {claimed} != {value}')
        if value < self.baseline[length]:
            self.saved[length][bits] = value
        if value < self.best_seen.get(length, float('inf')):
            self.best_seen[length] = value

    def consume(self, output):
        returned = []
        for line in output.splitlines():
            n, e, _, bits = line.split()
            self.offer(int(n), bits, int(e))
            returned.append(bits)
        return returned

    def flush(self):
        pending = HERE / 'records.pending.tsv'
        with pending.open('w', encoding='ascii', newline='\n') as stream:
            stream.write('# L\tE\tF\tseq01\n')
            for n, group in sorted(self.saved.items()):
                for bits, e in sorted(group.items(), key=lambda x: (x[1], x[0])):
                    stream.write(f'{n}\t{e}\t{n*n/(2*e):.12g}\t{bits}\n')
        for attempt in range(5):
            try:
                pending.replace(OUTPUT)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.08 * (attempt + 1))

    def host(self, operation, seqs):
        data = ''.join(f'{row}\n' for row in seqs)
        if not data:
            return []
        run = subprocess.run([str(self.host_binary), operation], input=data, text=True,
                             encoding='ascii', capture_output=True, check=True)
        return self.consume(run.stdout)

    def initial(self, length):
        if length in self.seed_cache:
            return self.seed_cache[length]
        algebra = sorted(self.algebra[length])
        priority = [bits for _, bits, modulation in algebra if modulation == 'N']
        if length in self.winners:
            priority.append(self.winners[length][1])
        priority.extend(bits for _, bits, _ in algebra)
        exact_known = sorted(self.known[length], key=self.known[length].get)
        priority.extend(exact_known[:6])
        parents = []
        source_lengths = set(range(length - 2, length + 3)) | set(NEIGHBORS)
        source_lengths.discard(length)
        for source in sorted(source_lengths):
            if source in self.winners:
                parents.append(self.winners[source][1])
            elif abs(source - length) <= 2:
                parents.extend(sorted(self.known[source], key=self.known[source].get)[:1])
                parents.extend(bits for _, bits, mod in self.algebra[source] if mod == 'N')
        candidates = []
        for parent in parents:
            if abs(len(parent) - length) <= 7:
                candidates.extend(end_edits(parent, length))
        if algebra:
            candidates.extend(rotations(length, self.standard_prime[length], False))
        primes = (263, 269, 271) if length < 568 else (293, 307, 311, 313)
        for prime in primes:
            if abs(length - 2 * prime) <= 45:
                candidates.extend(rotations(length, prime, True))
        for bits in candidates:
            self.offer(length, bits)
        group = self.pool[length]
        shortlist = nsmallest(112, distinct(candidates), key=lambda bits: (group[bits], bits))
        self.seed_cache[length] = priority, shortlist, parents
        return self.seed_cache[length]

    def prepare(self, length):
        extras = host_outputs(length)
        carry = HERE / f'gpu_archive_{length}.tsv'
        cached = []
        for extra in [*extras, *([carry] if carry.is_file() else [])]:
            for n, e, bits, _ in rows(extra):
                self.offer(n, bits, e)
                cached.append(bits)
        if extras:
            priority = [bits for _, bits, _ in sorted(self.algebra[length])]
            if length in self.winners:
                priority.insert(0, self.winners[length][1])
            return priority, nsmallest(96, distinct(cached), key=rank)
        priority, shortlist, parents = self.initial(length)
        if length not in self.generated:
            adjacent = [b for b in distinct(parents) if 0 < abs(len(b) - length) <= 2]
            if length not in GAP_A and length not in GAP_B:
                adjacent = adjacent[:2]
            self.host('continue', (f'{length} {self.baseline[length]} {bits}' for bits in adjacent))
            self.host('polish', list(distinct([*priority, *shortlist[:10]])))
            self.generated.add(length)
        return priority, shortlist

    def run(self, length, algorithm, seconds, round_no):
        if time.monotonic() + 0.5 >= self.deadline:
            return False
        priority, shortlist = self.prepare(length)
        group = self.pool[length]
        elites = list(distinct(sorted(group, key=lambda bits: (group[bits], bits))))[:36]
        parents = list(distinct([*elites[:16], *priority[:12], *shortlist[:12]]))
        offspring = sorted(set(children(parents, self.rng, 60)), key=rank)
        for bits in offspring:
            self.offer(length, bits)
        polished = self.host('polish', offspring[:12])
        seeds = list(distinct([*elites[:12], *priority, *polished, *elites[12:], *shortlist, *offspring]))[:132]
        if not seeds:
            raise RuntimeError(f'No seeds available for L={length}')
        path = HERE / 'active_seeds.txt'
        path.write_text('\n'.join(seeds) + '\n', encoding='ascii')
        remaining = self.deadline - time.monotonic()
        if remaining <= 0.25:
            self.flush()
            return False
        options = ['--algo', algorithm, '--mode', 'full', '--L', str(length),
                   '--seed-file', str(path), '--seconds', str(min(seconds, remaining)),
                   '--blocks', '408', '--topk', '16', '--threads', '128',
                   '--rng-seed', str(self.rng.getrandbits(63))]
        if algorithm == 'pt':
            profile = (round_no // 3) % 3
            options += ['--temp-min', str((28, 48, 70)[profile]),
                        '--temp-max', str((245, 360, 520)[profile]), '--batch-steps', '96']
        else:
            profile = (round_no // 3 + round_no % 3) % 3
            options += ['--min-t', str((4, 6, 3)[profile]), '--max-t', str((18, 29, 12)[profile]),
                        '--kick', str((4, 5, 3)[profile]), '--stall', str((200, 280, 120)[profile]),
                        '--batch-steps', '64']
        finished = subprocess.run([str(GPU), *options], capture_output=True, text=True,
                                  encoding='ascii', check=True)
        raw = self.consume(finished.stdout)
        refined = self.host('polish', raw)
        carry = HERE / f'gpu_archive_{length}.tsv'
        with carry.open('w', encoding='ascii', newline='\n') as stream:
            for bits in distinct([*raw, *refined, *elites]):
                e = group[bits]
                stream.write(f'{length}\t{e}\t{length*length/(2*e):.12g}\t{bits}\n')
        self.flush()
        self.job += 1
        best = self.best_seen[length]
        ref = self.winners.get(length, (self.baseline[length], ''))[0]
        print(f'job={self.job} round={round_no} seeds={len(seeds)} best={best} '
              f'delta_audit={best - self.baseline[length]:+d} delta_v1={best - ref:+d} '
              f'{finished.stderr.strip()}', flush=True)
        return True


def host_wave(length, seed, host, mode):
    campaign = Campaign(seed, 3600, host, write=False)
    priority, shortlist, parents = campaign.initial(length)
    threshold = campaign.baseline[length]
    adjacent = [bits for bits in distinct(parents) if 0 < abs(len(bits) - length) <= 2]
    if length not in GAP_A and length not in GAP_B:
        adjacent = adjacent[:2]
    near = campaign.host('continue', (f'{length} {threshold} {bits}' for bits in adjacent))
    cached = []
    for extra in host_outputs(length):
        for n, e, bits, _ in rows(extra):
            campaign.offer(n, bits, e)
            cached.append(bits)
    if length in GAP_A and not cached:
        # Larger gaps use a two-edit beam from the nearest requested winner
        # on each side, keeping three exact-ranked continuations per step.
        remote = sorted([p for p in distinct(parents) if 2 < abs(len(p) - length) <= 7],
                        key=lambda p: abs(len(p) - length))
        for direction in (-1, 1):
            parent = next((p for p in remote if (len(p) - length) * direction > 0), None)
            if parent is None:
                continue
            beam = [parent]
            source = len(parent)
            while source != length and beam:
                source += max(-2, min(2, length - source))
                found = campaign.host('continue', (f'{source} {campaign.baseline[source]} {b}' for b in beam))
                beam = nsmallest(3, distinct(found), key=rank)
            near.extend(beam)
    incumbents = campaign.saved[length]
    ranked = nsmallest(20, distinct([*incumbents, *cached, *priority, *shortlist, *near]), key=rank)
    polished = campaign.host('polish', ranked)
    roots = nsmallest(5, distinct([*ranked, *polished]), key=rank)
    if mode == 'character':
        candidates = campaign.host(mode, [f'{length} {threshold}'])
    elif mode == 'splice':
        donors = list(distinct([*ranked, *priority, *shortlist[:24]]))
        candidates = campaign.host(mode, (f'{threshold} {root} {align(root, donor)}'
                                   for root in roots[:3] for donor in donors if root != donor))
    else:
        candidates = campaign.host(mode, (f'{threshold} {bits}' for bits in roots))
    campaign.host('polish', list(nsmallest(24, distinct(candidates), key=rank)))
    seen = campaign.pool[length]
    out = HERE / f'host_{mode}_{length}.tsv'
    temp = HERE / f'host_{mode}_{length}.pending.tsv'
    best = sorted(seen, key=lambda b: (seen[b], b))
    selected = set(best[:64]) | {b for b in best if seen[b] < threshold}
    with temp.open('w', encoding='ascii', newline='\n') as stream:
        for bits in best:
            if bits in selected:
                e = seen[bits]
                stream.write(f'{length}\t{e}\t{length*length/(2*e):.12g}\t{bits}\n')
    temp.replace(out)
    print(f'host-{mode} L={length} E={seen[best[0]]} delta_audit={seen[best[0]] - threshold:+d}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', type=float, default=795, help='Overall campaign seconds')
    parser.add_argument('--seed', type=int, default=110026)
    parser.add_argument('--scale', type=float, default=1, help='Multiply individual GPU job budgets')
    parser.add_argument('--lengths', type=int, nargs='+', help='Restrict the target lengths')
    parser.add_argument('--rounds', type=int, default=9)
    parser.add_argument('--start-round', type=int, default=0)
    parser.add_argument('--length-major', action='store_true', help='Run each length through all rounds before moving on')
    parser.add_argument('--resume-log', type=Path, nargs='+', default=[], help='Skip jobs completed in these logs')
    parser.add_argument('--skip-winner-saw', action='store_true', help='Reserve SAW time for lengths without a v1 winner')
    parser.add_argument('--host', type=Path, default=HOST)
    parser.add_argument('--host-wave', choices=('structure', 'tilt', 'block', 'character', 'splice', 'elastic'))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--merge-host', action='store_true')
    args = parser.parse_args()
    if args.budget <= 0 or args.scale <= 0 or not 0 <= args.start_round < args.rounds:
        parser.error('Invalid budget, duration scale, or round range')
    host = args.host.resolve()
    if not host.is_file() and not args.merge_host:
        parser.error(f'Build the host search first: {host}')
    campaign = Campaign(args.seed, args.budget, host, write=not args.host_wave)
    group_c = tuple(n for n in sorted(campaign.winners) if 528 <= n <= 607)
    targets = (*GAP_A, *GAP_B, *group_c)
    targets = tuple(n for n in targets if not args.lengths or n in args.lengths)
    if args.host_wave:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(lambda n: host_wave(n, args.seed, host, args.host_wave), targets))
        return
    if args.merge_host:
        for length in targets:
            for path in host_outputs(length):
                for n, e, bits, _ in rows(path):
                    campaign.offer(n, bits, e)
        campaign.flush()
        return
    wave_range = range(args.start_round, args.rounds)
    if args.length_major:
        jobs = ((n, round_no) for n in targets for round_no in wave_range)
    else:
        jobs = ((n, round_no) for round_no in wave_range for n in targets)
    completed = completed_jobs(args.resume_log)
    for n, round_no in jobs:
        if (n, round_no) in completed:
            continue
        algo = ('pt', 'rtabu', 'saw')[round_no % 3]
        if algo == 'saw' and n in group_c and args.skip_winner_saw:
            continue
        duration = 4.4 if n in GAP_A else 3.0 if n in GAP_B else 1.25
        if algo == 'saw':
            duration *= 0.76
        if not campaign.run(n, algo, args.scale * duration, round_no):
            return


if __name__ == '__main__':
    main()
