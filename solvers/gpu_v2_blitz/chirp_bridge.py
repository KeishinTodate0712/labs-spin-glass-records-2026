#!/usr/bin/env python3
"""Continue chirp seeds with unrestricted single-site insertion and deletion."""

from heapq import nsmallest
from pathlib import Path

import numpy as np

from refine_seeds import BATCH
from run_blitz import Campaign, GAPS, canonical, energy, skew


OUT = Path(__file__).with_name("bridge.tsv")
WIDTH = 24


def edit(bits, grow):
    if grow:
        for i in range(len(bits) + 1):
            yield bits[:i] + "0" + bits[i:]
            yield bits[:i] + "1" + bits[i:]
    else:
        yield bits[1:]
        for i in range(1, len(bits)):
            if bits[i] != bits[i - 1]:
                yield bits[:i] + bits[i + 1:]


def score(bits):
    width = len(bits[0])
    fft_size = 1 << (2 * width - 1).bit_length()
    rows = np.frombuffer("".join(bits).encode("ascii"), dtype=np.int8).reshape(-1, width)
    spectrum = np.fft.rfft(rows * 2 - 97, n=fft_size, axis=1)
    corr = np.fft.irfft(spectrum.real**2 + spectrum.imag**2, axis=1)
    sidelobes = np.rint(corr[:, 1:width]).astype(np.int32)
    return np.einsum("ij,ij->i", sidelobes, sidelobes)


def keep(candidates):
    candidates = sorted(set(candidates))
    top = []
    for i in range(0, len(candidates), BATCH):
        bits = candidates[i:i + BATCH]
        scores = score(bits)
        top.extend((int(scores[j]), bits[j]) for j in np.argsort(scores, kind="stable")[:3 * WIDTH])
    classes = set()
    selected = []
    for e, bits in nsmallest(8 * WIDTH, top):
        key = canonical(bits)
        if key not in classes:
            classes.add(key)
            selected.append((e, bits))
        if len(selected) == WIDTH:
            break
    return selected


def bridge(campaign, start, stop, mirrored):
    step = (2 if mirrored else 1) * (1 if start < stop else -1)
    seeds = campaign.best_pool(start, 5)
    if not seeds:
        return
    if mirrored:
        seeds = [skew(bits) for bits in seeds]
    for length in range(start + step, stop + step, step):
        if mirrored:
            candidates = (skew(left + "0" * (len(left) - 1)) for bits in seeds
                          for left in edit(bits[:len(bits) // 2 + 1], step > 0))
        else:
            candidates = (candidate for bits in seeds for candidate in edit(bits, step > 0))
        shortlist = keep(candidates)
        for claimed, bits in shortlist:
            measured = energy(bits)
            if claimed != measured:
                raise ValueError(f"L={length}: rounded E={claimed}, exact E={measured}")
            yield length, measured, bits
        seeds = [bits for _, bits in shortlist]


def main():
    campaign = Campaign(20261205, 24)
    paths = [(451, 455, True), (455, 451, True), (457, 453, True),
             (573, 581, True), (573, 581, False), (574, 581, False),
             (579, 573, False), (575, 589, True), (527, 545, True),
             (537, 545, False), (567, 539, True), (573, 541, True),
             (573, 587, False), (601, 620, False), (623, 602, False)]
    best = {}
    emitted = set()
    with OUT.open("w", encoding="ascii") as out:
        for start, stop, mirrored in paths:
            for length, e, bits in bridge(campaign, start, stop, mirrored):
                if bits in emitted:
                    continue
                out.write(f"{length}\t{e}\t{length * length / (2 * e):.12f}\t{bits}\n")
                emitted.add(bits)
                if e < best.get(length, float("inf")):
                    best[length] = e
                    if length in GAPS or e < campaign.base[length]:
                        print(f"{start}->{stop} skew={mirrored} L={length} E={e} "
                              f"base={campaign.base[length]}", flush=True)
            out.flush()


if __name__ == "__main__":
    main()
