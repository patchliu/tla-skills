"""Estimate BF16 NT tile footprint and tail waves. This is not a timing or legality model."""

import argparse
import json


def estimate(shape, tile, cores, slots=2):
    m, n, k = shape
    bm, bn, bk = tile
    if min(m, n, k, bm, bn, bk, cores, slots) < 1 or any(d % 16 for d in tile):
        raise ValueError("positive dimensions and 16-aligned tile sizes required")
    mt, nt, kt = ((d + b - 1) // b for d, b in zip(shape, tile))
    tasks = mt * nt
    waves = (tasks + cores - 1) // cores
    return dict(
        tile=tile,
        tasks=tasks,
        waves=waves,
        last_wave=tasks - (waves - 1) * cores,
        wave_fill=tasks / (waves * cores),
        useful_fraction_if_padded=m * n * k / (tasks * kt * bm * bn * bk),
        l1_bytes=slots * 2 * bk * (bm + bn),
        l0c_bytes=4 * bm * bn,
        tail=(m % bm, n % bn, k % bk),
        paired_k_eligible=(m % bm == 0 and n % bn == 0 and k % (2 * bk) == 0),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", nargs=3, type=int, metavar="DIM")
    p.add_argument("--cores", type=int, required=True, help="runtime Cube count")
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--tile", action="append", required=True, help="BM,BN,BK")
    a = p.parse_args()
    for value in a.tile:
        try:
            print(json.dumps(estimate(a.shape, tuple(map(int, value.split(","))), a.cores, a.slots)))
        except ValueError as exc:
            p.error(str(exc))


if __name__ == "__main__":
    main()
