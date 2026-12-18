#!/usr/bin/env python3
"""Futoshiki Blitz solver: bitmask CSP with queue-driven propagation.

Reads the batch from /input/<id>.in (or $MAKEFUN_INPUT_DIR), writes each
solved grid, N lines of N numbers, to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR).

Per cell the candidate set is a bitmask over 1..N. A work queue holds cells
whose candidates shrank; handling a cell:
  - a single value left removes that value from its row and column peers
  - each inequality pushes the other cell's bound (i < j trims j below j's
    own max against i's min, and i above j's max)
Search branches on the cell with the fewest candidates, values smallest
first, copying the mask grid so backtracking is a restore.
"""
import os


def solve_one(N, grid, ineqs):
    size = N * N
    full = (1 << N) - 1
    masks = [(1 << (v - 1)) if v else full for v in grid]

    # less[i]: cells j with i < j ; greater[i]: cells j with j < i
    less = [[] for _ in range(size)]
    greater = [[] for _ in range(size)]
    for a, b in ineqs:
        less[a].append(b)
        greater[b].append(a)

    def propagate(queue):
        while queue:
            i = queue.pop()
            m = masks[i]
            if m == 0:
                return False
            if m & (m - 1) == 0:
                v = m
                r, c = divmod(i, N)
                base = r * N
                for p in range(base, base + N):
                    if p != i and masks[p] & v:
                        masks[p] &= ~v
                        queue.append(p)
                for p in range(c, size, N):
                    if p != i and masks[p] & v:
                        masks[p] &= ~v
                        queue.append(p)
            lo = (m & -m).bit_length()          # i's smallest candidate value
            hi = m.bit_length()                 # i's largest candidate value
            for j in less[i]:
                # j > i: drop j's values <= min(i)
                nv = masks[j] & ~((1 << lo) - 1)
                if nv != masks[j]:
                    masks[j] = nv
                    queue.append(j)
            for j in greater[i]:
                # j < i: drop j's values >= max(i)
                nv = masks[j] & ((1 << (hi - 1)) - 1)
                if nv != masks[j]:
                    masks[j] = nv
                    queue.append(j)
        return True

    queue = list(range(size))
    if not propagate(queue):
        raise RuntimeError("unsolvable puzzle")

    def search():
        best = -1
        bestn = 99
        for i in range(size):
            m = masks[i]
            if m == 0:
                return False
            if m & (m - 1):
                n = bin(m).count("1")
                if n < bestn:
                    best = i
                    bestn = n
                    if n == 2:
                        break
        if best < 0:
            return True
        m = masks[best]
        save = masks[:]
        while m:
            v = m & -m
            masks[best] = v
            if propagate([best]) and search():
                return True
            masks[:] = save
            m ^= v
        return False

    if not search():
        raise RuntimeError("search failed")
    out = []
    for r in range(N):
        row = []
        for c in range(N):
            m = masks[r * N + c]
            if m & (m - 1):
                raise RuntimeError("cell undecided")
            row.append(str((m & -m).bit_length()))
        out.append(" ".join(row))
    return "\n".join(out)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    src = os.listdir(in_dir)[0]
    out_id = (src[:-3] + ".out") if src.endswith(".in") else src + ".out"
    data = open(os.path.join(in_dir, src), "r").read().split("\n")
    pos = 0
    T = int(data[pos]); pos += 1
    results = []
    for _ in range(T):
        N, K = map(int, data[pos].split()); pos += 1
        grid = []
        for r in range(N):
            grid.extend(map(int, data[pos].split())); pos += 1
        ineqs = []
        for _ in range(K):
            r1, c1, r2, c2 = map(int, data[pos].split()); pos += 1
            ineqs.append((r1 * N + c1, r2 * N + c2))
        results.append(solve_one(N, grid, ineqs))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_id), "w") as f:
        f.write("\n".join(results) + "\n")


if __name__ == "__main__":
    main()
