"""Futoshiki Blitz solver.

Bitmask domains (bit v-1 = value v) with cascading propagation:
  * singleton cells strip their value from row/column peers;
  * every inequality a < b prunes a below b's maximum and b above a's
    minimum, carrying bounds through empty cells;
  * hidden singles: a value that fits in only one cell of a row/column
    is placed there;
  * inequality chains bound each cell before search starts (a cell with
    a chain of k cells below it holds at least k+1, and dually above).
Search branches on the most constrained cell (MRV, degree tie-break).
Reads /input/<id>.in, writes /output/<id>.out (MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR override for local grading); stdin/stdout fallback.
"""
import os
import sys

LT = [0] * 12   # LT[v]: bits of values < v
GT = [0] * 12   # GT[v]: bits of values > v
for _v in range(12):
    LT[_v] = (1 << max(_v - 1, 0)) - 1 if _v else 0
    GT[_v] = 0x1FF & ~((1 << _v) - 1)


def solve_one(n, givens, ineqs):
    cells = n * n
    full = (1 << n) - 1
    dom = [full] * cells
    for i, g in enumerate(givens):
        if g:
            dom[i] = 1 << (g - 1)
    peers = []
    for r in range(n):
        for c in range(n):
            peers.append([r * n + k for k in range(n) if k != c] +
                         [k * n + c for k in range(n) if k != r])
    units = [[r * n + k for k in range(n)] for r in range(n)] + \
            [[k * n + c for k in range(n)] for c in range(n)]
    less = [[] for _ in range(cells)]     # less[i]: cells above i
    greater = [[] for _ in range(cells)]  # greater[i]: cells below i
    for a, b in ineqs:
        less[a].append(b)
        greater[b].append(a)
    degree = [len(less[i]) + len(greater[i]) for i in range(cells)]

    # Chain bounds: longest inequality chain below / above each cell.
    below = [-1] * cells
    above = [-1] * cells

    def chain(i, nxt, memo):
        if memo[i] < 0:
            memo[i] = 0
            for j in nxt[i]:
                memo[i] = max(memo[i], chain(j, nxt, memo) + 1)
        return memo[i]

    for i in range(cells):
        lo = chain(i, greater, below) + 1
        hi = n - chain(i, less, above)
        dom[i] &= GT[lo - 1] & LT[hi + 1] if hi < 9 else GT[lo - 1]

    cell_units = [(i // n, n + i % n) for i in range(cells)]

    def propagate(dom, stack):
        dirty = set(range(2 * n))
        while True:
            while stack:
                i = stack.pop()
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    keep = ~d
                    for p in peers[i]:
                        pd = dom[p]
                        if pd & d:
                            npd = pd & keep
                            if npd == 0:
                                return False
                            dom[p] = npd
                            stack.append(p)
                            dirty.update(cell_units[p])
                lo = (d & -d).bit_length()
                hi = d.bit_length()
                for b in less[i]:
                    bd = dom[b]
                    nbd = bd & GT[lo]
                    if nbd != bd:
                        if nbd == 0:
                            return False
                        dom[b] = nbd
                        stack.append(b)
                        dirty.update(cell_units[b])
                for a in greater[i]:
                    ad = dom[a]
                    nad = ad & LT[hi]
                    if nad != ad:
                        if nad == 0:
                            return False
                        dom[a] = nad
                        stack.append(a)
                        dirty.update(cell_units[a])
            # Hidden singles across rows and columns.
            placed = False
            scan = [units[u] for u in dirty]
            dirty.clear()
            for unit in scan:
                seen_once = 0
                seen_twice = 0
                for i in unit:
                    d = dom[i]
                    seen_twice |= seen_once & d
                    seen_once |= d
                singles = seen_once & ~seen_twice
                if singles & ~seen_once or seen_once != full:
                    return False
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                stack.append(i)
                                dirty.update(cell_units[i])
                                placed = True
                            break
            if not placed:
                return True

    def search(dom):
        best = -1
        best_key = None
        for i, d in enumerate(dom):
            s = d.bit_count()
            if s > 1:
                key = (s, -degree[i])
                if best_key is None or key < best_key:
                    best_key = key
                    best = i
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                got = search(child)
                if got is not None:
                    return got
        return None

    if not propagate(dom, list(range(cells))):
        return None
    return [d.bit_length() for d in search(dom)]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        if files:
            name = sorted(files)[0]
    except OSError:
        pass
    if name:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(out_lines) + "\n"
    if name:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
