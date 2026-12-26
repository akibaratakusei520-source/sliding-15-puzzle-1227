import base64
import heapq
import lzma
import os

# Additive disjoint pattern databases: four divisions of the 15 tiles into
# three groups of five, each read two ways (as-is and transposed), giving
# eight admissible bounds. table.txt holds, for every group, the pattern
# database value minus the group's Manhattan distance, indexed by the five
# tile positions packed in nibbles, LZMA-compressed and base85-encoded.
# The bound for a reading is the board's Manhattan distance plus the sum of
# its three group deltas; the search bound is the maximum over readings.
PARTITIONS = [
    [(1, 2, 5, 6, 3), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)],
    [(2, 3, 4, 7, 8), (1, 5, 6, 11, 12), (9, 10, 13, 14, 15)],
    [(1, 5, 9, 13, 2), (6, 10, 14, 3, 7), (11, 15, 4, 8, 12)],
    [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)],
]
TABLE_SIZE = 16 ** 5

NEIGH = []
for _b in range(16):
    _r, _c = divmod(_b, 4)
    _ns = []
    if _r > 0:
        _ns.append(_b - 4)
    if _r < 3:
        _ns.append(_b + 4)
    if _c > 0:
        _ns.append(_b - 1)
    if _c < 3:
        _ns.append(_b + 1)
    NEIGH.append(_ns)


def _transp(p):
    r, c = divmod(p, 4)
    return c * 4 + r


# MD[t][blank * 16 + n]: Manhattan change when tile t slides from n to blank.
MD = [[0] * 256 for _ in range(16)]
for _t in range(1, 16):
    _hr, _hc = divmod(_t - 1, 4)
    for _blank in range(16):
        for _n in range(16):
            MD[_t][_blank * 16 + _n] = (
                abs(_blank // 4 - _hr) + abs(_blank % 4 - _hc)
                - abs(_n // 4 - _hr) - abs(_n % 4 - _hc)
            )


def _load_readings():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        blob = lzma.decompress(base64.b85decode(b"".join(fh.read().split())))
    tables = [blob[i * TABLE_SIZE:(i + 1) * TABLE_SIZE] for i in range(12)]
    readings = []
    for part_index, groups in enumerate(PARTITIONS):
        group_tables = tables[part_index * 3:part_index * 3 + 3]
        for mode in (0, 1):
            pm = list(range(16)) if mode == 0 else [_transp(p) for p in range(16)]
            info = [None] * 16
            for g, tiles in enumerate(groups):
                for i, t in enumerate(tiles):
                    src = t if mode == 0 else _transp(t - 1) + 1
                    shift = 4 * i
                    kdelta = [((pm[blank] - pm[n]) << shift)
                              for blank in range(16) for n in range(16)]
                    info[src] = (g, kdelta, group_tables[g])
            readings.append((info, group_tables, pm, groups, mode))
    return readings


READINGS = _load_readings()
NR = len(READINGS)
INFOS = [r[0] for r in READINGS]
GOAL = 0
for _i in range(15):
    GOAL |= (_i + 1) << (4 * _i)


def solve(board_list):
    """Exact A* search; returns the fewest slides to solve the board."""
    pos = [0] * 16
    board = 0
    manh = 0
    for i, t in enumerate(board_list):
        pos[t] = i
        board |= t << (4 * i)
        if t:
            manh += abs(i // 4 - (t - 1) // 4) + abs(i % 4 - (t - 1) % 4)
    blank = pos[0]
    all_keys = []
    dsums = []
    for info, tables, pm, groups, mode in READINGS:
        keys = [0, 0, 0]
        for g, tiles in enumerate(groups):
            key = 0
            for i, t in enumerate(tiles):
                src = t if mode == 0 else _transp(t - 1) + 1
                key |= pm[pos[src]] << (4 * i)
            keys[g] = key
        all_keys.append(keys[0] | (keys[1] << 20) | (keys[2] << 40))
        dsums.append(tables[0][keys[0]] + tables[1][keys[1]] + tables[2][keys[2]])
    h0 = manh + max(dsums)
    start = (board, blank, 0, manh, all_keys, dsums)
    buckets = {(h0, 0): [start]}
    heap = [(h0, 0, 0)]
    best = {board: 0}
    best_get = best.get
    while True:
        while True:
            f, early, negg = heap[0]
            bucket = buckets.get((f, -negg))
            if bucket:
                break
            heapq.heappop(heap)
        board, blank, g, manh, all_keys, dsums = bucket.pop()
        if best_get(board, -1) != g:
            continue
        if board == GOAL:
            return g
        ng = g + 1
        for n in NEIGH[blank]:
            t = (board >> (4 * n)) & 15
            nb = board + (t << (4 * blank)) - (t << (4 * n))
            if ng >= best_get(nb, 10 ** 9):
                continue
            bn = blank * 16 + n
            nmanh = manh + MD[t][bn]
            new_keys = []
            new_dsums = []
            nd_max = -1
            for r in range(NR):
                gr, kdelta, tab = INFOS[r][t]
                packed = all_keys[r]
                sh = 20 * gr
                oldk = (packed >> sh) & 1048575
                kd = kdelta[bn]
                nk = oldk + kd
                nd = dsums[r] - tab[oldk] + tab[nk]
                new_keys.append(packed + (kd << sh))
                new_dsums.append(nd)
                if nd > nd_max:
                    nd_max = nd
            best[nb] = ng
            nf = ng + nmanh + nd_max
            key = (nf, ng)
            entry = (nb, n, ng, nmanh, new_keys, new_dsums)
            b = buckets.get(key)
            if b is None:
                buckets[key] = [entry]
                heapq.heappush(heap, (nf, 0 if ng <= 6 else 1, -ng))
            else:
                if not b:
                    heapq.heappush(heap, (nf, 0 if ng <= 6 else 1, -ng))
                b.append(entry)


def main():
    names = os.listdir("/input")
    name = names[0]
    with open(os.path.join("/input", name), "r", encoding="utf-8") as fh:
        nums = [int(x) for x in fh.read().split()]
    answers = []
    for i in range(0, len(nums) - 15, 16):
        answers.append(str(solve(nums[i:i + 16])))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
