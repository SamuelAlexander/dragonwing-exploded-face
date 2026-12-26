"""Decide once which point becomes which: the 468 travellers keep their number through every figure.

    .venv/bin/python tools/assign.py data/sample-gaze [frame]     -> web/assign.json

Uses one frontal frame. Each step is an optimal assignment (shortest total travel), so points do not cross
for no reason. Only this bookkeeping is ours; every position comes from the models, frame by frame.
"""
import json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa

d, fr = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
L = json.load(open(d + "/layout.json")); raw = open(d + "/records.bin", "rb").read()
def get(name):
    f = next(f for f in L["fields"] if f["name"] == name)
    return np.frombuffer(raw, "<f4" if f["dtype"] == "f32" else "u1", int(np.prod(f["shape"])), fr * L["stride"] + f["offset"]).reshape(f["shape"]).astype(float)

mesh, p68, eyes = get("mesh")[:, :2], get("p68"), get("eyes")
c, s = mesh.mean(0), np.ptp(mesh[:, 1])
n = 468

def sample(polys, pts, n):
    """n points spread evenly along polylines (index lists into pts; closed when first == last). -> a, b, u, chains"""
    seg = [(p[i], p[i + 1], k) for k, p in enumerate(polys) for i in range(len(p) - 1)]
    length = np.array([sum(np.linalg.norm(pts[a] - pts[b]) for a, b, kk in seg if kk == k) for k in range(len(polys))])
    cnt = np.maximum(np.floor(length / length.sum() * n).astype(int), 3)
    while cnt.sum() < n: cnt[np.argmax(length / cnt)] += 1
    while cnt.sum() > n: cnt[np.argmin(length / cnt)] -= 1
    out, chains = [], []
    for k, p in enumerate(polys):
        q = pts[p]; e = np.linalg.norm(np.diff(q, axis=0), axis=1); cum = np.r_[0, np.cumsum(e)]
        closed = p[0] == p[-1]; m = cnt[k]
        t = np.linspace(0, cum[-1], m, endpoint=not closed)
        i = np.clip(np.searchsorted(cum, t, "right") - 1, 0, len(e) - 1)
        chain = list(range(len(out), len(out) + m)); chains.append(chain + ([chain[0]] if closed else []))
        out += [(p[a], p[a + 1], float((tt - cum[a]) / e[a])) for a, tt in zip(i, t)]
    return out, chains

def pos(smp, pts): return np.array([pts[a] * (1 - u) + pts[b] * u for a, b, u in smp])
def match(A, B):
    """index into B for each row of A"""
    r, k = lsa(((A[:, None] - B[None]) ** 2).sum(-1)); return k
def norm(p): return (p - p.min(0)) / np.ptp(p, axis=0)
def edges(chains, inv): return [[int(inv[a]), int(inv[b])] for ch in chains for a, b in zip(ch, ch[1:])]
R = lambda a, b: list(range(a, b + 1))

polys68 = [R(0, 16), R(17, 21), R(22, 26), R(27, 30), R(31, 35), R(36, 41) + [36], R(42, 47) + [42], R(48, 59) + [48], R(60, 67) + [60]]
s68, ch68 = sample(polys68, p68, n)
k68 = match(mesh, pos(s68, p68)); inv68 = np.argsort(k68)

E = eyes.reshape(-1, 2)
polysE = [R(0, 15) + [0], R(16, 31) + [16], R(34, 49) + [34], R(50, 65) + [50]]
sE, chE = sample(polysE, E, n)
pe = pos(sE, E); 
right = np.array([a < 34 for a, _, _ in sE])
# his right eye takes the half of the mesh on its side; each half is matched within its own box
order = np.argsort(mesh[:, 0]); half = np.zeros(n, bool); half[order[:right.sum()]] = True
kE = np.zeros(n, int)
for h in (half, ~half):
    t = np.flatnonzero(right if h is half else ~right)
    kE[h] = t[match(norm(mesh[h]), norm(pe[t]))]
invE = np.argsort(kE)

# numbers: 16 rows of 8. Each cell takes 3 or 4 points.
cells = np.array([(x / 7, y / 15) for y in range(16) for x in range(8)])
slots = np.r_[np.repeat(np.arange(128), 3), np.linspace(0, 127, n - 384).round().astype(int)]
kN = slots[match(norm(mesh), cells[slots])]

# outline: a string that breaks into pieces, and each piece bends into a landmark line. Along the string, from his right
# shoulder over the head: jaw (chin to ear), brow, eye, nose, mouth, eye, brow, jaw (ear to chin).
jaw = ch68[0]; mid = len(jaw) // 2
pieces = [jaw[:mid][::-1], ch68[1], ch68[5][:-1], ch68[3], ch68[4], ch68[7][:-1], ch68[8][:-1], ch68[6][:-1], ch68[2], jaw[mid:]]
seq = [int(inv68[j]) for p in pieces for j in p]
arc = np.zeros(n); arc[seq] = (np.arange(n) + .5) / n
piece = np.zeros(n, int)
for k, p in enumerate(pieces): piece[[int(inv68[j]) for j in p]] = k

tri, vt = [], None
for ln in open("web/mesh_topology.obj"):
    if ln.startswith("f "): tri.append([int(x.split("/")[0]) - 1 for x in ln.split()[1:]])
me = sorted({tuple(sorted((t[i], t[(i + 1) % 3]))) for t in tri for i in range(3)})
near68 = [int(np.argmin(((mesh - p) ** 2).sum(1))) for p in p68]
json.dump({
    "arc": arc.round(5).tolist(), "piece": piece.tolist(), "outEdges": [[int(a), int(b)] for a, b in zip(seq[:-1], seq[1:])],
    "p68": [[int(s68[k][0]), int(s68[k][1]), round(s68[k][2], 4)] for k in k68], "p68Edges": edges(ch68, inv68), "poly68": polys68,
    "eyes": [[int(sE[k][0]), int(sE[k][1]), round(sE[k][2], 4)] for k in kE], "eyesEdges": edges(chE, invE),
    "num": kN.tolist(), "tris": tri, "meshEdges": [list(map(int, e)) for e in me], "near68": near68}, open("web/assign.json", "w"))
print("mesh edges", len(me), "68 edges", len(ch68), "cells used", len(set(kN.tolist())), "mean travel mesh to 68", np.linalg.norm(mesh - pos(s68, p68)[k68], axis=1).mean() / s)
