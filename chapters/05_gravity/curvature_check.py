"""Checks of the section on curvature in the contacts of frames of chapter 5: python3 curvature_check.py (two minutes).

A contact lies halfway between two frames. Three frames meet at an edge and four at a corner, so that the frames are the
vertices of tetrahedra (Delaunay), and there is one distance for each contact.

1  The metric from the numbers of couples across six pieces of a surface.
2  How the areas of the contacts change with a deformation of the metric, by its wavelength.
3  The rotation of a spin around three of the 120 dodecahedra of a three-sphere.
4  The number of couples across the boundary of a ball of frames, on a three-sphere and in flat space.
5  The couples that a body takes from the boundary of a ball.
6  The numbers of couples together with the energy in each frame.
7  The action of a network at rest with a lapse for each frame, from its four-simplices.
"""
import itertools
from math import acos, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.sparse import csc_matrix, diags, vstack
from scipy.sparse.linalg import eigsh
from scipy.spatial import ConvexHull, Delaunay, cKDTree

held = []
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
REST = [(2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1)]


def check(what, ok):
    held.append(bool(ok))
    print(f"  check {len(held)} " + ("holds: " if ok else "FAILS: ") + what, flush=True)


# ---------------------------------------------------------------- tetrahedra from their six lengths
def corners(l):
    """places of the four corners for lengths l[:, 6] in the order PAIRS; complex lengths are allowed"""
    a, b, c, d, e, f = [l[:, i] ** 2 for i in range(6)]                  # 01 02 03 12 13 23, squared
    p = np.zeros((len(l), 4, 3), l.dtype)
    x1 = np.sqrt(a)
    x2 = (a + b - d) / (2 * x1)
    y2 = np.sqrt(b - x2**2)
    x3 = (a + c - e) / (2 * x1)
    y3 = ((b + c - f) / 2 - x2 * x3) / y2
    p[:, 1, 0], p[:, 2, 0], p[:, 2, 1] = x1, x2, y2
    p[:, 3, 0], p[:, 3, 1], p[:, 3, 2] = x3, y3, np.sqrt(c - x3**2 - y3**2)
    return p


def dot(a, b):
    return (a * b).sum(-1)


def center(p, idx):
    """the place at equal distance from the corners idx (three or four), in their plane or space"""
    e = np.stack([p[:, i] - p[:, idx[0]] for i in idx[1:]], 1)
    g = np.einsum("nij,nkj->nik", e, e)
    w = np.linalg.solve(g, (np.einsum("nii->ni", g) / 2)[..., None])[..., 0]
    return p[:, idx[0]] + np.einsum("ni,nij->nj", w, e)


def shares(l):
    """the part of each of the six contacts that lies in the tetrahedron (with its sign), and the dihedral angle at each edge"""
    p = corners(l)
    mid = center(p, (0, 1, 2, 3))
    area = np.zeros(l.shape, l.dtype)
    angle = np.zeros(l.shape)
    for n, ((i, j), (k, m)) in enumerate(zip(PAIRS, REST)):
        o = (p[:, i] + p[:, j]) / 2
        u = (p[:, j] - p[:, i]) / l[:, n, None]
        a, b, c = center(p, (i, j, k)) - o, mid - o, center(p, (i, j, m)) - o
        s = np.sign(dot(u, np.cross(p[:, k] - o, p[:, m] - o)).real)
        area[:, n] = s * dot(u, np.cross(a, b) + np.cross(b, c)) / 2
        v, w = p[:, k] - o, p[:, m] - o
        v, w = v - dot(v, u)[:, None] * u, w - dot(w, u)[:, None] * u
        angle[:, n] = np.arccos(np.clip((dot(v, w) / np.sqrt(dot(v, v) * dot(w, w))).real, -1, 1))
    return area, angle


class Network:
    """frames, the tetrahedra between them, and one number for each contact"""

    def __init__(self, tets, contact, vectors=None, middles=None):
        self.tets, self.contact, self.vectors, self.middles = tets, contact, vectors, middles
        self.contacts = contact.max() + 1

    def areas(self, l):
        a, _ = shares(l[self.contact])
        return np.bincount(self.contact.ravel(), a.ravel(), self.contacts)

    def slope(self, l):
        """d(area of a contact)/d(distance), by a step into the imaginary"""
        own, step = l[self.contact].astype(complex), 1e-30
        r, c, v = [], [], []
        for n in range(6):
            moved = own.copy()
            moved[:, n] += 1j * step
            a, _ = shares(moved)
            r.append(self.contact.ravel())
            c.append(np.repeat(self.contact[:, n], 6))
            v.append(a.imag.ravel() / step)
        return csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(self.contacts,) * 2)

    def missing(self, l):
        _, angle = shares(l[self.contact])
        return 2 * pi - np.bincount(self.contact.ravel(), angle.ravel(), self.contacts)

    def bends(self, l, h=1e-6):
        """d(deficit angle)/d(distance), by differences"""
        r, c, v = [], [], []
        for n in range(6):
            up, down = l[self.contact], l[self.contact]
            up[:, n] += h
            down[:, n] -= h
            r.append(self.contact.ravel())
            c.append(np.repeat(self.contact[:, n], 6))
            v.append((shares(down)[1] - shares(up)[1]).ravel() / 2 / h)
        return csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(self.contacts,) * 2)


def number(edges):
    """numbers the contacts; edges is an integer array whose last axis is a key"""
    flat = edges.reshape(-1, edges.shape[-1])
    keys, first, inverse = np.unique(flat, axis=0, return_index=True, return_inverse=True)
    return keys, first, inverse.reshape(edges.shape[:-1])


# ---------------------------------------------------------------- networks
def flat_network(frames, seed, turns=25):
    """frames in a periodic box of the volume 'frames', moved to the center of the region that is nearest to them"""
    rng = np.random.default_rng(seed)
    box = frames ** (1 / 3)
    x = rng.uniform(0, box, (frames, 3))
    probe = rng.uniform(0, box, (400 * frames, 3))
    for _ in range(turns):
        near = cKDTree(x, boxsize=box).query(probe)[1]
        off = (probe - x[near] + box / 2) % box - box / 2
        x = (x + np.stack([np.bincount(near, off[:, i], frames) for i in range(3)], 1) / np.bincount(near, minlength=frames)[:, None]) % box
    shift = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    images = (x[None] + box * shift[:, None]).reshape(-1, 3)
    who, cell = np.tile(np.arange(frames), 27), np.repeat(shift, frames, 0)
    keep = ((images > -0.5 * box) & (images < 1.5 * box)).all(1)
    images, who, cell = images[keep], who[keep], cell[keep]
    tets = np.sort(Delaunay(images).simplices, 1)
    first = np.array([sorted(range(4), key=lambda i: who[t[i]])[0] for t in tets])   # one image of each: its lowest frame in the box
    tets = tets[(cell[tets[np.arange(len(tets)), first]] == 0).all(1)]
    ends = np.array([[(t[i], t[j]) for i, j in PAIRS] for t in tets])
    a, b = who[ends[..., 0]], who[ends[..., 1]]
    way = cell[ends[..., 1]] - cell[ends[..., 0]]
    turn = a > b
    way[turn] *= -1
    a, b = np.where(turn, b, a), np.where(turn, a, b)
    keys, _, contact = number(np.concatenate([a[..., None], b[..., None], way], -1))
    vectors = x[keys[:, 1]] + box * keys[:, 2:] - x[keys[:, 0]]
    net = Network(who[tets], contact, vectors, x[keys[:, 0]] + vectors / 2)
    net.ends, net.box, net.frames, net.places = keys[:, :2], box, frames, x
    return net


def round_network(places=None, frames=0, seed=0, turns=25):
    """frames on a three-sphere of the radius 1, and the areas of the contacts there"""
    rng = np.random.default_rng(seed)
    x = places
    if x is None:
        x = rng.normal(size=(frames, 4))
        x /= np.linalg.norm(x, axis=1)[:, None]
        probe = rng.normal(size=(400 * frames, 4))
        probe /= np.linalg.norm(probe, axis=1)[:, None]
        for _ in range(turns):
            near = cKDTree(x).query(probe)[1]
            x = np.stack([np.bincount(near, probe[:, i], frames) for i in range(4)], 1)
            x /= np.linalg.norm(x, axis=1)[:, None]
    tets = np.sort(ConvexHull(x).simplices, 1)
    ends = np.array([[(t[i], t[j]) for i, j in PAIRS] for t in tets])
    keys, _, contact = number(ends)
    net = Network(tets, contact)
    net.ends, net.frames, net.places = keys, len(x), x

    def middle(idx):
        g = np.einsum("nij,nkj->nik", x[tets[:, idx]], x[tets[:, idx]])
        c = np.einsum("ni,nij->nj", np.linalg.solve(g, np.ones((len(tets), len(idx), 1)))[..., 0], x[tets[:, idx]])
        return c / np.linalg.norm(c, axis=1)[:, None]

    whole = middle([0, 1, 2, 3])
    area = np.zeros((len(tets), 6))
    for n, ((i, j), (k, m)) in enumerate(zip(PAIRS, REST)):
        o, u = middle([i, j]), x[tets[:, j]] - x[tets[:, i]]
        u /= np.linalg.norm(u, axis=1)[:, None]
        a, c = middle([i, j, k]), middle([i, j, m])

        def triangle(p, q, r):                                          # area of a triangle on the round contact, with its sign
            return 2 * np.arctan2(np.linalg.det(np.stack([p, q, r, u], 1)), 1 + dot(p, q) + dot(q, r) + dot(r, p))

        s = np.sign(np.linalg.det(np.stack([o, x[tets[:, k]], x[tets[:, m]], u], 1)))
        area[:, n] = s * (triangle(o, a, whole) + triangle(o, whole, c))
    net.true_areas = np.bincount(contact.ravel(), area.ravel(), net.contacts)
    return net


# ================================================================ 1
print("1. The metric from numbers of couples, Eq. (couplemetric)")
rng = np.random.default_rng(1)
ways = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], float)
worst = 0
for _ in range(1000):
    m = rng.normal(size=(3, 3))
    g = m @ m.T + 0.1 * np.eye(3)
    n = np.sqrt(np.einsum("ei,ij,ej->e", ways, np.linalg.det(g) * np.linalg.inv(g), ways))      # areas of unit pieces with these normals
    c = np.diag(n[:3] ** 2)
    for v, (i, j) in zip(n[3:], ((0, 1), (0, 2), (1, 2))):
        c[i, j] = c[j, i] = (v**2 - n[i] ** 2 - n[j] ** 2) / 2
    worst = max(worst, np.abs(sqrt(np.linalg.det(c)) * np.linalg.inv(c) - g).max() / np.abs(g).max())
print(f"   1000 metrics drawn at random, each recovered from the numbers across six pieces: relative error at most {worst:.0e}")
check("the numbers of couples across six pieces of different orientation determine the metric", worst < 1e-9)

# ================================================================ 2
print("2. Change of the areas of the contacts with a deformation, flat random networks; lengths in units of the cube root of the volume of a frame")
PATTERNS = [np.outer(a, b) + np.outer(b, a) for i, a in enumerate(np.eye(3)) for b in np.eye(3)[i:]]
gauss, weight = np.polynomial.legendre.leggauss(8)
flat, zero, wide, of_wave = {}, [], [], []
for n in (216, 512, 1000):
    net = flat[n] = flat_network(n, 1)
    l = net.l = np.linalg.norm(net.vectors, axis=1)
    d = net.d = net.vectors / l[:, None]
    net.j = net.slope(l)
    a = net.areas(l)
    radius = sqrt(a.sum() * 2 / n / 4 / pi)
    print(f"   {n:4d} frames, {net.contacts} contacts ({2 * net.contacts / n:.2f} for each frame), {len(net.tets)} corners; all areas positive: {(a > 0).all()}; "
          f"sum of distance times area over 3 times the volume {np.dot(l, a) / 3 / n:.9f}; a frame has the area 4 pi R^2 with R = {radius:.3f}; largest deficit angle {np.abs(net.missing(l)).max():.0e}")
    shells = {}
    for m in itertools.product(range(8), repeat=3):
        if 0 < sum(m):
            shells.setdefault(sum(i * i for i in m), []).append(np.array(m) * 2 * pi / net.box)
    rows = []
    for q in sorted(shells):
        k = sqrt(q) * 2 * pi / net.box
        if k > 5:
            break
        least, swell, waves = [], [], []
        for way in shells[q][:3]:
            phase = (np.exp(1j * (net.middles @ way)[:, None] + 0.5j * (net.vectors @ way)[:, None] * gauss) * weight / 2).sum(1)
            span = np.linalg.qr(np.stack([l * np.einsum("ei,ij,ej->e", d, p, d) / 2 * phase for p in PATTERNS], 1))[0]
            least.append(np.linalg.svd(net.j @ span, compute_uv=False)[-1])
            v = l * phase
            swell.append(((v.conj() @ (net.j @ v)) / (v.conj() @ v)).real)
            e1 = np.cross(way, np.eye(3)[np.argmin(np.abs(way))])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(way, e1) / np.linalg.norm(way)
            for p in (np.outer(e1, e1) - np.outer(e2, e2), np.outer(e1, e2) + np.outer(e2, e1)):
                v = l * np.einsum("ei,ij,ej->e", d, p, d) * phase
                waves.append(((v.conj() @ (net.j @ v)) / (v.conj() @ v)).real)
        rows.append((k, np.mean(least), np.mean(swell), np.mean(waves)))
    rows = np.array(rows)
    turn = np.argmax(rows[:, 2] < 0)
    k0 = rows[turn - 1, 0] + (rows[turn, 0] - rows[turn - 1, 0]) * rows[turn - 1, 2] / (rows[turn - 1, 2] - rows[turn, 2])
    zero.append(2 * pi / k0)
    wide.append(rows[rows[:, 0] < 1.5, 1].min())
    of_wave.append(rows[:, 3])
    print("        wavelength: smallest response among the six deformations, response to a dilation, to a transverse traceless wave:  " + ";  ".join(f"{2 * pi / r[0]:.1f}: {r[1]:.2f}, {r[2]:+.2f}, {r[3]:+.2f}" for r in rows[:: max(1, len(rows) // 7)]))
    print(f"        no response to a dilation with the wavelength {zero[-1]:.2f} ({zero[-1] / radius:.1f} R); smallest response for wavelengths above 4.2: {wide[-1]:.2f}")
check("for wavelengths above four times the distance of the frames the areas change with each of the six deformations of a metric", min(wide) > 0.3)
check("a dilation with the wavelength 2.7 hardly changes the areas, for networks of any size", max(abs(z - 2.72) for z in zero) < 0.05)

print(f"   response to a transverse traceless wave, at all wavelengths down to {2 * pi / 5:.2f}: from {min(w.min() for w in of_wave):.2f} to {max(w.max() for w in of_wave):.2f}")
check("the response to a transverse traceless wave does not vanish at any wavelength", max(w.max() for w in of_wave) < -0.3)

# ================================================================ 3
print("3. Rotation of a spin around three frames")
phi = (1 + sqrt(5)) / 2
pts = [np.array(p) * 1.0 for p in itertools.product((-0.5, 0.5), repeat=4)] + [s * np.eye(4)[i] for i in range(4) for s in (1, -1)]
for perm in itertools.permutations(range(4)):
    if sum(perm[i] > perm[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0:
        for s in itertools.product((-1, 1), repeat=3):
            v = np.array([s[0] * phi / 2, s[1] / 2, s[2] / (2 * phi), 0])
            pts.append(v[list(perm)])
net = round_network(np.array(pts))


def times(a, b):
    """product of two rotations as quaternions"""
    return np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def half(x, y):
    """the rotation from the frame at x to that at y: the square root of x^-1 y"""
    h = times(x * [1, -1, -1, -1], y) + [1, 0, 0, 0]
    return h / np.linalg.norm(h)


back = []
for t in net.tets:
    x, y, w = net.places[t[:3]]
    back.append(2 * np.degrees(np.arccos(min(1, abs(times(times(half(x, y), half(y, w)), half(w, x))[0])))))
print(f"   120 dodecahedra with {2 * net.contacts // 120} contacts each: rotation {np.mean(back):.3f} degrees (+- {np.std(back):.0e}); missing angle of three regular dodecahedra: {360 - 3 * np.degrees(2 * np.arctan(phi)):.3f}")
check("the rotation around three frames is the angle that is missing where they meet", abs(np.mean(back) - 360 + 3 * np.degrees(2 * np.arctan(phi))) < 1e-9)

# ================================================================ 4
print("4. Couples across the boundary of a ball of frames, 2000 frames")


def out_of_ball(net, areas, sizes, box=None):
    """mean area of the contacts between the m frames nearest to a frame and the rest"""
    tree = cKDTree(net.places, boxsize=box)
    order = tree.query(net.places[:400], max(sizes))[1]
    res = []
    for m in sizes:
        s = []
        for row in order:
            inside = np.zeros(net.frames, bool)
            inside[row[:m]] = True
            s.append(areas[inside[net.ends[:, 0]] != inside[net.ends[:, 1]]].sum())
        res.append((np.mean(s), np.std(s) / 20))
    return np.array(res)


sizes = (30, 100, 200, 300)
ball, plain = round_network(frames=2000, seed=4), flat_network(2000, 4)
unit = 2 * pi**2 / 2000
curved = out_of_ball(ball, ball.true_areas, sizes) / unit ** (2 / 3)
level = out_of_ball(plain, plain.areas(np.linalg.norm(plain.vectors, axis=1)), sizes, plain.box)
far = []
for m, c, f in zip(sizes, curved, level):
    r = brentq(lambda r: pi * (2 * r - np.sin(2 * r)) - m * unit, 1e-3, 3)
    true = np.sin(r) ** 2 / (3 * m * unit / 4 / pi) ** (2 / 3)
    err = c[0] / f[0] * sqrt((c[1] / c[0]) ** 2 + (f[1] / f[0]) ** 2)
    far.append(abs(c[0] / f[0] - true))
    print(f"   {m:3d} frames, radius {r:.2f}: number on the three-sphere over that in flat space {c[0] / f[0]:.4f} +- {err:.4f}, from the curvature {true:.4f}")

check("fewer couples cross the boundary of a ball in curved space, by the amount that follows from the curvature", max(far) < 0.012)

# ================================================================ 5
print("5. A body in a ball, from the metric of Schwarzschild at the same volume, Eq. (lostcouples)")
lost = []
for spread in (0.02, 1.0):
    for mass in (1e-4, 1e-5):
        inner = lambda x: mass * min((x / spread) ** 3, 1)
        volume = lambda r: 4 * pi / 3 * r**3 + 4 * pi * sum(quad(lambda x: x**2 * ((1 - 2 * inner(x) / x) ** -0.5 - 1), a, b, epsabs=1e-16, epsrel=1e-12)[0] for a, b in ((1e-12, min(spread, r)), (min(spread, r), r)) if b > a)
        r = brentq(lambda r: volume(r) - 4 * pi / 3, 0.9, 1.1, xtol=1e-15)
        lost.append(4 * pi * (1 - r**2) / 3 / mass)
print(f"   couples lost over E r = {lost[0]:.4f}, {lost[1]:.4f} for a small body in the middle (4 pi/3 = {4 * pi / 3:.4f}), "
      f"{lost[2]:.4f}, {lost[3]:.4f} for a uniform density (8 pi/15 = {8 * pi / 15:.4f})")
check("a body at the center takes 4 pi/3 E r couples, and one of uniform density 8 pi/15 E r", abs(lost[1] / (4 * pi / 3) - 1) < 2e-3 and abs(lost[3] / (8 * pi / 15) - 1) < 2e-3)

# ================================================================ 6
print("6. The areas of the contacts together with the curvature scalar in each frame, which is the energy in it")
both = []
for n in (216, 512, 1000, 2000):
    net = flat.get(n) or flat_network(n, 1)
    l = np.linalg.norm(net.vectors, axis=1)
    j = net.slope(l)
    ends = csc_matrix((np.full(2 * net.contacts, 0.5), (net.ends.T.ravel(), np.tile(np.arange(net.contacts), 2))), shape=(n, net.contacts))
    held_by = ends @ diags(l) @ net.bends(l)                                          # half the sum of l eps over the contacts of each frame
    low = [sqrt(max(eigsh((m.T @ m).tocsc(), k=1, sigma=-1e-7, return_eigenvectors=False)[0], 0)) for m in (j, vstack([j, held_by]).tocsc())]
    both.append(low)
    print(f"   {n:4d} frames: smallest response to a change of the distances {low[0]:.4f} for the areas alone, {low[1]:.3f} with the energy in each frame")
check("the numbers of couples and the energy in each frame determine every small deformation, at any wavelength", min(b[1] for b in both) > 0.1 and both[-1][1] > 0.7 * both[0][1])

# ================================================================ 7
print("7. The action of a network at rest with a lapse for each frame, Eqs. (frameaction) and (frameconstraint)")
rng = np.random.default_rng(1)
THREE = list(itertools.combinations(range(5), 3))


def four_simplices(sq):
    """areas of the ten triangles and the angles at them, for squared lengths sq[:, 5, 5]"""
    gram = (sq[:, 0, 1:, None] + sq[:, 0, None, 1:] - sq[:, 1:, 1:]) / 2
    inverse = np.linalg.inv(gram)
    grad = np.zeros((len(sq), 5, 5))
    grad[:, 1:, 1:] = inverse
    grad[:, 0, 1:] = grad[:, 1:, 0] = -inverse.sum(1)
    grad[:, 0, 0] = inverse.sum((1, 2))
    area, angle = [], []
    for t in THREE:
        i, j = [v for v in range(5) if v not in t]
        a, b, c = sq[:, t[0], t[1]], sq[:, t[0], t[2]], sq[:, t[1], t[2]]
        area.append(np.sqrt(2 * (a * b + b * c + c * a) - a * a - b * b - c * c) / 4)
        angle.append(np.arccos(-grad[:, i, j] / np.sqrt(grad[:, i, i] * grad[:, j, j])))
    return np.array(area).T, np.array(angle).T


def history_at_rest(net, l, clock, step):
    """sum of area times deficit angle over one step in time, over the step; the network goes round in time"""
    n = net.frames
    length2 = np.zeros((n, n))
    a, b = net.ends.T
    length2[a, b] = length2[b, a] = l**2
    corner, layer = [], []
    tets = np.sort(net.tets, 1)
    for i in range(4):                                                               # the prism over each tetrahedron in four simplices
        corner.append(np.concatenate([tets[:, : i + 1], tets[:, i:]], 1))
        layer.append(np.tile([0] * (i + 1) + [1] * (4 - i), (len(tets), 1)))
    corner, layer = np.concatenate(corner), np.concatenate(layer)
    u, v = corner[:, :, None], corner[:, None, :]
    apart = layer[:, :, None] != layer[:, None, :]
    sq = length2[u, v] + apart * clock[u] * clock[v] * step**2                       # flat in each prism, since the clock is linear in it
    area, angle = four_simplices(sq)
    key, size, turn = [], [], []
    for n3, t in enumerate(THREE):
        c, z = corner[:, t], layer[:, t]
        z = z - z.min(1)[:, None]                                                    # the same triangle one step later
        order = np.argsort(c * 2 + z, 1)
        key.append(np.take_along_axis(c * 2 + z, order, 1))
        size.append(area[:, n3])
        turn.append(angle[:, n3])
    _, first, which = np.unique(np.concatenate(key), axis=0, return_index=True, return_inverse=True)
    deficit = 2 * pi - np.bincount(which.ravel(), np.concatenate(turn))
    return (np.concatenate(size)[first] * deficit).sum() / step


rest = []


def bend_of_frames(net, l):
    return np.bincount(net.ends.ravel(), np.repeat(l * net.missing(l) / 2, 2), net.frames)


def even_places(which):
    """corners of a regular closed network: 5 frames with 3 tetrahedra at each line, 8 with 4, 120 with 5"""
    phi, pts = (1 + sqrt(5)) / 2, [s * np.eye(4)[i] for i in range(4) for s in (1.0, -1.0)]
    if which == 5:
        m = np.eye(5) - 0.2
        return m @ np.linalg.svd(m)[2][:4].T / sqrt(0.8)
    if which == 120:
        pts += [np.array(p) for p in itertools.product((-0.5, 0.5), repeat=4)]
        for perm in itertools.permutations(range(4)):
            if sum(perm[i] > perm[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0:
                pts += [np.array([a * phi / 2, b / 2, c / (2 * phi), 0])[list(perm)] for a, b, c in itertools.product((-1, 1), repeat=3)]
    return np.array(pts)


for frames_, unevenness in ((120, 0.0), (120, 0.08), (8, 0.15), (5, 0.15)):
    net = round_network(even_places(frames_))
    l = 1 + unevenness * rng.uniform(-1, 1, net.contacts)
    lapse = rng.uniform(0.5, 1.5, frames_)
    ratio = [history_at_rest(net, l, lapse, s) / (lapse * bend_of_frames(net, l)).sum() - 1 for s in (0.04, 0.02)]
    one = np.eye(frames_)[3] * 0.1
    slope = (history_at_rest(net, l, lapse + one, 0.01) - history_at_rest(net, l, lapse - one, 0.01)) / 0.2 / bend_of_frames(net, l)[3] - 1
    rest.append((abs(ratio[1]), abs(ratio[0]), abs(slope)))
    print(f"   {frames_} frames, deficit angles from {np.degrees(net.missing(l)).min():.0f} to {np.degrees(net.missing(l)).max():.0f} degrees: action from the four-simplices over Eq. (frameaction) = 1 {ratio[0]:+.1e} and 1 {ratio[1]:+.1e} for the time steps 0.04 and 0.02; derivative with the lapse of one frame: 1 {slope:+.1e}")
check("the lapse of a frame multiplies half the sum of distance times deficit angle over its contacts, for deficit angles of any size", all(a < 1e-3 and a < 0.3 * b and c < 1e-3 for a, b, c in rest))

print(f"\n{sum(held)} of {len(held)} checks held")
raise SystemExit(sum(held) != len(held))
