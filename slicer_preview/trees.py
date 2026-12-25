"""Tree supports (Cura style) for implicit parts: many small tips that merge into thicker branches on the way down, steer round
the part and stand on the plate as trunks (user, 2026-12-24: a branch rooted on a wall of the part never comes off), cross-braced
to each other and lightly tied to the part. Only small patches (< SMALL mm2) get thin needles onto a nearby wall, fine tips both ends.

    plan(solid, bounds, ...) -> dict(segs=[x0, y0, z0, x1, y1, z1, r0, r1], stats)       y is up; solid(x (1, W), y, z (H, 1))
    stamp(mask, x, y, z, segs)                                                          draws the branches into one layer

Routing, from the top layer down on a coarse grid: `cost[l]` = steps still needed from each free position to somewhere a branch
may end (built bottom-up, so a branch never walks into a dead end: Cura's avoidance volumes). Every branch moves at most
tan(LEAN) sideways per mm; it heads for the nearest branch it can merge with, else down the cost field.
"""
import math
import numpy as np
from scipy import ndimage

H = 0.3                                      # planning grid, mm
STEP = 3                                     # layers of that grid per routing level (0.9 mm)
LEAN = 42.0                                  # deg from vertical
TIP_R, TIP_DIG, HEAD_L = 0.22, 0.15, 1.8     # contact cone: tip radius, dug into the part, length down to the branch
R0, R_MAX, CLEAR = 0.5, 1.7, 1.15            # first branch radius, thickest trunk, gap to the part (1 mm wanted, user; + grid)
FOOT_R, END_R = 2.2, 0.4                     # plate foot; radius where a branch leans onto the part (snaps off)
MERGE = 22.0                                 # look for a partner within this distance
SMALL = 90.0                                 # overhang patches up to this area (mm2) get needles
NEEDLE_R, NEEDLE_TIP = 0.42, 0.25
T_MAX, GROW = 3.2, 0.022                     # free-standing trunk: thickest radius; growth per level (0.9 mm) once clear of the part
SWELL = 0.09                                 # a branch thickens by at most this much per level (0.9 mm): no collars
WIDE, TIGHT = 3.4, 3.0                       # passages narrower than WIDE (axis to part, mm) cost up to TIGHT extra per level: branches
                                             # turn off early and go round an edge at full thickness instead of squeezing past it (user)
STAND = 2.6                                  # trunks keep this much further from the part, so their feet fit
BRACE_DY, BRACE_R, BRACE_MAX = 16.0, 0.7, 46.0        # trunk to trunk, 45 deg
TIE_DY, TIE_MAX = 28.0, 13.0                 # trunk to part, fine tip at the part
PAD = 16.0                                   # room round the part for trunks


def sample(solid, b):
    x0, x1, y0, y1, z0, z1 = b
    pad = PAD
    xs = np.arange(x0 - pad + H / 2, x1 + pad, H); zs = np.arange(z0 - pad + H / 2, z1 + pad, H); ys = np.arange(y0 + H / 2, y1, H)
    v = np.zeros((len(ys), len(zs), len(xs)), bool)
    for i, y in enumerate(ys):
        v[i] = np.broadcast_to(solid(xs[None, :], float(y), zs[:, None]), v.shape[1:])
    return xs, ys, zs, v


def contacts(v, gap, min_span=2.4):
    """Farthest-point samples on every overhang until no spot is more than gap (mm) from a tip or from supported resin."""
    pts = []
    for i in range(1, len(v)):
        below = ndimage.binary_dilation(v[i - 1], np.ones((3, 3)))
        o = v[i] & ~below
        if not o.any():
            continue
        lab, n = ndimage.label(o, np.ones((3, 3)))
        for k, sl in enumerate(ndimage.find_objects(lab), 1):
            sl = tuple(slice(max(q.start - 8, 0), q.stop + 8) for q in sl)
            m = lab[sl] == k
            held = v[i][sl] & below[sl]                                # resin of this layer that already stands on something
            d = ndimage.distance_transform_edt(~held) * H if held.any() else np.full(m.shape, 1e3)
            if d[m].max() < min_span / 2:                              # narrow: bridges by itself
                continue
            inside = ndimage.distance_transform_edt(v[i][sl]) * H
            zz, xx = np.nonzero(m); dd = d[zz, xx]; depth = np.minimum(inside[zz, xx], 0.9)
            while dd.max() > gap:
                j = int(np.argmax(np.where(dd > gap * .8, dd + 1.5 * depth, 0)))       # far from help, but not on a thin rim
                pts.append((i, zz[j] + sl[0].start, xx[j] + sl[1].start, m.sum() * H * H))
                dd = np.minimum(dd, np.hypot(zz - zz[j], xx - xx[j]) * H)
    return pts


def plan(solid, bounds, gap=3.4, anchor=None, block=None, log=print):
    xs, ys, zs, v = sample(solid, bounds)
    pts = contacts(v, gap)
    L = len(ys) // STEP + 1
    move = STEP * H * math.tan(math.radians(LEAN)) / H                 # px per level
    rad = int(math.ceil(move)); q = np.arange(-rad, rad + 1)
    disc = (q[:, None] ** 2 + q[None, :] ** 2) <= move ** 2 + .3
    lev = np.stack([v[l * STEP:(l + 1) * STEP].any(0) if l * STEP < len(v) else np.zeros(v.shape[1:], bool) for l in range(L)])
    if block is not None:                                               # block(x, y, z): where branches may not go besides the part
        lev |= np.stack([np.broadcast_to(block(xs[None, :], float(ys[min(l * STEP, len(ys) - 1)]), zs[:, None]), v.shape[1:]) for l in range(L)])
    raw = np.stack([ndimage.distance_transform_edt(~a).astype(np.float32) * H if a.any() else np.full(a.shape, 99., np.float32) for a in lev])
    e_ = lev.copy(); e_[1:] |= lev[:-1]; e_[2:] |= lev[:-2]; lev = e_       # an edge up to 1.8 mm below counts too (not above: the tips' ceiling)
    lev = np.stack([ndimage.binary_fill_holes(a) for a in lev])        # never thread a trunk through a hole: it could not come out
    dist = np.stack([ndimage.distance_transform_edt(~a).astype(np.float32) * H if a.any() else np.full(a.shape, 99., np.float32) for a in lev])
    # where a branch may lean onto the part: beside a patch of really solid wall
    body = np.zeros_like(lev)
    for l in range(L):
        a, c = max(l * STEP - 3, 0), min((l + 1) * STEP + 3, len(v))
        if a < c:
            full = v[a:c].mean(0) > .85
            if anchor is not None:
                full = full & anchor(xs[None, :], ys[min(l * STEP, len(ys) - 1)], zs[:, None])
            body[l] = ndimage.binary_opening(full, np.ones((3, 3)))
    reach = R_MAX + CLEAR + .7               # wide enough that a full-grown trunk, held off by its clearance, still finds the wall
    near = np.stack([ndimage.distance_transform_edt(~a) * H < reach if a.any() else a for a in body])
    need = R0 + CLEAR + .1
    BIG = 1e6
    cost = np.full(lev.shape, BIG, np.float32)
    cost[0][dist[0] > need] = 0
    free = np.ones(cost.shape[1:], bool)
    for l in range(1, L):
        # one step per level until straight below is clear all the way to the plate: pulls branches out from over the part early
        free = free & (dist[l - 1] > T_MAX + STAND)
        c = ndimage.minimum_filter(cost[l - 1], footprint=disc) + np.where(free, 0, 1) + TIGHT * np.clip((WIDE - dist[l]) / WIDE, 0, 1)
        c[dist[l] <= need] = BIG
        c[lev[l]] = BIG
        cost[l] = c
    byl = {}
    small = [p for p in pts if p[3] <= SMALL]
    for i, a, b, area in pts:
        if area <= SMALL:
            continue
        byl.setdefault(max((i * H - HEAD_L) / (STEP * H), 0) // 1, []).append((i, a, b))
    segs, needles, lost, live, path = [], [], [], [], {}
    clear = np.ones_like(lev)                # nothing of the part anywhere below, with room for a trunk
    for l in range(1, L):
        clear[l] = clear[l - 1] & (dist[l - 1] > T_MAX + 1.0)
    X = lambda j: xs[0] + j * H; Zz = lambda j: zs[0] + j * H; Yl = lambda l: ys[0] - H / 2 + l * STEP * H

    def ok(l, z, x, r):
        a, b = int(round(z)), int(round(x))
        return 0 <= a < cost.shape[1] and 0 <= b < cost.shape[2] and cost[l][a, b] < BIG and dist[l][a, b] > r + CLEAR
    ends = dict(plate=0)
    # Each branch is a chain of nodes, one per level, top down: [z, x, r] on the planning grid. A chain that meets a bigger one
    # ends there (into = that chain, level) and is drawn on, still at the lean angle, until its axis meets the trunk's axis.
    chains = []

    def at(field, l, z, x):
        a, b = int(round(z)), int(round(x))
        return field[l][a, b] if 0 <= a < field.shape[1] and 0 <= b < field.shape[2] else -1.0
    for l in range(L - 1, 0, -1):
        for i, a, b in byl.get(float(l), []):
            top = ys[0] - H / 2 + i * H
            if at(cost, l, a, b) < BIG and at(dist, l, a, b) > R0 + CLEAR and not lev[l + 1:max(i // STEP, l + 1), a, b].any():
                live.append(dict(l0=l, pts=[[float(a), float(b), R0]], n=1, want=R0, tip=(top + TIP_DIG, float(a), float(b)), into=None))
                chains.append(live[-1])
            else:                                                     # no room: straight needle onto whatever is below
                w = np.nonzero(v[:max(i - 2, 0), a, b])[0]
                y0 = ys[0] - H / 2 + (w[-1] + 1) * H - TIP_DIG if len(w) else ys[0] - H / 2
                if top - y0 < 25:
                    needles.append((X(b), top + TIP_DIG, Zz(a), X(b), y0, Zz(a)))
                else:
                    small.append((i, a, b, 0.0))                      # nothing close below: a leaning needle to the nearest wall
        P = np.array([c['pts'][-1][:2] for c in live]).reshape(-1, 2); keep = []
        for k, c in enumerate(live):
            z, x, r = c['pts'][-1]; n = c['n']; a, b = int(round(z)), int(round(x))
            zz, xx = a + q[:, None] + 0 * q[None, :], b + q[None, :] + 0 * q[:, None]
            good = disc & (zz >= 0) & (zz < cost.shape[1]) & (xx >= 0) & (xx < cost.shape[2])
            zc, xc = zz.clip(0, cost.shape[1] - 1), xx.clip(0, cost.shape[2] - 1)
            cn = np.where(good, cost[l - 1][zc, xc], BIG); room = dist[l - 1][zc, xc] - CLEAR
            for q_ in (r, .92 * r, .84 * r, .7 * r, R0):             # thin down only as far as the passage needs
                w_ = np.where(room > q_, cn, BIG)
                if w_.min() < BIG:
                    break
            goal = None
            if len(P) > 1:
                d = np.hypot(P[:, 0] - z, P[:, 1] - x) * H; d[k] = 1e9; j = int(np.argmin(d))
                out = at(clear, l, z, x) > 0 and at(clear, l, *P[j]) > 0      # two trunks side by side in the open stay two (braced)
                if d[j] < MERGE and not (out and min(n, live[j]['n']) >= 8):
                    goal = (P[j] * live[j]['n'] + np.array([z, x]) * n) / (live[j]['n'] + n)
            if w_.min() >= BIG:
                w = np.nonzero(v[:l * STEP, a, b])[0]; y0 = ys[0] - H / 2 + (w[-1] + 1) * H - TIP_DIG if len(w) else ys[0] - H / 2
                lost.append((X(x), Yl(l), Zz(z), X(x), y0, Zz(z))); continue
            v0 = c['pts'][-2] if len(c['pts']) > 1 else [z, x]        # a little inertia: fewer kinks
            score = np.where(w_ < BIG, .9 * w_, BIG)
            if at(clear, l, z, x) > 0 and cost[l][a, b] <= 0:
                score = score + .5 * np.hypot(zz - z, xx - x)         # nothing below any more: straight down
            else:
                score = score + .06 * np.hypot(zz - 2 * z + v0[0], xx - 2 * x + v0[1])
            if goal is not None:
                score = score + (.55 if n < 8 else .3) * np.hypot(zz - goal[0], xx - goal[1])
            i0 = np.unravel_index(np.argmin(score), score.shape); nz, nx = float(zz[i0]), float(xx[i0])
            if at(clear, l - 1, nz, nx) > 0:
                c['want'] = min(c['want'] + GROW, T_MAX)              # out in the open: becomes a trunk
            nr = min(c['want'], r + SWELL, float(room[i0]))           # thickness changes gradually, and comes back after a squeeze
            c['next'] = [nz, nx, max(nr, R0)]; keep.append(c)
        # step down; a branch that touches a bigger one ends in it
        live = []; keep.sort(key=lambda c: -c['n']); done = set()
        for i, c in enumerate(keep):
            if id(c) in done:
                continue
            for e in keep[i + 1:]:
                if id(e) not in done and math.hypot(c['next'][0] - e['next'][0], c['next'][1] - e['next'][1]) * H < max(c['next'][2], e['next'][2]) + .35:
                    done.add(id(e)); e['pts'].append(e['next']); e['into'] = (c, l - 1)
                    c['want'] = min(math.hypot(c['want'], e['want']), max(R_MAX, c['want'], e['want'])); c['n'] += e['n']
            c['pts'].append(c['next']); live.append(c)
    for c in chains:                                                  # thin out ahead of a squeeze, not at it
        for t in range(len(c['pts']) - 2, -1, -1):
            c['pts'][t][2] = min(c['pts'][t][2], c['pts'][t + 1][2] + SWELL)
    pinched = 0
    for c in chains:                                                  # nodes clearly thinner than the branch already was above them
        m_ = np.maximum.accumulate([q_[2] for q_ in c['pts']]); pinched += int((np.array([q_[2] for q_ in c['pts']]) < .8 * m_).sum())
    # smooth the paths (ends stay), where the part leaves room
    for _ in range(12):
        for c in chains:
            p_ = c['pts']
            for t in range(1, len(p_) - 1):
                l = c['l0'] - t; nz, nx = ((p_[t - 1][m] + 2 * p_[t][m] + p_[t + 1][m]) / 4 for m in (0, 1))
                if at(dist, l, nz, nx) > p_[t][2] + CLEAR:
                    p_[t][0], p_[t][1] = nz, nx
    node = lambda c, l: c['pts'][min(max(c['l0'] - l, 0), len(c['pts']) - 1)]

    def follow(c, l):                                                 # the branch that carries c at level l
        while c['into'] and l < c['l0'] - len(c['pts']) + 1:
            c = c['into'][0]
        return c
    def depth(c):
        n = 0
        while c['into']:
            c = c['into'][0]; n += 1
        return n
    for c in sorted(chains, key=depth):                               # trunks first: a branch must aim at where its trunk ends up
        z, x, r = c['pts'][-1]; l = c['l0'] - len(c['pts']) + 1; own = len(c['pts']); line = [list(q_) for q_ in c['pts']]
        while c['into'] and l > 0:                                    # on into the trunk at the lean angle until the axes meet
            tz, tx, tr = node(follow(c['into'][0], l - 1), l - 1); d = math.hypot(tz - z, tx - x)
            if d < .3:
                break
            f = min(1.0, .8 * move / d); z, x, r = z + (tz - z) * f, x + (tx - x) * f, min(r, max(tr, R0)); line.append([z, x, r]); l -= 1
        if c['into']:                                                 # a branch thicker than its trunk tapers BEFORE the joint: no collar
            tr = node(follow(c['into'][0], c['l0'] - own + 1), c['l0'] - own + 1)[2]
            for t in range(len(line) - 1, -1, -1):
                line[t][2] = max(min(line[t][2], tr + SWELL * max(own - 1 - t, 0)), R0)
        k0 = max(own - 14, 1)
        for _ in range(40 if c['into'] else 0):                       # ease the bend into the joint over ~12 mm: no jog
            for t in range(k0, len(line) - 1):
                nz, nx = ((line[t - 1][m] + line[t + 1][m]) / 2 for m in (0, 1))
                if at(dist, max(c['l0'] - t, 0), nz, nx) > min(line[t][2] + CLEAR, at(dist, max(c['l0'] - t, 0), line[t][0], line[t][1])) - .01:
                    line[t][0], line[t][1] = nz, nx
        c['pts'] = line
        z, x, r = line[0]; l = c['l0']; t, a, b = c['tip']
        segs.append((X(b), t, Zz(a), X(x), Yl(l), Zz(z), TIP_R, r))
        for i, q_ in enumerate(line[1:], 1):
            segs.append((X(x), Yl(l), Zz(z), X(q_[1]), Yl(l - 1), Zz(q_[0]), r, q_[2])); z, x, r = q_; l -= 1
            if i < own:
                path.setdefault(l, []).append((X(x), Yl(l), Zz(z), r))
        if not c['into'] and l == 0:
            segs.append((X(x), Yl(0) + 2.0, Zz(z), X(x), Yl(0), Zz(z), r, min(max(FOOT_R, 2.0 * r), max(float(at(dist, 0, z, x)) - CLEAR, r)))); ends['plate'] += 1
    for x, t, z, _, b, _ in needles:
        m = min(HEAD_L, (t - b) / 2); w = min(.45, TIP_R + (t - b) * .06)
        segs += [(x, t, z, x, t - m, z, TIP_R, w), (x, t - m, z, x, b + m, z, w, w), (x, b + m, z, x, b, z, w, TIP_R)]
    # small patches: thin needles leaning onto the nearest solid wall, a fine tip at both ends
    for i, a, b, _ in small:
        l = max(i // STEP, 1); top = ys[0] - H / 2 + i * H; best = None
        for k in range(3, 26):
            if l - k < 1:
                break
            w = int(k * move); a0, b0 = max(a - w, 0), max(b - w, 0)
            t = np.argwhere((body[l - k] & body[l - k - 1])[a0:a + w + 1, b0:b + w + 1])
            for m in (t[np.argsort(np.hypot(t[:, 0] + a0 - a, t[:, 1] + b0 - b))[:40:8]] + [a0, b0]) if len(t) else []:
                if np.hypot(m[0] - a, m[1] - b) <= k * move and not any(
                        raw[min(int(l - k * f), L - 1)][int(a + (m[0] - a) * f), int(b + (m[1] - b) * f)] < .3 for f in (.2, .4, .6, .75)):
                    best = (k, m); break
            if best:
                break
        if best is None:
            lost.append((X(b), top, Zz(a), X(b), top, Zz(a))); continue
        k, m = best; p, e = np.array([X(b), top + TIP_DIG, Zz(a)]), np.array([X(m[1]), Yl(l - k), Zz(m[0])])
        ln = np.linalg.norm(p - e); u = (e - p) / ln; t = min(1.6, ln / 3); e = e + .1 * u
        segs += [(*p, *(p + t * u), TIP_R, NEEDLE_R), (*(p + t * u), *(e - t * u), NEEDLE_R, NEEDLE_R), (*(e - t * u), *e, NEEDLE_R, NEEDLE_TIP)]
        ends['needle'] = ends.get('needle', 0) + 1
    # braces: trunk to trunk at 45 deg, alternating; ties: trunk up to the part, 45 deg, fine tip
    hit = lambda p, e, c, f0=.12, f1=.88: any(dist[int(np.clip((q_[1] - ys[0]) / (STEP * H), 0, L - 1))][int((q_[2] - zs[0]) / H), int((q_[0] - xs[0]) / H)] < c
                                             for q_ in (p + (e - p) * f for f in np.linspace(f0, f1, 9)))
    lv = lambda y: int(round((y - Yl(0)) / (STEP * H))); nb = nt = 0
    for h_, y in enumerate(np.arange(Yl(0) + 8, Yl(L - 1), BRACE_DY)):
        P_ = [q_ for q_ in path.get(lv(y), []) if q_[3] > 1.0]
        for i in range(len(P_)):
            for j in sorted(range(len(P_)), key=lambda j: math.hypot(P_[i][0] - P_[j][0], P_[i][2] - P_[j][2]))[1:3]:
                if j < i and i in sorted(range(len(P_)), key=lambda t: math.hypot(P_[t][0] - P_[j][0], P_[t][2] - P_[j][2]))[1:3]:
                    continue
                d = math.hypot(P_[i][0] - P_[j][0], P_[i][2] - P_[j][2])
                up = path.get(lv(y + d), [])
                if not 4 < d < BRACE_MAX or not up:
                    continue
                lo, hi = (P_[i], P_[j]) if h_ % 2 else (P_[j], P_[i])
                q_ = min(up, key=lambda t: math.hypot(t[0] - hi[0], t[2] - hi[2]))
                p, e = np.array(lo[:3]), np.array(q_[:3])
                if math.hypot(p[0] - e[0], p[2] - e[2]) <= (e[1] - p[1]) * 1.15 and not hit(p, e, BRACE_R + CLEAR, 0, 1):
                    segs.append((*p, *e, BRACE_R, BRACE_R)); nb += 1
    for y in np.arange(Yl(0) + 20, Yl(L - 1) - 12, TIE_DY):
        for t in [q_ for q_ in path.get(lv(y), []) if q_[3] > 1.4]:
            a, b = (t[2] - zs[0]) / H, (t[0] - xs[0]) / H
            for k in range(3, int(TIE_MAX / (STEP * H)) + 1):
                l = lv(y) + k
                if l >= L - 1:
                    break
                w = int(k * STEP); g = np.argwhere(body[l][max(int(a) - w, 0):int(a) + w + 1, max(int(b) - w, 0):int(b) + w + 1])
                if len(g):
                    g = g + [max(int(a) - w, 0), max(int(b) - w, 0)]; m = g[np.argmin(np.hypot(g[:, 0] - a, g[:, 1] - b))]
                    p, e = np.array(t[:3]), np.array([X(m[1]), Yl(l), Zz(m[0])])
                    if np.hypot(p[0] - e[0], p[2] - e[2]) <= (e[1] - p[1]) and not hit(p, e, .55 + .8 * CLEAR, .1, .6):
                        u = (e - p) / np.linalg.norm(e - p); segs += [(*p, *(e - 1.6 * u), .55, .5), (*(e - 1.6 * u), *(e + .1 * u), .5, NEEDLE_TIP)]; nt += 1
                    break
    st = dict(pinched=pinched, braces=nb, ties=nt, tips=len(pts), needles=len(needles), unreachable=len(lost), **{f'ends_{k}': e for k, e in ends.items()})
    S = np.array(segs, float).reshape(-1, 8)
    if len(S):
        ln = np.linalg.norm(S[:, :3] - S[:, 3:6], axis=1); st['ml'] = round(float((math.pi / 3 * ln * (S[:, 6] ** 2 + S[:, 6] * S[:, 7] + S[:, 7] ** 2)).sum() / 1000), 1)
    log('trees:', st)
    return dict(segs=S, stats=st, lost=np.array(lost, float).reshape(-1, 6))


def stamp(m, x, y, z, segs):
    """OR the branches crossing height y into the layer mask m (H, W); x (1, W), z (H, 1) evenly spaced."""
    lo, hi = np.minimum(segs[:, 1], segs[:, 4]), np.maximum(segs[:, 1], segs[:, 4])
    x0, z0 = float(x[0, 0]), float(z[0, 0])
    dx = float(x[0, 1]) - x0; dz = float(z[1, 0]) - z0 if z.shape[0] > 1 else 1.0
    for a in segs[(lo <= y) & (y <= hi)]:
        t = (a[1] - y) / (a[1] - a[4]) if abs(a[1] - a[4]) > 1e-6 else 0.0
        c, d = a[0] + t * (a[3] - a[0]), a[2] + t * (a[5] - a[2]); r = a[6] + t * (a[7] - a[6])
        j0, j1 = max(int((c - r - x0) / dx), 0), min(int((c + r - x0) / dx) + 2, m.shape[1])
        i0, i1 = max(int((d - r - z0) / dz), 0), min(int((d + r - z0) / dz) + 2, m.shape[0])
        if i0 < i1 and j0 < j1:
            m[i0:i1, j0:j1] |= (x[:, j0:j1] - c) ** 2 + (z[i0:i1] - d) ** 2 <= r * r
    return m
