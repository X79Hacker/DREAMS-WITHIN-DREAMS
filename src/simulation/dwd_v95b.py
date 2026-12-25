"""DWD V95b | Local sine segments versus quadratic Bezier, observed history.

Run beside the original V94a and V93a with their frozen dependencies.
  python dwd_v95b.py --self-test
  python dwd_v95b.py --smoke --episodes whban8 --frames 10 --budget 120
  python dwd_v95b.py --full --reference v94a_smoke_20261221_180444_004480

Each update only uses the previous serialized packet and fresh geometry.
The same geometry cap, chain construction, support checks, quantization,
splitting, and greedy selection apply. One- and two-harmonic variants change
packets by splitting sooner. Both one-term fits use scalar least squares.
The optimized quadratic uses the exact discrete derivative energy formula.
All original packets remain independently timed. Main timing comparison:
fourier_one vs quadratic_one. Repeated episodes on shared layouts are
exploratory. This experiment does not measure forecast accuracy or total RAM.
"""
import argparse
import csv
import hashlib
import json
import platform
import runpy
import struct
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


HERE = Path(__file__).resolve().parent
REF_FILE = next((HERE / name for name in
                 ('dwd_v94a.py', 'dwd_v94a(2).py', 'dwd_v94a(1).py')
                 if (HERE / name).is_file()), None)
require(REF_FILE is not None, 'Place this file next to your original dwd_v94a.py')
REF_SHA = 'f977541c8db13801a8fed738b18db3d33bb35f42f9b98fee74a7fef4df300a0b'
require(hashlib.sha256(REF_FILE.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == REF_SHA,
        'Unexpected V94a source. Use the unmodified V94a observed-history script.')
# Avoid registering an extra project module in the sealed V93a context.
ref = SimpleNamespace(**runpy.run_path(str(REF_FILE), run_name='reference94'))
EPS, STEP, EMPTY = ref.EPS, ref.STEP, ref.EMPTY
CAP = dict(fourier=6, quadratic=1, cubic=2, bspline=6)
ORIGINAL = tuple(CAP) + ('distance', 'polyline')
FAST = {'quadratic_one': 'quadratic'}
VARIANTS = ('fourier_one', 'fourier_two', 'fourier_qr')
METHODS = ('fourier', 'quadratic', 'quadratic_one') + VARIANTS
LIMITS = {'one': 1, 'two': 2}
HEADER = struct.Struct('<Hhh')
FREQ = np.arange(1, 7)
ZERO = np.empty(0, complex)
BUDGETS = (120, 256, 512)


def xy(z):
    return np.ascontiguousarray(z, dtype=np.complex128).view(np.float64).reshape(-1, 2)


def cm_unique(z, prior=False):
    """Lexicographically sorted integer pairs, with V94a's rounding."""
    v = np.rint(xy(z) * 100).astype(np.int64)
    if v.min() < -32768 or v.max() > 32767:
        if prior:
            # Decoded overshoot need not be a serialized endpoint.
            return np.unique(v, axis=0)
        raise ValueError('Point outside packet range')
    keys = np.unique((v[:, 0] + 32768) * 65536 + v[:, 1] + 32768)
    return np.column_stack(((keys >> 16) - 32768, (keys & 65535) - 32768))


def make_chains(cells):
    z = (cells[:, 0] + 1j * cells[:, 1]) * .01
    adj = cKDTree(cells).query_ball_point(cells, 7.5, return_sorted=True)
    # A full neighbour list is sorted by index. Keep the first nearest tie.
    unused = bytearray([1]) * len(z)
    out = []
    for i in range(len(z)):
        if not unused[i]:
            continue
        ids = []
        while i >= 0:
            ids.append(i)
            unused[i] = 0
            here, best, d = z[i], -1, np.inf
            for j in adj[i]:
                if unused[j]:
                    new = abs(z[j] - here)
                    if new < d:
                        best, d = j, new
            i = best
        out.append(z[ids])
    return sorted(out, key=lambda s: (-abs(np.diff(s)).sum(), -len(s), s[0].real, s[0].imag))


@lru_cache(maxsize=192)
def grid(n):
    return np.linspace(0, 1, n) if n > 1 else np.array([0.])


@lru_cache(maxsize=256)
def design(kind, k, n):
    return ref.basis(kind, k, grid(n))


def decode_record(kind, a, b, coef):
    k = len(coef)
    bound = abs(b - a)
    if k:
        if kind == 'fourier':
            bound += np.pi * np.sum(FREQ[:k] * abs(coef))
        elif kind == 'bspline':
            degree = min(3, k + 1)
            bound += 2 * degree * max(1, k + 2 - degree) * max(abs(coef))
        else:
            bound += 2 * (k + 1) * max(abs(coef))
    n = max(1, int(np.ceil(bound / STEP))) + 1 if bound else 1
    t = grid(n) if n <= 512 else np.linspace(0, 1, n)
    z = a + (b - a) * t
    if k:
        mat = design(kind, k, n) if n <= 512 else ref.basis(kind, k, t)
        z += mat @ coef
    return z


def parse(p, kind):
    count, ox, oy = HEADER.unpack_from(p)
    at, records = 6, []
    for _ in range(count):
        start = at
        f = p[at]
        at += 1
        k = f & 15
        if f & 16:
            ax, ay = struct.unpack_from('<hh', p, at)
            at += 4
        else:
            dx, dy = struct.unpack_from('<bb', p, at)
            ax, ay = ox + dx, oy + dy
            at += 2
        a = complex(ax, ay) * .01
        if k == 15:
            z = np.array([a])
        else:
            require(k <= CAP[kind], 'Malformed curve order')
            if f & 32:
                bx, by = struct.unpack_from('<hh', p, at)
                at += 4
            else:
                dx, dy = struct.unpack_from('<bb', p, at)
                bx, by = ax + dx, ay + dy
                at += 2
            c = ZERO
            if k:
                v = np.frombuffer(p, '<i2' if f & 64 else 'i1', 2*k, at)
                at += v.nbytes
                c = (v[::2] + 1j * v[1::2]) * .01
            z = decode_record(kind, a, complex(bx, by) * .01, c)
        records.append((p[start:at], z))
    require(at == len(p), 'Invalid packet length')
    return records


def endpoint(x, y, ox, oy, bit):
    if -128 <= x-ox <= 127 and -128 <= y-oy <= 127:
        return 0, struct.pack('<bb', x-ox, y-oy)
    return bit, struct.pack('<hh', x, y)


def qr_prefixes(t, residual, cap):
    """A[:, :k] = Q[:, :k] @ R[:k, :k]. Never truncate a full LS solution."""
    full = ref.basis('fourier', cap, t)
    q, r = np.linalg.qr(full, mode='reduced')
    rhs = q.T @ residual
    # For triangular R the leading block of inv(R) is the inverse of
    # its leading block. Column-prefix sums therefore give every fitted
    # coefficient vector with one triangular inverse, including the changes
    # to low-order coefficients when another harmonic enters the model.
    try:
        ri = np.linalg.inv(r)
    except np.linalg.LinAlgError:
        ri = None
    unstable = (ri is None or not np.isfinite(ri).all() or
                np.linalg.norm(r) * np.linalg.norm(ri) >= 1e4)
    if not unstable:
        solutions = np.cumsum(ri * rhs, axis=1).T.copy()
        v = solutions.view(np.float64) * 100
        near_half = np.any(abs(abs(v - np.rint(v)) - .5) <= 1e-7, axis=1)
    for k in range(1, cap+1):
        if unstable or near_half[k-1]:
            yield np.linalg.lstsq(ref.basis('fourier', k, t), residual, rcond=1e-6)[0]
        else:
            yield solutions[k-1, :k]


def coefficients(kind, mode, chain, steps, cap):
    t = np.empty(len(chain))
    t[0] = 0
    np.cumsum(steps, out=t[1:])
    t /= t[-1]
    y = chain - chain[0] - (chain[-1] - chain[0]) * t
    if mode in LIMITS:
        # The endpoint residual is a complex vector. Both one-column
        # least-squares problems reduce to the same scalar projection.
        phi = np.sin(np.pi*t) if kind == 'fourier' else 2*t*(1-t)
        den = phi @ phi
        if den > 1e-14:
            u = (phi @ y)/den
        if den <= 1e-14 or min(abs(abs(x*100-round(x*100))-.5)
                               for x in (u.real, u.imag)) <= 1e-7:
            yield np.linalg.lstsq(ref.basis(kind, 1, t), y, rcond=1e-6)[0]
        else:
            yield np.array([u])
        if cap == 2:
            # Refit both columns together on irregular arc-length samples.
            yield np.linalg.lstsq(ref.basis(kind, 2, t), y, rcond=1e-6)[0]
    elif mode == 'qr':
        yield from qr_prefixes(t, y, cap)
    else:
        for k in range(1, cap+1):
            yield np.linalg.lstsq(ref.basis(kind, k, t), y, rcond=1e-6)[0]


def within_support(x, z, tree):
    """Both directed distances must pass on the quantized, decoded points."""
    y = xy(z)
    if len(x) * len(y) <= 16384:
        d = cdist(x, y, metric='euclidean')
        far = max(d.min(axis=0).max(), d.min(axis=1).max())
        if abs(far - EPS) > 1e-12:
            return far <= EPS
    if tree[0] is None:
        tree[0] = cKDTree(x)
    if tree[0].query(y, distance_upper_bound=EPS + 1e-12)[0].max() > EPS:
        return False
    return cKDTree(y).query(x, distance_upper_bound=EPS + 1e-12)[0].max() <= EPS


def fit(chain, origin, kind, mode, results):
    a, b = chain[0], chain[-1]
    ax, ay = round(float(a.real * 100)), round(float(a.imag * 100))
    flag, body = endpoint(ax, ay, *origin, 16)
    if len(chain) == 1:
        results.append((bytes([flag | 15]) + body, chain))
        return
    bx, by = round(float(b.real * 100)), round(float(b.imag * 100))
    bit, part = endpoint(bx, by, ax, ay, 32)
    flag |= bit
    body += part
    x, tree = xy(chain), [None]
    z = decode_record(kind, a, b, ZERO)
    if within_support(x, z, tree):
        results.append((bytes([flag]) + body, z))
        return
    cap = min(CAP[kind], len(chain)-2, LIMITS.get(mode, CAP[kind]))
    steps = abs(np.diff(chain))
    limit = 1.5 * steps.sum() + .015
    # Every point lies within sum(abs(c_j)) of the endpoint chord.
    # Use a lower bound (largest normal offset), never an RMS fit cutoff.
    normal = np.max(abs(((chain-a) * np.conj(b-a)).imag)) / abs(b-a) if b != a else 0.
    for k, coeff in enumerate(coefficients(kind, mode, chain, steps, cap) if cap else (), 1):
        v = np.rint(xy(coeff) * 100)
        if not np.isfinite(v).all() or abs(v).max() > 32767:
            continue
        c = (v[:, 0] + 1j * v[:, 1]) * .01
        if normal > EPS + abs(c).sum() + 1e-10:
            continue
        if kind == 'fourier':
            # Integral of squared speed, using cosine orthogonality.
            rms = np.sqrt(abs(b-a)**2 + .5*np.sum((np.pi*FREQ[:k]*abs(c))**2))
        elif kind == 'quadratic' and mode == 'one':
            # Finite differences of 2t(1-t) at N=128 equal its midpoint
            # derivatives. Their mean is zero, mean square 4/3*(1-1/N^2).
            rms = np.sqrt(abs(b-a)**2 + (4/3)*(1-1/128**2)*abs(c[0])**2)
            if abs(rms-limit) < 1e-10:
                dense = a + (b-a)*grid(129) + design(kind, k, 129) @ c
                rms = np.sqrt(np.mean(abs(np.diff(dense)*128)**2))
        else:
            dense = a + (b-a)*grid(129) + design(kind, k, 129) @ c
            rms = np.sqrt(np.mean(abs(np.diff(dense)*128)**2))
        if rms > limit:
            continue
        z = decode_record(kind, a, b, c)
        if within_support(x, z, tree):
            wide = v.min() < -128 or v.max() > 127
            raw = bytes([flag | k | (64 if wide else 0)]) + body
            results.append((raw + v.astype('<i2' if wide else 'i1').tobytes(), z))
            return
    j = len(chain)//2
    fit(chain[:j+1] if len(chain) > 2 else chain[:j], origin, kind, mode, results)
    fit(chain[j:], origin, kind, mode, results)


def select(candidates, groups, budget, origin):
    support = np.concatenate(groups)
    weights = np.concatenate([np.full(len(g), 1/len(g)/len(groups)) for g in groups])
    tree = cKDTree(support)
    masks, bits, sizes = [], [], []
    hit = np.zeros(len(support), bool)
    for raw, z in candidates:
        hits = tree.query_ball_point(xy(z), EPS, return_sorted=False)
        hit.fill(False)
        hit[[i for ids in hits for i in ids]] = True
        masks.append(np.flatnonzero(hit))
        bits.append(int.from_bytes(np.packbits(hit), 'little'))
        sizes.append(len(raw))
    # Recompute a gain only if a newly chosen record can change that gain.
    # Reuse V94a's sorted sample order for summation, including floating ties.
    covered = np.zeros(len(support), bool)
    remaining = list(range(len(candidates)))
    cached = [None]*len(candidates)
    used, chosen = 6, []
    while remaining:
        best = None
        for i in remaining:
            size = sizes[i]
            if used + size > budget:
                continue
            if cached[i] is None:
                ids = masks[i]
                gain = float(weights[ids[~covered[ids]]].sum())
                cached[i] = (gain/size, gain, -size, -i)
            key = cached[i]
            if key[1] > 1e-12 and (best is None or key > best):
                best = key
        if best is None:
            break
        i = -best[3]
        remaining.remove(i)
        chosen.append(candidates[i][0])
        used += sizes[i]
        covered[masks[i]] = True
        for j in remaining:
            if bits[j] & bits[i]:
                cached[j] = None
    return HEADER.pack(len(chosen), *origin) + b''.join(chosen)


def update(p, q, kind='fourier', budget=256, mode='fast'):
    """One causal update. Supply the packet, a 1D complex point array and cap."""
    require(kind in CAP and (mode == 'fast' or
            (kind == 'fourier' and mode in ('qr', 'one', 'two')) or
            (kind == 'quadratic' and mode == 'one')), 'Invalid codec')
    require(6 <= len(p) <= budget, 'Incoming packet violates the budget')
    q = np.asarray(q, dtype=complex).reshape(-1)
    if not len(q):
        return p
    require(np.isfinite(q).all(), 'Nonfinite observation')
    old = parse(p, kind)
    origin = (HEADER.unpack_from(p)[1:] if old else
              tuple(np.rint(ref.xy(q).mean(0)*100).astype(int).tolist()))
    fresh = cm_unique(q)
    candidates = []
    for chain in make_chains(fresh):
        fit(chain, origin, kind, mode, candidates)
    groups = []
    if old:
        prior = np.concatenate([z for raw, z in old])
        groups.append(cm_unique(prior, prior=True)*.01)
        candidates.extend(old)
    groups.append(fresh*.01)
    result = select(candidates, groups, budget, origin)
    require(len(result) <= budget, 'Outgoing packet exceeds cap')
    # Keep a decode check inside the timed call, as in V94a.
    parse(result, kind)
    return result


def base(name):
    return name.split('_')[0]


def run_update(name, parent, q, budget, v=None, c=None, pos=0j, yaw=0.):
    if name in CAP:
        return ref.update(parent, q, name, budget)
    if name in ('distance', 'polyline'):
        return v.packet_update(c, name, parent, q, pos, yaw)
    kind, mode = name.split('_')
    return update(parent, q, kind, budget, mode)


def decode(packet, name, m):
    kind = base(name)
    z = ref.decode(packet, kind) if kind in CAP else m.poly_decode(packet)
    require(np.isfinite(z).all(), 'Nonfinite decoded geometry')
    return z


def metrics(z, raw, historical):
    precision = np.mean(ref.dist(z, raw) <= EPS) if len(z) else 0.
    recall = np.mean(ref.dist(raw, z) <= EPS) if len(raw) else np.nan
    f1 = (2*precision*recall/(precision+recall) if precision+recall > 0
          else (0. if len(raw) else np.nan))
    hr = np.mean(ref.dist(historical, z) <= EPS) if len(historical) else np.nan
    return 100*f1, 100*hr


class FrameScores:
    """Offline evaluation. History and results never enter update()."""
    def __init__(self, old, q):
        self.raw = np.unique(np.concatenate((old, q)))
        self.x = xy(self.raw)
        self.tree = cKDTree(self.x) if len(self.x) else None
        # Every fresh point is its own zero-distance neighbour. Filtering
        # union(old,q) therefore gives exactly V94a's historical-only set.
        self.history = ~self.hits(self.x, cKDTree(xy(q)) if len(q) else None)
        self.cache = {}

    @staticmethod
    def hits(x, tree):
        if tree is None:
            return np.zeros(len(x), dtype=bool)
        return tree.query(x, distance_upper_bound=EPS + 1e-12)[0] <= EPS

    def score(self, packet, name, m):
        key = (base(name), packet)
        if key not in self.cache:
            z = xy(decode(packet, name, m))
            precision = self.hits(z, self.tree).mean() if len(z) else 0.
            matched = self.hits(self.x, cKDTree(z) if len(z) else None)
            recall = matched.mean() if len(matched) else np.nan
            f1 = (2*precision*recall/(precision+recall) if precision+recall > 0
                  else (0. if len(matched) else np.nan))
            hr = matched[self.history].mean() if self.history.any() else np.nan
            self.cache[key] = 100*f1, 100*hr
        return self.cache[key]


def self_test():
    require(__debug__, 'Run with normal Python so V94a assertions stay enabled')
    t = np.linspace(0, 1, 81)
    for kind in ('fourier', 'quadratic'):
        u = t**1.4
        chain = u + .13j*np.sin(2*np.pi*u)
        steps = abs(np.diff(chain))
        arclen = np.r_[0., np.cumsum(steps)]
        arclen /= arclen[-1]
        residual = chain-chain[0]-(chain[-1]-chain[0])*arclen
        for i, got in enumerate(coefficients(kind, 'one', chain, steps, 1), 1):
            expected = np.linalg.lstsq(ref.basis(kind, i, arclen), residual, rcond=1e-6)[0]
            require(np.allclose(got, expected, atol=1e-11, rtol=0), 'Scalar fit drift')
    for u in (t, t**1.8, np.array([0, 1e-10, 2e-10, .2, .4, .6, .8, 1.])):
        y = np.sin(4*np.pi*u)*.108j + u*(1-u)
        for i, got in enumerate(qr_prefixes(u, y, 6), 1):
            expected = np.linalg.lstsq(ref.basis('fourier', i, u), y, rcond=1e-6)[0]
            require(np.allclose(got, expected, atol=1e-9, rtol=1e-8), 'QR prefix mismatch')
    for d in (EPS-1e-10, EPS, EPS+1e-10):
        require(within_support(xy(np.array([0j])), np.array([d+0j]), [None]) == (d <= EPS),
                'Distance cutoff error')
    require(not within_support(xy(np.array([0j, 1j])), np.array([0j]), [None]),
            'Missing reverse distance test')
    require(np.isnan(metrics(ZERO, ZERO, ZERO)[0]) and metrics(t, t, ZERO)[0] == 100,
            'Metric calculation error')
    # Singleton, long coordinate, curved, disjoint, repeated and empty updates.
    rng = np.random.default_rng(95)
    frames = [ZERO, np.array([1.95+3.21j]), t+.125j*np.sin(np.pi*t),
              3*t + .21j*np.sin(4*np.pi*t) + 3j, t+.005j,
              np.r_[t-.2j, t+1.2j, t+.12j*np.sin(3*np.pi*t)],
              rng.integers(-150, 151, 47)*.01 + 1j*rng.integers(-150, 151, 47)*.01,
              ZERO]
    for budget in BUDGETS:
        for kind in ('fourier', 'quadratic'):
            modes = {'fourier': ('fast', 'qr', 'one', 'two'), 'quadratic': ('fast', 'one')}.get(kind, ('fast',))
            states = dict.fromkeys(modes, EMPTY)
            original, old = EMPTY, ZERO
            for q in frames:
                original = ref.update(original, q, kind, budget)
                scores = FrameScores(old, q)
                prior = old[ref.dist(old, q) > EPS]
                old = np.unique(np.concatenate((old, q)))
                expected = metrics(ref.decode(original, kind), old, prior)
                require(np.allclose(scores.score(original, kind, None), expected,
                                    atol=1e-12, rtol=0, equal_nan=True), 'Scoring drift')
                for mode in modes:
                    parent = states[mode]
                    out = update(parent, q, kind, budget, mode)
                    require(out == update(parent, q, kind, budget, mode), 'Nondeterminism')
                    require(len(out) <= budget and (len(q) or out == parent), 'Budget or empty')
                    if kind != 'fourier' or mode not in LIMITS:
                        require(out == original, f'{kind} {mode} synthetic mismatch')
                    records = parse(out, kind)
                    if mode in LIMITS:
                        require(all((r[0] & 15) in (0, 15) or (r[0] & 15) <= LIMITS[mode]
                                    for r, _ in records), 'Order cap violation')
                    check = ref.records(out, kind)
                    require(len(records) == len(check) and all(
                        a == b and np.array_equal(x, z) and np.isfinite(x).all()
                        for (a, x), (b, z) in zip(records, check)), 'Incompatible decoding')
                    states[mode] = out
    print('PASS | V94a packet replay, QR prefixes, one/two-term caps, scalar fits, two-way tolerance, '
          'determinism, empty updates and all three caps', flush=True)


def paired(episodes, methods):
    import pandas as pd
    rng = np.random.default_rng(9501)
    rows = []
    for budget, frame in episodes.groupby('budget'):
        for metric in ('F1', 'history_recall', 'bytes', 'ms'):
            table = frame.pivot(index='episode', columns='method', values=metric)
            sign = 1 if metric in ('F1', 'history_recall') else -1
            for variant in VARIANTS:
                for other in methods:
                    if other == variant:
                        continue
                    d = (sign*(table[variant] - table[other])).dropna().to_numpy()
                    n = len(d)
                    lo, hi = np.nan, np.nan
                    if n >= 3:
                        means = d[rng.integers(n, size=(10000, n))].mean(axis=1)
                        lo, hi = np.quantile(means, [.025, .975])
                    w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
                    rows.append(dict(budget=budget, variant=variant, competitor=other,
                                     metric=metric, unit='pp' if sign == 1 else metric,
                                     n=n, delta=d.mean() if n else np.nan, ci_low=lo,
                                     ci_high=hi, wins=w, ties=n-w-l, losses=l))
    return pd.DataFrame(rows)


def write_reports(df, out, methods):
    import pandas as pd
    keys = ['budget', 'method', 'episode', 'layout']
    require(not df.duplicated(keys + ['frame']).any(), 'Duplicate update')
    require(df.groupby(['episode', 'frame', 'budget']).method.nunique().eq(len(methods)).all(),
            'Incomplete method coverage')
    ep = df.groupby(keys).agg(F1=('F1', 'mean'), history_recall=('history_recall', 'mean'),
                              bytes=('bytes', 'mean'), ms=('ms', 'median')).reset_index()
    ep.to_csv(out/'episodes.csv', index=False)
    measures = ['F1', 'history_recall', 'bytes', 'ms']
    ep.groupby(['layout', 'budget', 'method'])[measures].mean().to_csv(out/'layout_summary.csv')
    summary = ep.groupby(['budget', 'method'])[measures].mean()
    summary['speedup_vs_fourier'] = (
        summary.xs('fourier', level='method').ms.reindex(summary.index.get_level_values(0))
        .to_numpy()/summary.ms.to_numpy())
    summary.to_csv(out/'summary.csv')
    df.groupby(['budget', 'method']).agg(
        frames=('ms', 'size'), mean_ms=('ms', 'mean'), median_ms=('ms', 'median'),
        p95_ms=('ms', lambda g: g.quantile(.95)), p99_ms=('ms', lambda g: g.quantile(.99)),
        max_ms=('ms', 'max'), max_bytes=('bytes', 'max')).to_csv(out/'latency.csv')
    parity = df[df.method.isin(tuple(FAST) + VARIANTS)].groupby(
        ['budget', 'method']).same_packet.agg(['sum', 'count']).rename(
        columns={'sum': 'identical', 'count': 'checked'})
    parity['different'] = parity.checked-parity.identical
    parity.to_csv(out/'packet_parity.csv')
    comparisons = paired(ep, methods)
    comparisons.to_csv(out/'paired_statistics.csv', index=False)
    print('\nObserved history | equal episode means | ms = average of episode medians')
    print(summary.round(4).to_string())
    print('\nExact packet comparisons with each original V94a codec')
    print(parity.to_string())
    print('\nAgainst optimized quadratic Bezier | positive favors Fourier | F1/recall in percentage points')
    p = comparisons[comparisons.competitor == 'quadratic_one']
    p.to_csv(out/'versus_quadratic.csv', index=False)
    print(p.drop(columns=['competitor', 'unit']).round(4).to_string(index=False))
    print('Paired 95% episode bootstrap intervals are exploratory and unadjusted. '
          'Shared layouts limit inference. No interval for fewer than three pairs.')


def verify_reference(df, path, sha, full):
    import pandas as pd
    protocol = json.loads((path/'protocol.json').read_text(encoding='utf-8-sig'))
    require(protocol.get('manifest_sha256') == sha and
            protocol.get('scope') == 'exploratory observed-history only' and
            protocol.get('curve_selector') == 'matched nominal greedy; not V93a robust refinement',
            'Different reference manifest or V94a protocol')
    keys = ['episode', 'budget', 'frame', 'method']
    cols = ['F1', 'history_recall', 'bytes']
    current = df[df.method.isin(ORIGINAL)].set_index(keys)[cols].sort_index()
    prior = pd.read_csv(path/'frames.csv').set_index(keys)[cols].sort_index()
    require(prior.index.is_unique and current.index.isin(prior.index).all(), 'Reference keys missing')
    if full:
        subset = prior.loc[prior.index.get_level_values('budget').isin(df.budget.unique()) &
                           prior.index.get_level_values('method').isin(current.index.get_level_values('method'))]
        require(current.index.equals(subset.index), 'Reference and full-run frame keys differ')
    match = np.isclose(current.to_numpy(), prior.loc[current.index].to_numpy(),
                       atol=1e-8, rtol=0, equal_nan=True)
    if not match.all():
        i, j = np.argwhere(~match)[0]
        raise RuntimeError(f'Reference drift on {current.index[i]} in {cols[j]}')
    print(f'PASS | {len(current)} original V94a rows matched F1, historical recall and packet length')
    return len(current)


def select_rows(rows, args):
    require(rows and len({r['episode'] for r in rows}) == len(rows), 'Missing or duplicate episodes')
    if args.full:
        return rows
    if not args.episodes:
        one_per_layout = {}
        for row in rows:
            one_per_layout.setdefault(row['layout'], row)
        return list(one_per_layout.values())
    selected = set()
    for suffix in args.episodes:
        names = [r['episode'] for r in rows if r['episode'].endswith(suffix)]
        require(len(names) == 1, 'Expected one episode matching '+suffix)
        selected.add(names[0])
    return [r for r in rows if r['episode'] in selected]


def profile_update(out, methods, states, q, budget, v, c, pos, yaw):
    import cProfile
    import pstats
    for name in methods:
        profile = cProfile.Profile()
        profile.runcall(run_update, name, states[name], q, budget, v, c, pos, yaw)
        with (out/f'profile_{budget}_{name}.txt').open('w', encoding='utf-8') as file:
            pstats.Stats(profile, stream=file).strip_dirs().sort_stats('cumulative').print_stats(35)


def replay(args, out, rows, v, c, methods):
    fields = ['episode', 'layout', 'budget', 'frame', 'method', 'bytes', 'ms',
              'F1', 'history_recall', 'same_packet', 'packet_sha256']
    count = 0
    with (out/'frames.csv').open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for idx, row in enumerate(rows):
            episode = row['episode']
            require(v.hash_tree(row['path']) == row['files'], 'Input changed '+episode)
            e = v.load_episode(row, c)
            require(e.keys == row['windows'] and e.keys, 'Changed or missing windows '+episode)
            stop = max(k[0] for k in e.keys)
            if not args.full:
                stop = min(args.frames, stop)
            require(0 < stop <= len(e.clouds), 'Invalid recorded prefix '+episode)
            print(f'[{idx+1}/{len(rows)}] {episode} | {stop} updates per budget', flush=True)
            count += stop
            for budget in args.budget:
                v.setup_budget(c.m, budget)
                states = {k: EMPTY if base(k) in CAP else bytes(2) for k in methods}
                old = ZERO
                matches = dict.fromkeys(VARIANTS, 0)
                for i in range(stop):
                    q = np.asarray(e.clouds[i], complex).reshape(-1)
                    require(np.isfinite(q).all(), f'Invalid input {episode} {i}')
                    parent = states
                    states = {}
                    times = {k: [] for k in methods}
                    for repeat in range(args.repeats):
                        shift = (i + repeat + idx) % len(methods)
                        order = methods[shift:] + methods[:shift]
                        if repeat % 2:
                            order = order[::-1]
                        for k in order:
                            before = parent[k]
                            pos, yaw = e.pos[i], e.yaw[i]
                            t0 = time.perf_counter_ns()
                            packet = run_update(k, before, q, budget, v, c, pos, yaw)
                            times[k].append((time.perf_counter_ns()-t0)/1e6)
                            require(len(packet) <= budget, f'Byte cap exceeded {k} {episode} {i}')
                            require(not repeat or packet == states[k], f'Non-deterministic {k}')
                            states[k] = packet
                    # The score history is never passed to an encoder.
                    scores = FrameScores(old, q)
                    for name in methods:
                        packet = states[name]
                        same = int(packet == states[base(name)])
                        if name in FAST and not same:
                            (out/'mismatch_original.bin').write_bytes(states[base(name)])
                            (out/'mismatch_fast.bin').write_bytes(packet)
                            raise RuntimeError(f'Packet mismatch {episode} {budget} frame {i} {name}')
                        if name in VARIANTS:
                            matches[name] += same
                        f1, hr = scores.score(packet, name, c.m)
                        writer.writerow(dict(episode=episode, layout=row['layout'], budget=budget,
                                             frame=i, method=name, bytes=len(packet),
                                             ms=float(np.median(times[name])), F1=f1,
                                             history_recall=hr, same_packet=same,
                                             packet_sha256=hashlib.sha256(packet).hexdigest()))
                    old = scores.raw
                    if args.profile and idx == 0 and i == stop-1:
                        profile_update(out, methods, parent, q, budget, v, c, e.pos[i], e.yaw[i])
                    if (i+1) % 50 == 0:
                        file.flush()
                        print(f'  {budget} B | {i+1}/{stop}', flush=True)
                file.flush()
                print(f'  {budget} B | identical to Fourier out of {stop} | {matches}', flush=True)
            require(v.hash_tree(row['path']) == row['files'], 'Input changed during replay '+episode)
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true', help='Synthetic checks without episodes')
    modes.add_argument('--smoke', action='store_true', help='Default first 10 updates per layout')
    modes.add_argument('--full', action='store_true', help='All V94a prefixes in the frozen manifest')
    ap.add_argument('--episodes', nargs='+', help='Episode suffixes for smoke')
    ap.add_argument('--frames', type=int, help='Maximum smoke prefix per episode')
    ap.add_argument('--budget', nargs='+', type=int, choices=BUDGETS, default=list(BUDGETS))
    ap.add_argument('--manifest', type=Path, default=Path('v92a_exploratory_frozen/manifest.json'))
    ap.add_argument('--reference', type=Path, help='Optional existing V94a results directory')
    ap.add_argument('--all-controls', action='store_true', help='Also replay V94a cubic, B-spline, distance and polyline')
    ap.add_argument('--repeats', type=int, default=1, help='Timed repeats from same parent, median per update')
    ap.add_argument('--profile', action='store_true', help='Extra untimed profiler pass at last frame of first episode')
    args = ap.parse_args()
    if not args.smoke and (args.episodes or args.frames is not None):
        ap.error('--episodes and --frames only apply to --smoke')
    if args.frames is None:
        args.frames = 10
    if min(args.frames, args.repeats) < 1 or len(set(args.budget)) != len(args.budget):
        ap.error('Use positive counts and distinct budgets')
    self_test()
    if args.self_test:
        return
    import pandas as pd
    ctx = runpy.run_path(str(HERE/'dwd_v93a.py'), run_name='v94_context')
    ctx['configure']()
    v, c, frozen, sha = ctx['_context'](args.manifest)
    rows = select_rows(frozen['episodes'], args)
    methods = METHODS + (('cubic', 'bspline', 'distance', 'polyline') if args.all_controls else ())
    tag = 'full' if args.full else 'smoke'
    out = Path('v95b_'+tag+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    for folder in (Path(frozen['root']), args.manifest.parent, args.reference):
        if folder is not None:
            require(folder.resolve() not in out.parents, 'Run outside data and reference folders')
    sources = [Path(__file__).resolve(), REF_FILE, HERE/'dwd_v93a.py', Path(v.__file__).resolve()]
    if args.reference:
        sources += [args.reference/'frames.csv', args.reference/'protocol.json']
    hashes = {str(p): v.sha(p) for p in sources}
    protocol = dict(scope='exploratory observed-history only', status='running', mode=tag,
                    budgets=args.budget, methods=methods, manifest_sha256=sha, sources=hashes,
                    episodes=[r['episode'] for r in rows], layouts=sorted({r['layout'] for r in rows}),
                    max_frames=None if args.full else args.frames, repeats=args.repeats,
                    cutoff_m=EPS, decode_step_m=STEP,
                    frame_rule='0 <= frame < max(anchor), limited to smoke length when requested',
                    selector='V94a nominal greedy per byte, old and current cell groups weighted equally',
                    storage='Serialized packet only. No history in encoder. Bounded basis tables excluded.',
                    timing='Update only, rotated order. Median of repeats then median within episode. All outliers kept.',
                    summary='Arithmetic mean of episode values. Missing historical recall excluded.',
                    parity='quadratic_one must match quadratic byte for byte. Fourier variant differences counted.',
                    order_limits=dict(fourier_one=1, fourier_two=2, fourier_qr=6, quadratic_one=1),
                    main_comparison='fourier_one vs quadratic_one, report latency, F1, historical recall and bytes',
                    intervals='10000 paired episode resamples, seed 9501, exploratory unadjusted 95% percentile',
                    versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                  pandas=pd.__version__, platform=platform.platform()))
    out.mkdir()
    print('Output', out, flush=True)
    v.write_json(out/'protocol.json', protocol)
    try:
        n = replay(args, out, rows, v, c, methods)
        df = pd.read_csv(out/'frames.csv', float_precision='round_trip')
        require(len(df) == n*len(methods)*len(args.budget), 'Incomplete frame table')
        if args.reference:
            protocol['reference_rows'] = verify_reference(df, args.reference, sha, args.full)
        write_reports(df, out, methods)
        v.verify_files(frozen['protected_hashes'])
        v.verify_files(hashes)
        require(v.sha(args.manifest) == sha and
                args.manifest.with_name('manifest.sha256').read_text().strip() == sha, 'Seal changed')
        protocol.update(status='complete', episode_frames=n, rows=len(df))
    except BaseException as exc:
        protocol.update(status='failed', error=repr(exc))
        raise
    finally:
        v.write_json(out/'protocol.json', protocol)
    print('Saved', out)


if __name__ == '__main__':
    main()
