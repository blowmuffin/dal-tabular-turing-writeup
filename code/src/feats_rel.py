"""Exact arithmetic relations between numeric columns (IDEAS A85; found by the forensic pass of 12-21).
Real tables hold relations of the original units that survive standardization to the last decimal: for a pair of
columns a line b = al * a + be that a share of the real rows satisfies within rounding (r_*), and families of lines
through one common point, i.e. constant ratios in original units (q_*). Generators that draw cells separately break them.
Mined on the reference real rows without the row's own fold (same split and folds as b2.build), so a real row is never
scored by relations it helped to find. Features per row:
 r_n   pairs with a mined line (table-level, same for all rows of a fold)   r_on  share of those pairs the row satisfies
 r_llr sum over pairs of log(P(hit | real) / 0.02) or log(P(miss | real) / 0.98)   q_llr the same for ratio families
 r_miss, q_miss one-sided: sum over missed relations of -log(1 - support); a hit adds nothing (G5 keeps relations more often than real rows)
Cache: cache/b2rel_<mode>_s<seed>_<t>.parquet."""
import os
import numpy as np, pandas as pd
import common as C
from feats import assign_folds
from feats_ssl import split

REL_COLS = ['r_n', 'r_on', 'r_llr', 'q_llr', 'r_miss', 'q_miss']


def find_lines(a, b, rng, trials=300, min_frac=0.08, max_lines=3, min_distinct=12):
    n = len(a); lines = []; alive = np.ones(n, bool)
    for _ in range(max_lines):
        idx = np.where(alive)[0]
        if len(idx) < 50: break
        i = rng.choice(idx, trials); j = rng.choice(idx, trials); ok = np.abs(a[i] - a[j]) > 1e-4
        if ok.sum() < 5: break
        i, j = i[ok], j[ok]; al = (b[i] - b[j]) / (a[i] - a[j]); be = b[i] - al * a[i]; tol = 3e-6 * (1 + np.abs(al))
        Rm = np.abs(b[idx][None, :] - al[:, None] * a[idx][None, :] - be[:, None]) <= tol[:, None]
        cnt = Rm.sum(1); t = cnt.argmax()
        if cnt[t] < min_frac * n: break
        inl = idx[Rm[t]]; al1 = be1 = tol1 = None
        for _it in range(2):
            (al1, be1), *_ = np.linalg.lstsq(np.c_[a[inl], np.ones(len(inl))], b[inl], rcond=None)
            tol1 = 1.3e-6 * (1 + abs(al1)); inl = np.where((np.abs(b - al1 * a - be1) <= tol1) & alive)[0]
            if len(inl) < 10: break
        if len(inl) < min_frac * n: break
        if len(np.unique(a[inl])) < min_distinct or len(np.unique(b[inl])) < min_distinct:
            alive[inl] = False; continue
        lines.append((al1, be1, tol1, len(inl) / n)); alive[inl] = False
    return lines


def ratio_hits(Ra, Rb, Ea, Eb, a0, b0):
    da, db = Ra - a0, Rb - b0; ok = np.abs(da) > 2e-5; rr = db[ok] / da[ok]; ra = Ra[ok]; ada = np.abs(da[ok]); hits = np.full(len(Ea), np.nan)
    for i in range(len(Ea)):
        ea = Ea[i] - a0
        if not np.isfinite(ea) or not np.isfinite(Eb[i]) or abs(ea) <= 2e-5: continue
        hits[i] = ((np.abs(Eb[i] - b0 - rr * ea) <= 1.5e-6 * (1 + np.abs(rr)) * (1 + abs(ea) / ada)) & (np.abs(ra - Ea[i]) > 1e-5)).sum()
    return hits


def mine(ref, rng, cap=2000):
    """-> list of (ia, ib, lines, support) and list of (ia, ib, a0, b0, support, ref columns)."""
    S = ref[rng.choice(len(ref), cap, replace=False)] if len(ref) > cap else ref; k = S.shape[1]; L1, L2 = [], []
    for ia in range(k):
        for ib in range(ia + 1, k):
            m = np.isfinite(S[:, ia]) & np.isfinite(S[:, ib])
            if m.sum() < 200: continue
            a, b = S[m, ia], S[m, ib]
            if len(np.unique(a)) < 30 or len(np.unique(b)) < 30: continue
            L = find_lines(a, b, rng, min_frac=0.04, max_lines=4)
            big = [l for l in L if l[3] >= 0.08][:3]
            if big: L1.append((ia, ib, big, min(sum(l[3] for l in big), 0.98)))
            if len(L) >= 2:
                P = [((L[j][1] - L[i][1]) / (L[i][0] - L[j][0]),) for i in range(len(L)) for j in range(i + 1, len(L)) if abs(L[i][0] - L[j][0]) > 1e-3 * max(abs(L[i][0]), abs(L[j][0]))]
                if P:
                    x = np.array([p[0] for p in P])
                    if len(x) == 1 or np.ptp(x) <= 1e-3 * (1 + np.abs(x).mean()):
                        a0 = x.mean(); b0 = np.mean([l[0] * a0 + l[1] for l in L]); sup = np.nanmean(ratio_hits(a, b, a[:500], b[:500], a0, b0) > 0)
                        if sup >= 0.3: L2.append((ia, ib, a0, b0, sup, a, b))
    return L1, L2


def score(X, L1, L2):
    n = len(X); on = np.zeros(n); llr = np.zeros(n); q = np.zeros(n); rm = np.zeros(n); qm = np.zeros(n)
    for ia, ib, lines, sup in L1:
        hit = np.zeros(n, bool)
        for al, be, tol, _ in lines: hit |= np.abs(X[:, ib] - al * X[:, ia] - be) <= tol
        on += hit; llr += np.where(hit, np.log(sup / 0.02), np.log((1 - sup) / 0.98)); rm += np.where(hit, 0.0, -np.log(1 - sup))
    for ia, ib, a0, b0, sup, a, b in L2:
        h = ratio_hits(a, b, X[:, ia], X[:, ib], a0, b0)
        q += np.where(np.isnan(h), 0.0, np.where(np.nan_to_num(h) > 0, np.log((sup + .01) / 0.05), np.log((1 - sup + .01) / 0.95)))
        qm += np.where(np.isnan(h) | (np.nan_to_num(h) > 0), 0.0, -np.log(1 - sup + .01))
    return np.c_[np.full(n, float(len(L1))), on / len(L1) if L1 else np.full(n, np.nan), llr, q, rm, qm]


def addon(t, mode, seed, K=5):
    path = os.path.join(C.CACHE, f'b2rel_{mode}_s{seed}_{t}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    sp = split(t, mode, seed)
    if sp is None:
        return None
    R, T, num, cat = sp
    fold_r, fold_t = assign_folds(len(R), K, seed + 1000), assign_folds(len(T), K, seed + 1002)
    res = {'R': np.zeros((len(R), 6)), 'T': np.zeros((len(T), 6))}
    if len(num) >= 2:
        RN, TN = R[num].to_numpy(float), T[num].to_numpy(float); rng = np.random.default_rng(seed + C.tnum(t))
        for f in range(K):
            L1, L2 = mine(RN[fold_r != f], rng)
            for role, XN, fx in (('R', RN, fold_r), ('T', TN, fold_t)):
                m = fx == f
                if m.any(): res[role][m] = score(XN[m], L1, L2)
    out = []
    for role, X in (('R', R), ('T', T)):
        d = pd.DataFrame({'row_id': X.row_id.to_numpy(), 'role': role})
        for i, c in enumerate(REL_COLS):
            v = res[role][:, i]; d[c] = v; ref = np.sort(res['R'][:, i][~np.isnan(res['R'][:, i])])
            d['p_' + c] = np.where(np.isnan(v), np.nan, (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2 * max(len(ref), 1)))
        out.append(d)
    out = pd.concat(out, ignore_index=True); out.to_parquet(path)
    return out


def attach(D, mode, seed):
    A = pd.concat([a.assign(table=t) for t in D.table.unique() if (a := addon(t, mode, seed)) is not None], ignore_index=True)
    return D.merge(A, on=['table', 'row_id', 'role'], how='left', validate='many_to_one')
