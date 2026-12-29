"""blockaudit R7: made-up files with known truth for ba_blocks.py. Dev draws 0 to 9 were used while the rule was written, draws 100 and up only after it was frozen.
A made-up file: 30 % of the real rows of a table play its real test rows; rows of the other generators, each present with probability .76, made from the 60 % the rule sees as training rows (G3, G6 from other nets of the pipeline); one in three
of G1, G4, G9 with a setting the rule does not know; K rows joined at a random block, parents = the last 10 % of the real rows, in no file. K = 0: no G2.
.venv/Scripts/python.exe -P ba_judge.py tables=T36,T14 draws=100,101 K=0,30 out=<csv>"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ba_blocks import *
RIVAL = {1: 'rs:.05,.4,u,m', 4: 'seq:60,n,1', 9: 'dt:100,40,1,3,12,a'}
def made(t, draw, K, rate=.76):
    tr, te, num, cat = C.load(t); cs = num + cat; real = tr[tr.label == 'real'][cs].reset_index(drop=True); rng = np.random.default_rng([C.tnum(t), draw, 7701]); p = rng.permutation(len(real)); a, b = int(.3 * len(p)), int(.4 * len(p)); H, D, R = (real.iloc[q].reset_index(drop=True) for q in (p[:a], p[a:b], p[b:])); lat = {j: zoo.lattices(real[c].to_numpy(float), te[c].to_numpy(float)) for j, c in enumerate(cs) if c in num}; fix = lambda x: fixed(x, num, cat, real)
    n = int(.25 / .75 * a / 6.8); parts, truth, note = [H], [np.zeros(len(H), int)], []; f = f'{C.CACHE}/tv1/gen_nn_test_s1_{t}.npz'; nn = np.load(f) if os.path.exists(f) else {}; M, dec = zoo.enc(real, cat); isc = np.array([c in cat for c in cs])
    for k in (1, 3, 4, 5, 6, 7, 8, 9):
        if rng.random() > rate or (k in (3, 6) and not len(nn)): continue
        q = max(8, int(n * rng.uniform(.6, 1.6))); rv = k in RIVAL and rng.random() < 1 / 3; note.append(f'{k}r' if rv else str(k)); parts.append(zoo.to_frame(zoo.snap(nn[f'G{k}_0'][rng.permutation(len(nn[f'G{k}_0']))[:q]], M, isc, lat), real, cat, dec)[cs] if k in (3, 6) else zoo.sample(RIVAL[k] if rv else KIND[k], R, num, cat, rng, q, lat)[cs]); truth.append(np.full(q, k))
    s = randblocks(1, len(cs), rng)[0]
    if K: parts.append(glue(*(D.iloc[rng.integers(0, len(D), K)] for _ in range(2)), np.tile(s, (K, 1)))); truth.append(np.full(K, 2))
    return R, pd.concat([fix(x) for x in parts], ignore_index=True), num, cat, lat, s, np.concatenate(truth), ' '.join(note), real
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:])
    for t in kw['tables'].split(','):
        for draw in map(int, kw['draws'].split(',')):
            for K in map(int, kw.get('K', '0,30').split(',')):
                t0 = time.time(); R, X, num, cat, lat, s, y, note, real0 = made(t, draw, K); f = f'{C.CACHE}/tv0/gen_nn_test_s0_{t}.npz'; T = Table(R, X, num, cat, lat, draw, net=np.load(f) if os.path.exists(f) and kw.get('nn', '1') == '1' else None, real0=real0); r = T.report(t, fixed(R, num, cat, R), T.test); b = key(np.isin(T.cs, r['block'].split())); r.update(draw=draw, K=K, others=note, off_truth=swaps(b, s) if K else np.nan)
                if K:  # what the exchange does to the true rows of the file
                    r['gain_truth'] = round(T.value(s), 1); uses = [None if u == '-' else key(np.isin(T.cs, u.split())) for u in r['use'].split(' | ')]
                    def pr(q): 
                        if q is None: return 1 / (T.rat @ T.w) * T.w[0], np.zeros(T.n)
                        T.value(q); w = max(T.memo[key(q)][1] / T.n, .02); G = np.exp(np.clip(np.logaddexp(*[J.own(np.array(q)) for J in T.sides]) - log(2) + T.logN, -30, 30)); D = (1 - w) * (T.rat @ T.w) + w * G; return T.w[0] * (1 - w) / D, w * G / D
                    def sc(P): g = y == 2; nm = P[1] / np.maximum(1 - P[0], 1e-9); return wauc(nm[g], nm[(y > 0) & ~g], np.ones(((y > 0) & ~g).sum())) + wauc(-P[0][g], -P[0][y == 0], np.ones((y == 0).sum()))
                    r['true_points'] = round(sc(pr(b)) - sc([np.mean(x, 0) for x in zip(*[pr(u) for u in uses])]), 3); r['off_use'] = '/'.join('-' if u is None else str(swaps(u, s)) for u in uses)
                r['seconds'] = round(time.time() - t0); print(f"{t} {draw} K{K}: {'REPAIR ' if r['repair'] else 'present' if r['present'] else '-      '} gain {r['gain']} ({r['rows']} rows, mark {r['mark']})" + (f", {r['off_truth']} off the truth ({r['gain_truth']})" if K else '') + f" | in use {r['gain_use']}" + (f", {r['off_use']} off the truth" if K else '') + f" | better by {r['better']}, points {r['points']}" + (f", on the true rows {r['true_points']}" if K else '') + f" | {note} | {r['seconds']}s {len(X)} rows", flush=True)
                if 'out' in kw: q = pd.DataFrame([r]).reindex(columns=list(r) if K else list(r) + ['gain_truth', 'true_points', 'off_use']); cols = ['table', 'draw', 'K', 'columns', 'size', 'block', 'gain', 'rows', 'mark', 'present', 'off_truth', 'gain_truth', 'gain_second', 'gain_use', 'off_use', 'better', 'points', 'true_points', 'repair', 'others', 'seconds']; q[cols].to_csv(kw['out'], mode='a', header=not os.path.exists(kw['out']), index=False)
