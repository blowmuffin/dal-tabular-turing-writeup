"""critic R2: setting of the G9 copy by the ruler alone (no reader): share of the pair log lift kept at 10 and 40 bins, 50 labeled rows of T38 T28 T15 T33 T37 against copies at TEST size (source = half of all real rows, 3 fits of 1,000 rows). chi2 = sum over tables and the two resolutions of (difference / root(se^2 + spread of fits^2))^2; the two resolutions are correlated, so read it as an order, not as a p value.
.venv/Scripts/python.exe -P research_notes/lever_hunt2/scripts/cr23_g9fit.py part=0|1 (two halves of the grid) ; part=show"""
import sys, os, pickle; A_ = dict(a.split('=', 1) for a in sys.argv[1:]); sys.argv = ['x', 'tables=none']; sys.path.insert(0, 'D:/kaggle/tabulardatakaggle/research_notes/lever_hunt2/scripts'); from cr18_sel import meas; from cr12_g9pairs import *
GR = ['dt:20,0.8,1,2,12,a', 'dt:50,3,1,2,12,a', 'dt:50,5,1,2,12,a', 'dt:50,8,1,2,12,a', 'dt:50,12,1,2,12,a', 'dt:100,8,1,2,12,a', 'dt:100,14,1,2,12,a', 'dt:100,20,1,2,12,a', 'dt:100,30,1,2,12,a', 'dt:200,40,1,2,12,a', 'dt:200,80,1,2,12,a', 'dt:50,2,1,3,12,a', 'dt:100,7,1,3,12,a', 'dt:200,28,1,3,12,a', 'dt:100,2.5,1,4,12,a', 'dt:50,6,1,2,1,a', 'dt:100,20,1,2,1,a']
TB = ('T38', 'T28', 'T15', 'T33', 'T37'); OUT = 'D:/kaggle/tabulardatakaggle/cache/lever_hunt2/critic2/g9fit'; os.makedirs(OUT, exist_ok=True)
if A_['part'] != 'show':
    for t in TB[int(A_['part'])::2]:
        tr, te, num, cat, R, M = meas(t); lat = G.lattices(t, num, cat); X = tr[tr.label == 'G9']; o = {'true': [(M[n](X).mean(), M[n](X).std() / len(X) ** .5) for n in (10, 40)]}
        for k in GR: v = []; [v.append([M[n](zoo.sample(k, R[np.random.default_rng([s, 1]).random(len(R)) < .5].reset_index(drop=True), num, cat, np.random.default_rng([s, C.tnum(t), 23]), 1000, lat)).mean() for n in (10, 40)]) for s in range(3)]; o[k] = np.array(v)
        pickle.dump(o, open(f'{OUT}/{t}.pkl', 'wb')); print(t, 'done', flush=True)
else:
    T = {t: pickle.load(open(f'{OUT}/{t}.pkl', 'rb')) for t in TB}; print('true', {t: [f'{a:.2f}+-{b:.2f}' for a, b in o['true']] for t, o in T.items()}); r = []
    for k in GR:
        d = dict(kind=k, chi2=0., other=0.)
        for t, o in T.items():
            for i, n in enumerate((10, 40)):
                m, s = o[k][:, i].mean(), o[k][:, i].std(ddof=1); a, b = o['true'][i]; d[f'{t} {n}'] = m
                if np.isfinite(m) and np.isfinite(a): z = (a - m) ** 2 / (b ** 2 + s ** 2 + 1e-9); d['chi2'] += z; d['other'] += z * (t != 'T38')
        r.append(d)
    print(pd.DataFrame(r).sort_values('chi2').round(2).to_string(index=False))
