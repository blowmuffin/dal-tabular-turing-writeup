"""Neural copies for src/gen2_dump.py (IDEAS A131), own training code of src/zoo_nn.py: G3 TVAE, G6 Gaussian diffusion on normal scores (G9 needed a VAE here until A135), one fit per table and half of the real reference.
Run: <torch python> -P src/gen_nn.py mode=<cv|test> seed=<s> [n=600] [device=cuda] [threads=2] [part=0/3] [tables=T01w1,..] [budget=<min>] [g3=tvae_e600_l] [g6=<kind of src/zoo_nn.py> or none: leave it out]  -> cache/gen_nn_<mode>_s<seed>_<t>.npz"""
import os, sys, time, warnings
import numpy as np, torch
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zoo_nn as Z
from common import tnum
CACHE = os.environ.get('TT_CACHE', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache')); NN = {'G3': 'tvae', 'G6': 'gd_i10000_s200'}
NN.update({k.upper(): v for k, v in (a.split('=', 1) for a in sys.argv[1:] if '=' in a) if k in ('g3', 'g6')}); NN = {g: m for g, m in NN.items() if m != 'none'}  # other settings of the two copies (IDEAS A163)

if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:]); mode, seed, n, dev = kw['mode'], int(kw['seed']), int(kw.get('n', 600)), kw.get('device', 'cuda'); torch.set_num_threads(int(kw.get('threads', 2))); a, b = (int(v) for v in kw.get('part', '0/1').split('/')); t0 = time.time()
    T = [t for t in (kw['tables'].split(',') if 'tables' in kw else [f'T{i:02d}' for i in range(1, 39)]) if os.path.exists(os.path.join(CACHE, f'gen_src_{mode}_s{seed}_{t}.npz'))]
    T = sorted(T, key=lambda t: -os.path.getsize(os.path.join(CACHE, f'gen_src_{mode}_s{seed}_{t}.npz')))[a::b]
    for t in T:
        dst = os.path.join(CACHE, f'gen_nn_{mode}_s{seed}_{t}.npz')
        if os.path.exists(dst): continue
        if time.time() - t0 > 60 * float(kw.get('budget', 1e9)): print('budget reached before', t); break
        z = np.load(os.path.join(CACHE, f'gen_src_{mode}_s{seed}_{t}.npz')); o, t1 = {}, time.time()
        for si, side in enumerate((True, False) if z['half'].dtype == bool else (0, 1)):  # numbers: thirds, share=.33 of gen2_dump (IDEAS A149)
            for g, m in NN.items():
                s = seed * 1000 + tnum(t) * 10 + si; torch.manual_seed(s)
                try: Y = Z.make(m, z['M'][z['half'] == side], z['iscat'], n, 300, dev, np.random.default_rng(s), {}); assert np.isfinite(Y).all(); o[f'{g}_{si}'] = Y
                except Exception as x:
                    if t[3:4] != 'w': raise
                    print('skipped', t, g, repr(x)[:200], flush=True); o = None; break  # a training table (IDEAS A173) may be left out
            if o is None: break
        if o is None: continue
        np.savez_compressed(dst, **o); print(t, z['M'].shape, '%.0f s' % (time.time() - t1), flush=True)
    print('done %.1f min' % ((time.time() - t0) / 60))
