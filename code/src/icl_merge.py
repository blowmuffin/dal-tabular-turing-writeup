"""IDEAS A152: joins the three thirds of the test rows scored by src/icl_self.py on the features of src/gen2_dump.py aug= tf=0|1|2 into one file per table, the form src/gen2_post.py reads.
Every test row comes from the one run in which it was scored (it was in no reference there); labeled training rows are the mean of the three runs.
Run: <python> -P src/icl_merge.py seed=<s> dirs=<folder of third 0,1,2> out=<folder> [arm=gen2s2] [tables=T02,..]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def merge(t, seed, dirs, arm='gen2s2'):
    te, syn = [str(x) for x in C.load(t)[1].row_id], [str(x) for x in C.load(t)[0].query("label != 'real'").row_id]; ids = te + syn; ix = {r: k for k, r in enumerate(ids)}; S, n = 0, np.zeros(len(ids)); names = None
    for d in dirs:
        z = np.load(os.path.join(d, f'icl_{arm}_test_s{seed}_{t}.npz')); own = np.array([not str(x).startswith('U_') for x in z['tid']]); k = np.array([ix[str(x)] for x in z['tid'][own]]); P = np.zeros((z['PT'].shape[0], len(ids), z['PT'].shape[-1])); P[:, k] = z['PT'][:, 0][:, own]; S = S + P; n[k] += 1; names = z['names']
    assert (n[:len(te)] == 1).all() and (n[len(te):] == len(dirs)).all(), (t, 'every test row must be scored exactly once'); return dict(PT=(S / n[None, :, None])[:, None].astype(np.float32), names=names, tid=np.array(ids, dtype='U'))


if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); arm = kw.get('arm', 'gen2s2'); os.makedirs(kw['out'], exist_ok=True)
    TAB = kw['tables'].split(',') if 'tables' in kw else C.TABLES
    for t in TAB: np.savez_compressed(os.path.join(kw['out'], f"icl_{arm}_test_s{kw['seed']}_{t}.npz"), **merge(t, kw['seed'], kw['dirs'].split(','), arm))
    print('merged', len(TAB), 'tables ->', kw['out'])
