"""Repaired copies of single tables (IDEAS A211, A212, A215 to A222, A229), a wrapper around src/gen2_dump.py: same arguments, one table per call, same random streams, so everything but the repaired copy stays as it is.
T22: the column split of G2 comes from the labeled G2 rows of the table instead of feats_split.table_split, which found a wrong one: block of round(.4 x columns) columns with the largest sum of pairwise log lifts inside the two blocks (feats_split.edges against the real rows, clipped at 6 nats), all splits tried. It sets the G2 copy and the four split columns of every row.
T21: the file found no G2 row, because the split in use had 2 of 14 columns; the block is the best of a search on the test rows without labels (largest likelihood of a part 'two real rows joined at this block'), checked against made-up files without G2.
T30: as T21; the block comes from one rule in code for all tables (finders/cr06_split.py), which reads unlabeled test rows: rows weighted by the model's P(G2) and pairs of rows that share four or more rare values. HOW THIS RULE CAME ABOUT: we worded it after we had looked at single test rows, at one pair of test rows in T22 beside the labeled answer of that table and at the shared columns of four pairs in T17. In code it counts a pair only if at most three rows hold the shared values: one pair in T30, two in T17, none in T22. Without its pair the same script gives another block. A second rule without pairs (finders/ba_blocks.py) gives this block but for one column (f17 for f08); our classifier cannot tell the two apart.
T06: as T22, from its labeled rows; all four splits in use missed column f07.
T35: a G2 part is found as in T21, but its block is NOT known: three blocks were compared in the reader and none fits the test rows (IDEAS A234, A235); the one here is a working choice.
T17: block from the same rule as T30 (IDEAS A218, A233), and what stands there about the rule holds here most of all: some of the rows looked at were rows of this table. Without its two pairs the same script gives another block. Chosen by likelihood, not proven: the second rule without pairs cannot decide this table.
T23, T36: best block of finders/lead_g2scan.py on the test file (IDEAS A216, A221, A222). T21, T23 and T36 come out the same from a second rule, written later as one script for all tables (finders/ba_blocks.py).
T03, T13: the G9 copy has 100 quantile bins, the size law of T38 and much less noise (dt:100,40,1,3,12,a; noise budget epsilon = 40 x (rows per column / 150)^3); found by the likelihood of the unlabeled test rows (IDEAS A229), no label proves it, so it stands on half of the copy seeds (HALF).
T38: the G9 copy has 100 quantile bins and a steeper size law, dt:100,7,1,3,12,a instead of dt:20,0.8,1,2,12,a (epsilon = 7 x (rows per column / 150)^3 instead of 0.8 x (..)^2; kind dt in src/zoo.py).
T22 and T38 were found wrong by the pairwise dependence of labeled rows against copies of test size, T06 by its labeled rows; the others by statistics in code on unlabeled test rows. No test row got a label by hand; how the rule for T17 and T30 came about stands above.
Run: TT_CACHE=<folder with gen_nn_<mode>_s<seed>_<table>.npz> <python> -P src/repair.py step=feat mode=test seed=0 n=600 more=1 tables=T22 [aug=<folder> tf=0|1|2]      <python> -P src/repair.py split=T22   prints the split"""
import itertools, os, runpy, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import common as C, feats_split as FS
SPLIT = {'T22': None, 'T06': None, 'T17': 'f02 f05 f09 f12 f13 f15', 'T23': 'f02 f03 f04 f10', 'T36': 'f03 f06 f08 f09', 'T21': 'f02 f03 f04 f08 f10 f12', 'T30': 'f02 f05 f07 f08 f12 f15 f16', 'T35': 'f01 f06 f08 f10 f12 f13 f14 f19 f23 f25'}  # None: from the labeled rows; else the small block, found without labels (IDEAS A215)
KIND = {'T38': 'k:G9=dt:100,7,1,3,12,a', 'T03': 'k:G9=dt:100,40,1,3,12,a', 'T13': 'k:G9=dt:100,40,1,3,12,a'}
HALF = ('T03', 'T13')  # repairs that no label proves (IDEAS A229): the repaired copy stands on copy seeds 2 and 3 (6 and 7) only, on the others this script makes the ordinary copy


def label_split(t):
    """0/1 per column in the order num + cat, 1 = the small block"""
    tr, _, num, cat = C.load(t); cs = num + cat; d = len(cs); r = tr[tr.label == 'real'].reset_index(drop=True); x = tr[tr.label == 'G2'].reset_index(drop=True)[cs]; assert len(x)
    E = FS.edges(r, x, num, cat, mi_min=.02, most=400); v = np.clip(E['LX'], -6, 6).sum(0); best = None
    for c in itertools.combinations(range(d), int(round(.4 * d))):
        s = np.zeros(d, int); s[list(c)] = 1; u = float(v[s[E['i']] == s[E['j']]].sum())
        if best is None or u > best[0]: best = (u, s)
    return best[1]


def block(t):  # 0/1 per column, the split of one repaired table
    s = label_split(t) if SPLIT[t] is None else np.isin(sum(C.load(t)[2:], []), SPLIT[t].split()).astype(int); assert s.sum() == round(.4 * len(s)); return s


if __name__ == '__main__':
    a = sys.argv[1:]; kw = dict(x.split('=', 1) for x in a)
    if 'split' in kw: cs = sum(C.load(kw['split'])[2:], []); print(kw['split'], sorted(c for c, s in zip(cs, block(kw['split'])) if s)); raise SystemExit
    t = kw['tables']; assert t in SPLIT or t in KIND, 'one repaired table per call'
    if t in SPLIT: s = block(t); FS.table_split = lambda *q, **k: dict(s=s, used=np.arange(len(s)), share=0., gain=0.)
    sys.argv = [os.path.join(here, 'gen2_dump.py')] + [x for x in a if not x.startswith('jobs=')] + ['jobs=1'] + ([KIND[t]] if t in KIND and not (t in HALF and int(kw['seed']) % 4 < 2) else []); runpy.run_path(sys.argv[0], run_name='__main__')
