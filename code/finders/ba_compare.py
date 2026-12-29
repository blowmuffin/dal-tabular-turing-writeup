"""blockaudit R7, last step: the blocks of ba_blocks.py against the blocks in src/repair.py (SPLIT) and against the blocks of the labeled G2 rows (repair.label_split; T05 T06 T22 T29). Only this file knows the blocks in use.
For every table: block found by the rule, gain of both blocks under the same likelihood, swaps between them, points that a change from the block in use to the found one would bring (ba_blocks.worth).
.venv/Scripts/python.exe -P ba_compare.py tables=T17,T30 seed=1 nn=cache/tv1 [labels=0|1|hidden] out=<csv>"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ba_blocks import *; import repair as RP
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[1:]); seed = int(kw.get('seed', 0))
    for t in kw['tables'].split(','):
        r, T = run(t, seed, kw.get('nn'), kw.get('labels', '0')); known = RP.block(t) if t in RP.SPLIT else RP.label_split(t); s = key(np.isin(T.cs, r['block'].split())); g = T.value(known); pts, a = T.worth(s, [key(known)]); q = dict(table=t, seed=seed, labels=kw.get('labels', '0'), block=r['block'], gain=r['gain'], rows=r['rows'], mark=r['mark'], present=r['present'], repair=r['repair'], better=r['better'], points=r['points'], known=' '.join(sorted(c for c, v in zip(T.cs, known) if v)), swaps_off=swaps(s, known), gain_known=round(g, 1), rows_known=round(T.memo[key(known)][1]), second=r['second'], gain_second=r['gain_second'], points_found_for_known=round(pts, 3))
        print(f"{t} seed {seed} labels {q['labels']}: rule {q['block']} {q['gain']} ({q['rows']} rows, mark {q['mark']}, {'REPAIR' if q['repair'] else 'present' if q['present'] else '-'}) | known {q['known']} {q['gain_known']} ({q['rows_known']} rows) | {q['swaps_off']} swaps apart | points of a change to the rule's block {q['points_found_for_known']}", flush=True)
        if 'out' in kw: pd.DataFrame([q]).to_csv(kw['out'], mode='a', header=not os.path.exists(kw['out']), index=False)
