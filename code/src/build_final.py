"""One driver for the whole chain, from the competition files to the submission files (RULES M2).
Run: <python> -P src/build_final.py [seeds=0,1,2,3,4,5,6] [torch_py=<python with torch>] [icl_py=<python with tabicl 2.2.1 and a GPU>] [part=all|old|new|cpu|copies] [gen=0|1] [copies=0,1,2,3] [arms=V+N+W@0,1 ft=<folder>/ft_g{}.ckpt] [floor=G1:.5,G4:.5,G5:.5,G6:.3: IDEAS A177] [pop=1 qmin=1e-5: IDEAS A197, A192] [pres=1: IDEAS A189] [tables=T02,..: test of the arms on a few tables, no submission file]
part=old: every file up to 12-21; part=new: only the chain of 12-22 (IDEAS A111, A113, A121, A124, A125, A126), which does not read the old files; part=copies: only the last stage, on the finished part=new; part=cpu: everything of part=new that needs no GPU (all but src/icl_run.py and what reads it), for the rebuild from an empty cache (kernels/rebuild_kernel/make.py).
copies=<seeds>: last stage (IDEAS A131-A137): copies of the nine generators, one set per seed, scored inside each table with self-training on the test rows. Neural copies need a GPU (torch_py), so does the scoring (icl_py).
arms=<letters>: models of the last stage (IDEAS A152-A175), the mean of which enters the file; M = 25 more row features, N = these and the enlarged reference, V / W = M / N with the fine-tuned weights ft= (src/ft_icl.py). Own copy seeds per arm after @, else those of copies=.
Paths from TT_DATA, TT_CACHE, TT_SUBS (see common.py). Every step is a script of src/ with fixed seeds.
Outputs in TT_SUBS, with SHA-256 printed and written to build_final_sha.txt:
  b2_cs_lrz_lat_bag7.csv      the file scored 0.869 on the public board (ref 60092002)
  b2_cs_lrz_lat_d79_bag7.csv  + G7, G9 columns from the conditioned adversarial model (IDEAS A69)
  b2_cs_mix_d79_bag7.csv      + G2, G6 from squared normal scores, G5 from whitened inputs, G8 with tail features (A74)
  b2_det_sib_rel_bag7.csv     G columns of the first file; `synthetic` from the detector with sibling features (A87)
                              plus the one-sided exact-relation term (A86)
  b2_icl_mix_bag7.csv         part=new: `synthetic` = detector with in-context and digit-habit features plus the in-context rank terms (src/icl_post.py);
                              G columns of the A91 stack with G2 from the column split, G1 G5 G8 from in-context features, G3 from replica kinds, G6 = mean of digit habits and replica kinds
  b2_gen2_bag7.csv            copies=...: naming columns x Q^2 and `synthetic` = detector + relation + in-table term of the copies (src/gen2_post.py)
  c_<letters>_bag7.csv        arms=...: the same with the mean of the arms, in-table term with weight 3 (A161), G columns = naming columns^0.2 x Q (A171)"""
import hashlib, os, shutil, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import common as C
kw = dict(a.split('=', 1) for a in sys.argv[1:]); SEEDS = [int(s) for s in kw.get('seeds', '0,1,2,3,4,5,6').split(',')]
PY, TPY = sys.executable, kw.get('torch_py', sys.executable); N = len(SEEDS); t0 = time.time(); PART, IPY, GEN = kw.get('part', 'all'), kw.get('icl_py', sys.executable), kw.get('gen', '0') == '1'; COP = [s for s in kw.get('copies', '').split(',') if s]; assert PART in ('all', 'old', 'new', 'cpu', 'copies') and (PART != 'copies' or COP)

def run(py, script, *args, cache=None):
    r = subprocess.run([py, '-P', os.path.join(here, script), *args], capture_output=True, text=True, env=dict(os.environ, TT_CACHE=cache) if cache else None)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-4000:]); raise SystemExit(f'{script} {args} failed')
    print(f'[{(time.time() - t0) / 60:6.1f} min] {script} {" ".join(args)}', flush=True)

BASE = ['n_est=300', 'det=all', 'detm=blend', 'ext=1', 'cond=1', 'ssl=1', 'lat=1']
VAR = {'b2_cs_lrz_lat': ['att=pct', 'attm=lrz'], 'b2_cs_lrzq_lat': ['att=pct', 'attm=lrzq'], 'b2_cs_pctw': ['att=pctw', 'attm=lrz'], 'b2_cs_lrz_tail': ['att=pct', 'attm=lrz', 'tail=1'], 'b2_cs_lrz_lat_sib': ['att=pct', 'attm=lrz', 'sib=1'],
       'b2_stk_fp': ['att=pct', 'attm=lrzstk', 'tail=1', 'fp=1', 'attdrop=f_l,f_tup,f_s'],  # A91: naming stack
       'b2_stk_fp_rep2': ['att=pct', 'attm=lrzstk', 'tail=1', 'fp=1', 'rep2=1', 'attdrop=f_l,f_tup,f_s']}  # A109: + replica-kind features, G3 and G6 only
F = lambda p: ','.join(f'{p}_s{s}.csv' for s in SEEDS)


def old_chain():
    for s in SEEDS:
        for name, opt in VAR.items():
            run(PY, 'b2.py', 'test', f'seed={s}', *BASE, *opt, f'name={name}_s{s}')
        run(PY, 'dann_dump.py', f'seed={s}')
        run(TPY, 'dann_cols.py', f'seed={s}', f'infile=b2_cs_lrz_lat_s{s}.csv', f'name=b2_cs_lrz_lat_d79_s{s}')
    run(PY, 'bag.py', f'name=b2_cs_lrz_lat_bag{N}', f'files={F("b2_cs_lrz_lat")}')
    run(PY, 'bag.py', f'name=b2_cs_lrz_lat_d79_bag{N}', f'files={F("b2_cs_lrz_lat_d79")}')
    run(PY, 'mix_cols.py', f'base=b2_cs_lrz_lat_d79_bag{N}.csv', f'files={F("b2_cs_lrzq_lat")}', 'cols=G2,G6', 'name=tmp_mix1')
    run(PY, 'mix_cols.py', 'base=tmp_mix1.csv', f'files={F("b2_cs_pctw")}', 'cols=G5', 'name=tmp_mix2')
    run(PY, 'mix_cols.py', 'base=tmp_mix2.csv', f'files={F("b2_cs_lrz_tail")}', 'cols=G8', f'name=b2_cs_mix_d79_bag{N}')
    run(PY, 'bag.py', f'name=b2_cs_lrz_lat_sib_bag{N}', f'files={F("b2_cs_lrz_lat_sib")}')
    run(PY, 'rel_post.py', f'base=b2_cs_lrz_lat_sib_bag{N}.csv', 'name=tmp_sib_rel', 'seeds=' + ','.join(map(str, SEEDS)))
    run(PY, 'mix_cols.py', 'base=tmp_sib_rel.csv', f'files=b2_cs_lrz_lat_bag{N}.csv', 'cols=' + ','.join(C.GENS), f'name=b2_det_sib_rel_bag{N}')
    # A91 candidate: naming columns of the stack, synthetic of the sibling + relation file
    run(PY, 'bag.py', f'name=b2_stk_fp_bag{N}', f'files={F("b2_stk_fp")}')
    run(PY, 'mix_cols.py', f'base=b2_det_sib_rel_bag{N}.csv', f'files=b2_stk_fp_bag{N}.csv', 'cols=G1,G2,G3,G4,G5,G6,G7,G8,G9', f'name=b2_det_sib_rel_nstk_bag{N}')
    # A99 candidate: in-table PU rank mixed into the bagged detector score, then the relation term; naming columns of the A91 stack
    run(PY, 'pu_post.py', f'base=b2_cs_lrz_lat_sib_bag{N}.csv', 'name=tmp_sib_pu', 'w=0.3', 'seeds=' + ','.join(map(str, SEEDS)))
    run(PY, 'rel_post.py', 'base=tmp_sib_pu.csv', 'name=tmp_sib_pu_rel', 'seeds=' + ','.join(map(str, SEEDS)))
    run(PY, 'mix_cols.py', 'base=tmp_sib_pu_rel.csv', f'files=b2_stk_fp_bag{N}.csv', 'cols=G1,G2,G3,G4,G5,G6,G7,G8,G9', f'name=b2_det_sib_pu_rel_nstk_bag{N}')
    # A99 candidates: label-free in-table replica detector mixed into `synthetic` (feats_rep2 test-mode caches are built on first use, about 9 min per seed)
    run(PY, 'rep_post.py', f'base=b2_det_sib_rel_bag{N}.csv', f'name=b2_det_sib_rel_rep_bag{N}', 'seeds=' + ','.join(map(str, SEEDS)))
    run(PY, 'rep_post.py', f'base=b2_det_sib_rel_nstk_bag{N}.csv', f'name=b2_det_sib_rel_rep_nstk_bag{N}', 'seeds=' + ','.join(map(str, SEEDS)))
    # A109 candidate: G3, G6 columns from the naming stack with replica-kind features
    run(PY, 'bag.py', f'name=b2_stk_fp_rep2_bag{N}', f'files={F("b2_stk_fp_rep2")}')
    run(PY, 'mix_cols.py', f'base=b2_det_sib_rel_rep_nstk_bag{N}.csv', f'files=b2_stk_fp_rep2_bag{N}.csv', 'cols=G3,G6', f'name=b2_det_sib_rel_rep_nstk36_bag{N}')

STK = ['att=pct', 'attm=lrzstk', 'tail=1', 'fp=1', 'attdrop=f_l,f_tup,f_s']  # A91
NEW = {'b2_stk_fp': STK, 'b2_stk_fp_rep2': STK + ['rep2=1'], 'b2_stk_spl': STK + ['spl=1'], 'b2_stk_icl': STK + ['icl=1'], 'b2_stk_heap': STK + ['heap=1']}


def features():
    """in-context features need a GPU (src/icl_run.py, about 20 min per seed on a T4) and are skipped when their caches are there; the others run on the CPU and read their own caches (a table without a digit grid or a split has no file)"""
    have = lambda x, s: all(os.path.exists(os.path.join(C.CACHE, f'{x}_test_s{s}_{t}.parquet')) for t in C.TABLES)
    for s in SEEDS:
        if not have('b2icl', s): run(PY, 'icl_dump.py', 'mode=test', f'seed={s}', 'jobs=3'); PART == 'cpu' or run(IPY, 'icl_run.py', 'mode=test', f'seed={s}')
        run(PY, 'feats_split.py', 'mode=test', f'seed={s}', 'jobs=3')
        run(PY, 'feats_heap.py', 'mode=test', f'seed={s}', 'jobs=3')
        if GEN and not have('b2gen', s): run(PY, 'gen_dump.py', 'mode=test', f'seed={s}', 'jobs=3'); run(IPY, 'icl_run.py', 'mode=test', f'seed={s}', 'arms=gen')


def new_chain():
    features(); SD = 'seeds=' + ','.join(map(str, SEEDS))
    for s in SEEDS:
        for name, opt in NEW.items():
            if PART == 'cpu' and name == 'b2_stk_icl': continue  # reads the output of icl_run.py
            if PART in ('new', 'cpu') or name not in VAR: run(PY, 'b2.py', 'test', f'seed={s}', *BASE, *opt, f'name={name}_s{s}')
    if PART == 'cpu': return
    run(PY, 'bag.py', 'name=tmp_new0', f'files={F("b2_stk_fp")}')
    run(PY, 'mix_cols.py', 'base=tmp_new0.csv', f'files={F("b2_stk_spl")}', 'cols=G2', 'name=tmp_new1')  # A121 / A126
    run(PY, 'mix_cols.py', 'base=tmp_new1.csv', f'files={F("b2_stk_icl")}', 'cols=G1,G5,G8', 'name=tmp_new2')  # A113 / A126
    run(PY, 'mix_cols.py', 'base=tmp_new2.csv', f'files={F("b2_stk_fp_rep2")}', 'cols=G3', 'name=tmp_new3')  # A109
    run(PY, 'mix_cols.py', 'base=tmp_new3.csv', f'files={F("b2_stk_fp_rep2")},{F("b2_stk_heap")}', 'cols=G6', 'name=tmp_new4')  # A109 and A126
    run(PY, 'icl_post.py', 'mode=test', 'base=tmp_new4.csv', f'name=b2_icl{"_gen" if GEN else ""}_mix_bag{N}', SD, 'icl=1', 'heap=1', f'gen={int(GEN)}')  # A111, A113, A124, A125


ARM = {'M': (False, False), 'V': (False, True), 'N': (True, False), 'W': (True, True)}  # (enlarged reference A152, fine-tuned weights A159); all four with the features of A153
ARMS = [(x.split('@') + [kw.get('copies', '')])[:2] for x in kw.get('arms', '').split('+') if x]; TAB = kw['tables'].split(',') if 'tables' in kw else C.TABLES; assert all(g in ARM for g, _ in ARMS) and (not any(ARM[g][1] for g, _ in ARMS) or '{}' in kw.get('ft', '')), 'arms= from M N V W; V and W need ft='


def link(x, s, a, b):
    os.makedirs(b, exist_ok=True)
    for t in TAB:
        f = f'{x}_test_s{s}_{t}.npz'
        if not os.path.exists(os.path.join(b, f)): shutil.copy2(os.path.join(a, f), os.path.join(b, f))


def arm(g, s):
    """one arm on the test rows for one copy seed -> cache/icl_gen2<g>2_test_s<s>_*; the arms with the same inputs share the features; N and W read the first pass of the base (icl_gen2s0) and score every third of the test rows apart"""
    out = lambda t: os.path.join(C.CACHE, f'icl_gen2{g}2_test_s{s}_{t}.npz'); aug, ft = ARM[g]; D = []; tab = ['tables=' + ','.join(TAB)] if 'tables' in kw else []
    if all(os.path.exists(out(t)) for t in TAB): return
    for k in (0, 1, 2) if aug else (None,):
        inp = os.path.join(C.CACHE, f'arm_{"aug" if aug else "more"}{s}' + (f'_{k}' if aug else '')); d = f'{inp}_{g}'; link('gen_nn', s, C.CACHE, inp)
        run(PY, 'gen2_dump.py', 'step=feat', 'mode=test', f'seed={s}', 'n=600', 'jobs=3', 'more=1', *([f'aug={C.CACHE}', f'tf={k}'] if aug else []), *tab, cache=inp); link('icl_gin2', s, inp, d)
        run(IPY, 'icl_self.py', 'mode=test', f'seed={s}', 'variants=s2', *([f'ft={os.path.abspath(kw["ft"])}'] if ft else []), *tab, cache=d); D.append(d)
    if aug: run(PY, 'icl_merge.py', f'seed={s}', 'dirs=' + ','.join(D), f'out={inp[:-2]}_{g}m', *tab); D = [f'{inp[:-2]}_{g}m']
    for t in TAB: shutil.copy2(os.path.join(D[0], f'icl_gen2s2_test_s{s}_{t}.npz'), out(t))


def copies():
    """every step skips a file that exists, except step=src and the neural fits, which run only when the scores of the seed are missing"""
    have = lambda x, s: all(os.path.exists(os.path.join(C.CACHE, f'{x}_test_s{s}_{t}.npz')) for t in TAB)
    for s in COP:
        a = ['mode=test', f'seed={s}', *(['tables=' + ','.join(TAB)] if 'tables' in kw else [])]
        if have('icl_gen2s2', s): continue
        if not have('icl_gin2', s):
            if not have('gen_nn', s): run(PY, 'gen2_dump.py', 'step=src', *a, 'jobs=3'); run(TPY, 'gen_nn.py', *a, 'n=2000')
            run(PY, 'gen2_dump.py', 'step=feat', *a, 'n=600', 'jobs=3')
        run(IPY, 'icl_self.py', *a, 'variants=s2'); assert have('icl_gen2s2', s), f'copies seed {s} incomplete'
    for g, ss in ARMS:
        for s in ss.split(','): assert s in COP, f'arm {g}: copy seed {s} is not in copies='; arm(g, s)
    if 'tables' in kw: return
    if not ARMS: run(PY, 'gen2_post.py', f'base=b2_icl_mix_bag{N}.csv', f'name=b2_gen2_bag{N}', 'seeds=' + ','.join(COP), 'detseeds=' + ','.join(map(str, SEEDS)))
    if ARMS and kw.get('pop') == '1': run(PY, 'pop_size.py')  # table sizes (IDEAS A197)
    base = f'b2_icl_mix_bag{N}.csv'
    if ARMS and kw.get('cross') == '1':  # cross-table naming model trained on the test rows of the other tables, in the place of the naming stack (IDEAS A199); reads the inputs of arm V, seed 0: crossin=<folder> or the folder arm() makes
        inp = kw.get('crossin', os.path.join(C.CACHE, 'arm_more0')); assert all(os.path.exists(os.path.join(inp, f'icl_gin2_test_s0_{t}.npz')) for t in TAB), f'no inputs of arm V in {inp}: crossin='
        if not os.path.exists(os.path.join(C.CACHE, 'dann_mat_s0.npz')): run(PY, 'dann_dump.py', 'seed=0')
        run(PY, 'cross_name.py', f'base={base}', f'name=x_cross_bag{N}', 'arm=' + '+'.join(f'gen2{g}2@{ss}' for g, ss in ARMS), 'seeds=' + ','.join(COP), f'inputs={os.path.abspath(inp)}'); base = f'x_cross_bag{N}.csv'
    if ARMS: run(PY, 'gen2_post.py', f'base={base}', f'name=c_{"".join(g for g, _ in ARMS).lower()}_bag{N}', 'seeds=' + ','.join(COP), 'detseeds=' + ','.join(map(str, SEEDS)), 'arm=' + '+'.join(f'gen2{g}2@{ss}' for g, ss in ARMS), 'w=3', 'q=1', 'a=0.2', *([f'floor={kw["floor"]}'] if 'floor' in kw else []), *(['pres=1'] if kw.get('pres') == '1' else []), *([f'{k}={kw[k]}' for k in ('pop', 'qmin') if k in kw]))


if PART in ('all', 'old'): old_chain()
if PART in ('all', 'new', 'cpu'): new_chain()
if COP and PART != 'old': copies()
out = []
for f in sorted(os.listdir(C.SUBS)):
    if f.endswith('.csv') and not f.startswith('tmp_'): out.append(f'{hashlib.sha256(open(os.path.join(C.SUBS, f), "rb").read()).hexdigest()}  {f}')
open(os.path.join(C.SUBS, 'build_final_sha.txt'), 'w', encoding='utf-8').write('\n'.join(out) + '\n'); print('\n'.join(x for x in out if 'bag' in x))
