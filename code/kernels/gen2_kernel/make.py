"""Builds the private Kaggle GPU kernel of the generator copies (IDEAS A131 / A132): src/ is packed into the script, the competition files are attached, no dataset is used. Chain per job: gen2_dump step=src, gen_nn (two processes per GPU), gen2_dump step=feat, icl_run arms=gen2.
KAGGLE_OWNER=<account> python -P kernels/gen2_kernel/make.py name=<slug suffix> jobs=test:0,cv:1 [n=600] [only=nn: the neural fits alone | only=self: features and self-training on the finished neural fits of the kernel nn=<slug> [ftw=<slug>: with the fine-tuned weights, arm V with x=more=1] | only=icl: the base in-context step src/icl_run.py on the matrices of the CPU rebuild, first=dal-rebuild-cpu | only=chain: everything up to the self-training, x=<option> for gen2_dump, e.g. x=share=.33 | only=ft: fine-tuning, IDEAS A159, jobs=cv:1,cv:2 x="minutes=90 lr=2e-5" | only=aug: IDEAS A152 on test, jobs=test:<seed>:<third>,.. nn=<slug of the neural fits> first=<slug of the pass-1 results> [x=more=1: IDEAS A156] [ftw=<slug of the fine-tuned weights>: IDEAS A168] [virt=<slugs of make_feat.py and make_virt.py, comma>: with only=ft jobs=none, IDEAS A169 / A173] [pair=<slugs of make_feat.py subs=0,1, comma>: with only=ft, IDEAS A181 / A182] [ll=1: IDEAS A158] [rep=1: with only=self or only=aug, computes the tables with repaired copies (src/repair.py, IDEAS A211 / A212) a second time and puts them under rep/ in the output; the normal files do not change]]  -> kernels/gen2_kernel/<name>/ ; then: python -m kaggle kernels push -p kernels/gen2_kernel/<name> --accelerator NvidiaTeslaT4"""
import ast, base64, io, json, os, sys, zipfile
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(os.path.dirname(here)); OWNER = os.environ['KAGGLE_OWNER']; kw = dict(a.split('=', 1) for a in sys.argv[1:]); name = kw['name']; out = os.path.join(here, name); os.makedirs(out, exist_ok=True)
RT = sorted({k for n in ast.parse(open(os.path.join(root, 'src', 'repair.py'), encoding='utf-8').read()).body if isinstance(n, ast.Assign) and n.targets[0].id in ('SPLIT', 'KIND') for k in ast.literal_eval(n.value)})  # tables with a repaired copy, the only list of them is in src/repair.py
b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(os.path.join(root, 'src'))):
        if f.endswith('.py'): z.writestr(zipfile.ZipInfo(f, (2026, 12, 16, 0, 0, 0)), open(os.path.join(root, 'src', f), 'rb').read())
code = f'''# Copies of the generators for dal-tabular-turing (private), all fitted on the competition files. Pretrained model: TabICLv2, tabicl==2.2.1 (BSD-3-Clause), checkpoints of 2026-02-12 (BSD-3-Clause, Hugging Face jingang/TabICL).
import base64, glob, io, os, subprocess, sys, time, zipfile
JOBS, ONLY, N, X = {kw["jobs"].split(",")!r}, {kw.get("only", "")!r}, {kw.get("n", "600")!r}, {kw.get("x", "")!r}; LL = {kw.get("ll", "0") == "1"!r}
REP = {RT if kw.get('rep') == '1' else []!r}
SRC = "{base64.b64encode(b.getvalue()).decode()}"
W = '/kaggle/working'; code = '/tmp/src'; cache = '/tmp/cache'; os.makedirs(cache, exist_ok=True); zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC))).extractall(code)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tabicl==2.2.1'], check=True)
data = [r for r, d, f in os.walk('/kaggle/input') if 'sample_submission.csv' in f][0]; env = dict(os.environ, TT_DATA=data, TT_CACHE=cache, TT_SUBS=W, HF_HUB_DISABLE_TELEMETRY='1', OMP_NUM_THREADS='1'); t0 = time.time()
import torch; n = torch.cuda.device_count(); print('gpus', n, [torch.cuda.get_device_name(i) for i in range(n)], 'torch', torch.__version__, flush=True)
import importlib.metadata as im; print({{k: im.version(k) for k in ('tabicl', 'numpy', 'pandas', 'scikit-learn', 'lightgbm')}}, flush=True)
def go(job, gpu):
    if job[:2] == 'R:':  # IDEAS A211 / A212: the tables with repaired copies once more in their own folder, everything else as in the normal run
        m, s, *k = job.split(':')[1:]; d = '/tmp/r' + s + ('f' + k[0] if k else ''); os.makedirs(d, exist_ok=True); [os.symlink(f'{{cache}}/gen_nn_{{m}}_s{{s}}_{{t}}.npz', f'{{d}}/gen_nn_{{m}}_s{{s}}_{{t}}.npz') for t in REP]; L = f'{{W}}/log_rep_{{m}}_{{s}}' + ('_' + k[0] if k else ''); a = f'mode={{m}} seed={{s}}'; p = f'{{sys.executable}} -P {{code}}/'
        c = [f'{{p}}repair.py step=feat {{a}} {{f"aug={{cache}} tf={{k[0]}}" if k else ""}} {{X}} n={{N}} tables={{t}}' for t in REP] + [f'{{p}}icl_self.py {{a}} variants=s2{{FT}} tables={{",".join(REP)}}']
        return subprocess.Popen('( ' + ' && '.join(c) + f' ) > {{L}}.txt 2>&1', shell=True, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu), TT_CACHE=d), executable='/bin/bash')
    m, s = job.split(':')[:2]; e = dict(env, CUDA_VISIBLE_DEVICES=str(gpu)); p = f'{{sys.executable}} -P {{code}}/'; a = f'mode={{m}} seed={{s}}'; L = f'{{W}}/log_{{m}}_{{s}}'
    nn = ' & '.join(f'{{p}}gen_nn.py {{a}} n={{N}} threads=1 part={{k}}/2 > {{L}}_nn{{k}}.txt 2>&1' for k in range(2))
    if ONLY == 'aug':
        k = job.split(':')[2]; d = f'/tmp/a{{s}}f{{k}}'; os.makedirs(d, exist_ok=True); [os.symlink(f, os.path.join(d, os.path.basename(f))) for f in glob.glob(f'{{cache}}/gen_nn_{{m}}_s{{s}}_*')]; L = f'{{W}}/log_{{m}}_{{s}}_{{k}}'; e['TT_CACHE'] = d
        ll = f'{{p}}gen2_ll.py in={{d}} out={{d}}ll {{a}} jobs=2 >> {{L}}.txt 2>&1 && export TT_CACHE={{d}}ll && ' if LL else ''  # IDEAS A158
        return subprocess.Popen(f'{{p}}gen2_dump.py step=feat {{a}} aug={{cache}} tf={{k}} {{X}} n={{N}} jobs=2 > {{L}}.txt 2>&1 && {{ll}}{{p}}icl_self.py {{a}} variants=s2{{FT}} >> {{L}}.txt 2>&1', shell=True, env=e, executable='/bin/bash')
    if ONLY == 'chain': u = 'u=1' if m == 'cv' else ''; return subprocess.Popen(f'{{p}}gen2_dump.py step=src {{a}} {{X}} jobs=2 > {{L}}.txt 2>&1 && ( {{nn}} & wait ) && {{p}}gen2_dump.py step=feat {{a}} {{X}} {{u}} n={{N}} jobs=2 >> {{L}}.txt 2>&1 && {{p}}icl_self.py {{a}} variants=s2 >> {{L}}.txt 2>&1', shell=True, env=e, executable='/bin/bash')
    if ONLY == 'self': return subprocess.Popen(f'{{p}}gen2_dump.py step=feat {{a}} {{X}} n={{N}} jobs=2 > {{L}}.txt 2>&1 && {{p}}icl_self.py {{a}} variants=s2{{FT}} >> {{L}}.txt 2>&1', shell=True, env=e, executable='/bin/bash')
    if ONLY == 'icl': return subprocess.Popen(f'{{p}}icl_run.py {{a}} {{X}} > {{L}}.txt 2>&1', shell=True, env=e, executable='/bin/bash')
    if ONLY == 'nn': return subprocess.Popen(f'{{p}}gen2_dump.py step=src {{a}} jobs=2 > {{L}}.txt 2>&1 && ( {{nn}} & wait )', shell=True, env=e, executable='/bin/bash')
    return subprocess.Popen(f'{{p}}gen2_dump.py step=src {{a}} jobs=2 > {{L}}.txt 2>&1 && ( {{nn}} & wait ) && {{p}}gen2_dump.py step=feat {{a}} n={{N}} jobs=2 >> {{L}}.txt 2>&1 && {{p}}icl_run.py {{a}} arms=gen2 >> {{L}}.txt 2>&1', shell=True, env=e, executable='/bin/bash')
for r, d, f in os.walk('/kaggle/input') if ONLY in ('self', 'aug', 'ft') else []:
    if 'gen2_out.zip' in f: zipfile.ZipFile(os.path.join(r, 'gen2_out.zip')).extractall(cache); print('neural fits', len(glob.glob(cache + '/gen_nn_*')), 'pass-1 results', len(glob.glob(cache + '/icl_gen2s0_*')), flush=True)
if ONLY == 'icl':  # matrices of src/icl_dump.py from kernels/rebuild_kernel
    for f in [os.path.join(r, 'cache_cpu.zip') for r, d, f in os.walk('/kaggle/input') if 'cache_cpu.zip' in f]: z = zipfile.ZipFile(f); z.extractall(cache, [n for n in z.namelist() if n.startswith('icl_in_')])
    need = [j.split(':')[:2] for j in JOBS]; have = [len(glob.glob(f'{{cache}}/icl_in_{{m}}_s{{s}}_*')) for m, s in need]; print('matrices per job', have, flush=True); assert min(have) >= 38, 'matrices missing'
FT = ([' ft=' + os.path.join(r, 'ft_g{{}}.ckpt') for r, d, f in os.walk('/kaggle/input') if 'ft_g0.ckpt' in f] or [''])[0] if ONLY in ('aug', 'self') else ''; print('fine-tuned weights:', FT or 'none', flush=True); assert FT or not {'ftw' in kw!r}, 'weights not attached'
if ONLY == 'ft':  # IDEAS A159: features of the cv seeds, then one group of tables per GPU
    sh = lambda c, g='0': subprocess.Popen(c, shell=True, env=dict(env, CUDA_VISIBLE_DEVICES=g), executable='/bin/bash'); D = []
    for j in [j for j in JOBS if ':' in j]:
        m, s = j.split(':'); q = f'{{sys.executable}} -P {{code}}/'; o = f'/tmp/f_{{m}}{{s}}'; print(j, 'features', sh(f'{{q}}gen2_dump.py step=feat mode={{m}} seed={{s}} {{"more=1" if "more=1" in X else ""}} n={{N}} jobs=4 > {{W}}/feat_{{m}}{{s}}.txt 2>&1' + (f' && {{q}}gen2_ll.py in={{cache}} out={{o}} mode={{m}} seed={{s}} jobs=4 >> {{W}}/feat_{{m}}{{s}}.txt 2>&1' if LL else f' && mkdir -p {{o}} && mv {{cache}}/icl_gin2_* {{o}}/')).wait(), 'min %.1f' % ((time.time() - t0) / 60), flush=True); D.append(f'{{o}}:{{"t" if m == "test" else ""}}{{s}}')
    for i, r in enumerate(sorted(r for r, d, f in os.walk('/kaggle/input') if 'virt_out.zip' in f)):  # training rows made on CPU: kernels/grid_kernel/make_feat.py (IDEAS A169), make_virt.py (A173)
        v = f'/tmp/virt{{i}}'; zipfile.ZipFile(os.path.join(r, 'virt_out.zip')).extractall(v); F = os.listdir(v); E = sorted({{tuple(x.split('_')[2:4]) for x in F}}); print(r, 'files', len(F), E, flush=True); D += [f'{{v}}:{{"t" if m == "test" else ""}}{{s[1:]}}' for m, s in E]
    D = sorted(D, key=lambda x: (x.rsplit(':', 1)[1].startswith('t'), any('w' in os.path.basename(y).split('_')[-1] for y in glob.glob(x.rsplit(':', 1)[0] + '/*')), x)); print('sources', D, flush=True)  # cv first: the held-out tasks stay those of A159
    PR = []
    for i, r in enumerate(sorted(r for r, d, f in os.walk('/kaggle/input') if 'pair_out.zip' in f)):  # IDEAS A181 / A182: copies with other parents, folders 0/ and 1/, made by make_feat.py subs=0,1
        v = f'/tmp/pair{{i}}'; zipfile.ZipFile(os.path.join(r, 'pair_out.zip')).extractall(v); F = [os.listdir(v + '/' + b) for b in '01']; assert sorted(F[0]) == sorted(F[1]), r; E = sorted({{tuple(x.split('_')[2:4]) for x in F[0]}}); print(r, 'pairs', len(F[0]), E, flush=True); PR += [f'{{v}}/0+{{v}}/1:{{"t" if m == "test" else ""}}{{s[1:]}}' for m, s in E]
    assert len({kw.get('pair', '').split(',')!r}) <= len(PR) or not {'pair' in kw!r}, 'pairs not attached'; X += ' pair=' + ','.join(PR) if PR else ''
    I = [os.path.join(r, 'ft_g0.ckpt') for r, d, f in os.walk('/kaggle/input') if 'ft_g0.ckpt' in f]; X += ' init=' + I[0].replace('ft_g0', 'ft_g{{}}') if I else ''; print('options', X, flush=True)
    P = [sh(f'{{sys.executable}} -P {{code}}/ft_icl.py dirs={{",".join(D)}} mode=cv group={{g}} out={{W}}/ft_g{{g}}.ckpt {{X}} 2>&1 | tee {{W}}/ft_{{g}}.txt', str(g % max(n, 1))) for g in (0, 1)]; print('training exit', [q.wait() for q in P], 'min %.1f' % ((time.time() - t0) / 60), flush=True); raise SystemExit
todo, run = list(JOBS) + ['R:' + j for j in JOBS if REP], {{}}
while todo or run:
    for g in range(max(n, 1)):
        if g in run and run[g][1].poll() is not None: print(run[g][0], 'exit', run[g][1].returncode, 'min %.1f' % ((time.time() - t0) / 60), flush=True); del run[g]
        if g not in run and todo: j = todo.pop(0); run[g] = (j, go(j, g))
    time.sleep(5)
sys.path.insert(0, code); os.environ.update(env); import common as C, feats_gen2 as F
for j in JOBS if not ONLY else []:
    m, s = j.split(':')
    for t in C.TABLES:
        a = F.probs(t, m, int(s))
        if a is None: print('missing', j, t); continue
        F.addon(t, m, int(s))
if ONLY == 'aug':  # one file per seed and table from the three thirds
    for s in sorted({{j.split(':')[1] for j in JOBS}}): print(subprocess.run([sys.executable, '-P', code + '/icl_merge.py', f'seed={{s}}', 'dirs=' + ','.join(f'/tmp/a{{s}}f{{k}}' + ('ll' if LL else '') for k in range(3)), 'out=/tmp/merged'], env=env, capture_output=True, text=True), flush=True)
if REP and ONLY == 'aug':
    for s in sorted({{j.split(':')[1] for j in JOBS}}): print('rep', subprocess.run([sys.executable, '-P', code + '/icl_merge.py', f'seed={{s}}', 'dirs=' + ','.join(f'/tmp/r{{s}}f{{k}}' for k in range(3)), 'out=/tmp/rmerged', 'tables=' + ','.join(REP)], env=env, capture_output=True, text=True), flush=True)
with zipfile.ZipFile(W + '/gen2_out.zip', 'w', zipfile.ZIP_STORED) as z:
    for f in sorted(glob.glob(('/tmp/rmerged' if ONLY == 'aug' else '/tmp/r[0-9]') + '/icl_gen2s2_*')) if REP else []: z.write(f, 'rep/' + os.path.basename(f))
    for f in sorted(glob.glob(('/tmp/merged' if ONLY == 'aug' else cache) + '/*')):
        if os.path.basename(f).startswith(('b2gen2_', 'gen2p_', 'icl_gen2_', 'icl_gen2s') + (('icl_ssl_', 'icl_rep_', 'icl_cond_') if ONLY == 'icl' else () if ONLY in ('self', 'aug') else ('gen_nn_',))): z.write(f, os.path.basename(f))
    if ONLY == 'aug':  # a table missing in one third stops the merge: keep the thirds, so that hours of GPU are not lost
        ns = len({{j.split(':')[1] for j in JOBS}}); have = len(glob.glob('/tmp/merged/icl_gen2s2_*'))
        if have < ns * len(C.TABLES): print('INCOMPLETE: merged', have, 'of', ns * len(C.TABLES), 'files, the thirds are in the zip under thirds/', flush=True); [z.write(f, 'thirds/' + '/'.join(f.replace(os.sep, '/').split('/')[-2:])) for f in sorted(glob.glob('/tmp/a*f*/icl_gen2s2_*'))]
    K = {{}}
    for n_ in z.namelist(): k_ = n_.rsplit('_', 1)[0]; K[k_] = K.get(k_, 0) + 1
    print('files in the output', K, flush=True)
print('done %.1f min' % ((time.time() - t0) / 60))
'''
open(os.path.join(out, 'run.py'), 'w', encoding='utf-8', newline='\n').write(code)
slug = f'dal-gen2-{name}'; json.dump(dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script', is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=['dal-tabular-turing'], kernel_sources=[f'{OWNER}/{kw[k]}' for k in ('nn', 'first', 'ftw') if k in kw] + [f'{OWNER}/{v}' for v in (kw.get('virt', '') + ',' + kw.get('pair', '')).split(',') if v]), open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8'), indent=1); print(out, len(code))
