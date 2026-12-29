"""Private Kaggle CPU notebook, last step of the rebuild from an empty cache (RULES M2): joins the outputs of the CPU notebook (dal-rebuild-cpu) and of the six GPU notebooks (rbnn, rbself, rbicl, rbv, rbn, rbw) and makes the submission files c8 and c10 with src/build_final.py, the published commands. No GPU, no pretrained model.
KAGGLE_OWNER=<account> python -P kernels/rebuild_kernel/make_end.py [name=end] [s8=1, with rep=1: also rb_c15.csv, V and W on copy seeds 0 to 7 from the notebooks sdself, sdv, sdw (IDEAS A230)] [rep=1: also rb_rep.csv = c10 with the tables of src/repair.py on repaired copies, from the files under rep/ in the outputs of rbv, rbn, rbw] ; then: python -m kaggle kernels push -p kernels/rebuild_kernel/<name>
Output: rb_c8.csv, rb_c10.csv, with rep=1 rb_c14.csv (repairs on all copy seeds) and rb_rep.csv (also those of HALF), the base file, SHA-256 of all; compared with the uploaded files by check/cmp_final.py.
Local test: RB_I=<folder with one folder per notebook> RB_W=<out> RB_R=<empty work folder> RB_D=<data> <python> kernels/rebuild_kernel/<name>/run.py"""
import ast, base64, io, json, os, re, sys, zipfile
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(os.path.dirname(here)); OWNER = os.environ['KAGGLE_OWNER']; kw = dict(a.split('=', 1) for a in sys.argv[1:]); name = kw.get('name', 'end'); out = os.path.join(here, name); os.makedirs(out, exist_ok=True); b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(os.path.join(root, 'src'))):
        if f.endswith('.py'): z.writestr(zipfile.ZipInfo(f, (2026, 12, 16, 0, 0, 0)), open(os.path.join(root, 'src', f), 'rb').read())
RT = sorted({k for n in ast.parse(open(os.path.join(root, 'src', 'repair.py'), encoding='utf-8').read()).body if isinstance(n, ast.Assign) and n.targets[0].id in ('SPLIT', 'KIND') for k in ast.literal_eval(n.value)})  # tables with a repaired copy, the only list of them is in src/repair.py
HT = sorted(k for n in ast.parse(open(os.path.join(root, 'src', 'repair.py'), encoding='utf-8').read()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'HALF' for k in ast.literal_eval(n.value)); assert set(HT) <= set(RT)  # repaired on copy seeds 2 and 3 only
lock = dict(re.findall(r'^([A-Za-z0-9_.-]+)==([^\s;]+)', open(os.path.join(root, 'requirements', 'cpu.txt'), encoding='utf-8').read(), re.M)); pins = [f'{k}=={lock[k]}' for k in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'lightgbm', 'pyarrow', 'joblib', 'threadpoolctl', 'python-dateutil', 'tzdata', 'six') if k in lock]
FROM = dict(cpu='dal-rebuild-cpu', nn='dal-gen2-rbnn', self='dal-gen2-rbself', icl='dal-gen2-rbicl', V='dal-gen2-rbv', N='dal-gen2-rbn', W='dal-gen2-rbw', **(dict(self8='dal-gen2-sdself', V8='dal-gen2-sdv', W8='dal-gen2-sdw') if kw.get('s8') == '1' else {}))
S8 = '''    take('self8', 'icl_gen2s2_test_', 'icl_gen2s2_test_')  # copy seeds 4 to 7 of V and W; repair.py itself leaves the tables of HALF ordinary on seeds 4 and 5
    for a in 'VW': take(a + '8', 'icl_gen2s2_test_', f'icl_gen2{a}2_test_'); take(a + '8', 'rep/icl_gen2s2_test_', f'icl_gen2{a}2_test_', n=%d)
    F[2:4] = ['copies=0,1,2,3,4,5,6,7', 'arms=V+N@0,1,2,3+W+W']; last('rb_c15')
''' % (4 * len(RT)) if kw.get('s8') == '1' else ''
code = f'''# Last step of the rebuild (private): competition files and the outputs of our own rebuild notebooks only.
import base64, collections, glob, hashlib, io, os, shutil, subprocess, sys, time, zipfile
SRC = "{base64.b64encode(b.getvalue()).decode()}"
FROM = {FROM!r}
os.environ.update(OMP_WAIT_POLICY='PASSIVE', GOMP_SPINCOUNT='0', PYTHONUNBUFFERED='1')  # waiting threads sleep; the number of threads, so the result, stays
W = os.environ.get('RB_W', '/kaggle/working'); R = os.environ.get('RB_R', '/tmp/r'); I = os.environ.get('RB_I', '/kaggle/input'); [os.makedirs(R + d, exist_ok=True) for d in ('/cache', '/src', '/lib', '/subs', '/cache/arm_more0')]; zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC))).extractall(R + '/src'); t0 = time.time(); K = R + '/cache/'
data = os.environ.get('RB_D') or [r for r, d, f in os.walk(I) if 'sample_submission.csv' in f][0]; env = dict(os.environ, TT_DATA=data, TT_CACHE=R + '/cache', TT_SUBS=R + '/subs'); assert os.listdir(K) == ['arm_more0'], 'the cache is not empty'
if 'RB_D' not in os.environ: r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--target', R + '/lib', *{pins!r}], capture_output=True, text=True); print('pinned libraries', r.returncode == 0, r.stderr[-600:], flush=True); env['PYTHONPATH'] = R + '/lib'
v = subprocess.run([sys.executable, '-c', 'import sys, numpy, pandas, sklearn, scipy, lightgbm, pyarrow; print("versions", sys.version.split()[0], numpy.__version__, pandas.__version__, sklearn.__version__, scipy.__version__, lightgbm.__version__, pyarrow.__version__)'], env=env, capture_output=True, text=True); print(v.stdout, v.stderr[-800:], flush=True); assert v.returncode == 0, 'libraries do not import'


def find(who, f):  # the output of one notebook: its slug is a folder of the path
    p = [os.path.join(r, f) for r, d, x in os.walk(I) if f in x and FROM[who] in r.replace(os.sep, '/').split('/')]; assert len(p) == 1, (who, f, p); return p[0]


def take(who, pre, new, f='gen2_out.zip', n=152, keep=lambda t, s: True):  # files of one kind -> cache, under the name the build reads; keep(table, copy seed): which of them
    z = zipfile.ZipFile(find(who, f)); q = [x for x in z.namelist() if x.startswith(pre)]; print(FROM[who], pre or 'everything', len(q), 'files', flush=True); assert len(q) == n or n is None, (who, pre, len(q), 'files, expected', n)
    for x in q:
        if keep(x[len(pre):][3:6], x[len(pre):][1]): open(K + new + x[len(pre):], 'wb').write(z.read(x))


take('cpu', '', '', 'cache_cpu.zip', None); [take('icl', f'icl_{{a}}_test_', f'icl_{{a}}_test_', n=int(os.environ.get('RB_N', 152))) for a in ('ssl', 'rep', 'cond')]; take('nn', 'gen_nn_test_', 'gen_nn_test_', n=None); take('self', 'icl_gen2s0_test_', 'icl_gen2s0_test_'); take('self', 'icl_gen2s2_test_', 'icl_gen2s2_test_')
[take(a, 'icl_gen2s2_test_', f'icl_gen2{{a}}2_test_') for a in 'VNW']


def run(*a, cache=None):  # the progress lines of a step are shown at once
    e = open(R + '/err.txt', 'w'); p = subprocess.Popen([sys.executable, '-P', *a], env=dict(env, TT_CACHE=cache) if cache else env, stdout=subprocess.PIPE, stderr=e, text=True); o = []
    for l in p.stdout:
        o.append(l)
        if l.startswith('['): print('    ', l.rstrip()[:150], flush=True)
    c = p.wait(); e.close(); o = ''.join(o).strip(); print('[%.1f min]' % ((time.time() - t0) / 60), *a, '| exit', c, '|', o[-1500:] if a[0] != '-c' else o[-300:], flush=True); assert c == 0, open(R + '/err.txt').read()[-3000:]


S = R + '/src/'; F = ['part=copies', 'seeds=0,1,2,3', 'copies=0,1,2,3', 'arms=V+N+W+W', 'ft=stored/ft_g{{}}.ckpt', 'floor=G1:.5,G4:.5,G5:.5,G6:.3', 'pres=1']
run('-c', f'import sys; sys.path.insert(0, {{S!r}}); import common as C, feats_icl as F; n = [F.addon(t, "test", s) is not None for s in range(4) for t in C.TABLES]; print("in-context features", sum(n), "of", len(n)); assert all(n)')
run(S + 'build_final.py', 'part=new', 'seeds=0,1,2,3')
for f in glob.glob(K + 'gen_nn_test_s0_*'): shutil.copy2(f, K + 'arm_more0/')
assert len(glob.glob(K + 'arm_more0/gen_nn_test_s0_*')) == 38, 'neural copies of seed 0 missing'
run(S + 'gen2_dump.py', 'step=feat', 'mode=test', 'seed=0', 'n=600', 'jobs=3', 'more=1', cache=K + 'arm_more0')  # inputs of the cross-table naming model
for name, more in (('rb_c8', []), ('rb_c10', ['pop=1', 'qmin=1e-5', 'cross=1'])): run(S + 'build_final.py', *F, *more); shutil.copy2(R + '/subs/c_vnww_bag4.csv', f'{{W}}/{{name}}.csv')
if {kw.get('rep') == '1'!r}:  # IDEAS A213, A215: the arms of the repaired tables exchanged, the cross-table naming model trained again
    os.makedirs(K + 'arm_rep0'); RT = {[t for t in RT if t not in HT]!r}; [shutil.copy2(f, K + 'arm_rep0/') for t in RT for f in glob.glob(K + f'arm_more0/gen_nn_test_s0_{{t}}.npz')]
    for t in RT: run(S + 'repair.py', 'step=feat', 'mode=test', 'seed=0', 'n=600', 'more=1', f'tables={{t}}', cache=K + 'arm_rep0')
    [shutil.copy2(f, K + 'arm_rep0/') for f in glob.glob(K + 'arm_more0/icl_gin2_*') if os.path.basename(f)[-7:-4] not in RT]; assert len(glob.glob(K + 'arm_rep0/icl_gin2_test_s0_*')) == 38; HT = {HT!r}; REP = lambda k: [take(a, 'rep/icl_gen2s2_test_', f'icl_gen2{{a}}2_test_', n={4 * len(RT)}, keep=k) for a in 'VNW']
    def last(o): run(S + 'build_final.py', *F, 'pop=1', 'qmin=1e-5', 'cross=1', 'crossin=' + K + 'arm_rep0'); shutil.copy2(R + '/subs/c_vnww_bag4.csv', f'{{W}}/{{o}}.csv')
    REP(lambda t, s: t not in HT); last('rb_c14' if HT else 'rb_rep')  # the repairs with full weight alone: c14
    if HT: REP(lambda t, s: t in HT and s in '2367'); last('rb_rep')  # and the repairs without a label on half of the copy seeds (HALF in src/repair.py)
{S8}for f in glob.glob(R + '/subs/b2_icl_mix_bag4.csv') + glob.glob(R + '/subs/b2_stk_*_s?.csv'): shutil.copy2(f, W)
o = '\\n'.join(hashlib.sha256(open(f, 'rb').read()).hexdigest() + '  ' + os.path.basename(f) for f in sorted(glob.glob(W + '/*.csv'))); open(W + '/sha256.txt', 'w').write(o + '\\n'); print(o); print('done %.1f min' % ((time.time() - t0) / 60))
'''
open(os.path.join(out, 'run.py'), 'w', encoding='utf-8', newline='\n').write(code)
json.dump(dict(id=f'{OWNER}/dal-rebuild-{name}', title=f'dal-rebuild-{name}', code_file='run.py', language='python', kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True, competition_sources=['dal-tabular-turing'], dataset_sources=[], kernel_sources=[f'{OWNER}/{x}' for x in FROM.values()]), open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1); print(out, len(code) // 1024, 'KB', pins)
