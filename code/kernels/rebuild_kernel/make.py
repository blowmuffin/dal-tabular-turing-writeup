"""Private Kaggle CPU notebook: rebuild from an empty cache (RULES M2) of everything in the base file that needs no GPU (src/build_final.py part=cpu). The code travels inside the notebook, the libraries are those of requirements/cpu.txt.
KAGGLE_OWNER=<account> python -P kernels/rebuild_kernel/make.py name=cpu [seeds=0,1,2,3] ; then: python -m kaggle kernels push -p kernels/rebuild_kernel/<name>
Output: the single files b2_stk_*_s<seed>.csv with their SHA-256, reference values: MANIFEST.csv; cache_cpu.zip for the GPU steps."""
import base64, io, json, os, re, sys, zipfile
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(os.path.dirname(here)); OWNER = os.environ['KAGGLE_OWNER']; kw = dict(a.split('=', 1) for a in sys.argv[1:]); name = kw['name']; out = os.path.join(here, name); os.makedirs(out, exist_ok=True); b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(os.path.join(root, 'src'))):
        if f.endswith('.py'): z.writestr(zipfile.ZipInfo(f, (2026, 12, 16, 0, 0, 0)), open(os.path.join(root, 'src', f), 'rb').read())
lock = dict(re.findall(r'^([A-Za-z0-9_.-]+)==([^\s;]+)', open(os.path.join(root, 'requirements', 'cpu.txt'), encoding='utf-8').read(), re.M)); pins = [f'{k}=={lock[k]}' for k in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'lightgbm', 'pyarrow', 'joblib', 'threadpoolctl', 'python-dateutil', 'tzdata', 'six') if k in lock]
code = f'''# Rebuild from an empty cache (private): competition files only, own code, no pretrained model.
import base64, glob, io, os, subprocess, sys, time, zipfile
SRC = "{base64.b64encode(b.getvalue()).decode()}"
W = os.environ.get('RB_W', '/kaggle/working'); R = os.environ.get('RB_R', '/tmp/r'); [os.makedirs(R + d, exist_ok=True) for d in ('/cache', '/src', '/lib')]; zipfile.ZipFile(io.BytesIO(base64.b64decode(SRC))).extractall(R + '/src'); t0 = time.time()
data = os.environ.get('RB_D') or [r for r, d, f in os.walk('/kaggle/input') if 'sample_submission.csv' in f][0]; env = dict(os.environ, TT_DATA=data, TT_CACHE=R + '/cache', TT_SUBS=W); assert not os.listdir(R + '/cache'), 'the cache is not empty'
if 'RB_D' not in os.environ: r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--target', R + '/lib', *{pins!r}], capture_output=True, text=True); print('pinned libraries', r.returncode == 0, r.stderr[-600:], flush=True); env['PYTHONPATH'] = R + '/lib'
v = subprocess.run([sys.executable, '-c', 'import sys, numpy, pandas, sklearn, scipy, lightgbm, pyarrow; print("versions", sys.version.split()[0], numpy.__version__, pandas.__version__, sklearn.__version__, scipy.__version__, lightgbm.__version__, pyarrow.__version__)'], env=env, capture_output=True, text=True); print(v.stdout, v.stderr[-800:], flush=True); assert v.returncode == 0, 'libraries do not import'
p = subprocess.run([sys.executable, '-P', R + '/src/build_final.py', 'part=cpu', 'seeds={kw.get("seeds", "0,1,2,3")}'], env=env); print('build exit', p.returncode, 'min %.1f' % ((time.time() - t0) / 60), 'files', len(glob.glob(W + '/b2_stk_*.csv')), flush=True)
with zipfile.ZipFile(W + '/cache_cpu.zip', 'w', zipfile.ZIP_STORED) as z: [z.write(f, os.path.basename(f)) for f in sorted(glob.glob(R + '/cache/*'))]
sys.exit(p.returncode)
'''
open(os.path.join(out, 'run.py'), 'w', encoding='utf-8', newline='\n').write(code)
json.dump(dict(id=f'{OWNER}/dal-rebuild-{name}', title=f'dal-rebuild-{name}', code_file='run.py', language='python', kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True, competition_sources=['dal-tabular-turing'], dataset_sources=[], kernel_sources=[]), open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=1); print(out, len(code) // 1024, 'KB', pins)
