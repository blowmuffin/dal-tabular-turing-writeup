"""Fine-tuning of TabICLv2 on our generator copies over many tables (IDEAS A159), GPU. A task = rows of one table and side out of the files icl_gin2 of src/gen2_dump.py: real reference rows (class 0) and rows of the nine copies, a random part of the columns and of the classes; loss on held-out rows of the task (batch builder and preprocessing of tabicl._finetune, tabicl 2.2.1, BSD-3-Clause).
Labeled synthetic rows and test rows are never read: only rx, ry. group=0 trains on the tables with an even number, group=1 on the odd ones; src/icl_self.py ft=<pattern with {}> scores a table with the weights of the other group.
Run: <python> -P src/ft_icl.py dirs=cache/v1:1,cache/v2:2 mode=cv group=0 out=cache/ft_g0.ckpt [lr=2e-5] [minutes=60] [steps=100000] [rows=1400, or 1000-3500: drawn per task] [real=.45, or .15-.5: share of real rows, drawn per task] [init=<weights to start from, {} = group>] [every=200] [true=.5 trueheld=cache/m0:0: share of tasks with true rows as queries, IDEAS A178; needs TT_DATA or data/] [pair=cache/pair1_0+cache/pair1_1:1,.. pshare=1: queries from copies with other parents than the context's, IDEAS A181] [gpumem=.75: cap on the share of GPU memory] [save=100 resume=1: progress on disk every so many steps, go on from it] [seed=0] [heldof=<0|1>: parity of the held-out tables, to measure on tables that were trained on; steps=0: only measure]; group=2 trains on all tables (IDEAS A172); tables Txxw<k> (IDEAS A173) belong to the group of their parent and make up vshare=.5 of the tasks; an entry t<seed> in dirs (cache/x:t0) reads the files of mode test (their real and copy rows only), IDEAS A169"""
import gc, glob, os, sys, time, warnings
import numpy as np, torch
from sklearn.metrics import roc_auc_score as auc
from tabicl import TabICLClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from base_model import check
import importlib.util, tabicl  # the module alone: the package around it wants transformers for a scheduler that is not used here
_s = importlib.util.spec_from_file_location('tabicl_ft_data', os.path.join(os.path.dirname(tabicl.__file__), '_finetune', 'data.py')); _m = importlib.util.module_from_spec(_s); sys.modules['tabicl_ft_data'] = _m; _s.loader.exec_module(_m); _build_meta_batch, move_meta_batch = _m._build_meta_batch, _m.move_meta_batch
warnings.filterwarnings('ignore'); kw = dict(a.split('=', 1) for a in sys.argv[1:]); G, seed, rows, lr, T = int(kw['group']), int(kw.get('seed', 0)), 1400, float(kw.get('lr', 2e-5)), 60 * float(kw.get('minutes', 60)); mode = kw.get('mode', 'cv'); dev = torch.device('cuda')
span = lambda v: [float(x) for x in (v.split('-') * 2)[:2]]; ROWS, REAL = span(kw.get('rows', '1400')), span(kw.get('real', '.45'))
def fill(X, ref): m = np.nan_to_num(np.nanmedian(np.where(np.isfinite(ref), ref, np.nan), 0)); return np.where(np.isfinite(X), X, m).astype(np.float32)


TRUE_ = float(kw.get('true', 0)) > 0; LEAN = 'pair' in kw and float(kw.get('pshare', 1)) >= 1 and not TRUE_ and G != 2 and 'heldof' not in kw  # then the plain files serve the held-out tables alone


def load():
    D = {}; keep = set()
    for d in kw['dirs'].split(','):
        p, s = d.rsplit(':', 1)
        m, s = ('test', s[1:]) if s[0] == 't' else (mode, s)
        for f in sorted(glob.glob(os.path.join(p, f'icl_gin2_{m}_s{s}_*.npz'))):
            t = f[:-4].split('_')[-1]
            if LEAN and (int(t[1:3]) % 2 == G or t not in keep and len(keep) >= int(kw.get('nheld', 8))): continue
            keep.add(t); z = np.load(f)
            for i in (0, 1): X, y = z[f'rx{i}'], z[f'ry{i}'].astype(int); D.setdefault(t, []).append((fill(X, X[y == 0]), y))
    return D


TRUE = float(kw.get('true', 0)); SPLIT = []; _split = _m._split_ctx_query; _m._split_ctx_query = lambda y, **k: SPLIT.pop() if SPLIT else _split(y, **k)


def true_rows(dirs):  # IDEAS A178: labeled synthetic rows and held-out real rows of the cv inputs, in the order of load(); the rows of the test file (unl) are left out
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as C; O = {}
    for d in dirs.split(','):
        p, s = d.rsplit(':', 1); assert s[0] != 't', 'true rows exist in cv inputs only'
        for f in sorted(glob.glob(os.path.join(p, f'icl_gin2_cv_s{s}_T??.npz'))):
            t = f[:-4].split('_')[-1]
            if LEAN and int(t[1:]) % 2 == G: continue  # the held-out tables alone
            z = np.load(f); tr = C.load(t)[0]; lab = dict(zip(tr.row_id.astype(str), tr.label.astype(str))); k = ~z['unl']; yq = np.array([0 if lab[str(i)] == 'real' else int(lab[str(i)][1:]) for i in z['tid'][k]])
            for i in (0, 1): X, y = z[f'rx{i}'], z[f'ry{i}'].astype(int); O.setdefault(t, []).append((fill(X, X[y == 0]), y, fill(z[f'rt{i}'][k], X[y == 0]), yq))
    return O


def true_task(S, rng, n, real=.45):
    """context as in task(), queries = true rows; returns rows, classes, number of context rows"""
    X, y, Q, q = S[rng.integers(len(S))]; must = [k for k in np.unique(q) if k]; rest = [k for k in np.unique(y) if k and k not in must]; c = must + (list(rng.choice(rest, rng.integers(max(1, len(rest) - 4), len(rest) + 1), replace=False)) if rng.random() < .5 else rest)
    nr = min(int(real * n), int((y == 0).sum())); m = (n - nr) // len(c); i = np.concatenate([rng.choice(np.flatnonzero(y == 0), nr, replace=False)] + [rng.choice(np.flatnonzero(y == k), min(m, int((y == k).sum())), replace=False) for k in sorted(c)]); e = np.flatnonzero(q > 0); r = np.flatnonzero(q == 0); e = np.r_[e, rng.choice(r, min(len(r), max(100, len(e))), replace=False)]; j = np.arange(X.shape[1])
    if rng.random() < .5: j = np.sort(rng.choice(j, max(6, int(len(j) * rng.uniform(.6, 1))), replace=False))
    A = X[i][:, j]; ok = A.std(0) > 0; u = np.r_[0, sorted(c)]; return np.concatenate([A[:, ok], Q[e][:, j][:, ok]]), np.searchsorted(u, np.r_[y[i], q[e]]), len(i)


if 'gpumem' in kw: torch.cuda.set_per_process_memory_fraction(float(kw['gpumem']))  # on Windows the reserved GPU memory also counts as system memory


def load_pairs():  # IDEAS A181: pair=<folder sub=0>+<folder sub=1>:<seed>,.. = the same reference rows, copies from disjoint source rows
    O = {}
    for d in kw['pair'].split(','):
        p, s = d.rsplit(':', 1); a, b = p.split('+'); m, s = ('test', s[1:]) if s[0] == 't' else (mode, s)
        for f in sorted(glob.glob(os.path.join(a, f'icl_gin2_{m}_s{s}_*.npz'))):
            g = os.path.join(b, os.path.basename(f))
            t = f[:-4].split('_')[-1]
            if not os.path.exists(g) or G != 2 and int(t[1:3]) % 2 != G: continue
            z, w = np.load(f), np.load(g)
            for i in (0, 1): X, y, U, v = z[f'rx{i}'], z[f'ry{i}'].astype(int), w[f'rx{i}'], w[f'ry{i}'].astype(int); assert np.array_equal(X[y == 0], U[v == 0], equal_nan=True), (t, 'the two parts need the same reference'); O.setdefault(t, []).append(((fill(X, X[y == 0]), y), (fill(U, X[y == 0]), v)))
    return O


def pair_task(S, rng, n, real, q=.3):
    """context: copies of one part of the source rows; queries: copies of the other part. The real rows are cut at random; G3 and G6 have one fit for both parts, so the context takes every other row of its sample and the queries the rows between (its first fifth are the diverged rows of G6)"""
    e = S[rng.integers(len(S))]; k = int(rng.integers(2)); (X, y), (U, v) = e[k], e[1 - k]; c = [g for g in np.unique(y) if g and (v == g).any()]
    if rng.random() < .5: c = list(rng.choice(c, rng.integers(max(2, len(c) - 4), len(c) + 1), replace=False))
    c = sorted(c); nr = min(int(real * n), int((y == 0).sum())); m = (n - nr) // len(c); r = rng.permutation(np.flatnonzero(y == 0))[:nr]; h = int((1 - q) * nr); part = lambda l, g, o: (lambda i: i if g not in (3, 6) else i[o::2])(np.flatnonzero(l == g)); pick_ = lambda i, w: rng.choice(i, min(w, len(i)), replace=False)
    a = np.concatenate([r[:h]] + [pick_(part(y, g, 0), int((1 - q) * m)) for g in c]); b = np.concatenate([pick_(part(v, g, 1), max(1, int(q * m))) for g in c]); j = np.arange(X.shape[1])
    if rng.random() < .5: j = np.sort(rng.choice(j, max(6, int(len(j) * rng.uniform(.6, 1))), replace=False))
    A = X[a][:, j]; ok = A.std(0) > 0; u = np.r_[0, c]; return np.concatenate([A[:, ok], X[r[h:]][:, j][:, ok], U[b][:, j][:, ok]]), np.searchsorted(u, np.r_[y[a], y[r[h:]], v[b]]), len(a)


def held_true(O, tabs):
    """true rows of tables outside the training group: loss, detection inside tables, naming of a pair against the rows of the other generators of all tables (flat prior)"""
    model.eval(); lo, de, N = [], [], []
    for t in tabs:
        X, y, Q, q = O[t][0]; p = np.random.default_rng(int(t[1:3])); i = np.concatenate([np.flatnonzero(y == 0)] + [p.choice(np.flatnonzero(y == k), min(300, int((y == k).sum())), replace=False) for k in np.unique(y) if k]); c = TabICLClassifier(n_estimators=2, random_state=0, device='cuda'); c.model_, c.model_config_, c.model_path_ = model, E0.model_config_, E0.model_path_; c._load_model = lambda: None; c.fit(X[i], y[i]); P = np.full((len(q), 10), 1e-9); P[:, c.classes_.astype(int)] = c.predict_proba(Q)
        w = np.r_[.5, np.full(9, .5 / 9)] / np.maximum(np.bincount(y[i], minlength=10) / len(i), 1e-9); P = P * w; P /= P.sum(1, keepdims=True); s = q > 0; lo += [-np.log(P[q == g, g] + 1e-6).mean() for g in np.unique(q)]; de += [auc(q[(q == g) | ~s] == g, 1 - P[(q == g) | ~s, 0]) for g in np.unique(q[s])]; N += [(t, g, r) for g, r in zip(q[s], P[s, 1:] / P[s, 1:].sum(1, keepdims=True))]
    model.train(); G_ = np.array([g for _, g, _ in N]); T_ = np.array([t for t, _, _ in N]); R_ = np.array([r for _, _, r in N]); na = [auc((G_ == g)[(m := ((G_ == g) & (T_ == t)) | (G_ != g))], R_[m, g - 1]) for t, g in sorted({(t, g) for t, g, _ in N})]; return np.mean(lo), np.mean(de), np.mean(na)


def task(S, rng, n, plain=False, real=.45):
    """n rows of one table: about 45 % real, the rest shared by the classes that stay"""
    X, y = S[rng.integers(len(S))]; c = [k for k in np.unique(y) if k]
    if not plain and rng.random() < .5: c = list(rng.choice(c, rng.integers(max(2, len(c) - 4), len(c) + 1), replace=False))
    nr = min(int(real * n), int((y == 0).sum())); m = (n - nr) // len(c); i = np.concatenate([rng.choice(np.flatnonzero(y == 0), nr, replace=False)] + [rng.choice(np.flatnonzero(y == k), min(m, int((y == k).sum())), replace=False) for k in sorted(c)]); j = np.arange(X.shape[1])
    if not plain and rng.random() < .5: j = np.sort(rng.choice(j, max(6, int(len(j) * rng.uniform(.6, 1))), replace=False))
    A = X[i][:, j]; A = A[:, A.std(0) > 0]; return A, np.unique(y[i], return_inverse=True)[1]


def batch(A, y, s, E=2, q=.3): return move_meta_batch(_build_meta_batch(A, y, classification=True, n_estimators=E, query_size=int(q * len(y)), epoch_seed=s, chunk_idx=0, norm_methods=None, feat_shuffle_method='latin', class_shuffle_method='shift', outlier_threshold=4.0, preprocessing_seed=s), dev)


def loss_of(b): L = model(b.X, b.y_train.float()); k = int(b.y_train.max().item()) + 1; return torch.nn.functional.cross_entropy(L[..., :k].reshape(-1, k).float(), b.y_query.long().reshape(-1))


def held(D, tabs, n=2):
    """loss, detection and naming AUC on copies of tables outside the training group; fixed tasks"""
    model.eval(); o = []
    for t in tabs:
        for r in range(n):
            A, y = task(D[t][:4], np.random.default_rng(1000 * r + int(t[1:3])), rows, True); c = TabICLClassifier(n_estimators=2, random_state=r, device='cuda'); c.model_, c.model_config_, c.model_path_ = model, E0.model_config_, E0.model_path_; c._load_model = lambda: None; p = np.random.default_rng(r).permutation(len(y)); a, b = p[:int(.7 * len(y))], p[int(.7 * len(y)):]; P = c.fit(A[a], y[a]).predict_proba(A[b]); u, s = y[b], y[b] > 0; Q = P[:, 1:] / P[:, 1:].sum(1, keepdims=True)
            o.append((-np.log(P[np.arange(len(u)), u] + 1e-9).mean(), np.mean([auc(u[(u == g) | ~s] == g, 1 - P[(u == g) | ~s, 0]) for g in np.unique(u[s])]), np.mean([auc(u[s] == g, Q[s, g - 1]) for g in np.unique(u[s])])))
    model.train(); return np.mean(o, 0)


D = load(); tr = [t for t in D if G == 2 or int(t[1:3]) % 2 == G]; te = [t for t in D if len(t) == 3 and (int(t[1:]) % 2 != G if 'heldof' not in kw else int(t[1:]) % 2 == int(kw['heldof']))][:int(kw.get('nheld', 8))]; print('train tables', len(tr), 'held-out tables', len(te), 'columns', sorted({v[0][0].shape[1] for v in D.values()})[::8], flush=True)
E0 = TabICLClassifier(n_estimators=2, random_state=0, device='cuda'); E0._resolve_device(); E0._load_model(); check(E0); model = E0.model_.to(dev)
if 'init' in kw: print('start weights', kw['init'].format(G), model.load_state_dict(torch.load(kw['init'].format(G), map_location='cpu', weights_only=True)['state_dict']))
model.train(); print('parameters %.1f M' % (sum(p.numel() for p in model.parameters()) / 1e6))
if kw.get('recompute', '1') == '1':
    for m in model.modules():
        if hasattr(m, 'recompute'): m.recompute = True
TV, TR = [t for t in tr if len(t) > 3], [t for t in tr if len(t) == 3]; VS = float(kw.get('vshare', .5)) if TV else 0; print('virtual tables', len(TV), 'real tables', len(TR), 'share of virtual tasks', VS)
def pick(r): L = TV if TV and r.random() < VS else TR; return L[r.integers(len(L))]
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01); sc = torch.GradScaler('cuda'); rng = np.random.default_rng(seed + 7 * G); t0 = time.time(); H = held(D, te); print('start    held-out loss %.4f det %.4f naming %.4f' % tuple(H), flush=True); t0 = time.time(); R, step = [], 0; RT = []
PAIR = load_pairs() if 'pair' in kw else {}; TP = [t for t in PAIR if G == 2 or int(t[1:3]) % 2 == G]; PS = float(kw.get('pshare', 1)) if TP else 0; print('paired tables', len(TP), 'share of paired tasks', PS)
if TRUE or 'trueheld' in kw: OT = true_rows(kw['dirs']) if TRUE else {}; OH = true_rows(kw['trueheld']); TT, TH = [t for t in OT if int(t[1:]) % 2 == G], [t for t in OH if int(t[1:]) % 2 != G]; print('true rows: training tables', len(TT), 'held-out tables', len(TH), 'start loss %.4f det %.4f naming %.4f' % held_true(OH, TH), flush=True); t0 = time.time()
PART = kw['out'] + '.part'
if kw.get('resume') == '1' and os.path.exists(PART): q = torch.load(PART, map_location='cpu', weights_only=False); model.load_state_dict(q['model']); opt.load_state_dict(q['opt']); sc.load_state_dict(q['sc']); rng.bit_generator.state = q['rng']; step, R, t0 = q['step'], q['R'], time.time() - q['sec']; print('resumed at step', step, 'after %.1f min' % (q['sec'] / 60), flush=True); del q
while time.time() - t0 < T and step < int(kw.get('steps', 10 ** 6)):
    f = max((time.time() - t0) / T, step / int(kw.get('steps', 10 ** 6))); g = min(1, step / 50) * .5 * (1 + np.cos(np.pi * min(f, 1)))
    for q in opt.param_groups: q['lr'] = lr * max(g, .02)
    true = TRUE and rng.random() < TRUE
    if true: A, y, nc = true_task(OT[TT[rng.integers(len(TT))]], rng, rows, real=rng.uniform(.15, .5)); SPLIT.append((np.arange(nc), np.arange(nc, len(y))))
    elif PS and rng.random() < PS: A, y, nc = pair_task(PAIR[TP[rng.integers(len(TP))]], rng, rows if ROWS[0] == ROWS[1] == rows else int(rng.uniform(*ROWS)), REAL[0] if REAL[0] == REAL[1] else rng.uniform(*REAL)); SPLIT.append((np.arange(nc), np.arange(nc, len(y))))
    else: A, y = task(D[pick(rng)], rng, rows if ROWS[0] == ROWS[1] == rows else int(rng.uniform(*ROWS)), real=REAL[0] if REAL[0] == REAL[1] else rng.uniform(*REAL))
    b = batch(A, y, int(rng.integers(1 << 30))); opt.zero_grad(set_to_none=True)
    if not torch.isin(torch.unique(b.y_query), torch.unique(b.y_train.long())).all(): continue
    for k_ in (0, 1):  # out of GPU memory: the same task once more with an empty cache (fragmentation on a small GPU)
        try:
            with torch.autocast('cuda', torch.float16): l = loss_of(b)
            sc.scale(l).backward(); break
        except torch.OutOfMemoryError:
            if k_: raise
        l = None; opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); print('step', step, 'out of GPU memory, task repeated', flush=True)
    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); sc.step(opt); sc.update(); (RT if true else R).append(float(l.detach())); step += 1
    if step % int(kw.get('every', 200)) == 0: H = held(D, te); print('step %5d %5.1f min train %.4f held-out loss %.4f det %.4f naming %.4f mem %.1f GB' % (step, (time.time() - t0) / 60, np.mean(R[-200:]), *H, torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
    if step % int(kw.get('save', 10 ** 9)) == 0: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sc=sc.state_dict(), rng=rng.bit_generator.state, step=step, R=R[-200:], sec=time.time() - t0), PART + '~'); os.replace(PART + '~', PART); print('saved step', step, flush=True)
if 'trueheld' in kw: print('true rows: training loss first / last 60 tasks %.4f %.4f' % (np.mean(RT[:60] or [0]), np.mean(RT[-60:] or [0])), 'end loss %.4f det %.4f naming %.4f' % held_true(OH, TH), flush=True)
H = held(D, te); print('end %d steps %.1f min held-out loss %.4f det %.4f naming %.4f' % (step, (time.time() - t0) / 60, *H), flush=True); torch.save(dict(config=E0.model_config_, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}), kw['out']); print('saved', kw['out']); os.path.exists(PART) and os.remove(PART)
