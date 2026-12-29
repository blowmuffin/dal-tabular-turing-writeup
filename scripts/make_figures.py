"""Figures of the write-up. Run from the competition project (needs its data/ folder and src/common.py):
    python make_figures.py <project root> <output folder> [public leaderboard csv]
Every number plotted comes from the competition files or from the list of our own submissions below."""
import sys, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
ROOT, OUT = sys.argv[1], sys.argv[2]; LB = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, os.path.join(ROOT, 'src')); os.chdir(ROOT)
import common as C
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110, 'savefig.dpi': 170, 'savefig.bbox': 'tight', 'axes.titleweight': 'bold', 'font.family': 'DejaVu Sans'})
INK, GREY, REAL = '#1f2937', '#9ca3af', '#374151'
GC = dict(zip(C.GENS, ['#2563eb', '#f59e0b', '#10b981', '#ef4444', '#8b5cf6', '#a16207', '#ec4899', '#0891b2', '#65a30d']))
save = lambda f, n: (f.savefig(os.path.join(OUT, n)), plt.close(f), print('wrote', n))

# our submissions: (file, day, public, private, phase)
S = [('b1_adv', '12-16', .60794, .60903, 0), ('b2_detall_attpct', '12-16', .73185, .72611, 0), ('b2_ext_lr_blend', '12-16', .79662, .79037, 0), ('b2_cond_ssl', '12-17', .84752, .84348, 0),
     ('b2_cond_ssl_side', '12-17', .84565, .84346, 0), ('b2_cond_ssl_bag3', '12-18', .85562, .85130, 0), ('b2_cond_ssl_bag7', '12-18', .85892, .85436, 0), ('b2_cs_lrz_bag7', '12-18', .86596, .86132, 0),
     ('b2_cs_lrz_lat_bag7', '12-19', .86961, .86374, 0), ('b2_cs_lrzq_lat_bag7', '12-19', .86862, .86230, 0), ('m1_det_only (measurement)', '12-19', .70201, .69950, 9),
     ('b2_cs_lrz_lat_d79', '12-21', .87043, .86387, 0), ('b2_cs_mix_d79', '12-21', .87087, .86356, 0), ('b2_det_sib_rel', '12-21', .87439, .86860, 0),
     ('c2_self_s0', '12-22', .92877, .92375, 1), ('c3_gen2', '12-22', .93386, .92976, 1), ('c5_vn', '12-23', .94306, .93917, 2), ('c7_vnw_floor', '12-23', .94596, .94170, 2), ('c8_vnww_pres', '12-23', .94654, .94284, 2),
     ('c10_vnww_cross', '12-24', .94812, .94475, 2), ('c11 (repairs)', '12-25', .94904, .94539, 3), ('c12 (repairs)', '12-25', .95039, .94714, 3), ('c14 (repairs)', '12-25', .95415, .95028, 3), ('c15 (8 draws)', '12-26', .95502, .95078, 3),
     ('c16', '12-27', .95536, .95132, 4), ('c17', '12-27', .95618, .95211, 4), ('c19', '12-28', .95884, .95462, 4), ('c20', '12-28', .95975, .95537, 4)]
S = pd.DataFrame(S, columns=['file', 'day', 'pub', 'priv', 'phase'])
PH = {0: ('Row features + cross-table models', '#dbeafe'), 1: ('Copies of the generators + TabICLv2 in each table', '#dcfce7'), 2: ('Fine-tuned reader, EM shares, cross-table naming', '#fef9c3'), 3: ('Repaired copies', '#fee2e2'), 4: ('Tree models trained on many copies a table, last terms', '#ede9fe')}

# 1 score timeline
f, ax = plt.subplots(figsize=(11.5, 4.6)); x = np.arange(len(S)); m = S.phase != 9
for p, (name, col) in PH.items():
    ii = x[(S.phase == p).to_numpy()]; lo = ii.min() - .5 if p else -.5; ax.axvspan(lo, ii.max() + .5, color=col, zorder=0); ax.text((lo + ii.max() + .5) / 2, .967, 'ABCDE'[p], ha='center', va='top', fontsize=11, weight='bold', color=INK)
LG = [f"{'ABCDE'[p]}: {n}" for p, (n, c) in PH.items()]; f.text(.125, -.03, '     '.join(LG[:3]), fontsize=8, color=INK); f.text(.125, -.075, '     '.join(LG[3:]), fontsize=8, color=INK)
ax.plot(x[m], S.pub[m], '-o', color='#2563eb', ms=4.5, lw=1.6, label='public board (shown during the competition)'); ax.plot(x[m], S.priv[m], '-s', color='#dc2626', ms=3.8, lw=1.3, label='private board (revealed after the end)')
ax.plot(x[~m], S.pub[~m], 'x', color=GREY, ms=7); ax.annotate('measurement upload\n(detection only)', (x[~m][0], .702), (x[~m][0] - 3.6, .665), fontsize=8, color=REAL, arrowprops=dict(arrowstyle='-', color=GREY))
ax.annotate('+0.054 in one day:\nthe method changed', (14, .9288), (9.6, .925), fontsize=8.5, color=INK, arrowprops=dict(arrowstyle='->', color=INK))
ax.set_xticks(x); ax.set_xticklabels(S.day, rotation=60, fontsize=7.5); ax.set_ylim(.6, .975); ax.set_ylabel('score (mean of detection and naming AUC)'); ax.set_title('All 28 uploads: public and private score', loc='left'); ax.legend(loc='lower right', frameon=False, fontsize=8.5); ax.grid(axis='y', color='#e5e7eb', lw=.6)
save(f, 'fig01_scores.png')

# 2 public vs private
f, ax = plt.subplots(1, 2, figsize=(10.5, 4)); a = ax[0]; a.plot([.58, .98], [.58, .98], color=GREY, lw=1, ls='--'); a.scatter(S.pub, S.priv, c=[list(PH.values())[min(p, 4)][1] if p != 9 else '#e5e7eb' for p in S.phase], edgecolor=INK, s=34, lw=.6)
a.set_xlabel('public score'); a.set_ylabel('private score'); a.set_title('Private follows public', loc='left'); a.text(.60, .93, f'rank correlation {S.pub.corr(S.priv, method="spearman"):.3f}\nmean gap {np.mean(S.pub - S.priv):.4f}', fontsize=9)
a = ax[1]; d = (S.pub - S.priv); a.bar(x, d, color=['#93c5fd' if p != 9 else '#e5e7eb' for p in S.phase], edgecolor=INK, lw=.4); a.axhline(d.mean(), color='#dc2626', lw=1, ls='--'); a.set_xticks(x[::3]); a.set_xticklabels(S.day[::3], rotation=60, fontsize=7.5)
a.set_ylabel('public minus private'); a.set_title('The gap never grew with tuning', loc='left'); a.set_ylim(-.002, .009)
save(f, 'fig02_public_private.png')

# 3 leaderboard
if LB:
    L = pd.read_csv(LB, encoding='utf-8-sig'); sc = np.sort(L.Score.to_numpy())[::-1]; f, ax = plt.subplots(figsize=(8.5, 3.8)); ax.plot(np.arange(1, len(sc) + 1), sc, color=INK, lw=1.6)
    ax.axhline(.5, color=GREY, lw=.8, ls=':'); ax.text(len(sc) - 2, .508, 'constant prediction', ha='right', fontsize=8, color=REAL)
    r = int((sc > .95975).sum()) + 1; ax.plot([r], [.95975], 'o', color='#dc2626', ms=8); ax.annotate(f'this solution: 0.960 public (rank {r} of {len(sc)})\n0.955 private (rank 43)', (r, .95975), (r + 30, .72), fontsize=9, arrowprops=dict(arrowstyle='->', color='#dc2626'))
    for k in (1, 10): ax.annotate(f'rank {k}: {sc[k - 1]:.3f}', (k, sc[k - 1]), (k + 60, sc[k - 1] - .01 - .03 * (k > 1)), fontsize=8, color=REAL, arrowprops=dict(arrowstyle='-', color=GREY))
    ax.set_xlabel('rank on the public board at the end'); ax.set_ylabel('score'); ax.set_title('Where the solution stands', loc='left'); ax.grid(axis='y', color='#e5e7eb', lw=.6); save(f, 'fig03_leaderboard.png')

# data: tables, labeled pairs
T = {}; rows = []; lab = np.zeros((38, 9))
for i, t in enumerate(C.TABLES):
    tr, te, num, cat = C.load(t); T[t] = (tr, te, num, cat); rows.append(dict(t=t, real=int((tr.label == 'real').sum()), test=len(te), num=len(num), cat=len(cat)))
    for g in set(tr.label) - {'real'}: lab[i, int(g[1]) - 1] = 1
D = pd.DataFrame(rows)
f, ax = plt.subplots(1, 3, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1, .75])); y = np.arange(38)
a = ax[0]; a.barh(y - .2, D.real, .4, color='#94a3b8', label='real training rows'); a.barh(y + .2, D.test, .4, color='#2563eb', label='test rows (real + synthetic, unlabeled)'); a.set_yticks(y); a.set_yticklabels(D.t, fontsize=7); a.set_ylim(37.6, -.6); a.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.07), ncol=1); a.set_title('Rows per table', loc='left'); a.set_xlabel('rows')
a = ax[1]; a.barh(y, D.num, color='#0891b2', label='numeric columns'); a.barh(y, D.cat, left=D.num, color='#f59e0b', label='categorical columns'); a.set_yticks(y); a.set_yticklabels([]); a.set_ylim(37.6, -.6); a.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.07), ncol=1); a.set_title('Columns per table', loc='left'); a.set_xlabel('columns')
a = ax[2]
for i in range(38):
    for j in range(9): a.add_patch(Rectangle((j, i - .44), .92, .88, color=GC[C.GENS[j]] if lab[i, j] else '#f3f4f6'))
a.set_xlim(0, 9); a.set_ylim(37.6, -.6); a.set_xticks(np.arange(9) + .46); a.set_xticklabels(C.GENS, fontsize=7.5); a.set_yticks([]); a.set_title(f'The {int(lab.sum())} labeled pairs', loc='left'); a.set_xlabel('50 labeled synthetic rows each'); [s.set_visible(False) for s in a.spines.values()]
save(f, 'fig04_data.png')

# fingerprints by generator
fp = []
for t, (tr, te, num, cat) in T.items():
    real = tr[tr.label == 'real']; syn = tr[tr.label != 'real']
    if not len(syn) or len(num) < 2: continue
    h = np.random.default_rng(0).random(len(real)) < .5; A, B = real[h], real[~h]   # describe held-out real rows the same way
    RC = A[num].rank(pct=True).corr(method='pearson').to_numpy(); iu = np.triu_indices(len(num), 1); r0 = RC[iu]; w = np.abs(r0) > .1
    def desc(X):
        nov = np.mean([(~X[c].isin(A[c]) & X[c].notna()).mean() for c in num])
        tail = np.mean([((X[c] < A[c].quantile(.01)) | (X[c] > A[c].quantile(.99))).mean() for c in num]) / .02
        mode = [(X[c] == A[c].mode().iloc[0]).mean() / max((B[c] == A[c].mode().iloc[0]).mean(), 1e-9) for c in num if (A[c] == A[c].mode().iloc[0]).mean() >= .05]
        P = np.column_stack([np.searchsorted(np.sort(A[c].dropna().to_numpy()), X[c].fillna(A[c].median()).to_numpy()) / len(A) for c in num]); cc = np.nan_to_num(np.corrcoef(P.T + 1e-9 * np.random.default_rng(1).standard_normal(P.T.shape))[iu])
        dep = (cc[w] * r0[w]).sum() / (r0[w] ** 2).sum() if w.sum() >= 2 else np.nan
        return nov, tail, (np.mean(mode) if mode else np.nan), dep
    base = desc(B)
    for g in sorted(syn.label.unique()):
        d = desc(syn[syn.label == g]); fp.append(dict(t=t, g=g, nov=d[0] / max(base[0], 1e-9), tail=d[1] / max(base[1], 1e-9), mode=d[2], dep=d[3] / base[3] if base[3] and not np.isnan(base[3]) else np.nan))
F = pd.DataFrame(fp); F.to_csv(os.path.join(OUT, 'fingerprints_by_pair.csv'), index=False); M = F.groupby('g')[['nov', 'tail', 'mode', 'dep']].median().reindex(C.GENS)
f, ax = plt.subplots(1, 4, figsize=(14, 3.5)); ttl = [('nov', 'Values never seen\nin real rows', 'x the rate of held-out real rows'), ('tail', 'Mass beyond the real\n1 % / 99 % points', 'x the rate of held-out real rows'), ('mode', 'Hits on a column\'s\nmost common value', 'x the rate of held-out real rows'), ('dep', 'Dependence between\nnumeric columns kept', 'share of the real rank correlation')]
for a, (k, t1, t2) in zip(ax, ttl):
    a.bar(C.GENS, M[k], color=[GC[g] for g in C.GENS]); a.axhline(1, color=INK, lw=1, ls='--'); a.set_title(t1, loc='left', fontsize=9.5); a.set_ylabel(t2, fontsize=8); a.tick_params(axis='x', labelsize=8)
    for g in C.GENS: a.scatter([g] * (F.g == g).sum(), F[k][F.g == g], color='white', edgecolor=INK, s=10, lw=.5, zorder=3)
    if k in ('nov', 'tail'): a.set_yscale('log')
f.text(.5, -.03, 'bars: median over a generator\'s labeled tables; dots: single tables; dashed line: a held-out real row described the same way', ha='center', fontsize=8.5, color=REAL); f.subplots_adjust(wspace=.33)
save(f, 'fig05_fingerprints.png')

# example marginals: G8 vs G9 (T15), G6 limits (T10), G3 common levels (T36)
def col_pick(t, score):
    tr, te, num, cat = T[t]; real = tr[tr.label == 'real']; return max(num, key=lambda c: score(real[c]))
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.7)); ax = [None, ax[0], ax[1]]
t = 'T10'; tr = T[t][0]; real = tr[tr.label == 'real']; c = col_pick(t, lambda s: -abs(s.skew())); lo, hi = real[c].min(), real[c].max(); span = hi - lo; b = np.linspace(lo - .25 * span, hi + .25 * span, 45)
for g, col in (('real', REAL), ('G6', GC['G6'])): ax[1].hist(tr[c][tr.label == g].clip(b[0], b[-1]), b, density=True, histtype='stepfilled' if g == 'real' else 'step', lw=1.8, color='#d1d5db' if g == 'real' else col, label=g)
ax[1].set_title('G6 piles rows up at fixed limits', loc='left', fontsize=9.5); ax[1].legend(frameon=False, fontsize=8); ax[1].set_yscale('log'); ax[1].set_xlabel(f'standardized value ({t}, column {c})'); ax[1].set_ylabel('density (log scale)')
t = 'T36'; tr, te, num, cat = T[t]; real = tr[tr.label == 'real']; c = max(cat, key=lambda k: real[k].nunique()); top = real[c].value_counts(normalize=True).index[:7]; xx = np.arange(len(top))
for k, (g, col) in enumerate((('real', '#9ca3af'), ('G1', GC['G1']), ('G3', GC['G3']), ('G4', GC['G4']))): ax[2].bar(xx + (k - 1.5) * .2, tr[c][tr.label == g].value_counts(normalize=True).reindex(top).fillna(0), .2, color=col, label=g)
ax[2].set_xticks(xx); ax[2].set_xticklabels([f'level {i + 1}' for i in xx], fontsize=7.5); ax[2].set_title('G3 over-uses the commonest categories', loc='left', fontsize=9.5); ax[2].legend(frameon=False, fontsize=8); ax[2].set_ylabel('share of rows'); ax[2].set_xlabel(f'seven commonest levels ({t}, column {c})')
f.subplots_adjust(wspace=.27); save(f, 'fig06_marginals.png')

# G2 splice: our copy of G2, built from two real training rows of T22 (block f02..f05 from the second row)
tr, te, num, cat = T['T22']; cols = sorted(num + cat); blk = ['f02', 'f03', 'f04', 'f05']; real = tr[tr.label == 'real'].reset_index(drop=True); rA, rB = real.loc[3, cols], real.loc[11, cols]
f, ax = plt.subplots(figsize=(11, 2.6)); ax.axis('off')
for r, (nm, kind) in enumerate((('real row A', 'A'), ('copy of G2 = A with the block of B', 'S'), ('real row B', 'B'))):
    ax.text(-.2, 2 - r + .4, nm, ha='right', va='center', fontsize=9)
    for j, c in enumerate(cols):
        fromB = kind == 'B' or (kind == 'S' and c in blk); v = rB[c] if fromB else rA[c]; fc = '#fde68a' if fromB else '#dbeafe'
        if kind == 'A' and c in blk or kind == 'B' and c not in blk: fc = '#f9fafb'
        ax.add_patch(Rectangle((j, 2 - r), .96, .8, fc=fc, ec=INK, lw=.6)); sv = str(v); ax.text(j + .48, 2 - r + .4, sv if len(sv) < 9 else sv[:8], ha='center', va='center', fontsize=7, color=INK if fc != '#f9fafb' else GREY)
for j, c in enumerate(cols): ax.text(j + .48, 3.0, c, ha='center', fontsize=8, color=REAL, weight='bold' if c in blk else None)
ax.set_xlim(-3.9, len(cols)); ax.set_ylim(-.1, 3.3); ax.set_title('G2 joins two real rows: one block of columns, the same for the whole table, comes from a second row (our copy, T22)', loc='left', fontsize=9.5)
save(f, 'fig07_g2_splice.png')

# pipeline diagram
f, ax = plt.subplots(figsize=(13, 5.4)); ax.axis('off'); ax.set_xlim(0, 13); ax.set_ylim(0, 5.4)
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=INK, lw=1)); ax.text(x + w / 2, y + h - .22, title, ha='center', va='top', fontsize=9.2, weight='bold', color=INK); ax.text(x + w / 2, y + h - .62, body, ha='center', va='top', fontsize=7.9, color=INK, linespacing=1.35)
def arrow(x0, y0, x1, y1): ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.2))
box(.1, 3.2, 2.3, 2.0, 'Competition files', '38 tables\n95k real training rows\n2,000 labeled synthetic rows\n71k unlabeled test rows', '#f3f4f6')
box(2.9, 3.2, 2.6, 2.0, '1  Row features', 'each row against the real rows\nof its table, own fold left out:\nexact values, distances, siblings,\nconditional fit, digit habits', '#dbeafe')
box(6.0, 3.2, 2.6, 2.0, 'Cross-table detector', 'LightGBM + logistic regression\ntrained on the labeled rows,\njudged on tables it never saw', '#dbeafe')
box(2.9, .3, 2.6, 2.3, '2  Copies of G1..G9', 'our own version of each generator\nfitted on one half of the real rows\nof every table; the other half is\nreference and real class\n(4 to 8 random draws)', '#dcfce7')
box(6.0, .3, 2.6, 2.3, '3  Reader inside the table', 'TabICLv2 (original + fine-tuned\non our copies) reads real rows +\nnine copies as context and gives\nevery test row 10 probabilities;\nself-training on confident rows', '#dcfce7')
box(9.1, 3.2, 1.75, 2.0, '4  Naming\nacross tables', '\nlinear model on\nlabeled rows +\nconfident test rows', '#fef9c3')
box(9.1, .3, 1.75, 2.3, '6-7  Tree models\non 432k copies', '\n\n\ncontrast features\n+ old row features', '#ede9fe')
box(11.2, 1.55, 1.7, 2.3, '5  Combination', 'EM shares of the\ngenerators per table\n\nsynthetic: rank terms\nG columns: product\nof the two namers', '#fee2e2')
arrow(2.4, 4.2, 2.9, 4.2); arrow(5.5, 4.2, 6.0, 4.2); arrow(1.25, 3.2, 2.9, 1.6); arrow(5.5, 1.45, 6.0, 1.45); arrow(8.6, 4.2, 9.1, 4.2); arrow(8.6, 1.45, 9.1, 1.45); arrow(7.3, 2.6, 9.6, 3.2); arrow(10.85, 4.0, 11.6, 3.85); arrow(10.85, 1.5, 11.6, 1.75); arrow(8.6, 3.7, 11.2, 3.0); arrow(8.6, 2.0, 11.2, 2.5)
ax.text(4.2, 2.85, 'repairs: a wrong copy in a table is found from labeled rows or the unlabeled test rows and replaced', ha='left', fontsize=8, style='italic', color=REAL)
ax.set_title('The route of the final file', loc='left'); save(f, 'fig08_pipeline.png')

# steps (public board)
st = [('row features,\ncross-table models', .874), ('copies + TabICLv2\nin each table', .934), ('fine-tuned reader\n(V, N, W)', .947), ('cross-table\nnaming', .948), ('repaired copies\n(11 tables), 8 draws', .955), ('models on\n432k copies', .956), ('old features in\nthose models', .959), ('two small\ndetection terms', .960)]
f, ax = plt.subplots(figsize=(10.5, 4.2)); prev = .5; cols = ['#93c5fd', '#86efac', '#fde047', '#fde047', '#fca5a5', '#c4b5fd', '#c4b5fd', '#c4b5fd']; yy = np.arange(len(st))[::-1]
for i, (n, v) in enumerate(st):
    ax.barh(yy[i], v - max(prev, .84), left=max(prev, .84), color=cols[i], edgecolor=INK, lw=.6, height=.62); ax.text(v + .002, yy[i], f'{v:.3f}   (+{v - prev:.3f})', va='center', fontsize=9.5, weight='bold' if i in (1,) else None); prev = v
ax.set_yticks(yy); ax.set_yticklabels([s_[0].replace(chr(10), ' ') for s_ in st], fontsize=9); ax.set_xlim(.84, 1.0); ax.axvline(.9925, color=GREY, ls=':', lw=1.2); ax.text(.9915, yy[0] + .1, 'best team 0.993', ha='right', fontsize=8.5, color=REAL); ax.set_xlabel('public score after the stage (axis starts at 0.84; a constant prediction scores 0.5)'); ax.set_title('What each stage added on the public board', loc='left'); ax.grid(axis='x', color='#e5e7eb', lw=.6)
save(f, 'fig09_steps.png')

# halves protocol
f, ax = plt.subplots(figsize=(11, 3.2)); ax.axis('off'); ax.set_xlim(0, 11); ax.set_ylim(-.3, 3.2)
box(.1, 1.8, 2.2, 1.2, 'Real rows, half A', 'source of the copies', '#bfdbfe'); box(.1, .2, 2.2, 1.2, 'Real rows, half B', 'reference + real class', '#e5e7eb')
box(3.1, 1.8, 2.5, 1.2, 'Nine copies', '600 rows each, fitted on A only', '#bbf7d0'); box(3.1, .2, 2.5, 1.2, 'Describe every row', 'copies, B rows, test rows:\nall against B', '#f3f4f6')
box(6.4, .9, 2.3, 1.4, 'Context of the reader', 'B rows = class "real"\ncopies = classes G1..G9', '#fef08a'); box(9.3, .9, 1.6, 1.4, 'Test rows', '10 probabilities\neach', '#fecaca')
arrow(2.3, 2.4, 3.1, 2.4); arrow(2.3, .8, 3.1, .8); arrow(4.35, 1.8, 4.35, 1.4); arrow(5.6, .8, 6.4, 1.3); arrow(5.6, 2.4, 6.4, 1.9); arrow(8.7, 1.6, 9.3, 1.6)
ax.text(5.5, -.12, 'then A and B change places; without this split a copy sits next to its own source rows and every real test row looks different (lesson F30)', ha='center', fontsize=8.3, style='italic', color=REAL)
ax.set_title('Disjoint halves: why the copies are a fair stand-in for a generator we cannot see', loc='left'); save(f, 'fig10_halves.png')
# per generator: before / after
G = C.GENS; f, ax = plt.subplots(1, 3, figsize=(14, 3.7)); xx = np.arange(9); w = .38
old_n = [.801, .675, .874, .811, .898, .802, .615, .871, .821]; new_n = [.927, .921, .976, .871, .926, .972, .872, .948, .864]
old_d = [.794, .929, .969, .761, .722, .919, .936, 1.0, .992]; new_d = [.951, .948, .987, .902, .904, .989, .952, 1.0, 1.0]
for a, (o, n, t1, lo) in zip(ax[:2], ((old_d, new_d, 'Detection AUC on labeled rows', 'grey: cross-table detector (12-18)   colour: form of c19, one split\nnot the same validation frame: read as a rough comparison'), (old_n, new_n, 'Naming AUC, pairs of tables', 'grey: cross-table model (12-19)   colour: copies in each table (12-22)\npairs of tables, other random draws; copy kinds chosen on these labels'))):
    a.bar(xx - w / 2, o, w, color='#cbd5e1'); a.bar(xx + w / 2, n, w, color=[GC[g] for g in G]); a.set_xticks(xx); a.set_xticklabels(G); a.set_ylim(.5, 1.02); a.set_title(t1, loc='left', fontsize=10); a.set_xlabel(lo, fontsize=7.6); a.grid(axis='y', color='#e5e7eb', lw=.6)
ld = [.0044, .0021, .0007, .0013, .0031, .0018, .0009, .0001, .0001]; ln = [.0021, .0013, .0021, .0006, .0007, .0022, .0053, .0031, .0046]; a = ax[2]
a.bar(xx, ld, color='#64748b', label='detection'); a.bar(xx, ln, bottom=ld, color='#f59e0b', label='naming'); a.set_xticks(xx); a.set_xticklabels(G); a.set_title('Where the file c19 still loses', loc='left', fontsize=10); a.set_ylabel('expected loss of score'); a.set_xlabel('our own estimate from the model\'s probabilities\non the test rows (total 0.037)', fontsize=7.6); a.legend(frameon=False, fontsize=8)
save(f, 'fig11_by_generator.png')

# predicted vs actual public score
PR = [(.565, .607), (.72, .731), (.778, .796), (.841, .847), (.845, .845), (.851, .855), (.857, .858), (.862, .865), (.873, .869), (.872, .868), (.700, .702), (.873, .870), (.876, .870), (.877, .874), (.925, .928), (.935, .933), (.946, .943), (.946, .945), (.946, .946), (.947, .948), (.948, .949), (.950, .950), (.951, .954), (.954, .955), (.955, .955), (.955, .956), (.957, .958), (.9585, .959)]
P = np.array(PR); f, ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); a = ax[0]; a.plot([.55, .97], [.55, .97], color=GREY, ls='--', lw=1); a.scatter(P[:, 0], P[:, 1], s=30, color='#2563eb', edgecolor=INK, lw=.5); a.set_xlabel('score predicted before the upload'); a.set_ylabel('public score'); a.set_title('Every upload had a written prediction', loc='left')
a = ax[1]; e = P[:, 1] - P[:, 0]; a.bar(np.arange(1, len(e) + 1), e, color=['#16a34a' if v >= 0 else '#dc2626' for v in e]); a.axhline(0, color=INK, lw=.8); a.set_ylim(-.012, .02); a.set_xlabel('upload number'); a.set_ylabel('actual minus predicted'); a.set_title(f'Mean absolute error {np.abs(e).mean():.4f} (first upload +0.042, cut off)', loc='left', fontsize=10)
save(f, 'fig12_predictions.png')
print(M.round(2).to_string())
