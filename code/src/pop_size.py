"""Number of rows a table was standardised on, and the share of real rows in its test file (IDEAS A197). Input: the competition's own numeric columns, no label of a test row.
Every numeric column is x = (k - mu) / sd with k on a lattice of integers. With M = sum of k over the N rows of the population, N mu = M is an integer, and so is N (sd^2 + mu^2), the sum of k^2. The offset and step of a column give mu and sd with a small known error, so
every candidate N gets a likelihood; the columns together single out one N in about half of the tables. Real training rows + real test rows = 0.75 N (inferred: 22 tables agree with EM, which runs a few percent higher; the last quarter is what the generators were fitted on).
share(t) = (0.75 N - real training rows) / test rows where the posterior of N is >= PMIN, else None. run: <python> -P src/pop_size.py -> cache/pop_size.csv (about a minute), read by src/gen2_post.py pop=1"""
import math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, zoo
PMIN, FILE = .9, os.path.join(C.CACHE, 'pop_size.csv')


def line(x, L):
    """offset and step of the lattice by least squares on the distinct values, with their covariance; None if the values are not on it"""
    u = np.unique(x); o, s = L; k = np.round((u - o) / s)
    for _ in range(4):
        A = np.c_[np.ones(len(u)), k]; b, *_ = np.linalg.lstsq(A, u, rcond=None); ok = np.abs(u - A @ b) < 1e-6
        if ok.mean() < .97: return None
        b, *_ = np.linalg.lstsq(A[ok], u[ok], rcond=None); k = np.round((u - b[0]) / b[1])
    r = (u - A @ b)[ok]; return b[0], b[1], np.linalg.inv(A[ok].T @ A[ok]) * max(r.var(), 2.9e-7 ** 2)


def size(t):
    """N with the highest likelihood and its posterior among all N that leave 60 to 80 % of the rows to the two files' real rows"""
    tr, te, num, _ = C.load(t); R = tr[tr.label == 'real']; n, m = len(R), len(te); Ns = np.arange(int(n / .80), int((n + m) / .60)); S = np.zeros(len(Ns))
    for c in num:
        x = np.r_[tr[c].to_numpy(float), te[c].to_numpy(float)]; L = zoo.finest(R[c].to_numpy(float)) if len(np.unique(x)) >= 8 else None; g = line(x, L) if L is not None else None
        if g is None: continue
        a, s, cov = g; sd, mu = 1 / s, -a / s; J = np.array([-1 / s, a / s ** 2]); emu, esd = math.sqrt(J @ cov @ J), math.sqrt(cov[1, 1]) / s ** 2
        for q, err in ((Ns * mu, np.hypot(Ns * emu, 1e-6)), (Ns * (sd * sd + mu * mu), np.hypot(Ns * np.sqrt((2 * sd * esd) ** 2 + (2 * mu * emu) ** 2), 1e-6))):
            if err.mean() <= .25: z = (q - np.round(q)) / err; S += np.log(.05 + .95 * np.exp(-z * z / 2) / (np.sqrt(2 * np.pi) * err))
    p = np.exp(S - np.logaddexp.reduce(S)); i = int(S.argmax()); return int(Ns[i]), float(p[i]), n, m


def share():
    o = pd.read_csv(FILE); return {r.table: r.share for r in o.itertuples() if r.posterior >= PMIN}


if __name__ == '__main__':
    o = pd.DataFrame([dict(zip(('N', 'posterior', 'real_train', 'test'), size(t)), table=t) for t in C.TABLES])[['table', 'N', 'posterior', 'real_train', 'test']]; o['share'] = (.75 * o.N - o.real_train) / o.test; o.to_csv(FILE, index=False); u = o[o.posterior >= PMIN]; print(len(u), 'tables with a safe N, share of real test rows %.3f to %.3f' % (u.share.min(), u.share.max())); print(u.round(3).to_string(index=False))
