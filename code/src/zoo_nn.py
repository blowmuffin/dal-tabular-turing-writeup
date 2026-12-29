"""Neural members of the zoo (IDEAS A118), own PyTorch code after the published descriptions: CTGAN and TVAE (Xu et al. 2019: mode-specific normalisation by a variational Gaussian mixture, conditional vector with log-frequency
training-by-sampling, packed critic, gradient penalty / Gaussian decoder with learned sigma), CopulaGAN (numerics to normal scores first, then CTGAN), TabDDPM (Kotelnikov et al. 2022: quantile-normal numerics, Gaussian + multinomial
diffusion, MLP denoiser). Fitted on real rows of the competition files only (RULES N1); seeded; no pretrained weights.
Input cache/znn_in_s<seed>_<t>.npz (M: real rows of one half, encoded as in replicas.enc; iscat). Output cache/znn_s<seed>_<t>_<model>.npy (n rows in the same encoding).
<torch python> -P src/zoo_nn.py seed=0 tables=T10,T27 [models=ctgan,tvae,copgan,ddpm] [epochs=300] [n=1000] [device=cuda] [threads=4]"""
import os, sys, time, warnings
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import QuantileTransformer
warnings.filterwarnings('ignore')
CA = os.environ.get('TT_CACHE', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cache'))


class Modes:
    """columns -> [tanh value, one-hot mode] or one-hot level; keeps the block layout"""
    def __init__(s, M, iscat, rng):
        s.iscat, s.gm, s.blocks, out = iscat, [], [], []
        for j in range(M.shape[1]):
            x = M[:, j]
            if iscat[j]: k = int(x.max()) + 1; out.append(np.eye(k)[x.astype(int)]); s.blocks.append(('c', k)); s.gm.append(None); continue
            g = BayesianGaussianMixture(n_components=min(10, len(np.unique(x))), weight_concentration_prior_type='dirichlet_process', weight_concentration_prior=.001, n_init=1, random_state=0, max_iter=100).fit(x[:, None]); v = np.where(g.weights_ > .005)[0]; mu, sd = g.means_[v, 0], np.sqrt(g.covariances_[v, 0, 0])
            p = g.predict_proba(x[:, None])[:, v] + 1e-6; p /= p.sum(1, keepdims=True); m = (p.cumsum(1) > rng.random((len(x), 1))).argmax(1); out += [np.clip((x - mu[m]) / (4 * sd[m]), -.99, .99)[:, None], np.eye(len(v))[m]]; s.blocks += [('t', 1), ('m', len(v))]; s.gm.append((mu, sd))
        s.X = np.concatenate(out, 1).astype(np.float32); s.dim = s.X.shape[1]

    def back(s, Y, sig=None, rng=None):
        o, p, b = [], 0, 0
        for j, c in enumerate(s.iscat):
            if c: k = s.blocks[b][1]; o.append(Y[:, p:p + k].argmax(1)); p += k; b += 1; continue
            k = s.blocks[b + 1][1]; a = Y[:, p]; a = a + rng.normal(0, 1, len(a)) * sig[p] if sig is not None else a; mu, sd = s.gm[j]; m = Y[:, p + 1:p + 1 + k].argmax(1); o.append(np.clip(a, -1, 1) * 4 * sd[m] + mu[m]); p += 1 + k; b += 2
        return np.column_stack(o).astype(float)


def act(x, blocks, tau=.2):
    o, p = [], 0
    for t, k in blocks: o.append(torch.tanh(x[:, p:p + k]) if t == 't' else F.gumbel_softmax(x[:, p:p + k], tau=tau)); p += k
    return torch.cat(o, 1)


class Res(nn.Module):
    def __init__(s, i, o): super().__init__(); s.f = nn.Linear(i, o); s.b = nn.BatchNorm1d(o)
    def forward(s, x): return torch.cat([torch.relu(s.b(s.f(x))), x], 1)


def ctgan(M, iscat, n, epochs, dev, rng, pac=10, bs=500):
    T = Modes(M, iscat, rng); X = torch.tensor(T.X, device=dev); N = len(X); cb, p = [], 0
    for t, k in T.blocks: cb += [(p, k)] if t == 'c' else []; p += k
    nc = sum(k for _, k in cb); off = np.cumsum([0] + [k for _, k in cb]); freq = [T.X[:, a:a + k].sum(0) for a, k in cb]; lf = [np.log(f + 1) / np.log(f + 1).sum() for f in freq]; rows = [[np.where(T.X[:, a + v] > 0)[0] for v in range(k)] for a, k in cb]; bs = min(bs, max(pac * 2, N // pac * pac))
    G = nn.Sequential(Res(128 + nc, 256), Res(128 + nc + 256, 256), nn.Linear(128 + nc + 512, T.dim)).to(dev); D = nn.Sequential(nn.Linear((T.dim + nc) * pac, 256), nn.LeakyReLU(.2), nn.Dropout(.5), nn.Linear(256, 256), nn.LeakyReLU(.2), nn.Dropout(.5), nn.Linear(256, 1)).to(dev)
    og = torch.optim.Adam(G.parameters(), 2e-4, (.5, .9), weight_decay=1e-6); od = torch.optim.Adam(D.parameters(), 2e-4, (.5, .9), weight_decay=1e-6)

    def cond(m, train=True):
        C = np.zeros((m, nc), np.float32)
        if not nc: return C, None, None, rng.integers(0, N, m)
        c = rng.integers(0, len(cb), m); v = np.zeros(m, int)
        for q in range(len(cb)): w = c == q; v[w] = rng.choice(cb[q][1], w.sum(), p=lf[q] if train else freq[q] / freq[q].sum())
        C[np.arange(m), off[c] + v] = 1; r = np.array([(lambda z: z[rng.integers(len(z))] if len(z) else rng.integers(N))(rows[a][b]) for a, b in zip(c, v)]) if train else None; return C, c, v, r
    crit = lambda x, c: D(torch.cat([x, c], 1).view(-1, (T.dim + nc) * pac))
    for it in range(epochs * max(1, N // bs)):
        C, c, v, r = cond(bs); C1 = torch.tensor(C, device=dev); perm = rng.permutation(bs); real = X[torch.as_tensor(r[perm], device=dev)]; C2 = C1[torch.as_tensor(perm, device=dev)]
        with torch.no_grad(): fake = act(G(torch.cat([torch.randn(bs, 128, device=dev), C1], 1)), T.blocks)
        a = torch.rand(bs // pac, 1, 1, device=dev).repeat(1, pac, 1).view(-1, 1); R, K = torch.cat([real, C2], 1), torch.cat([fake, C1], 1); I = (a * R + (1 - a) * K).requires_grad_(True); g = torch.autograd.grad(D(I.view(-1, (T.dim + nc) * pac)).sum(), I, create_graph=True)[0]; gp = ((g.view(bs // pac, -1).norm(2, 1) - 1) ** 2).mean() * 10
        ld = crit(fake, C1).mean() - crit(real, C2).mean() + gp; od.zero_grad(); ld.backward(); od.step()
        C, c, v, _ = cond(bs); C1 = torch.tensor(C, device=dev); raw = G(torch.cat([torch.randn(bs, 128, device=dev), C1], 1)); lg = -crit(act(raw, T.blocks), C1).mean()
        if nc:
            for q, (p0, k) in enumerate(cb):
                w = np.where(c == q)[0]
                if len(w): lg = lg + F.cross_entropy(raw[torch.as_tensor(w, device=dev), p0:p0 + k], torch.as_tensor(v[w], device=dev), reduction='sum') / bs
        og.zero_grad(); lg.backward(); og.step()
    G.eval() if False else None  # the published code samples with batch norm in training mode
    with torch.no_grad(): Y = [act(G(torch.cat([torch.randn(bs, 128, device=dev), torch.tensor(cond(bs, False)[0], device=dev)], 1)), T.blocks).cpu().numpy() for _ in range(n // bs + 1)]
    return T.back(np.concatenate(Y)[:n])


def tvae(M, iscat, n, epochs, dev, rng, bs=500, noise=1., last=0):  # noise = share of the learned sd added to the decoder mean when sampling, last=1 trains on the incomplete last batch too (IDEAS A163)
    T = Modes(M, iscat, rng); X = torch.tensor(T.X, device=dev); N = len(X); E = nn.Sequential(nn.Linear(T.dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 256)).to(dev); Dc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, T.dim)).to(dev); S = nn.Parameter(torch.ones(T.dim, device=dev) * .1); o = torch.optim.Adam([*E.parameters(), *Dc.parameters(), S], 1e-3, weight_decay=1e-5); bs = min(bs, N)
    for ep in range(epochs):
        pm = torch.as_tensor(rng.permutation(N), device=dev)
        for i in range(0, N if last else N - bs + 1, bs):
            x = X[pm[i:i + bs]]; mu, lv = E(x).chunk(2, 1); r = Dc(mu + torch.randn_like(mu) * torch.exp(.5 * lv)); L, p = 0, 0
            for t, k in T.blocks:
                if t == 't': L = L + ((x[:, p] - torch.tanh(r[:, p])) ** 2 / 2 / S[p] ** 2).sum() + torch.log(S[p]) * len(x)
                else: L = L + F.cross_entropy(r[:, p:p + k], x[:, p:p + k].argmax(1), reduction='sum')
                p += k
            loss = 2 * L / len(x) - .5 * (1 + lv - mu ** 2 - lv.exp()).sum() / len(x); o.zero_grad(); loss.backward(); o.step(); S.data.clamp_(.01, 1.)
    with torch.no_grad(): Y = Dc(torch.randn(n, 128, device=dev)); p = 0; Y = torch.cat([torch.tanh(Y[:, a:a + k]) if t == 't' else Y[:, a:a + k] for (t, k), a in zip(T.blocks, np.cumsum([0] + [k for _, k in T.blocks])[:-1])], 1)
    return T.back(Y.cpu().numpy(), noise * S.detach().cpu().numpy(), rng)


def copgan(M, iscat, n, epochs, dev, rng):
    ni = np.where(~iscat)[0]; Z = M.copy(); Q = QuantileTransformer(output_distribution='normal', n_quantiles=min(1000, len(M)), random_state=0).fit(M[:, ni]) if len(ni) else None
    if len(ni): Z[:, ni] = Q.transform(M[:, ni])
    Y = ctgan(Z, iscat, n, epochs, dev, rng)
    if len(ni): Y[:, ni] = Q.inverse_transform(Y[:, ni])
    return Y


class Scale:
    """'m': min-max to [-1, 1], 'z': standard scores; both clip to the training range on the way back (IDEAS A123, grid of 12-22)"""
    def __init__(s, k, X): s.k, s.lo, s.hi, s.mu, s.sd = k, X.min(0), X.max(0), X.mean(0), X.std(0) + 1e-9
    def transform(s, X): return 2 * (X - s.lo) / (s.hi - s.lo + 1e-9) - 1 if s.k == 'm' else (X - s.mu) / s.sd
    def inverse_transform(s, Z): return np.clip((Z + 1) / 2 * (s.hi - s.lo + 1e-9) + s.lo if s.k == 'm' else Z * s.sd + s.mu, s.lo, s.hi)


def ddpm(M, iscat, n, epochs, dev, rng, steps=1000, iters=None, bs=1024, tr='q', width=512):
    ni, ci = np.where(~iscat)[0], np.where(iscat)[0]; N = len(M); K = [int(M[:, j].max()) + 1 for j in ci]; q = QuantileTransformer(output_distribution='normal', n_quantiles=max(min(N // 30, 1000), 10), subsample=10 ** 9, random_state=0).fit(M[:, ni]) if len(ni) and tr == 'q' else Scale(tr, M[:, ni]) if len(ni) else None
    Xn = torch.tensor(q.transform(M[:, ni]) if len(ni) else np.zeros((N, 0)), dtype=torch.float32, device=dev); Xc = [torch.tensor(M[:, j].astype(int), device=dev) for j in ci]; s = .008; f = np.cos((np.arange(steps + 1) / steps + s) / (1 + s) * np.pi / 2) ** 2; be = np.clip(1 - f[1:] / f[:-1], 0, .999); al = 1 - be; ab = np.cumprod(al); tt = lambda v: torch.tensor(v, dtype=torch.float32, device=dev); AB, AL, BE = tt(ab), tt(al), tt(be); d = len(ni) + sum(K)
    class Net(nn.Module):
        def __init__(s_): super().__init__(); s_.e = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128)); s_.p = nn.Linear(d, 128); s_.m = nn.Sequential(nn.Linear(128, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, d))
        def forward(s_, x, t): h = torch.exp(-np.log(10000) * torch.arange(64, device=dev) / 64) * t[:, None].float(); return s_.m(s_.p(x) + s_.e(torch.cat([h.cos(), h.sin()], 1)))
    net = Net().to(dev); o = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-5); iters = iters or epochs * 25; bs = min(bs, N); pos = np.cumsum([len(ni)] + K)
    for it in range(iters):
        for g in o.param_groups: g['lr'] = 1e-3 * (1 - it / iters)
        i = torch.randint(0, N, (bs,), device=dev); t = torch.randint(0, steps, (bs,), device=dev); a = AB[t][:, None]; e = torch.randn(bs, len(ni), device=dev); inp = [a.sqrt() * Xn[i] + (1 - a).sqrt() * e]
        for c, k in zip(Xc, K): keep = torch.rand(bs, device=dev) < AB[t]; inp.append(F.one_hot(torch.where(keep, c[i], torch.randint(0, k, (bs,), device=dev)), k).float())
        y = net(torch.cat(inp, 1), t); L = F.mse_loss(y[:, :len(ni)], e) if len(ni) else 0
        for h, (c, k) in enumerate(zip(Xc, K)): L = L + F.cross_entropy(y[:, pos[h]:pos[h] + k], c[i]) / len(K)
        o.zero_grad(); L.backward(); o.step()
    with torch.no_grad():
        x = torch.randn(n, len(ni), device=dev); c = [torch.randint(0, k, (n,), device=dev) for k in K]
        for t in reversed(range(steps)):
            y = net(torch.cat([x] + [F.one_hot(v, k).float() for v, k in zip(c, K)], 1), torch.full((n,), t, device=dev)); pv = AB[t - 1] if t else torch.tensor(1., device=dev)
            if len(ni): x0 = (x - (1 - AB[t]).sqrt() * y[:, :len(ni)]) / AB[t].sqrt(); mu = (pv.sqrt() * BE[t] * x0 + AL[t].sqrt() * (1 - pv) * x) / (1 - AB[t]); x = mu + (BE[t] * (1 - pv) / (1 - AB[t])).sqrt() * torch.randn_like(x) * (t > 0)
            for h, k in enumerate(K): p0 = F.softmax(y[:, pos[h]:pos[h] + k], 1); w = (AL[t] * F.one_hot(c[h], k) + BE[t] / k) * (pv * p0 + (1 - pv) / k); c[h] = torch.multinomial(w / w.sum(1, keepdim=True), 1)[:, 0]
    out = np.zeros((n, M.shape[1]))
    if len(ni): out[:, ni] = q.inverse_transform(np.nan_to_num(x.cpu().numpy().astype(float)))
    for h, j in enumerate(ci): out[:, j] = c[h].cpu().numpy()
    return out


def gdiff(M, iscat, n, dev, iters=2000, steps=100, width=256, beta='l', bs=256, lr=1e-3, nq=30):
    """plain Gaussian diffusion on normal scores of the numerics and one-hot categories together (argmax at the end), no clipping of x0: the kind of short script that blows up (IDEAS A128). beta l = linear 1e-4..0.02, c = cosine, s = linear stretched so that the last step is noise"""
    ni, ci = np.where(~iscat)[0], np.where(iscat)[0]; N = len(M); K = [int(M[:, j].max()) + 1 for j in ci]; q = QuantileTransformer(output_distribution='normal', n_quantiles=max(min(N // nq, 1000), 10), subsample=10 ** 9, random_state=0).fit(M[:, ni]) if len(ni) else None
    X = torch.tensor(np.column_stack(([q.transform(M[:, ni])] if len(ni) else []) + [np.eye(k)[M[:, j].astype(int)] for j, k in zip(ci, K)]), dtype=torch.float32, device=dev); d = X.shape[1]
    if beta[0] == 'c': f = np.cos((np.arange(steps + 1) / steps + .008) / 1.008 * np.pi / 2) ** 2; be = np.clip(1 - f[1:] / f[:-1], 0, float('.' + (beta[1:] or '999')))  # c99 = largest step .99 (IDEAS A163)
    else: k = 1000 / steps if beta == 's' else 1; be = np.linspace(1e-4 * k, min(.02 * k, .999), steps)
    al = 1 - be; ab = np.cumprod(al); BE, AL, AB = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (be, al, ab))
    net = nn.Sequential(nn.Linear(d + 1, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, d)).to(dev); o = torch.optim.Adam(net.parameters(), lr); bs = min(bs, N)
    for it in range(iters): i, t = torch.randint(0, N, (bs,), device=dev), torch.randint(0, steps, (bs,), device=dev); a = AB[t][:, None]; e = torch.randn(bs, d, device=dev); L = F.mse_loss(net(torch.cat([a.sqrt() * X[i] + (1 - a).sqrt() * e, (t[:, None].float() / steps)], 1)), e); o.zero_grad(); L.backward(); o.step()
    with torch.no_grad():
        x = torch.randn(n, d, device=dev)
        for t in reversed(range(steps)): e = net(torch.cat([x, torch.full((n, 1), t / steps, device=dev)], 1)); x = (x - BE[t] / (1 - AB[t]).sqrt() * e) / AL[t].sqrt() + (BE[t].sqrt() * torch.randn_like(x) if t else 0)
    Y = np.nan_to_num(x.cpu().numpy().astype(float)); out = np.zeros((n, M.shape[1])); c0 = len(ni)
    if len(ni): out[:, ni] = q.inverse_transform(Y[:, :len(ni)])
    for j, k in zip(ci, K): out[:, j] = Y[:, c0:c0 + k].argmax(1); c0 += k
    return out


class Mat:
    """numerics scaled (t: q normal scores, z standard scores, m min-max to [-1, 1]) next to one-hot categories, and back (sampled or argmax categories, numerics inside the training range)"""
    def __init__(s, M, iscat, t, nq):
        s.ni, s.ci = np.where(~iscat)[0], np.where(iscat)[0]; N = len(M); s.K = [int(M[:, j].max()) + 1 for j in s.ci]; s.D = M.shape[1]; s.lo, s.hi = M.min(0), M.max(0)
        s.q = None if not len(s.ni) else QuantileTransformer(output_distribution='normal', n_quantiles=max(min(N // nq, 1000), 10), subsample=10 ** 9, random_state=0).fit(M[:, s.ni]) if t == 'q' else Scale(t, M[:, s.ni])
        s.X = np.column_stack(([s.q.transform(M[:, s.ni])] if len(s.ni) else []) + [np.eye(k)[M[:, j].astype(int)] for j, k in zip(s.ci, s.K)]).astype(np.float32); s.nn = len(s.ni)
    def back(s, Y, rng, argmax):
        Y = np.nan_to_num(Y.astype(float)); out = np.zeros((len(Y), s.D)); c0 = s.nn
        if s.nn: out[:, s.ni] = np.clip(s.q.inverse_transform(Y[:, :s.nn]), s.lo[s.ni], s.hi[s.ni])
        for j, k in zip(s.ci, s.K): P = Y[:, c0:c0 + k]; out[:, j] = P.argmax(1) if argmax else np.minimum((rng.random(len(Y))[:, None] * P.sum(1, keepdims=True) > np.cumsum(P, 1)).sum(1), k - 1); c0 += k
        return out


def gvae(M, iscat, n, dev, rng, iters=5000, lat=16, width=128, beta=1., noise=0., t='q', nq=30, bs=256, lr=1e-3, am=0, wn='1', wc='1', epochs=0):
    """plain VAE: squared error on the numerics, cross-entropy on the categories, beta x KL (sums over the row); samples = decoder mean + noise x the residual sd; wn / wc = weights of the numeric / category loss: a number, m = mean over the numerics / the categoricals, a = mean over all outputs (IDEAS A129)"""
    T = Mat(M, iscat, t, nq); X = torch.tensor(T.X, device=dev); N, d = X.shape; bs = min(bs, N); iters = epochs * max(N // bs, 1) if epochs else iters; W = lambda w, k: {'m': 1 / max(k, 1), 'a': 1 / d}[w] if w in 'ma' else float(w); wn, wc = W(wn, T.nn), W(wc, len(T.K)); enc = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2 * lat)).to(dev); dec = nn.Sequential(nn.Linear(lat, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, d)).to(dev); o = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr)
    def ce(y, x): return sum(F.cross_entropy(y[:, c:c + k], x[:, c:c + k].argmax(1), reduction='none') for c, k in zip(np.cumsum([T.nn] + T.K[:-1]), T.K)) if T.K else 0
    for it in range(iters): x = X[torch.randint(0, N, (bs,), device=dev)]; m, v = enc(x).chunk(2, 1); v = v.clamp(-10, 10); y = dec(m + torch.randn_like(m) * (v / 2).exp()); L = (wn * ((y[:, :T.nn] - x[:, :T.nn]) ** 2).sum(1) + wc * ce(y, x) - beta * .5 * (1 + v - m ** 2 - v.exp()).sum(1)).mean(); o.zero_grad(); L.backward(); o.step()
    with torch.no_grad():
        m, v = enc(X).chunk(2, 1); sd = (dec(m + torch.randn_like(m) * (v.clamp(-10, 10) / 2).exp())[:, :T.nn] - X[:, :T.nn]).std(0); y = dec(torch.randn(n, lat, device=dev)); y[:, :T.nn] += noise * sd * torch.randn(n, T.nn, device=dev); c0 = T.nn
        for k in T.K: y[:, c0:c0 + k] = y[:, c0:c0 + k].softmax(1); c0 += k
    return T.back(y.cpu().numpy(), rng, am)


def ggan(M, iscat, n, dev, rng, iters=5000, lat=64, width=256, loss='b', t='q', nq=30, bs=256, lr=2e-4, am=0, dstep=1):
    """plain GAN: softmax categories, loss b = cross-entropy, w = Wasserstein with gradient penalty (IDEAS A129)"""
    T = Mat(M, iscat, t, nq); X = torch.tensor(T.X, device=dev); N, d = X.shape; bs = min(bs, N); G = nn.Sequential(nn.Linear(lat, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, d)).to(dev); D = nn.Sequential(nn.Linear(d, width), nn.LeakyReLU(.2), nn.Linear(width, width), nn.LeakyReLU(.2), nn.Linear(width, 1)).to(dev); og, od = torch.optim.Adam(G.parameters(), lr, betas=(.5, .9)), torch.optim.Adam(D.parameters(), lr, betas=(.5, .9))
    def gen(m):
        y = G(torch.randn(m, lat, device=dev)); o, c0 = [y[:, :T.nn]], T.nn
        for k in T.K: o.append(y[:, c0:c0 + k].softmax(1)); c0 += k
        return torch.cat(o, 1)
    for it in range(iters):
        for _ in range(dstep):
            x, f = X[torch.randint(0, N, (bs,), device=dev)], gen(bs).detach(); a, b = D(x), D(f)
            if loss == 'b': L = F.softplus(-a).mean() + F.softplus(b).mean()
            else: e = torch.rand(bs, 1, device=dev); h = (e * x + (1 - e) * f).requires_grad_(); g = torch.autograd.grad(D(h).sum(), h, create_graph=True)[0]; L = b.mean() - a.mean() + 10 * ((g.norm(dim=1) - 1) ** 2).mean()
            od.zero_grad(); L.backward(); od.step()
        b = D(gen(bs)); L = F.softplus(-b).mean() if loss == 'b' else -b.mean(); og.zero_grad(); L.backward(); og.step()
    with torch.no_grad(): y = gen(n)
    return T.back(y.cpu().numpy(), rng, am)


def make(m, M, iscat, n, ep, dev, rng, kw):
    """'ctgan', .. or a variant: ddpm_q500[_s100][_w256] = transform q / m / z, 500 updates, 100 diffusion steps, width 256; ctgan_e20, copgan_e20, tvae_e20 = 20 epochs"""
    if '_' not in m: return globals()[m](M, iscat, n, ep, dev, rng, **({'iters': int(kw['iters'])} if m == 'ddpm' and 'iters' in kw else {}))
    b, *a = m.split('_')
    if b in ('gv', 'gg'):
        o = {x[0]: x[1:] for x in a}; f = dict(iters=int(o.get('i', 5000)), t=o.get('t', 'q'), nq=int(o.get('q', 30)), am=int(o.get('a', 0))); return gvae(M, iscat, n, dev, rng, lat=int(o.get('l', 16)), width=int(o.get('w', 128)), beta=int(o.get('b', 100)) / 100, noise=int(o.get('n', 0)) / 100, wn=o.get('x', '1'), wc=o.get('y', '1'), epochs=int(o.get('e', 0)), **f) if b == 'gv' else ggan(M, iscat, n, dev, rng, lat=int(o.get('l', 64)), width=int(o.get('w', 256)), loss=o.get('c', 'b'), dstep=int(o.get('d', 1)), **f)
    if b == 'gd': o = {x[0]: x[1:] for x in a}; return gdiff(M, iscat, n, dev, iters=int(o.get('i', 2000)), steps=int(o.get('s', 100)), width=int(o.get('w', 256)), beta=o.get('b', 'l'), nq=int(o.get('q', 30)))
    if b != 'ddpm': return globals()[b](M, iscat, n, int(a[0][1:]), dev, rng, **({k: v for x in a[1:] for k, v in [('noise', int(x[1:]) / 100) if x[0] == 'n' else ('last', 1)]} if b == 'tvae' else {}))  # tvae_e600_n0_l = 600 epochs, no noise, last batch kept
    o = {x[0]: int(x[1:]) for x in a[1:]}; return ddpm(M, iscat, n, ep, dev, rng, steps=o.get('s', 1000), iters=int(a[0][1:]), tr=a[0][0], width=o.get('w', 512))


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:]); seed, ep, n, dev = int(kw.get('seed', 0)), int(kw.get('epochs', 300)), int(kw.get('n', 1000)), kw.get('device', 'cuda'); torch.set_num_threads(int(kw.get('threads', 4)))
    for t in kw['tables'].split(','):
        z = np.load(f'{CA}/znn_in_s{seed}_{t}.npz'); M, iscat = z['M'], z['iscat']
        for m in kw.get('models', 'ctgan,tvae,copgan,ddpm').split(','):
            p = f'{CA}/znn_s{seed}_{t}_{m}.npy'
            if os.path.exists(p): continue
            torch.manual_seed(seed * 1000 + int(t[1:])); t0 = time.time(); Y = make(m, M, iscat, n, ep, dev, np.random.default_rng(seed + int(t[1:])), kw); assert np.isfinite(Y).all(), (t, m); np.save(p, Y); print(t, m, len(M), 'rows', 'sec %.0f' % (time.time() - t0), flush=True)
