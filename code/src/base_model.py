"""The pretrained base model is pinned (RULES N2, WRITEUP): TabICLv2, Hugging Face jingang/TabICL, revision 4dcd344ece2c00be9e831fdd35bed57b5ad83e19 (2026-02-12). tabicl downloads whatever that page serves on the day of the run, so every script that scores with it checks the file it loaded and stops at another one.
Weights of our own fine-tuning (src/ft_icl.py) have other names: their hash is printed, compare it with WRITEUP."""
import hashlib, os
SHA = {'tabicl-classifier-v2-20260212.ckpt': 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0', 'tabicl-regressor-v2-20260212.ckpt': '0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'}
_seen = set()


def check(m, own=False):
    """m = a tabicl estimator that has loaded its weights; own=True: our fine-tuned weights are expected; returns m"""
    p = str(m.model_path_)
    if p in _seen: return m
    h, n = hashlib.sha256(open(p, 'rb').read()).hexdigest(), os.path.basename(p)
    if own: print('own weights', n, h[:16], flush=True)
    elif SHA.get(n) != h: raise RuntimeError(f'base model {n} has SHA-256 {h}, expected {SHA.get(n)}')
    _seen.add(p); return m
