"""Ranking model: scientific-document embeddings, citation-graph features, a small classifier and MMR.

Embedders (config similarity.model or --models):
  specter2  allenai/specter2_base with the proximity adapter (needs the `adapters` package)
  scincl    malteos/scincl (plain transformers)
  minilm    sentence-transformers/all-MiniLM-L6-v2 (the model the current feed uses)
  tfidf     no download; used for offline tests only
Vectors are L2-normalised and cached per model, keyed by paper key.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from core import CACHE, WEIGHTS

MODELS = {'specter2': 'allenai/specter2_base', 'scincl': 'malteos/scincl', 'minilm': 'sentence-transformers/all-MiniLM-L6-v2'}


def text_of(r):
    return (r.get('title') or '').strip(), (r.get('abstract') or '').strip()


class Embedder:
    def __init__(self, name):
        self.name = name
        self.path = CACHE / ('emb_%s.npz' % name)
        self.store = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.store = dict(zip(z['keys'].tolist(), z['vecs']))
        self._m = None

    def _load(self):
        if self._m is not None:
            return
        import torch
        torch.set_num_threads(max(1, __import__('os').cpu_count() or 1))
        if self.name == 'minilm':
            from sentence_transformers import SentenceTransformer
            self._m = ('st', SentenceTransformer(MODELS['minilm']))
            return
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODELS[self.name])
        if self.name == 'specter2':
            from adapters import AutoAdapterModel
            m = AutoAdapterModel.from_pretrained(MODELS['specter2'])
            m.load_adapter('allenai/specter2', source='hf', load_as='proximity', set_active=True)
        else:
            from transformers import AutoModel
            m = AutoModel.from_pretrained(MODELS[self.name])
        m.eval()
        self._m = ('hf', tok, m)

    def _encode(self, recs):
        if self.name == 'tfidf':
            raise RuntimeError('tfidf vectors are fitted per batch, see embed()')
        self._load()
        if self._m[0] == 'st':
            texts = [(t + '. ' + a)[:2000] for t, a in map(text_of, recs)]
            return self._m[1].encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        import torch
        _, tok, m = self._m
        out = []
        for i in range(0, len(recs), 32):
            batch = [t + tok.sep_token + a for t, a in map(text_of, recs[i:i + 32])]
            enc = tok(batch, padding=True, truncation=True, max_length=320, return_tensors='pt', return_token_type_ids=False)
            with torch.no_grad():
                v = m(**enc).last_hidden_state[:, 0, :].numpy()
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.vstack(out) if out else np.zeros((0, 768), 'float32')

    def embed(self, recs, keys=None):
        if self.name == 'tfidf':
            from sklearn.feature_extraction.text import TfidfVectorizer
            v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=1, max_features=60000)
            X = v.fit_transform([(t + '. ' + a) for t, a in map(text_of, recs)]).astype('float32').toarray()
            return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        keys = keys or [r['key'] for r in recs]
        missing = [i for i, k in enumerate(keys) if k not in self.store]
        if missing:
            vecs = self._encode([recs[i] for i in missing])
            for i, v in zip(missing, vecs):
                self.store[keys[i]] = v.astype('float32')
        return np.vstack([self.store[k] for k in keys]) if keys else np.zeros((0, 768), 'float32')

    def save(self):
        if self.name != 'tfidf' and self.store:
            ks = list(self.store)
            np.savez(self.path, keys=np.array(ks), vecs=np.vstack([self.store[k] for k in ks]))


# ---------- profile ----------
class Profile:
    """The positives (with weights), the disliked items, and their reference sets."""

    def __init__(self, pos, neg=None):
        self.pos = pos            # records with 'w' (weight) and 'key'
        self.neg = neg or []
        self.ids = {p.get('oa') for p in pos if p.get('oa')}
        # title-only items (no abstract) are too thin to compare texts with; they still count for citations
        self.simw = np.array([p.get('w', 1.0) if len((p.get('abstract') or '')) > 80 or len(p.get('title') or '') > 70 else 0.0 for p in pos])
        cnt = {}
        for p in pos:
            for r in p.get('refs') or []:
                cnt[r] = cnt.get(r, 0) + p.get('w', 1.0)
        self.refcount = cnt


FEATURES = ['sim_max', 'sim_top5', 'sim_centroid', 'cites_reading', 'shared_refs', 'has_refs', 'keyword', 'watched', 'sim_disliked']


def features(cands, E_c, prof, E_p, E_n=None, kw=None, watched=None, exclude_self=False):
    """Feature matrix for candidates. With exclude_self, a candidate's own row in the profile is ignored
    (used when the candidates are the positives themselves during training)."""
    n = len(cands)
    S = E_c @ E_p.T if len(E_p) else np.zeros((n, 1))
    w = prof.simw if prof.pos else np.ones(1)
    pkeys = [p['key'] for p in prof.pos]
    if exclude_self:
        idx = {k: j for j, k in enumerate(pkeys)}
        for i, c in enumerate(cands):
            j = idx.get(c['key'])
            if j is not None:
                S[i, j] = -1
    Sw = np.where(w[None, :] > 0, S * w[None, :], -1.0) if len(E_p) else S
    srt = np.sort(Sw, axis=1)
    k = min(5, srt.shape[1])
    cen = (E_p * w[:, None]).sum(0) if len(E_p) else np.zeros(E_c.shape[1])
    cen = cen / max(np.linalg.norm(cen), 1e-9)
    X = np.zeros((n, len(FEATURES)), 'float32')
    X[:, 0] = srt[:, -1]
    X[:, 1] = srt[:, -k:].mean(1)
    X[:, 2] = E_c @ cen
    pw = {p['key']: p.get('w', 1.0) for p in prof.pos}
    for i, c in enumerate(cands):
        refs = list(c.get('refs') or [])
        own = c.get('oa')
        self_w = pw.get(c['key'], 0.0) if exclude_self else 0.0  # leave the paper's own references out of the profile counts
        direct = sum(1 for r in refs if r in prof.ids and r != own)
        shared = sum(math.log1p(max(0.0, prof.refcount.get(r, 0) - self_w)) for r in refs)
        X[i, 3] = math.log1p(direct)
        X[i, 4] = shared / math.sqrt(len(refs) + 1)
        X[i, 5] = 1.0 if refs else 0.0
        X[i, 6] = min((kw or {}).get(c['key'], 0), 15) / 15
        X[i, 7] = 1.0 if (watched or {}).get(c['key']) else 0.0
    if E_n is not None and len(E_n):
        X[:, 8] = (E_c @ E_n.T).max(1)
    return X


class Ranker:
    def __init__(self, C=0.5):
        self.C = C
        self.clf = None
        self.mu = None
        self.sd = None

    def fit(self, Xp, Xn, wp=None):
        from sklearn.linear_model import LogisticRegression
        X = np.vstack([Xp, Xn])
        y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
        sw = np.r_[wp if wp is not None else np.ones(len(Xp)), np.ones(len(Xn))]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.clf = LogisticRegression(C=self.C, class_weight='balanced', max_iter=2000)
        self.clf.fit((X - self.mu) / self.sd, y, sample_weight=sw)
        return self

    def score(self, X):
        return self.clf.predict_proba((X - self.mu) / self.sd)[:, 1]

    def weights(self):
        return dict(zip(FEATURES, (self.clf.coef_[0]).round(3).tolist()))


def mmr(idx, scores, E, k=10, lam=0.75):
    """Maximal Marginal Relevance: pick k of idx, trading score against similarity to what is already picked."""
    idx = list(idx)
    if not idx:
        return []
    s = np.asarray(scores, float)
    lo, hi = s[idx].min(), s[idx].max()
    rel = {i: (s[i] - lo) / (hi - lo + 1e-9) for i in idx}
    chosen = []
    while idx and len(chosen) < k:
        if not chosen:
            best = max(idx, key=lambda i: rel[i])
        else:
            Ec = E[chosen]
            best = max(idx, key=lambda i: lam * rel[i] - (1 - lam) * float((Ec @ E[i]).max()))
        chosen.append(best)
        idx.remove(best)
    return chosen


def explain(c, x, prof, E_ci, E_p):
    """One short reason a paper ranked high, from its strongest signal."""
    parts = []
    if x[3] > 0:
        n = int(round(math.expm1(x[3])))
        parts.append('cites %d paper%s from your library or manuscripts' % (n, '' if n == 1 else 's'))
    if x[7] > 0:
        parts.append('by someone you watch')
    if len(E_p):
        j = int(np.argmax(np.where(prof.simw > 0, E_p @ E_ci, -9)))
        parts.append('close to "%s"' % prof.pos[j]['title'][:90])
    return '; '.join(parts[:2])
