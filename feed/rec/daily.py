"""Daily ranking with the v3 recommender (used when config.yml has `ranker: v3`).

Each run: resolve new ground truth, fetch extra candidates (complete arXiv listings and papers citing your reading),
add OpenAlex references, embed, retrain the classifier on your positives against recent unlabelled papers,
score today's papers, keep the best, and choose the daily picks with MMR.
"""
import datetime as dt
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import model  # noqa: E402
import truth_parse  # noqa: E402
from backtest import truth_records  # noqa: E402

DATA = HERE / 'data'


def refresh_truth():
    """Re-parse ground truth when a new library.bib (Zotero export) has been uploaded to feed/."""
    csvp, bibp = HERE.parent / 'library.csv', HERE.parent / 'library.bib'
    bib = csvp if csvp.exists() else bibp  # the CSV export has real 'Date Added' values, so it wins
    raw = DATA / 'truth_raw.json'
    if bib.exists() and _bib_changed(bib):
        old = json.loads(raw.read_text(encoding='utf-8')) if raw.exists() else []
        refs = [t for t in old if t['source'] != 'zotero']
        new = truth_parse.parse_csv(bib) if bib.suffix == '.csv' else truth_parse.parse_bib(bib)
        raw.write_text(json.dumps(new + refs, indent=1, ensure_ascii=False), encoding='utf-8')
    return core.resolve_truth()


def _bib_changed(bib):
    import hashlib
    h = hashlib.sha1(bib.read_bytes()).hexdigest()
    p = DATA / 'library.sha1'
    if p.exists() and p.read_text().strip() == h:
        return False
    p.write_text(h)
    return True


def embedder(cfg):
    rc = cfg.get('recommender') or {}
    names = [rc.get('model', 'specter2'), rc.get('fallback', 'scincl'), 'minilm']
    if __import__('os').environ.get('REC_ALLOW_TFIDF'):  # offline tests only
        names.append('tfidf')
    for name in names:
        try:
            e = model.Embedder(name)
            e.embed([{'key': '__probe__', 'title': 'probe', 'abstract': ''}], ['__probe__'])
            e.store.pop('__probe__', None)
            return e
        except Exception as ex:
            print('embedder %s unavailable: %s' % (name, ex), file=sys.stderr)
    raise RuntimeError('no embedding model could be loaded')


def to_rec(it):
    """Convert a feed item (v2 format) to a recommender record."""
    aid = it['key'][6:] if it['key'].startswith('arxiv:') else ''
    doi = it['key'][4:] if it['key'].startswith('doi:') else ''
    return {'key': it['key'], 'title': it['title'], 'abstract': it.get('summary') or '', 'authors': [a.strip() for a in (it.get('authors') or '').split(',') if a.strip()],
            'author_ids': [], 'date': (it.get('published') or '')[:10], 'doi': doi, 'arxiv': aid, 'oa': '', 'refs': [],
            'venue': it.get('source') or '', 'topic': '', 'link': it.get('link') or '', 'src': 'feed', '_item': it}


def run(cfg, state, cands, people, now, kwfn, watchfn):
    rc = cfg.get('recommender') or {}
    today = now.date()
    truth = refresh_truth()
    likes_pos, likes_neg = core.load_likes(HERE.parent / 'likes.json')
    T = [r for r in truth_records(truth, likes_pos) if r.get('title')]
    seen = {core.norm_title(v['title']) for v in state.values()}

    # extra candidates: complete recent arXiv listings and new papers that cite your reading
    extra = []
    start = (today - dt.timedelta(days=3)).isoformat()
    try:
        extra += core.arxiv_window(start, today.isoformat(), ['physics.ao-ph', 'physics.geo-ph'])
        extra += core.arxiv_window(start, today.isoformat(), ['cs.LG', 'stat.ML', 'cs.CV', 'physics.comp-ph', 'cs.AI'], core.CS_TERMS, src='arxiv-ml')
    except Exception as e:
        print('arXiv listing failed:', e, file=sys.stderr)
    try:
        ids = [r['oa'] for r in T if r.get('oa')]
        extra += core.oa_citing(ids, (today - dt.timedelta(days=10)).isoformat(), today.isoformat())
    except Exception as e:
        print('OpenAlex citing query failed:', e, file=sys.stderr)
    recs = core.merge([to_rec(c) for c in cands] + extra)
    # only new papers: drop anything already on the desk, already in your library or manuscripts, or published more than
    # 60 days ago (Crossref re-indexes old papers, which used to slip into the feed)
    tkeys = {core.norm_title(r['title']) for r in T}
    old = (today - dt.timedelta(days=60)).isoformat()
    recs = [r for r in recs if core.norm_title(r['title']) not in seen and core.norm_title(r['title']) not in tkeys
            and len(r['title']) > 10 and not core.is_junk(r['title']) and not (core.iso(r.get('date')) and core.iso(r['date']) < old)]
    if not recs:
        return []
    try:
        core.enrich(recs, cache_days=2)
    except Exception as e:
        print('OpenAlex enrichment failed:', e, file=sys.stderr)

    # training data: your positives against recent unlabelled papers (and anything marked Not for me)
    E = embedder(cfg)
    # negatives: a rolling sample of past candidates you did not save (positive-unlabelled learning);
    # on the first runs, today's candidates stand in
    npath = DATA / 'negatives.json'
    pool_neg = json.loads(npath.read_text(encoding='utf-8')) if npath.exists() else []
    if len(pool_neg) < 300:
        pool_neg = pool_neg + [{k: r.get(k) for k in ('key', 'title', 'abstract', 'refs', 'authors')} for r in recs]
    negs = [r for r in pool_neg if core.norm_title(r['title']) not in tkeys]
    random.Random(today.toordinal()).shuffle(negs)
    negs = negs[: int(rc.get('negatives', 1500))]
    for n in likes_neg:
        negs.append({'key': n['key'], 'title': n['title'], 'abstract': n['abstract'], 'refs': [], 'authors': []})
    allr = T + negs + recs
    V = E.embed(allr, [r['key'] for r in allr])
    E.save()
    Ep, En, Ec = V[:len(T)], V[len(T):len(T) + len(negs)], V[len(T) + len(negs):]
    prof = model.Profile(T)
    Edis = V[len(T) + len(negs) - len(likes_neg):len(T) + len(negs)] if likes_neg else None
    Xp = model.features(T, Ep, prof, Ep, None, None, None, exclude_self=True)
    Xn = model.features(negs, En, prof, Ep, None, None, None)
    rk = model.Ranker().fit(Xp, Xn, np.array([r['w'] for r in T]))
    kw = {}
    topics = {}
    for r in recs:
        it = {'title': r['title'], 'summary': r.get('abstract') or ''}
        kw[r['key']], topics[r['key']] = kwfn(it)
    watched = {r['key']: watchfn(', '.join(r.get('authors') or [])) for r in recs}
    Xc = model.features(recs, Ec, prof, Ep, Edis, kw, {k: bool(v) for k, v in watched.items()})
    Xfit = Xc.copy()
    Xfit[:, 6:8] = 0
    prob = rk.score(Xfit)

    # keep the best, then choose today's picks with MMR so the top is varied
    order = list(np.argsort(-prob))
    pctl = np.empty(len(prob))
    pctl[order] = 1 - np.arange(len(prob)) / max(len(prob) - 1, 1)  # shown as 0 to 100: rank among today's candidates
    keep_n = int(rc.get('admit_per_day', 40))
    keep = [i for i in order[:keep_n]] + [i for i in order[keep_n:] if watched[recs[i]['key']] or Xc[i, 3] > 0]
    picks = set(model.mmr(keep, prob, Ec, k=int(cfg.get('daily_picks', 10)), lam=float(rc.get('mmr_lambda', 0.75))))
    out = []
    for i in keep:
        r = recs[i]
        it = dict(r.get('_item') or {})
        t = topics[r['key']] or (['Cites your reading'] if r.get('src') == 'cites-your-reading' else ['Close to your work'])
        it.update(key=r['key'], title=r['title'], summary=r.get('abstract') or '', link=r.get('link') or it.get('link', ''),
                  authors=', '.join((r.get('authors') or [])[:8]), source=r.get('venue') or it.get('source') or 'arXiv',
                  published=r.get('date') or '', first_seen=now.isoformat(timespec='seconds'), score=int(round(100 * pctl[i])),
                  topics=t, watch=watched[r['key']], boosts=[], kind='paper', pick=i in picks, ranker='v3',
                  why={'title': model.explain(r, Xc[i], prof, Ec[i], Ep), 'src': 'signals'},
                  signals={'cites_reading': int(round(np.expm1(Xc[i, 3]))), 'similarity': round(float(Xc[i, 0]), 3)})
        it.pop('_item', None)
        out.append(it)
    rest = [recs[i] for i in order[keep_n:]]
    random.Random(today.toordinal() + 1).shuffle(rest)
    old = json.loads(npath.read_text(encoding='utf-8')) if npath.exists() else []
    old = (old + [{k: r.get(k) for k in ('key', 'title', 'abstract', 'refs', 'authors')} for r in rest[:300]])[-4000:]
    for r in old:
        r['abstract'] = (r.get('abstract') or '')[:1200]
    npath.write_text(json.dumps(old, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (DATA / 'model.json').write_text(json.dumps({'date': today.isoformat(), 'embedder': E.name, 'positives': len(T),
                                                  'negatives': len(negs), 'weights': rk.weights()}, indent=1), encoding='utf-8')
    return out
