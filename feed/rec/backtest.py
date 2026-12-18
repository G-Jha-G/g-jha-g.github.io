"""Time-split backtest of the feed ranking.

Question it answers: for papers that appeared after the cutoff and that you later saved or cited,
would the feed have put them in front of you on the day they appeared?

Training data is only what existed before the cutoff. Two profiles are tested:
  strict  Zotero items saved before the cutoff (no hindsight)
  full    every saved or cited paper published before the cutoff (uses your later citing choices; an upper bound)

Run (GitHub Actions "Evaluate feed ranking", or on a server):
  python feed/rec/backtest.py --cutoff 2026-04-01 --end 2026-12-10
Outputs feed/eval/backtest.md, backtest.json and positives.csv.
"""
import argparse
import csv
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import core  # noqa: E402
from core import WEIGHTS, merge, norm_title  # noqa: E402
import model  # noqa: E402

OUT = HERE.parent / 'eval'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_cfg():
    import yaml
    return yaml.safe_load((HERE.parent / 'config.yml').read_text(encoding='utf-8'))


def truth_records(truth, likes_pos):
    """Collapse ground-truth items into one record per paper with weight, first save date and sources."""
    recs = []
    for t in truth:
        r = t.get('rec')
        if r:
            rec = dict(r)
        else:
            rec = {'key': 'title:' + norm_title(t['title'])[:80], 'title': t['title'], 'abstract': t.get('abstract', ''),
                   'authors': [], 'author_ids': [], 'date': '', 'doi': t.get('doi', ''), 'arxiv': t.get('arxiv', ''),
                   'oa': '', 'refs': [], 'venue': '', 'topic': '', 'link': '', 'src': 'truth'}
        if not rec.get('abstract') and t.get('abstract'):
            rec['abstract'] = t['abstract']
        rec.update(src='truth', w=WEIGHTS.get(t['source'], 1.0), sources=[t['source']], saved=t.get('saved') or '', own=t.get('own', False))
        recs.append(rec)
    for s in likes_pos:
        recs.append({'key': s['key'], 'title': s['title'], 'abstract': s['abstract'], 'authors': [], 'author_ids': [], 'date': '',
                     'doi': '', 'arxiv': '', 'oa': '', 'refs': [], 'src': 'truth', 'w': 1.0, 'sources': ['star'], 'saved': s['saved'], 'own': False})
    merged = {}
    for r in recs:
        k = r['oa'] or r['key']
        if k in merged:
            m = merged[k]
            m['w'] = max(m['w'], r['w'])
            m['sources'] = sorted(set(m['sources']) | set(r['sources']))
            m['saved'] = min([x for x in (m['saved'], r['saved']) if x] or [''])
            m['own'] = m['own'] or r['own']
        else:
            merged[k] = r
    return list(merged.values())


def match_index(pool):
    idx = {}
    for i, r in enumerate(pool):
        for k in (r.get('doi'), r.get('arxiv'), r.get('oa'), norm_title(r['title'])[:90]):
            if k:
                idx.setdefault(k, i)
    return idx


def find(idx, r):
    for k in (r.get('doi'), r.get('arxiv'), r.get('oa'), norm_title(r['title'])[:90]):
        if k and k in idx:
            return idx[k]
    return None


# ---------- the current (v2) score, reproduced ----------
def v2_scores(pool, cfg, emb_minilm, v2_profile_vecs):
    import build_feed as bf
    topics = {n: bf.compile_words(w) for n, w in cfg['topics'].items()}
    boost = [(w, bf.compile_words([w])) for w in cfg.get('boost') or []]
    down = [bf.compile_words([w]) for w in cfg.get('downweight') or []]
    kw = np.zeros(len(pool))
    for i, r in enumerate(pool):
        it = {'title': r['title'], 'summary': r.get('abstract') or ''}
        s, _ = bf.keyword_score(it, topics, boost, down)
        kw[i] = s
    sims = emb_minilm @ v2_profile_vecs.T
    top = np.sort(sims, axis=1)[:, -min(3, sims.shape[1]):].mean(1)
    lo, hi = np.percentile(top, 50), np.percentile(top, 98)
    sim_n = np.clip((top - lo) / max(hi - lo, 1e-6), 0, 1)
    w = float((cfg.get('similarity') or {}).get('weight', 0.6))
    return 100 * (w * sim_n + (1 - w) * np.clip(kw / 15, 0, 1)), kw


# ---------- metrics ----------
def evaluate(name, scores, pool, pos_idx, day_of, E=None, use_mmr=False, k_day=10):
    scores = np.asarray(scores, float)
    days = {}
    for i, d in enumerate(day_of):
        days.setdefault(d, []).append(i)
    picked = set()
    div = []
    for d, ids in days.items():
        if use_mmr and E is not None:
            top = model.mmr(ids, scores, E, k=k_day)
        else:
            top = sorted(ids, key=lambda i: -scores[i])[:k_day]
        picked.update(top)
        if E is not None and len(top) > 2:
            S = E[top] @ E[top].T
            div.append(float((S.sum() - len(top)) / (len(top) * (len(top) - 1))))
    order = np.argsort(-scores)
    rank = np.empty(len(scores), int)
    rank[order] = np.arange(1, len(scores) + 1)
    per = []
    for p in pos_idx:
        ids = days[day_of[p]]
        drank = 1 + sum(1 for j in ids if scores[j] > scores[p])
        per.append({'hit10': p in picked, 'day_rank': drank, 'day_size': len(ids), 'rank': int(rank[p]),
                    'pct': 1 - (drank - 1) / max(len(ids), 1)})
    n_days = len(days)
    pos_set = set(pos_idx)
    top10 = set(order[:10].tolist())
    top50 = order[:50].tolist()
    dcg = sum(1 / np.log2(r + 2) for r, i in enumerate(top50) if i in pos_set)
    idcg = sum(1 / np.log2(r + 2) for r in range(min(50, len(pos_set))))
    # the same budget by ISO week (70 slots), which is robust to journals that date whole issues to one day
    weeks = {}
    for i, d in enumerate(day_of):
        y, w, _ = dt.date.fromisoformat(core.iso(d)).isocalendar()
        weeks.setdefault((y, w), []).append(i)
    wk_pick = set()
    for ids in weeks.values():
        wk_pick.update(sorted(ids, key=lambda i: -scores[i])[:70])
    for p, x in zip(pos_idx, per):
        x['hit70w'] = p in wk_pick
    hits = [x['hit10'] for x in per]
    return {'ranker': name, 'positives': len(per), 'hit10_daily': float(np.mean(hits)) if hits else 0.0,
            'precision10_daily': sum(hits) / (k_day * n_days) if n_days else 0.0,
            'hit70_weekly': float(np.mean([x['hit70w'] for x in per])) if per else 0.0,
            'precision10_window': len(top10 & pos_set) / 10, 'recall50_window': len(set(top50) & pos_set) / max(len(pos_set), 1),
            'ndcg50_window': dcg / idcg if idcg else 0.0,
            'median_day_percentile': float(np.median([x['pct'] for x in per])) if per else 0.0,
            'mrr': float(np.mean([1 / x['rank'] for x in per])) if per else 0.0,
            'top10_similarity': float(np.mean(div)) if div else None, 'days': n_days, 'per': per}


def bootstrap(per_a, per_b=None, key='hit10', n=2000, seed=7):
    rng = random.Random(seed)
    m = len(per_a)
    if not m:
        return (0, 0)
    vals = []
    for _ in range(n):
        s = [rng.randrange(m) for _ in range(m)]
        a = np.mean([float(per_a[i][key]) for i in s])
        vals.append(a - np.mean([float(per_b[i][key]) for i in s]) if per_b else a)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cutoff', default='2026-04-01')
    ap.add_argument('--end', default=(dt.date.today() - dt.timedelta(days=7)).isoformat())
    ap.add_argument('--neg-start', default=None, help='start of the pre-cutoff window used for negatives (default: 90 days before cutoff)')
    ap.add_argument('--models', default='specter2,scincl', help='embedders for the new ranker; minilm is always used for the current one')
    ap.add_argument('--offline-test', action='store_true', help='no OpenAlex, tfidf embeddings: plumbing test only')
    a = ap.parse_args()
    cfg = load_cfg()
    neg_start = a.neg_start or (dt.date.fromisoformat(a.cutoff) - dt.timedelta(days=90)).isoformat()
    pre_end = (dt.date.fromisoformat(a.cutoff) - dt.timedelta(days=1)).isoformat()
    OUT.mkdir(parents=True, exist_ok=True)

    # ground truth
    if a.offline_test and (HERE / 'data' / 'truth_test.json').exists():
        truth = json.loads((HERE / 'data' / 'truth_test.json').read_text())
    else:
        log('resolving ground truth in OpenAlex')
        truth = core.resolve_truth()
    likes_pos, likes_neg = core.load_likes(HERE.parent / 'likes.json')
    T = truth_records(truth, likes_pos)
    resolved = sum(1 for t in truth if t.get('rec'))
    log('ground truth: %d items, %d resolved, %d unique papers' % (len(truth), resolved, len(T)))
    test = [r for r in T if not r['own'] and a.cutoff <= core.iso(r.get('date')) <= a.end]
    profiles = {
        'strict': [r for r in T if 'zotero' in r['sources'] and r.get('saved') and r['saved'] < a.cutoff and (r.get('date') or '') < a.cutoff],
        'full': [r for r in T if (r.get('date') or '0') < a.cutoff],
    }
    log('test positives %d, strict profile %d, full profile %d' % (len(test), len(profiles['strict']), len(profiles['full'])))

    # candidate pools
    cache = 3650  # historical windows do not change
    cats_full = ['physics.ao-ph', 'physics.geo-ph']
    cats_ml = ['cs.LG', 'stat.ML', 'cs.CV', 'physics.comp-ph', 'cs.AI']
    log('arXiv full listings')
    ax_full = core.arxiv_window(a.cutoff, a.end, cats_full, cache_days=cache)
    log('arXiv ML listings filtered to Earth-science terms')
    ax_ml = core.arxiv_window(a.cutoff, a.end, cats_ml, core.CS_TERMS, cache_days=cache, src='arxiv-ml')
    v2_ax = []  # the current feed's own arXiv queries, restricted to the window
    for q in cfg.get('arxiv') or []:
        v2_ax += query_window(q['query'], a.cutoff, a.end)
    issns = [j['issn'] for j in cfg.get('journals') or []]
    journals, citing = [], []
    if not a.offline_test:
        if not core.OA_KEY:
            log('WARNING: no OPENALEX_API_KEY set; OpenAlex will refuse most requests')
        log('OpenAlex journals')
        try:
            journals = core.oa_journals(issns, a.cutoff, a.end, cache_days=cache)
        except Exception as e:
            log('OpenAlex journals failed, continuing without them: %s' % e)
        log('OpenAlex works citing your pre-cutoff reading')
        try:
            citing = core.oa_citing([r['oa'] for r in profiles['strict']], a.cutoff, a.end, cache_days=cache)
        except Exception as e:
            log('OpenAlex citing query failed, continuing without it: %s' % e)
    pool = merge(ax_full + ax_ml + journals + citing + v2_ax)
    pool = [r for r in pool if a.cutoff <= core.iso(r.get('date')) <= a.end and len(r['title']) > 10 and not core.is_junk(r['title'])]
    if not a.offline_test:
        log('adding references to %d papers' % len(pool))
        try:
            core.enrich(pool, cache_days=cache)
        except Exception as e:
            log('reference lookup failed, citation features will be empty: %s' % e)
    log('pool: %d papers over %s to %s' % (len(pool), a.cutoff, a.end))

    # negatives from before the cutoff
    neg_pool = core.arxiv_window(neg_start, pre_end, cats_full, cache_days=cache)
    if not a.offline_test:
        try:
            neg_pool += core.oa_journals(issns, neg_start, pre_end, cache_days=cache)
        except Exception as e:
            log('OpenAlex negatives failed, using arXiv only: %s' % e)
    neg_pool = merge(neg_pool)
    tkeys = {norm_title(r['title'])[:90] for r in T}
    neg_pool = [r for r in neg_pool if norm_title(r['title'])[:90] not in tkeys]
    random.Random(1).shuffle(neg_pool)
    neg_pool = neg_pool[:3000]
    if not a.offline_test:
        try:
            core.enrich(neg_pool, cache_days=cache)
        except Exception as e:
            log('reference lookup failed, citation features will be empty: %s' % e)

    # where the test positives are
    idx = match_index(pool)
    v2_keys = {norm_title(r['title'])[:90] for r in v2_ax + journals}
    pos_idx, rows = [], []
    for r in test:
        i = find(idx, r)
        rows.append({'title': r['title'], 'date': r.get('date'), 'sources': '+'.join(r['sources']), 'in_new_pool': i is not None,
                     'in_current_pool': norm_title(r['title'])[:90] in v2_keys or (i is not None and norm_title(pool[i]['title'])[:90] in v2_keys)})
        if i is not None:
            pos_idx.append(i)
            rows[-1]['pool_index'] = i
    day_of = [core.iso(r['date']) for r in pool]
    res = {'cutoff': a.cutoff, 'end': a.end, 'pool': len(pool), 'days': len(set(day_of)), 'test_positives': len(test),
           'found_in_new_pool': len(pos_idx), 'found_in_current_pool': sum(1 for x in rows if x['in_current_pool']),
           'profiles': {k: len(v) for k, v in profiles.items()}, 'truth_items': len(truth), 'truth_resolved': resolved, 'rankers': []}

    # current ranker (v2): MiniLM similarity to the configured profile plus keywords, on the same pool
    names = ['minilm'] + [m for m in a.models.split(',') if m and m != 'minilm']
    if a.offline_test:
        names = ['tfidf']
    embs = {}
    every = pool + neg_pool + [r for r in T]
    keys = [r['key'] + '|' + str(i) if a.offline_test else r['key'] for i, r in enumerate(every)]
    for nm in list(names):
        log('embedding %d texts with %s' % (len(every), nm))
        try:
            E = model.Embedder(nm)
            V = E.embed(every, keys)
            E.save()
        except Exception as e:  # a model that fails to load is reported and skipped, not fatal
            log('skipping %s: %s' % (nm, e))
            res.setdefault('skipped_models', []).append('%s: %s' % (nm, str(e)[:200]))
            names.remove(nm)
            continue
        embs[nm] = (V[:len(pool)], V[len(pool):len(pool) + len(neg_pool)], V[len(pool) + len(neg_pool):])
    Tidx = {id(r): j for j, r in enumerate(T)}

    mini = embs[names[0]]
    v2_texts = [{'key': 'interest%d' % i, 'title': x['name'], 'abstract': x['text']} for i, x in enumerate(cfg.get('interests') or [])]
    own = [r for r in T if r['own']]
    Ev2 = model.Embedder(names[0]).embed(v2_texts + own, [x['key'] for x in v2_texts + own]) if not a.offline_test else \
        model.Embedder('tfidf').embed(pool + v2_texts + own)[len(pool):]
    s_v2, kw = v2_scores(pool, cfg, mini[0] if not a.offline_test else model.Embedder('tfidf').embed(pool + v2_texts + own)[:len(pool)], Ev2)
    res['rankers'].append(evaluate('current feed (keywords + MiniLM), same pool', s_v2, pool, pos_idx, day_of, mini[0]))
    in_v2 = np.array([norm_title(r['title'])[:90] in v2_keys for r in pool])
    s_v2_own = np.where(in_v2, s_v2, -1e9)
    res['rankers'].append(evaluate('current feed as it runs (its own sources)', s_v2_own, pool, pos_idx, day_of, mini[0]))

    people = cfg.get('watch_people') or []
    watched = {r['key']: any(p['name'].lower() in ' '.join(r.get('authors') or []).lower() for p in people) for r in pool}
    kwd = {r['key']: kw[i] for i, r in enumerate(pool)}
    weights_report = {}
    best, best_scores = None, None
    for nm in names[1:] if not a.offline_test else names:
        Epool, Eneg, Etruth = embs[nm]
        for pname, prof_recs in profiles.items():
            if not prof_recs:
                continue
            prof = model.Profile(prof_recs, [{'title': x['title']} for x in likes_neg])
            Ep = np.vstack([Etruth[Tidx[id(r)]] for r in prof_recs])
            Xc = model.features(pool, Epool, prof, Ep, None, kwd, watched)
            res['rankers'].append(evaluate('%s similarity only (%s profile)' % (nm, pname), Xc[:, 1], pool, pos_idx, day_of, Epool))
            Xp = model.features(prof_recs, Ep, prof, Ep, None, None, None, exclude_self=True)
            Xn = model.features(neg_pool, Eneg, prof, Ep, None, None, None)
            Xc_fit = Xc.copy()
            Xc_fit[:, 6:8] = 0  # keywords and watched authors are not known for training items; keep the model on shared features
            rk = model.Ranker().fit(Xp, Xn, np.array([r['w'] for r in prof_recs]))
            s = rk.score(Xc_fit)
            weights_report['%s/%s' % (nm, pname)] = rk.weights()
            r1 = evaluate('%s + citations + classifier (%s profile)' % (nm, pname), s, pool, pos_idx, day_of, Epool)
            r2 = evaluate('%s + citations + classifier + MMR (%s profile)' % (nm, pname), s, pool, pos_idx, day_of, Epool, use_mmr=True)
            res['rankers'] += [r1, r2]
            if pname == 'strict' and (best is None or r2['hit10_daily'] > best['hit10_daily']):
                best = r2
                best_scores = s
    res['classifier_weights'] = weights_report
    cur = res['rankers'][1]
    for r in res['rankers']:
        r['hit10_ci'] = bootstrap(r['per'])
        r['diff_vs_current_ci'] = bootstrap(r['per'], cur['per']) if r is not cur else None
    res['best'] = best['ranker'] if best else None
    for i, row in enumerate(rows):
        if 'pool_index' in row:
            for r in res['rankers']:
                p = next((x for j, x in zip(pos_idx, r['per']) if j == row['pool_index']), None)
                if p:
                    row[r['ranker'][:40]] = '%d/%d' % (p['day_rank'], p['day_size'])
    write_report(res, rows)
    write_rater_sheet(pool, res, s_v2, best_scores, day_of)
    log('done')


def query_window(q, start, end):
    """The current feed's arXiv query, restricted to a date window."""
    import feedparser
    import urllib.parse
    out = []
    for a, b in core.month_chunks(start, end):
        qq = '(%s) AND submittedDate:[%s0000 TO %s2359]' % (q, a.replace('-', ''), b.replace('-', ''))
        url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'search_query': qq, 'start': 0, 'max_results': 1000})
        for e in feedparser.parse(core.http(url, cache_days=3650)).entries:
            aid = e.get('id', '').rsplit('/abs/', 1)[-1].split('v')[0]
            out.append({'key': 'arxiv:' + aid, 'title': core.clean(e.get('title')), 'abstract': core.clean(e.get('summary')),
                        'authors': [x.get('name', '') for x in e.get('authors', [])][:15], 'author_ids': [],
                        'date': e.get('published', '')[:10], 'doi': '', 'arxiv': aid, 'oa': '', 'refs': [], 'venue': 'arXiv',
                        'topic': '', 'link': 'https://arxiv.org/abs/' + aid, 'src': 'arxiv-current'})
        time.sleep(3)
    return out


def write_rater_sheet(pool, res, s_cur, s_new, day_of, n=25, seed=11):
    """A blind sheet for a second rater: papers from the daily top 10 of the current and the best new ranker, shuffled,
    with no ranker shown. The answer key is kept separately; rater_score.py compares them once the sheet is filled in."""
    if s_new is None:
        return
    rng = random.Random(seed)
    days = {}
    for i, d in enumerate(day_of):
        days.setdefault(d, []).append(i)
    top = lambda s: [j for ids in days.values() for j in sorted(ids, key=lambda i: -s[i])[:10]]
    a, b = top(s_cur), top(s_new)
    pick_a = rng.sample(a, min(n, len(a)))
    pick_b = rng.sample([j for j in b if j not in pick_a], min(n, len(b)))
    items = [(j, 'current') for j in pick_a] + [(j, 'new') for j in pick_b]
    rng.shuffle(items)
    with open(OUT / 'rater_sheet.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'title', 'link', 'relevant (2 = would read, 1 = maybe, 0 = no)'])
        for k, (j, _) in enumerate(items):
            w.writerow([k + 1, pool[j]['title'], pool[j].get('link', ''), ''])
    (OUT / 'rater_key.json').write_text(json.dumps({str(k + 1): src for k, (_, src) in enumerate(items)}), encoding='utf-8')


def write_report(res, rows):
    (OUT / 'backtest.json').write_text(json.dumps({k: v for k, v in res.items()}, default=lambda o: None, indent=1), encoding='utf-8')
    with open(OUT / 'positives.csv', 'w', newline='', encoding='utf-8') as f:
        cols = sorted({k for r in rows for k in r if k != 'pool_index'}, key=lambda k: (k not in ('title', 'date', 'sources'), k))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in cols})
    L = ['# Feed ranking backtest', '',
         'Window: %s to %s (%d days, %d candidate papers). Training data: only what existed before %s.' % (res['cutoff'], res['end'], res['days'], res['pool'], res['cutoff']),
         '', 'Ground truth: %d items from Zotero, manuscripts and stars; %d matched in OpenAlex. Test papers (published in the window, later saved or cited, not your own): **%d**.'
         % (res['truth_items'], res['truth_resolved'], res['test_positives']),
         '', 'Retrieval: the new sources contain **%d** of them; the current feed\'s sources contain **%d**.' % (res['found_in_new_pool'], res['found_in_current_pool']),
         '', '| Ranker | Hit@10 per day (95% CI) | Hit@70 per week | Precision@10 per day | Recall@50 window | nDCG@50 | Median day percentile | Top-10 similarity |',
         '|---|---|---|---|---|---|---|---|']
    for r in res['rankers']:
        L.append('| %s | %.2f (%.2f to %.2f) | %.2f | %.4f | %.2f | %.3f | %.2f | %s |' % (
            r['ranker'], r['hit10_daily'], r['hit10_ci'][0], r['hit10_ci'][1], r['hit70_weekly'], r['precision10_daily'], r['recall50_window'],
            r['ndcg50_window'], r['median_day_percentile'], '%.2f' % r['top10_similarity'] if r['top10_similarity'] is not None else ''))
    L += ['', 'Hit@10 per day: share of test papers that would have been in the top 10 on the day they appeared. '
          'Precision@10 per day: test papers among all daily top-10 slots; it is a lower bound, because papers you never saved are not necessarily irrelevant. '
          'Top-10 similarity: mean pairwise similarity inside a daily top 10; lower means more varied.',
          '', 'Best strict-profile ranker: **%s**.' % res.get('best'), '', '## Classifier weights (standardised features)', '']
    for k, v in (res.get('classifier_weights') or {}).items():
        L.append('- %s: %s' % (k, ', '.join('%s %+.2f' % (f, x) for f, x in v.items())))
    (OUT / 'backtest.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
