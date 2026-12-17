"""Live quality of the feed, measured from what you do after the fact.

history.json keeps, for every day, the papers the feed picked and every paper it showed.
When your Zotero export (library.bib) or likes.json is updated, each newly saved or starred paper is checked:
was it picked before you saved it (a hit), shown but not picked, or never seen (a retrieval miss)?
"""
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


def h(title):
    import re
    return hashlib.sha1(re.sub(r'[^a-z0-9]+', ' ', (title or '').lower()).strip().encode()).hexdigest()[:10]


def update_history(state):
    p = DATA / 'history.json'
    hist = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    days = {}
    for v in state.values():
        if v.get('kind', 'paper') != 'paper':
            continue
        d = days.setdefault(v['first_seen'][:10], {'picks': [], 'seen': [], 'ranker': v.get('ranker', 'v2')})
        d['seen'].append(h(v['title']))
        if v.get('pick'):
            d['picks'].append(h(v['title']))
    for d, x in days.items():
        hist[d] = {'picks': sorted(set(x['picks'])), 'seen': sorted(set(x['seen'])), 'ranker': x['ranker']}
    p.write_text(json.dumps(dict(sorted(hist.items())), separators=(',', ':')), encoding='utf-8')
    return hist


def quality(hist, truth, likes_pos):
    """Weekly realised precision of the picks and how many of your new saves the feed had shown first."""
    saves = []
    for t in truth:
        if t.get('saved'):
            saves.append((t['saved'], h((t.get('rec') or {}).get('title') or t['title']), t['source']))
    for s in likes_pos:
        if s.get('saved'):
            saves.append((s['saved'], h(s['title']), 'star'))
    first = min(hist) if hist else None
    weeks = {}
    for d, x in hist.items():
        wk = dt.date.fromisoformat(d).isocalendar()
        w = weeks.setdefault('%d-W%02d' % (wk[0], wk[1]), {'picks': 0, 'hits': 0, 'ranker': x.get('ranker', 'v2')})
        w['picks'] += len(x['picks'])
        later = {s[1] for s in saves if s[0] >= d}
        w['hits'] += sum(1 for p in x['picks'] if p in later)
    coverage = {'new_saves': 0, 'picked_first': 0, 'shown_first': 0}
    if first:
        for saved, hh, src in saves:
            if saved < first:
                continue
            coverage['new_saves'] += 1
            before = [x for d, x in hist.items() if d <= saved]
            if any(hh in x['picks'] for x in before):
                coverage['picked_first'] += 1
            elif any(hh in x['seen'] for x in before):
                coverage['shown_first'] += 1
    bt = None
    p = HERE.parent / 'eval' / 'backtest.json'
    if p.exists():
        b = json.loads(p.read_text(encoding='utf-8'))
        rows = [{'ranker': r['ranker'], 'hit10': r['hit10_daily'], 'ci': r.get('hit10_ci'), 'recall50': r['recall50_window'],
                 'ndcg50': r['ndcg50_window'], 'p10': r['precision10_daily']} for r in b.get('rankers', [])]
        bt = {'cutoff': b['cutoff'], 'end': b['end'], 'positives': b['test_positives'], 'found_new': b['found_in_new_pool'],
              'found_current': b['found_in_current_pool'], 'pool': b['pool'], 'rows': rows, 'best': b.get('best')}
    return {'weeks': [dict(week=k, **v) for k, v in sorted(weeks.items())][-26:], 'coverage': coverage, 'since': first, 'backtest': bt}
