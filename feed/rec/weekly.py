"""A weekly summary of what moved in your field, built from the feed's own papers.

Themes: the week's best-ranked papers grouped by embedding similarity, each named by its most distinctive terms.
Rising: terms whose share among this week's papers grew most against the previous three weeks.
Written to feed/weekly/<year>-W<week>.md and returned for the reading desk. Extractive only: no generated prose.
"""
import datetime as dt
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'weekly'
STOP = set('''a an the of for and in on to with from by using via based we our this that these is are be as at or its their into
than new model models method methods data approach study results show using paper propose proposed framework learning deep
neural network networks can also which over under between across two one more high low large small using within while both'''.split())


def terms(text):
    w = [x for x in re.findall(r'[a-z][a-z0-9\-]+', text.lower()) if x not in STOP and len(x) > 2]
    return w + [a + ' ' + b for a, b in zip(w, w[1:])]


def summary(state, embed_fn, now):
    today = now.date()
    wk_start = (today - dt.timedelta(days=7)).isoformat()
    prev_start = (today - dt.timedelta(days=28)).isoformat()
    papers = [v for v in state.values() if v.get('kind', 'paper') == 'paper']
    week = sorted([v for v in papers if v['first_seen'][:10] >= wk_start], key=lambda v: -v.get('score', 0))[:60]
    prev = [v for v in papers if prev_start <= v['first_seen'][:10] < wk_start]
    if len(week) < 6:
        return None
    E = embed_fn(week)
    k = int(min(5, max(2, len(week) // 10)))
    from sklearn.cluster import KMeans
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(E)
    docs = [terms(v['title'] + ' ' + (v.get('summary') or '')[:600]) for v in week]
    df_all = {}
    for d in docs:
        for t in set(d):
            df_all[t] = df_all.get(t, 0) + 1
    themes = []
    for c in range(k):
        mem = [i for i in range(len(week)) if lab[i] == c]
        tf = {}
        for i in mem:
            for t in set(docs[i]):
                tf[t] = tf.get(t, 0) + 1
        sc = {t: n / len(mem) * np.log(1 + len(week) / df_all[t]) for t, n in tf.items() if n >= 2}
        name = [t for t, _ in sorted(sc.items(), key=lambda x: -x[1])]
        picked = []
        for t in name:
            if not any(t in p or p in t for p in picked):
                picked.append(t)
            if len(picked) == 3:
                break
        top = sorted(mem, key=lambda i: -week[i].get('score', 0))[:3]
        themes.append({'name': ', '.join(picked) or 'mixed', 'count': len(mem),
                       'papers': [{'title': week[i]['title'], 'link': week[i].get('link'), 'source': week[i].get('source')} for i in top]})
    themes.sort(key=lambda t: -t['count'])
    share = lambda group: {t: n / max(len(group), 1) for t, n in _df(group).items()}
    now_s, prev_s = share(week), share(prev)
    rising = sorted([(t, now_s[t] - prev_s.get(t, 0)) for t in now_s if _df(week)[t] >= 3 and len(t) > 3], key=lambda x: -x[1])[:6]
    watched = [{'title': v['title'], 'link': v.get('link'), 'who': ', '.join(v.get('watch') or [])} for v in week if v.get('watch')]
    cites = [{'title': v['title'], 'link': v.get('link')} for v in state.values() if v.get('kind') == 'cite' and v['first_seen'][:10] >= wk_start]
    iso = today.isocalendar()
    res = {'week': '%d-W%02d' % (iso[0], iso[1]), 'papers': len(week), 'themes': themes,
           'rising': [{'term': t, 'change': round(100 * d)} for t, d in rising if d > 0], 'watched': watched[:6], 'cites': cites[:6]}
    write_md(res)
    return res


def _df(group):
    out = {}
    for v in group:
        for t in set(terms(v['title'] + ' ' + (v.get('summary') or '')[:600])):
            out[t] = out.get(t, 0) + 1
    return out


def write_md(s):
    OUT.mkdir(parents=True, exist_ok=True)
    L = ['# Week %s in your field' % s['week'], '', '%d top papers this week.' % s['papers'], '', '## Themes', '']
    for t in s['themes']:
        L.append('### %s (%d papers)' % (t['name'], t['count']))
        L += ['- [%s](%s), %s' % (p['title'], p['link'], p['source']) for p in t['papers']]
        L.append('')
    if s['rising']:
        L += ['## Rising terms (share of papers, change against the previous three weeks)', '']
        L += ['- %s: +%d points' % (r['term'], r['change']) for r in s['rising']]
        L.append('')
    if s['watched']:
        L += ['## From people you watch', ''] + ['- [%s](%s) (%s)' % (w['title'], w['link'], w['who']) for w in s['watched']] + ['']
    if s['cites']:
        L += ['## New citations of your work', ''] + ['- [%s](%s)' % (c['title'], c['link']) for c in s['cites']] + ['']
    (OUT / (s['week'] + '.md')).write_text('\n'.join(L), encoding='utf-8')
