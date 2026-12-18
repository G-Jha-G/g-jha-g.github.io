"""Shared plumbing for the recommender: HTTP with caching, arXiv and OpenAlex sources,
record normalisation, version merging and ground-truth resolution.

Every record is a dict with: key, title, abstract, authors (names), author_ids (OpenAlex),
date (first public appearance, YYYY-MM-DD), doi, arxiv, oa (OpenAlex id), refs (OpenAlex ids),
venue, topic, link, src (where it was found).

OpenAlex needs a free API key for any real volume (since February 2026; without one the daily
budget is tiny and cursor paging is refused with HTTP 401). Put the key in a GitHub Actions secret
named OPENALEX_API_KEY; the workflows pass it in as an environment variable. It is never written to
the cache or the logs.
"""
import gzip
import hashlib
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get('REC_CACHE', HERE / 'cache'))
CACHE.mkdir(parents=True, exist_ok=True)
CONTACT = os.environ.get('OPENALEX_MAILTO', '')
OA_KEY = os.environ.get('OPENALEX_API_KEY', '').strip()
UA = 'research-feed-recommender/3.0'
OA = 'https://api.openalex.org/works'


# ---------- http ----------
def http(url, retries=int(os.environ.get('REC_HTTP_RETRIES', 4)), cache_days=None):
    """GET with retries. With cache_days, responses are kept on disk (historical windows never change)."""
    cp = CACHE / 'http' / (hashlib.sha1(url.encode()).hexdigest() + '.gz')
    if cache_days is not None and cp.exists() and (time.time() - cp.stat().st_mtime) < cache_days * 86400:
        return gzip.decompress(cp.read_bytes())
    fetch = url
    if OA_KEY and url.startswith('https://api.openalex.org'):
        fetch += ('&' if '?' in url else '?') + 'api_key=' + urllib.parse.quote(OA_KEY)
    last = None
    for a in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(fetch, headers={'User-Agent': UA}), timeout=60) as r:
                body = r.read()
            if cache_days is not None:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_bytes(gzip.compress(body))
            return body
        except Exception as e:  # network errors are retried, then raised
            last = e
            if getattr(e, 'code', None) in (400, 401, 403, 404):
                break  # retrying cannot fix these
            time.sleep(min(60, 4 * (a + 1) * (3 if '429' in str(e) else 1)))
    raise last


def clean(t):
    t = re.sub(r'<[^>]+>', ' ', t or '')
    return re.sub(r'\s+', ' ', html.unescape(t)).strip()


JUNK = re.compile(r'^(issue information|cover image|front matter|back matter|table of contents|editorial board|erratum|corrigendum|correction to|retraction|in this issue|masthead)', re.I)


def is_junk(title):
    return bool(JUNK.match((title or '').strip()))


def iso(d):
    """'2026-3-5', '2026-03' or '2026' as a sortable 'YYYY-MM-DD' ('' if unknown)."""
    m = re.match(r'(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?', str(d or ''))
    if not m:
        return ''
    return '%s-%02d-%02d' % (m.group(1), int(m.group(2) or 1), int(m.group(3) or 1))


def norm_title(t):
    return re.sub(r'[^a-z0-9]+', ' ', (t or '').lower()).strip()


# ---------- arXiv ----------
CS_TERMS = ['climate', 'weather', 'precipitation', 'rainfall', 'atmospheric', 'atmosphere', '"earth system"', 'hydrolog*',
            'downscal*', 'monsoon', 'reanalysis', 'ERA5', 'CMIP6', 'meteorolog*', 'ocean', 'geophysical', '"extreme events"']


def month_chunks(start, end):
    import datetime as dt
    a, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while a <= e:
        nxt = (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield a.isoformat(), min(e, nxt - dt.timedelta(days=1)).isoformat()
        a = nxt


def arxiv_window(start, end, cats, filter_terms=None, cache_days=None, src='arxiv'):
    """Every arXiv submission in the categories between start and end (YYYY-MM-DD), month by month."""
    import feedparser
    out = []
    q0 = '(' + ' OR '.join('cat:' + c for c in cats) + ')'
    if filter_terms:
        q0 += ' AND (' + ' OR '.join('abs:' + t for t in filter_terms) + ')'
    for a, b in month_chunks(start, end):
        q = q0 + ' AND submittedDate:[%s0000 TO %s2359]' % (a.replace('-', ''), b.replace('-', ''))
        got = 0
        while got < 6000:
            url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
                {'search_query': q, 'sortBy': 'submittedDate', 'sortOrder': 'ascending', 'start': got, 'max_results': 500})
            entries = feedparser.parse(http(url, cache_days=cache_days)).entries
            time.sleep(3)  # arXiv asks for a pause between calls
            for e in entries:
                aid = re.sub(r'v\d+$', '', e.get('id', '').rsplit('/abs/', 1)[-1])
                out.append({'key': 'arxiv:' + aid, 'title': clean(e.get('title')), 'abstract': clean(e.get('summary')),
                            'authors': [x.get('name', '') for x in e.get('authors', [])][:15], 'author_ids': [],
                            'date': e.get('published', '')[:10], 'doi': (e.get('arxiv_doi') or '').lower(), 'arxiv': aid,
                            'oa': '', 'refs': [], 'venue': 'arXiv',
                            'topic': (e.get('arxiv_primary_category') or {}).get('term', ''),
                            'link': 'https://arxiv.org/abs/' + aid, 'src': src})
            got += len(entries)
            if len(entries) < 500:
                break
    return out


# ---------- OpenAlex ----------
SELECT = ('id,doi,display_name,publication_date,authorships,primary_location,referenced_works,'
          'abstract_inverted_index,primary_topic,cited_by_count,type')


def oa_record(w, src='openalex'):
    inv = w.get('abstract_inverted_index') or {}
    words = sorted((p, k) for k, ps in inv.items() for p in ps)
    doi = (w.get('doi') or '').replace('https://doi.org/', '').lower()
    m = re.search(r'arxiv\.(\d{4}\.\d{4,5})', doi)
    arx = m.group(1) if m else ''
    loc = w.get('primary_location') or {}
    oa_id = (w.get('id') or '').rsplit('/', 1)[-1]
    auth = w.get('authorships') or []
    pt = w.get('primary_topic') or {}
    return {'key': ('arxiv:' + arx) if arx else ('doi:' + doi) if doi else 'oa:' + oa_id,
            'title': clean(w.get('display_name')), 'abstract': ' '.join(k for _, k in words)[:3000],
            'authors': [(a.get('author') or {}).get('display_name', '') for a in auth][:15],
            'author_ids': [((a.get('author') or {}).get('id') or '').rsplit('/', 1)[-1] for a in auth][:15],
            'date': w.get('publication_date') or '', 'doi': doi, 'arxiv': arx, 'oa': oa_id,
            'refs': [r.rsplit('/', 1)[-1] for r in (w.get('referenced_works') or [])],
            'venue': ((loc.get('source') or {}).get('display_name')) or '',
            'topic': pt.get('display_name') or '', 'subfield': ((pt.get('subfield') or {}).get('display_name')) or '',
            'link': ('https://arxiv.org/abs/' + arx) if arx else ('https://doi.org/' + doi) if doi else (w.get('id') or ''),
            'cited_by': w.get('cited_by_count') or 0, 'src': src}


def oa_list(filt, search=None, max_n=20000, cache_days=None, src='openalex'):
    out, cursor = [], '*'
    while cursor and len(out) < max_n:
        p = {'filter': filt, 'per-page': 200, 'cursor': cursor, 'select': SELECT}
        if CONTACT:
            p['mailto'] = CONTACT
        if search:
            p['search'] = search
        data = json.loads(http(OA + '?' + urllib.parse.urlencode(p), cache_days=cache_days))
        res = data.get('results') or []
        out += [oa_record(w, src) for w in res]
        cursor = (data.get('meta') or {}).get('next_cursor')
        if not res:
            break
        time.sleep(0.12)
    return out


def oa_journals(issns, start, end, cache_days=None):
    out = []
    for i in range(0, len(issns), 20):
        out += oa_list('primary_location.source.issn:%s,from_publication_date:%s,to_publication_date:%s,type:article'
                       % ('|'.join(issns[i:i + 20]), start, end), cache_days=cache_days, src='journal')
    return out


def oa_citing(oa_ids, start, end, cache_days=None):
    """Works published in the window that cite any of the given works: the citation graph as a source."""
    ids, out = [i for i in oa_ids if i], []
    for i in range(0, len(ids), 50):
        out += oa_list('cites:%s,from_publication_date:%s,to_publication_date:%s' % ('|'.join(ids[i:i + 50]), start, end),
                       cache_days=cache_days, src='cites-your-reading')
    return out


def oa_by_doi(dois, cache_days=None):
    dois, out = sorted({d for d in dois if d}), []
    for i in range(0, len(dois), 50):
        try:
            out += oa_list('doi:' + '|'.join('https://doi.org/' + d for d in dois[i:i + 50]), cache_days=cache_days)
        except Exception as e:
            print('OpenAlex DOI batch failed:', e)
    return out


def oa_by_title(title, year=None, cache_days=3650):
    """Best OpenAlex match for a title (fuzzy score at least 90), or None."""
    from rapidfuzz import fuzz
    t = re.sub(r'[^\w\s\-]', ' ', title)[:250]
    filt = 'title.search:' + t
    if year and str(year)[:4].isdigit():
        filt += ',publication_year:%d-%d' % (int(str(year)[:4]) - 1, int(str(year)[:4]) + 1)
    try:
        cands = oa_list(filt, max_n=10, cache_days=cache_days)[:10]
    except Exception:
        return None
    best, bs = None, 0
    for c in cands:
        s = fuzz.token_set_ratio(norm_title(title), norm_title(c['title']))
        if s > bs:
            best, bs = c, s
    return best if bs >= 90 else None


# ---------- merging preprint and journal versions ----------
def merge(records):
    """One record per paper: same DOI, arXiv id or OpenAlex id, or a near-identical title with the same first-author surname.
    The merged record keeps the earliest date (first appearance), journal metadata where known, and the union of references."""
    from rapidfuzz import fuzz
    out, by_id, by_title = [], {}, {}

    def surname(r):
        a = (r.get('authors') or [''])[0]
        return a.split()[-1].lower() if a.strip() else ''

    for r in sorted(records, key=lambda x: x.get('date') or '9999'):
        ids = [x for x in ('doi:' + r['doi'] if r.get('doi') else '', 'arxiv:' + r['arxiv'] if r.get('arxiv') else '',
                           'oa:' + r['oa'] if r.get('oa') else '') if x]
        hit = next((by_id[i] for i in ids if i in by_id), None)
        nt = norm_title(r['title'])
        if hit is None and len(nt) > 25:
            for t2, idx in by_title.get(nt[:12], []):
                if fuzz.ratio(nt, t2) >= 93 and surname(out[idx]) == surname(r):
                    hit = idx
                    break
        if hit is None:
            out.append(dict(r, versions=[r.get('src', '')]))
            hit = len(out) - 1
            by_title.setdefault(nt[:12], []).append((nt, hit))
        else:
            m = out[hit]
            for f in ('doi', 'arxiv', 'oa', 'topic', 'subfield'):
                if r.get(f) and not m.get(f):
                    m[f] = r[f]
            if r.get('venue') and (not m.get('venue') or m.get('venue') == 'arXiv'):
                m['venue'], m['link'] = r['venue'], r.get('link') or m.get('link')
            if len(r.get('abstract') or '') > len(m.get('abstract') or ''):
                m['abstract'] = r['abstract']
            m['refs'] = sorted(set(m.get('refs') or []) | set(r.get('refs') or []))
            m['author_ids'] = m.get('author_ids') or r.get('author_ids') or []
            m['versions'] = m.get('versions', []) + [r.get('src', '')]
        for i in ids:
            by_id[i] = hit
    return out


def enrich(records, cache_days=30):
    """Add OpenAlex references, author ids and topics to records that lack them (arXiv items and Crossref items)."""
    need = [r for r in records if not r.get('oa')]
    dois = [r['doi'] for r in need if r.get('doi')] + ['10.48550/arxiv.' + r['arxiv'] for r in need if r.get('arxiv') and not r.get('doi')]
    got = {}
    for w in oa_by_doi(dois, cache_days=cache_days):
        got[w['doi']] = w
    for r in need:
        w = got.get(r.get('doi') or '') or got.get('10.48550/arxiv.' + (r.get('arxiv') or ''))
        if w:
            for f in ('oa', 'refs', 'author_ids', 'topic', 'subfield'):
                if w.get(f) and not r.get(f):
                    r[f] = w[f]
    return records


# ---------- ground truth ----------
WEIGHTS = {'zotero': 1.0, 'ms_precipitation': 1.0, 'ms_temperature': 1.0, 'proposal_networks': 1.0,
           'star': 1.0, 'read_perkins2026': 0.5}


def resolve_truth(raw_path=HERE / 'data' / 'truth_raw.json', out_path=HERE / 'data' / 'truth.json'):
    """Attach an OpenAlex record to every ground-truth item. Resolved items are kept, so later runs only resolve new ones."""
    raw = json.loads(Path(raw_path).read_text(encoding='utf-8'))
    done = {}
    if Path(out_path).exists():
        for t in json.loads(Path(out_path).read_text(encoding='utf-8')):
            done[(t['source'], norm_title(t['title']))] = t
    todo = [t for t in raw if (t['source'], norm_title(t['title'])) not in done]
    by_doi = {r['doi']: r for r in oa_by_doi([t['doi'] for t in todo if t['doi']], cache_days=3650)}
    out = []
    for t in raw:
        k = (t['source'], norm_title(t['title']))
        if k in done:
            out.append(done[k])
            continue
        rec = by_doi.get(t['doi']) if t['doi'] else None
        if rec is None and len(t['title']) > 15:
            rec = oa_by_title(t['title'], t.get('year'))
        own = 'Jha, S' in (t.get('authors', '') + t.get('raw', '')) or 'Jha, Shailesh' in t.get('authors', '') or \
              bool(rec and any('Shailesh' in a for a in rec.get('authors', [])))
        out.append(dict(t, rec=rec, own=own))
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    return out


def load_likes(path):
    """Stars and 'Not for me' labels exported from the reading desk (likes.json)."""
    p = Path(path)
    if not p.exists():
        return [], []
    d = json.loads(p.read_text(encoding='utf-8'))
    pos = [{'source': 'star', 'title': v.get('title', ''), 'abstract': v.get('summary', ''), 'key': k, 'saved': (v.get('at') or '')[:10]}
           for k, v in (d.get('star') or {}).items()]
    neg = [{'title': v.get('title', ''), 'abstract': v.get('summary', ''), 'key': k} for k, v in (d.get('no') or {}).items()]
    return pos, neg
