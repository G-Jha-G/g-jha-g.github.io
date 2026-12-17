"""Parse ground-truth sources into feed/rec/data/truth_raw.json.

Sources: a Zotero BibTeX export (urldate is used as the save date) and plain-text reference lists.
Only bibliographic fields are kept; local file paths and notes are dropped.
"""
import json, re, sys
from pathlib import Path

def _field(entry, name):
    m = re.search(r'\n\s*' + name + r'\s*=\s*\{(.*?)\},?\s*\n', entry, re.S | re.I)
    return re.sub(r'[{}]', '', m.group(1)).strip() if m else ''

def parse_bib(path, source='zotero'):
    text = Path(path).read_text(encoding='utf-8', errors='ignore')
    out = []
    for e in re.split(r'\n@', '\n' + text)[1:]:
        title = re.sub(r'\s+', ' ', _field(e, 'title'))
        if not title:
            continue
        doi = _field(e, 'doi').lower()
        url = _field(e, 'url')
        arx = re.search(r'(\d{4}\.\d{4,5})', _field(e, 'eprint') + ' ' + url + ' ' + _field(e, 'journal') + ' ' + _field(e, 'number'))
        if not arx and 'arxiv' in (doi + url).lower():
            arx = re.search(r'(\d{4}\.\d{4,5})', doi + url)
        out.append({'source': source, 'title': title, 'doi': doi, 'arxiv': arx.group(1) if arx else '',
                    'year': _field(e, 'year')[:4], 'saved': _field(e, 'urldate')[:10],
                    'authors': _field(e, 'author')[:200], 'abstract': re.sub(r'\s+', ' ', _field(e, 'abstract'))[:2000]})
    return out

def parse_csv(path, source='zotero'):
    """Zotero CSV export (File > Export Library > CSV). It carries the real 'Date Added' for every item."""
    import csv
    out = []
    with open(path, encoding='utf-8-sig', errors='ignore') as f:
        for row in csv.DictReader(f):
            title = (row.get('Title') or '').strip()
            if not title:
                continue
            url = row.get('Url') or ''
            arx = re.search(r'(\d{4}\.\d{4,5})', url + ' ' + (row.get('Extra') or '') + ' ' + (row.get('DOI') or ''))
            out.append({'source': source, 'title': re.sub(r'\s+', ' ', title), 'doi': (row.get('DOI') or '').lower().strip(),
                        'arxiv': arx.group(1) if arx and 'arxiv' in (url + (row.get('DOI') or '') + (row.get('Extra') or '')).lower() else '',
                        'year': (row.get('Publication Year') or '')[:4], 'saved': (row.get('Date Added') or '')[:10],
                        'authors': (row.get('Author') or '')[:200], 'abstract': re.sub(r'\s+', ' ', row.get('Abstract Note') or '')[:2000]})
    return out


ENTRY_START = re.compile(r"^\s*(\d+\.\s+|[A-Z][A-Za-z'\-\u00C0-\u017F ]+,\s+[A-Z]\.|[A-Z][A-Za-z\-]+ \([A-Z]|India|World|Central|Planning|Intergovernmental|NOAA)")
YEAR = re.compile(r'\((\d{4})[a-z]?\)\.?\s*')

def split_refs(text):
    """Join wrapped lines into one string per reference."""
    lines = [l.rstrip() for l in text.splitlines()]
    refs, cur = [], ''
    for l in lines:
        s = l.strip()
        if not s or s.lower() == 'references' or re.match(r'^\d{1,2}$', s):
            continue
        if re.match(r'^(Acknowledg|Journal of Advances|PERKINS ET AL|\d{8}, \d{4}, \d+, Downloaded)', s):
            cur_flush = cur; cur = ''
            if cur_flush: refs.append(cur_flush)
            continue
        if ENTRY_START.match(s) and (cur == '' or YEAR.search(cur) or re.search(r'\(\d{4}\)', cur)):
            if cur: refs.append(cur)
            cur = s
        else:
            cur = (cur + ' ' + s) if cur else s
    if cur: refs.append(cur)
    return [r for r in refs if re.search(r'(19|20)\d{2}', r)]

def parse_ref(r, source):
    r = re.sub(r'^\s*\d+\.\s*', '', r).replace('\u2010', '-').replace('\u2011', '-')
    doi = re.search(r'(10\.\d{4,9}/[^\s,;]+?)(?:[.,;]?\s|[.,;]?$)', r.replace('\u2010', '-'))
    arx = re.search(r'ar[Xx]iv[:.\s]*(?:abs/)?(\d{4}\.\d{4,5})', r)
    title, year = '', ''
    q = re.search(r'["\u201c](.+?)["\u201d]', r)
    y = YEAR.search(r)
    if q:
        title = q.group(1).rstrip('.')
        ym = re.search(r'\b(19|20)\d{2}\b', r[q.end():]); year = ym.group(0) if ym else ''
    elif y:
        year = y.group(1)
        rest = r[y.end():]
        m = re.match(r'(.+?[.?!])(\s|$)', rest)
        title = (m.group(1) if m else rest[:200]).rstrip('.')
    else:
        m = re.search(r'\b((?:19|20)\d{2})\b', r); year = m.group(1) if m else ''
        title = r[:160]
    return {'source': source, 'title': re.sub(r'\s+', ' ', title).strip(), 'doi': doi.group(1).rstrip('.').lower() if doi else '',
            'arxiv': arx.group(1) if arx else '', 'year': year, 'saved': '', 'raw': r[:400]}

def main(bib, reflists, out):
    items = parse_bib(bib)
    for path, tag in reflists:
        items += [parse_ref(r, tag) for r in split_refs(Path(path).read_text(encoding='utf-8', errors='ignore'))]
    Path(out).write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding='utf-8')
    return items

if __name__ == '__main__':
    # usage: truth_parse.py library.bib out.json path=tag [path=tag ...]
    refs = [a.split('=', 1) for a in sys.argv[3:]]
    it = main(sys.argv[1], refs, sys.argv[2])
    from collections import Counter
    print(len(it), Counter(i['source'] for i in it))
