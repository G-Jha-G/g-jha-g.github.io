"""Score the blind rater sheet: python feed/rec/rater_score.py feed/eval/rater_sheet_filled.csv

Reports, for the current and the new ranker, the share of their daily-top-10 papers the rater marked relevant,
with a bootstrap 95 percent interval. The rater never saw which ranker picked which paper.
"""
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
key = json.loads((HERE.parent / 'eval' / 'rater_key.json').read_text())
rows = list(csv.reader(open(sys.argv[1], encoding='utf-8-sig')))[1:]
by = {'current': [], 'new': []}
for r in rows:
    if len(r) > 3 and r[3].strip() in ('0', '1', '2'):
        by[key[r[0]]].append(1 if r[3].strip() in ('1', '2') else 0)
rng = random.Random(3)
for k, v in by.items():
    if not v:
        continue
    boots = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(2000))
    print('%-8s %d rated, %.0f%% relevant (95%% interval %.0f to %.0f)' % (k, len(v), 100 * sum(v) / len(v), 100 * boots[50], 100 * boots[1949]))
