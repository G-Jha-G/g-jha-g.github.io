# Feed recommender (v3)

The reading desk at `/feed/` can rank papers in two ways. `ranker: v2` in `feed/config.yml` is the original keywords-plus-similarity score. `ranker: v3` is this recommender. v3 should be switched on only after the backtest shows that it beats v2.

## What v3 does each day

1. **Collects candidates.**
   - The current feed's sources.
   - The complete arXiv listings for physics.ao-ph and physics.geo-ph.
   - The ML categories (cs.LG, stat.ML, cs.CV, physics.comp-ph, cs.AI), filtered to Earth-science terms.
   - New papers in OpenAlex that cite anything in your library or manuscripts.

   Papers published more than 60 days earlier are dropped. Crossref re-indexes old papers, and before this fix most of the desk was made of them.
2. **Merges versions.** A preprint and its journal version count as one paper, matched by DOI, arXiv id or OpenAlex id, or by a near-identical title with the same first-author surname.
3. **Adds references** from OpenAlex.
4. **Embeds title and abstract** with SPECTER2 (falling back to SciNCL, then MiniLM).
5. **Computes features** against your positives:
   - Text similarity: closest item, mean of the five closest, and the profile centroid.
   - Citation signals: how many papers from your library it cites, and how many references it shares with your reading (bibliographic coupling).
   - Keywords and watched authors.
   - Similarity to papers you marked "Not for me".
6. **Retrains a logistic-regression classifier.** Positives are your Zotero items, your manuscripts' reference lists, the proposal's references and your stars. Negatives are a rolling sample of past candidates you never saved (positive-unlabelled learning).
7. **Keeps the best 40 papers per day,** then picks the daily 10 with MMR (λ = 0.75) so the top 10 isn't ten copies of one paper.
8. **Writes a reason for each paper,** for example "cites 3 papers from your library; close to ...".

Co-citation isn't used for daily ranking. A paper that came out today has no citations yet, so co-citation can't say anything about it. Bibliographic coupling and direct citation work from day one.

## How it is measured

- **Backtest** (`backtest.py`, run by the "Evaluate feed ranking" workflow):
  - Trains only on what existed before a cutoff.
  - Tests on papers published after the cutoff that you later saved or cited (excluding your own).
  - Reports hit@10 per day, hit@70 per week, precision@10, recall@50, nDCG@50, the median within-day percentile and top-10 diversity.
  - Gives bootstrap 95% intervals and a paired comparison with the current feed.
  - Tests two profiles:
    - *strict*: Zotero items saved before the cutoff, with no hindsight.
    - *full*: everything published before the cutoff, which uses your later citing choices, so it is an upper bound.
- **Retrieval** is reported separately, as how many test papers each set of sources contains at all.
- **Live tracking** (`live.py`):
  - Every day's picks and every shown paper are recorded in `data/history.json`.
  - When you upload a new Zotero export or `likes.json`, the desk reports how many of your new saves it had picked, or at least shown, before you saved them.
- **Second rater** (`rater_sheet.csv` from the backtest):
  - The sheet holds 50 papers from the daily top 10s of both rankers, shuffled and unlabelled.
  - A labmate marks each one 0, 1 or 2.
  - Then `python feed/rec/rater_score.py filled.csv` reports the share each ranker got right.

All of these are lower bounds on precision: a paper you never saved isn't necessarily irrelevant. They are reliable for comparing rankers, not as absolute scores.

## Files

| File | Role |
|---|---|
| `core.py` | arXiv and OpenAlex sources, caching, version merging, ground-truth resolution |
| `model.py` | embedders, features, classifier, MMR, reasons |
| `daily.py` | the daily v3 run, called from `build_feed.py` |
| `backtest.py` | the time-split evaluation and the rater sheet |
| `live.py` | pick history and realised precision |
| `weekly.py` | weekly themes and rising terms (`feed/weekly/`) |
| `truth_parse.py` | parses the Zotero export and reference lists |
| `data/truth_raw.json` | parsed ground truth (bibliographic fields only, no local file paths) |

## Running the backtest on a server instead of GitHub Actions

```
pip install feedparser pyyaml numpy scikit-learn rapidfuzz torch transformers adapters sentence-transformers
cd g-jha-g.github.io
setsid nohup python feed/rec/backtest.py --cutoff 2026-04-01 --end 2026-12-10 > backtest.log 2>&1 &
tail -f backtest.log
```

The results land in `feed/eval/`. Upload `backtest.json`, `backtest.md` and `positives.csv` to the repo's `feed/eval/` folder so the desk shows them.
