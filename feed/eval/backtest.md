# Feed ranking backtest

Window: 2026-04-01 to 2026-12-10 (254 days, 17171 candidate papers). Training data: only what existed before 2026-04-01.

Ground truth: 404 items from Zotero, manuscripts and stars; 297 matched in OpenAlex. Test papers (published in the window, later saved or cited, not your own): **7**.

Retrieval: the new sources contain **6** of them; the current feed's sources contain **5**.

| Ranker | Hit@10 per day (95% CI) | Hit@70 per week | Precision@10 per day | Recall@50 window | nDCG@50 | Median day percentile | Top-10 similarity |
|---|---|---|---|---|---|---|---|
| current feed (keywords + MiniLM), same pool | 1.00 (1.00 to 1.00) | 1.00 | 0.0024 | 0.17 | 0.059 | 1.00 | 0.38 |
| current feed as it runs (its own sources) | 0.83 (0.50 to 1.00) | 0.83 | 0.0020 | 0.50 | 0.210 | 1.00 | 0.37 |
| specter2 similarity only (strict profile) | 0.83 (0.50 to 1.00) | 0.83 | 0.0020 | 0.33 | 0.299 | 0.99 | 0.88 |
| specter2 + citations + classifier (strict profile) | 0.83 (0.50 to 1.00) | 0.83 | 0.0020 | 0.33 | 0.275 | 1.00 | 0.85 |
| specter2 + citations + classifier + MMR (strict profile) | 0.83 (0.50 to 1.00) | 0.83 | 0.0020 | 0.33 | 0.275 | 1.00 | 0.85 |
| specter2 similarity only (full profile) | 0.83 (0.50 to 1.00) | 0.83 | 0.0020 | 0.33 | 0.286 | 1.00 | 0.87 |
| specter2 + citations + classifier (full profile) | 0.67 (0.33 to 1.00) | 0.83 | 0.0016 | 0.33 | 0.182 | 0.96 | 0.85 |
| specter2 + citations + classifier + MMR (full profile) | 0.67 (0.33 to 1.00) | 0.83 | 0.0016 | 0.33 | 0.182 | 0.96 | 0.85 |
| scincl similarity only (strict profile) | 0.83 (0.50 to 1.00) | 0.83 | 0.0020 | 0.00 | 0.000 | 0.95 | 0.86 |
| scincl + citations + classifier (strict profile) | 0.67 (0.33 to 1.00) | 0.83 | 0.0016 | 0.33 | 0.197 | 0.98 | 0.75 |
| scincl + citations + classifier + MMR (strict profile) | 0.67 (0.33 to 1.00) | 0.83 | 0.0016 | 0.33 | 0.197 | 0.98 | 0.74 |
| scincl similarity only (full profile) | 1.00 (1.00 to 1.00) | 1.00 | 0.0024 | 0.00 | 0.000 | 0.96 | 0.85 |
| scincl + citations + classifier (full profile) | 0.83 (0.50 to 1.00) | 0.67 | 0.0020 | 0.17 | 0.065 | 0.96 | 0.75 |
| scincl + citations + classifier + MMR (full profile) | 0.83 (0.50 to 1.00) | 0.67 | 0.0020 | 0.17 | 0.065 | 0.96 | 0.75 |

Hit@10 per day: share of test papers that would have been in the top 10 on the day they appeared. Precision@10 per day: test papers among all daily top-10 slots; it is a lower bound, because papers you never saved are not necessarily irrelevant. Top-10 similarity: mean pairwise similarity inside a daily top 10; lower means more varied.

Best strict-profile ranker: **specter2 + citations + classifier + MMR (strict profile)**.

## Classifier weights (standardised features)

- specter2/strict: sim_max +1.55, sim_top5 +1.02, sim_centroid -1.39, cites_reading +0.29, shared_refs +0.99, has_refs -0.49, keyword +0.00, watched +0.00, sim_disliked +0.00
- specter2/full: sim_max +2.24, sim_top5 +0.69, sim_centroid -1.35, cites_reading -0.55, shared_refs +1.83, has_refs -1.09, keyword +0.00, watched +0.00, sim_disliked +0.00
- scincl/strict: sim_max +2.43, sim_top5 +0.04, sim_centroid -1.77, cites_reading +0.40, shared_refs +1.50, has_refs -0.74, keyword +0.00, watched +0.00, sim_disliked +0.00
- scincl/full: sim_max +2.61, sim_top5 +0.95, sim_centroid -2.44, cites_reading -0.48, shared_refs +2.48, has_refs -1.48, keyword +0.00, watched +0.00, sim_disliked +0.00
