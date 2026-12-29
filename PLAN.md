# Test plan

Written and committed before any 2025 or 2026 outcome was scored.

## What was weak

The first version scored 0.965 average precision, against 0.950 for recall history alone, with an interval that included zero.
It covered only the 50 most reported device types per quarter, and 47% of the rows were positive. The test was too easy, and the reports added nothing proven.

## New question

**Which device types will have a Class I recall start in the next 12 months?** Class I is the FDA's most serious recall class.
The list covers every FDA product code with at least one incident report in the past year: about 2,000 types, of which 2% to 4% are positive.

## What the model may see on a snapshot date

- Reports: by the later of the received and added dates, held back three more months. On 2026-12-29 the newest full month in openFDA was September 2026, so a live run would have the same gap.
- Recalls: from the posting date. Recall class: from the date of the FDA enforcement report.
- Clearances: by decision date. Device ID entries: by publish date.
- Not used, because they can be filled in later: recall numbers and remedial actions on reports, and makers' follow-up notes.
- Training labels: only windows that have closed, with only the recalls public by the snapshot.

## Split

- **Development:** year-end snapshots 2016 to 2023 (outcomes 2017 to 2024). Every choice was made here.
- **Final test:** five quarterly snapshots from 2024-12-31 to 2025-12-31 (outcomes in 2025 and 2026). The model is refit for each snapshot. `model.py --dev` drops these outcomes before doing anything.
- The last window closes on 2026-12-31 and the recall file was exported on 2026-12-28. Recalls take about six weeks to be posted, so some late 2026 recalls are missing. This affects every method equally.

## Measure

- **Primary:** average precision, averaged over the five snapshots, new method against the old seven-feature method on the same rows.
- **Second:** the same measure against recall history alone.
- **For readers:** share of the Class I device types caught in the top 100 of each list.
- Intervals: 95%, from 2,000 paired resamples of whole device types, keeping all snapshots of a type together.
- **A win** means both primary and second intervals sit above zero. Otherwise the result is reported as unproven.

Also reported, win or lose: the same model without incident reports, a four-number logistic model, a rule that sorts by past Class I count, death counts, report counts, and the subset with no Class I recall in the past three years.

## Development result (mean of eight years)

| Method | Average precision | Caught in top 100 |
| --- | ---: | ---: |
| New model | 0.336 | 54% |
| Same model without incident reports | 0.317 | 51% |
| Four-number logistic model | 0.321 | 50% |
| Past Class I count rule | 0.300 | 48% |
| Recall history alone | 0.273 | 49% |
| Old RecallRadar | 0.229 | 44% |
| Report count | 0.141 | 38% |

The gap to the four-number model was not proven in development (interval -0.005 to 0.043).

## Tried in development and dropped

- Any recall for device types with no recall in three years: average precision 0.26 against 0.24 for two numbers.
- Company and device type pairs with no recall in three years: 0.142 against 0.122 for four numbers, with no gain in the top 100. Mostly noise.
- FDA inspection records: the bulk file was not reachable.

No language model calls. Spend cap: $5. Planned spend: $0.

## After the final test

The first run, on the code committed with this plan, scored 0.422 against 0.335 for the old method: a gain of 0.087 (interval 0.040 to 0.138). Against recall history alone the gain was 0.038 (0.002 to 0.073). Both met the rule for a win.

While reading the results I found a bug. Reports and recalls with no registration number were credited to one real company. I fixed it, kept every other choice, and ran the test again. The scores barely moved: 0.422 against 0.330, a gain of 0.092 (0.044 to 0.141), and the same 0.038 against recall history. The README shows the second run, because that is what the code reproduces. In the harder group the top 100 share went from 43% to 44%.

These outcomes are now used. The 2027 forecast in `site/results.json` is the next clean test. It was made on 2026-12-29 and can be scored once 2027 recalls are posted.

## Leak fix after an outside review

An independent review found a real leak. One of the three small models learns from recalls of any class. Its training labels had no public date, so 40 to 80 of about 100,000 training rows per list were marked positive from recalls that had started but were not posted yet. That broke the rule above. No outcome after a list's date was used, and the 2027 forecast had no affected rows.

The fix saves the date each label became public and uses it for every training label. A new test removes all later postings and checks that no score changes. It fails on the old code. No other choice changed. The final test is run a third time, only to replace the published numbers with leak-free ones. It is not a new test.

The development table above predates both fixes. On the current code the new model is still at 0.336 and 54%, and the old method is at 0.221 and 41% (it was 0.229 and 44%). In the group with no Class I recall in three years, the new model and the four-number model tied in development on average precision (0.120 each). In the top 100 it was 40% against 33%, not proven (interval -2 to +13 points).

## Extra check on older years

Written and committed before scoring. The 2025 and 2026 outcomes are used up, and no newer ones exist. So the frozen method is also scored on older years: nine quarterly lists from 2013-12-31 to 2015-12-31 (outcomes in 2014 to 2016), each trained only on earlier windows. Run it with `model.py --early`.

- These Class I outcomes were never scored. They are not fully untouched: the dropped "any recall" question was explored on year-end lists from 2013 on, and these years were training data in development.
- Conditions are harder: one to three years of training data, because recall classes are public only from 2012.
- **First measure:** in the group with no Class I recall in three years, the share caught in the top 100, against recall history alone. **Second:** the same against the four-number model. Same intervals as the final test.
- The result is published whichever way it goes, and nothing is changed after it.

## Results of the third run and the extra check

**Final test, leak-free:** 0.422 against 0.330 for the old method, a gain of 0.092 (0.044 to 0.141), and 0.038 against recall history (0.002 to 0.073). In the group with no recent Class I recall, the top 100 share stayed at 44%, against 31% for four numbers and 27% for recall history. The leak had not lifted any published result.

**Older years, first measure:** 39% against 25% for recall history alone, a lead of 15 points (2 to 27). It held.

**Older years, second measure:** 39% against 39% for the four-number model (interval -12 to +13 points). No lead.

For all device types in the older years, average precision was 0.264, against 0.219 for recall history (gain interval -0.003 to 0.091), 0.277 for four numbers and 0.204 for the old method (gain interval 0.006 to 0.111). So the lead over a good simple model is shown only in 2025 and 2026.

## Package swap for security, 2026-12-30

Written and committed before the new code scored any 2025, 2026 or 2014 to 2016 outcome.

**Reason: the security of a package, not the score.** The tree part of the model used LightGBM. It has a high severity advisory with no fixed release (CVE-2026-92786). It is replaced by scikit-learn's `HistGradientBoostingClassifier` in all three places: the model, recall history alone, and the old seven-feature method. The test years were already used, so this run is a replacement of the published numbers, not a new test.

Learning rate, number of trees, leaves and damping carry over. Two settings have no direct equivalent. LightGBM picks a random part of the features for each tree, and scikit-learn for each split. LightGBM also draws new rows for each tree. These were chosen on the development years only (outcomes 2017 to 2024), by one rule set beforehand: best average precision for all device types, and within 0.002 of the best, the simpler setting (no row sampling, then more features per split).

- **Model:** features per split 0.1, 0.3 or 1.0, with and without a 70% row sample. Chosen: 0.3, no row sample.
- **Recall history alone:** features 0.3, 0.5, 0.9 or 1.0, with and without the row sample. The best, 0.264, was below its LightGBM score of 0.273. So as not to weaken this rival, it also got three seeds like the model and a second search over features (0.1, 0.3, 0.5), leaf size (30, 100, 300) and damping (5, 100). Chosen: 0.1, leaf size 30, damping 5.
- **Old method:** the same feature choices and row sample, then three seeds, features 0.1, 0.3 or 0.5, and damping of 0 or 100. Chosen: 0.1, no damping.

| Development years, average precision (share caught in top 100) | LightGBM | scikit-learn |
| --- | ---: | ---: |
| New model | 0.336 (54%) | 0.338 (55%) |
| Recall history alone | 0.273 (49%) | 0.273 (49%) |
| Old method | 0.221 (41%) | 0.242 (44%) |

The old method, the rival in the primary measure, got stronger from this search. The final test and `--early` now run once each. The results are published whichever way they go, and nothing is changed after them. The 2027 forecast is remade with the same code, still before any 2027 outcome exists.

### Results of the swap

Settings were not changed after these runs. Before is the third run above.

| Final test (outcomes in 2025 and 2026) | Before | After |
| --- | ---: | ---: |
| Average precision, new model | 0.422 | 0.423 |
| Average precision, old method | 0.330 | 0.331 |
| Gain (primary measure) | 0.092 (0.044 to 0.141) | 0.092 (0.046 to 0.141) |
| Average precision, recall history alone | 0.383 | 0.378 |
| Gain (second measure) | 0.038 (0.002 to 0.073) | 0.045 (0.009 to 0.080) |
| No recent Class I, caught in top 100: new model | 44% | 44% |
| Four numbers, and the lead in points | 31%, 13 (4 to 22) | 31%, 14 (5 to 22) |
| Recall history alone, and the lead in points | 27%, 16 (7 to 24) | 27%, 17 (9 to 27) |

Every claim about 2025 and 2026 still holds.

| Older years (outcomes in 2014 to 2016) | Before | After |
| --- | ---: | ---: |
| No recent Class I, caught in top 100: new model | 39% | 39% |
| Recall history alone, and the lead in points (first measure) | 25%, 15 (2 to 27) | 27%, 12 (-0.4 to 25) |
| Four numbers, and the lead in points (second measure) | 39%, 0 (-12 to 13) | 39%, 0 (-12 to 14) |
| All types, average precision: new model | 0.264 | 0.273 |
| Recall history alone, and the gain | 0.219 (-0.003 to 0.091) | 0.285 (-0.068 to 0.034) |
| Old method, and the gain | 0.204 (0.006 to 0.111) | 0.222 (-0.002 to 0.098) |

**One claim no longer holds.** The lead over recall history in the older years is not proven any more, because recall history alone got better there with the new trees and smaller leaves. The README and the site now say so. In these years no lead over a simple method is proven.

**Resampling companies.** Each device type with a Class I recall was grouped under the company of its first one. The gain over recall history is then 0.001 to 0.097. Joining companies that share a device type as well puts zero inside the range of every lead, because 105 of the 154 positive device types then fall into one group. An outside check before the swap gave -0.003 to 0.067 with its own grouping.
