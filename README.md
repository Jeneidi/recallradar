# RecallRadar

Which medical device types should a reviewer check first for a possible recall in the next year?
RecallRadar ranks them each quarter using FDA incident reports and past recalls. On 2023 and 2024 data, it scored **0.965 average precision** versus **0.950** for the same model using recall history alone.
Only the 50 most reported types each quarter were tested. The difference could be due to chance.

[Try the saved rankings](https://recallradar.mjeneidi.com)

## What the test measured

Each row pairs an FDA product code with a quarter. A positive label means a recall in the selected records began for that code in the following 12 months. The query filters on **device class I or II**. [Device class](https://www.fda.gov/about-fda/cdrh-transparency/overview-medical-device-classification-and-reclassification) describes the device. It does not measure [recall severity](https://www.fda.gov/medical-devices/postmarket-requirements-devices/recalls-corrections-and-removals-devices). The report list includes all classes, so a zero can mean a recall fell outside the filter.

The test pooled 400 rows from 66 codes. Of those rows, 187 (47%) had a matching recall. A code can appear in several quarters and one recall can count toward several labels.

| Ranking method | Average precision | Matches in the top 50 |
| --- | ---: | ---: |
| Reports and recall history | 0.965102 | 50 |
| Recall history alone | 0.949522 | 50 |
| Prior 12 months' recall count | 0.889084 | 50 |
| Quarterly report count | 0.491496 | 35 |

[Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) rewards rankings that put matches near the top. It averages precision at each score threshold, weighted by the share of positives newly found there. The top 50 alone could not separate the first three methods. Ties keep the original row order for fixed cutoffs.

The gain over the history model was 0.015580. Its 95% bootstrap interval ran from -0.006310 to 0.043710. The pipeline resamples codes 1,000 times, keeping each code's quarters together and using the same draw for both models. The interval includes zero. This is one time split with a fixed seed. It does not measure variation across training runs or future years.

## How it works

1. The pipeline fetches quarterly [FDA MAUDE report counts](https://open.fda.gov/apis/device/event/) and [device recall records](https://open.fda.gov/apis/device/recall/). The table covers 40 quarters from 2015 through 2024, with 2,000 rows and 127 codes. Recall follow-up extends through 2025.
2. Both LightGBM models use the number of distinct recall events in the previous 12 months and days since the last one. History starts in 2015. A value of -1 means there is no earlier eligible event.
3. The full model also uses report volume, injury and death shares, growth since the previous quarter and the number of manufacturer names returned (up to 100). A code missing from a top 100 list has an unknown share or growth rate. LightGBM handles those blanks as missing values.
4. Both models use the same settings and 1,400 training rows through 2021. The 200 rows in 2022 are set aside so the training outcomes can arrive. There was no tuning on 2022. The pipeline checks dates and evaluates both models on the same 2023 and 2024 rows.
5. The dashboard shows the top 10 per test quarter. Each reason names the largest positive SHAP contribution to the model score. The score orders rows. Its accuracy as a probability was never tested.

History uses initiation dates only after the record's posting date, or its creation date when posting is missing. Training labels use records known by the end of 2022 under that rule. Creation and report receipt dates are proxies. The data cannot reconstruct exactly what was public each quarter. This retrospective test does not establish cause, performance on new codes or suitability for clinical decisions.

## Reproduce the results

With Python 3.11 and the listed packages installed, the tests and model run need no network or API key.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python pipeline.py --offline
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

The offline run fits both models from [the feature table](data/processed/features.csv) and writes [all test predictions and metrics](site/results.json). Tests recompute scores from those predictions without training. To rebuild the table from openFDA, omit `--offline`. Add `--refresh` to bypass the local cache. Raw responses are excluded from Git and live data can change. The tests do not check the live API.

Built by Mohammad Jeneidi.
