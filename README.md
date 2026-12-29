# RecallRadar

**Which medical devices are most likely to have a Class I recall in the next year?** Class I is the FDA's most serious recall class: the device could cause serious injury or death.

RecallRadar reads 26 million FDA incident reports and every recall since 2002, then ranks about 2,200 device types. Scored on 2025 and 2026, years not used to train it or to choose its settings:

- Among device types with **no Class I recall in the past three years**, its top 100 list held **44%** of the ones that got one. A simple four-number model held 31%, recall history alone 27%, and sorting by report count 17%.
- Across all device types it scored **0.423 average precision**, against 0.331 for the first version of this project. The gain is 0.092 (95% interval 0.046 to 0.141).

[See the lists and the 2027 forecast](https://recallradar.mjeneidi.com)

## Results

Five quarterly lists, from December 2024 to December 2025. Each looks 12 months ahead and is trained only on what was public that day. [PLAN.md](PLAN.md) was committed before these years were scored. The test was run again twice after bug fixes. After that, the tree library was swapped for a security reason and the test was run a fourth time (before the swap: 0.422, with 0.330 for the old version, 0.383 for recall history, and the same 44%, 31% and 27%). All four runs are in the plan.

**No Class I recall in the past three years** (2.1% of rows are positive)

| Method | Average precision | Caught in top 100 | RecallRadar's lead in the top 100, 95% interval |
| --- | ---: | ---: | --- |
| **RecallRadar** | 0.187 | 44% | |
| Same model without incident reports | 0.180 | 43% | +1 point (-5 to +8) |
| Old RecallRadar, 7 features | 0.124 | 31% | +13 (+5 to +23) |
| Four numbers: reports, deaths, recalls, past Class I | 0.123 | 31% | +14 (+5 to +22) |
| Sort by past Class I count | 0.118 | 29% | +15 (+5 to +24) |
| Recall history alone | 0.108 | 27% | +17 (+9 to +27) |
| Sort by deaths reported | 0.080 | 26% | +18 (+9 to +31) |
| Sort by report count | 0.072 | 17% | +27 (+17 to +38) |

**All device types** (4.4% of rows are positive)

| Method | Average precision | Caught in top 100 | RecallRadar's lead in average precision, 95% interval |
| --- | ---: | ---: | --- |
| **RecallRadar** | 0.423 | 45% | |
| Same model without incident reports | 0.417 | 46% | +0.007 (-0.015 to +0.030) |
| Recall history alone | 0.378 | 44% | +0.045 (+0.009 to +0.080) |
| Four numbers: reports, deaths, recalls, past Class I | 0.366 | 41% | +0.058 (+0.025 to +0.088) |
| Sort by past Class I count | 0.357 | 42% | +0.066 (+0.028 to +0.104) |
| Old RecallRadar, 7 features | 0.331 | 38% | +0.092 (+0.046 to +0.141) |
| Sort by deaths reported | 0.199 | 26% | +0.224 (+0.155 to +0.299) |
| Sort by report count | 0.195 | 24% | +0.228 (+0.155 to +0.293) |

[Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) rewards lists that put the right types near the top. "Caught" is the share of the device types with a Class I recall that made the top 100. Intervals come from 2,000 resamples of whole device types. One recall can cover many device types. Resampling whole companies instead gives +0.001 to +0.097 for the average precision gain over recall history. A stricter version, which also joins companies that share a device type, puts zero inside every range. So these leads are less certain than the tables suggest. "Old RecallRadar" is the earlier seven features and settings, retrained on this question.

### Older years, as an extra check

The same method, unchanged, on nine lists from 2013 to 2015 (outcomes in 2014 to 2016), with only one to three years of training data. The check was planned before these outcomes were first scored. For device types with no Class I recall in the past three years:

| Method | Caught in top 100 | RecallRadar's lead, 95% interval |
| --- | ---: | --- |
| **RecallRadar** | 39% | |
| Four numbers | 39% | 0 points (-12 to +14) |
| Recall history alone | 27% | +12 (-0.4 to +25) |

**Neither lead is proven here.** Before the library swap, recall history caught 25% and the lead over it was 15 points (+2 to +27). The new trees made recall history a stronger rival. For all device types in these years, its average precision (0.285) is also a little above RecallRadar's (0.273).

### What this does not show

- **The leads are not proven for every period.** In 2014 to 2016 RecallRadar has no proven lead over recall history or the four-number model. In the development years it led recall history (39% against 30%, interval +1 to +17 points), but not clearly the four-number model (33%, interval -3 to +12).
- The plan's main measure was average precision for all device types. The group with no recent Class I recall was a second result, named in the plan before scoring.
- **The incident reports alone are not proven to help.** Without them the model scores almost the same. The lead over recall history comes mainly from other signals: related devices, the makers' other recalls, clearances and products on the market.
- For all device types, the top 100 list is no better than recall history alone. The lead there is in the order of the list.
- Most picks are misses. In the harder group, 19 of every 100 picks had a Class I recall, against 2 in 100 by chance.
- Late 2026 recalls can still be missing, because the FDA posts them about six weeks after they start.
- openFDA shows each report in its latest form. A maker's follow-up can change its event type or problem terms after the list's date. The version without incident reports does not have this risk and scores almost the same.
- Device class, implant and life-support flags are read as they stand today, not as of each past date.
- This ranks device types, not single products or companies. It does not show cause and is not medical advice.

## How it works

1. `fetch.py` downloads the openFDA bulk files (19 GB) and reduces each report to counts by device type, maker and month.
2. `features.py` builds 81 numbers per device type and quarter: report volume and sudden rises, death and injury mix, seven groups of device problems, how many makers and how often they are recalled, recalls of related devices, clearances, and products on the market.
3. `model.py` averages three small models. One predicts a Class I recall directly. One multiplies the chance of any recall by the chance that it is Class I, which lets it learn from far more recalls. One is a set of shallow decision trees from scikit-learn.

**Guarding against leaks.** Reports count from the month they were added to the public file, plus three months, because that is how far openFDA runs behind. Recalls count from their posting date, and their class from the FDA enforcement report. The fields most likely to give the answer away (recall numbers, remedial actions, makers' follow-up notes) are never read. A test adds future reports and recalls and checks that a past snapshot does not change by a single value. Another removes every recall posted after a list's date and checks that no score changes.

## Run it

Python 3.11. The tests and the full evaluation need no network or key.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python model.py          # final test and the 2027 forecast, about 5 minutes
.venv/bin/python model.py --dev    # the development years, 2017 to 2024
.venv/bin/python model.py --early  # the extra check, 2014 to 2016
python3 -m http.server 8000 --bind 127.0.0.1 --directory site
```

To rebuild the table from the FDA files, run `fetch.py` and then `features.py`. Allow about an hour: openFDA limits how fast the files can be downloaded.

## Data

[openFDA](https://open.fda.gov/data/downloads/) device reports, recalls, enforcement reports, classifications, 510(k) and PMA clearances (public domain, CC0), and the [AccessGUDID](https://accessgudid.nlm.nih.gov/download/delimited) device ID release of 2026-12-01 (public, from the US National Library of Medicine). Exported on 2026-12-25 to 2026-12-28. The reports are incomplete and can contain errors, as the FDA itself warns.

Built by Mohammad Jeneidi. MIT license.
