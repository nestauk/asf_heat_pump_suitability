---
title: Tests for extend_df_contextual_features
status: in-review
github_issue: https://github.com/nestauk/asf_heat_pump_suitability/issues/622
pr: https://github.com/nestauk/asf_heat_pump_suitability/pull/623
asana: https://app.asana.com/1/5571817120120/project/1219303190873190/task/1221230014858699
created: 2026-12-18
---

## Problem

`extend_df_contextual_features` in `pipeline/run/compute_contextual_features.py` changes UPRN rows into one row for each cluster. It writes most of the cluster columns that the local heat planning tool shows, sorts and filters. It has no tests. The acceptance criteria are in the GitHub issue.

Null values are the usual input, not an edge case. In Plymouth (release 20261030), 66% of UPRNs have no `has_solar_pv` value and 45% have no `TENURE` value. The function has a different null rule for each kind of column:

| Kind of column            | Columns                                         | Null rule                                                                                      |
| ------------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Flag with a missing count | `in_listed_building`, `has_solar_pv`, `off_gas` | The count ignores nulls. A second column counts the nulls.                                     |
| Flag as a label           | `within_1500m_coastline`, `in_protected_area`   | "Unknown" only if all UPRNs are null. "Yes" if one is `True`. If not, "No".                    |
| Cluster-level label       | `within_50m_from_anchor_load`                   | Null gives "Unknown".                                                                          |
| Category                  | `ATTACHMENT`, `TENURE`, `CURRENT_ENERGY_RATING` | Null, `""`, `"null"` (upper or lower case) and `"unknown"` go to one `*_unknown` count column. |
| Median                    | energy consumption, outdoor space               | Ignores nulls. Null if all values are null.                                                    |

A change to one of these rules gives wrong numbers in the tool and no error.

## Proposal

Add one test class, `TestExtendDfContextualFeatures`, to `pipeline/run/tests/test_compute_contextual_features.py`. It has one shared fixture and four tests. The function does not change.

Decisions:

1. **Four tests, one for each rule.** Flags, categories, labels, and percentages with medians. Rationale: the reviewer asked for checks of percentages, medians and labels, and one test for each rule makes a failure easy to read.
2. **One shared fixture.** Rationale: all four rules read the same UPRN rows, and one set of rows is easier to check by hand than four.
3. **Test only cases that real data produces.** Rationale: `TESTING_GUIDELINES.md` says not to test a case real data cannot produce. Each candidate below has its measured frequency.
4. **The candidate list is in this spec.** Rationale: it stays with the code and the PR.

### Tests

| Test                                             | What it pins                                                                                                                                                                                                                              |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_null_flags_are_counted_as_missing`         | The listed building, solar PV, off-gas, protected area and coastline counts include only `True`. For solar PV and off-gas, the missing counts equal the number of nulls. A cluster with nulls and no `True` gives a count of 0, not null. |
| `test_unknown_categories_go_to_one_column`       | Null and the text `NULL` go to `*_unknown`. The counts of each category sum to `n_UPRNs`.                                                                                                                                                 |
| `test_labels_are_yes_no_unknown`                 | Coastline and protected area: "Yes" when one UPRN is `True`, "No" when none is. Anchor load: "Yes", "No", and "Unknown" for null.                                                                                                         |
| `test_percentages_and_medians_agree_with_counts` | Each `perc_*` value equals its count divided by `n_UPRNs`, times 100. The `perc_tenure_*` values sum to 100. A median ignores nulls and is null when all values are null.                                                                 |

### Fixture

`clusters_df` has one row for each cluster, with `cluster_id` and `within_50m_from_anchor_load`. `uprns_df` has seven UPRN rows. The dtypes agree with the real output (`UPRN` Int64, Boolean flags, String categories), and the category text uses real values such as `Mid-Terrace` and `rental (social)`.

| Cluster         | UPRNs | Design                                                                                                                                                                                                                                                                                            | Anchor load |
| --------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| C1, mixed       | 4     | Solar PV: `True`, `False`, null, null. Off-gas: three `False`, one null (nulls and no `True`). Tenure: two known values, two null. Energy rating: `D`, the text `NULL`, two null. Energy consumption: 100, 200, null, 400 (median 200). One UPRN near the coastline. No UPRN in a protected area. | `True`      |
| C2, all unknown | 2     | Solar PV, categories, energy consumption and outdoor space are all null. Coastline `False`. One UPRN in a protected area.                                                                                                                                                                         | `False`     |
| C3, one UPRN    | 1     | All values known.                                                                                                                                                                                                                                                                                 | null        |

### Candidate tests

Frequencies are from release 20261030: 350 councils, 1,558,644 clusters.

| Case                                                      | Frequency                                         | Status                                                                                 |
| --------------------------------------------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Solar PV flag, some UPRNs null                            | 897,429 clusters (58%), 350 councils              | Tested                                                                                 |
| Solar PV flag, nulls and no `True`                        | 560,259 clusters (36%), 350 councils              | Tested                                                                                 |
| Solar PV flag, all null                                   | 278,584 clusters (18%), 350 councils              | Tested                                                                                 |
| Off-gas flag, some UPRNs null                             | 1,193 clusters, 306 councils                      | Tested                                                                                 |
| Null category value                                       | 45% of Plymouth UPRNs (tenure)                    | Tested                                                                                 |
| Energy rating is the text `NULL`                          | 50 UPRNs, 20 councils                             | Tested                                                                                 |
| Same category value in two spellings (`D` and `d`)        | 0 councils                                        | Not tested. Does not occur.                                                            |
| Anchor-load label "Unknown"                               | 28,279 clusters (1.8%), 350 councils              | Tested                                                                                 |
| Coastline and protected area "Yes" and "No"               | All councils                                      | Tested                                                                                 |
| Percentages agree with counts                             | All clusters                                      | Tested                                                                                 |
| Median with nulls, and with all values null               | Plymouth: 40% of UPRNs have no energy consumption | Tested                                                                                 |
| Percentage above 100 from duplicate UPRN rows             | 27 clusters, 26 councils                          | Not tested. Cause is #620.                                                             |
| Category counts do not sum to `n_UPRNs`                   | 63 clusters, 55 councils                          | Not tested. Cause is #620.                                                             |
| Category column absent for a council                      | 1 council has no `current_energy_rating_a`        | Not tested. The frontend reads the output, so this is a schema check, not a unit test. |
| Coastline or protected area "Unknown"                     | 0 clusters                                        | Not tested. Does not occur.                                                            |
| Coastline or protected area, nulls and `False` gives "No" | 0 (Plymouth has no null values)                   | Not tested. Does not occur.                                                            |
| Listed-building flag null                                 | 0 clusters                                        | Not tested. Does not occur.                                                            |
| Category text `""` or with spaces                         | `""`: 1 UPRN. Spaces: 0                           | Not tested.                                                                            |
| UPRN with a null `cluster_id` drops out                   | Counted in each comparison report (#519)          | Not tested here.                                                                       |
| Cluster with no UPRNs gets null in all columns            | The caller removes these clusters                 | Not tested here.                                                                       |

## Alternatives considered

- **Two tests only (flags, categories).** Rejected: it leaves the reviewer's items (percentages, medians, labels) as a list only.
- **Two larger tests that also assert percentages and labels.** Rejected: a failure is harder to read.
- **Tests for cases with 0 occurrences.** Rejected: against `TESTING_GUIDELINES.md`. They stay in the candidate list.
- **An expected-failure test for percentages above 100.** Rejected: the cause is upstream (#620), and this PR adds tests only.

## Out of scope

- A change to the function.
- The duplicate UPRN fault (#620).
- A pandera schema for the cluster output columns.

## Open questions

- How often does a cluster have a null median? The sweep cannot measure this, because a later step sets values to null for clusters with one UPRN (631,270 clusters).
- Line 224 of the function uses the fixed name `within_1500m_coastline`, and lines 207 to 215 use the config constant. A change to the config value gives an error, so no test is necessary. Is a small fix in a different issue necessary?

## Verification

- [x] `uv run pytest asf_heat_pump_suitability/pipeline/run/tests/test_compute_contextual_features.py` passes.
- [x] Each of the four tests fails when its rule is changed in the function (for example, `fill_null("unknown")` removed, or `.is_null().sum()` removed).
- [x] The tests read no data from S3.
- [x] `git diff dev -- asf_heat_pump_suitability/pipeline/run/compute_contextual_features.py` is empty.
