---
title: Unit tests for filter_gdf_domestic_uprns
status: in-review
github_issue: https://github.com/nestauk/asf_heat_pump_suitability/issues/385
pr: https://github.com/nestauk/asf_heat_pump_suitability/pull/621
asana: TBD
created: 2026-12-18
---

## Problem

`filter_gdf_domestic_uprns` (`pipeline/transform/uprns.py`) selects the UPRNs that all later
stages use. It has no tests. A change to one of its rules can change the output data and give
no error.

The function has two steps:

1. Keep a UPRN if it intersects a building footprint, is not in a non-residential building and
   is not in the commercial EPC register. Also keep a UPRN if it is in the domestic EPC
   register, whatever the other conditions are.
2. Density rule. For each building, divide the footprint area by the number of UPRNs that
   step 1 kept in it. If the result is above `m2_per_predicted_UPRN` (261.6 m², from Plymouth
   data) and no UPRN in the building has a domestic EPC, remove all UPRNs in that building.

This is PR 1 of the test plan for high-priority pipeline functions that have no tests.
Acceptance criteria are in the issue.

## Proposal

Add one test class, `TestFilterGdfDomesticUprns`, to
`pipeline/transform/tests/test_uprns.py`, with two tests. The first version was about 150 lines. A readability review then put
the cases of test 1 in one table and added docstrings and comments, so the test file diff
is now about 190 lines. The tested cases did not change.

**Test 1, the EPC rule (step 1).** Rows:

| UPRN location              | Domestic EPC | Expected |
| -------------------------- | ------------ | -------- |
| Ordinary building          | no           | kept     |
| In commercial EPC register | yes          | kept     |
| In commercial EPC register | no           | removed  |
| Non-residential building   | yes          | kept     |
| Non-residential building   | no           | removed  |
| Outside all footprints     | yes          | kept     |
| Outside all footprints     | no           | removed  |

The buildings in this test must not trigger the density rule.

**Test 2, the density rule (step 2).** Four buildings of 900 m² (30 m x 30 m):

| UPRNs in building                        | Domestic EPC | m² per kept UPRN | Expected          |
| ---------------------------------------- | ------------ | ---------------- | ----------------- |
| 1                                        | no           | 900              | removed           |
| 9                                        | no           | 100              | all kept          |
| 2                                        | one UPRN     | 450              | both kept         |
| 9, of which 8 in commercial EPC register | no           | 900              | last UPRN removed |

Decisions:

- **Test the function as it is.** Agreed with Sofia: the tests come first, and a refactor is
  discussed with Roisín later. The tests state behaviour, so they must stay valid after a
  refactor.
- **Replace the commercial EPC load with `mocker.patch`.** The function calls
  `load_arr_valid_epc_uprns(epc_type="commercial")` internally, which reads S3. The patch
  returns a small array. `TESTING_GUIDELINES.md` permits `mocker` for this purpose.
- **Call only the public function.** `_generate_gdf_non_domestic_buildings_by_density` is
  tested through it, so that the tests do not depend on the internal structure.
- **Fourth density building for the count basis.** The count uses only the UPRNs that step 1
  kept, not all UPRNs in the building. This row fails if a change makes the count use all
  UPRNs. No other row catches that.
- **Fixed 900 m² buildings.** The threshold is a default argument, read from config at import,
  so a test cannot set it through the public function. Fixed sizes keep the coordinates easy
  to read. The test fails only if the threshold moves below 100 or above 450 m², and such a
  change must be seen. A comment in the fixture names the config key.
- **New fixtures, integer UPRNs.** The current fixtures in `test_uprns.py` use 100 m²
  buildings, which are too small for the density rule, and string UPRNs. Real UPRNs are
  `int64` in the UPRN table and in the EPC arrays (checked on a Plymouth run).

## Alternatives considered

- **Refactor first, then test.** Rejected for now. The tests are necessary before a refactor,
  and the refactor needs a discussion with Roisín.
- **Test for a domestic EPC UPRN on a footprint edge** (see Open questions). Rejected: a test
  that pins the current behaviour protects behaviour that is not the design, and a strict
  `xfail` test adds a pattern the repo does not use. Plymouth data does not produce the case.
- **Fixture sizes computed from the config threshold.** Rejected: the test would pass for all
  threshold values, but the fixture would have no plain coordinates.
- **Rewrite the docstring in this PR.** Rejected: PR 1 contains tests only. The docstring
  moves to the refactor discussion.

## Out of scope

- Changes to `filter_gdf_domestic_uprns` or its docstring.
- The threshold value and its validity outside Plymouth.
- Tests for other functions in the test plan.

## Open questions

- **Edge gap in the density rule.** The check that a building holds a domestic EPC UPRN uses
  the `contains` predicate. The removal of UPRNs uses `intersects`. A domestic EPC UPRN
  exactly on a footprint edge does not protect its building, and is removed if the building
  is above the threshold. Measured on Plymouth (2026-12-18, no save): 0 of 88,951 domestic EPC
  UPRNs removed, and 0 UPRNs intersect more than one footprint. Is the design intent that a
  domestic EPC UPRN is never removed? If yes, should the two predicates be made the same? To
  discuss with Roisín. Other LAs are not measured.
- Should the commercial EPC UPRNs become an argument of the function, as the domestic ones
  are? This would remove the need for the patch. Part of the refactor discussion.

## Verification

- [x] `uv run pytest asf_heat_pump_suitability/pipeline/transform/tests/test_uprns.py` passes.
- [x] Test 1 asserts the seven rows of the EPC rule table.
- [x] Test 2 asserts the four rows of the density rule table.
- [x] Each test fails when its rule is changed locally: remove the domestic EPC override in
      step 1; remove the EPC protection in step 2; count all UPRNs in the building.
- [x] The tests read no data from S3.
- [x] The diff contains `test_uprns.py` and this spec only.
