---
title: Build a GB summary table from the comparison JSON files
status: in-review
github_issue: https://github.com/nestauk/asf_heat_pump_suitability/issues/531
pr: https://github.com/nestauk/asf_heat_pump_suitability/pull/605 (part 1), https://github.com/nestauk/asf_heat_pump_suitability/pull/539 (part 2)
asana:
created: 2026-10-14
---

## Problem

With `--compare`, each pipeline run (#526, PR #534) writes one comparison
JSON for each local authority (LA) and stage to
`outputs/data/{la}/{release_date}/compare_versions/`. A GB run gives about 1,750
files (about 350 LAs x 5 stages). Nothing reads them together, so there is no
quick answer to two questions after a GB run:

1. Did every LA and stage run?
2. Which LAs changed most since their last release?

The issue body has the behaviour and the acceptance criteria. This spec
records the design decisions and why we made them.

## Proposal

1. **A separate entrypoint, run by hand after the Orbit jobs finish.**
   New module `pipeline/validate/summarise_comparisons.py`, next to
   `compare_versions.py`. CLI: `--release_date` (required),
   `--local_authorities` (names, or `GB` for the full list, as in
   `orbit_pipeline.py`), `--report_dir` (local output) and `--save`.
   _Rationale:_ `orbit launch` submits the Batch job and returns at once
   (`arm_orbit/cli/launch.py` prints the job ID and exits). So
   `orbit_pipeline.py` cannot know when the comparisons are done, and the
   summary cannot be its last step. This was already an open question in
   the #526 spec. An optional `--wait` on `orbit_pipeline.py` that polls the
   jobs and then runs this summary is issue #536.

2. **The expected rows are the expected LAs x the five comparison stages.**
   For `GB` the LAs come from `local_authority.load_list_la_names(nation="GB")`,
   the same function `orbit_pipeline.py --local_authorities GB` calls (350
   LAs in England, Wales and Scotland). Otherwise they come from
   `--local_authorities`. They are made into slugs with
   `make_str_slug`. The stages are the keys of
   `config["compare_versions"]["stage_output_datasets"]`.
   _Rationale:_ the table must show an LA that has no files at all. A list
   of the files found cannot show that.

3. **Each row gets one status: `compared`, `comparison missing` or
   `stage failed`.** A JSON gives `compared`, because `compare_versions`
   writes a JSON only for a real comparison (#534 removed the baseline JSON
   on 2026-10-22). When there is no JSON, the reader checks if the stage
   output exists for the release (`get_str_stage_output_path` from
   `compare_versions`). No output gives `stage failed`. Output with no JSON
   gives `comparison missing`: the comparison failed, `--compare` was off,
   or there was no older release to compare with.
   _Rationale:_ the pipeline failure CSVs from #521 are never written now
   (see Open questions), and a check of the output shows what really
   happened for this release, also after an LA is run again by hand. The
   extra S3 lookup is needed only for the rows with no JSON. The cost of
   no baseline status: an LA's first release looks the same as a comparison
   that did not run. Aidan accepted this on 2026-10-22, to match #534.

4. **The reader reads `schema_version` 2 JSONs only.** In version 2 (#534,
   2026-10-22) a JSON has no `status` key and has only the keys that apply
   to its stage. `schema_version`, `stage`, `local_authority`, both release
   dates, `trigger`, `counts` and `tolerance_warnings` are always there. The
   columns of the keys that a stage does not have are null. The three keys
   added in #534 (`schema_version`, `tech_counts`,
   `uprns_missing_clusters`) were agreed in this kickoff. They copy only
   numbers that the comparison already computes from data that it already
   loads.
   _Rationale:_ version 0 and 1 files exist only in the old `comparisons/`
   test folders, which the reader does not read. Support for them would be
   code for test data only. The version number lets a later reader handle
   the next layout change without a guess from the keys.

5. **The table is long: one row for each LA and stage.** Fixed-shape keys
   are flattened into columns: `counts` (`rows_old`, `rows_new`,
   `rows_delta`, `uprns_*`), `uprn_churn` (`n_added`, `n_removed`,
   `removed_share`, `added_share`, ...), `cluster_counts` (`clusters_*`),
   `total_area` (`area_m2_*`) and `uprns_missing_clusters` (`uprns_in_old`,
   `uprns_missing_new`, `missing_share_new`, ...). `tech_counts` stays one
   list-of-struct column, null on the four stages that are not
   `decision_tree`. `df.explode("tech_counts").unnest("tech_counts")`
   gives one row for each tech.
   _Rationale:_ flatten when the shape is fixed, nest when the shape
   depends on the data. Tech labels are data, so columns for each tech
   would change the schema when a label changes. A new JSON key (for
   example from #535) adds columns, not a new layout.

6. **Rows are sorted by `max_relative_change`.** A relative change is a
   count that changed, divided by an old count (0.05 = 5%). The column is
   the largest of: `|delta| / old` for rows, UPRNs, clusters and area; the
   churn `removed_share` and `added_share` (UPRNs removed or added, divided
   by the old UPRN count, from `compare_versions`); the change in UPRNs with
   no cluster divided by the old UPRN count
   (`|uprns_missing_new - uprns_missing_old| / uprns_in_old`, metric
   `uprns_missing`); and `|n_delta| / n_old` for each tech.
   `max_relative_change_metric` names the metric, for example
   `tech:Networked heat pump`. A value with `old` = 0 is not used. Rows with
   no JSON come after all compared rows.
   _Rationale:_ a relative change makes LAs of different sizes comparable.
   Churn shares find "same total, different UPRNs", which a net delta
   hides. The missing-cluster change is divided by the old UPRN count, not
   by the old missing count: small counts give large, unstable ratios. A
   rise from 0.5% to 12% of UPRNs is the #519 failure that this table must
   show (added 2026-10-23, from a code review). Until 2026-12-02 this metric
   was `|missing_share_new - missing_share_old|`, a difference in
   percentage points. It was changed so that every metric in the column is
   a relative change, after a PR #539 review question.

7. **No new flag thresholds.** The table shows the existing
   `tolerance_warnings` from the JSON and sorts. It does not flag rows. The
   display limit of decision 9 only chooses what the markdown lists.
   _Rationale:_ limits chosen before two GB runs would be guesses. The
   known result: the cluster-level stages still never get a flag (their
   JSON has no `uprn_churn`). A person reads the sorted list.

8. **When there is more than one JSON for an LA and stage, the newest by
   S3 write time is used.** The table lists the paths of the other JSONs in
   `other_old_release_comparison_paths`, and so does the markdown. (Renamed
   from `unused_json_paths` on 2026-12-09, and `n_json_files` removed, because
   it was always the length of that list plus one.)
   _Rationale:_ a second JSON appears when a comparison is run again with a
   different old date. The last run is normally what the person wants. A
   rule that uses the latest old date is wrong when an earlier date was
   pinned on purpose with `--old_release_date`.

9. **The output is a parquet table and a short markdown summary.** The
   markdown starts with a note that names the parquet file, what one row
   is and the sort. Then it has, in this order: the run-health counts by
   status and stage, the rows that are not `compared`, the tolerance
   warnings, the extra JSON files, and last the top changes (with the tech
   line for rows where a tech moved most, and the S3 path of each per-LA
   report it names). The top changes are last because they can be long.
   Each table has a short description. The top changes list **every**
   compared row whose `max_relative_change` is at least
   `compare_versions.summary_min_relative_change` (0.01, so 1%), with no cap,
   and at least `compare_versions.summary_n_top_changes` rows (10). Each
   listed row names its largest metric and also every other metric at or
   over the limit, for example `clusters; also rows 1.99%`. Metrics with
   the same value are named together, for example
   `rows, clusters (same change)` (in the `cluster` stage one row is one
   cluster) or `rows, uprns, removed_share (same change)` (UPRNs only
   removed). Until 2026-12-02 the format was `rows = clusters`. Two readers
   took the `=` to mean that the counts are equal, so it was changed. A row with no change says
   `no change`. Added 2026-11-11: the largest metric alone hid a second
   large change in the same row. Equal values are grouped, not dropped,
   because two different metrics can be equal by chance.
   _Rationale:_ the parquet is for analysis in polars. The markdown is the
   view for people, so they do not need to open the nested column. A fixed
   top N (20 at first) cut by rank: it hid a large change at rank 21 and
   showed tiny changes on a quiet run. A size limit lists every row that
   needs a look, and the floor keeps a quiet run useful. 1% is well over
   the change between re-runs with the same method (under 0.01% in the
   2026-10-21 sample run) and well under a method change (Glasgow City
   `decision_tree`, 6.05%). Changed on 2026-10-22.

10. **`--save` writes both files to
    `s3://asf-local-heat-planning-tool/outputs/logs/compare_versions/{release_date}/`.**
    The path is `output.compare_versions_summary` in `base.yaml`, next to
    the per-LA `output.compare_versions` key that #534 added. Without
    `--save`, the files go to `--report_dir` only.
    _Rationale:_ one place for each release, apart from the 350 LA folders.
    It sits next to `outputs/logs/pipeline_failure/{release_date}/`, as the
    summary is a run-health log. Moved from `outputs/compare_versions/` on
    2026-12-01 (PR #605 review).

11. **The file names say which LAs the summary covers.** The files are
    `comparison_summary_{scope}.parquet` and `.md`. The first rule that
    matches gives `{scope}`:

    - the full GB list gives `gb`
    - 1 to 3 LAs give their slugs, sorted and joined with `__`, for example
      `east_lothian__glasgow_city`
    - more than 3 LAs give the count and the first and last slug, sorted,
      for example `12_las_barnet_to_westminster`

    The markdown lists every LA of the run at the top. A run with the same
    LAs replaces its own files. There is no `--label` flag.
    _Rationale:_ a release date is fixed for each run, so two subset runs, or
    a subset run and a GB run, on the same date would overwrite one summary.
    The name must be readable, so a hash of the LA list was rejected. Sorting
    makes the name the same for any order of the LAs.

### Delivery in two PRs

The work is split in two PRs (2026-11-11), along the two questions of the
issue. Each PR has its own tests.

- **PR A, run health** (PR #605, branch `531_summaryRunHealth`, base `dev`). It
  answers "did every LA and stage run?": decisions 1 to 5, 8, 10 and 11, and
  the run-health parts of decision 9. Rows are sorted by status, then LA,
  then stage.
- **PR B, rank the changes** (PR #539, branch `531_gbComparisonSummary`,
  stacked on A). It answers "which LAs changed most?": decisions 6 and 7,
  the `max_relative_change` columns, and the "Top changes" part of decision 9 with
  its two config settings.

#534 (the JSON writer) merged into `dev` on 2026-10-27, so A needs no other
open PR.

## Alternatives considered

- **Read the pipeline failure CSVs to label a missing JSON** (agreed in the
  first round, then rejected). `pipeline.py` never writes them (see Open
  questions). Fixing #521 is not in our scope, and the output check is
  correct also without the logs.
- **Run the summary at the end of `orbit_pipeline.py`.** Not possible:
  `orbit launch` does not wait for the job.
- **A wide table, one row for each LA.** Easier in a spreadsheet, but each
  JSON key adds five columns.
- **A column for each tech, or a second parquet for tech counts.** Columns
  for each tech change the schema with the data. A second file must be kept
  together with the first.
- **Relative-change thresholds in `base.yaml` for rows, UPRNs, clusters,
  area and tech share.** Rejected for now (decision 7). It can come back
  after two GB runs.
- **Other ways to choose the top changes** (decision 9). A fixed top N
  hides large changes below the cut. Top N for each stage still cuts by
  rank. Top N with a count of the rows over a limit still hides rows. A
  limit from this run's own spread (median and MAD for each stage and
  metric) adapts to each run, but it belongs with the peer checks of #535.
- **A `baseline` status, or a "no earlier release" status from a listing
  of the LA's release folders** (decision 3). Not kept, to match #534.
- **Also read the old `comparisons/` folders and JSON versions 0 and 1**
  (decision 4). Only test data is in them. The three sample LAs are run
  again with the new code instead.
- **Use the JSON with the latest old date, or keep a row for each JSON.**
  See decision 8.
- **Other file-name rules** (decision 11). A short hash of the sorted
  slugs is unique but not readable. A time in the name never overwrites,
  but files pile up when a run is repeated. One summary for each release
  over every LA found on S3 cannot show an LA that wrote nothing. A
  `--label` flag and a `sample` name for the six sample LAs were not added
  for now.
- **Baseline numbers and the extra JSON keys in #534 itself.** Baseline
  numbers need a new loading path in `compare_versions.py`, which is not
  the integration job of #534. They moved to #535, together with the
  cross-LA peer checks. Only the three keys that copy existing numbers went
  into #534. On 2026-10-22 #534 stopped writing a baseline JSON, and the
  baseline numbers were dropped from #535: the peer checks use the new
  release's numbers that every comparison JSON already has.
- **Put the JSON extension into #488 (checks as data).** It was considered
  as the home for the baseline numbers, which were later dropped.

## Out of scope

- Cross-LA peer checks, a limit from the run's spread, and a per-stage
  roll-up (#535)
- New flag thresholds for cluster counts or area
- Running the comparisons (#526)
- Splitting or refactoring `compare_versions.py` (#474, #488)
- Fixing the failure-log code of #521
- Running the summary automatically after the Orbit jobs (#536)
- Alerts or notifications

## Open questions

- **The #521 failure CSV is never written.** In `pipeline.py`,
  `failed["local_authority"] = la` puts a value into an empty DataFrame,
  which gives 0 rows, so `len(failed) > 0` is never true. The S3 folder
  `outputs/logs/pipeline_failure/` is empty. Best guess: report it in the
  "Found while testing" section of PR #534 for the #521 author. Decision 3
  does not depend on it.
- ~~**How many top changes does the markdown show?**~~ Answered on
  2026-10-22 (decision 9): every row over 1%, and at least 10.
- ~~**Should the 1% display limit become a limit from the run's own
  spread?**~~ Moved to #535 on 2026-10-23: a median and MAD limit for each
  stage and metric. Until then, tune 1% after two GB runs.
- ~~**A per-stage roll-up in the markdown**~~ (rows compared, rows over the
  limit, median and largest change). Moved to #535 on 2026-10-23.
- ~~**Is one S3 listing for each LA fast enough?**~~ Answered: yes. A GB
  summary (361 LAs) took 128 s on 2026-10-14.
- **Does the `(null)` tech count in the sort?** Best guess: yes. A large
  change in UPRNs with no tech is a signal.
- ~~**The newest file needs the S3 write time.**~~ Answered:
  `s3fs.S3FileSystem().ls(dir, detail=True)` returns `LastModified`, so no
  new helper in `s3_utils` is necessary.
- **Two sets of more than 3 LAs can get the same file name** when they
  have the same count and the same first and last slug (decision 11). The
  second summary then overwrites the first. Best guess: rare, and the
  markdown lists the LAs. If it happens, add a short hash or a `--label`.

## Verification

From the acceptance criteria of
https://github.com/nestauk/asf_heat_pump_suitability/issues/531:

- [x] The table has one row for each expected LA and stage in the release
- [x] A missing JSON for a stage with no output shows as `stage failed`
- [x] A missing JSON for a stage with output shows as `comparison missing`
- [x] Rows are sorted by the largest relative change, and each row names
      that metric
- [x] A second JSON for the same LA and stage is counted and listed, and
      the newest is used
- [x] A version 2 JSON is read, with null columns for the keys its stage
      does not have
- [x] The markdown summary gives run-health counts and the top changes
- [x] The top changes list every compared row at or over the limit, and at
      least the floor number of rows
- [x] A subset run writes files named for its LAs and does not overwrite
      the GB summary of the same release
- [ ] With `--save` the parquet and markdown are in
      `outputs/logs/compare_versions/{release_date}/` (done 2026-10-23 for
      the 3 sample LAs at the old path `outputs/compare_versions/`; run
      again after the path change)
- [x] A run over the sample LAs gives the expected rows (2026-10-23: 15
      compared, Bradford comparison missing, Camden stage failed)

Unit tests cover the status logic, the flattening, the sort key, the
duplicate rule and the top-changes limit, with the real East Lothian JSONs
of 20261014 converted to the version 2 layout. The S3 listing and lookups
are mocked.
