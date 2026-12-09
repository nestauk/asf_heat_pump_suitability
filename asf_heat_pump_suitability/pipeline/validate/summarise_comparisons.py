"""
Summarise the comparison JSON files of many local authorities for one release
(the outputs of one pipeline run, in a folder named by its date).

`pipeline.py --compare` writes one comparison JSON for each LA and stage to
`outputs/data/{la}/{release_date}/compare_versions/`. This script reads them
for the given LAs and gives one row for each LA and stage, with a status:

- compared: a JSON compares the release with an older one
- comparison missing: no JSON, but the stage output for the release exists.
  The comparison failed, did not run, or had no older release to compare with
- stage failed: no JSON and no stage output for the release

Compared rows are sorted by their largest relative change since the older
release: a count that changed, divided by an old count. The script writes a
parquet table and a markdown summary, named for the LAs they cover:
`comparison_summary_{scope}.parquet` and `.md`. Pass --save to also upload
both to `outputs/logs/compare_versions/{release_date}/` on S3.

Run it by hand after the Orbit jobs of a release finish.

Usage (all LAs in GB):
python -m asf_heat_pump_suitability.pipeline.validate.summarise_comparisons \
    --release_date 20261014 \
    --local_authorities GB

Usage (named LAs, case insensitive):
python -m asf_heat_pump_suitability.pipeline.validate.summarise_comparisons \
    --release_date 20261014 \
    --local_authorities "East Lothian" "Glasgow City"
"""

import argparse
import json
import logging
from pathlib import Path

import polars as pl
import s3fs

from asf_heat_pump_suitability import PROJECT_DIR, config
from asf_heat_pump_suitability.pipeline.transform import local_authority
from asf_heat_pump_suitability.pipeline.validate import compare_versions
from asf_heat_pump_suitability.pipeline.validate.compare_versions import (
    COMPARISONS_DIR,
    SUMMARY_SCHEMA_VERSION,
    STAGE_OUTPUT_DATASETS,
)
from asf_heat_pump_suitability.utils import save_utils

STAGES = list(STAGE_OUTPUT_DATASETS)
SUMMARY_DIR = config["output"]["compare_versions_summary"]
N_TOP_CHANGES = config["compare_versions"]["summary_n_top_changes"]
MIN_RELATIVE_CHANGE = config["compare_versions"]["summary_min_relative_change"]
# Sort order of the statuses: compared rows first, then the rows with no JSON.
STATUSES = ["compared", "comparison missing", "stage failed"]
# Up to this many LAs, the output file name lists every LA slug.
MAX_LAS_IN_FILE_NAME = 3

# The numbers to read from each section of a comparison JSON, with their
# type. Each number becomes one column of the summary table.
JSON_NUMBERS_TO_READ = {
    "counts": {
        "rows_old": pl.Int64,
        "rows_new": pl.Int64,
        "rows_delta": pl.Int64,
        "uprns_old": pl.Int64,
        "uprns_new": pl.Int64,
        "uprns_delta": pl.Int64,
    },
    "uprn_churn": {
        "n_added": pl.Int64,
        "n_removed": pl.Int64,
        "n_retained": pl.Int64,
        "removed_share": pl.Float64,
        "added_share": pl.Float64,
        "n_null_old": pl.Int64,
        "n_null_new": pl.Int64,
    },
    "cluster_counts": {
        "clusters_old": pl.Int64,
        "clusters_new": pl.Int64,
        "clusters_delta": pl.Int64,
    },
    "total_area": {
        "area_m2_old": pl.Float64,
        "area_m2_new": pl.Float64,
        "area_m2_delta": pl.Float64,
    },
}
# The keys inside the JSON's uprns_missing_clusters key, with their type. That
# key holds one dict for the old release and one for the new release, e.g.
# {"old": {"uprns_missing": 292, ...}, "new": {"uprns_missing": 292, ...}}.
# So each key becomes two columns, e.g. uprns_missing_old and uprns_missing_new.
MISSING_CLUSTERS_NUMBERS_TO_READ = {
    "uprns_in": pl.Int64,
    "uprns_in_clusters": pl.Int64,
    "uprns_missing": pl.Int64,
    "missing_share": pl.Float64,
}
# A relative change is a count that changed, divided by an old count, e.g.
# 0.05 = 5%. It makes LAs of different sizes comparable. Every metric in
# max_relative_change is a relative change (see
# generate_list_tuple_relative_changes).
# For these metrics: |{metric}_delta| / {metric}_old.
RELATIVE_CHANGE_METRICS = ["rows", "uprns", "clusters", "area_m2"]
# UPRNs removed or added, divided by the old UPRN count. compare_versions
# gives them in this form, so they are used as they are.
UPRN_CHURN_METRICS = ["removed_share", "added_share"]
TECH_METRIC_PREFIX = "tech:"

# The columns of the summary table. They are fixed, so a run with only
# missing rows still has every column.
SUMMARY_SCHEMA = {
    "local_authority": pl.String,
    "stage": pl.String,
    "status": pl.String,
    "max_relative_change": pl.Float64,
    "max_relative_change_metric": pl.String,
    "schema_version": pl.Int64,
    "release_date_old": pl.String,
    "release_date_new": pl.String,
    "trigger": pl.String,
    **{
        number: dtype
        for numbers in JSON_NUMBERS_TO_READ.values()
        for number, dtype in numbers.items()
    },
    **{
        f"{key}_{version}": dtype
        for version in ("old", "new")
        for key, dtype in MISSING_CLUSTERS_NUMBERS_TO_READ.items()
    },
    "tech_counts": pl.List(
        pl.Struct(
            {
                "assigned_tech": pl.String,
                "n_old": pl.Int64,
                "n_new": pl.Int64,
                "n_delta": pl.Int64,
            }
        )
    ),
    "tolerance_warnings": pl.List(pl.String),
    "json_path": pl.String,
    "other_old_release_comparison_paths": pl.List(pl.String),
}


def load_list_dict_comparison_files(
    local_authority: str, release_date: str
) -> list[dict]:
    """
    Load all comparison JSON files for one LA release from S3.

    Args:
        local_authority (str): LA slug used in output paths (e.g. east_lothian)
        release_date (str): release date, YYYYMMDD

    Returns:
        list[dict]: one dict for each JSON file, with keys:
            - path (str): S3 path of the file
            - last_modified (datetime): S3 write time of the file
            - summary (dict): the file's content
    """
    comparisons_dir = COMPARISONS_DIR.format(
        local_authority=local_authority, release_date=release_date
    )
    fs = s3fs.S3FileSystem()
    try:
        s3_files = fs.ls(comparisons_dir, detail=True)
    except FileNotFoundError:
        # An LA with no comparison for the release has no compare_versions
        # folder.
        return []
    files = []
    for s3_file in s3_files:
        if not s3_file["name"].endswith(".json"):
            continue
        with fs.open(s3_file["name"]) as f:
            summary = json.load(f)
        files.append(
            {
                "path": f"s3://{s3_file['name']}",
                "last_modified": s3_file["LastModified"],
                "summary": summary,
            }
        )
    return files


def generate_list_tuple_relative_changes(row: dict) -> list[tuple[float, str, str]]:
    """
    List every relative change in one summary row.

    A relative change is a count that changed, divided by an old count,
    e.g. 0.05 means 5%. All metrics use this one rule, so their changes can
    be compared:

    - rows, uprns, clusters, area_m2 and the UPRNs of each tech: the change
      in the count, divided by the old count, e.g. 9,831 -> 9,833 UPRNs
      gives 2 / 9,831 = 0.0002
    - removed_share and added_share: the UPRNs removed or added, divided by
      the old UPRN count. compare_versions gives them in this form, e.g.
      0.01 when 1% of the old UPRNs were removed
    - uprns_missing: the change in UPRNs with no cluster, divided by the
      old UPRN count, e.g. 292 -> 7,040 of 58,674 gives 0.115

    A metric whose old count is 0 or null is not used, because a division
    by it has no meaning.

    Args:
        row (dict): one row of the summary table, as from
            `generate_dict_summary_row`

    Returns:
        list[tuple[float, str, str]]: one tuple for each metric with a value:
            the absolute relative change, the metric name and the name to
            show in the markdown, e.g. (0.0237, "rows", "rows") or
            (0.0605, "tech:Networked heat pump",
            "tech:Networked heat pump (29,800 -> 31,602)")
    """
    changes = []
    for metric in RELATIVE_CHANGE_METRICS:
        if row[f"{metric}_old"]:
            change = abs(row[f"{metric}_delta"]) / row[f"{metric}_old"]
            changes.append((change, metric, metric))
    for metric in UPRN_CHURN_METRICS:
        if row[metric] is not None:
            changes.append((abs(row[metric]), metric, metric))
    # Divided by the old UPRN count, not by the old missing count: the
    # missing count can be small, and a small divisor gives an unstable
    # ratio. A version is null when its add_features output is missing.
    missing_old, missing_new = row["uprns_missing_old"], row["uprns_missing_new"]
    if missing_old is not None and missing_new is not None and row["uprns_in_old"]:
        changes.append(
            (
                abs(missing_new - missing_old) / row["uprns_in_old"],
                "uprns_missing",
                f"uprns_missing ({missing_old:,} -> {missing_new:,})",
            )
        )
    for tech in row["tech_counts"] or []:
        if tech["n_old"]:
            metric = f"{TECH_METRIC_PREFIX}{tech['assigned_tech']}"
            changes.append(
                (
                    abs(tech["n_delta"]) / tech["n_old"],
                    metric,
                    f"{metric} ({tech['n_old']:,} -> {tech['n_new']:,})",
                )
            )
    return changes


def generate_dict_summary_row(summary: dict) -> dict:
    """
    Turn one comparison JSON into one row of the summary table.

    A JSON has only the keys that apply to its stage. The columns of the
    other keys are null.

    Args:
        summary (dict): content of one comparison JSON

    Returns:
        dict: one value for each column of `SUMMARY_SCHEMA` that a JSON
            gives, and, when the row has a change, max_relative_change and
            max_relative_change_metric
    """
    row = {
        "schema_version": summary["schema_version"],
        "release_date_old": summary["release_date_old"],
        "release_date_new": summary["release_date_new"],
        "trigger": summary["trigger"],
        "tech_counts": summary.get("tech_counts"),
        "tolerance_warnings": summary["tolerance_warnings"],
    }
    for section, numbers in JSON_NUMBERS_TO_READ.items():
        values = summary.get(section) or {}
        row.update({number: values.get(number) for number in numbers})
    missing_clusters = summary.get("uprns_missing_clusters") or {}
    for version in ("old", "new"):
        values = missing_clusters.get(version) or {}
        row.update(
            {
                f"{key}_{version}": values.get(key)
                for key in MISSING_CLUSTERS_NUMBERS_TO_READ
            }
        )
    changes = generate_list_tuple_relative_changes(row=row)
    if changes:
        # On a tie (e.g. all 0), max() keeps the first metric in the list, so
        # max_relative_change_metric names only that one. No metric is removed
        # from the row, and the markdown names all tied metrics (see
        # _generate_str_metric_field).
        change, metric, _ = max(changes, key=lambda item: item[0])
        row["max_relative_change"] = change
        row["max_relative_change_metric"] = metric
    return row


def generate_list_dict_la_summary_rows(
    local_authority: str, release_date: str, comparison_files: list[dict]
) -> list[dict]:
    """
    Make the summary rows of one LA, one for each stage.

    When a stage has more than one JSON, the one written last to S3 is used.
    A stage with no JSON is checked for its output on S3.

    Args:
        local_authority (str): LA slug used in output paths
        release_date (str): release date, YYYYMMDD
        comparison_files (list[dict]): the LA's JSON files, as from
            `load_list_dict_comparison_files`, with keys: path, last_modified
            and summary

    Returns:
        list[dict]: one row for each stage, with the columns of
            `SUMMARY_SCHEMA`

    Raises:
        ValueError: if a JSON used has a schema_version other than
            `SUMMARY_SCHEMA_VERSION`
    """
    rows = []
    for stage in STAGES:
        # The stage's JSON files, newest first. The file name holds both
        # release dates, so a stage gets a second JSON only when the release
        # is compared again with a different older release.
        stage_files = sorted(
            (file for file in comparison_files if file["summary"]["stage"] == stage),
            key=lambda file: file["last_modified"],
            reverse=True,
        )
        row = {
            "local_authority": local_authority,
            "stage": stage,
            "other_old_release_comparison_paths": [
                file["path"] for file in stage_files[1:]
            ],
        }
        if stage_files:
            newest = stage_files[0]
            # The version comes from compare_versions, so a new JSON layout
            # stops the run here and does not give empty columns.
            if newest["summary"]["schema_version"] != SUMMARY_SCHEMA_VERSION:
                raise ValueError(
                    f"{newest['path']} has schema_version "
                    f"{newest['summary']['schema_version']}, but this script reads "
                    f"version {SUMMARY_SCHEMA_VERSION} only."
                )
            # A JSON exists, so the stage is compared. compare_versions writes
            # no JSON when there is no older release to compare with.
            row["status"] = "compared"
            row["json_path"] = newest["path"]
            row.update(generate_dict_summary_row(summary=newest["summary"]))
        else:
            # With check_exists, the path function raises when the stage has
            # no output for the release.
            try:
                compare_versions.get_str_stage_output_path(
                    stage=stage,
                    local_authority=local_authority,
                    release_date=release_date,
                    check_exists=True,
                )
                row["status"] = "comparison missing"
            except FileNotFoundError:
                row["status"] = "stage failed"
        rows.append(row)
    return rows


def generate_df_comparison_summary(rows: list[dict]) -> pl.DataFrame:
    """
    Make the summary table, sorted by the largest relative change.

    Compared rows come first, largest change first. Rows with no JSON come
    after them.

    Args:
        rows (list[dict]): summary rows, as from `generate_list_dict_la_summary_rows`

    Returns:
        pl.DataFrame: one row for each LA and stage, with the columns of
            `SUMMARY_SCHEMA`
    """
    # An Enum sorts in the order of its categories, so statuses and stages
    # sort in list order, not alphabetically.
    return pl.DataFrame(rows, schema=SUMMARY_SCHEMA).sort(
        [
            pl.col("status").cast(pl.Enum(STATUSES)),
            "max_relative_change",
            "local_authority",
            pl.col("stage").cast(pl.Enum(STAGES)),
        ],
        descending=[False, True, False, False],
        nulls_last=True,
    )


def get_str_summary_scope(la_slugs: list[str], is_gb: bool) -> str:
    """
    Name the LAs a summary covers, for its file names.

    Args:
        la_slugs (list[str]): slugs of the LAs in the summary
        is_gb (bool): True when the summary covers the full GB list

    Returns:
        str: "gb", or the sorted slugs joined with "__" for up to
            `MAX_LAS_IN_FILE_NAME` LAs, or "{n}_las_{first}_to_{last}",
            where n is the number of LAs
    """
    if is_gb:
        return "gb"
    slugs = sorted(la_slugs)
    if len(slugs) <= MAX_LAS_IN_FILE_NAME:
        return "__".join(slugs)
    return f"{len(slugs)}_las_{slugs[0]}_to_{slugs[-1]}"


def _generate_str_metric_group(labels: list[str]) -> str:
    """
    Name the metrics of one group: the metrics with the same relative change.

    Args:
        labels (list[str]): names of the metrics in the group

    Returns:
        str: e.g. "area_m2" for one metric, or "rows, clusters (same change)"
            for more than one
    """
    names = ", ".join(labels)
    return f"{names} (same change)" if len(labels) > 1 else names


def _generate_str_metric_field(row: dict, min_relative_change: float) -> str:
    """
    Make the "metric" field of one row in the "Top changes" table.

    The field names the metric with the largest relative change. After
    "also", it names each other metric with a relative change of
    `min_relative_change` or more, so a large change is not hidden.
    Metrics with the same relative change are named together, e.g.
    "rows, clusters (same change)" in the cluster stage, where one row is
    one cluster.

    Args:
        row (dict): one compared row of the summary table (one LA and stage)
        min_relative_change (float): relative change (0.01 = 1%) at or over
            which a metric other than the largest is also named

    Returns:
        str: e.g. "rows, clusters (same change); also area_m2 4%" (rows and
            clusters have the largest relative change, and area_m2 has 4%),
            or "no change" when every relative change is 0
    """
    if row["max_relative_change"] == 0:
        return "no change"
    # Step 1: metrics with the same relative change go into one group, e.g.
    # {0.05: ["rows", "clusters"], 0.04: ["area_m2"]}. All of them are
    # kept, so a metric that is equal only by chance is still named.
    labels_by_change = {}
    for change, _, label in generate_list_tuple_relative_changes(row=row):
        labels_by_change.setdefault(change, []).append(label)
    # Step 2: put the groups in order, largest relative change first, e.g.
    # [(0.05, ["rows", "clusters"]), (0.04, ["area_m2"])].
    groups = sorted(labels_by_change.items(), reverse=True)
    # Step 3: the text starts with the metrics of the first group, e.g.
    # "rows, clusters (same change)".
    _, largest_labels = groups[0]
    field = _generate_str_metric_group(labels=largest_labels)
    # Step 4: each other group at or over the limit goes after "also", with
    # its relative change, e.g.
    # "rows, clusters (same change); also area_m2 4%". A semicolon comes
    # between these groups, because a group can have commas in it.
    also = [
        f"{_generate_str_metric_group(labels=labels)} {change * 100:.3g}%"
        for change, labels in groups[1:]
        if change >= min_relative_change
    ]
    if also:
        field += "; also " + "; ".join(also)
    return field


def generate_str_summary_markdown(
    df_summary: pl.DataFrame,
    release_date: str,
    la_slugs: list[str],
    n_top_changes: int,
    min_relative_change: float,
) -> str:
    """
    Write the summary table as a short markdown report for people.

    The "Top changes" section lists every compared row with a relative
    change of `min_relative_change` or more. If fewer rows than
    `n_top_changes` reach it, the rows with the next largest relative
    changes are added until there are `n_top_changes` rows. E.g. with 1% and
    10: if 671 rows have a relative change of 1% or more, it lists 671 rows.
    If 3 rows do, it lists 10.

    Args:
        df_summary (pl.DataFrame): summary table, as from
            `generate_df_comparison_summary`
        release_date (str): release date, YYYYMMDD
        la_slugs (list[str]): slugs of every LA in the run
        n_top_changes (int): minimum number of rows in "Top changes"
        min_relative_change (float): relative change (0.01 = 1%) at or over
            which a row is always in "Top changes"

    Returns:
        str: the markdown report
    """
    lines = [
        f"# Comparison summary: release {release_date}",
        "",
        f"LAs in this summary ({len(la_slugs)}): {', '.join(sorted(la_slugs))}",
        "",
        "This report shows parts of the summary table. The full table is the",
        ".parquet file with the same name, in the same folder as this file.",
        "One row of the table is one LA and one stage, with a status: compared,",
        "comparison missing or stage failed. Compared rows come first, sorted by",
        "max_relative_change, largest first. The other rows come after them.",
        "",
        "## Run health",
        "",
        "Each row counts the LAs with each status for one stage. The all row",
        "counts all stages together.",
        "",
        "compared: a comparison JSON exists. comparison missing: the stage",
        "output exists, but no comparison JSON. stage failed: the stage has no",
        "output for this release.",
        "",
        f"| stage | {' | '.join(f'n LAs {status}' for status in STATUSES)} |",
        f"|---|{'---|' * len(STATUSES)}",
    ]
    # One table row for each stage, then an "all" row for all stages together.
    # Each row counts the LAs with each status. Each LA has one status for each
    # stage, so a row adds up to the number of LAs. E.g. with 2 LAs:
    # | stage | n LAs compared | n LAs comparison missing | n LAs stage failed |
    # | uprns | 1              | 0                        | 1                  |
    for stage, df_stage in [
        *((stage, df_summary.filter(pl.col("stage") == stage)) for stage in STAGES),
        ("all", df_summary),
    ]:
        counts = [str((df_stage["status"] == status).sum()) for status in STATUSES]
        lines.append(f"| {stage} | {' | '.join(counts)} |")

    df_missing = df_summary.filter(pl.col("status") != "compared")
    lines += [
        "",
        "## Rows with no comparison",
        "",
        "Each LA and stage that is not compared, with its status.",
        "",
    ]
    if df_missing.is_empty():
        lines.append("None.")
    else:
        lines += ["| LA | stage | status |", "|---|---|---|"]
        lines += [
            f"| {row['local_authority']} | {row['stage']} | {row['status']} |"
            for row in df_missing.iter_rows(named=True)
        ]

    warnings = [
        f"- {row['local_authority']} {row['stage']}: {warning}"
        for row in df_summary.iter_rows(named=True)
        for warning in row["tolerance_warnings"] or []
    ]
    lines += [
        "",
        "## Tolerance warnings",
        "",
        "The UPRN churn warnings of each comparison: a removed or added share",
        "of UPRNs over its tolerance for the run's trigger.",
        "",
        *(warnings or ["None."]),
    ]

    other_paths = [
        f"- {path}"
        for paths in df_summary["other_old_release_comparison_paths"]
        for path in paths
    ]
    lines += [
        "",
        "## Comparisons with another older release (not used)",
        "",
        "A stage has more than one JSON when the release was compared with more",
        "than one older release. The summary uses the JSON written last, and",
        "lists the others here.",
        "",
        *(other_paths or ["None: each LA and stage has one JSON or none."]),
    ]

    df_compared = df_summary.filter(pl.col("status") == "compared")
    # The rows are sorted by max_relative_change, so the rows over the limit
    # are the first n_over rows.
    n_over = (df_compared["max_relative_change"] >= min_relative_change).sum()
    df_top = df_compared.head(max(n_top_changes, n_over))
    intro = (
        f"{n_over} compared rows have a relative change of "
        f"{min_relative_change * 100:.3g}% or more since the older release. "
        "All are listed."
    )
    if n_over < n_top_changes:
        intro += (
            " The rows with the next largest relative changes are also "
            f"listed, up to {n_top_changes} rows in all."
        )
    lines += [
        "",
        "## Top changes",
        "",
        intro,
        "",
        "change: the largest relative change of the row. A relative change is",
        "a count that changed, divided by an old count, e.g. 2 more UPRNs of",
        "9,831 is 0.02%. metric: the metric of that change, then each other",
        "metric at or over the limit after also.",
        '"rows, clusters (same change)" means that rows and clusters have the',
        "same relative change. report: the comparison report of the LA and",
        "stage.",
        "",
        "| LA | stage | releases | change | metric | report |",
        "|---|---|---|---|---|---|",
    ]
    for row in df_top.iter_rows(named=True):
        if row["max_relative_change"] is None:
            change = metric = "-"
        else:
            # Significant figures, not fixed decimals, so a small real change
            # (e.g. 4 of 87,822 UPRNs) does not show as 0.
            change = f"{row['max_relative_change'] * 100:.3g}%"
            metric = _generate_str_metric_field(
                row=row, min_relative_change=min_relative_change
            )
        report_path = row["json_path"].removesuffix(".json") + ".md"
        lines.append(
            f"| {row['local_authority']} | {row['stage']} | "
            f"{row['release_date_old']} -> {row['release_date_new']} | "
            f"{change} | {metric} | {report_path} |"
        )
    return "\n".join(lines) + "\n"


def parse_arguments() -> argparse.Namespace:
    """
    Parse CLI arguments.

    Returns:
        argparse.Namespace: parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Summarise the comparison JSON files of one release."
    )
    parser.add_argument(
        "--release_date",
        required=True,
        help="Release date of the comparisons, YYYYMMDD.",
    )
    parser.add_argument(
        "--local_authorities",
        nargs="+",
        required=True,
        help="LA names (case insensitive), or GB for every LA in GB.",
    )
    parser.add_argument(
        "--report_dir",
        default=str(PROJECT_DIR / "outputs" / "comparisons"),
        help="Directory the parquet and markdown files are written to.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Also upload the parquet and markdown files to the release's summary folder on S3.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_arguments()
    release_date = save_utils.get_str_release_date(args.release_date)
    # Stops on a name that is not an LA, so a typo is not reported as
    # "stage failed". It gives None for GB, in upper or lower case.
    resolved_la_names = local_authority.resolve_list_la_names(
        la_names=args.local_authorities
    )
    is_gb = resolved_la_names is None
    # The same GB list as orbit_pipeline.py, so a summary expects the LAs a GB
    # run starts.
    la_names = (
        local_authority.load_list_la_names(nation="GB") if is_gb else resolved_la_names
    )
    la_slugs = sorted({local_authority.make_str_slug(name) for name in la_names})

    rows = []
    for la_slug in la_slugs:
        logging.info("Reading comparisons for %s", la_slug)
        rows += generate_list_dict_la_summary_rows(
            local_authority=la_slug,
            release_date=release_date,
            comparison_files=load_list_dict_comparison_files(
                local_authority=la_slug, release_date=release_date
            ),
        )
    df_summary = generate_df_comparison_summary(rows=rows)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    file_stem = (
        f"comparison_summary_{get_str_summary_scope(la_slugs=la_slugs, is_gb=is_gb)}"
    )
    parquet_path = report_dir / f"{file_stem}.parquet"
    markdown_path = report_dir / f"{file_stem}.md"
    df_summary.write_parquet(parquet_path)
    markdown_path.write_text(
        generate_str_summary_markdown(
            df_summary=df_summary,
            release_date=release_date,
            la_slugs=la_slugs,
            n_top_changes=N_TOP_CHANGES,
            min_relative_change=MIN_RELATIVE_CHANGE,
        )
    )
    logging.info("Summary written to %s and %s", parquet_path, markdown_path)
    if args.save:
        bucket, key_dir = (
            SUMMARY_DIR.format(release_date=release_date)
            .removeprefix("s3://")
            .split("/", 1)
        )
        for path in [parquet_path, markdown_path]:
            # The files go straight into the summary folder, with no subfolder.
            # upload_file_to_s3 requires a subfolder, so we pass an empty one.
            save_utils.upload_file_to_s3(
                local_file_path=str(path),
                s3_bucket=bucket,
                s3_key_dir=key_dir,
                filename=path.name,
                subfolder="",
            )
    for status, n_rows in (
        df_summary.group_by("status").len().sort("status").iter_rows()
    ):
        logging.info("%s: %d rows", status, n_rows)
