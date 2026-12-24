"""
Unit tests for functions in compute_contextual_features.py
"""

import geopandas as gpd
import numpy as np
import polars as pl
import pytest
from shapely.geometry import Point

from asf_heat_pump_suitability import config
from asf_heat_pump_suitability.pipeline.run.compute_contextual_features import (
    create_json_contextual_features_metadata,
    extend_df_contextual_features,
    extend_gdf_logic_trace,
)

TECH_TYPES = config["constant"]["tech_types"]
COMMUNAL_ORIGIN = config["constant"]["communal_origin"]
ANCHOR_LOAD_COL = f"within_{config['constant']['anchor_radius']}m_from_anchor_load"
COASTLINE_COL = f"within_{config['constant']['coastline']['distance_from_coastline_threshold_m']}m_coastline"


@pytest.fixture(scope="module")
def clusters_gdf():
    """
    Generate one cluster per logic-trace branch, including: each communal origin with and without
    DHN potential, the non-communal techs with and without DHN potential, and one
    unexpected combination.
    """
    rows = [
        # (cluster_id, assigned_tech, communal_origin, in_hn_zone, in_city_centre)
        (
            "C01",
            TECH_TYPES["communal"],
            COMMUNAL_ORIGIN["anchor_proximity"],
            "Yes",
            "No",
        ),
        (
            "C02",
            TECH_TYPES["communal"],
            COMMUNAL_ORIGIN["anchor_proximity"],
            "No",
            "No",
        ),
        ("C03", TECH_TYPES["communal"], COMMUNAL_ORIGIN["block_of_flats"], "No", "Yes"),
        ("C04", TECH_TYPES["communal"], COMMUNAL_ORIGIN["block_of_flats"], "No", "No"),
        ("C05", TECH_TYPES["networked"], None, "Yes", "No"),
        ("C06", TECH_TYPES["networked"], None, "No", "No"),
        ("C07", TECH_TYPES["individual_or_networked"], None, "No", "Yes"),
        ("C08", TECH_TYPES["individual_or_networked"], None, "No", "No"),
        ("C09", TECH_TYPES["individual"], None, "Yes", "No"),
        ("C10", TECH_TYPES["individual"], None, "No", "No"),
        ("C11", "Unexpected combination", None, "No", "No"),
    ]
    return gpd.GeoDataFrame(
        {
            "cluster_id": [row[0] for row in rows],
            "assigned_tech": [row[1] for row in rows],
            "communal_origin": [row[2] for row in rows],
            "in_hn_zone": [row[3] for row in rows],
            "in_city_centre": [row[4] for row in rows],
        },
        # Points stand in for the cluster polygons: this test does not check geometry
        geometry=[Point(400000 + i, 400000) for i in range(len(rows))],
        crs="EPSG:27700",
    )


class TestExtendDfContextualFeatures:
    """Tests for `extend_df_contextual_features`."""

    @pytest.fixture(scope="class")
    def clusters_df(self):
        """One row for each cluster, with each value of the anchor load flag."""
        return pl.DataFrame(
            {"cluster_id": ["C1", "C2", "C3"], ANCHOR_LOAD_COL: [True, False, None]}
        )

    @pytest.fixture(scope="class")
    def uprns_df(self):
        """Seven UPRNs in three clusters, with the dtypes and text of the real UPRN output.

        C1 has known and null values, C2 has nulls in most columns, and C3 has one UPRN
        with no nulls.
        """
        # Values are in cluster order: four for C1, two for C2, one for C3. Long lists are
        # split after C1.
        return pl.DataFrame(
            {
                "UPRN": [1, 2, 3, 4, 5, 6, 7],
                "cluster_id": ["C1", "C1", "C1", "C1", "C2", "C2", "C3"],
                "in_listed_building": [True, False, False, False, False, False, False],
                "has_solar_pv": [True, False, None, None, None, None, True],
                # C1 has a null and no `True`
                "off_gas": [False, False, False, None, False, False, True],
                "ENERGY_CONSUMPTION_CURRENT": [100, 200, None, 400, None, None, 150],
                "max_contiguous_outdoor_space_area_m2": [10, None, 20, 60]
                + [None, None, 50],
                COASTLINE_COL: [True, False, False, False, False, False, True],
                "in_protected_area": [False, False, False, False, True, False, False],
                "ATTACHMENT": ["Mid-Terrace", "Mid-Terrace", "Flat", None]
                + [None, None, "Detached"],
                "TENURE": ["owner-occupied", "rental (social)", None, None]
                + [None, None, "rental (private)"],
                # A few real EPC records have the text "NULL" as the rating
                "CURRENT_ENERGY_RATING": ["D", "NULL", None, None, None, None, "C"],
            },
            # Polars would read these whole numbers as integers, but the real output has decimals
            schema_overrides={
                "ENERGY_CONSUMPTION_CURRENT": pl.Float32,
                "max_contiguous_outdoor_space_area_m2": pl.Float64,
            },
        )

    @pytest.fixture(scope="class")
    def features(self, clusters_df, uprns_df):
        """Run the function once and return each cluster's row as a dict, keyed by cluster ID."""
        result_df = extend_df_contextual_features(
            clusters_df=clusters_df, uprns_df=uprns_df
        )
        return {row["cluster_id"]: row for row in result_df.to_dicts()}

    def test_null_flags_are_counted_as_missing(self, features):
        """Flag counts ignore nulls, and a second column counts the nulls."""
        expected_true_counts = {
            "n_uprns_in_listed_building": {"C1": 1, "C2": 0, "C3": 0},
            "n_uprns_solar_pv": {"C1": 1, "C2": 0, "C3": 1},
            "n_uprns_off_gas": {"C1": 0, "C2": 0, "C3": 1},
            "n_uprns_in_protected_area": {"C1": 0, "C2": 1, "C3": 0},
            "n_uprns_within_1500m_of_coastline": {"C1": 1, "C2": 0, "C3": 1},
        }
        for col, expected in expected_true_counts.items():
            counts = {cluster: row[col] for cluster, row in features.items()}
            assert (
                counts == expected
            ), f"`{col}` must count only `True` flags, and be 0 (not null) when there are none"

        expected_missing_counts = {
            "n_uprns_missing_solar_pv_flag": {"C1": 2, "C2": 2, "C3": 0},
            "n_uprns_missing_off_gas_flag": {"C1": 1, "C2": 0, "C3": 0},
        }
        for col, expected in expected_missing_counts.items():
            counts = {cluster: row[col] for cluster, row in features.items()}
            assert counts == expected, f"`{col}` must count each null flag"

    def test_unknown_categories_go_to_one_column(self, features):
        """Null categories and the text "NULL" go to `*_unknown`. Each category's counts add up to `n_UPRNs`."""
        c1 = features["C1"]
        tenure_counts = {
            col: value for col, value in c1.items() if col.startswith("tenure_")
        }
        assert tenure_counts == {
            "tenure_owner_occupied": 1,
            "tenure_rental_(social)": 1,
            "tenure_rental_(private)": 0,
            "tenure_unknown": 2,
        }, "null tenures must go to `tenure_unknown`, and each known tenure to its own column"

        assert (
            c1["current_energy_rating_unknown"] == 3
        ), "the text `NULL` must go to `current_energy_rating_unknown` with the null ratings"

        for cluster, n_uprns in {"C1": 4, "C2": 2, "C3": 1}.items():
            row = features[cluster]
            assert row["n_UPRNs"] == n_uprns, f"{cluster} must count all its UPRNs"
            for prefix in ["attachment_", "tenure_", "current_energy_rating_"]:
                total = sum(
                    value for col, value in row.items() if col.startswith(prefix)
                )
                assert (
                    total == n_uprns
                ), f"the `{prefix}*` counts of {cluster} must add up to its number of UPRNs"

    def test_labels_are_yes_no_unknown(self, features):
        """One `True` UPRN makes an area label "Yes"; a null anchor load flag gives "Unknown"."""
        expected_labels = {
            COASTLINE_COL: {"C1": "Yes", "C2": "No", "C3": "Yes"},
            "in_protected_area": {"C1": "No", "C2": "Yes", "C3": "No"},
            ANCHOR_LOAD_COL: {"C1": "Yes", "C2": "No", "C3": "Unknown"},
        }
        for col, expected in expected_labels.items():
            labels = {cluster: row[col] for cluster, row in features.items()}
            assert (
                labels == expected
            ), f"`{col}` must show the correct label for each cluster"

    def test_percentages_and_medians_agree_with_counts(self, features):
        """Percentages use all UPRNs in the cluster, and medians ignore nulls."""
        c1_percentages = {
            col: value
            for col, value in features["C1"].items()
            if col.startswith("perc_")
        }
        # C1 has 4 UPRNs, so each UPRN is 25%
        assert c1_percentages == pytest.approx(
            {
                "perc_tenure_owner_occupied": 25,
                "perc_tenure_rental_(social)": 25,
                "perc_tenure_rental_(private)": 0,
                "perc_tenure_unknown": 50,
                "perc_uprns_solar_pv": 25,
                "perc_uprns_missing_solar_pv_flag": 50,
                "perc_uprns_off_gas": 0,
                "perc_uprns_missing_off_gas_flag": 25,
            }
        ), "each percentage must be the count divided by all 4 UPRNs in C1"
        for cluster, row in features.items():
            total = sum(
                value for col, value in row.items() if col.startswith("perc_tenure_")
            )
            assert total == pytest.approx(
                100
            ), f"the tenure percentages of {cluster} must sum to 100"

        # The nulls in C1 would change these medians if the function read them as 0
        expected_medians = {
            "median_estimated_energy_consumption_12_months_kwh_per_m2": {
                "C1": 200,
                "C2": None,
                "C3": 150,
            },
            "median_outdoor_space_m2": {"C1": 20, "C2": None, "C3": 50},
        }
        for col, expected in expected_medians.items():
            medians = {cluster: row[col] for cluster, row in features.items()}
            assert (
                medians == expected
            ), f"`{col}` must ignore nulls, and be null when all values are null"


class TestExtendGdfLogicTrace:
    """Tests for `extend_gdf_logic_trace`."""

    @pytest.fixture(scope="class")
    def traces(self, clusters_gdf):
        """Run the function once and index the traces by cluster ID."""
        result_gdf = extend_gdf_logic_trace(clusters_gdf)
        return result_gdf.set_index("cluster_id")["logic_trace"]

    def test_every_cluster_gets_a_trace(self, traces):
        """Every matched cluster gets a trace; only the unmatched tech gets the default."""
        default = "Not accounted for in logic trace."
        matched = traces.drop("C11")
        assert (
            matched != default
        ).all(), "every cluster covered by a rule must get a real trace"
        assert (
            traces["C11"] == default
        ), "a cluster no rule matches must get the default trace"

    def test_communal_traces_keyed_on_origin(self, traces):
        """Communal traces explain only their own origin: anchor clusters mention the
        anchor load and not flats; flats clusters mention flats and not the anchor."""
        for cluster in ["C01", "C02"]:
            assert (
                "anchor load" in traces[cluster]
            ), f"anchor-origin cluster {cluster} must mention the anchor load"
            assert (
                "blocks of flats" not in traces[cluster]
            ), f"anchor-origin cluster {cluster} must not mention blocks of flats"
        for cluster in ["C03", "C04"]:
            assert (
                "blocks of flats" in traces[cluster]
            ), f"flats-origin cluster {cluster} must mention blocks of flats"
            assert (
                "anchor load" not in traces[cluster]
            ), f"flats-origin cluster {cluster} must not mention the anchor load"

    def test_dhn_potential_reflected_in_trace(self, traces):
        """Clusters in a DHN-potential area mention it; others do not."""
        dhn_clusters = ["C01", "C03", "C05", "C07", "C09"]
        no_dhn_clusters = ["C02", "C04", "C06", "C08", "C10"]
        for cluster in dhn_clusters:
            assert (
                "potential" in traces[cluster]
            ), f"cluster {cluster} in a DHN-potential area must mention the potential"
        for cluster in no_dhn_clusters:
            assert (
                "potential" not in traces[cluster]
            ), f"cluster {cluster} outside DHN-potential areas must not mention it"


class TestCreateJsonContextualFeaturesMetadata:
    """Tests for `create_json_contextual_features_metadata`."""

    @pytest.fixture(scope="class")
    def geojson(self):
        """Run the function once on two clusters, one anchor load, one ward and one heat network area, in EPSG:4326.

        `reassigning_anchor_load_ids` cells are numpy arrays, as geoparquet returns list columns.
        """
        # Points keep the fixture simple; the real layers are polygons, not point locations
        clusters_gdf = gpd.GeoDataFrame(
            {
                "cluster_id": ["C01", "C02"],
                "assigned_tech": [TECH_TYPES["communal"], TECH_TYPES["individual"]],
                "communal_origin": [COMMUNAL_ORIGIN["anchor_proximity"], None],
                "reassigning_anchor_load_ids": [
                    np.array(["A1", "A2"], dtype=object),
                    None,
                ],
            },
            geometry=[Point(-4.14, 50.37), Point(-4.13, 50.37)],
            crs="EPSG:4326",
        )
        anchors_gdf = gpd.GeoDataFrame(
            {"anchor_load_id": ["A1"]}, geometry=[Point(-4.15, 50.37)], crs="EPSG:4326"
        )
        wards_gdf = gpd.GeoDataFrame(geometry=[Point(-4.16, 50.37)], crs="EPSG:4326")
        hn_potential_gdf = gpd.GeoDataFrame(
            {"source_annotation": ["City centre areas"]},
            geometry=[Point(-4.17, 50.37)],
            crs="EPSG:4326",
        )
        return create_json_contextual_features_metadata(
            clusters_with_contextual_features_gdf=clusters_gdf,
            local_authorities="Plymouth",
            release_date="20260901",
            optional_data_layers={
                "anchor_loads": anchors_gdf,
                "ward_boundaries": wards_gdf,
                "areas_of_district_heat_network_potential": hn_potential_gdf,
            },
        )

    @pytest.fixture(scope="class")
    def features_by_layer(self, geojson):
        """Group feature properties by layer."""
        grouped = {}
        for feature in geojson["features"]:
            grouped.setdefault(feature["properties"]["layer"], []).append(
                feature["properties"]
            )
        return grouped

    def test_cluster_features_carry_anchor_id_list(self, geojson, features_by_layer):
        """Anchor-load origin clusters carry a JSON array of anchor IDs; other clusters carry null; the metadata describes it."""
        clusters = {
            props["cluster_id"]: props
            for props in features_by_layer["clusters_with_contextual_features"]
        }
        assert clusters["C01"]["reassigning_anchor_load_ids"] == [
            "A1",
            "A2",
        ], "an anchor-load origin cluster must serialise its anchor IDs as a JSON array"
        assert (
            clusters["C02"]["reassigning_anchor_load_ids"] is None
        ), "a cluster with no linked anchor loads must serialise a null reassigning_anchor_load_ids"
        assert set(clusters["C01"]) == {
            "cluster_id",
            "assigned_tech",
            "communal_origin",
            "reassigning_anchor_load_ids",
            "layer",
        }, "existing cluster properties must pass through unchanged"
        assert (
            "reassigning_anchor_load_ids"
            in geojson["metadata"]["Variable names and descriptions"][
                "clusters_with_contextual_features"
            ]
        ), "the geojson metadata must describe `reassigning_anchor_load_ids` under the cluster layer"

    def test_anchor_features_carry_anchor_id(self, geojson, features_by_layer):
        """Anchor-load features keep their anchor_load_id and are tagged with the layer name."""
        assert features_by_layer["anchor_loads"] == [
            {"anchor_load_id": "A1", "layer": "anchor_loads"}
        ], "each anchor-load feature must carry its anchor_load_id and layer tag"
        anchor_geometries = [
            feature["geometry"]
            for feature in geojson["features"]
            if feature["properties"]["layer"] == "anchor_loads"
        ]
        assert anchor_geometries == [
            {"type": "Point", "coordinates": [-4.15, 50.37]}
        ], "each anchor-load feature must carry its geometry"
        assert (
            "anchor_load_id"
            in geojson["metadata"]["Variable names and descriptions"]["anchor_loads"]
        ), "the geojson metadata must describe `anchor_load_id` under the anchor_loads layer"

    def test_metadata_describes_each_layers_properties(
        self, geojson, features_by_layer
    ):
        """Every feature property, and the geometry, is described under the feature's own layer."""
        descriptions = geojson["metadata"]["Variable names and descriptions"]
        assert set(descriptions) == set(
            features_by_layer
        ), "the metadata must have one group of descriptions for each layer in the geojson, and no other groups"
        for layer, features in features_by_layer.items():
            properties = {key for props in features for key in props} - {"layer"}
            undescribed = properties - set(descriptions[layer])
            assert (
                not undescribed
            ), f"properties {undescribed} on `{layer}` features must be described under the `{layer}` group"
            assert (
                "geometry" in descriptions[layer]
            ), f"the `{layer}` group must describe its geometry"
