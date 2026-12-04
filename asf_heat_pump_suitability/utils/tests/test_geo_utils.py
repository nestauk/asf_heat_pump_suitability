"""
Unit tests for functions in geo_utils.py

Run:
pytest asf_heat_pump_suitability/utils/tests/test_geo_utils.py
"""

import geopandas as gpd
import pandas as pd
import polars as pl
import pytest
from shapely.geometry import Polygon, box

from asf_heat_pump_suitability.pipeline.run.optimise_inputs import (
    assign_df_grid_squares,
)
from asf_heat_pump_suitability.utils.geo_utils import generate_df_exploded_envelope


@pytest.fixture(scope="module")
def gs_lookup():
    """Grid square lookup for the 100km tiles either side of easting 100,000 m."""
    return pl.DataFrame(
        {
            "easting_100km": [0, 1],
            "northing_100km": [0, 0],
            "grid_square": ["SV", "SW"],
        }
    ).with_columns(pl.col(["easting_100km", "northing_100km"]).cast(pl.Int32))


def _get_set_corner_coordinates(
    df: pd.DataFrame, id_value: str, id_col: str = "osm_id"
) -> set:
    """
    Return the set of (x, y) points for one ID in an exploded envelope dataframe.

    Args:
        df (pd.DataFrame): exploded envelope of point coordinates
        id_value (str): ID to return coordinates for
        id_col (str): name of ID column

    Returns:
        set: x, y points for one ID
    """
    rows = df[df[id_col] == id_value]
    return set(zip(rows["x"], rows["y"]))


class TestGenerateDfExplodedEnvelope:
    """Tests for `generate_df_exploded_envelope`."""

    def test_shared_corner_keeps_four_corners_per_building(self):
        """Test two buildings that touch at a corner each keep all four of their envelope corners."""
        gdf = gpd.GeoDataFrame(
            {"osm_id": ["a", "b"]},
            geometry=[box(0, 0, 10, 10), box(10, 10, 20, 20)],
            crs="EPSG:27700",
        )
        result_df = generate_df_exploded_envelope(gdf=gdf, id_col="osm_id")

        assert _get_set_corner_coordinates(result_df, "a") == {
            (0, 0),
            (10, 0),
            (10, 10),
            (0, 10),
        }
        assert _get_set_corner_coordinates(result_df, "b") == {
            (10, 10),
            (20, 10),
            (20, 20),
            (10, 20),
        }, "Envelope coordinates shared by two buildings should appear in both exploded envelopes"

    def test_irregular_polygons_get_four_coordinate_pairs(self):
        """Test each polygon is exploded into four coordinate pairs even if they are irregularly shaped."""
        l_shape = Polygon([(0, 0), (20, 0), (20, 5), (5, 5), (5, 30), (0, 30)])
        triangle = Polygon([(100, 100), (120, 100), (110, 130)])
        gdf = gpd.GeoDataFrame(
            {"osm_id": ["c", "d"]},
            geometry=[l_shape, triangle],
            crs="EPSG:27700",
        )
        result_df = generate_df_exploded_envelope(gdf=gdf, id_col="osm_id")

        assert result_df["osm_id"].value_counts().to_dict() == {
            "c": 4,
            "d": 4,
        }, "Each polygon must have 4 envelope corners"
        assert _get_set_corner_coordinates(result_df, "c") == {
            (0, 0),
            (20, 0),
            (20, 30),
            (0, 30),
        }
        assert _get_set_corner_coordinates(result_df, "d") == {
            (100, 100),
            (120, 100),
            (120, 130),
            (100, 130),
        }

    def test_ids_assigned_by_index(self):
        """Test each coordinate pair gets the ID of the polygon it came from."""
        gdf = gpd.GeoDataFrame(
            {"osm_id": ["a", "b", "c"]},
            geometry=[box(0, 0, 1, 1), box(10, 10, 11, 11), box(20, 20, 21, 21)],
            # Create out-of-order, non-zero index
            index=[10, 5, 7],
            crs="EPSG:27700",
        )
        result_df = generate_df_exploded_envelope(gdf=gdf, id_col="osm_id")

        assert _get_set_corner_coordinates(result_df, "a") == {
            (0, 0),
            (1, 0),
            (1, 1),
            (0, 1),
        }
        assert _get_set_corner_coordinates(result_df, "b") == {
            (10, 10),
            (11, 10),
            (11, 11),
            (10, 11),
        }
        assert _get_set_corner_coordinates(result_df, "c") == {
            (20, 20),
            (21, 20),
            (21, 21),
            (20, 21),
        }


class TestExplodedEnvelopeGridSquares:
    """Integration test of `generate_df_exploded_envelope` with `assign_df_grid_squares`."""

    def test_building_crossing_grid_boundary_appears_in_both_squares(self, gs_lookup):
        """Test a building whose bounds cross a grid square boundary is in both grid squares, and one that does not is
        in one."""
        gdf = gpd.GeoDataFrame(
            {"osm_id": ["straddles", "west_only"]},
            geometry=[box(99990, 10000, 100010, 10010), box(1000, 1000, 1010, 1010)],
            crs="EPSG:27700",
        )
        bounds_df = pl.from_pandas(
            generate_df_exploded_envelope(gdf=gdf, id_col="osm_id")
        )
        result_df = assign_df_grid_squares(
            bounds_df, x_col="x", y_col="y", gs_lookup=gs_lookup
        ).unique(subset=["osm_id", "grid_square"])

        straddles_squares = result_df.filter(pl.col("osm_id") == "straddles")[
            "grid_square"
        ].to_list()
        west_only_squares = result_df.filter(pl.col("osm_id") == "west_only")[
            "grid_square"
        ].to_list()

        assert sorted(straddles_squares) == [
            "SV",
            "SW",
        ], "A building crossing the SV/SW boundary should appear in both grid squares"
        assert west_only_squares == [
            "SV"
        ], "A building inside one grid square should appear in that grid square only"
