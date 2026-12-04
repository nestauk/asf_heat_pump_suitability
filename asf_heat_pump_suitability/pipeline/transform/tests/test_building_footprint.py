import geopandas as gpd
import pytest
import numpy as np
import polars as pl
from unittest.mock import patch
from shapely.geometry import Polygon

from asf_heat_pump_suitability.pipeline.transform.building_footprint import (
    extend_gdf_osm_building_footprints_category,
)

MODULE = "asf_heat_pump_suitability.pipeline.transform.building_footprint"


@pytest.fixture(scope="module")
def osm_buildings_gdf():
    return gpd.GeoDataFrame(
        {
            "osm_id": [1, 2],
            "type": [
                "",  # unknown
                np.nan,
            ],
        },
        geometry=[
            Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]),
            Polygon([(20, 0), (30, 0), (30, 12), (20, 12)]),
        ],
        crs="EPSG:27700",
    )


class TestExtendGdfOSMBuildingFootprintsCategory:
    """Test the `extend_gdf_osm_building_footprints_category` function."""

    def test_error_raised_when_type_not_recognised(self, osm_buildings_gdf):
        """Test error is raised when type is not recognised."""
        fake_mapping = pl.DataFrame(
            {"type": ["detached;house"], "category": ["domestic"]}
        )
        # Mock the function so that the call to read parquet within it returns the fake mapping
        with patch(f"{MODULE}.pl.read_parquet", return_value=fake_mapping):
            with pytest.raises(AssertionError):
                extend_gdf_osm_building_footprints_category(osm_buildings_gdf)

    def test_blank_and_null_values_are_mapped(self, osm_buildings_gdf):
        """Test empty string and null values are mapped to a building category."""
        results = extend_gdf_osm_building_footprints_category(osm_buildings_gdf)
        assert (
            results["building_category"] == "unknown"
        ).sum() == 2, "Empty strings and null values should map to `unknown` category"
