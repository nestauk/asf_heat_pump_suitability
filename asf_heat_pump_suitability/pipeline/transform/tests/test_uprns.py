import pytest
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point, box
from asf_heat_pump_suitability.pipeline.transform.uprns import (
    filter_gdf_domestic_uprns,
    map_dict_uprns_to_building_id,
)

# Path of the commercial EPC loader where `filter_gdf_domestic_uprns` looks it up
COMMERCIAL_EPC_LOADER = (
    "asf_heat_pump_suitability.pipeline.transform.uprns.load_arr_valid_epc_uprns"
)


class TestMapDictUPRNsBuildingToID:
    """Tests for `map_dict_uprns_to_building_id`."""

    @pytest.fixture(scope="class")
    @classmethod
    def buildings_gdf(self):
        """Create test building footprints."""
        buildings_data = [
            {
                "building_id": "B1",
                "type": "Square",
                "geometry": Polygon(
                    [
                        (500000, 200000),
                        (500010, 200000),
                        (500010, 200010),
                        (500000, 200010),
                    ]
                ),
            },
            {
                "building_id": "B2",
                "type": "Long Terrace",
                # Shares the eastern side of B1 (from 500010,200000 to 500010,200010)
                "geometry": Polygon(
                    [
                        (500010, 200000),
                        (500040, 200000),
                        (500040, 200010),
                        (500010, 200010),
                    ]
                ),
            },
            {
                "building_id": "B3",
                "type": "L-Shape",
                # Placed further north; will NOT intersect with any points
                "geometry": Polygon(
                    [
                        (500000, 200020),
                        (500020, 200020),
                        (500020, 200030),
                        (500010, 200030),
                        (500010, 200040),
                        (500000, 200040),
                    ]
                ),
            },
        ]

        return gpd.GeoDataFrame(buildings_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def buildings_gdf_wgs84(self):
        """Create test building footprints in WGS84."""
        buildings_data_wgs84 = [
            {
                "building_id": "B1",
                "type": "Square",
                "geometry": Polygon(
                    [
                        (-0.5547295, 51.6898588),
                        (-0.5545849, 51.6898570),
                        (-0.5545820, 51.6899469),
                        (-0.5547266, 51.6899487),
                    ]
                ),
            },
        ]

        return gpd.GeoDataFrame(buildings_data_wgs84, crs="EPSG:4326")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_one_uprn_inside_building(self):
        """Create test UPRN geometry inside building."""
        uprns_data = [
            {
                "UPRN": "P1",
                "description": "Inside building footprint",
                "geometry": Point(500005, 200005),  # Inside B1
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_one_uprn_outside_building(self):
        """Create test UPRN geometry just outside building."""
        uprns_data = [
            {
                "UPRN": "P4",
                "description": "Just outside (<5m outside)",
                "geometry": Point(500043, 200005),  # 3m east of B2's eastern wall
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_one_uprn_far_outside_building(self):
        """Create test UPRN geometry far outside building (>10m)."""
        uprns_data = [
            {
                "UPRN": "P5",
                "description": "Far outside (>10m outside)",
                "geometry": Point(
                    500000, 200060
                ),  # 20m north of B3, far from all others
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_many_uprn_to_one_building(self):
        """Create multiple test UPRN geometries to join to one building."""
        uprns_data = [
            {
                "UPRN": "P_B3_1",
                "target_building": "B3",
                "description": "Scattered inside the lower-left of the L-shape",
                "geometry": Point(500005, 200025),
            },
            {
                "UPRN": "P_B3_2",
                "target_building": "B3",
                "description": "Scattered inside the lower-right of the L-shape",
                "geometry": Point(500015, 200025),
            },
            {
                "UPRN": "P_B3_3",
                "target_building": "B3",
                "description": "Scattered inside the upper extension of the L-shape",
                "geometry": Point(500005, 200035),
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_uprn_intersecting_boundary(self):
        """Create test UPRN geometry intersecting boundary of a building."""
        uprns_data = [
            {
                "UPRN": "P2",
                "description": "On the exterior boundary",
                "geometry": Point(500000, 200005),  # On the western edge of B1
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_uprn_on_shared_edge(self):
        """Create test UPRN geometry on shared edge of two buildings."""
        uprns_data = [
            {
                "UPRN": "P3",
                "description": "On the shared side of two buildings",
                "geometry": Point(500010, 200005),  # Exactly on the B1/B2 shared line
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    @pytest.fixture(scope="class")
    @classmethod
    def gdf_uprn_equidistant_b2_b3(self):
        """Create test UPRN geometry equidistant from B2 and B3, located between them.

        B2's northern edge is at y=200010; B3's southern edge starts at y=200020.
        The midpoint y=200015 gives a distance of 5m to each building.
        """
        uprns_data = [
            {
                "UPRN": "P_equidistant_B2_B3",
                "description": "Equidistant from B2 and B3, between them",
                "geometry": Point(500015, 200015),
            },
        ]

        return gpd.GeoDataFrame(uprns_data, crs="EPSG:27700")

    def test_uprn_inside_building(self, buildings_gdf, gdf_one_uprn_inside_building):
        """Test one UPRN maps to the building ID it is located within."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_one_uprn_inside_building,
            id_col="building_id",
            max_distance=1,
        )

        expected = {"P1": "B1"}
        assert results == expected

    def test_diff_crs(self, buildings_gdf_wgs84, gdf_one_uprn_inside_building):
        """Test one UPRN maps to the building ID it is located within when building_gdf and uprns_gdf are in different
        CRS."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf_wgs84,
            uprns_gdf=gdf_one_uprn_inside_building,
            id_col="building_id",
            max_distance=1,
        )

        expected = {"P1": "B1"}
        assert results == expected

    def test_uprn_outside_building(self, buildings_gdf, gdf_one_uprn_outside_building):
        """Test one UPRN maps to the building ID it is located just outside of (<5m)."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_one_uprn_outside_building,
            id_col="building_id",
            max_distance=5,
        )

        expected = {"P4": "B2"}
        assert results == expected

    def test_uprn_max_distance_outside_building(
        self, buildings_gdf, gdf_one_uprn_outside_building
    ):
        """Test one UPRN maps to the building ID it is located exactly the maximum distance away from."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_one_uprn_outside_building,
            id_col="building_id",
            max_distance=3,
        )

        expected = {"P4": "B2"}
        assert results == expected

    def test_uprn_no_building_match(
        self, buildings_gdf, gdf_one_uprn_far_outside_building
    ):
        """Test one UPRN does not map to any building due to distance from nearest building (>5m)."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_one_uprn_far_outside_building,
            id_col="building_id",
            max_distance=5,
        )

        expected = dict()
        assert results == expected

    def test_many_to_one_mapping(self, buildings_gdf, gdf_many_uprn_to_one_building):
        """Test many UPRNs map to one building ID."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_many_uprn_to_one_building,
            id_col="building_id",
            max_distance=5,
        )

        expected = {
            "P_B3_1": "B3",
            "P_B3_2": "B3",
            "P_B3_3": "B3",
        }
        assert results == expected

    def test_intersecting_uprn_joined_to_building(
        self, buildings_gdf, gdf_uprn_intersecting_boundary
    ):
        """Test UPRN on building boundary maps to building."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_uprn_intersecting_boundary,
            id_col="building_id",
            max_distance=5,
        )

        expected = {"P2": "B1"}
        assert results == expected

    def test_uprn_joined_to_single_building(
        self, buildings_gdf, gdf_uprn_on_shared_edge
    ):
        """Test UPRN on shared edge maps to only one building."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_uprn_on_shared_edge,
            id_col="building_id",
            max_distance=5,
        )

        expected = {"P3": "B1"}
        assert results == expected

    def test_equidistant_uprn_joined_to_single_building(
        self, buildings_gdf, gdf_uprn_equidistant_b2_b3
    ):
        """Test UPRN equidistant from two buildings maps to only one building."""
        results = map_dict_uprns_to_building_id(
            buildings_gdf=buildings_gdf,
            uprns_gdf=gdf_uprn_equidistant_b2_b3,
            id_col="building_id",
            max_distance=5,
        )

        expected = {"P_equidistant_B2_B3": "B2"}
        assert results == expected


class TestFilterGdfDomesticUprns:
    """Tests for `filter_gdf_domestic_uprns`.

    The function decides in two steps:

    1. For each UPRN: keep it if it is in the domestic EPC register. Otherwise keep it
       only if it is in a building, not in a non-residential building and not in the
       commercial EPC register.
    2. For each building: divide the footprint area by the number of UPRNs that step 1
       kept in it. This is the "m2 per kept UPRN" (`m2_per_predicted_UPRN` in the
       config). If it is above the config threshold, remove all UPRNs in the building,
       unless one of them is in the domestic EPC register.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def epc_rule_gdfs(self):
        """Create one UPRN for each case of step 1, and 10 m x 10 m buildings.

        Each building is 100 m2 and holds one UPRN, so it has at most 100 m2 per kept
        UPRN. This is below the config threshold, so step 2 removes no UPRN here.

        Returns:
            tuple: (uprn_gdf, buildings_gdf, non_residential_buildings_gdf). `uprn_gdf`
            has all the columns of the cases table below.
        """
        # One row per case. `expected_kept` is what the function must do with the UPRN.
        cases = pd.DataFrame(
            [
                ("ordinary building, no EPC", 1, True, False, False, False, True),
                ("commercial EPC, domestic EPC", 2, True, False, True, True, True),
                ("commercial EPC, no domestic EPC", 3, True, False, True, False, False),
                ("non-residential, domestic EPC", 4, True, True, False, True, True),
                ("non-residential, no EPC", 5, True, True, False, False, False),
                ("outside buildings, domestic EPC", 6, False, False, False, True, True),
                ("outside buildings, no EPC", 7, False, False, False, False, False),
            ],
            columns=[
                "case",
                "UPRN",
                "in_building",
                "in_non_residential_building",
                "commercial_epc",
                "domestic_epc",
                "expected_kept",
            ],
        )
        # One 10 m x 10 m square per case, 100 m apart along x. Each UPRN is the point
        # at the centre of its square.
        squares = gpd.GeoSeries(
            [box(i * 100, 0, i * 100 + 10, 10) for i in range(len(cases))],
            crs="EPSG:27700",
        )
        uprn_gdf = gpd.GeoDataFrame(cases, geometry=squares.centroid)

        # A square becomes a building footprint only if its case is "in a building".
        # The two "outside buildings" cases are a point with no footprint around it.
        squares_gdf = gpd.GeoDataFrame(
            {"ID": "building_of_UPRN_" + cases["UPRN"].astype(str)}, geometry=squares
        )
        buildings_gdf = squares_gdf[cases["in_building"]]
        # Non-residential polygons are building footprints, so they are also in
        # buildings_gdf
        non_residential_buildings_gdf = squares_gdf[
            cases["in_non_residential_building"]
        ]

        return uprn_gdf, buildings_gdf, non_residential_buildings_gdf

    @pytest.fixture(scope="class")
    @classmethod
    def density_rule_gdfs(self):
        """Create four 30 m x 30 m (900 m2) buildings with UPRNs strictly inside them.

        The config threshold is 261.6 m2 per kept UPRN. A 900 m2 building is above it
        with 1 or 2 kept UPRNs (900 or 450 m2 each) and below it with 9 (100 m2 each).

        The UPRNs are made-up numbers that show where each UPRN is. The first digit is
        the building and the last digit counts the UPRNs in it. For example, UPRN 409
        is the 9th UPRN in building B4. The UPRNs in each building are:

            B1: 101
            B2: 201 to 209
            B3: 301 and 302
            B4: 401 to 409

        Returns:
            tuple: (uprn_gdf, buildings_gdf). `uprn_gdf` has a "building" column with
            the ID of the building that holds each UPRN.
        """
        n_uprns_in_building = {"B1": 1, "B2": 9, "B3": 2, "B4": 9}
        # Up to nine positions in a building: a 3 x 3 grid of points, each 5 m or more
        # from the edges of the footprint
        positions_in_building = [(x, y) for y in (5, 15, 25) for x in (5, 15, 25)]

        uprns, building_ids, points = [], [], []
        for building_number, building_id in enumerate(n_uprns_in_building, start=1):
            # Buildings are 100 m apart along x
            building_x = (building_number - 1) * 100
            n_uprns = n_uprns_in_building[building_id]
            for position, (x, y) in enumerate(positions_in_building[:n_uprns], start=1):
                uprns.append(building_number * 100 + position)
                building_ids.append(building_id)
                points.append(Point(building_x + x, y))

        uprn_gdf = gpd.GeoDataFrame(
            {"UPRN": np.array(uprns, dtype="int64"), "building": building_ids},
            geometry=points,
            crs="EPSG:27700",
        )
        buildings_gdf = gpd.GeoDataFrame(
            {"ID": list(n_uprns_in_building)},
            geometry=[box(x, 0, x + 30, 30) for x in (0, 100, 200, 300)],
            crs="EPSG:27700",
        )

        return uprn_gdf, buildings_gdf

    def test_epc_rule(self, mocker, epc_rule_gdfs):
        """Test step 1: a domestic EPC keeps a UPRN. Without one, a UPRN is kept only
        if it is in a building, not in a non-residential building and not in the
        commercial EPC register."""
        uprn_gdf, buildings_gdf, non_residential_buildings_gdf = epc_rule_gdfs
        # The two EPC lists come from the flags in the cases table
        commercial_epc_uprns = uprn_gdf.query("commercial_epc")["UPRN"].to_numpy()
        domestic_epc_uprns = uprn_gdf.query("domestic_epc")["UPRN"].to_numpy()
        # The function loads the commercial EPC register from S3. Replace that load.
        mocker.patch(COMMERCIAL_EPC_LOADER, return_value=commercial_epc_uprns)

        result = filter_gdf_domestic_uprns(
            uprn_gdf=uprn_gdf,
            buildings_gdf=buildings_gdf,
            non_residential_buildings_gdf=non_residential_buildings_gdf,
            domestic_epc_uprns=domestic_epc_uprns,
        )

        kept = dict(zip(uprn_gdf["case"], uprn_gdf["UPRN"].isin(result["UPRN"])))
        expected = dict(zip(uprn_gdf["case"], uprn_gdf["expected_kept"]))
        assert (
            kept == expected
        ), "a domestic EPC must keep a UPRN; without one, each other rule must remove it"

    def test_density_rule(self, mocker, density_rule_gdfs):
        """Test step 2: the UPRNs in a building with too much area per kept UPRN are
        removed, unless the building holds a domestic EPC UPRN."""
        uprn_gdf, buildings_gdf = density_rule_gdfs
        # Eight of the nine UPRNs in B4, so that step 1 keeps only UPRN 409
        commercial_epc_uprns = np.array([401, 402, 403, 404, 405, 406, 407, 408])
        # One of the two UPRNs in B3
        domestic_epc_uprns = np.array([301])
        # The function loads the commercial EPC register from S3. Replace that load.
        mocker.patch(COMMERCIAL_EPC_LOADER, return_value=commercial_epc_uprns)

        result = filter_gdf_domestic_uprns(
            uprn_gdf=uprn_gdf,
            buildings_gdf=buildings_gdf,
            # No non-residential buildings: an empty GeoDataFrame with the same CRS
            non_residential_buildings_gdf=buildings_gdf.iloc[0:0],
            domestic_epc_uprns=domestic_epc_uprns,
        )

        kept = {
            building: sorted(result.loc[result["building"] == building, "UPRN"])
            for building in buildings_gdf["ID"]
        }
        expected = {
            # 1 kept UPRN: 900 m2 per kept UPRN, above the threshold
            "B1": [],
            # 9 kept UPRNs: 100 m2 per kept UPRN, below the threshold
            "B2": [201, 202, 203, 204, 205, 206, 207, 208, 209],
            # 2 kept UPRNs: 450 m2 per kept UPRN, above the threshold, but UPRN 301 has
            # a domestic EPC
            "B3": [301, 302],
            # Step 1 removes UPRNs 401 to 408 (commercial EPC). 409 is the only kept
            # UPRN: 900 m2 per kept UPRN, above the threshold.
            "B4": [],
        }
        assert kept == expected, (
            "a building above the threshold of m2 per kept UPRN must lose its UPRNs, "
            "unless it holds a domestic EPC UPRN"
        )
