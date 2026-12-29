import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage
from shapely.geometry import Polygon

from agent import _summary_text, extract_or_refine
from clean import clean
from pipeline import check
from postprocess import (
    build_plot_environment,
    parse_ordered_plot_side_lengths,
    parse_rectangular_plot_dimensions,
    parse_trapezoid_dimensions,
    plot_outline_points,
    reconcile_plot_area,
    validate_requirements,
)
from schemas.requirementsSchema import (
    Direction,
    FloorPlanRequirements,
    PlotPoint,
    RoomRequirement,
    RoomType,
)


class PlotOutlineTests(unittest.TestCase):
    def test_parse_rectangular_dimensions_from_common_user_formats(self):
        self.assertEqual(
            parse_rectangular_plot_dimensions("30 x 40 ft, facing south"),
            (30, 40),
        )
        self.assertEqual(
            parse_rectangular_plot_dimensions("Plot is 12 meters by 15 meters."),
            (12 * 3.280839895, 15 * 3.280839895),
        )
        self.assertEqual(
            parse_rectangular_plot_dimensions(
                "Plot width: 30 ft, length: 40 ft."
            ),
            (30, 40),
        )
        self.assertEqual(
            parse_rectangular_plot_dimensions("30 feet wide by 40 feet deep"),
            (30, 40),
        )
        self.assertIsNone(
            parse_rectangular_plot_dimensions("Bedroom dimensions: 12 x 14 ft.")
        )
        self.assertIsNone(
            parse_rectangular_plot_dimensions("Bedroom width: 12 ft, length: 14 ft.")
        )

    def test_parse_labeled_ordered_side_dimensions(self):
        self.assertEqual(
            parse_ordered_plot_side_lengths(
                "Plot dimensions: 30x45x10x5x20x40 feet."
            ),
            [30, 45, 10, 5, 20, 40],
        )
        self.assertEqual(
            parse_ordered_plot_side_lengths(
                "Dimensions: 50x40x15x25x20x25x15x40 feet."
            ),
            [50, 40, 15, 25, 20, 25, 15, 40],
        )

    def test_parse_labeled_trapezoid_dimensions(self):
        self.assertEqual(
            parse_trapezoid_dimensions(
                "Front width: 40 feet.\nRear width: 30 feet.\n"
                "Left side: 45 feet.\nRight side: 50 feet."
            ),
            {
                "front_width_ft": 40,
                "rear_width_ft": 30,
                "left_side_ft": 45,
                "right_side_ft": 50,
            },
        )

    def test_trapezoid_side_lengths_derive_height_outline_and_area(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_trapezoid_ft={
                "front_width_ft": 40,
                "rear_width_ft": 30,
                "left_side_ft": 45,
                "right_side_ft": 50,
            },
        )

        reconcile_plot_area(requirements)

        points = plot_outline_points(requirements)
        self.assertTrue(Polygon(points).is_valid)
        self.assertEqual(points[:2], [(0, 0), (40, 0)])
        self.assertAlmostEqual(points[2][0], 11.25)
        self.assertAlmostEqual(points[3][0], -18.75)
        self.assertAlmostEqual(points[2][1], points[3][1])
        self.assertAlmostEqual(requirements.plot_area_sqft, 1431.77, places=1)
        self.assertTrue(any("Trapezoid corners derived" in assumption
                            for assumption in requirements.assumptions))
        environment, _ = build_plot_environment(requirements.model_dump(mode="json"))
        self.assertEqual(environment["door"][1], 0)
        self.assertTrue(Polygon(environment["outline"]).is_valid)

    def test_impossible_trapezoid_dimensions_do_not_fall_back_to_rectangle(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_trapezoid_ft={
                "front_width_ft": 40,
                "rear_width_ft": 30,
                "left_side_ft": 5,
                "right_side_ft": 5,
            },
        )

        reconcile_plot_area(requirements)

        self.assertEqual(plot_outline_points(requirements), [])
        self.assertTrue(
            any("verify the measurements" in error
                for error in validate_requirements(requirements))
        )

    def test_chat_recovery_uses_trapezoid_conversation_and_dimensions(self):
        extracted = FloorPlanRequirements(
            plot_width_ft=40,
            plot_length_ft=50,
            plot_shape="rectangle",
            entrance_facing=Direction.SOUTH,
            rooms=[RoomRequirement(room_type=RoomType.BEDROOM, count=3)],
            architectural_style="contemporary",
            budget_tier="standard",
            missing_critical_info=[
                "plot_dimensions",
                "plot_area_sqft",
                "additional_details",
            ],
        )
        state = {
            "messages": [
                HumanMessage(content="Design a house on a trapezoidal plot."),
                HumanMessage(content=(
                    "Front width: 40 feet.\nRear width: 30 feet.\n"
                    "Left side: 45 feet.\nRight side: 50 feet.\nRoad on the south."
                )),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        requirements = result["requirements"]
        self.assertEqual(requirements["plot_shape"], "irregular")
        self.assertAlmostEqual(requirements["plot_area_sqft"], 1431.77, places=1)
        self.assertEqual(len(requirements["plot_outline_ft"]), 4)
        self.assertNotIn("plot_dimensions", requirements["missing_critical_info"])
        self.assertNotIn("plot_area_sqft", requirements["missing_critical_info"])
        self.assertNotIn("additional_details", requirements["missing_critical_info"])
        summary = _summary_text(FloorPlanRequirements.model_validate(requirements))
        self.assertIn("front width 40 ft, rear width 30 ft", summary)
        self.assertIn("left 45, right 50", summary)

    def test_chat_recovers_rectangular_dimensions_when_extractor_misses_them(self):
        extracted = FloorPlanRequirements(
            rooms=[RoomRequirement(room_type=RoomType.BEDROOM, count=2)],
            entrance_facing=Direction.SOUTH,
            architectural_style="contemporary",
            budget_tier="standard",
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )
        state = {
            "messages": [
                HumanMessage(content="Design a home with two bedrooms."),
                HumanMessage(content="30 x 40 ft, facing south."),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        requirements = FloorPlanRequirements.model_validate(result["requirements"])
        self.assertEqual(requirements.plot_shape, "rectangle")
        self.assertEqual((requirements.plot_width_ft, requirements.plot_length_ft), (30, 40))
        self.assertEqual(requirements.plot_area_sqft, 1200)
        self.assertNotIn("plot_dimensions", requirements.missing_critical_info)

    def test_chat_does_not_assume_rectangle_for_irregular_plot_dimensions(self):
        extracted = FloorPlanRequirements(
            plot_shape="irregular",
            rooms=[RoomRequirement(room_type=RoomType.BEDROOM, count=2)],
            entrance_facing=Direction.SOUTH,
            architectural_style="contemporary",
            budget_tier="standard",
            missing_critical_info=["plot_dimensions"],
        )
        state = {
            "messages": [
                HumanMessage(content="Design on an irregular plot."),
                HumanMessage(content="30 x 40 ft."),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        self.assertEqual(result["requirements"]["plot_shape"], "irregular")
        self.assertIn("plot_dimensions", result["requirements"]["missing_critical_info"])

    def test_chat_recovery_uses_l_shape_history_and_side_dimensions(self):
        extracted = FloorPlanRequirements(
            plot_width_ft=30,
            plot_length_ft=45,
            plot_shape="rectangle",
            entrance_facing=Direction.SOUTH,
            rooms=[
                RoomRequirement(room_type=RoomType.BEDROOM, count=3),
                RoomRequirement(room_type=RoomType.BATHROOM, count=2),
                RoomRequirement(room_type=RoomType.KITCHEN),
                RoomRequirement(room_type=RoomType.LIVING),
                RoomRequirement(room_type=RoomType.DINING),
                RoomRequirement(room_type=RoomType.GARAGE),
            ],
            architectural_style="contemporary",
            budget_tier="standard",
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )
        state = {
            "messages": [
                HumanMessage(content="Design a single-story house on an L-shaped plot."),
                HumanMessage(content=(
                    "Plot dimensions: 30x45x10x5x20x40 feet.\n"
                    "Road on the south side."
                )),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        requirements = result["requirements"]
        self.assertEqual(requirements["plot_shape"], "irregular")
        self.assertEqual(requirements["plot_area_sqft"], 1250)
        self.assertEqual(
            [(point["x_ft"], point["y_ft"]) for point in requirements["plot_outline_ft"]],
            [(0, 0), (30, 0), (30, 45), (20, 45), (20, 40), (0, 40)],
        )
        self.assertNotIn("plot_dimensions", requirements["missing_critical_info"])
        self.assertNotIn("plot_area_sqft", requirements["missing_critical_info"])

    def test_u_shape_side_lengths_generate_the_expected_vertices_and_area(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_shape_description="U-shaped",
            plot_side_lengths_ft=[50, 40, 15, 25, 20, 25, 15, 40],
            entrance_facing="north",
        )

        reconcile_plot_area(requirements)

        self.assertEqual(
            plot_outline_points(requirements),
            [
                (0, 0), (50, 0), (50, 40), (35, 40),
                (35, 15), (15, 15), (15, 40), (0, 40),
            ],
        )
        self.assertEqual(requirements.plot_area_sqft, 1500)
        self.assertEqual(requirements.plot_width_ft, 50)
        self.assertEqual(requirements.plot_length_ft, 40)
        self.assertEqual(validate_requirements(requirements), [])

        environment, _ = build_plot_environment(requirements.model_dump(mode="json"))
        self.assertEqual(environment["outline"][0][1], 0)
        self.assertEqual(environment["door"][1], 0)

    def test_arbitrary_orthogonal_shape_uses_per_edge_directions(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_shape_description="T-shaped",
            plot_side_lengths_ft=[30, 10, 10, 10, 10, 10, 10, 10],
            plot_edge_directions=[
                "front", "inward", "back", "inward",
                "back", "outward", "back", "outward",
            ],
        )

        reconcile_plot_area(requirements)

        self.assertEqual(
            plot_outline_points(requirements),
            [
                (0, 0), (30, 0), (30, 10), (20, 10),
                (20, 20), (10, 20), (10, 10), (0, 10),
            ],
        )
        self.assertEqual(requirements.plot_area_sqft, 400)

    def test_ambiguous_ordered_sides_without_shape_name_need_coordinates(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_side_lengths_ft=[50, 40, 15, 25, 20, 25, 15, 40],
        )

        self.assertEqual(plot_outline_points(requirements), [])
        self.assertTrue(
            any("ordered corner coordinates" in error
                for error in validate_requirements(requirements))
        )

    def test_chat_recovery_uses_u_shape_history_and_dimensions_label(self):
        extracted = FloorPlanRequirements(
            plot_width_ft=50,
            plot_length_ft=40,
            plot_area_sqft=2000,
            plot_shape="rectangle",
            plot_outline_ft=[
                PlotPoint(x_ft=0, y_ft=0),
                PlotPoint(x_ft=50, y_ft=0),
                PlotPoint(x_ft=50, y_ft=40),
                PlotPoint(x_ft=0, y_ft=40),
            ],
            entrance_facing=Direction.NORTH,
            rooms=[
                RoomRequirement(room_type=RoomType.BEDROOM, count=3),
                RoomRequirement(room_type=RoomType.BATHROOM, count=3),
                RoomRequirement(room_type=RoomType.KITCHEN),
                RoomRequirement(room_type=RoomType.LIVING),
                RoomRequirement(room_type=RoomType.DINING),
            ],
            architectural_style="modern",
            budget_tier="standard",
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )
        state = {
            "messages": [
                HumanMessage(content=(
                    "Design a modern single-story house on a U-shaped plot. "
                    "Dimensions: 50x40x15x25x20x25x15x40 feet."
                )),
                HumanMessage(content="North face"),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        requirements = result["requirements"]
        self.assertEqual(requirements["plot_shape_description"], "U-shaped")
        self.assertEqual(requirements["plot_area_sqft"], 1500)
        self.assertEqual(len(requirements["plot_outline_ft"]), 8)
        self.assertEqual(requirements["plot_side_lengths_ft"], [50, 40, 15, 25, 20, 25, 15, 40])
        self.assertNotIn("plot_dimensions", requirements["missing_critical_info"])
        self.assertNotIn("plot_area_sqft", requirements["missing_critical_info"])

    def test_chat_recovers_generic_orthogonal_shape_from_edge_directions(self):
        extracted = FloorPlanRequirements(
            plot_shape="rectangle",
            plot_outline_ft=[
                PlotPoint(x_ft=0, y_ft=0),
                PlotPoint(x_ft=30, y_ft=0),
                PlotPoint(x_ft=30, y_ft=20),
                PlotPoint(x_ft=0, y_ft=20),
            ],
            plot_edge_directions=[
                "front", "inward", "back", "inward",
                "back", "outward", "back", "outward",
            ],
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )
        state = {
            "messages": [
                HumanMessage(content="Design a house on a T-shaped orthogonal plot."),
                HumanMessage(content="Dimensions: 30x10x10x10x10x10x10x10 feet."),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        requirements = result["requirements"]
        self.assertEqual(requirements["plot_shape"], "irregular")
        self.assertEqual(requirements["plot_shape_description"], "T-shaped")
        self.assertEqual(requirements["plot_area_sqft"], 400)
        self.assertEqual(len(requirements["plot_outline_ft"]), 8)
        self.assertNotIn("plot_dimensions", requirements["missing_critical_info"])

    def test_chat_preserves_model_expanded_component_dimensions(self):
        extracted = FloorPlanRequirements(
            plot_width_ft=50,
            plot_length_ft=45,
            plot_area_sqft=2250,
            plot_shape="rectangle",
            plot_outline_ft=[
                PlotPoint(x_ft=0, y_ft=0),
                PlotPoint(x_ft=50, y_ft=0),
                PlotPoint(x_ft=50, y_ft=45),
                PlotPoint(x_ft=0, y_ft=45),
            ],
            plot_side_lengths_ft=[50, 20, 15, 25, 20, 25, 15, 20],
            plot_edge_directions=[
                "front", "inward", "back", "inward",
                "back", "outward", "back", "outward",
            ],
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )
        state = {
            "messages": [
                HumanMessage(content=(
                    "I have a T-shaped residential plot with dimensions: "
                    "50x20x15x25x15x20 feet."
                )),
                HumanMessage(content=(
                    "Design a double-story house with 4 bedrooms, 3 bathrooms, "
                    "1 kitchen, 1 drawing room, 1 family lounge, 1 dining area "
                    "and a staircase."
                )),
            ],
            "requirements": None,
            "summary_shown": False,
        }

        with patch("agent.extractor") as mock_extractor:
            mock_extractor.invoke.return_value = extracted
            result = extract_or_refine(state)

        requirements = result["requirements"]
        self.assertEqual(requirements["plot_shape_description"], "T-shaped")
        self.assertEqual(requirements["plot_area_sqft"], 1500)
        self.assertEqual(
            [(point["x_ft"], point["y_ft"]) for point in requirements["plot_outline_ft"]],
            [(0, 0), (50, 0), (50, 20), (35, 20), (35, 45), (15, 45), (15, 20), (0, 20)],
        )
        self.assertNotIn("plot_dimensions", requirements["missing_critical_info"])
        self.assertNotIn("plot_area_sqft", requirements["missing_critical_info"])

    def test_irregular_corner_coordinates_are_authoritative(self):
        requirements = FloorPlanRequirements(
            plot_width_ft=16,
            plot_length_ft=12,
            plot_area_sqft=192,
            plot_outline_ft=[
                PlotPoint(x_ft=0, y_ft=0),
                PlotPoint(x_ft=16, y_ft=0),
                PlotPoint(x_ft=13, y_ft=12),
                PlotPoint(x_ft=3, y_ft=12),
            ],
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )

        reconcile_plot_area(requirements)

        self.assertEqual(plot_outline_points(requirements), [(0, 0), (16, 0), (13, 12), (3, 12)])
        self.assertEqual(requirements.plot_width_ft, 16)
        self.assertEqual(requirements.plot_length_ft, 12)
        self.assertEqual(requirements.plot_area_sqft, 156)
        self.assertEqual(requirements.missing_critical_info, [])
        self.assertEqual(validate_requirements(requirements), [])

    def test_dimensions_are_normalized_to_corner_coordinates(self):
        requirements = FloorPlanRequirements(
            plot_width_ft=16,
            plot_length_ft=12,
            plot_shape="rectangle",
        )

        reconcile_plot_area(requirements)

        self.assertEqual(
            plot_outline_points(requirements),
            [(0, 0), (16, 0), (16, 12), (0, 12)],
        )

    def test_irregular_plot_without_corners_is_not_replaced_by_rectangle(self):
        requirements = FloorPlanRequirements(
            plot_width_ft=16,
            plot_length_ft=12,
            plot_shape="irregular",
        )

        reconcile_plot_area(requirements)

        self.assertEqual(plot_outline_points(requirements), [])
        self.assertTrue(
            any("requires ordered corner coordinates" in error
                for error in validate_requirements(requirements))
        )

    def test_ordered_l_shape_side_lengths_generate_the_expected_vertices(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_side_lengths_ft=[30, 45, 10, 5, 20, 40],
            entrance_facing="south",
            missing_critical_info=["plot_dimensions", "plot_area_sqft"],
        )

        reconcile_plot_area(requirements)

        self.assertEqual(
            plot_outline_points(requirements),
            [(0, 0), (30, 0), (30, 45), (20, 45), (20, 40), (0, 40)],
        )
        self.assertEqual(requirements.plot_width_ft, 30)
        self.assertEqual(requirements.plot_length_ft, 45)
        self.assertEqual(requirements.plot_area_sqft, 1250)
        self.assertEqual(requirements.missing_critical_info, [])

        environment, _ = build_plot_environment(requirements.model_dump(mode="json"))
        self.assertEqual(environment["outline"][0][1], 0)
        self.assertEqual(environment["door"][1], 0)

    def test_non_closing_ordered_side_lengths_need_clarification(self):
        requirements = FloorPlanRequirements(
            plot_shape="irregular",
            plot_side_lengths_ft=[30, 45, 10, 5, 21, 40],
        )

        reconcile_plot_area(requirements)

        self.assertEqual(plot_outline_points(requirements), [])
        self.assertTrue(
            any("must close" in error
                for error in validate_requirements(requirements))
        )

    def test_south_side_constraint_uses_irregular_plot_front_orientation(self):
        requirements = {
            "plot_shape": "irregular",
            "entrance_facing": "south",
            "constraints": [{
                "room_a": "living_1",
                "relation": "located_at",
                "target_direction": "south",
            }],
        }
        wanted = [{"id": "living_1", "type": 0}]
        layout = {
            "scale": 1,
            "outline": [(0, 0), (30, 0), (30, 45), (20, 45), (20, 40), (0, 40)],
            "rooms": [(0, [(5, 5), (15, 5), (15, 15), (5, 15)])],
        }

        passed, failed = check(requirements, wanted, [], layout)

        self.assertIn("living_1 on the south side", passed)
        self.assertEqual(failed, [])

    def test_unclassified_plot_dimensions_wait_for_shape_classification(self):
        requirements = FloorPlanRequirements(plot_width_ft=16, plot_length_ft=12)

        reconcile_plot_area(requirements)

        self.assertEqual(plot_outline_points(requirements), [])
        self.assertIsNone(requirements.plot_area_sqft)

    def test_irregular_outline_is_passed_to_model_as_ordered_grid_corners(self):
        requirements = FloorPlanRequirements(
            plot_outline_ft=[
                PlotPoint(x_ft=0, y_ft=0),
                PlotPoint(x_ft=16, y_ft=0),
                PlotPoint(x_ft=13, y_ft=12),
                PlotPoint(x_ft=3, y_ft=12),
            ],
        )

        environment, _ = build_plot_environment(requirements.model_dump(mode="json"))

        self.assertEqual(environment["outline"][0], (0, 0))
        self.assertEqual(environment["outline"][1], (255, 0))
        self.assertEqual(environment["outline"][2][1], 191)
        self.assertEqual(environment["outline"][3][1], 191)
        self.assertEqual(environment["door"][1], 0)
        self.assertEqual(environment["rooms"], [])

    def test_rectangular_plot_keeps_compass_based_entrance_side(self):
        requirements = FloorPlanRequirements(
            plot_width_ft=16,
            plot_length_ft=12,
            entrance_facing="north",
            plot_shape="rectangle",
        )
        reconcile_plot_area(requirements)

        environment, _ = build_plot_environment(requirements.model_dump(mode="json"))

        self.assertEqual(environment["door"], (76, 0))

    def test_self_intersecting_outline_is_rejected(self):
        requirements = FloorPlanRequirements(
            plot_outline_ft=[
                PlotPoint(x_ft=0, y_ft=0),
                PlotPoint(x_ft=16, y_ft=12),
                PlotPoint(x_ft=0, y_ft=12),
                PlotPoint(x_ft=16, y_ft=0),
            ],
        )

        self.assertTrue(any("self-intersecting" in error for error in validate_requirements(requirements)))

    def test_cleaned_rooms_stay_inside_slanted_plot_edges(self):
        outline = [(0, 0), (160, 0), (130, 120), (30, 120)]
        layout = clean({
            "outline": outline,
            "door": (48, 0),
            "scale": 10,
            "rooms": [
                (0, [(0, 0), (80, 0), (80, 120), (0, 120)]),
                (1, [(80, 0), (160, 0), (160, 120), (80, 120)]),
            ],
        })

        plot = Polygon(outline)
        combined_rooms = Polygon()
        for _, points in layout["rooms"]:
            room = Polygon(points)
            self.assertTrue(plot.buffer(1e-6).covers(room))
            combined_rooms = combined_rooms.union(room)
        self.assertGreater(combined_rooms.area / plot.area, 0.9)


if __name__ == "__main__":
    unittest.main()
