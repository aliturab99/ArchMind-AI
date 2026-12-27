import unittest

from postprocess import reconcile_plot_area, validate_requirements
from schemas.requirementsSchema import FloorPlanRequirements


class ReconcilePlotAreaTests(unittest.TestCase):
    def test_dimensions_correct_plot_area_without_overwriting_covered_area(self):
        requirements = FloorPlanRequirements(
            plot_width_ft=34,
            plot_length_ft=60,
            plot_shape="rectangle",
            plot_area_sqft=2374,
            covered_area_per_floor_sqft=1800,
            missing_critical_info=["plot_area_sqft"],
        )

        reconcile_plot_area(requirements)

        self.assertEqual(requirements.plot_area_sqft, 2040)
        self.assertEqual(requirements.covered_area_per_floor_sqft, 1800)
        self.assertEqual(requirements.missing_critical_info, [])
        self.assertFalse(any("Plot area mismatch" in error for error in validate_requirements(requirements)))

    def test_area_is_unchanged_when_dimensions_are_incomplete(self):
        requirements = FloorPlanRequirements(plot_width_ft=34, plot_area_sqft=2374)

        reconcile_plot_area(requirements)

        self.assertEqual(requirements.plot_area_sqft, 2374)


if __name__ == "__main__":
    unittest.main()
