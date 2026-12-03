import unittest

import matplotlib
import numpy as np

matplotlib.use("Agg")

from visualizations.plots import (
    actual_vs_predicted,
    confusion_matrix_heatmap,
    feature_importance_plot,
    residual_plot,
    training_loss_curve,
)


class PlotTests(unittest.TestCase):
    def test_all_visualizations_return_figures(self):
        figures = [
            actual_vs_predicted([1, 2], [1.1, 1.9]),
            residual_plot([1, 2], [1.1, 1.9]),
            confusion_matrix_heatmap([[2, 1], [0, 3]], ["No", "Yes"]),
            training_loss_curve([0.8, 0.4, 0.2]),
            feature_importance_plot([0.7, 0.3], ["a", "b"], top_n=1),
        ]
        for figure in figures:
            with self.subTest(figure=figure):
                self.assertGreaterEqual(len(figure.axes), 1)
                figure.clear()

    def test_invalid_visualization_inputs_raise(self):
        with self.assertRaises(ValueError):
            actual_vs_predicted([1, np.nan], [1, 2])
        with self.assertRaises(ValueError):
            confusion_matrix_heatmap([])
        with self.assertRaises(ValueError):
            training_loss_curve([0.5, np.inf])
        with self.assertRaises(ValueError):
            feature_importance_plot([0.1], ["a"], top_n=1.5)
        with self.assertRaises(ValueError):
            feature_importance_plot([0.1, 0.2], [["a", "b"]])

    def test_feature_importance_shows_largest_values_first(self):
        figure = feature_importance_plot(
            [0.2, 0.9, 0.5], ["small", "large", "middle"], top_n=2
        )
        self.assertEqual(
            [label.get_text() for label in figure.axes[0].get_yticklabels()],
            ["large", "middle"],
        )
        figure.clear()


if __name__ == "__main__":
    unittest.main()
