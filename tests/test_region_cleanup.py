"""Small deterministic checks that need no weights, GPU or image downloads."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from conformal_explainer import ConformalImageExplainer
from conformal_explainer.regions import (
    component_areas,
    remove_fragments,
    smooth_maps,
)


class RegionTests(unittest.TestCase):
    def test_connectivity_cutoff_and_empty(self):
        masks = np.zeros((3, 7, 7), bool)
        masks[0, :3, :3] = np.eye(3)
        masks[0, 5, 5:7] = True
        masks[2] = True
        before = masks.copy()
        got = remove_fragments(masks, 3)
        assert_array_equal(component_areas(got[0]), [3])
        self.assertFalse(got[1].any())
        self.assertTrue(got[2].all())
        assert_array_equal(masks, before)
        assert_array_equal(remove_fragments(masks, 0), before)
        assert_array_equal(remove_fragments(got, 3), got)
        with self.assertRaises(ValueError):
            remove_fragments(masks, -1)

    def test_cleanup_affects_calibration_and_inference(self):
        # A single top pixel predicts class 1. After cleanup, the next
        # percentile is needed to connect it to the second pixel.
        x = np.ones((1, 1, 1, 4))
        maps = np.array([[[4.0, 3.0, 2.0, 1.0]]])

        def classify(batch):
            return (batch[:, 0, 0, 0] > 0).astype(int)

        for size, expected in [(0, 3.25), (2, 2.5)]:
            model = ConformalImageExplainer(
                "pixelwise", percentiles=[75, 50], quantile_mode="paper", min_component_size=size
            )
            fit = model.fit(x, maps, classify)
            self.assertEqual(fit.threshold, expected)
            self.assertEqual(model.masks(maps).sum(), 1 if size == 0 else 2)
            model.set_calibration_scores([3.25])
            self.assertEqual(model.masks(maps).sum(), 1 if size == 0 else 0)

    def test_smoothing_is_spatial_and_precedes_ranking(self):
        maps = np.zeros((2, 9, 9), dtype=np.float32)
        maps[0, 4, 4] = 1.0
        smoothed = smooth_maps(maps, 1)
        self.assertFalse(smoothed[1].any())
        self.assertGreater(smoothed[0, 4, 3], 0.0)
        self.assertLess(smoothed[0, 4, 4], 1.0)
        self.assertAlmostEqual(smoothed[0].sum(), 1.0, places=6)
        assert_array_equal(smooth_maps(maps, 0), maps)
        assert_array_equal(
            ConformalImageExplainer("pixelwise", smooth_sigma=1)._maps(maps), smoothed
        )
        with self.assertRaises(ValueError):
            ConformalImageExplainer("scaled", smooth_sigma=-0.2)
        with self.assertRaises(ValueError):
            ConformalImageExplainer("pixelwise", min_component_size=2.5)

    def test_each_method_uses_cleaned_candidate_and_test_mask(self):
        # Check the fast SLIC path and the separate summed branch using the
        # actual classifier inputs rather than inspecting the final mask alone.
        x = np.ones((3, 1, 10, 10), np.float32)
        maps = np.zeros((3, 10, 10), np.float32)
        maps[:, :3, :3] = 5
        maps[:, 8, 8] = 10
        seg = np.broadcast_to(np.arange(100).reshape(10, 10), maps.shape)
        for method in ("pixelwise", "superpixel", "scaled", "summed"):
            with self.subTest(method=method):
                model = ConformalImageExplainer(
                    method,
                    min_component_size=4,
                    rho=1,
                    batch_size=2,
                    percentiles=[91],
                    quantile_mode="paper",
                )
                seen = []

                def predict(batch, seen=seen):
                    seen.extend(batch[:, 0].astype(bool))
                    return np.ones(len(batch), int)

                model.fit(
                    x, maps, predict, segmentations=seg, original_predictions=np.ones(len(x), int)
                )
                self.assertEqual(len(seen), 3)
                for mask in seen:
                    self.assertEqual(mask.sum(), 9)
                    self.assertFalse(mask[8, 8])
                if method == "summed":
                    self.assertEqual(model.calibration_.threshold, 45.0)
                here = model.masks(maps, segmentations=seg)
                self.assertFalse(here[:, 8, 8].any())
                self.assertTrue(all((component_areas(mask) >= 4).all() for mask in here))
                out, returned = model.explain(x, maps, segmentations=seg)
                assert_array_equal(here, returned)
                assert_array_equal(out[:, 0], here)

    def test_chunked_scores_agree_with_one_pass(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(7, 3, 12, 12)).astype("float32")
        phi = rng.normal(size=(7, 12, 12)).astype("float32")
        seg = np.broadcast_to(np.arange(12), (7, 12, 12))

        def classify(batch):
            return (batch.sum(axis=(1, 2, 3)) > 0).astype(int)

        for method in ("pixelwise", "superpixel", "scaled", "summed"):
            opts = {
                "method": method,
                "batch_size": 3,
                "smooth_sigma": 1.0,
                "min_component_size": 5,
                "percentiles": [90, 70, 50, 30, 10],
                "rho": 2,
                "quantile_mode": "paper",
                "alpha": 0.15,
            }
            single = ConformalImageExplainer(**opts)
            scores = single.fit(x, phi, classify, segmentations=seg).per_image_scores
            chunked = ConformalImageExplainer(**opts)
            parts = [
                chunked.fit(x[sl], phi[sl], classify, segmentations=seg[sl]).per_image_scores
                for sl in (slice(0, 3), slice(3, None))
            ]
            assert_array_equal(scores, np.concatenate(parts))
            chunked.set_calibration_scores(np.concatenate(parts))
            assert_array_equal(
                chunked.masks(phi, segmentations=seg), single.masks(phi, segmentations=seg)
            )

    def test_failed_search_does_not_create_nan(self):
        for method, value in (("pixelwise", -np.inf), ("summed", np.inf)):
            model = ConformalImageExplainer(method, quantile_mode="paper")
            self.assertEqual(model.set_calibration_scores([value] * 6).threshold, value)


if __name__ == "__main__":
    unittest.main()
