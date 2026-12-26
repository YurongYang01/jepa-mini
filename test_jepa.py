import unittest
import numpy as np
from jepa import JEPA, PATCHES, FEATURES, EMBED, mask, run


class TestJEPA(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.model = JEPA(self.rng)
        self.patches = self.rng.normal(size=(8, PATCHES, FEATURES))
        self.target_index = np.arange(8) % PATCHES

    def test_mask_shape(self):
        visible = mask(self.patches, self.target_index)
        self.assertEqual(visible.shape, (8, 3, FEATURES))

    def test_mask_isolation(self):
        old = self.model.forward(self.patches, self.target_index)
        altered = self.patches.copy()
        altered[np.arange(len(altered)), self.target_index] += 10
        new = self.model.forward(altered, self.target_index)
        np.testing.assert_array_equal(old[2], new[2])
        self.assertFalse(np.allclose(old[3], new[3]))

    def test_teacher_ema(self):
        original = self.model.target_w.copy()
        self.model.step(self.patches, self.target_index, momentum=0.97)
        expected = 0.97 * original + 0.03 * self.model.context_w
        np.testing.assert_allclose(self.model.target_w, expected, atol=1e-14)

    def test_teacher_is_frozen_if_momentum_is_one(self):
        original = self.model.target_w.copy()
        self.model.step(self.patches, self.target_index, momentum=1.0)
        np.testing.assert_array_equal(self.model.target_w, original)

    def test_manual_gradient_matches_finite_difference(self):
        eps = 1e-5
        checks = (("context_w", (1, 2)), ("predictor_w", (1, 2)), ("pos_bias", (0, 1)))

        def loss():
            *_, pred, target = self.model.forward(self.patches, self.target_index)
            return np.mean((pred - target) ** 2)

        expected = {}
        original = {}
        for name, index in checks:
            param = getattr(self.model, name)
            initial = param[index]
            original[name] = initial
            param[index] = initial + eps
            plus = loss()
            param[index] = initial - eps
            minus = loss()
            param[index] = initial
            expected[name] = (plus - minus) / (2 * eps)

        lr = 1e-4
        self.model.step(self.patches, self.target_index, lr=lr, momentum=1)
        for name, index in checks:
            actual = (original[name] - getattr(self.model, name)[index]) / lr
            self.assertAlmostEqual(expected[name], actual, places=7)

    def test_training_predicts_more_than_position(self):
        metrics = run(seed=7, steps=800)
        initial, final = metrics["initial"], metrics["final"]
        self.assertLess(final["mse"], initial["mse"])
        self.assertLess(final["mse"], 0.1 * final["position_mean_mse"])
        self.assertGreater(final["target_feature_std"], 0.1)
        self.assertGreater(final["target_effective_rank"], 2.0)

    def test_reproducible_seed(self):
        self.assertEqual(run(seed=7, steps=10), run(seed=7, steps=10))


if __name__ == "__main__":
    unittest.main()
