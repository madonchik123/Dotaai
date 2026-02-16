import unittest
from model import DotaItemRecommender
import numpy as np

class TestDotaItemRecommender(unittest.TestCase):
    def test_fit_predict(self):
        X = np.random.rand(10, 5)
        y = np.random.randint(0, 3, 10)
        model = DotaItemRecommender()
        model.fit(X, y)
        preds = model.predict(X)
        self.assertEqual(len(preds), 10)

if __name__ == "__main__":
    unittest.main()
