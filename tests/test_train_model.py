import unittest
import os
import tempfile
import joblib
from src import train_model


class TestTrainModelPipeline(unittest.TestCase):
    def test_preprocess_and_train_small(self):
        # create small synthetic dataset
        data = [
            {
                'hero_id': 1,
                'allies_heroes': [2,3],
                'enemies_heroes': [4,5],
                'hero_items': [36,44],
                'allies_items': [[29],[125],[],[],[]],
                'enemies_items': [[77],[56],[],[],[]],
                'time': 120,
                'next_item': 145
            },
            {
                'hero_id': 1,
                'allies_heroes': [2,6],
                'enemies_heroes': [4,7],
                'hero_items': [36],
                'allies_items': [[29],[0],[],[],[]],
                'enemies_items': [[77],[0],[],[],[]],
                'time': 600,
                'next_item': 166
            },
        ]

        X, y, enc = train_model.preprocess_data(data)
        self.assertEqual(X.shape[0], 2)
        model = train_model.train_model(X, y, cat_feature_indices=enc['cat_feature_indices'])
        tmp = tempfile.NamedTemporaryFile(delete=False)
        try:
            train_model.save_model(model, enc, tmp.name, y=y)
            saved = joblib.load(tmp.name)
            self.assertIn('model', saved)
            self.assertIn('encoders', saved)
            self.assertIn('all_items', saved)
        finally:
            os.unlink(tmp.name)


if __name__ == '__main__':
    unittest.main()
