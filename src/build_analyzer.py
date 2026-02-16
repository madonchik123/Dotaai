from typing import List, Dict
import json
import os
import pandas as pd
import numpy as np
import joblib

class BuildAnalyzer:
    def __init__(self):
        self.model_data = self.load_model()
        self.mappings = self.load_mappings()
        self.items_constants = self.load_items_constants()
        self.id_to_name = {v: k for k, v in self.mappings.get('item_name_to_id', {}).items()}
        if self.model_data:
            self.model = self.model_data['model']
            # prefer explicit list saved with the model (keeps compatibility across backends)
            self.all_items = self.model_data.get('all_items') or sorted(getattr(self.model, 'classes_', []))
            # load encoders used at training time (feature order + cat feature indices)
            self.encoders = self.model_data.get('encoders', None)
        else:
            self.model = None
            self.all_items = []
            self.encoders = None

    def load_items_constants(self):
        path = os.path.join('data', 'items_constants.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {}

    def disassemble_item(self, item_id):
        """Return the components needed to build the item."""
        comps = self.get_components(item_id)
        return [self.id_to_name.get(c, str(c)) for c in comps]

    def load_model(self):
        path = os.path.join('models', 'build_model.pkl')
        if os.path.exists(path):
            return joblib.load(path)
        else:
            return None

    def load_mappings(self):
        path = os.path.join('data', 'mappings.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {'heroes': {}, 'items': {}}

    def recommend_build(self, my_hero_id: int, my_item_ids: List[int], allies: List[Dict], enemies: List[Dict], my_time: int = 600) -> List[int]:
        """
        Recommend a build based on:
        - my_hero_id: int, ID of your hero
        - my_item_ids: list of your current item IDs
        - allies: list of dicts with 'hero_id' and 'item_ids' for each teammate
        - enemies: list of dicts with 'hero_id' and 'item_ids' for each enemy
        - my_time: int, current game time in seconds (default 600)
        Returns: list of recommended item IDs
        """
        if not self.model:
            # Fallback
            all_possible_items = [1, 50, 36, 145, 166]  # sample IDs
            recommended = [item for item in all_possible_items if item not in my_item_ids]
            return recommended[:5]

        hero_id = my_hero_id
        allies_heroes = [a['hero_id'] for a in allies]
        allies_items = [a['item_ids'] for a in allies]
        enemies_heroes = [e['hero_id'] for e in enemies]
        enemies_items = [e['item_ids'] for e in enemies]
        
        # Pad to 5 for all lists
        def pad_list(lst, length=5, pad_value=0):
            return (lst + [pad_value] * length)[:length]

        # Prepare features as in train_model.py
        features = []
        features.append(hero_id)
        for i in range(5):
            features.append(pad_list(allies_heroes)[i] if len(allies_heroes) > i else 0)
            features.append(pad_list(enemies_heroes)[i] if len(enemies_heroes) > i else 0)
            features.append(pad_list(allies_items, 5, [0])[i][0] if len(pad_list(allies_items, 5, [0])[i]) > 0 else 0)
            features.append(pad_list(enemies_items, 5, [0])[i][0] if len(pad_list(enemies_items, 5, [0])[i]) > 0 else 0)
        features.append(my_item_ids[0] if my_item_ids else 0)
        features.append(float(my_time) / 3000)

        # If encoders are available (saved at training), build a DataFrame with the
        # same column order and categorical dtypes so CatBoost can predict correctly.
        if self.encoders:
            cols = self.encoders['feature_order']
            X_df = pd.DataFrame([features], columns=cols)
            # mark categorical columns
            for ci in self.encoders.get('cat_feature_indices', []):
                col = X_df.columns[ci]
                X_df[col] = X_df[col].astype('category')

            # If the loaded model is CatBoost, pass DataFrame with category dtypes.
            # Otherwise convert categorical columns to integer codes for sklearn models.
            if self.model.__class__.__name__ == 'CatBoostClassifier':
                probs = self.model.predict_proba(X_df)[0]
            else:
                # convert categories to numeric codes
                for c in X_df.select_dtypes(['category']).columns:
                    X_df[c] = X_df[c].cat.codes
                probs = self.model.predict_proba(X_df.values)[0]
        else:
            # legacy fallback: numpy array as before
            X = np.array([features])
            probs = self.model.predict_proba(X)[0]  # shape (n_classes,)
        
        # Get top items not owned, and filter basic components only for mid/late game
        owned_ids = set(my_item_ids)
        basic_components = set(range(1, 51))  # IDs 1 to 50 are mostly basic components
        if my_time < 300:  # Early game, allow basic components
            item_probs = [(self.all_items[i], prob) for i, prob in enumerate(probs) if self.all_items[i] not in owned_ids]
        else:
            item_probs = [(self.all_items[i], prob) for i, prob in enumerate(probs) if self.all_items[i] not in owned_ids and self.all_items[i] not in basic_components]
        item_probs.sort(key=lambda x: x[1], reverse=True)
        recommended_items = [item_id for item_id, _ in item_probs[:5]]
        
        recommended = recommended_items
        return recommended
