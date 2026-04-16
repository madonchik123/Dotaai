"""build_analyzer.py — runtime inference for the Dota 2 item recommender.

Inputs
------
  my_hero_id   : int
  my_item_ids  : list[int]  — your current items (up to 6)
  allies       : list[dict] — each dict has 'hero_id' and 'item_ids'
  enemies      : list[dict] — each dict has 'hero_id' and 'item_ids'
  my_time      : int        — game time in seconds

Output
------
  list[int] — top-N recommended next item IDs (ranked by model confidence)
"""

from typing import List, Dict
import json
import os
import pandas as pd
import numpy as np
import joblib

# Feature schema constants (must match train_model.py)
N_ALLIES = 4
N_ENEMIES = 5
N_ITEM_SLOTS = 6


def _pad(lst, length, pad_value=0):
    lst = list(lst) if lst else []
    return (lst + [pad_value] * length)[:length]


class BuildAnalyzer:
    def __init__(self):
        self.model_data = self._load_model()
        self.mappings = self._load_mappings()
        self.items_constants = self._load_items_constants()
        self.id_to_name = {v: k for k, v in self.mappings.get('item_name_to_id', {}).items()}

        if self.model_data:
            self.model = self.model_data['model']
            self.all_items = self.model_data.get('all_items') or sorted(
                getattr(self.model, 'classes_', []))
            self.encoders = self.model_data.get('encoders') or {}
        else:
            self.model = None
            self.all_items = []
            self.encoders = {}

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_model(self):
        path = os.path.join('models', 'build_model.pkl')
        if os.path.exists(path):
            return joblib.load(path)
        return None

    def _load_mappings(self):
        path = os.path.join('data', 'mappings.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {'heroes': {}, 'items': {}, 'item_name_to_id': {}}

    def _load_items_constants(self):
        path = os.path.join('data', 'items_constants.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}

    # ------------------------------------------------------------------
    # Feature building (must mirror train_model._build_row)
    # ------------------------------------------------------------------

    def _build_features(self, my_hero_id, my_item_ids, allies, enemies, my_time):
        allies_heroes = _pad([a.get('hero_id', 0) for a in allies], N_ALLIES)
        enemies_heroes = _pad([e.get('hero_id', 0) for e in enemies], N_ENEMIES)
        hero_items = _pad(my_item_ids, N_ITEM_SLOTS)

        allies_items = [_pad(allies[i]['item_ids'] if i < len(allies) else [], N_ITEM_SLOTS)
                        for i in range(N_ALLIES)]
        enemies_items = [_pad(enemies[i]['item_ids'] if i < len(enemies) else [], N_ITEM_SLOTS)
                         for i in range(N_ENEMIES)]

        row = [int(my_hero_id or 0)]
        row.extend(int(x or 0) for x in allies_heroes)
        row.extend(int(x or 0) for x in enemies_heroes)
        row.extend(int(x or 0) for x in hero_items)
        for i in range(N_ALLIES):
            row.extend(int(x or 0) for x in allies_items[i])
        for i in range(N_ENEMIES):
            row.extend(int(x or 0) for x in enemies_items[i])
        row.append(float(my_time or 0) / 3600.0)  # seconds → normalised hours
        return row

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def recommend_build(self,
                        my_hero_id: int,
                        my_item_ids: List[int],
                        allies: List[Dict],
                        enemies: List[Dict],
                        my_time: int = 600,
                        top_n: int = 5) -> List[int]:
        """Return top_n recommended next item IDs for the given game state."""
        if not self.model:
            fallback = [1, 50, 36, 145, 166]
            return [i for i in fallback if i not in set(my_item_ids)][:top_n]

        feature_row = self._build_features(my_hero_id, my_item_ids, allies, enemies, my_time)
        cols = self.encoders.get('feature_order')
        cat_indices = self.encoders.get('cat_feature_indices', [])

        if cols:
            X_df = pd.DataFrame([feature_row], columns=cols)
            for ci in cat_indices:
                col = X_df.columns[ci]
                X_df[col] = X_df[col].astype('category')

            if self.model.__class__.__name__ == 'CatBoostClassifier':
                probs = self.model.predict_proba(X_df)[0]
            else:
                for c in X_df.select_dtypes(['category']).columns:
                    X_df[c] = X_df[c].cat.codes
                probs = self.model.predict_proba(X_df.values)[0]
        else:
            probs = self.model.predict_proba(np.array([feature_row]))[0]

        owned = set(my_item_ids)
        item_probs = [
            (self.all_items[i], float(p))
            for i, p in enumerate(probs)
            if self.all_items[i] not in owned
        ]
        item_probs.sort(key=lambda x: x[1], reverse=True)
        return [item_id for item_id, _ in item_probs[:top_n]]

    def item_name(self, item_id: int) -> str:
        """Return the display name for an item ID."""
        name = self.id_to_name.get(item_id)
        if name:
            return name
        return self.mappings.get('items', {}).get(str(item_id), f"item_{item_id}")
