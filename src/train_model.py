"""train_model.py — improved Dota 2 item recommendation model.

Feature schema (matches build_analyzer.py and data_collector.py):
  - hero_id                        (categorical)
  - ally_hero_{0..3}               (4 allies, categorical)
  - enemy_hero_{0..4}              (5 enemies, categorical)
  - hero_item_{0..5}               (hero's 6 current items, categorical)
  - ally_{i}_item_{j} i∈0..3 j∈0..5  (4 allies × 6 item slots, categorical)
  - enemy_{i}_item_{j} i∈0..4 j∈0..5 (5 enemies × 6 item slots, categorical)
  - time                           (float, normalised by /3600)

Target: next_item (item ID)
"""

import os
import pickle
import joblib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Converts raw game-time seconds into a normalised float feature.
# A typical Dota 2 match lasts ~40 minutes (2 400 s); using 3 600 s (1 hour)
# keeps the value in [0, ~0.67] for most games and > 1.0 only for very long ones.
TIME_NORMALIZATION_FACTOR = 3600.0

N_ALLIES = 4
N_ENEMIES = 5
N_ITEM_SLOTS = 6  # per player


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _pad(lst, length, pad_value=0):
    lst = list(lst) if lst else []
    return (lst + [pad_value] * length)[:length]


def _build_row(r):
    """Convert one raw data dict into a flat feature list."""
    hero_id = int(r.get('hero_id') or 0)
    allies_heroes = _pad(r.get('allies_heroes') or [], N_ALLIES)
    enemies_heroes = _pad(r.get('enemies_heroes') or [], N_ENEMIES)
    hero_items = _pad(r.get('hero_items') or [], N_ITEM_SLOTS)

    raw_ally_items = list(r.get('allies_items') or [])
    raw_enemy_items = list(r.get('enemies_items') or [])
    allies_items = [_pad(raw_ally_items[i] if i < len(raw_ally_items) else [], N_ITEM_SLOTS)
                    for i in range(N_ALLIES)]
    enemies_items = [_pad(raw_enemy_items[i] if i < len(raw_enemy_items) else [], N_ITEM_SLOTS)
                     for i in range(N_ENEMIES)]

    time_val = float(r.get('time') or 0) / TIME_NORMALIZATION_FACTOR

    row = [hero_id]
    row.extend(int(x or 0) for x in allies_heroes)
    row.extend(int(x or 0) for x in enemies_heroes)
    row.extend(int(x or 0) for x in hero_items)
    for i in range(N_ALLIES):
        row.extend(int(x or 0) for x in allies_items[i])
    for i in range(N_ENEMIES):
        row.extend(int(x or 0) for x in enemies_items[i])
    row.append(time_val)
    return row


def _build_columns():
    cols = ['hero_id']
    cols += [f'ally_hero_{i}' for i in range(N_ALLIES)]
    cols += [f'enemy_hero_{i}' for i in range(N_ENEMIES)]
    cols += [f'hero_item_{j}' for j in range(N_ITEM_SLOTS)]
    for i in range(N_ALLIES):
        cols += [f'ally_{i}_item_{j}' for j in range(N_ITEM_SLOTS)]
    for i in range(N_ENEMIES):
        cols += [f'enemy_{i}_item_{j}' for j in range(N_ITEM_SLOTS)]
    cols.append('time')
    return cols


COLUMNS = _build_columns()
# All columns except 'time' are categorical integer IDs
CAT_COLS = [c for c in COLUMNS if c != 'time']
CAT_FEATURE_INDICES = [i for i, c in enumerate(COLUMNS) if c != 'time']


def preprocess_data(data):
    """Return (X: DataFrame, y: ndarray, encoders: dict)."""
    rows = [_build_row(r) for r in data]
    X = pd.DataFrame(rows, columns=COLUMNS)
    for col in CAT_COLS:
        X[col] = X[col].astype('category')
    X['time'] = X['time'].astype('float32')

    y = np.array([int(r.get('next_item') or 0) for r in data])

    encoders = {
        'feature_order': COLUMNS,
        'cat_feature_indices': CAT_FEATURE_INDICES,
    }
    return X, y, encoders


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data not found: {path}")
    with open(path, 'rb') as f:
        return pickle.load(f)


def train_model(X, y, cat_feature_indices=None, iterations=500, learning_rate=0.06,
                early_stopping_rounds=50, thread_count=None, use_gpu=False):
    if cat_feature_indices is None:
        cat_feature_indices = CAT_FEATURE_INDICES

    if HAS_CATBOOST:
        counts = Counter(y)
        can_stratify = all(v >= 2 for v in counts.values())
        if not can_stratify:
            print('Warning: some classes have < 2 samples — skipping stratified split')

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.12, random_state=42,
            stratify=(y if can_stratify else None)
        )

        params = dict(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=6,
            loss_function='MultiClass',
            random_seed=42,
            verbose=100,
        )
        if thread_count:
            params['thread_count'] = thread_count
        if use_gpu:
            params['task_type'] = 'GPU'

        model = CatBoostClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            cat_features=cat_feature_indices,
            use_best_model=True,
            early_stopping_rounds=early_stopping_rounds,
        )
        return model

    # Fallback: RandomForest
    from sklearn.ensemble import RandomForestClassifier
    print('CatBoost not available — using RandomForestClassifier')
    # Convert categories to integer codes for sklearn
    X_enc = X.copy()
    for col in X_enc.select_dtypes(['category']).columns:
        X_enc[col] = X_enc[col].cat.codes
    model = RandomForestClassifier(n_estimators=300, random_state=42,
                                   n_jobs=thread_count or -1)
    model.fit(X_enc, y)
    return model


def save_model(model, encoders, path, y=None):
    all_items = sorted(list(np.unique(y))) if y is not None else sorted(list(getattr(model, 'classes_', [])))
    joblib.dump({'model': model, 'encoders': encoders, 'all_items': all_items}, path)
    print(f"Model saved to {path}  ({len(all_items)} item classes)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Dota 2 build recommendation model')
    parser.add_argument('--data', type=str, default=os.path.join('data', 'match_data.pkl'))
    parser.add_argument('--output', type=str, default=os.path.join('models', 'build_model.pkl'))
    parser.add_argument('--fast', action='store_true', help='Faster training (fewer iterations)')
    parser.add_argument('--sample-size', type=int, default=None)
    parser.add_argument('--iterations', type=int, default=None)
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--use-gpu', action='store_true')
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Data not found at {args.data}. Run data_collector.py first.")
        exit(1)

    data = load_data(args.data)
    print(f"Loaded {len(data)} samples from {args.data}")

    if args.sample_size and args.sample_size < len(data):
        import random
        data = random.sample(data, args.sample_size)
        print(f"Sampled down to {len(data)} samples")

    X, y, encoders = preprocess_data(data)
    print(f"Feature matrix: {X.shape}  |  unique items (classes): {len(np.unique(y))}")

    iterations = args.iterations or (300 if args.fast else 500)
    early_stop = 40 if args.fast else 80
    lr = 0.1 if args.fast else 0.05
    threads = args.threads or os.cpu_count() or 4

    print(f"Training: iterations={iterations}, lr={lr}, early_stop={early_stop}, threads={threads}, gpu={args.use_gpu}")
    model = train_model(X, y,
                        cat_feature_indices=encoders['cat_feature_indices'],
                        iterations=iterations,
                        learning_rate=lr,
                        early_stopping_rounds=early_stop,
                        thread_count=threads,
                        use_gpu=args.use_gpu)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_model(model, encoders, args.output, y=y)