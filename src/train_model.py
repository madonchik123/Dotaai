import os
import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# optional backend: prefer CatBoost when available (handles categorical features very well)
try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    from sklearn.ensemble import RandomForestClassifier
    CatBoostClassifier = None
    HAS_CATBOOST = False


def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"The file at {path} does not exist.")

    with open(path, 'rb') as f:
        try:
            return pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            raise ValueError(f"The file at {path} is either empty or corrupted.")


def _pad_list_get(lst, idx, pad_value=0):
    try:
        return lst[idx]
    except Exception:
        return pad_value


def preprocess_data(data):
    """Create a compact feature vector compatible with BuildAnalyzer.

    Feature order (23 features):
    - hero_id
    - allies_hero_0, enemies_hero_0, allies_item_0_first, enemies_item_0_first
    - ... (for 5 slots)
    - current_first_item
    - time (normalized)

    Using low-dimensional categorical features (integers) keeps memory small and
    lets CatBoost handle categories natively.
    """
    df = pd.DataFrame(data)

    n = len(df)
    rows = []
    for _, r in df.iterrows():
        hero_id = int(r.get('hero_id', 0) or 0)
        allies_heroes = r.get('allies_heroes', []) or []
        enemies_heroes = r.get('enemies_heroes', []) or []
        allies_items = r.get('allies_items', []) or []
        enemies_items = r.get('enemies_items', []) or []
        hero_items = r.get('hero_items', []) or []

        feat = [hero_id]
        # 5 slots for allies/enemies
        for i in range(5):
            feat.append(int(_pad_list_get(allies_heroes, i, 0) or 0))
            feat.append(int(_pad_list_get(enemies_heroes, i, 0) or 0))
            # use first item id for that ally/enemy (0 if none)
            ally_items_i = _pad_list_get(allies_items, i, []) or []
            enemy_items_i = _pad_list_get(enemies_items, i, []) or []
            feat.append(int(ally_items_i[0] if len(ally_items_i) > 0 else 0))
            feat.append(int(enemy_items_i[0] if len(enemy_items_i) > 0 else 0))

        # current hero's first item (0 if none)
        feat.append(int(hero_items[0] if len(hero_items) > 0 else 0))

        # time normalized
        time_val = float(r.get('time', 0) or 0) / 3000.0
        feat.append(time_val)

        rows.append(feat)

    # return a pandas DataFrame so CatBoost can detect categorical columns by dtype
    X = pd.DataFrame(rows, columns=['hero_id'] +
                                 [f'allies_hero_{i}' for i in range(5)] +
                                 [f'enemies_hero_{i}' for i in range(5)] +
                                 [f'allies_item_first_{i}' for i in range(5)] +
                                 [f'enemies_item_first_{i}' for i in range(5)] +
                                 ['current_first_item', 'time'])

    # categorical columns -> categorical dtype (CatBoost recognizes this)
    for col in X.columns[:-1]:
        X[col] = X[col].astype('category')
    X['time'] = X['time'].astype('float32')

    y = df['next_item'].values

    # metadata for saving so runtime code can map inputs the same way
    feature_order = list(X.columns)

    encoders = {
        'feature_order': feature_order,
        'cat_feature_indices': list(range(0, X.shape[1] - 1)),
    }

    return X, y, encoders


def train_model(X, y, cat_feature_indices=None, iterations=300, learning_rate=0.08, early_stopping_rounds=50, thread_count=None, use_gpu=False):
    """Train a model. Prefer CatBoost for categorical features; fall back to RandomForest.

    Parameters:
    - iterations: max boosting iterations (smaller => faster)
    - early_stopping_rounds: stop early when validation doesn't improve
    - thread_count: number of threads for CatBoost
    - use_gpu: whether to request GPU (CatBoost only)
    """
    if cat_feature_indices is None:
        cat_feature_indices = list(range(X.shape[1] - 1))

    if HAS_CATBOOST:
        cb_params = dict(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=6,
            loss_function='MultiClass',
            random_seed=42,
            verbose=100
        )
        if thread_count:
            cb_params['thread_count'] = thread_count
        if use_gpu:
            cb_params['task_type'] = 'GPU'

        model = CatBoostClassifier(**cb_params)

        # safe stratified split: only stratify when every class has >= 2 samples
        from collections import Counter
        counts = Counter(y)
        can_stratify = all(v >= 2 for v in counts.values())
        stratify_arg = y if can_stratify else None
        if not can_stratify:
            print('Warning: some classes have <2 samples — skipping stratified train/val split')

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.12, random_state=42, stratify=stratify_arg
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            cat_features=cat_feature_indices,
            use_best_model=True,
            early_stopping_rounds=early_stopping_rounds,
        )
        return model
    else:
        # fallback to a light RandomForest (still small memory footprint because X is low-dim)
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=thread_count or 1)
        model.fit(X, y)
        return model


def save_model(model, encoders, path, y=None):
    # save model + encoders + explicit list of classes (item IDs)
    if y is not None:
        all_items = sorted(list(np.unique(y)))
    else:
        all_items = sorted(list(getattr(model, 'classes_', [])))

    payload = {
        'model': model,
        'encoders': encoders,
        'all_items': all_items
    }
    joblib.dump(payload, path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train build recommendation model')
    parser.add_argument('--fast', action='store_true', help='Use faster training settings (fewer iterations, early stop)')
    parser.add_argument('--sample-size', type=int, default=None, help='Train on a random subset of this many samples')
    parser.add_argument('--iterations', type=int, default=None, help='Max iterations for booster')
    parser.add_argument('--threads', type=int, default=None, help='Number of threads to use')
    parser.add_argument('--use-gpu', action='store_true', help='Try to use GPU with CatBoost')
    args = parser.parse_args()

    data_path = os.path.join('data', 'match_data.pkl')
    if not os.path.exists(data_path):
        print("Data not found. Run data_collector.py first.")
        exit(1)

    data = load_data(data_path)

    # optional sampling for quick runs
    if args.sample_size is not None and args.sample_size < len(data):
        import random
        data = random.sample(data, args.sample_size)
        print(f"Training on sample_size={len(data)} (of {len(load_data(data_path))})")

    X, y, encoders = preprocess_data(data)

    # set training params
    if args.fast:
        iterations = args.iterations or 500  # Increase iterations for better training
        early_stop = 50  # Allow more rounds before stopping early
        lr = 0.1  # Slightly lower learning rate for stability
    else:
        iterations = args.iterations or 1000  # Higher iterations for thorough training
        early_stop = 100  # Allow more patience for early stopping
        lr = 0.05  # Lower learning rate for better convergence

    thread_count = args.threads or os.cpu_count() or 8  # Use more threads for faster training

    print(f"Training: iterations={iterations}, early_stop={early_stop}, threads={thread_count}, use_gpu={args.use_gpu}")
    model = train_model(X, y, cat_feature_indices=encoders['cat_feature_indices'], iterations=iterations, learning_rate=lr, early_stopping_rounds=early_stop, thread_count=thread_count, use_gpu=args.use_gpu)

    save_model(model, encoders, os.path.join('models', 'build_model.pkl'), y=y)
    print("Model trained and saved to models/build_model.pkl")