# Dota Build Analyzer AI Model

This AI model analyzes Dota 2 game states and recommends optimal item builds using machine learning trained on thousands of professional matches from OpenDota API.

## Project Structure

- `src/` - Source code for the analyzer, data collection, and training
- `data/` - Collected match data and mappings from OpenDota API
- `models/` - Trained ML models
- `tests/` - Unit tests
- `requirements.txt` - Python dependencies

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Collect match data from OpenDota (fetches ~1000 matches for 10 heroes as demo):
   ```bash
   python src/data_collector.py
   ```
3. Train the ML model:
   ```bash
   python src/train_model.py
   ```
4. Run the demo:
   ```bash
   python src/demo.py
   ```

### Model improvements ✅

- Training now uses **CatBoost** (fast and handles categorical features natively) with a compact, fixed-size feature vector — huge reduction in memory and training time compared to the previous one-hot/multilabel approach.
- If CatBoost is not installed, the trainer falls back to a lightweight RandomForest so the repo still runs.
- To get the best results: install `catboost` (added to `requirements.txt`) and re-train with collected match data.

## How It Works

The model collects match data including hero picks, item builds, and outcomes. It trains a multi-output classifier to predict item recommendations based on your hero, allies, and enemies. The analyzer uses this trained model to provide personalized build suggestions.

## Scaling Up

To collect data for all heroes (4-5k matches), change the limit in `data_collector.py` from `heroes[:10]` to `heroes` and adjust the match limit. Note: This will take time due to API rate limits.

## License

MIT
