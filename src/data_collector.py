"""data_collector.py — threaded, proxy-aware Dota 2 match data collector.

Proxies are rotated round-robin across worker threads so each thread uses a
different IP, which spreads load and avoids per-IP rate limits from OpenDota.

Feature schema collected (mirrors train_model.py / build_analyzer.py):
  hero_id, allies_heroes[4], enemies_heroes[5],
  hero_items[6], allies_items[4][6], enemies_items[5][6],
  next_item (target), time (seconds), win (bool)
"""

import requests
import json
import os
import time
import pickle
import argparse
import itertools
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

BASE_URL = "https://api.opendota.com/api"

# ---------------------------------------------------------------------------
# Proxy helpers
# ---------------------------------------------------------------------------

# Each entry: "host:port:user:password"
DEFAULT_PROXIES = [
    "31.59.20.176:6754:ojvpkpme:n96g7yazms26",
    "198.23.239.134:6540:ojvpkpme:n96g7yazms26",
    "45.38.107.97:6014:ojvpkpme:n96g7yazms26",
    "107.172.163.27:6543:ojvpkpme:n96g7yazms26",
    "198.105.121.200:6462:ojvpkpme:n96g7yazms26",
    "216.10.27.159:6837:ojvpkpme:n96g7yazms26",
    "142.111.67.146:5611:ojvpkpme:n96g7yazms26",
    "191.96.254.138:6185:ojvpkpme:n96g7yazms26",
    "31.58.9.4:6077:ojvpkpme:n96g7yazms26",
    "23.26.71.145:5628:ojvpkpme:n96g7yazms26",
]

_proxy_cycle_lock = threading.Lock()
_proxy_iterator = None


def _build_proxy_dict(proxy_str: str) -> dict:
    """Convert 'host:port:user:pass' to a requests proxy dict."""
    parts = proxy_str.strip().split(":")
    if len(parts) == 4:
        host, port, user, password = parts
        url = f"http://{user}:{password}@{host}:{port}"
    elif len(parts) == 2:
        host, port = parts
        url = f"http://{host}:{port}"
    else:
        return {}
    return {"http": url, "https": url}


def _init_proxy_cycle(proxy_list):
    global _proxy_iterator
    with _proxy_cycle_lock:
        _proxy_iterator = itertools.cycle(proxy_list)


def _next_proxy() -> Optional[dict]:
    global _proxy_iterator
    with _proxy_cycle_lock:
        if _proxy_iterator is None:
            return None
        raw = next(_proxy_iterator)
    return _build_proxy_dict(raw)


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def _get(url, params=None, retries=3, timeout=30) -> Optional[requests.Response]:
    """GET with proxy rotation and exponential back-off."""
    for attempt in range(retries):
        proxy = _next_proxy()
        try:
            resp = requests.get(url, params=params, proxies=proxy, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429:
                wait = 2 ** attempt + 1
                print(f"[rate-limit] {url} — sleeping {wait}s")
                time.sleep(wait)
            else:
                print(f"[warn] {url} status {resp.status_code}")
                return None
        except requests.exceptions.RequestException as exc:
            print(f"[error] {url} attempt {attempt + 1}: {exc}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None


def fetch_heroes():
    resp = _get(f"{BASE_URL}/heroes")
    if resp:
        return resp.json()
    raise Exception("Failed to fetch heroes list")


def fetch_hero_matches(hero_id, limit=100):
    resp = _get(f"{BASE_URL}/heroes/{hero_id}/matches", params={"limit": limit})
    return resp.json() if resp else []


def fetch_match_details(match_id):
    resp = _get(f"{BASE_URL}/matches/{match_id}")
    return resp.json() if resp else None


def fetch_constants(resource):
    resp = _get(f"{BASE_URL}/constants/{resource}")
    return resp.json() if resp else {}


# ---------------------------------------------------------------------------
# Data processing helpers
# ---------------------------------------------------------------------------

def get_item_id(key, item_name_to_id):
    if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
        return int(key)
    return item_name_to_id.get(key, 0)


def _extract_samples_from_match(match_id, hero_id, item_name_to_id):
    """Fetch one match and return a list of training samples for *hero_id*."""
    details = fetch_match_details(match_id)
    if not details:
        return []

    player = next((p for p in details.get('players', []) if p.get('hero_id') == hero_id), None)
    if not player:
        return []

    player_slot = player['player_slot']
    player_radiant = player.get('isRadiant', player_slot < 128)
    radiant_win = details.get('radiant_win', False)
    win = (radiant_win and player_radiant) or (not radiant_win and not player_radiant)

    allies_slots = [
        p['player_slot'] for p in details['players']
        if p.get('isRadiant', p['player_slot'] < 128) == player_radiant
        and p['player_slot'] != player_slot
    ]
    enemies_slots = [
        p['player_slot'] for p in details['players']
        if p.get('isRadiant', p['player_slot'] < 128) != player_radiant
    ]

    slot_to_hero = {p['player_slot']: p.get('hero_id', 0) for p in details['players']}

    # Build chronological purchase log across all players
    all_purchases = []
    for p in details['players']:
        for entry in p.get('purchase_log', []):
            if entry.get('key') and entry['key'] != '0':
                all_purchases.append({
                    'time': entry['time'],
                    'key': entry['key'],
                    'player_slot': p['player_slot'],
                })
    all_purchases.sort(key=lambda x: x['time'])

    current_items = {p['player_slot']: [] for p in details['players']}
    samples = []

    for purchase in all_purchases:
        slot = purchase['player_slot']
        item_id = get_item_id(purchase['key'], item_name_to_id)
        current_items[slot].append(item_id)

        if slot != player_slot:
            continue
        if purchase['time'] < -120:
            continue

        # Snapshot of items before this purchase (the hero's current inventory)
        hero_items_before = list(current_items[player_slot][:-1])

        allies_heroes = [slot_to_hero.get(s, 0) for s in allies_slots]
        enemies_heroes = [slot_to_hero.get(s, 0) for s in enemies_slots]
        allies_items = [list(current_items[s]) for s in allies_slots]
        enemies_items = [list(current_items[s]) for s in enemies_slots]

        samples.append({
            'match_id': match_id,
            'hero_id': hero_id,
            'allies_heroes': allies_heroes,
            'enemies_heroes': enemies_heroes,
            'hero_items': hero_items_before,
            'allies_items': allies_items,
            'enemies_items': enemies_items,
            'next_item': item_id,
            'time': purchase['time'],
            'win': win,
        })

    return samples


# ---------------------------------------------------------------------------
# Main collection logic
# ---------------------------------------------------------------------------

def _collect_hero(hero, item_name_to_id, processed_matches_lock, processed_matches,
                  results_lock, results, matches_per_hero=100, workers=4):
    """Collect samples for a single hero using a thread pool for match fetching."""
    hero_id = hero['id']
    matches = fetch_hero_matches(hero_id, matches_per_hero)

    # Filter already-processed (match_id, hero_id) pairs
    to_fetch = []
    with processed_matches_lock:
        for m in matches:
            key = (m['match_id'], hero_id)
            if key not in processed_matches:
                processed_matches.add(key)
                to_fetch.append(m['match_id'])

    hero_samples = []

    def _worker(match_id):
        return _extract_samples_from_match(match_id, hero_id, item_name_to_id)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, mid): mid for mid in to_fetch}
        for future in as_completed(futures):
            try:
                samples = future.result()
                hero_samples.extend(samples)
            except Exception as exc:
                print(f"[error] match {futures[future]}: {exc}")

    with results_lock:
        results.extend(hero_samples)

    return len(hero_samples)


def collect_match_data(start_hero=0, end_hero=None, output_file='match_data_partial.pkl',
                       matches_per_hero=100, hero_workers=4, match_workers=8,
                       proxy_list=None):
    """Collect match data with optional proxy rotation and threading.

    Parameters
    ----------
    start_hero / end_hero : hero slice indices
    output_file           : destination pickle path
    matches_per_hero      : how many matches to pull per hero
    hero_workers          : concurrent heroes processed in parallel
    match_workers         : concurrent match detail fetches per hero
    proxy_list            : list of 'host:port:user:pass' strings; uses DEFAULT_PROXIES if None
    """
    if proxy_list is None:
        proxy_list = DEFAULT_PROXIES
    if proxy_list:
        _init_proxy_cycle(proxy_list)

    heroes = fetch_heroes()
    hero_map = {h['localized_name']: h['id'] for h in heroes}
    items = fetch_constants('items')
    item_map = {v['id']: v.get('dname', k) for k, v in items.items() if 'id' in v}
    item_name_to_id = {k: v['id'] for k, v in items.items() if 'id' in v}

    os.makedirs('data', exist_ok=True)
    save_data({'heroes': hero_map, 'items': item_map, 'item_name_to_id': item_name_to_id},
              os.path.join('data', 'mappings.json'))
    save_data(items, os.path.join('data', 'items_constants.json'))

    total_heroes = len(heroes)
    if end_hero is None:
        end_hero = total_heroes
    hero_slice = heroes[start_hero:end_hero]

    results = []
    results_lock = threading.Lock()
    processed_matches = set()
    processed_matches_lock = threading.Lock()

    def _hero_task(args):
        idx, hero = args
        name = hero['localized_name']
        print(f"[{idx}/{total_heroes}] Processing {name} ...")
        count = _collect_hero(hero, item_name_to_id, processed_matches_lock,
                              processed_matches, results_lock, results,
                              matches_per_hero=matches_per_hero,
                              workers=match_workers)
        with results_lock:
            total = len(results)
        print(f"[{idx}/{total_heroes}] {name}: {count} samples  (total so far: {total})")

    with ThreadPoolExecutor(max_workers=hero_workers) as pool:
        futures = [pool.submit(_hero_task, (start_hero + i + 1, h))
                   for i, h in enumerate(hero_slice)]
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                print(f"[error] hero task: {exc}")

    save_data(results, output_file)
    print(f"\nDone. {len(results)} samples saved to {output_file}")
    return results


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def save_data(data, path):
    if path.endswith('.json'):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    else:
        with open(path, 'wb') as f:
            pickle.dump(data, f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Dota 2 match data (threaded + proxy).")
    parser.add_argument('--start-hero', type=int, default=0)
    parser.add_argument('--end-hero', type=int, default=None)
    parser.add_argument('--output-file', type=str, default='data/match_data_partial.pkl')
    parser.add_argument('--matches-per-hero', type=int, default=100)
    parser.add_argument('--hero-workers', type=int, default=4,
                        help='Concurrent hero fetchers (default 4)')
    parser.add_argument('--match-workers', type=int, default=8,
                        help='Concurrent match detail fetchers per hero (default 8)')
    parser.add_argument('--no-proxies', action='store_true',
                        help='Disable proxy rotation (direct connection)')
    args = parser.parse_args()

    proxies = [] if args.no_proxies else DEFAULT_PROXIES
    collect_match_data(
        start_hero=args.start_hero,
        end_hero=args.end_hero,
        output_file=args.output_file,
        matches_per_hero=args.matches_per_hero,
        hero_workers=args.hero_workers,
        match_workers=args.match_workers,
        proxy_list=proxies,
    )
