"""data_collector.py — threaded, proxy-aware Dota 2 match data collector.

Each proxy is treated as an independent identity with its own OpenDota quota:
  • 60 calls / minute   (sliding-window enforced per proxy)
  • 3 000 calls / day   (hard cap per proxy; exhausted proxies are retired)

Worker threads request a proxy slot from ProxyManager, which blocks until a
slot is available on at least one proxy (or raises RuntimeError when all are
exhausted for the day).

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
import threading
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

BASE_URL = "https://api.opendota.com/api"

# OpenDota API limits (per IP / proxy)
RATE_LIMIT_PER_MINUTE = 60    # calls per 60-second sliding window
DAILY_CALL_LIMIT = 3000       # calls per calendar day

# Minimum purchase timestamp to include as a training sample (seconds from game start).
# OpenDota reports pre-game buys as negative timestamps down to about -90 s.
MIN_PURCHASE_TIME = -120

# ---------------------------------------------------------------------------
# Proxy helpers
# ---------------------------------------------------------------------------

# Proxy credentials can be overridden via the DOTA_PROXIES environment variable
# as a comma-separated list of "host:port:user:password" strings.
# The list below is used as a fallback when the environment variable is not set.
_DEFAULT_PROXY_LIST = [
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

def _load_proxies_from_env() -> list:
    """Return proxy list from DOTA_PROXIES env var, or fall back to the built-in list."""
    raw = os.environ.get("DOTA_PROXIES", "").strip()
    if raw:
        return [p.strip() for p in raw.split(",") if p.strip()]
    return list(_DEFAULT_PROXY_LIST)


# Public alias used by callers that don't pass proxy_list explicitly.
DEFAULT_PROXIES = _load_proxies_from_env()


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


# ---------------------------------------------------------------------------
# ProxyManager — enforces per-proxy rate & daily limits
# ---------------------------------------------------------------------------

class _ProxyState:
    """Per-proxy mutable state (all access must hold ProxyManager._lock)."""

    def __init__(self, raw: str):
        self.raw = raw
        self.proxy_dict = _build_proxy_dict(raw)
        # sliding-window timestamps of the last RATE_LIMIT_PER_MINUTE calls
        self.minute_window: collections.deque = collections.deque()
        self.daily_count: int = 0
        self.day_start: float = time.time()

    def _reset_day_if_needed(self):
        if time.time() - self.day_start >= 86400:
            self.daily_count = 0
            self.day_start = time.time()
            self.minute_window.clear()

    @property
    def daily_exhausted(self) -> bool:
        self._reset_day_if_needed()
        return self.daily_count >= DAILY_CALL_LIMIT

    def seconds_until_ready(self) -> float:
        """Return 0 if a call can be made right now, else seconds to wait."""
        self._reset_day_if_needed()
        if self.daily_count >= DAILY_CALL_LIMIT:
            return float('inf')
        now = time.time()
        # drop timestamps older than 60 s
        while self.minute_window and now - self.minute_window[0] >= 60:
            self.minute_window.popleft()
        if len(self.minute_window) < RATE_LIMIT_PER_MINUTE:
            return 0.0
        # must wait until the oldest call in the window is >60 s old
        return max(0.0, 60.0 - (now - self.minute_window[0]))

    def record_call(self):
        now = time.time()
        self.minute_window.append(now)
        self.daily_count += 1


class ProxyManager:
    """Thread-safe proxy dispatcher that respects per-proxy API limits.

    Usage::

        mgr = ProxyManager(proxy_list)
        proxy_dict, state = mgr.acquire()   # blocks until a slot is free
        try:
            # ... make HTTP request using proxy_dict ...
        finally:
            pass  # state already recorded inside acquire()
    """

    def __init__(self, proxy_list):
        self._states = [_ProxyState(p) for p in proxy_list]
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        # round-robin index so we spread load evenly
        self._rr_index = 0

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(1 for s in self._states if not s.daily_exhausted)

    def acquire(self, poll_interval: float = 0.25) -> tuple:
        """Block until a proxy is within its rate limit, then return (proxy_dict, state).

        Raises RuntimeError when every proxy has hit its daily cap.
        """
        while True:
            with self._lock:
                # Check if all proxies are daily-exhausted
                active = [s for s in self._states if not s.daily_exhausted]
                if not active:
                    raise RuntimeError(
                        "All proxies have reached their daily call limit (3 000/day). "
                        "Retry tomorrow or add more proxies."
                    )

                # Find the proxy with the smallest wait time (round-robin tie-break)
                best_state = None
                best_wait = float('inf')
                n = len(active)
                for i in range(n):
                    idx = (self._rr_index + i) % n
                    s = active[idx]
                    wait = s.seconds_until_ready()
                    if wait < best_wait:
                        best_wait = wait
                        best_state = s
                        best_idx = idx

                if best_wait <= 0:
                    # Advance round-robin so next call picks a different proxy
                    self._rr_index = (best_idx + 1) % n
                    best_state.record_call()
                    remaining_today = DAILY_CALL_LIMIT - best_state.daily_count
                    return best_state.proxy_dict, remaining_today

            # No proxy ready yet — wait outside the lock
            time.sleep(poll_interval)

    def status(self) -> str:
        with self._lock:
            parts = []
            for s in self._states:
                host = s.raw.split(":")[0]
                parts.append(f"{host}: {s.daily_count}/{DAILY_CALL_LIMIT} today")
            return " | ".join(parts)


# Module-level singleton — initialised by collect_match_data()
_proxy_manager: Optional[ProxyManager] = None


def _get_proxy_manager() -> Optional[ProxyManager]:
    return _proxy_manager


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def _get(url, params=None, retries=3, timeout=30) -> Optional[requests.Response]:
    """GET with ProxyManager-controlled proxy selection and exponential back-off.

    Each attempt acquires a fresh proxy slot so rate/daily accounting is always
    respected, even across retries on different proxies.
    """
    mgr = _get_proxy_manager()
    for attempt in range(retries):
        if mgr:
            try:
                proxy, remaining = mgr.acquire()
            except RuntimeError as exc:
                print(f"[fatal] {exc}")
                return None
        else:
            proxy = None
            remaining = None

        try:
            resp = requests.get(url, params=params, proxies=proxy, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429:
                # OpenDota is still throttling this IP — back off and retry
                wait = 2 ** attempt + 1
                print(f"[429] {url} proxy={list(proxy.values())[0] if proxy else 'direct'} "
                      f"— sleeping {wait}s")
                time.sleep(wait)
            else:
                print(f"[warn] {url} status={resp.status_code}")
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
        if purchase['time'] < MIN_PURCHASE_TIME:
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
    """Collect match data with threaded proxy-managed requests.

    Parameters
    ----------
    start_hero / end_hero : hero slice indices
    output_file           : destination pickle path
    matches_per_hero      : how many matches to pull per hero
    hero_workers          : concurrent heroes processed in parallel
    match_workers         : concurrent match detail fetches per hero
    proxy_list            : list of 'host:port:user:pass' strings; uses DEFAULT_PROXIES if None

    Rate limits respected per proxy
    --------------------------------
    • 60 calls / minute  — sliding-window enforced by ProxyManager.acquire()
    • 3 000 calls / day  — proxies that hit the cap are retired for the day;
                           collection stops if every proxy is exhausted.
    With 10 proxies that is a maximum of 30 000 match fetches per day.
    """
    global _proxy_manager
    if proxy_list is None:
        proxy_list = DEFAULT_PROXIES
    if proxy_list:
        _proxy_manager = ProxyManager(proxy_list)
        print(f"[proxy] Initialised {len(proxy_list)} proxies — "
              f"max {len(proxy_list) * DAILY_CALL_LIMIT:,} calls/day, "
              f"{len(proxy_list) * RATE_LIMIT_PER_MINUTE} calls/min combined")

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
        mgr = _get_proxy_manager()
        quota_info = f"  Proxy quota: {mgr.status()}" if mgr else ""
        print(f"[{idx}/{total_heroes}] {name}: {count} samples  (total so far: {total}){quota_info}")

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
