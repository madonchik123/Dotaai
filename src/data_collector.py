import requests
import json
import os
import time
import pickle
import argparse

BASE_URL = "https://api.opendota.com/api"

def fetch_heroes():
    response = requests.get(f"{BASE_URL}/heroes")
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception("Failed to fetch heroes")

def fetch_hero_matches(hero_id, limit=100):
    response = requests.get(f"{BASE_URL}/heroes/{hero_id}/matches", params={"limit": limit})
    if response.status_code == 200:
        return response.json()
    else:
        return []

def fetch_match_details(match_id):
    for attempt in range(3):
        try:
            response = requests.get(f"{BASE_URL}/matches/{match_id}", timeout=30)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"Failed to fetch match {match_id}, status: {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Error fetching match {match_id} (attempt {attempt+1}): {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                return None

def get_item_id(key, item_name_to_id):
    if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
        return int(key)
    else:
        return item_name_to_id.get(key, 0)

def fetch_constants(resource):
    for attempt in range(3):
        try:
            response = requests.get(f"{BASE_URL}/constants/{resource}", timeout=30)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"Failed to fetch {resource}, status: {response.status_code}")
                return {}
        except requests.exceptions.RequestException as e:
            print(f"Error fetching {resource} (attempt {attempt+1}): {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                return {}

def collect_match_data(start_hero=0, end_hero=None, output_file='match_data_partial.pkl'):
    heroes = fetch_heroes()
    hero_map = {h['localized_name']: h['id'] for h in heroes}
    items = fetch_constants('items')
    item_map = {v['id']: v.get('dname', k) for k, v in items.items() if 'id' in v}
    item_name_to_id = {k: v['id'] for k, v in items.items() if 'id' in v}

    # Save mappings
    save_data({'heroes': hero_map, 'items': item_map, 'item_name_to_id': item_name_to_id}, os.path.join('data', 'mappings.json'))
    save_data(items, os.path.join('data', 'items_constants.json'))

    data = []
    processed_matches = set()

    total_heroes = len(heroes)
    if end_hero is None:
        end_hero = total_heroes

    for idx, hero in enumerate(heroes[start_hero:end_hero], start=start_hero + 1):
        hero_id = hero['id']
        print(f"Processing hero {idx}/{total_heroes}: {hero['localized_name']}")
        matches = fetch_hero_matches(hero_id, 100)
        match_counter = 0
        hero_samples = 0
        for match in matches:
            match_id = match['match_id']
            if (match_id, hero_id) in processed_matches:
                print(f"Skipping already processed match {match_id} for hero {hero_id}")
                continue
            details = fetch_match_details(match_id)
            if details:
                player = next((p for p in details['players'] if p['hero_id'] == hero_id), None)
                if player:
                    player_slot = player['player_slot']
                    radiant = details['radiant_win']
                    player_radiant = player['isRadiant']
                    win = (radiant and player_radiant) or (not radiant and not player_radiant)

                    # Get allies and enemies slots
                    allies_slots = [p['player_slot'] for p in details['players'] if p['isRadiant'] == player_radiant and p['player_slot'] != player_slot]
                    enemies_slots = [p['player_slot'] for p in details['players'] if p['isRadiant'] != player_radiant]

                    # Collect all purchases
                    all_purchases = []
                    for p in details['players']:
                        for entry in p.get('purchase_log', []):
                            if 'key' in entry and entry['key'] != '0':
                                all_purchases.append({
                                    'time': entry['time'],
                                    'key': entry['key'],
                                    'player_slot': p['player_slot']
                                })
                    all_purchases.sort(key=lambda x: x['time'])

                    # Initialize current items
                    current_items = {p['player_slot']: [] for p in details['players']}

                    # Process purchases in order
                    for purchase in all_purchases:
                        slot = purchase['player_slot']
                        item_id = get_item_id(purchase['key'], item_name_to_id)
                        current_items[slot].append(item_id)

                        # If this purchase is for our hero, create a sample
                        if slot == player_slot:
                            hero_current_items = current_items[slot][:-1]  # items before this purchase
                            if purchase['time'] >= -120:  # Include early purchases including start buy and up to -120
                                allies_current_items = [current_items[s] for s in allies_slots]
                                enemies_current_items = [current_items[s] for s in enemies_slots]

                                data.append({
                                    'match_id': match_id,
                                    'hero_id': hero_id,
                                    'allies_heroes': [p['hero_id'] for p in details['players'] if p['player_slot'] in allies_slots],
                                    'enemies_heroes': [p['hero_id'] for p in details['players'] if p['player_slot'] in enemies_slots],
                                    'hero_items': hero_current_items,
                                    'allies_items': allies_current_items,
                                    'enemies_items': enemies_current_items,
                                    'next_item': item_id,
                                    'time': purchase['time'],
                                    'win': win
                                })
                                hero_samples += 1
            match_counter += 1
            if match_counter % 10 == 0:
                print(f"  Processed {match_counter}/100 matches for {hero['localized_name']} ({hero_samples} valid samples so far)")
            time.sleep(1)  # Faster rate limit
        print(f"Completed {hero['localized_name']}: {hero_samples} samples (Total data: {len(data)})")

    # Save partial data
    save_data(data, output_file)
    print(f"Data saved to {output_file}")

def save_data(data, path):
    if path.endswith('.json'):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    else:
        with open(path, 'wb') as f:
            pickle.dump(data, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect match data for a range of heroes.")
    parser.add_argument('--start-hero', type=int, default=0, help="Start index of heroes to process.")
    parser.add_argument('--end-hero', type=int, help="End index of heroes to process.")
    parser.add_argument('--output-file', type=str, default='match_data_partial.pkl', help="Output file to save the data.")

    args = parser.parse_args()
    collect_match_data(start_hero=args.start_hero, end_hero=args.end_hero, output_file=args.output_file)
