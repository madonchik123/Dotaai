
"""Demo runner for BuildAnalyzer — now accepts command line arguments.

Usage examples:
  python src/demo.py                      # default example
  python src/demo.py --hero 1 --items 1,145 --time 600
  python src/demo.py --allies 5:29,2:125 --enemies 14:77,25:56
"""

import argparse
import json
import os
from build_analyzer import BuildAnalyzer


def parse_ids(s: str):
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_teammates(s: str):
    """Parse string like '5:29,2:125' -> [{hero_id:5, item_ids:[29]}, ...]"""
    if not s:
        return []
    out = []
    for part in s.split(","):
        if not part.strip():
            continue
        if ":" in part:
            h, items = part.split(":", 1)
            out.append({"hero_id": int(h), "item_ids": parse_ids(items.replace(";", ","))})
        else:
            out.append({"hero_id": int(part.strip()), "item_ids": []})
    return out


parser = argparse.ArgumentParser()
parser.add_argument("--hero", type=int, default=1, help="Your hero id (default: 1 = Anti-Mage)")
parser.add_argument("--items", type=str, default="", help="Comma-separated current item IDs (e.g. 1,145)")
parser.add_argument("--time", type=int, default=600, help="Current game time in seconds (default 600)")
parser.add_argument("--allies", type=str, default="", help="Allies as hero:items pairs, comma-separated (e.g. 5:29,2:125)")
parser.add_argument("--enemies", type=str, default="", help="Enemies as hero:items pairs, comma-separated")
args = parser.parse_args()

my_hero_id = args.hero
my_item_ids = parse_ids(args.items)
allies = parse_teammates(args.allies)
enemies = parse_teammates(args.enemies)
my_time = args.time

analyzer = BuildAnalyzer()
recommendation = analyzer.recommend_build(my_hero_id, my_item_ids, allies, enemies, my_time=my_time)

mappings_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'mappings.json')
if os.path.exists(mappings_path):
    with open(mappings_path, 'r', encoding='utf-8') as f:
        mappings = json.load(f)
    item_names = [mappings.get('items', {}).get(str(item_id), f"Unknown({item_id})") for item_id in recommendation]
else:
    item_names = [f"ID:{item_id}" for item_id in recommendation]

print("Input hero:", my_hero_id)
print("Current items:", my_item_ids)
print("Allies:", allies)
print("Enemies:", enemies)
print("Time (s):", my_time)
print('\nRecommended item IDs:', recommendation)
print('Recommended item names:', item_names)
