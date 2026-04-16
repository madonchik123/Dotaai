"""Demo / CLI for BuildAnalyzer.

Usage examples
--------------
  # Minimal — just your hero
  python src/demo.py --hero 1

  # Full context
  python src/demo.py \\
    --hero 1 \\
    --items 29,46 \\
    --time 900 \\
    --allies "5:29;46,2:125,8:" \\
    --enemies "14:77,25:56,10:,3:,7:" \\
    --top 5

Ally / enemy format: "hero_id:item1;item2;item3,hero_id:item1;item2"
  - separate heroes with commas
  - separate items for a hero with semicolons
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from build_analyzer import BuildAnalyzer


def _parse_ids(s: str):
    """'1,29,46' -> [1, 29, 46]  (warns on non-numeric tokens)"""
    if not s:
        return []
    result = []
    for x in s.split(","):
        x = x.strip()
        if x.isdigit():
            result.append(int(x))
        elif x:
            print(f"[warn] ignoring non-numeric item token: {x!r}", flush=True)
    return result


def _parse_teammates(s: str):
    """'5:29;46,2:125' -> [{'hero_id':5,'item_ids':[29,46]}, {'hero_id':2,'item_ids':[125]}]"""
    if not s:
        return []
    result = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            hero_str, items_str = part.split(":", 1)
            hero_id = int(hero_str.strip()) if hero_str.strip().isdigit() else 0
            item_ids = [int(x) for x in items_str.split(";") if x.strip().isdigit()]
        else:
            hero_id = int(part) if part.isdigit() else 0
            item_ids = []
        result.append({"hero_id": hero_id, "item_ids": item_ids})
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Dota 2 item build recommender",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--hero", type=int, required=True, help="Your hero ID")
    parser.add_argument("--items", type=str, default="",
                        help="Comma-separated current item IDs (e.g. 29,46)")
    parser.add_argument("--time", type=int, default=600,
                        help="Game time in seconds (default: 600)")
    parser.add_argument("--allies", type=str, default="",
                        help="Allies: 'hero_id:item1;item2,hero_id:item1' (up to 4)")
    parser.add_argument("--enemies", type=str, default="",
                        help="Enemies: 'hero_id:item1;item2,hero_id:item1' (up to 5)")
    parser.add_argument("--top", type=int, default=5,
                        help="Number of recommendations to show (default: 5)")
    args = parser.parse_args()

    my_hero_id = args.hero
    my_item_ids = _parse_ids(args.items)
    allies = _parse_teammates(args.allies)
    enemies = _parse_teammates(args.enemies)
    my_time = args.time

    analyzer = BuildAnalyzer()

    # Resolve mappings for display
    mappings_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'mappings.json')
    if os.path.exists(mappings_path):
        with open(mappings_path, 'r', encoding='utf-8') as f:
            mappings = json.load(f)
        hero_id_to_name = {v: k for k, v in mappings.get('heroes', {}).items()}
        item_id_to_name = mappings.get('items', {})
    else:
        hero_id_to_name = {}
        item_id_to_name = {}

    def hero_name(hid):
        return hero_id_to_name.get(hid, f"hero_{hid}")

    def item_name(iid):
        return item_id_to_name.get(str(iid), f"item_{iid}")

    print("=" * 60)
    print(f"Hero      : {hero_name(my_hero_id)} (id={my_hero_id})")
    print(f"Your items: {[item_name(i) for i in my_item_ids]}")
    print(f"Game time : {my_time}s")
    if allies:
        print("Allies    :")
        for a in allies:
            print(f"  {hero_name(a['hero_id'])} — items: {[item_name(i) for i in a['item_ids']]}")
    if enemies:
        print("Enemies   :")
        for e in enemies:
            print(f"  {hero_name(e['hero_id'])} — items: {[item_name(i) for i in e['item_ids']]}")
    print("=" * 60)

    recommendations = analyzer.recommend_build(
        my_hero_id, my_item_ids, allies, enemies, my_time=my_time, top_n=args.top
    )

    print(f"\nTop {args.top} recommended next items:")
    for rank, item_id in enumerate(recommendations, 1):
        print(f"  {rank}. {item_name(item_id)}  (id={item_id})")


if __name__ == "__main__":
    main()
