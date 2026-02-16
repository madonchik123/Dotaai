import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import os
import json
import requests
from flask import Flask, jsonify, request, send_from_directory, abort
from build_analyzer import BuildAnalyzer

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
ITEMS_PATH = os.path.join(BASE_DIR, 'data', 'items_constants.json')
MAPPINGS_PATH = os.path.join(BASE_DIR, 'data', 'mappings.json')
HEROES_URL = 'https://api.opendota.com/api/constants/heroes'

app = Flask(__name__, static_folder=STATIC_DIR)
analyzer = BuildAnalyzer()

# Load items data (from data/items_constants.json)
try:
    with open(ITEMS_PATH, 'r', encoding='utf-8') as f:
        ITEMS_CONST = json.load(f)
except Exception:
    ITEMS_CONST = {}

# Build id -> metadata map for items
ITEMS_BY_ID = {}
for internal_name, meta in ITEMS_CONST.items():
    try:
        iid = int(meta.get('id'))
    except Exception:
        continue
    img_path = meta.get('img', '')
    img_url = 'https://cdn.steamstatic.com' + img_path.split('?')[0] if img_path else ''
    ITEMS_BY_ID[iid] = {
        'id': iid,
        'internal_name': internal_name,
        'name': meta.get('dname') or meta.get('dname', internal_name),
        'img': img_url
    }

# Load local hero name fallbacks from mappings.json
HEROES_FALLBACK = {}
if os.path.exists(MAPPINGS_PATH):
    try:
        with open(MAPPINGS_PATH, 'r', encoding='utf-8') as f:
            mappings = json.load(f)
            # mappings['heroes'] maps display name -> id; invert it
            for name, hid in mappings.get('heroes', {}).items():
                HEROES_FALLBACK[str(hid)] = {'id': hid, 'localized_name': name}
    except Exception:
        HEROES_FALLBACK = {}

# Fetch OpenDota hero constants once (cached)
try:
    resp = requests.get(HEROES_URL, timeout=6)
    resp.raise_for_status()
    HEROES_CONST = resp.json() or {}
except Exception:
    HEROES_CONST = {}

# Convert HEROES_CONST to a list of objects {id, localized_name, img, icon}
HEROES_LIST = []
if HEROES_CONST:
    for hid_str, meta in HEROES_CONST.items():
        try:
            hid = int(hid_str)
        except Exception:
            continue
        img_path = meta.get('img', '')
        icon_path = meta.get('icon', '')
        img = 'https://cdn.steamstatic.com' + img_path.split('?')[0] if img_path else ''
        icon = 'https://cdn.steamstatic.com' + icon_path.split('?')[0] if icon_path else ''
        HEROES_LIST.append({'id': hid, 'name': meta.get('localized_name', meta.get('name', str(hid))), 'img': img, 'icon': icon})
else:
    # fallback to mapping names
    for hid_str, meta in HEROES_FALLBACK.items():
        HEROES_LIST.append({'id': int(hid_str), 'name': meta.get('localized_name', str(hid_str)), 'img': '', 'icon': ''})

# sort lists for deterministic UI
HEROES_LIST.sort(key=lambda x: x['id'])
ITEMS_LIST = sorted(list(ITEMS_BY_ID.values()), key=lambda x: x['id'])


@app.route('/')
def index():
    return send_from_directory(STATIC_DIR, 'test_website.html')


@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(STATIC_DIR, filename)


@app.route('/api/heroes')
def api_heroes():
    return jsonify(HEROES_LIST)


@app.route('/api/items')
def api_items():
    # return list of items (id, name, img)
    return jsonify(ITEMS_LIST)


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    payload = request.get_json(force=True)
    if not payload:
        return abort(400, 'JSON body required')

    my_hero_id = int(payload.get('my_hero_id', 1))
    my_item_ids = [int(x) for x in payload.get('my_item_ids', []) if x]
    allies = payload.get('allies', [])
    enemies = payload.get('enemies', [])
    my_time = int(payload.get('my_time', 600))

    # sanitize allies/enemies structure
    def fix_team(team):
        out = []
        for p in team[:5]:
            try:
                hid = int(p.get('hero_id', 0))
            except Exception:
                hid = 0
            item_ids = [int(x) for x in p.get('item_ids', [])[:1] if x]
            out.append({'hero_id': hid, 'item_ids': item_ids})
        return out

    allies_fixed = fix_team(allies)
    enemies_fixed = fix_team(enemies)

    recommended = analyzer.recommend_build(my_hero_id, my_item_ids, allies_fixed, enemies_fixed, my_time=my_time)

    # Convert recommended item IDs to standard Python int to avoid serialization issues
    recommended = [int(iid) for iid in recommended]

    # map recommendations to names + icons
    rec_with_meta = []
    for iid in recommended:
        name = ITEMS_BY_ID.get(int(iid), {}).get('name') or str(iid)
        img = ITEMS_BY_ID.get(int(iid), {}).get('img') or ''
        rec_with_meta.append({'id': iid, 'name': name, 'img': img})

    return jsonify({'recommended': rec_with_meta, 'requested': {'hero_id': my_hero_id, 'items': my_item_ids, 'time': my_time}})


if __name__ == '__main__':
    print('\nTest website available at http://127.0.0.1:5000 (press Ctrl-C to stop)')
    app.run(host='127.0.0.1', port=5000, debug=True)
