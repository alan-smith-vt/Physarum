"""Serve pre-generated slice data to the Three.js viewer.

    /                 the last design generated (_slices.bin / _meta.json)
    /<design>         any design kept by generate.py under out/preview/<design>/
    /<alias>          short names for the Pi box parts (ALIASES below)
    /studio           one viewer for designs and .goo files (studio.py, studio.html)
    /designs          index of everything available
"""
import json, os
from flask import Flask, Response, send_from_directory, send_file, redirect

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SLICES_FILE = os.path.join(SCRIPT_DIR, '_slices.bin')
META_FILE = os.path.join(SCRIPT_DIR, '_meta.json')
PREVIEW_DIR = os.path.join(SCRIPT_DIR, 'out', 'preview')

ALIASES = {
    'powerasm': 'light_power_box_assembly',      # assembled, components as layers
    'powerstand': 'light_power_box_stand',       # one piece, standing, tree supports
    'powerbox': 'light_power_box_plate_box',
    'powertray': 'light_power_box_plate_tray',
    'powerlid': 'light_power_box_lid_main',
    'baylid': 'light_power_box_lid_bay',
    'greenplates': 'light_power_box_small',     # light power box: clamp frame + buck bracket
    'battery': 'pi_box_bat_core',          # battery in the box
    'batteryFloor': 'pi_box_bat_lids',
    'batteryPanel': 'pi_box_bat_panel',
    'v3': 'pi_box_bat_core_v3',             # v3 concept: cameras as cartridges, Pi +6 X
    'v3cam': 'pi_box_cam_cartridge',
    'collar': 'stick_collar',               # split cone collar for the monopod stick
    'v3floor': 'pi_box_bat_floor_v3',
    'v3panel': 'pi_box_bat_panel_v3',          # front panel, L-hook edges
    'v3back': 'pi_box_bat_back_panel_v3',      # back panel: MagSafe recess, braces, window
    'bumper': 'bumper_coupon',                 # gyroid crush-pad coupon (generated at PREVIEW_SCALE 8)
    'v4doornames': 'pi_box_v4_door_names',      # door name font review (2026-11-03)
    'v4doorcart': 'pi_box_v4_door_cart_plate',  # cartridges + door A standing (2026-11-03)
    'v4floorplate': 'pi_box_v4_floor_plate',   # floor + glue-in lips (2026-11-03)
    'v4floor': 'pi_box_v4_floor',              # v4 fixed floor (UNAPPROVED)
    'v4door': 'pi_box_v4_door_a',              # v4 battery door, option A (UNAPPROVED)
    'v4fit': 'pi_box_v4_door_fit',             # door rail + plunger fit strip (UNAPPROVED)
}

app = Flask(__name__)
from studio import bp as _studio                                  # noqa: E402  /studio: designs + .goo files in one viewer
app.register_blueprint(_studio)

# Mtime-based cache per file — auto-picks up regenerated designs without a restart
_cache = {}


def _read_cached(filepath, binary=True):
    mtime = os.path.getmtime(filepath) if os.path.exists(filepath) else 0
    hit = _cache.get(filepath)
    if not hit or hit[0] != mtime:
        with open(filepath, 'rb' if binary else 'r') as f:
            hit = (mtime, f.read())
        _cache[filepath] = hit
    return hit[1]


def _design_dir(name):
    name = ALIASES.get(name, name)
    path = os.path.join(PREVIEW_DIR, name)
    return path if os.path.isfile(os.path.join(path, 'meta.json')) else None


@app.route("/")
def index():
    return send_from_directory(SCRIPT_DIR, "viewer.html")


@app.route("/meta")
def meta():
    return Response(_read_cached(META_FILE, binary=False), mimetype="application/json")


@app.route("/slices")
def slices():
    return Response(_read_cached(SLICES_FILE), mimetype="application/octet-stream")


@app.route("/designs")
def designs():
    have = sorted(os.listdir(PREVIEW_DIR)) if os.path.isdir(PREVIEW_DIR) else []
    back = {v: k for k, v in ALIASES.items()}
    rows = ''.join(f'<li><a href="/{back.get(d, d)}">{back.get(d, d)}</a> <span style="color:#777">{d}</span></li>'
                   for d in have)
    return (f'<body style="background:#0c0e12;color:#ccc;font:14px monospace;padding:20px">'
            f'<p><a href="/studio">Open the studio</a> (designs and .goo files in one viewer)</p><h3>designs</h3><ul>{rows}</ul><p><a href="/">/</a> = last generated</p></body>')


@app.route("/stl/<path:filename>")
def stl(filename):
    return send_file(os.path.join(PROJECT_ROOT, filename),
                     mimetype="application/octet-stream")


# ── face picker (2026-11-01): python face_pick.py <design> first; the choice goes to out/pick/<design>.json ──
PICK_DIR = os.path.join(SCRIPT_DIR, 'out', 'pick')


@app.route("/pick/<name>", methods=["GET", "POST"])
def pick_page(name):
    from flask import request
    if request.method == "POST":
        os.makedirs(PICK_DIR, exist_ok=True)
        with open(os.path.join(PICK_DIR, f'{name}.json'), 'w') as f:
            json.dump(request.get_json(), f, indent=1)
        return {"ok": True}
    if not os.path.isfile(os.path.join(PICK_DIR, f'{name}.stl')):
        return f"No mesh for '{name}': run  python face_pick.py {name}", 404
    return send_from_directory(SCRIPT_DIR, "face_picker.html")


@app.route("/pick_mesh/<name>")
def pick_mesh(name):
    return send_from_directory(PICK_DIR, name, mimetype="application/octet-stream")


@app.route("/<name>")
def design_page(name):
    if name.endswith('.js'):
        return send_from_directory(SCRIPT_DIR, name)
    if _design_dir(name):
        return send_from_directory(SCRIPT_DIR, "viewer.html")
    return f"No design '{name}' — see /designs (run generate.py {name} first)", 404


@app.route("/<name>/<item>")
def design_data(name, item):
    if item.endswith('.js'):                       # relative script paths from /<name>/
        return send_from_directory(SCRIPT_DIR, item)
    path = _design_dir(name)
    if not path:
        return "Not found", 404
    if item == 'meta':
        return Response(_read_cached(os.path.join(path, 'meta.json'), binary=False), mimetype="application/json")
    if item == 'slices':
        return Response(_read_cached(os.path.join(path, 'slices.bin')), mimetype="application/octet-stream")
    return "Not found", 404


if __name__ == "__main__":
    app.run(port=5555, debug=True)
