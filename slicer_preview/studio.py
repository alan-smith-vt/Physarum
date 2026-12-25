"""Studio: one viewer for design previews and sliced .goo files (page: studio.html, http://localhost:5555/studio).

Both kinds become the same thing: a gzipped 8-bit occupancy volume (~0.24 mm, soft edges, so the page can raymarch smooth surfaces and
cut anywhere) plus per-layer numbers (area, unsupported area, floating spots). Print files are analysed once at full resolution, in
parallel, and cached in out/studio_cache; designs get theirs when generate.py runs (write_volume).
"""
import gzip, io, json, os, re, struct, subprocess, sys, threading, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from flask import Blueprint, Response, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
OUT, PREVIEW, CACHE = HERE / 'out', HERE / 'out' / 'preview', HERE / 'out' / 'studio_cache'
sys.path.insert(0, str(HERE.parent / 'chromosome'))
W, H, PX, PZ, LY = 15120, 6230, 0.014, 0.019, 0.05
FX, FZ, FY = 17, 13, 5                       # print pixels / layers per voxel: 0.238 x 0.247 x 0.25 mm
LIMIT = 8000.0                               # mm2 per layer: larger ones have split (PI_BOX_HANDOFF, resin rules)
S_LAYER = 10.8                               # s per layer, measured on the light power box (1110 layers, 200 min)
bp = Blueprint('studio', __name__)
jobs = {}                                    # key -> dict(done, total, error)


# ── numbers per layer ──
def layer_stats(cur, prev, dx, dz):
    """area, area with nothing within ~one pixel below, floating spots [(x, z) pixel centres]; bool images, dx x dz mm pixels."""
    from scipy import ndimage
    a = float(cur.sum()) * dx * dz
    if prev is None:
        return a, 0.0, []
    new = cur & ~ndimage.binary_dilation(prev, np.ones((3, 3)))
    if not new.any():
        return a, 0.0, []
    lab, n = ndimage.label(cur, np.ones((3, 3))); ok = np.zeros(n + 1, bool); ok[np.unique(lab[prev & cur])] = True; ok[0] = True
    spots = [tuple(float(q) for q in c[::-1]) for c in ndimage.center_of_mass(cur, lab, np.nonzero(~ok)[0])] if not ok.all() else []
    return a, float(new.sum()) * dx * dz, spots


def pack(vol, origin, step, layers, extra, bare=None):
    """Crop, gzip and describe a (y, z, x) uint8 volume; bare = the same without supports, cropped alike."""
    ys, zs, xs = (np.nonzero(vol.any(axis=a))[0] for a in ((1, 2), (0, 2), (0, 1)))
    lo = [max(int(q[0]) - 1, 0) for q in (xs, zs)]; hi = [int(q[-1]) + 2 for q in (xs, zs)]
    crop = lambda q: np.pad(q[:, lo[1]:hi[1], lo[0]:hi[0]], ((0, 1), (0, 1), (0, 1))); v = crop(vol)
    meta = dict(dims=[v.shape[2], v.shape[1], v.shape[0]], step=step, origin=[origin[0] + lo[0] * step[0], origin[1], origin[2] + lo[1] * step[2]],
                limit=LIMIT, plate=[W * PX, H * PZ], **layers, **extra)
    return (gzip.compress(v.tobytes(), 3), meta) if bare is None else (gzip.compress(v.tobytes(), 3), meta, gzip.compress(crop(bare).tobytes(), 3))


def summary(m):
    a = np.array(m['area']); dy = m['layer_mm']; w = max(int(round(1.0 / dy)), 1)
    d = a[:-w] - a[w:] if len(a) > w else np.zeros(1); j = int(d.argmax()); n = round(len(a) * dy / LY)
    m['checks'] = dict(peak=[float(a.max()), int(a.argmax())], drop=[float(a[j]), float(a[min(j + w, len(a) - 1)]), j], first=float(a[0]), ml=float(a.sum() * dy / 1000),
                       height=len(a) * dy, print_layers=n, minutes=(n * S_LAYER + 90) / 60, floating=len(m['islands']), over=int((a > LIMIT).sum()))
    return m


# ── print files ──
def _parse(path):
    from contextlib import redirect_stdout
    import goo_punch_hole_v2 as G
    with redirect_stdout(io.StringIO()):
        return G.parse_goo(Path(path).read_bytes())[1]


def _dec(rle):
    import goo_punch_hole_v2 as G
    return np.asarray(G.goo_decode(rle, W, H))[:, ::-1]          # the exporter mirrors x for the printer: undo it, so it matches the design


def _chunk(job):
    k0, rles, prev = job; acc = np.zeros((H // FZ, W // FX), np.uint32); out = []
    small = lambda i: i[::6, ::8] > 127
    p = small(_dec(prev)) if prev is not None else None
    for i, r in enumerate(rles):
        im = _dec(r); acc += (im[:H // FZ * FZ, :W // FX * FX] > 127).reshape(H // FZ, FZ, W // FX, FX).sum((1, 3), dtype=np.uint32)
        s = small(im); a, u, isl = layer_stats(s, p, PX * 8, PZ * 6)
        out.append((float((im > 127).sum()) * PX * PZ, u, [[k0 + i, round(x * 8 * PX - W * PX / 2, 1), round(z * 6 * PZ - H * PZ / 2, 1)] for x, z in isl])); p = s
    return k0, (acc * 255 // (FX * FZ * FY)).clip(0, 255).astype(np.uint8), out


def analyse_goo(path, key):
    try:
        L = [l[1] for l in _parse(path)]; N = len(L); jobs[key].update(total=N)
        vol = np.zeros((-(-N // FY), H // FZ, W // FX), np.uint8); area, unsup, isl = np.zeros(N), np.zeros(N), []
        with ProcessPoolExecutor(max(4, min(14, (os.cpu_count() or 8) - 4))) as ex:
            for f in [ex.submit(_chunk, (k, L[k:k + FY], L[k - 1] if k else None)) for k in range(0, N, FY)]:
                k0, plane, st = f.result(); vol[k0 // FY] = plane
                for i, (a, u, s) in enumerate(st):
                    area[k0 + i], unsup[k0 + i] = a, u; isl += s
                jobs[key]['done'] = k0 + len(st)
        gz, m = pack(vol, [-W * PX / 2, 0.0, -H * PZ / 2], [PX * FX, LY * FY, PZ * FZ],
                     dict(area=[round(float(a), 1) for a in area], unsupported=[round(float(a), 1) for a in unsup], islands=isl[:400], layer_mm=LY),
                     dict(kind='goo', name=Path(path).name, overlays=[], mb=round(os.path.getsize(path) / 1e6, 1)))
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / f'{key}.gz').write_bytes(gz); (CACHE / f'{key}.json').write_text(json.dumps(summary(m)))
        jobs.pop(key, None)
    except Exception as e:
        jobs[key]['error'] = f'{type(e).__name__}: {e}'


# ── designs: called by generate.py ──
def write_volume(pieces, bounds, folder, name):
    from compose import make_global_slice
    import printer
    ox, oy, oz, w, h, n = bounds; dx, dy, dz = printer.PX_MM, printer.LY_MM, printer.PZ_MM
    pool = 2 if w * h * n > 60e6 else 1
    part = [p for p in pieces if not p.get('support')]; two = 0 < len(part) < len(pieces)
    vol = np.zeros((-(-n // pool), h, w), np.uint16); bare = np.zeros_like(vol) if two else None; area, uns, isl, prev, bits = [], [], [], None, [[], []]
    for k in range(n):
        s = make_global_slice(pieces, bounds, k) > 0; vol[k // pool] += s
        bits[0].append(np.packbits(s, axis=1))
        if two: q = make_global_slice(part, bounds, k) > 0; bare[k // pool] += q; bits[1].append(np.packbits(q, axis=1))
        a, u, sp = layer_stats(s, prev, dx, dz); area.append(round(a, 1)); uns.append(round(u, 1)); prev = s
        isl += [[k, round(x * dx + ox, 1), round(z * dz + oz, 1)] for x, z in sp]
    from scipy.ndimage import gaussian_filter
    smooth = lambda v: gaussian_filter((v * (255 // pool)).astype(np.float32), 0.65).clip(0, 255).astype(np.uint8)      # the preview is hard-edged: smooths its steps
    gz, m, *rest = pack(smooth(vol), [ox, oy, oz], [dx, dy * pool, dz],
                 dict(area=area, unsupported=uns, islands=isl[:400], layer_mm=dy), dict(kind='design', name=name, supports=two), smooth(bare) if two else None)
    (Path(folder) / 'bare.gz').unlink(missing_ok=True)
    if two: (Path(folder) / 'bare.gz').write_bytes(rest[0])
    m['window'] = [round((m['origin'][0] - ox) / dx), round((m['origin'][2] - oz) / dz), w]
    for f, b in (('layers.npy', bits[0]), ('layers_bare.npy', bits[1])):      # every layer exactly, for the layer picture
        (Path(folder) / f).unlink(missing_ok=True)
        if b: np.save(Path(folder) / f, np.stack(b))
    (Path(folder) / 'volume.gz').write_bytes(gz); (Path(folder) / 'volume.json').write_text(json.dumps(summary(m)))


# ── routes ──
def _goo(name):
    p = OUT / name
    if not re.fullmatch(r'[\w.\-]+\.goo', name) or not p.is_file():
        return None, None
    s = p.stat(); return p, f'{p.stem}_{int(s.st_mtime)}_{s.st_size}'


def _design(name):
    from server import ALIASES
    d = PREVIEW / ALIASES.get(name, name)
    return d if re.fullmatch(r'[\w\-]+', name) and (d / 'meta.json').is_file() else None


@bp.route('/studio')
@bp.route('/studio/<path:_>')
def page(_=None):
    return send_from_directory(HERE, 'studio.html')


@bp.route('/api/sources')
def sources():
    d = [dict(kind='design', name=p.name, t=(p / 'meta.json').stat().st_mtime, ready=(p / 'volume.json').is_file()) for p in PREVIEW.iterdir() if (p / 'meta.json').is_file()]
    g = [dict(kind='goo', name=p.name, t=p.stat().st_mtime, mb=round(p.stat().st_size / 1e6), ready=(CACHE / f'{_goo(p.name)[1]}.json').is_file()) for p in OUT.glob('*.goo') if _goo(p.name)[0]]
    return jsonify(sorted(d + g, key=lambda s: -s['t']))


@bp.route('/api/open/<kind>/<name>')
def open_(kind, name):
    if kind == 'design':
        d = _design(name)
        if not d:
            return jsonify(error=f'No preview called {name}. Run: python generate.py {name}'), 404
        if (d / 'volume.json').is_file():
            m = json.loads((d / 'volume.json').read_text()); m['overlays'] = json.loads((d / 'meta.json').read_text()).get('overlays', []); m['v'] = int((d / 'volume.gz').stat().st_mtime)
            return jsonify(m)
        key = 'design_' + d.name
        if key not in jobs:
            jobs[key] = dict(done=0, total=0)

            def build():
                r = subprocess.run([sys.executable, 'generate.py', d.name], cwd=HERE, capture_output=True, text=True, encoding='utf-8', errors='replace')
                if (d / 'volume.json').is_file(): jobs.pop(key, None)
                else: jobs[key]['error'] = f'generate.py {d.name} failed: ' + (r.stderr or r.stdout).strip().splitlines()[-1][:200]
            threading.Thread(target=build, daemon=True).start()
    else:
        p, key = _goo(name)
        if not p:
            return jsonify(error=f'{name} is not in slicer_preview/out'), 404
        if (CACHE / f'{key}.json').is_file():
            return Response((CACHE / f'{key}.json').read_text(), mimetype='application/json')
        if key not in jobs:
            jobs[key] = dict(done=0, total=0); threading.Thread(target=analyse_goo, args=(p, key), daemon=True).start()
    j = jobs.get(key, {})
    if j.get('error'):
        jobs.pop(key, None); return jsonify(error=j['error']), 500
    return jsonify(busy=True, done=j.get('done', 0), total=j.get('total', 0)), 202


@bp.route('/api/volume/<kind>/<name>')
def volume(kind, name):
    f = _design(name) / ('bare.gz' if request.args.get('supports') == '0' else 'volume.gz') if kind == 'design' else CACHE / f'{_goo(name)[1]}.gz'
    return Response(f.read_bytes(), headers={'Content-Encoding': 'gzip', 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-cache'})


_rle = {}


@bp.route('/api/layer/<name>/<int:k>.png')
def layer_png(name, k):
    """One print layer at full resolution (cropped, at most ~2000 px wide): resin, what is new with nothing under it, what ended below."""
    from PIL import Image
    from scipy import ndimage
    p, key = _goo(name)
    if key not in _rle:
        _rle.clear(); _rle[key] = [l[1] for l in _parse(p)]
    L = _rle[key]; k = min(max(k, 0), len(L) - 1); m = json.loads((CACHE / f'{key}.json').read_text())
    x0, z0 = (int((m['origin'][i] + q) / s) for i, q, s in ((0, W * PX / 2, PX), (2, H * PZ / 2, PZ))); x1, z1 = x0 + m['dims'][0] * FX, z0 + m['dims'][1] * FZ
    q = max(1, (x1 - x0) // 2000 + 1)
    cut = lambda i: _dec(L[i])[max(z0, 0):z1:q, max(x0, 0):x1:q] > 127
    c = cut(k); b = cut(k - 1) if k else c; im = np.zeros((*c.shape, 4), np.uint8)
    im[b & ~c] = (120, 140, 145, 70); im[c] = (190, 178, 255, 255); im[c & ~ndimage.binary_dilation(b, iterations=2)] = (255, 122, 69, 255)
    f = io.BytesIO(); Image.fromarray(im).resize((c.shape[1], int(c.shape[0] * PZ / PX))).save(f, 'PNG', compress_level=1)
    return Response(f.getvalue(), mimetype='image/png', headers={'Cache-Control': 'max-age=3600'})


@bp.route('/api/design_layer/<name>/<int:k>.png')
def design_layer(name, k):
    """One preview layer exactly (the volume may merge two), coloured like layer_png; overhangs as counted in layer_stats."""
    from PIL import Image
    from scipy import ndimage
    d = _design(name); f = d and d / ('layers_bare.npy' if request.args.get('supports') == '0' else 'layers.npy')
    if not f or not f.is_file(): return '', 404
    L = np.load(f, mmap_mode='r'); m = json.loads((d / 'volume.json').read_text()); x0, z0, w = m['window']; k = min(max(k, 0), len(L) - 1)
    cut = lambda i: np.unpackbits(L[i], axis=1, count=w).astype(bool)[z0:z0 + m['dims'][1], x0:x0 + m['dims'][0]]
    c = cut(k); b = cut(k - 1) if k else c; im = np.zeros((m['dims'][1], m['dims'][0], 4), np.uint8); v = im[:c.shape[0], :c.shape[1]]
    v[b & ~c] = (120, 140, 145, 70); v[c] = (190, 178, 255, 255); v[c & ~ndimage.binary_dilation(b, np.ones((3, 3)))] = (255, 122, 69, 255)
    s = 3; q = io.BytesIO(); Image.fromarray(im).resize((im.shape[1] * s, round(im.shape[0] * s * m['step'][2] / m['step'][0])), Image.NEAREST).save(q, 'PNG', compress_level=1)
    return Response(q.getvalue(), mimetype='image/png', headers={'Cache-Control': 'max-age=3600'})


def _crop(job):
    rle, a, b, c, d = job; return _dec(rle)[a:b, c:d]


@bp.route('/api/focus/<kind>/<name>')
def focus(kind, name):
    """Every print voxel in a box round a point, nothing resampled: header line of JSON, then (y, z, x) bytes."""
    import tempfile
    from studio_focus import grid
    x, y, z = (float(request.args[q]) for q in 'xyz'); half = min(float(request.args.get('half', 3)), 4.0)
    if kind == 'design':
        d = _design(name); f = Path(tempfile.gettempdir()) / f'studio_focus_{os.getpid()}.npz'
        r = subprocess.run([sys.executable, 'studio_focus.py', d.name, *map(str, (x, y, z, half)), str(f), *(['nosupports'] if request.args.get('supports') == '0' else [])], cwd=HERE, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if r.returncode: return jsonify(error=(r.stderr.strip().splitlines() or ['failed'])[-1][:240]), 500
        with np.load(f) as q: v, o = q['v'], q['o'].tolist()
    else:
        p, key = _goo(name)
        if key not in _rle: _rle.clear(); _rle[key] = [l[1] for l in _parse(p)]
        L = _rle[key]; (i0, n), (k0, m), (j0, l) = grid(x + W * PX / 2, half, PX), grid(z + H * PZ / 2, half, PZ), grid(y, half, LY)
        i1, k1, j1 = min(i0 + n, W), min(k0 + m, H), min(j0 + l, len(L)); i0, k0, j0 = max(i0, 0), max(k0, 0), max(j0, 0)
        with ProcessPoolExecutor(10) as ex: v = np.stack(list(ex.map(_crop, [(L[j], k0, k1, i0, i1) for j in range(j0, j1)], chunksize=6)))
        o = [i0 * PX - W * PX / 2, j0 * LY, k0 * PZ - H * PZ / 2]
    head = json.dumps(dict(dims=[v.shape[2], v.shape[1], v.shape[0]], origin=o, step=[PX, LY, PZ])).encode() + b'\n'
    return Response(gzip.compress(head + v.tobytes(), 1), headers={'Content-Encoding': 'gzip', 'Content-Type': 'application/octet-stream'})


_pr = dict(t=0, d=None); _plock = threading.Lock()


@bp.route('/api/printer')
def printer_status():
    with _plock:
        if time.time() - _pr['t'] > 12:
            try:
                s = json.loads(subprocess.run([sys.executable, 'sdcp.py', 'status'], cwd=HERE, capture_output=True, text=True, timeout=15).stdout); q = s['PrintInfo']
                _pr['d'] = dict(on=True, file=q['Filename'], layer=q['CurrentLayer'], total=q['TotalLayer'], state=q['Status'], error=q['ErrorNumber'],
                                left=max(q['TotalTicks'] - q['CurrentTicks'], 0) / 6e4, resin=s.get('TempOfTank'), film=s.get('ReleaseFilm'))
            except Exception:
                _pr['d'] = dict(on=False)
            _pr['t'] = time.time()
        return jsonify(_pr['d'])


@bp.route('/api/upload', methods=['POST'])
def upload():
    f = request.files['file']; n = re.sub(r'[^\w.\-]', '_', f.filename)
    if not n.endswith('.goo'):
        return jsonify(error='Only .goo files can be opened this way'), 400
    p = OUT / n
    if p.exists():
        return jsonify(name=n, note='A file with that name was already in out/, so that one was opened')
    f.save(p); return jsonify(name=n)
