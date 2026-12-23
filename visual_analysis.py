"""
visual_analysis.py
Stage 4 (Compare) for "India After Dark: Andhra Pradesh" - and the shared logic that
grid_generator.py, app_streamlit.py and app_gradio.py all import.

As a module it provides:
  load()                      metadata, feature sets, UMAP positions, fingerprint colours
  similar(i, feature, k)      the k most similar squares by cosine similarity
  arrangement(name, feature)  grid of square indices for raster / random / similarity / growth / map
  render(grid, ...)           mosaic image of fingerprints, with optional highlights
  index_at(grid, x, y)        which square sits under a clicked pixel

Run directly it does the analysis step:
  python visual_analysis.py
  -> clusters each feature set into development groups (data/clusters.csv)
  -> prints a summary of each group, Sri City's look-alikes, a regional table
     and a convergence check, to start the findings.
"""

from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

META = Path("metadata.csv")
LIGHTS = Path("data/lights_log.npy")
CLUSTERS = Path("data/clusters.csv")
FEATURE_FILES = {"raw": "embeddings.npy", "norm": "embeddings_norm.npy", "stats": "embeddings_stats.npy"}
FEATURE_LABELS = {"raw": "Raw fingerprint (brightness level)",
                  "norm": "Normalised fingerprint (shape of growth)",
                  "stats": "Summary statistics"}
ARRANGEMENTS = ["raster", "random", "similarity", "tsne", "growth", "map"]
N_CLUSTERS = 6
COLORMAP = "inferno"
GAP_COLOUR = (18, 18, 24)
HIGHLIGHT = (0, 229, 255)
SELECTED = (255, 255, 255)

REGIONS = {
    "Srikakulam": "North Andhra", "Vizianagaram": "North Andhra", "Visakhapatnam": "North Andhra",
    "East Godavari": "Coastal Andhra", "West Godavari": "Coastal Andhra", "Krishna": "Coastal Andhra",
    "Guntur": "Coastal Andhra", "Prakasam": "Coastal Andhra", "Potti Sriramulu Nellore": "Coastal Andhra",
    "Kurnool": "Rayalaseema", "Anantapur": "Rayalaseema", "Y S R Kadapa": "Rayalaseema",
    "Chittoor": "Rayalaseema",
}


# ----------------------------------------------------------------------------
# Loading (cached, so apps load everything once)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load():
    meta = pd.read_csv(META)
    meta["region"] = meta["district"].map(REGIONS).fillna("Other")
    meta["landmark"] = meta["landmark"].fillna("")
    if CLUSTERS.exists():
        meta = meta.merge(pd.read_csv(CLUSTERS), on="id", how="left")
    features = {k: np.load(v) for k, v in FEATURE_FILES.items() if Path(v).exists()}
    umaps = {k: np.load(f"data/umap_{k}.npy") for k in features if Path(f"data/umap_{k}.npy").exists()}
    lights = np.load(LIGHTS)
    vmax = np.percentile(lights, 99.5)
    tiles = (matplotlib.colormaps[COLORMAP](np.clip(lights / vmax, 0, 1))[:, :, :3] * 255)
    tiles = tiles.astype(np.uint8).reshape(-1, 10, 12, 3)        # rows = years, cols = months
    return meta, features, umaps, tiles


@lru_cache(maxsize=1)
def layouts():
    """2D layouts per method and feature set: {"umap": {...}, "tsne": {...}}."""
    _, features, umaps, _ = load()
    tsnes = {k: np.load(f"data/tsne_{k}.npy") for k in features if Path(f"data/tsne_{k}.npy").exists()}
    return {"umap": umaps, "tsne": tsnes}


def index_of(square_id):
    meta = load()[0]
    hits = np.flatnonzero(meta["id"].to_numpy() == square_id)
    return int(hits[0]) if len(hits) else None


# ----------------------------------------------------------------------------
# Similarity
# ----------------------------------------------------------------------------
DISTANCE_FEATURES = {"raw"}   # compared by distance (actual brightness); the others by cosine


def neighbours_of(rows, feature="raw", k=10):
    """For each square index in `rows`: indices and similarity scores of its k closest squares.

    raw   -> Euclidean distance on log brightness; score = 1 / (1 + average monthly difference),
             so 1.0 = identical and the score falls as brightness levels drift apart
    norm, stats -> cosine similarity (features are L2-normalised, so cosine = dot product)"""
    x = load()[1][feature]
    rows = np.atleast_1d(rows)
    idx_out = np.empty((len(rows), k), dtype=np.int64)
    sim_out = np.empty((len(rows), k), dtype=np.float32)
    sq = (x.astype(np.float64) ** 2).sum(axis=1) if feature in DISTANCE_FEATURES else None
    for start in range(0, len(rows), 500):
        part = rows[start:start + 500]
        if feature in DISTANCE_FEATURES:
            d2 = sq[part][:, None] + sq[None, :] - 2 * (x[part].astype(np.float64) @ x.T)
            rms = np.sqrt(np.clip(d2, 0, None) / x.shape[1])
            score = 1 / (1 + rms)
        else:
            score = x[part] @ x.T
        score[np.arange(len(part)), part] = -np.inf
        top = np.argpartition(-score, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(score, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        idx_out[start:start + len(part)] = top
        sim_out[start:start + len(part)] = np.take_along_axis(score, top, axis=1)
    return idx_out, sim_out


def similar(i, feature="raw", k=10):
    """Indices and similarity scores of the k squares most like square i."""
    idx, sims = neighbours_of([i], feature, k)
    return idx[0], sims[0]


# ----------------------------------------------------------------------------
# Grid arrangements: each returns a 2D array of square indices (-1 = empty cell)
# ----------------------------------------------------------------------------
def latlon_to_utm44(lat, lon):
    """WGS84 latitude/longitude (degrees) -> UTM zone 44N easting/northing (metres)."""
    a, f, k0, lon0 = 6378137.0, 1 / 298.257223563, 0.9996, np.radians(81.0)
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi, lam = np.radians(lat), np.radians(lon)
    n = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t = np.tan(phi) ** 2
    c = ep2 * np.cos(phi) ** 2
    A = (lam - lon0) * np.cos(phi)
    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))
    east = k0 * n * (A + (1 - t + c) * A ** 3 / 6
                     + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * A ** 5 / 120) + 500000
    north = k0 * (m + n * np.tan(phi) * (A ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * A ** 4 / 24
                                         + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * A ** 6 / 720))
    return east, north


def _pack(order, ncols):
    n = len(order)
    nrows = int(np.ceil(n / ncols))
    grid = np.full(nrows * ncols, -1, dtype=np.int32)
    grid[:n] = order
    return grid.reshape(nrows, ncols)


def grid_from_points(xy):
    """Snap a 2D point cloud onto a regular grid while keeping neighbours together.

    RasterFairy-style recursive slicing (after Mario Klingemann's RasterFairy): the grid
    cells and the points are both cut in half along the longer side of the current region,
    the matching halves are paired up, and this repeats until every point has its own cell.
    Points that were close in the cloud end up close in the grid, in every direction."""
    n = len(xy)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    rows, cols = np.divmod(np.arange(n), ncols)            # the first n cells in reading order
    xy = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)
    px, py = xy[:, 0] * (ncols - 1), (1 - xy[:, 1]) * (nrows - 1)   # same orientation as the grid
    grid = np.full((nrows, ncols), -1, dtype=np.int32)
    stack = [(np.arange(n), np.arange(n))]
    while stack:
        pts, cells = stack.pop()
        if len(cells) == 1:
            grid[rows[cells[0]], cols[cells[0]]] = pts[0]
            continue
        r, c = rows[cells], cols[cells]
        if np.ptp(r) >= np.ptp(c):                         # cut across the rows
            cells = cells[np.lexsort((c, r))]
            pts = pts[np.argsort(py[pts], kind="stable")]
        else:                                              # cut across the columns
            cells = cells[np.lexsort((r, c))]
            pts = pts[np.argsort(px[pts], kind="stable")]
        half = len(cells) // 2
        stack.append((pts[:half], cells[:half]))
        stack.append((pts[half:], cells[half:]))
    return grid


@lru_cache(maxsize=16)
def arrangement(name, feature="raw"):
    meta, _, umaps, _ = load()
    n = len(meta)
    ncols = int(np.ceil(np.sqrt(n)))

    if name == "raster":                 # original order: IDs run north to south, west to east
        return _pack(np.arange(n), ncols)
    if name == "random":
        return _pack(np.random.default_rng(42).permutation(n), ncols)
    if name == "growth":                 # dimming (top left) to booming (bottom right)
        return _pack(np.argsort(meta["growth_log"].to_numpy(), kind="stable"), ncols)
    if name in ("similarity", "tsne"):    # UMAP or t-SNE cloud snapped onto the grid
        method = "umap" if name == "similarity" else "tsne"
        xy = layouts()[method].get(feature)
        if xy is None:
            raise ValueError(f"No {method} layout for '{feature}' yet - run python extract_features.py")
        return grid_from_points(xy)
    if name == "map":                    # every square at its real position on the map
        # The squares were cut on a 3 km grid in UTM zone 44N, so converting each centre back
        # to UTM metres puts it exactly in its own grid cell (no gaps, no overlaps).
        east, north = latlon_to_utm44(meta["lat"].to_numpy(), meta["lon"].to_numpy())
        col_ix, row_ix = np.floor(east / 3000).astype(int), np.floor(north / 3000).astype(int)
        r = row_ix.max() - row_ix
        c = col_ix - col_ix.min()
        grid = np.full((r.max() + 3, c.max() + 3), -1, dtype=np.int32)
        for i in np.argsort(-meta["brightness_2025"].to_numpy()):   # bright squares placed first
            rr, cc = r[i], c[i]
            if grid[rr, cc] != -1:                                   # collision: nearest free cell
                for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
                    if 0 <= rr + dr < grid.shape[0] and 0 <= cc + dc < grid.shape[1] \
                            and grid[rr + dr, cc + dc] == -1:
                        rr, cc = rr + dr, cc + dc
                        break
            if grid[rr, cc] == -1:
                grid[rr, cc] = i
        return grid
    raise ValueError(f"Unknown arrangement: {name}")


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
TILE_W, TILE_H = 12, 10    # one pixel per month at scale 1


def render(grid, scale=1, gap=1, highlight=(), selected=None):
    """Mosaic image of fingerprints laid out by `grid`; highlighted squares get a cyan frame."""
    tiles = load()[3]
    tw, th = TILE_W * scale, TILE_H * scale
    cw, ch = tw + gap, th + gap
    rows, cols = grid.shape
    canvas = np.zeros((rows * ch + gap, cols * cw + gap, 3), dtype=np.uint8)
    canvas[:] = GAP_COLOUR
    big = np.repeat(np.repeat(tiles, scale, axis=1), scale, axis=2) if scale > 1 else tiles
    for (r, c), i in np.ndenumerate(grid):
        if i >= 0:
            y, x = gap + r * ch, gap + c * cw
            canvas[y:y + th, x:x + tw] = big[i]
    img = Image.fromarray(canvas)
    return draw_highlights(img, grid, highlight, selected, scale, gap)


def draw_highlights(img, grid, highlight=(), selected=None, scale=1, gap=1, dim=None):
    """Copy of img with frames around highlighted squares (cyan) and the selected one (white).
    `dim` = optional set of square indices to keep bright; all other squares are darkened."""
    if not len(highlight) and selected is None and dim is None:
        return img
    img = img.copy()
    tw, th = TILE_W * scale, TILE_H * scale
    cw, ch = tw + gap, th + gap
    rows, cols = np.nonzero(grid >= 0)
    pos = dict(zip(grid[rows, cols].tolist(), zip(rows.tolist(), cols.tolist())))
    if dim is not None:
        arr = np.asarray(img).copy()
        for i, (r, c) in pos.items():
            if i not in dim:
                y, x = gap + r * ch, gap + c * cw
                arr[y:y + th, x:x + tw] = (arr[y:y + th, x:x + tw] * 0.18).astype(np.uint8)
        img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # Rings scale with the image so they stay visible when a big map is shrunk to fit a screen
    ring = max(10, img.width // 90)
    line = max(2, img.width // 700)
    marks = [(int(h), HIGHLIGHT, ring // 2) for h in highlight]
    if selected is not None:
        marks.append((int(selected), SELECTED, ring))
    for i, colour, radius in marks:
        if i in pos:
            r, c = pos[i]
            x0, y0 = gap + c * cw, gap + r * ch
            cx, cy = x0 + tw // 2, y0 + th // 2
            draw.rectangle([x0 - 2, y0 - 2, x0 + tw + 1, y0 + th + 1], outline=colour, width=2)
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=colour,
                         width=line + (2 if colour == SELECTED else 0))
    return img


def zoom_view(img, grid, i, tiles=24, scale=1, gap=1, out_px=480):
    """Close-up of the area around square i, cropped from an image made by render()/draw_highlights()."""
    hits = np.argwhere(grid == i)
    if not len(hits):
        return None
    r, c = hits[0]
    cw, ch = TILE_W * scale + gap, TILE_H * scale + gap
    cx, cy = gap + c * cw + cw // 2, gap + r * ch + ch // 2
    half_w, half_h = tiles * cw // 2, tiles * ch // 2
    box = (max(0, cx - half_w), max(0, cy - half_h),
           min(img.width, cx + half_w), min(img.height, cy + half_h))
    crop = img.crop(box)
    factor = out_px / max(crop.width, 1)
    return crop.resize((out_px, max(1, int(crop.height * factor))), Image.NEAREST)


def index_at(grid, x, y, scale=1, gap=1):
    """Square index under pixel (x, y) of an image made by render(), or None."""
    c = int((x - gap) // (TILE_W * scale + gap))
    r = int((y - gap) // (TILE_H * scale + gap))
    if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c] >= 0:
        return int(grid[r, c])
    return None


def fingerprint_image(i, scale=20):
    tile = load()[3][i]
    return Image.fromarray(np.repeat(np.repeat(tile, scale, axis=0), scale, axis=1))


# ----------------------------------------------------------------------------
# Photomosaic: a picture built from the fingerprint tiles themselves
# ----------------------------------------------------------------------------
def text_target(text="KREA", width=1500, height=600):
    """A simple target picture: bright letters on a dark background."""
    from PIL import ImageFont
    img = Image.new("L", (width, height), 25)
    draw = ImageDraw.Draw(img)
    font = None
    for name in ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"]:
        try:
            font = ImageFont.truetype(name, int(height * 0.7))
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    box = draw.textbbox((0, 0), text, font=font)
    x = (width - (box[2] - box[0])) / 2 - box[0]
    y = (height - (box[3] - box[1])) / 2 - box[1]
    draw.text((x, y), text, fill=255, font=font)
    return img


def photomosaic(target, cols=150, gap=1):
    """Rebuild `target` (any PIL image) out of fingerprint tiles.

    Each grid cell gets the tile whose average brightness matches the cell's brightness.
    Cells and tiles are both ranked from dark to bright and paired rank for rank, so every
    tile is used at most once (an exact match for a 1-D colour scale like inferno).
    Returns (mosaic image, grid of square indices)."""
    meta, _, _, tiles = load()
    tw, th = TILE_W, TILE_H
    rows = max(1, round(cols * (target.height / target.width) * (tw / th)))
    n = len(tiles)
    if rows * cols > n:                                   # never ask for more tiles than exist
        rows = n // cols
    cells = np.asarray(target.convert("L").resize((cols, rows), Image.BOX), dtype=float).ravel()
    tile_level = tiles.reshape(n, -1, 3).mean(axis=1).mean(axis=1)
    tile_order = np.argsort(tile_level)                   # dark -> bright
    # spread the chosen tiles evenly across the full brightness range
    picks = tile_order[np.linspace(0, n - 1, rows * cols).astype(int)]
    grid = np.empty(rows * cols, dtype=np.int32)
    shuffle = np.random.default_rng(7).permutation(rows * cols)   # equal-brightness cells get tiles in random order
    grid[shuffle[np.argsort(cells[shuffle], kind="stable")]] = picks
    grid = grid.reshape(rows, cols)
    return render(grid, scale=1, gap=gap), grid


# ----------------------------------------------------------------------------
# 3D "light city": every square as a glowing column, taller = brighter
# ----------------------------------------------------------------------------
YEARS = list(range(2016, 2026))


@lru_cache(maxsize=1)
def yearly_brightness():
    """Average brightness per square per year, shape (n_squares, 10), in nW/cm2/sr."""
    lights = np.load(LIGHTS)
    return np.expm1(lights).reshape(-1, 10, 12).mean(axis=2)


def deck_3d(center, year=2025, radius_km=60, highlight=()):
    """pydeck Deck of squares within radius_km of square `center` (None = whole state)."""
    import pydeck as pdk
    meta, _, _, _ = load()
    yb = yearly_brightness()[:, YEARS.index(year)]
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    if center is None:
        keep = np.ones(len(meta), dtype=bool)
        c_lat, c_lon, zoom = lat.mean(), lon.mean(), 6.2
    else:
        c_lat, c_lon = lat[center], lon[center]
        dist = np.hypot((lat - c_lat) * 111.0, (lon - c_lon) * 111.0 * np.cos(np.radians(c_lat)))
        keep = dist <= radius_km
        zoom = 9.3 if radius_km <= 40 else 8.6 if radius_km <= 80 else 7.6
    vmax = np.log1p(np.percentile(yearly_brightness(), 99.5))
    level = np.clip(np.log1p(yb) / vmax, 0, 1)
    rgb = (matplotlib.colormaps[COLORMAP](level)[:, :3] * 255).astype(int)
    hl = set(int(h) for h in highlight)

    df = meta.loc[keep, ["id", "district", "landmark", "lat", "lon"]].copy()
    idx = np.flatnonzero(keep)
    df["brightness"] = yb[idx].round(2)
    df["height"] = np.log1p(yb[idx]) * 4000 + 100      # log scale keeps villages visible beside cities
    colours = []
    for i in idx:
        if center is not None and i == center:
            colours.append([255, 255, 255, 255])
        elif i in hl:
            colours.append([0, 229, 255, 255])
        else:
            colours.append([*rgb[i].tolist(), 230])
    df["colour"] = colours
    df["name"] = df["landmark"].where(df["landmark"] != "", df["id"])

    columns = pdk.Layer(
        "ColumnLayer", df, get_position=["lon", "lat"], get_elevation="height",
        elevation_scale=1, radius=1350, disk_resolution=4, angle=45,
        get_fill_color="colour", pickable=True, extruded=True, auto_highlight=True)
    labels = df[df["landmark"] != ""].copy()
    labels["label_height"] = labels["height"] + 1500
    text = pdk.Layer(
        "TextLayer", labels, get_position=["lon", "lat", "label_height"], get_text="name",
        get_size=15, get_color=[255, 255, 255], get_alignment_baseline="'bottom'",
        billboard=True)
    view = pdk.ViewState(latitude=float(c_lat), longitude=float(c_lon), zoom=zoom,
                         pitch=55, bearing=-25)
    return pdk.Deck(
        layers=[columns, text], initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={"text": "{name}\n{district}\nBrightness " + str(year) + ": {brightness}"})



# ----------------------------------------------------------------------------
# "Snap to grid" animation: fingerprints glide from the cloud into the grid
# ----------------------------------------------------------------------------
def tile_colours():
    """Average colour of each fingerprint, (n, 3) uint8."""
    return load()[3].reshape(len(load()[3]), -1, 3).mean(axis=1).astype(np.uint8)


def _snap_positions(method, feature, width, height, margin=20):
    xy = layouts()[method][feature]
    xy = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)
    grid = arrangement("similarity" if method == "umap" else "tsne", feature)
    rows, cols = grid.shape
    cell = min((width - 2 * margin) / cols, (height - 2 * margin) / rows)
    x0 = margin + xy[:, 0] * (width - 2 * margin)
    y0 = margin + (1 - xy[:, 1]) * (height - 2 * margin)
    x1, y1 = np.zeros(len(xy)), np.zeros(len(xy))
    rr, cc = np.nonzero(grid >= 0)
    idx = grid[rr, cc]
    ox = (width - cols * cell) / 2
    oy = (height - rows * cell) / 2
    x1[idx], y1[idx] = ox + cc * cell, oy + rr * cell
    return x0, y0, x1, y1, max(cell, 1.5)


def snap_animation_html(method="tsne", feature="norm", width=900, height=760):
    """Self-contained HTML page: a canvas where every square glides from its t-SNE/UMAP
    position into its grid cell (and back)."""
    import json
    x0, y0, x1, y1, cell = _snap_positions(method, feature, width, height)
    col = tile_colours()
    data = json.dumps({"x0": np.round(x0, 1).tolist(), "y0": np.round(y0, 1).tolist(),
                       "x1": np.round(x1, 1).tolist(), "y1": np.round(y1, 1).tolist(),
                       "c": [f"rgb({r},{g},{b})" for r, g, b in col.tolist()], "s": round(cell, 2)})
    label = "t-SNE" if method == "tsne" else "UMAP"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#0e0f14;font:13px sans-serif;color:#ddd}}
#bar{{display:flex;gap:8px;align-items:center;padding:8px 4px}}
button{{background:#2a2d3a;color:#eee;border:1px solid #444;border-radius:6px;padding:6px 12px;cursor:pointer}}
canvas{{display:block;width:100%;max-width:{width}px}}</style></head><body>
<div id="bar"><button id="go">&#9654; Snap to grid</button><button id="back">&#9664; Back to {label} cloud</button>
<span id="st">{label} cloud: similar places sit close together</span></div>
<canvas id="cv" width="{width}" height="{height}"></canvas>
<script>
const D = {data};
const cv = document.getElementById("cv"), ctx = cv.getContext("2d"), st = document.getElementById("st");
let t = 0, target = 0, last = null;
const ease = u => u < 0.5 ? 4*u*u*u : 1 - Math.pow(-2*u + 2, 3) / 2;
function draw() {{
  ctx.fillStyle = "#0e0f14"; ctx.fillRect(0, 0, cv.width, cv.height);
  const e = ease(t), s = 1.6 + (D.s - 1.6) * e;
  for (let i = 0; i < D.x0.length; i++) {{
    ctx.fillStyle = D.c[i];
    ctx.fillRect(D.x0[i] + (D.x1[i] - D.x0[i]) * e, D.y0[i] + (D.y1[i] - D.y0[i]) * e, s, s);
  }}
}}
function step(ts) {{
  if (last === null) last = ts;
  const dt = (ts - last) / 2500; last = ts;
  t = target > t ? Math.min(target, t + dt) : Math.max(target, t - dt);
  draw();
  if (t !== target) requestAnimationFrame(step);
  else {{ last = null; st.textContent = t === 1 ? "Grid: the same neighbours, now in tidy rows" :
         "{label} cloud: similar places sit close together"; }}
}}
function run(to) {{ target = to; st.textContent = to ? "Snapping..." : "Returning..."; last = null; requestAnimationFrame(step); }}
document.getElementById("go").onclick = () => run(1);
document.getElementById("back").onclick = () => run(0);
draw(); setTimeout(() => run(1), 1200);
</script></body></html>"""


def snap_animation_gif(path, method="tsne", feature="norm", size=640, frames=40, hold=12):
    """Save the snap-to-grid animation as a GIF (for the report, README and video)."""
    x0, y0, x1, y1, cell = _snap_positions(method, feature, size, size)
    col = [tuple(c) for c in tile_colours().tolist()]
    imgs = []
    for k in range(frames + 1):
        u = k / frames
        e = 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2
        sz = 1.6 + (cell - 1.6) * e
        img = Image.new("RGB", (size, size), (14, 15, 20))
        d = ImageDraw.Draw(img)
        xs, ys = x0 + (x1 - x0) * e, y0 + (y1 - y0) * e
        for x, y, c in zip(xs, ys, col):
            d.rectangle([x, y, x + sz, y + sz], fill=c)
        imgs.append(img)
    seq = [imgs[0]] * hold + imgs + [imgs[-1]] * hold * 2
    seq[0].save(path, save_all=True, append_images=seq[1:], duration=60, loop=0)


# ----------------------------------------------------------------------------
# Linked views: a t-SNE / UMAP scatter tied to the map
# ----------------------------------------------------------------------------
GROUP_COLOURS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
                 (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]


def point_colours(feature, colour_by="Development group"):
    meta = load()[0]
    if colour_by == "Development group" and f"cluster_{feature}" in meta:
        g = meta[f"cluster_{feature}"].fillna(0).astype(int).to_numpy()
        return np.array([GROUP_COLOURS[k % len(GROUP_COLOURS)] for k in g], dtype=np.uint8)
    yb = yearly_brightness()[:, -1]
    level = np.clip(np.log1p(yb) / np.log1p(np.percentile(yb, 99.5)), 0, 1)
    return (matplotlib.colormaps[COLORMAP](level)[:, :3] * 255).astype(np.uint8)


def _scatter_pixels(method, feature, width, height, margin=16):
    xy = layouts()[method][feature]
    lo, span = xy.min(axis=0), np.maximum(np.ptp(xy, axis=0), 1e-9)
    px = margin + (xy[:, 0] - lo[0]) / span[0] * (width - 2 * margin)
    py = margin + (1 - (xy[:, 1] - lo[1]) / span[1]) * (height - 2 * margin)
    return px, py


def scatter_image(method, feature, colour_by="Development group", chosen=(), selected=None,
                  width=820, height=680):
    """PIL image of the t-SNE/UMAP scatter. Chosen points stay bright, the rest fade;
    the selected square is marked with a white ring."""
    px, py = _scatter_pixels(method, feature, width, height)
    col = point_colours(feature, colour_by)
    img = Image.new("RGB", (width, height), (14, 15, 20))
    d = ImageDraw.Draw(img)
    chosen = set(int(i) for i in chosen)
    faded = (col * 0.25 + 14).astype(np.uint8) if chosen else col
    order = np.argsort([i in chosen for i in range(len(px))], kind="stable")   # chosen drawn last
    for i in order:
        c = tuple(col[i]) if (not chosen or i in chosen) else tuple(faded[i])
        r = 2.2 if i in chosen else 1.5
        d.ellipse([px[i] - r, py[i] - r, px[i] + r, py[i] + r], fill=c)
    if selected is not None:
        x, y = px[selected], py[selected]
        d.ellipse([x - 11, y - 11, x + 11, y + 11], outline=(255, 255, 255), width=3)
    if colour_by == "Development group":
        _draw_group_legend(img, feature)
    return img


def _draw_group_legend(img, feature):
    """Small colour key (group name per colour) in the top-left corner of a scatter image."""
    t = group_summary(feature)
    if t is None:
        return
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", 13)
        except OSError:
            font = ImageFont.load_default()
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    row_h, pad = 18, 8
    w = 16 + max(int(d.textlength(n, font=font)) for n in t["name"]) + 2 * pad
    d.rectangle([6, 6, 6 + w, 6 + pad * 2 + row_h * len(t)], fill=(14, 15, 20, 215))
    for k, (g, row) in enumerate(t.iterrows()):
        y = 6 + pad + k * row_h
        c = GROUP_COLOURS[int(g) % len(GROUP_COLOURS)]
        d.ellipse([6 + pad, y + 3, 6 + pad + 10, y + 13], fill=c + (255,))
        d.text((6 + pad + 16, y), row["name"], fill=(235, 235, 235, 255), font=font)
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def points_near(method, feature, x, y, radius, width=820, height=680):
    """Indices of squares whose scatter dot lies within `radius` pixels of (x, y)."""
    px, py = _scatter_pixels(method, feature, width, height)
    return np.flatnonzero(np.hypot(px - x, py - y) <= radius)


def selection_summary(chosen):
    """Short markdown summary of a set of chosen squares."""
    meta = load()[0]
    chosen = np.asarray(sorted(set(int(i) for i in chosen)))
    if not len(chosen):
        return "Nothing selected yet."
    sub = meta.loc[chosen]
    top = sub["district"].value_counts().head(5)
    lines = [f"**{len(chosen):,} squares selected** "
             f"({len(chosen) / len(meta):.1%} of the state)",
             f"- Median brightness: {sub['brightness_2016'].median():.2f} (2016) → "
             f"{sub['brightness_2025'].median():.2f} (2025); state median "
             f"{meta['brightness_2025'].median():.2f} (2025)",
             f"- Median growth: {sub['growth_log'].median():+.3f} (state {meta['growth_log'].median():+.3f})",
             "- Top districts: " + ", ".join(f"{d} ({n})" for d, n in top.items())]
    for feat in ("norm", "raw"):
        names = group_names(feat)
        if names:
            mix = sub[f"cluster_{feat}"].astype(int).map(names).value_counts().head(3)
            label = "pattern of change" if feat == "norm" else "brightness level"
            lines.append(f"- Groups by {label}: " + ", ".join(f"{n} ({c})" for n, c in mix.items()))
    named = [x for x in sub["landmark"] if x]
    if named:
        lines.append("- Landmarks inside: " + ", ".join(named))
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Development groups: automatic plain names
# ----------------------------------------------------------------------------
RAW_TIER_NAMES = ["Dark countryside", "Dim villages", "Lit villages & small towns",
                  "Growing towns", "Town centres", "City cores"]


def _dedupe(names):
    totals = {n: names.count(n) for n in names}
    seen, out = {}, []
    for n in names:
        if totals[n] > 1:
            seen[n] = seen.get(n, 0) + 1
            n = f"{n} ({seen[n]})"
        out.append(n)
    return out


def group_summary(feature):
    """One row per k-means group with an automatic plain name, brightest group first.
    Raw groups are brightness tiers, so they are named by brightness rank (dark countryside -> city cores).
    Normalised / stats groups are named by brightness level + growth speed relative to the other groups."""
    meta = load()[0]
    col = f"cluster_{feature}"
    if col not in meta:
        return None
    t = meta.groupby(col).agg(
        squares=("id", "size"),
        brightness_2016=("brightness_2016", "median"),
        brightness_2025=("brightness_2025", "median"),
        growth=("growth_log", "median"),
        lockdown_change=("lockdown_change", "median"),
        top_districts=("district", lambda s: ", ".join(
            f"{d} {n / len(s):.0%}" for d, n in s.value_counts().head(3).items())),
    )
    t.index = t.index.astype(int)
    t.index.name = "group"
    if feature == "raw" and len(t) == len(RAW_TIER_NAMES):
        order = t["brightness_2025"].rank(method="first").astype(int) - 1
        names = [RAW_TIER_NAMES[r] for r in order]
    else:
        b = t["brightness_2025"].rank(pct=True)
        g = t["growth"].rank(pct=True)
        level = np.where(b > 2 / 3, "Brighter", np.where(b > 1 / 3, "Medium", "Dimmer"))
        speed = np.where(g > 2 / 3, "fast growth", np.where(g > 1 / 3, "steady growth", "slow growth"))
        names = [f"{lv} · {sp}" for lv, sp in zip(level, speed)]
    t.insert(0, "name", _dedupe(names))
    t.insert(2, "share_of_state", t["squares"] / len(meta))
    return t.sort_values("brightness_2025", ascending=False).round(3)


def group_names(feature):
    """{group number: name} for the chosen feature set (empty if groups were not made yet)."""
    t = group_summary(feature)
    return {} if t is None else t["name"].to_dict()


def group_legend_markdown(feature):
    """Colour key for the 'Development group' colouring in the linked views."""
    t = group_summary(feature)
    if t is None:
        return ""
    parts = []
    for g, row in t.iterrows():
        r, gr_, b = GROUP_COLOURS[int(g) % len(GROUP_COLOURS)]
        parts.append(f"<span style='color:rgb({r},{gr_},{b});font-size:1.2em'>●</span> {row['name']}")
    return " &nbsp; ".join(parts)


# ----------------------------------------------------------------------------
# Krea in 3D: Gaussian splat viewer (World Labs Atlas export, shown with Spark)
# ----------------------------------------------------------------------------
SPLAT_DIR = Path("static")
SPLAT_TYPES = ("*.spz", "*.ply", "*.splat", "*.ksplat")


# 3D worlds linked to squares: a file named after a landmark key below, or after a square ID
# (e.g. static/AP_04133.spz), is shown for that square when it is selected on the map.
SPLAT_BY_LANDMARK = {"Sri City (Krea University)": "krea"}


def splat_files():
    return sorted(p for ext in SPLAT_TYPES for p in SPLAT_DIR.glob(ext))


def splat_for(i):
    """The 3D world file for square i, or None if it has none."""
    meta = load()[0]
    stems = [meta.at[i, "id"]]
    landmark = meta.at[i, "landmark"]
    if landmark in SPLAT_BY_LANDMARK:
        stems.insert(0, SPLAT_BY_LANDMARK[landmark])
    for stem in stems:
        for ext in SPLAT_TYPES:
            hit = SPLAT_DIR / (stem + ext[1:])
            if hit.exists():
                return hit
    return None


def splat_viewer_html(url_path, flip=False, speed=1.5):
    """Full HTML page that shows one splat file with walk-around controls.
    url_path is the file's address on the app's own server, e.g. /app/static/krea.spz."""
    rot = "Math.PI" if flip else "0"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>html,body{{margin:0;height:100%;background:#0e0f14;overflow:hidden}}canvas{{display:block}}
#msg{{position:absolute;top:12px;left:14px;color:#ddd;font:13px sans-serif}}</style></head><body>
<div id="msg">Loading 3D world...</div>
<script type="importmap">
{{"imports": {{
  "three": "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/",
  "@sparkjsdev/spark": "https://sparkjs.dev/releases/spark/2.4.0/spark.module.js"
}}}}
</script>
<script type="module">
import * as THREE from "three";
import {{ SparkRenderer, SplatMesh, SparkControls }} from "@sparkjsdev/spark";
const msg = document.getElementById("msg");
let page = location.href;
try {{ page = window.parent.location.href; }} catch (e) {{}}
const url = new URL("{url_path}", page).href;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(65, innerWidth / innerHeight, 0.01, 1000);
const renderer = new THREE.WebGLRenderer({{ antialias: false }});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
scene.add(new SparkRenderer({{ renderer }}));
const world = new SplatMesh({{ url, onLoad: () => {{ msg.textContent = ""; }} }});
world.rotation.z = {rot};   // flip turns the world over around the viewing direction
world.position.set(0, 0, -2);
scene.add(world);
const controls = new SparkControls({{ canvas: renderer.domElement }});
try {{ controls.fpsMovement.moveSpeed = {speed}; }} catch (e) {{}}
addEventListener("resize", () => {{
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}});
renderer.setAnimationLoop(() => {{ controls.update(camera); renderer.render(scene, camera); }});
setTimeout(() => {{ if (msg.textContent) msg.textContent =
  "Still loading (large file). If it never appears, check that " + url + " opens in a new tab."; }}, 20000);
</script></body></html>"""

# ----------------------------------------------------------------------------
# Analysis step (run this file directly)
# ----------------------------------------------------------------------------
def main():
    from sklearn.cluster import KMeans

    meta, features, _, _ = load()
    out = pd.DataFrame({"id": meta["id"]})
    for name, x in features.items():
        out[f"cluster_{name}"] = KMeans(N_CLUSTERS, n_init=10, random_state=42).fit_predict(x)
    out.to_csv(CLUSTERS, index=False)
    print(f"Saved {CLUSTERS}")
    load.cache_clear()
    meta = load()[0]

    pd.set_option("display.width", 160)
    for name in features:
        col = f"cluster_{name}"
        summary = meta.groupby(col).agg(
            squares=("id", "size"),
            bright_2016=("brightness_2016", "median"),
            bright_2025=("brightness_2025", "median"),
            growth=("growth_log", "median"),
            lockdown=("lockdown_change", "median"),
            top_district=("district", lambda s: s.value_counts().index[0]),
            landmarks=("landmark", lambda s: ", ".join(x for x in s if x)[:40]),
        ).round(3)
        print(f"\n=== Development groups: {FEATURE_LABELS[name]} ===")
        print(summary.to_string())

    sri = meta.index[meta["landmark"].str.startswith("Sri City")]
    if len(sri):
        i = int(sri[0])
        for name in ["raw", "norm"]:
            idx, sims = similar(i, name, 5)
            print(f"\nSri City's 5 closest squares ({FEATURE_LABELS[name]}):")
            print(meta.loc[idx, ["id", "district", "brightness_2016", "brightness_2025", "growth_log"]]
                  .assign(similarity=sims.astype(float).round(3)).to_string(index=False))

    meta["light_per_person"] = meta["brightness_2025"] / (meta["population"] + 1) * 1000
    region = meta.groupby("region").agg(
        squares=("id", "size"),
        population=("population", "sum"),
        bright_2016=("brightness_2016", "mean"),
        bright_2025=("brightness_2025", "mean"),
        growth=("growth_log", "median"),
    )
    region["light_per_1000_people"] = (meta.groupby("region")["brightness_2025"].sum()
                                       / region["population"] * 1000)
    print("\n=== Regions ===")
    print(region.round(3).to_string())

    start = np.log1p(meta["brightness_2016"])
    corr = np.corrcoef(start, meta["growth_log"])[0, 1]
    print(f"\nConvergence check: correlation between 2016 brightness and 2016-2025 growth = {corr:.3f}")
    print("  negative -> dimmer places grew faster (catching up); positive -> bright places pulled ahead")


if __name__ == "__main__":
    main()
