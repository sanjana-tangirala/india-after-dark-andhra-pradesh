"""
app_gradio.py
Gradio explorer for "India After Dark: Andhra Pradesh".
Uses the same data, features and logic as app_streamlit.py (all from visual_analysis.py).

Run:
  python app_gradio.py
  then open http://127.0.0.1:7860
"""

import html
from functools import lru_cache

import gradio as gr
import numpy as np
import pandas as pd

import visual_analysis as va

gr.set_static_paths(paths=["static"])   # lets the 3D viewer load files from static/

meta, features, umaps, tiles = va.load()
ARR_LABELS = {"Map (real positions)": "map", "Raster (original order)": "raster",
              "Random": "random", "Similarity (UMAP)": "similarity", "Similarity (t-SNE)": "tsne",
              "Growth (dimming → booming)": "growth"}
METHOD_LABELS = {"t-SNE": "tsne", "UMAP": "umap"}
FEAT_LABELS = {v: k for k, v in va.FEATURE_LABELS.items() if k in features}
LANDMARKS = {meta.at[i, "landmark"]: int(i) for i in meta.index[meta["landmark"] != ""]}
SRI = next((i for name, i in LANDMARKS.items() if name.startswith("Sri City")), 0)


@lru_cache(maxsize=16)
def base(arrangement, feature):
    grid = va.arrangement(arrangement, feature)
    return grid, va.render(grid, scale=1)


def details(i):
    r = meta.loc[i]
    title = r["landmark"] or r["id"]
    return (f"### {title}\n"
            f"**{r['id']}** · {r['district']} district · {r['region']}\n\n"
            f"| | |\n|---|---|\n"
            f"| Brightness 2016 | {r['brightness_2016']:.2f} |\n"
            f"| Brightness 2025 | {r['brightness_2025']:.2f} |\n"
            f"| Growth (log) | {r['growth_log']:+.3f} |\n"
            f"| Biggest jump | {int(r['jump_year'])} |\n"
            f"| Lockdown change | {r['lockdown_change']:+.0%} |\n"
            f"| Population (2020) | {r['population']:,.0f} |\n"
            f"| Location | {r['lat']:.3f}, {r['lon']:.3f} |")


def view(feat_label, arr_label, k, districts, selected):
    feature, arrangement = FEAT_LABELS[feat_label], ARR_LABELS[arr_label]
    grid, img = base(arrangement, feature)
    neighbours, sims = va.similar(selected, feature, int(k))
    keep = set(meta.index[meta["district"].isin(districts)]) if districts else None
    shown = va.draw_highlights(img, grid, neighbours, selected, dim=keep)
    gallery = [(va.fingerprint_image(int(i), scale=8),
                f"{meta.at[i, 'id']} · {meta.at[i, 'district']} · sim {s:.3f}")
               for i, s in zip(neighbours, sims)]
    table = meta.loc[neighbours, ["id", "landmark", "district", "brightness_2016",
                                  "brightness_2025", "growth_log"]].copy()
    table.insert(1, "similarity", sims.astype(float).round(3))
    close = va.zoom_view(shown, grid, selected)
    has_3d = va.splat_for(selected) is not None
    return (shown, close, va.fingerprint_image(selected, scale=20), details(selected), gallery, table,
            gr.update(visible=has_3d), gr.update(visible=False), "")


def on_click(feat_label, arr_label, k, districts, selected, evt: gr.SelectData):
    grid, _ = base(ARR_LABELS[arr_label], FEAT_LABELS[feat_label])
    hit = va.index_at(grid, evt.index[0], evt.index[1])
    selected = hit if hit is not None else selected
    return (selected, *view(feat_label, arr_label, k, districts, selected))


def on_jump(name, feat_label, arr_label, k, districts, selected):
    selected = LANDMARKS.get(name, selected)
    return (selected, *view(feat_label, arr_label, k, districts, selected))


def group_tables(feat_label):
    feature = FEAT_LABELS[feat_label]
    col = f"cluster_{feature}"
    summary = va.group_summary(feature)
    if summary is None:
        return pd.DataFrame({"note": ["Run python visual_analysis.py first"]}), None, []
    shown = summary.copy()
    shown["share_of_state"] = (shown["share_of_state"] * 100).round(1).astype(str) + "%"
    gallery = []
    for g, row in summary.iterrows():
        members = meta.index[meta[col] == g].to_numpy()
        sample = np.random.default_rng(int(g)).choice(members, min(6, len(members)), replace=False)
        gallery += [(va.fingerprint_image(int(i), scale=8), row["name"]) for i in sample]
    region = meta.groupby("region").agg(squares=("id", "size"), population=("population", "sum"),
                                        brightness_2025=("brightness_2025", "mean"),
                                        growth=("growth_log", "median"))
    region["light_per_1000_people"] = (meta.groupby("region")["brightness_2025"].sum()
                                       / region["population"] * 1000)
    return shown.reset_index(), region.round(3).reset_index(), gallery


@lru_cache(maxsize=8)
def _text_mosaic(text, cols):
    return va.photomosaic(va.text_target(text or "KREA"), cols=cols)


def make_mosaic(text, photo, cols):
    img, grid = va.photomosaic(photo, cols=int(cols)) if photo is not None else _text_mosaic(text, int(cols))
    return img, grid


def mosaic_click(grid, evt: gr.SelectData):
    if grid is None:
        return None, ""
    hit = va.index_at(grid, evt.index[0], evt.index[1])
    if hit is None:
        return None, ""
    r = meta.loc[hit]
    return (va.fingerprint_image(hit, scale=12),
            f"**{r['landmark'] or r['id']}** · {r['district']} district · {r['region']}  \n"
            f"Brightness {r['brightness_2016']:.2f} (2016) → {r['brightness_2025']:.2f} (2025)")


def world_3d(selected, flip, speed):
    path = va.splat_for(selected)
    if path is None:
        return ""
    page = va.splat_viewer_html(f"/gradio_api/file=static/{path.name}", flip, speed)
    return (f'<iframe srcdoc="{html.escape(page)}" style="width:100%;height:560px;border:0;'
            f'border-radius:8px"></iframe>')


def open_3d(selected, flip, speed):
    return gr.update(visible=True), world_3d(selected, flip, speed)


def close_3d():
    return gr.update(visible=False), ""


def linked_render(method_label, colour_by, feat_label, chosen, selected):
    method, feature = METHOD_LABELS[method_label], FEAT_LABELS[feat_label]
    if feature not in va.layouts()[method]:
        return None, None, f"No {method_label} layout yet - run python extract_features.py"
    scatter = va.scatter_image(method, feature, colour_by, chosen, selected)
    gmap, imap = base("map", feature)
    many = len(chosen) > 300
    shown = va.draw_highlights(imap, gmap, () if many else chosen, selected,
                               dim=set(chosen) if len(chosen) else None)
    summary = va.selection_summary(chosen) if len(chosen) else \
        "_Click on the scatter to select the dots around that point; their squares light up on the map._"
    return scatter, shown, summary


def linked_scatter_click(method_label, colour_by, feat_label, radius, selected, evt: gr.SelectData):
    method, feature = METHOD_LABELS[method_label], FEAT_LABELS[feat_label]
    chosen = va.points_near(method, feature, evt.index[0], evt.index[1], radius).tolist()
    return (chosen, *linked_render(method_label, colour_by, feat_label, chosen, selected))


def linked_map_click(method_label, colour_by, feat_label, chosen, selected, evt: gr.SelectData):
    gmap, _ = base("map", FEAT_LABELS[feat_label])
    hit = va.index_at(gmap, evt.index[0], evt.index[1])
    selected = hit if hit is not None else selected
    return (selected, *linked_render(method_label, colour_by, feat_label, chosen, selected))


def linked_clear(method_label, colour_by, feat_label, selected):
    return ([], *linked_render(method_label, colour_by, feat_label, [], selected))


def snap_html(method_label, feat_label):
    method, feature = METHOD_LABELS[method_label], FEAT_LABELS[feat_label]
    if feature not in va.layouts()[method]:
        return f"<p>No {method_label} layout yet - run python extract_features.py</p>"
    page = va.snap_animation_html(method, feature)
    return (f'<iframe srcdoc="{html.escape(page)}" style="width:100%;height:830px;border:0;'
            f'border-radius:8px"></iframe>')


# delete_cache: remove uploaded photos and generated files older than 30 minutes, checked every 30 minutes
with gr.Blocks(title="India After Dark: Andhra Pradesh", delete_cache=(1800, 1800)) as demo:
    gr.Markdown("# India After Dark: Andhra Pradesh\n"
                "18,109 squares of 3 km · monthly VIIRS night lights 2016-2025. "
                "Each square is a 10 × 12 fingerprint: rows are years (2016 at the top), "
                "columns are months, colour is night-time brightness.")
    selected = gr.State(SRI)

    with gr.Tab("Grid explorer"):
        with gr.Row():
            feat = gr.Dropdown(list(FEAT_LABELS), value=list(FEAT_LABELS)[0], label="Compare squares by")
            arr = gr.Dropdown(list(ARR_LABELS), value="Map (real positions)", label="Arrange the grid")
            k = gr.Slider(5, 50, value=10, step=5, label="Similar squares to highlight")
        with gr.Row():
            districts = gr.Dropdown(sorted(meta["district"].unique()), multiselect=True,
                                    label="Show only these districts")
            jump = gr.Dropdown(list(LANDMARKS), value=None, label="Jump to a place")
        with gr.Row():
            with gr.Column(scale=3):
                grid_img = gr.Image(label="Click a square · white = selected, cyan = most similar",
                                    type="pil", interactive=False)
            with gr.Column(scale=1):
                close = gr.Image(label="Close-up: selected square (white ring), look-alikes (cyan)",
                                 type="pil", interactive=False)
                finger = gr.Image(label="Night-light fingerprint (2016 top → 2025 bottom)",
                                  type="pil", interactive=False)
                info = gr.Markdown()
                btn3d = gr.Button("🌐 View in 3D", variant="primary", visible=False)
        with gr.Column(visible=False) as panel3d:
            gr.Markdown("**3D world** · Click inside the view first. Drag to look around, W A S D to move, "
                        "Q / E down / up, scroll to move forward and back. Created with World Labs Atlas "
                        "from our own photos.")
            with gr.Row():
                flip3d = gr.Checkbox(value=False, label="Flip upside down")
                speed3d = gr.Slider(0.5, 5.0, value=1.5, step=0.5, label="Move speed")
                hide3d = gr.Button("Close 3D view")
            viewer3d = gr.HTML()
        gallery = gr.Gallery(label="Most similar squares", columns=10, height="auto")
        table = gr.Dataframe(label="Most similar squares", interactive=False)

        inputs = [feat, arr, k, districts, selected]
        outputs = [grid_img, close, finger, info, gallery, table, btn3d, panel3d, viewer3d]
        for control in [feat, arr, k, districts]:
            control.change(view, inputs, outputs)
        grid_img.select(on_click, inputs, [selected] + outputs)
        jump.change(on_jump, [jump] + inputs, [selected] + outputs)
        demo.load(view, inputs, outputs)
        btn3d.click(open_3d, [selected, flip3d, speed3d], [panel3d, viewer3d])
        hide3d.click(close_3d, None, [panel3d, viewer3d])
        for control in [flip3d, speed3d]:
            control.change(world_3d, [selected, flip3d, speed3d], viewer3d)

    with gr.Tab("Linked views"):
        gr.Markdown("#### Linked views: similarity space ↔ map\n"
                    "Left: every square placed by t-SNE or UMAP, so similar places sit close together. "
                    "**Click anywhere on the scatter** to select the dots around that point - their squares "
                    "light up on the map. **Click a square on the map** to mark it with a white ring in the "
                    "scatter.")
        with gr.Row():
            lmethod = gr.Radio(list(METHOD_LABELS), value="t-SNE", label="Layout")
            lcolour = gr.Radio(["Development group", "Brightness 2025"], value="Development group",
                               label="Colour dots by")
            lradius = gr.Slider(10, 120, value=40, step=5, label="Selection radius (px)")
            lclear = gr.Button("Clear selection")
        chosen = gr.State([])
        with gr.Row():
            lscatter = gr.Image(type="pil", interactive=False, label="t-SNE / UMAP scatter (click to select)")
            lmap = gr.Image(type="pil", interactive=False, label="Map (click a square)")
        lsummary = gr.Markdown()
        l_out = [lscatter, lmap, lsummary]
        for control in [lmethod, lcolour, feat]:
            control.change(linked_render, [lmethod, lcolour, feat, chosen, selected], l_out)
        demo.load(linked_render, [lmethod, lcolour, feat, chosen, selected], l_out)
        lscatter.select(linked_scatter_click, [lmethod, lcolour, feat, lradius, selected], [chosen] + l_out)
        lmap.select(linked_map_click, [lmethod, lcolour, feat, chosen, selected], [selected] + l_out)
        lclear.click(linked_clear, [lmethod, lcolour, feat, selected], [chosen] + l_out)

        gr.Markdown("#### Snap to grid (RasterFairy-style)\n"
                    "Every square starts at its position in the similarity cloud, then glides into a tidy grid "
                    "cell. Neighbours in the cloud stay neighbours in the grid - this is how the 'Similarity' "
                    "grid arrangements are built.")
        smethod = gr.Radio(list(METHOD_LABELS), value="t-SNE", label="Cloud")
        snap = gr.HTML()
        for control in [smethod, feat]:
            control.change(snap_html, [smethod, feat], snap)
        demo.load(snap_html, [smethod, feat], snap)

    with gr.Tab("Mosaic"):
        gr.Markdown("A picture rebuilt entirely from real fingerprints: each small tile is one 3 km square "
                    "of Andhra Pradesh, placed where its brightness fits. Bright tiles are towns and cities, "
                    "dark tiles are villages and forest. Click any tile to see which place it is.")
        with gr.Row():
            word = gr.Textbox("KREA", label="Word to draw", max_length=12)
            photo = gr.Image(type="pil", label="...or use your own photo (deleted within an hour)", height=160)
            mcols = gr.Slider(60, 200, value=150, step=10, label="Mosaic width (tiles)")
        build = gr.Button("Build mosaic", variant="primary")
        m_grid = gr.State(None)
        m_img = gr.Image(type="pil", interactive=False, label="Click a tile to see which place it is")
        with gr.Row():
            m_tile = gr.Image(type="pil", interactive=False, label="Fingerprint", height=200)
            m_info = gr.Markdown()
        build.click(make_mosaic, [word, photo, mcols], [m_img, m_grid])
        demo.load(make_mosaic, [word, photo, mcols], [m_img, m_grid])
        m_img.select(mosaic_click, m_grid, [m_tile, m_info])

    with gr.Tab("Development groups"):
        gfeat = gr.Dropdown(list(FEAT_LABELS), value=list(FEAT_LABELS)[0], label="Groups from")
        gr.Markdown("The computer sorts all squares into 6 groups of similar fingerprints (k-means), using the "
                    "feature set chosen here. Each group is named automatically from its typical brightness and "
                    "growth. Names are relative: 'Brighter' means brighter than the other groups.")
        groups = gr.Dataframe(label="Development groups", interactive=False)
        group_gallery = gr.Gallery(label="What each group looks like (6 random squares per group)",
                                   columns=6, height="auto")
        regions = gr.Dataframe(label="Regions", interactive=False)
        gfeat.change(group_tables, gfeat, [groups, regions, group_gallery])
        demo.load(group_tables, gfeat, [groups, regions, group_gallery])

if __name__ == "__main__":
    demo.launch()
