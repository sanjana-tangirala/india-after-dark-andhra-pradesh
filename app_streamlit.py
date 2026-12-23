"""
app_streamlit.py
Streamlit explorer for "India After Dark: Andhra Pradesh".

Run:
  streamlit run app_streamlit.py
"""

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import visual_analysis as va

st.set_page_config(page_title="India After Dark: Andhra Pradesh", layout="wide")


@st.cache_resource
def data():
    return va.load()


@st.cache_resource
def base_image(arrangement, feature):
    grid = va.arrangement(arrangement, feature)
    return grid, va.render(grid, scale=1)


meta, features, umaps, tiles = data()
GROUP_NAMES_HELP = ("The computer sorts all squares into 6 groups of similar fingerprints (k-means), using the "
                    "'Compare squares by' setting. Each group is named automatically from its typical brightness "
                    "and growth. Names are relative: 'Brighter' means brighter than the other groups.")

# ----------------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------------
st.sidebar.title("India After Dark")
st.sidebar.caption("Andhra Pradesh, 2016-2025 · 18,109 squares of 3 km · VIIRS night lights")

feature = st.sidebar.selectbox("Compare squares by", list(features),
                               format_func=lambda k: va.FEATURE_LABELS[k])
arrangement = st.sidebar.selectbox(
    "Arrange the grid", va.ARRANGEMENTS, index=va.ARRANGEMENTS.index("map"),
    format_func={"raster": "Raster (original order)", "random": "Random",
                 "similarity": "Similarity (UMAP)", "tsne": "Similarity (t-SNE)",
                 "growth": "Growth (dimming → booming)", "map": "Map (real positions)"}.get)
k = st.sidebar.slider("Similar squares to highlight", 5, 50, 10, step=5)
districts = st.sidebar.multiselect("Show only these districts", sorted(meta["district"].unique()))

landmarks = meta.index[meta["landmark"] != ""].tolist()
jump = st.sidebar.selectbox("Jump to a place", [None] + landmarks,
                            format_func=lambda i: "-" if i is None else meta.at[i, "landmark"])

if "selected" not in st.session_state:
    sri = meta.index[meta["landmark"].str.startswith("Sri City")]
    st.session_state.selected = int(sri[0]) if len(sri) else 0
    st.session_state.last_click = None
    st.session_state.last_jump = None
if jump is not None and jump != st.session_state.last_jump:
    st.session_state.selected = int(jump)
st.session_state.last_jump = jump


@st.dialog("3D world", width="large")
def show_3d(square):
    import streamlit.components.v1 as components
    path = va.splat_for(square)
    r = meta.loc[square]
    st.markdown(f"**{r['landmark'] or r['id']}** · {r['district']} district")
    c1, c2 = st.columns(2)
    flip = c1.checkbox("Flip upside down", value=False,
                       help="Some exports load upside down; tick this to turn the world over.")
    speed = c2.slider("Move speed", 0.5, 5.0, 1.5, step=0.5)
    st.caption("Click inside the view first. Drag to look around, W A S D to move, Q / E down / up, "
               "scroll to move forward and back. Created with World Labs Atlas from our own photos.")
    viewer = va.splat_viewer_html(f"/app/static/{path.name}", flip, speed)
    if hasattr(st, "iframe"):
        st.iframe(viewer, height=560)
    else:
        components.html(viewer, height=560)


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_grid, tab_linked, tab_mosaic, tab_groups, tab_atlas, tab_about = st.tabs(
    ["Grid explorer", "Linked views", "Mosaic", "Development groups", "Embedding Atlas", "About"])

with tab_grid:
    try:
        grid, img = base_image(arrangement, feature)
    except ValueError as e:
        st.warning(f"{e}. Showing the map instead.")
        grid, img = base_image("map", feature)
    sel = st.session_state.selected
    neighbours, sims = va.similar(sel, feature, k)
    keep = set(meta.index[meta["district"].isin(districts)]) if districts else None
    shown = va.draw_highlights(img, grid, neighbours, sel, dim=keep)

    left, right = st.columns([3, 1.2])
    with left:
        st.caption("Click a square to select it. White frame = selected, cyan = most similar. "
                   "Each square is a 10 × 12 fingerprint: rows are years 2016 (top) to 2025, "
                   "columns are months, colour is night-time brightness.")
        click = streamlit_image_coordinates(shown, width="stretch", key="grid", png_compression_level=6)
        if click and click != st.session_state.last_click:
            st.session_state.last_click = click
            x = click["x"] * shown.width / click["width"]
            y = click["y"] * shown.height / click["height"]
            hit = va.index_at(grid, x, y)
            if hit is not None and hit != sel:
                st.session_state.selected = hit
                st.rerun()

    with right:
        row = meta.loc[sel]
        st.subheader(row["landmark"] or row["id"])
        close = va.zoom_view(shown, grid, sel)
        if close is not None:
            st.image(close, caption="Close-up: selected square (white ring), look-alikes (cyan)")
        st.image(va.fingerprint_image(sel, scale=20), caption="Night-light fingerprint (2016 top → 2025 bottom)")
        c1, c2 = st.columns(2)
        c1.metric("Brightness 2016", f"{row['brightness_2016']:.2f}")
        c2.metric("Brightness 2025", f"{row['brightness_2025']:.2f}",
                  f"{(row['brightness_2025'] - row['brightness_2016']):+.2f}")
        st.write(f"**District:** {row['district']} · **Region:** {row['region']}")
        st.write(f"**Population (2020):** {row['population']:,.0f}")
        st.write(f"**Biggest jump:** {int(row['jump_year'])} · "
                 f"**Lockdown change:** {row['lockdown_change']:+.0%}")
        st.write(f"**Location:** {row['lat']:.3f}, {row['lon']:.3f}")
        if va.splat_for(sel) is not None:
            if st.button("🌐 View in 3D", type="primary", use_container_width=True):
                show_3d(sel)

    st.markdown(f"#### {k} most similar squares ({va.FEATURE_LABELS[feature].lower()})")
    cols = st.columns(min(k, 10))
    for j, (i, s) in enumerate(zip(neighbours[:10], sims[:10])):
        with cols[j]:
            st.image(va.fingerprint_image(int(i), scale=8))
            st.caption(f"{meta.at[i, 'id']}\n{meta.at[i, 'district']}\nsim {s:.3f}")
    table = meta.loc[neighbours, ["id", "landmark", "district", "brightness_2016",
                                  "brightness_2025", "growth_log", "population"]].copy()
    table.insert(1, "similarity", sims.astype(float).round(3))
    st.dataframe(table, hide_index=True, width="stretch")

with tab_linked:
    st.markdown("#### Linked views: similarity space ↔ map")
    st.caption("Left: every square placed by t-SNE or UMAP, so similar places sit close together. "
               "Draw a lasso (or box) around any cluster of dots and those squares light up on the map. "
               "Click a square on the map to mark it with a white star in the scatter.")
    lay = va.layouts()
    methods = [m for m in ("tsne", "umap") if feature in lay[m]]
    if not methods:
        st.warning("No t-SNE/UMAP layout yet - run `python extract_features.py`.")
    else:
        l1, l2 = st.columns(2)
        method = l1.radio("Layout", methods, horizontal=True,
                          format_func={"tsne": "t-SNE", "umap": "UMAP"}.get)
        colour_by = l2.radio("Colour dots by", ["Development group", "Brightness 2025"], horizontal=True)
        if colour_by == "Development group":
            st.markdown(va.group_legend_markdown(feature), unsafe_allow_html=True)
        left, right = st.columns(2)
        chosen = []
        with left:
            try:
                import plotly.graph_objects as go
                xy = lay[method][feature]
                cols = va.point_colours(feature, colour_by)
                hexes = ["#%02x%02x%02x" % tuple(c) for c in cols]
                names = meta["landmark"].where(meta["landmark"] != "", meta["id"])
                gnames = va.group_names(feature)
                group_label = (" · " + meta[f"cluster_{feature}"].astype(int).map(gnames)) if gnames else ""
                fig = go.Figure(go.Scattergl(
                    x=xy[:, 0], y=xy[:, 1], mode="markers",
                    marker=dict(color=hexes, size=4, opacity=0.85),
                    text=names + " · " + meta["district"] + group_label, hoverinfo="text"))
                sel_i = st.session_state.selected
                fig.add_trace(go.Scattergl(x=[xy[sel_i, 0]], y=[xy[sel_i, 1]], mode="markers",
                                           marker=dict(symbol="star", size=18, color="white",
                                                       line=dict(color="black", width=1)),
                                           text=[names[sel_i]], hoverinfo="text"))
                fig.update_layout(dragmode="lasso", showlegend=False, height=560,
                                  margin=dict(l=0, r=0, t=0, b=0),
                                  plot_bgcolor="#0e0f14", paper_bgcolor="#0e0f14",
                                  xaxis=dict(visible=False), yaxis=dict(visible=False))
                event = st.plotly_chart(fig, on_select="rerun", selection_mode=("lasso", "box"),
                                        key=f"linked_{method}_{feature}_{colour_by}")
                pts = (event or {}).get("selection", {}).get("points", []) if event else []
                chosen = [p["point_index"] for p in pts if p.get("curve_number", 0) == 0]
            except ImportError:
                st.warning("Install plotly for the lasso scatter: `pip install plotly`")
        with right:
            gmap, imap = base_image("map", feature)
            many = len(chosen) > 300
            shown_map = va.draw_highlights(imap, gmap, () if many else chosen, st.session_state.selected,
                                           dim=set(chosen) if chosen else None)
            mclick2 = streamlit_image_coordinates(shown_map, width="stretch", key="linked_map",
                                                  png_compression_level=6)
            if mclick2 and mclick2 != st.session_state.get("last_linked_click"):
                st.session_state.last_linked_click = mclick2
                hit = va.index_at(gmap, mclick2["x"] * shown_map.width / mclick2["width"],
                                  mclick2["y"] * shown_map.height / mclick2["height"])
                if hit is not None and hit != st.session_state.selected:
                    st.session_state.selected = hit
                    st.rerun()
        st.markdown(va.selection_summary(chosen) if chosen else
                    "_Draw a lasso around some dots on the left to see where those places are._")

        st.divider()
        st.markdown("#### Snap to grid (RasterFairy-style)")
        st.caption("Every square starts at its position in the similarity cloud, then glides into a tidy "
                   "grid cell. Neighbours in the cloud stay neighbours in the grid - this is how the "
                   "'Similarity' grid arrangements are built.")
        snap_method = st.radio("Cloud", methods, horizontal=True, key="snap_method",
                               format_func={"tsne": "t-SNE", "umap": "UMAP"}.get)
        snap_html = va.snap_animation_html(snap_method, feature)
        if hasattr(st, "iframe"):
            st.iframe(snap_html, height=820)
        else:
            import streamlit.components.v1 as components
            components.html(snap_html, height=820)


@st.cache_data(show_spinner="Building the mosaic from 18,109 fingerprints...")
def text_mosaic(text, cols):
    return va.photomosaic(va.text_target(text or "KREA"), cols=cols)


def photo_mosaic(upload_bytes, cols):
    # Uploaded photos are NOT cached: they are processed in memory for this visitor only
    # and dropped afterwards, so nothing from a visitor's photo is kept on the server.
    from io import BytesIO
    from PIL import Image as PILImage
    with st.spinner("Building the mosaic from 18,109 fingerprints..."):
        return va.photomosaic(PILImage.open(BytesIO(upload_bytes)), cols=cols)


with tab_mosaic:
    st.caption("A picture rebuilt entirely from real fingerprints: each small tile is one 3 km square of "
               "Andhra Pradesh, placed where its brightness fits. Bright tiles are towns and cities, dark "
               "tiles are villages and forest. Click any tile to see which place it is.")
    m1, m2, m3 = st.columns([1, 1, 1])
    text = m1.text_input("Word to draw", "KREA", max_chars=12)
    upload = m2.file_uploader("...or use your own photo", type=["png", "jpg", "jpeg"],
                              help="Your photo is only used to build the mosaic and is not stored.")
    mcols = m3.slider("Mosaic width (tiles)", 60, 200, 150, step=10)
    m_img, m_grid = photo_mosaic(upload.getvalue(), mcols) if upload else text_mosaic(text, mcols)
    mclick = streamlit_image_coordinates(m_img, width="stretch", key="mosaic", png_compression_level=6)
    if mclick:
        hit = va.index_at(m_grid, mclick["x"] * m_img.width / mclick["width"],
                          mclick["y"] * m_img.height / mclick["height"])
        if hit is not None:
            r = meta.loc[hit]
            a, b = st.columns([1, 3])
            a.image(va.fingerprint_image(hit, scale=12))
            b.markdown(f"**{r['landmark'] or r['id']}** · {r['district']} district · {r['region']}  \n"
                       f"Brightness {r['brightness_2016']:.2f} (2016) → {r['brightness_2025']:.2f} (2025)")
            if b.button("Open this square in the Grid explorer"):
                st.session_state.selected = int(hit)
                st.rerun()
    from io import BytesIO
    buf = BytesIO()
    m_img.save(buf, format="PNG")
    st.download_button("Download mosaic (PNG)", buf.getvalue(), file_name="india_after_dark_mosaic.png")

with tab_groups:
    col = f"cluster_{feature}"
    if col not in meta:
        st.warning("Run `python visual_analysis.py` first to create the development groups.")
    else:
        st.caption(GROUP_NAMES_HELP)
        summary = va.group_summary(feature)
        st.dataframe(summary, width="stretch",
                     column_config={"share_of_state": st.column_config.NumberColumn(format="percent")})
        st.markdown("##### What each group looks like (12 random squares per group)")
        for g, row in summary.iterrows():
            members = meta.index[meta[col] == g].to_numpy()
            sample = np.random.default_rng(int(g)).choice(members, min(12, len(members)), replace=False)
            st.markdown(f"**{row['name']}** · {len(members):,} squares ({row['share_of_state']:.0%} of the state)"
                        f" · brightness {row['brightness_2016']:.2f} → {row['brightness_2025']:.2f}"
                        f" · top districts: {row['top_districts']}")
            cols = st.columns(12)
            for j, i in enumerate(sample):
                cols[j].image(va.fingerprint_image(int(i), scale=6))

        st.markdown("#### Regions")
        region = meta.groupby("region").agg(squares=("id", "size"), population=("population", "sum"),
                                            brightness_2025=("brightness_2025", "mean"),
                                            growth=("growth_log", "median"))
        region["light_per_1000_people"] = (meta.groupby("region")["brightness_2025"].sum()
                                           / region["population"] * 1000)
        st.dataframe(region.round(3), width="stretch")

        st.markdown("#### Did dimmer places catch up?")
        st.caption("Each dot is a square: 2016 brightness (log scale) against growth to 2025.")
        st.scatter_chart(pd.DataFrame({"log brightness 2016": np.log1p(meta["brightness_2016"]),
                                       "growth 2016-2025": meta["growth_log"]}),
                         x="log brightness 2016", y="growth 2016-2025", size=4)

with tab_atlas:
    try:
        from embedding_atlas.streamlit import embedding_atlas
        xy = umaps[feature]
        df = meta[["id", "landmark", "district", "region", "population", "brightness_2016",
                   "brightness_2025", "growth_log", "jump_year"]].copy()
        df["x"], df["y"] = xy[:, 0], xy[:, 1]
        df["description"] = (df["landmark"].where(df["landmark"] != "", df["id"]) + " · "
                             + df["district"] + " · brightness " + df["brightness_2016"].round(1).astype(str)
                             + " → " + df["brightness_2025"].round(1).astype(str))
        st.caption("Each dot is a square, placed by UMAP on the chosen feature set. "
                   "Hover for details; use the side charts to filter.")
        embedding_atlas(df, text="description", x="x", y="y")
    except Exception as e:
        st.info(f"Embedding Atlas could not load here ({e}). The grid explorer has the same data.")

with tab_about:
    st.markdown("""
**India After Dark: Andhra Pradesh** turns ten years of monthly satellite night-light readings
(VIIRS, 2016-2025) for 18,109 squares of 3 km into 10 × 12 fingerprint images, then compares
and arranges them to show how the state developed.

- **Raw fingerprint**: brightness level and timing.
- **Normalised fingerprint**: each square scaled to itself, so only the *shape* of growth counts.
- **Summary statistics**: growth, trend, light per person, year of biggest jump, lockdown change.

Similarity: raw fingerprints are compared by distance (how different the brightness values are);
normalised fingerprints and summary statistics by cosine similarity. Boundaries: FAO GAUL 2025 (pre-2022 districts).
Population: WorldPop 2020.
""")
