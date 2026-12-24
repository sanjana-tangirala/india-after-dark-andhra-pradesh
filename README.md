# India After Dark: Andhra Pradesh
**Student:** Sanjana Tangirala · BSc (Hons) Data Science, Krea University
**Course:** Visual AI, Visual Intelligence Studio mini project, December 2026
**Report:** [Visual Data Exploration Report (PDF)](docs/Sanjana_Tangirala_India_After_Dark_Report.pdf)
**Video:** [Watch on YouTube](https://youtu.be/4XFaTVD_kgs)
**Ten years of satellite night lights, turned into 18,109 images you can explore.**

Every 3 km square of Andhra Pradesh becomes a small *night-light fingerprint*: a 10 × 12 picture of its monthly brightness from 2016 to 2025 (rows = years, columns = months, dark purple = dark, yellow = bright). The fingerprints are then compared, grouped and arranged in similarity grids, so patterns of development across the state become visible at a glance.

Built for the *Visual Intelligence Studio* mini project (Visual AI course, Krea University). The source is monthly VIIRS satellite composites, images of Earth at night in which each pixel is a brightness measurement. I extracted 120 monthly values for each 3 km square and turned them into fingerprint images, so ten years of change in a place can be seen at a glance, and thousands of places can be compared side by side in a grid instead of in tables of numbers.

The project is interdisciplinary, combining **economics** and **data science**. Economists use night-time light as a proxy for economic activity, especially where local income data is scarce. Data science and visual AI methods (similarity search, UMAP and t-SNE, k-means and spatial statistics) then compare all 18,109 places, showing which areas grew, which stayed dark and whether poorer areas caught up.

![Map grid: every square of Andhra Pradesh as its fingerprint](outputs/grid_map.png)

---

## What you can do

| Feature | Where |
|---|---|
| Grid of all 18,109 fingerprints in **raster, random, similarity (UMAP), similarity (t-SNE), growth and map** arrangements | Both apps, `grid_generator.py` |
| **Click a square** to inspect it (details, close-up) and **highlight its 10 most similar squares** | Both apps |
| Compare squares by **raw brightness, normalised pattern of change, or summary statistics** | Sidebar / dropdown |
| **Linked views**: t-SNE/UMAP scatter ↔ map (lasso in Streamlit, click-radius in Gradio) | "Linked views" tab |
| **Snap-to-grid animation** (scatter → RasterFairy-style grid) | "Linked views" tab, `outputs/*.gif` |
| **Development groups**: k-means groups with automatic names, regional comparison, convergence plot | "Development groups" tab |
| **Photomosaic**: the word "KREA" (or any photo) rebuilt from fingerprints | "Mosaic" tab |
| **Krea University in 3D**: a Gaussian-splat world, opened from Sri City on the map | "View in 3D" button |
| **Embedding Atlas** (Apple) view of all squares | Streamlit tab |

![Similarity grid (normalised)](outputs/grid_similarity_norm.png)
![Snap to grid](outputs/snap_to_grid_tsne_norm.gif)

### Screenshots

**Streamlit: map grid with Sri City (Krea University) selected and its most similar squares highlighted**
![Streamlit map with Sri City selected](docs/map_sri_city.png)

**Streamlit: linked views (t-SNE scatter ↔ map)**
![Linked views](docs/linked_views.png)

**Gradio: the same data and logic in the Gradio app**
![Gradio app](docs/gradio.png)

**Krea University in 3D (Gaussian splat using my own photos, opened from Sri City on the map)**

https://github.com/user-attachments/assets/84f6f421-32e0-4915-a182-617ac07bd151

---

## Dataset

| | |
|---|---|
| **Night lights** | NOAA VIIRS DNB **Stray Light Corrected Monthly Composites, Version 1** (`NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG`), Earth Observation Group, Payne Institute, Colorado School of Mines, via Google Earth Engine. Bands `avg_rad` (radiance, nW/cm²/sr) and `cf_cvg` (cloud-free observations). Pixel size about 464 m. https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_MONTHLY_V1_VCMSLCFG |
| **Subset used** | Andhra Pradesh only, **January 2016 – December 2025 (120 months)** |
| **Boundaries** | FAO **GAUL 2025** level 1 (state) and level 2 (districts; the 13 pre-2022 districts). https://developers.google.com/earth-engine/datasets/catalog/FAO_GAUL_2025_level2 |
| **Population** | **WorldPop** Global Project Population Data, 100 m, **2020** (`WorldPop/GP/100m/pop`). https://developers.google.com/earth-engine/datasets/catalog/WorldPop_GP_100m_pop |
| **Size** | **18,109 squares × 120 months = 2,173,080 monthly readings**, giving 18,109 fingerprint images (120 × 100 px) |

### Preprocessing (what the scripts do)
1. **`export_earth_engine.py`**: builds a 3 km grid (UTM zone 44N) over Andhra Pradesh, keeps squares whose centre is on land inside the state, and takes the mean monthly radiance and cloud-free coverage of each square for all 120 months, plus its 2020 population. Exports one CSV (`data/ap_nightlights.csv`).
2. **`prepare_dataset.py`**:
   - treats months with no cloud-free observations as missing and fills them by interpolation (9.1% of months);
   - clips negative values to 0 and applies `log1p`;
   - assigns border squares to the nearest Andhra Pradesh district, giving 13 districts;
   - tags 11 landmarks (Sri City / Krea University, Visakhapatnam, Vijayawada, Amaravati and more);
   - computes summary numbers (brightness 2016/2025, growth, trend, year of biggest jump, lockdown change, light per 1,000 people);
   - draws each square's fingerprint with the `inferno` colour map and one shared brightness scale (99.5th percentile).
3. **`extract_features.py`**: builds three feature sets and caches them:
   - **raw** (`embeddings.npy`): the 120 log-brightness values, compared by distance;
   - **normalised** (`embeddings_norm.npy`): each square scaled to itself, so only the *shape* of change counts, compared by cosine similarity;
   - **stats** (`embeddings_stats.npy`): summary numbers, compared by cosine similarity.

   It also saves 2D UMAP and t-SNE layouts for each set.
4. **`visual_analysis.py`**: shared logic for both apps (similarity search, arrangements, rendering, RasterFairy-style grid snapping, linked views, mosaics, 3D viewer). Run on its own, it makes the k-means development groups.

### Files in this repository
The processed, much smaller files are included so the apps run **without** Google Earth Engine:
`metadata.csv`, `data/lights_log.npy`, `data/clusters.csv`, `embeddings*.npy`, `data/umap_*.npy`, `data/tsne_*.npy`.

The raw export (`data/ap_nightlights.csv`) and the 18,109 fingerprint PNGs (`thumbnails/`) are **not** uploaded because they're large. Re-create them with the steps below.

---
## How it works: features, similarity and grid arrangements

**Feature extraction.** Each square's 120 monthly brightness values (log scale, cloudy months filled in) become three feature sets, cached as `.npy` files:
- **Raw**: the 120 values as they are, describing *how bright* a place is and when.
- **Normalised**: each square scaled to its own average and spread, describing only the *pattern of change*, whatever the brightness.
- **Summary statistics**: a few numbers per square (brightness 2016 and 2025, growth, trend, year of biggest jump, lockdown change, light per person).

**Similarity.** Raw fingerprints are compared by distance: similarity = 1 / (1 + RMS difference), so places with similar brightness values match. Normalised and summary features are compared by cosine similarity, so places whose numbers rise and fall together match. Clicking a square highlights its 10 most similar squares.

**Grid arrangements** (every square becomes one tile in a grid):
- **Raster**: squares in ID order, north to south and west to east.
- **Random**: squares shuffled, as a baseline with no structure.
- **Similarity (UMAP)** and **Similarity (t-SNE)**: the feature set is reduced to 2D with UMAP or t-SNE, then snapped to a grid with a RasterFairy-style method, so similar squares sit next to each other.
- **Growth**: squares sorted by growth from 2016 to 2025.
- **Map**: each square placed at its real position (UTM coordinates), forming a map of Andhra Pradesh.

**Development groups.** k-means (k = 6) on the chosen feature set; the groups are named automatically from their typical brightness and growth.

**Spatial test.** Moran's I on growth, with each square's 8 neighbours on the map, to check whether neighbouring places grew alike.
## Repository structure

```
india-after-dark/
├── data/                      # cached arrays (raw export not uploaded, see above)
├── export_earth_engine.py     # step 0: download from Google Earth Engine
├── prepare_dataset.py         # step 1: clean data, metadata.csv, fingerprints
├── extract_features.py        # step 2: feature sets + UMAP / t-SNE (cached)
├── visual_analysis.py         # shared logic + development groups
├── grid_generator.py          # saves all grid images and animations to outputs/
├── findings.py                # key numbers for the report -> outputs/findings/
├── app_streamlit.py           # Streamlit app
├── app_gradio.py              # Gradio app
├── embeddings.npy             # cached raw features (+ _norm, _stats)
├── metadata.csv               # one row per square
├── static/krea.spz            # 3D Krea world (Gaussian splat)
├── outputs/                   # grids, GIFs, findings
├── requirements.txt
└── README.md
```

---

## Setup

Requires **Python 3.10+**.

```bash
git clone https://github.com/sanjana-tangirala/india-after-dark-andhra-pradesh.git
cd india-after-dark-andhra-pradesh
python -m venv venv
# Windows:  venv\Scripts\activate      macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
```
## Run the native Python version (uses the included cached files)

The analysis runs as plain Python scripts in the virtual environment, without any web app:

```bash
python visual_analysis.py    # makes the 6 development groups (k-means) and prints a summary
python grid_generator.py     # saves every grid arrangement, the Sri City look-alikes and the snap-to-grid GIFs to outputs/
python findings.py           # saves the key numbers, method comparison and groups map to outputs/findings/
```

Open the `outputs/` folder to see the results. Every grid is saved as a PNG (raster, random, similarity by UMAP and t-SNE, growth and map), along with the most similar squares to Sri City under each feature set.

> **Windows note:** if `venv\Scripts\activate` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then try again.

## Run the apps (uses the included cached files)

```bash
streamlit run app_streamlit.py     # opens http://localhost:8501
python app_gradio.py               # opens http://127.0.0.1:7860
```

The first start takes a few seconds while the fingerprints are drawn into memory.

## Re-create everything from scratch (optional)

1. Create a Google Cloud project with Earth Engine enabled (free non-commercial tier), then run `pip install earthengine-api` and `earthengine authenticate`.
2. Put your project ID in `export_earth_engine.py` (`PROJECT = ...`) and run it. The export goes to Google Drive (folder `india_after_dark`). Download `ap_nightlights.csv` into `data/`.
3. Run the pipeline:
```bash
python prepare_dataset.py
python extract_features.py        # add --force to recompute UMAP / t-SNE
python visual_analysis.py
python grid_generator.py
python findings.py
```

---

## Main findings (from `findings.py`)

- **99%** of squares were brighter in 2025 than in 2016. The state's median brightness went from 0.24 to 0.68.
- **Development spreads locally:** neighbouring squares grew at clearly similar rates (Moran's I = 0.47, p = 0.005). Even though location is never used for comparison, 76% of each square's look-alikes by pattern of change lie in the same district, against 9% by chance.
- **No catching up:** 2016 brightness and growth are almost uncorrelated (r = +0.026), so dim areas did not grow faster than bright ones.
- **Regions:** North Andhra has the least light per person (0.368 per 1,000 people, against 0.478 in Rayalaseema), yet contains the fastest-growing district (Srikakulam).
- **Representation matters:** raw and normalised fingerprints share only 34% of look-alikes, and summary statistics share 4–5% with either.
- **Sri City (Krea University)**: brightness 7.7 to 11.8 (+53%). By brightness it now resembles district towns across the state; by pattern of change, its look-alikes are mostly in Chittoor.
- **Development groups on the map:** each square coloured by its group (normalised fingerprints). Similar places sit together, showing that development spreads locally.

![Development groups on the map](outputs/findings/groups_map.png)
See the project report for the full discussion and limitations. For example, neighbouring squares share cloudy months, and night light is a proxy for development, not a direct measure.

---

## Licences and attribution

- **VIIRS night lights:** public domain, provided without restriction on use and distribution (Earth Observation Group, Payne Institute for Public Policy, Colorado School of Mines).
- **FAO GAUL 2025:** FAO. 2025. Global Administrative Unit Layers (GAUL). https://data.apps.fao.org. Licence: CC BY 4.0.
- **WorldPop:** WorldPop (www.worldpop.org), School of Geography and Environmental Science, University of Southampton. Licence: CC BY 4.0.
- **Krea 3D world (`static/krea.spz`):** created by the author from their own photos with World Labs (Atlas).
- **Methods and libraries:** RasterFairy idea by Mario Klingemann (https://github.com/Quasimondo/RasterFairy), re-implemented here; t-SNE image grids inspired by ml4a (https://github.com/ml4a/ml4a); UMAP (umap-learn), scikit-learn, Apple Embedding Atlas, Spark (sparkjs.dev) with three.js, Streamlit, Gradio, Plotly, Pillow, matplotlib.

Derived data files in this repository (`metadata.csv`, `*.npy`) are shared under CC BY 4.0, with the attributions above.

---

## AI use and collaboration disclosure

- **AI tools:** Claude (Anthropic) was used to help further develop the project idea, writing and debugging code for pythpn and the apps, and explain the methods, while I directed the work with my own ideas and feedback. I chose the topic and region, set up Google Earth Engine and ran the data export, ran every script on my own computer, tested the apps, made the 3D Krea world from my own photos with World Labs, took the screenshots, and checked and interpreted the results used in the report. 
- **Group work:** This is my individual project.
