"""
prepare_dataset.py
Stage 2 (Prepare) for "India After Dark: Andhra Pradesh".

Input : data/ap_nightlights.csv   (from export_earth_engine.py)
Output: metadata.csv                         one row per square, with stats and paths
        data/lights_log.npy                  cleaned log-brightness, shape (n_squares, 120)
        thumbnails/fingerprints/AP_xxxxx.png one 10 x 12 fingerprint image per square

Steps:
  1. Stable IDs (sorted north to south, west to east).
  2. Months with no cloud-free observations -> missing, then filled along each square's
     time series.
  3. Drop empty squares (no population and no light).
  4. Log-scale brightness, one global colour scale, draw fingerprints.
  5. Summary statistics and landmark tags (Sri City, cities).

Run:
  python prepare_dataset.py
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

RAW_CSV = Path("data/ap_nightlights.csv")
OUT_META = Path("metadata.csv")
OUT_LIGHTS = Path("data/lights_log.npy")
THUMB_DIR = Path("thumbnails/fingerprints")

MIN_COVERAGE = 1.0      # months with fewer cloud-free observations than this are treated as missing
MIN_POPULATION = 10     # squares with fewer people AND almost no light are dropped
MIN_BRIGHTNESS = 0.3    # nW/cm2/sr, maximum monthly brightness below this counts as "no light"
CELL_PX = 10            # each month becomes a 10 x 10 pixel block -> 120 x 100 px image
COLORMAP = "inferno"

# The 13 districts of Andhra Pradesh in the pre-2022 layout used by FAO GAUL 2025.
AP_DISTRICTS = {
    "Anantapur", "Chittoor", "East Godavari", "Guntur", "Krishna", "Kurnool",
    "Potti Sriramulu Nellore", "Prakasam", "Srikakulam", "Visakhapatnam",
    "Vizianagaram", "West Godavari", "Y S R Kadapa",
}

# Approximate (lat, lon) of places to tag. Check them on a map and adjust if needed.
LANDMARKS = {
    "Sri City (Krea University)": (13.55, 79.99),
    "Amaravati": (16.51, 80.52),
    "Vijayawada": (16.51, 80.62),
    "Visakhapatnam": (17.69, 83.22),
    "Guntur": (16.31, 80.44),
    "Tirupati": (13.63, 79.42),
    "Nellore": (14.44, 79.99),
    "Kurnool": (15.83, 78.04),
    "Kakinada": (16.99, 82.25),
    "Rajahmundry": (17.00, 81.80),
    "Anantapur": (14.68, 77.60),
}


def main():
    df = pd.read_csv(RAW_CSV)
    print(f"Loaded {len(df):,} squares from {RAW_CSV}")

    rad_cols = sorted(c for c in df.columns if c.startswith("r_"))
    cov_cols = sorted(c for c in df.columns if c.startswith("c_"))
    months = [c[2:] for c in rad_cols]                 # e.g. '2016_01'
    assert len(rad_cols) == 120, f"Expected 120 months, found {len(rad_cols)}"

    # 1. Stable IDs: north to south, then west to east
    df = df.sort_values(["lat", "lon"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "id", [f"AP_{i + 1:05d}" for i in range(len(df))])

    # 2. Cloud gaps -> missing -> fill along time
    rad = df[rad_cols].to_numpy(dtype=float)
    cov = df[cov_cols].to_numpy(dtype=float)
    rad = np.clip(rad, 0, None)                        # small negative values are sensor noise
    rad[cov < MIN_COVERAGE] = np.nan
    missing_share = np.isnan(rad).mean(axis=1)
    rad = (pd.DataFrame(rad).interpolate(axis=1, limit_direction="both")
           .fillna(0).to_numpy())
    print(f"Months filled because of clouds: {np.mean(missing_share):.1%} on average")

    # 3. Drop empty squares
    pop = df["population"].fillna(0).to_numpy()
    keep = ~((pop < MIN_POPULATION) & (rad.max(axis=1) < MIN_BRIGHTNESS))
    df = df.loc[keep, ["id", "lat", "lon", "district", "population"]].reset_index(drop=True).copy()
    rad, missing_share = rad[keep], missing_share[keep]
    print(f"Kept {keep.sum():,} squares, dropped {(~keep).sum():,} empty ones")

    # 4. Log scale and fingerprints on one global colour scale
    log_rad = np.log1p(rad)
    vmax = np.percentile(log_rad, 99.5)
    scaled = np.clip(log_rad / vmax, 0, 1)
    cmap = matplotlib.colormaps[COLORMAP]

    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for sq_id, values in zip(df["id"], scaled):
        grid = values.reshape(10, 12)                  # rows = years, columns = months
        rgb = (cmap(grid)[:, :, :3] * 255).astype(np.uint8)
        img = Image.fromarray(rgb).resize((12 * CELL_PX, 10 * CELL_PX), Image.NEAREST)
        path = THUMB_DIR / f"{sq_id}.png"
        img.save(path)
        paths.append(str(path).replace("\\", "/"))
    print(f"Saved {len(paths):,} fingerprints to {THUMB_DIR}")

    # 5. Summary statistics
    yearly = rad.reshape(-1, 10, 12).mean(axis=2)      # (n, 10 years)
    years = np.arange(2016, 2026)
    df["brightness_2016"] = yearly[:, 0].round(3)
    df["brightness_2025"] = yearly[:, -1].round(3)
    df["growth_log"] = (np.log1p(yearly[:, -1]) - np.log1p(yearly[:, 0])).round(3)
    df["trend_slope"] = np.polyfit(years, np.log1p(yearly).T, 1)[0].round(4)
    df["jump_year"] = years[1:][np.argmax(np.diff(yearly, axis=1), axis=1)]
    df["light_per_1000_people"] = (yearly[:, -1] / (pop[keep] + 1) * 1000).round(3)
    i_2019, i_2020 = months.index("2019_04"), months.index("2020_04")
    before = rad[:, i_2019:i_2019 + 2].mean(axis=1)
    during = rad[:, i_2020:i_2020 + 2].mean(axis=1)
    df["lockdown_change"] = ((during - before) / (before + 0.1)).round(3)
    df["missing_share"] = missing_share.round(3)
    df["fingerprint_path"] = paths

    # Border squares: a few squares just inside AP pick up a neighbouring state's district
    # (boundary layers do not line up exactly). Give them the district of the nearest AP square.
    ap_mask = df["district"].isin(AP_DISTRICTS)
    fix = df.index[~ap_mask]
    if len(fix):
        good = df[ap_mask]
        for i in fix:
            d = np.hypot(good["lat"] - df.at[i, "lat"], good["lon"] - df.at[i, "lon"])
            df.at[i, "district"] = good.at[d.idxmin(), "district"]
        print(f"Reassigned {len(fix)} border squares to their nearest AP district")

    # Landmarks: tag the nearest square within about 3 km
    df["landmark"] = ""
    for name, (lat, lon) in LANDMARKS.items():
        dist = np.hypot(df["lat"] - lat, (df["lon"] - lon) * np.cos(np.radians(lat)))
        i = dist.idxmin()
        if dist[i] < 0.03:                             # roughly 3 km in degrees
            df.loc[i, "landmark"] = name
        else:
            print(f"Note: no square found near {name}")

    meta_cols = ["id", "lat", "lon", "district", "population", "landmark",
                 "brightness_2016", "brightness_2025", "growth_log", "trend_slope",
                 "jump_year", "light_per_1000_people", "lockdown_change",
                 "missing_share", "fingerprint_path"]
    df[meta_cols].to_csv(OUT_META, index=False)
    np.save(OUT_LIGHTS, log_rad.astype(np.float32))

    print(f"\nSaved {OUT_META} ({len(df):,} rows) and {OUT_LIGHTS}")
    print(f"Districts found: {df['district'].nunique()}")
    print("Tagged landmarks:")
    print(df.loc[df["landmark"] != "", ["id", "landmark", "district",
                                        "brightness_2016", "brightness_2025"]].to_string(index=False))


if __name__ == "__main__":
    main()
