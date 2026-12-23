"""
export_earth_engine.py
Stage 1 (Select data) for "India After Dark: Andhra Pradesh".

What it does:
  1. Loads the Andhra Pradesh boundary and districts (FAO GAUL 2025) and checks that
     it is the post-2014 state (Hyderabad outside).
  2. Builds a 3 km grid over the state, keeping only squares whose centre is inside AP
     (this drops sea squares along the coast).
  3. Stacks the 120 monthly VIIRS night-light images (2016-2025) into one image and
     averages them per square in a single pass. Also exports cloud-free coverage (cf_cvg).
  4. Adds population per square (WorldPop 2020) and the district name.
  5. TEST_MODE = True  -> small area around Sri City, prints results here (fast check).
     TEST_MODE = False -> whole state, exported as one CSV to your Google Drive.

Run:
  python export_earth_engine.py
"""

import datetime
import sys

import ee

# ----------------------------------------------------------------------------
# Settings: change PROJECT to your own Google Cloud project ID
# ----------------------------------------------------------------------------
PROJECT = "your-cloud-project-id"   # <-- CHANGE THIS
TEST_MODE = False                    # run True first, then False for the full export

START_YEAR, END_YEAR = 2016, 2025    # 10 years x 12 months = 120 values
CELL_SIZE_M = 3000                   # 3 km squares
DRIVE_FOLDER = "india_after_dark"
SRI_CITY = (79.99, 13.55)            # (lon, lat), approximate - check on a map
TEST_RADIUS_M = 15000                # test area: 15 km around Sri City

ee.Initialize(project=PROJECT)

# ----------------------------------------------------------------------------
# 1. Boundaries
# ----------------------------------------------------------------------------
# FAO GAUL 2025 boundaries (current, CC BY 4.0). We pick the state that contains
# Vijayawada, then check that Hyderabad is NOT inside it (i.e. post-2014 Andhra Pradesh).
VIJAYAWADA = ee.Geometry.Point([80.62, 16.51])
HYDERABAD = ee.Geometry.Point([78.47, 17.39])

ap = ee.FeatureCollection("FAO/GAUL/2025/level1").filterBounds(VIJAYAWADA)
ap_feature = ee.Feature(ap.first())
props = ap_feature.toDictionary().getInfo()
print("State boundary found:", {k: v for k, v in props.items() if "name" in k.lower()})

ap_geom = ap_feature.geometry().simplify(500)
if ap_geom.contains(HYDERABAD, 100).getInfo():
    print("ERROR: this boundary still includes Hyderabad (pre-2014 Andhra Pradesh). Stopping.")
    sys.exit(1)
print("Check passed: Hyderabad is outside the boundary, so this is post-2014 Andhra Pradesh.")

districts = ee.FeatureCollection("FAO/GAUL/2025/level2").filterBounds(ap_geom)
district_props = ee.Feature(districts.first()).propertyNames().getInfo()
name_candidates = [p for p in district_props if "name" in p.lower() and "2" in p]
if not name_candidates:
    print("Could not find a district-name field. Fields available:", district_props)
    sys.exit(1)
DISTRICT_FIELD = name_candidates[0]
print(f"District name field: {DISTRICT_FIELD}")
print("Districts touching the state (includes some border districts of neighbours):",
      districts.size().getInfo())

# ----------------------------------------------------------------------------
# 2. Grid of 3 km squares (UTM zone 44N covers Andhra Pradesh)
# ----------------------------------------------------------------------------
if TEST_MODE:
    region = ee.Geometry.Point(list(SRI_CITY)).buffer(TEST_RADIUS_M).bounds()
else:
    region = ap_geom

grid_proj = ee.Projection("EPSG:32644").atScale(CELL_SIZE_M)
cells = region.coveringGrid(grid_proj)


def prep_cell(cell):
    centre = cell.geometry().centroid(10)
    coords = centre.coordinates()
    district = districts.filterBounds(centre).first()
    return cell.set({
        "lon": coords.get(0),
        "lat": coords.get(1),
        "inside": ap_geom.contains(centre, 10),
        "district": ee.Algorithms.If(district, ee.Feature(district).get(DISTRICT_FIELD), "Unknown"),
    })


cells = cells.map(prep_cell).filter(ee.Filter.eq("inside", True))

# ----------------------------------------------------------------------------
# 3. Night lights: 120 monthly images stacked into one 240-band image
# ----------------------------------------------------------------------------
viirs = (ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
         .filterDate(f"{START_YEAR}-01-01", f"{END_YEAR + 1}-01-01")
         .sort("system:time_start"))

times = viirs.aggregate_array("system:time_start").getInfo()
labels = [datetime.datetime.fromtimestamp(t / 1000, datetime.timezone.utc).strftime("%Y_%m")
          for t in times]
print(f"Monthly images found: {len(labels)} (expected 120), from {labels[0]} to {labels[-1]}")
if len(labels) != 120:
    print("WARNING: not 120 months - some months are missing. Note which ones before continuing.")

rad_names = [f"r_{m}" for m in labels]   # brightness (avg_rad)
cov_names = [f"c_{m}" for m in labels]   # cloud-free observations (cf_cvg)

stack = (viirs.select("avg_rad").toBands().rename(rad_names)
         .addBands(viirs.select("cf_cvg").toBands().rename(cov_names)))

lights = stack.reduceRegions(
    collection=cells, reducer=ee.Reducer.mean(), scale=463.83, tileScale=4)

# ----------------------------------------------------------------------------
# 4. Population (WorldPop 2020, 100 m) summed per square
# ----------------------------------------------------------------------------
pop = (ee.ImageCollection("WorldPop/GP/100m/pop")
       .filter(ee.Filter.eq("country", "IND"))
       .filter(ee.Filter.eq("year", 2020))
       .mosaic()
       .rename("population"))

result = pop.reduceRegions(
    collection=lights,
    reducer=ee.Reducer.sum().setOutputs(["population"]),
    scale=100,
    tileScale=4)

selectors = ["lat", "lon", "district", "population"] + rad_names + cov_names

# ----------------------------------------------------------------------------
# 5. Test print or full export
# ----------------------------------------------------------------------------
if TEST_MODE:
    n = result.size().getInfo()
    print(f"\nTEST: {n} squares within {TEST_RADIUS_M // 1000} km of Sri City (inside AP)")
    sample = result.limit(3).getInfo()["features"]
    for f in sample:
        p = f["properties"]
        first_year = [round(p.get(f"r_{START_YEAR}_{m:02d}") or 0, 2) for m in range(1, 13)]
        print(f"\n  lat {p['lat']:.3f}, lon {p['lon']:.3f} | {p['district']} | "
              f"population {round(p.get('population') or 0)}")
        print(f"  {START_YEAR} monthly brightness: {first_year}")
    print("\nIf these look sensible, set TEST_MODE = False and run again for the full state.")
else:
    task = ee.batch.Export.table.toDrive(
        collection=result,
        description="ap_nightlights",
        folder=DRIVE_FOLDER,
        fileNamePrefix="ap_nightlights",
        fileFormat="CSV",
        selectors=selectors)
    task.start()
    print("\nExport started: ap_nightlights.csv -> Google Drive folder", DRIVE_FOLDER)
    print("Track it at https://code.earthengine.google.com (Tasks tab) - may take 10-60 minutes.")
    print("When done, download the CSV into the data/ folder of this project.")
