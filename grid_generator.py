"""
grid_generator.py
Stage 5 (Arrange) for "India After Dark: Andhra Pradesh" - the native Python version of the grid.

Saves one mosaic image per arrangement into outputs/:
  grid_raster.png              original order (IDs run north to south, west to east)
  grid_random.png              shuffled with a fixed seed
  grid_growth.png              dimming (top left) to booming (bottom right)
  grid_map.png                 every square at its real map position: a glowing map of AP
  grid_similarity_<feature>.png  UMAP layout for raw / norm / stats features
  sri_city_neighbours_<feature>.png  map with Sri City (white) and its 10 look-alikes (cyan)

Run:
  python grid_generator.py
"""

from pathlib import Path

import visual_analysis as va

OUT = Path("outputs")


def main():
    OUT.mkdir(exist_ok=True)
    meta, features, _, _ = va.load()
    print(f"{len(meta):,} squares")

    jobs = [("raster", "raw"), ("random", "raw"), ("growth", "raw"), ("map", "raw")]
    jobs += [("similarity", f) for f in features]
    jobs += [("tsne", f) for f in va.layouts()["tsne"]]
    for name, feature in jobs:
        grid = va.arrangement(name, feature)
        img = va.render(grid, scale=1)
        path = OUT / (f"grid_similarity_{feature}.png" if name == "similarity"
                      else f"grid_tsne_{feature}.png" if name == "tsne" else f"grid_{name}.png")
        img.save(path)
        print(f"Saved {path}  ({grid.shape[1]} x {grid.shape[0]} tiles, {img.width} x {img.height} px)")

    sri = meta.index[meta["landmark"].str.startswith("Sri City")]
    if len(sri):
        i = int(sri[0])
        for feature in ["raw", "norm"]:
            idx, _ = va.similar(i, feature, 10)
            img = va.render(va.arrangement("map"), scale=1, highlight=idx, selected=i)
            path = OUT / f"sri_city_neighbours_{feature}.png"
            img.save(path)
            print(f"Saved {path}")

    for method in ["tsne", "umap"]:
        if "norm" in va.layouts()[method]:
            gif = OUT / f"snap_to_grid_{method}_norm.gif"
            va.snap_animation_gif(gif, method, "norm")
            print(f"Saved {gif}  (cloud -> grid animation)")

    for i in meta.index[meta["landmark"] != ""]:
        va.fingerprint_image(int(i)).save(OUT / f"fingerprint_{meta.at[i, 'landmark'].split(' (')[0].replace(' ', '_')}.png")
    print("Saved large fingerprints of each landmark to outputs/")


if __name__ == "__main__":
    main()
