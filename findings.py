"""
findings.py
Stage 7 (Discover) for "India After Dark: Andhra Pradesh": the evidence for the report.

Run (after visual_analysis.py has created data/clusters.csv):
  python findings.py

Saves to outputs/findings/:
  groups_map.png          map of Andhra Pradesh coloured by development group (with legend)
  groups_table.csv        each group: size, brightness 2016 -> 2025, growth, top districts
  method_comparison.txt   how much raw / normalised / stats agree on "similar", how local similarity is,
                          and whether neighbouring squares grew alike (Moran's I)
  key_numbers.txt         the numbers to quote in the report
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import visual_analysis as va

OUT = Path("outputs/findings")
GROUP_FEATURE = "norm"        # groups by SHAPE of growth (the most informative grouping)
SAMPLE = 2000                 # squares sampled for the neighbour comparisons
K = 10                        # look-alikes compared per square


def font(size):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def groups(meta):
    col = f"cluster_{GROUP_FEATURE}"
    table = meta.groupby(col).agg(
        squares=("id", "size"),
        brightness_2016=("brightness_2016", "median"),
        brightness_2025=("brightness_2025", "median"),
        growth=("growth_log", "median"),
        population=("population", "sum"),
        top_districts=("district", lambda s: ", ".join(s.value_counts().index[:3])),
        landmarks=("landmark", lambda s: ", ".join(x for x in s if x)),
    )
    names = [va.group_names(GROUP_FEATURE)[int(g)] for g in table.index]
    table.insert(0, "name", names)
    table["share_of_state"] = (table["squares"] / len(meta)).round(3)
    table = table.round(3).sort_values("brightness_2025", ascending=False)
    table.to_csv(OUT / "groups_table.csv")

    # Map: every square coloured by its group
    grid = va.arrangement("map")
    cw, ch = va.TILE_W + 1, va.TILE_H + 1
    canvas = np.zeros((grid.shape[0] * ch + 1, grid.shape[1] * cw + 1, 3), dtype=np.uint8)
    canvas[:] = va.GAP_COLOUR
    colours = np.array(va.GROUP_COLOURS, dtype=np.uint8)
    g = meta[col].to_numpy()
    for (r, c), i in np.ndenumerate(grid):
        if i >= 0:
            canvas[1 + r * ch:1 + r * ch + va.TILE_H, 1 + c * cw:1 + c * cw + va.TILE_W] = colours[g[i] % len(colours)]
    img = Image.fromarray(canvas)
    legend_h = 60 + 42 * len(table)
    full = Image.new("RGB", (img.width, img.height + legend_h), (14, 15, 20))
    full.paste(img, (0, 0))
    d = ImageDraw.Draw(full)
    y = img.height + 20
    d.text((30, y), "Development groups (by shape of growth, 2016-2025)", fill=(235, 235, 240), font=font(30))
    y += 46
    for gid, row in table.iterrows():
        d.rectangle([30, y, 62, y + 28], fill=tuple(int(v) for v in colours[gid % len(colours)]))
        d.text((76, y), f"{row['name']}  -  {row['squares']:,} squares, brightness "
                        f"{row['brightness_2016']:.2f} -> {row['brightness_2025']:.2f}",
               fill=(220, 220, 228), font=font(24))
        y += 42
    full.save(OUT / "groups_map.png")
    return table


def morans_i(meta, column="growth_log", permutations=199):
    """Moran's I: do squares that touch on the map (8 neighbours) have similar values?
    ~0 = no more alike than random squares, clearly > 0 = neighbours are alike.
    The p-value compares with the same statistic after shuffling values across squares."""
    grid = va.arrangement("map")
    src, dst = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            a = grid[max(0, -dr):grid.shape[0] - max(0, dr), max(0, -dc):grid.shape[1] - max(0, dc)]
            b = grid[max(0, dr):, max(0, dc):][:a.shape[0], :a.shape[1]]
            ok = (a >= 0) & (b >= 0)
            src.append(a[ok])
            dst.append(b[ok])
    src, dst = np.concatenate(src), np.concatenate(dst)
    z = meta[column].to_numpy(dtype=float)
    z = z - z.mean()
    n, w = len(z), len(src)

    def stat(v):
        return (n / w) * np.sum(v[src] * v[dst]) / np.sum(v * v)

    observed = stat(z)
    rng = np.random.default_rng(0)
    shuffled = np.array([stat(rng.permutation(z)) for _ in range(permutations)])
    p = (np.sum(shuffled >= observed) + 1) / (permutations + 1)
    return observed, shuffled.mean(), p


def method_comparison(meta, features):
    rng = np.random.default_rng(42)
    idx = rng.choice(len(meta), min(SAMPLE, len(meta)), replace=False)
    nb = {name: va.neighbours_of(idx, name, K)[0] for name in features}
    lines = [f"Compared the {K} most similar squares for {len(idx):,} randomly chosen squares.", ""]

    lines.append("1. Do the feature sets agree on which places are similar?")
    lines.append("   (share of look-alikes that are the same under both feature sets)")
    names = list(nb)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            overlap = np.mean([len(set(p) & set(q)) / K for p, q in zip(nb[names[a]], nb[names[b]])])
            lines.append(f"   {names[a]:>5} vs {names[b]:<5}: {overlap:.0%} of look-alikes in common")
    lines.append("")

    district = meta["district"].to_numpy()
    counts = meta["district"].value_counts()
    chance = np.mean([(counts[district[i]] - 1) / (len(meta) - 1) for i in idx])
    lines.append("2. How local is similarity? (share of look-alikes in the same district)")
    lines.append(f"   chance (random squares): {chance:.0%}")
    for name in names:
        same = np.mean([np.mean(district[row] == district[i]) for i, row in zip(idx, nb[name])])
        lines.append(f"   {name:>5}: {same:.0%}  ({same / chance:.1f}x chance)")
    lines.append("")

    observed, expected, p = morans_i(meta)
    lines.append("3. Did neighbouring squares grow alike? (Moran's I on growth 2016-2025, 8 map neighbours)")
    lines.append(f"   Moran's I = {observed:.3f}   (random arrangement would give about {expected:.3f}; p = {p:.3f})")
    if observed >= 0.3 and p < 0.05:
        verdict = "YES - strong: neighbouring squares grew at clearly similar rates."
    elif observed >= 0.1 and p < 0.05:
        verdict = "YES - moderate: neighbouring squares tend to grow alike, but with plenty of local variation."
    else:
        verdict = "NO - neighbouring squares are not clearly more alike than random squares."
    lines.append(f"   Verdict: {verdict}")
    lines.append("")
    lines.append("Reading: a low agreement means the feature sets define 'similar' differently;")
    lines.append("a same-district share far above chance means places tend to develop like their neighbours.")
    text = "\n".join(lines)
    (OUT / "method_comparison.txt").write_text(text, encoding="utf-8")
    return text


def key_numbers(meta, table):
    lines = [f"Squares: {len(meta):,} (3 km each) across {meta['district'].nunique()} districts", ""]
    brighter = (meta["brightness_2025"] > meta["brightness_2016"]).mean()
    lines.append(f"Squares brighter in 2025 than 2016: {brighter:.0%}")
    lines.append(f"State median brightness: {meta['brightness_2016'].median():.2f} (2016) -> "
                 f"{meta['brightness_2025'].median():.2f} (2025)")
    corr = np.corrcoef(np.log1p(meta["brightness_2016"]), meta["growth_log"])[0, 1]
    lines.append(f"Convergence (2016 brightness vs growth correlation): {corr:+.3f}  "
                 f"({'dimmer places caught up' if corr < -0.1 else 'bright places pulled ahead' if corr > 0.1 else 'no catching up: dim and bright places grew at similar rates'})")
    lines.append("")

    lines.append("Regions:")
    reg = meta.groupby("region").agg(squares=("id", "size"), population=("population", "sum"),
                                     light=("brightness_2025", "sum"), growth=("growth_log", "median"))
    reg["light_per_1000"] = reg["light"] / reg["population"] * 1000
    for name, r in reg.sort_values("light_per_1000").iterrows():
        lines.append(f"  {name:<15} {int(r['squares']):>6,} squares | light per 1,000 people {r['light_per_1000']:.3f} "
                     f"| median growth {r['growth']:+.3f}")
    lines.append("")

    lines.append("Fastest-growing districts (median growth):")
    for name, v in meta.groupby("district")["growth_log"].median().sort_values(ascending=False).head(5).items():
        lines.append(f"  {name:<25} {v:+.3f}")
    lines.append("")

    lines.append("Development groups (largest share first):")
    for _, r in table.sort_values("squares", ascending=False).iterrows():
        lines.append(f"  {r['name']:<28} {r['share_of_state']:.0%} of squares | top: {r['top_districts']}")
    lines.append("")

    sri = meta.index[meta["landmark"].str.startswith("Sri City")]
    if len(sri):
        i = int(sri[0])
        r = meta.loc[i]
        lines.append(f"Sri City (Krea University), {r['id']}: brightness {r['brightness_2016']:.2f} -> "
                     f"{r['brightness_2025']:.2f} ({(r['brightness_2025'] / r['brightness_2016'] - 1):+.0%})")
        for feat in ["raw", "norm"]:
            idx, _ = va.similar(i, feat, 10)
            same = (meta.loc[idx, "district"] == r["district"]).mean()
            lines.append(f"  10 look-alikes ({feat}): {same:.0%} in {r['district']}; districts: "
                         + ", ".join(meta.loc[idx, "district"].value_counts().index))
    text = "\n".join(lines)
    (OUT / "key_numbers.txt").write_text(text, encoding="utf-8")
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, features, _, _ = va.load()
    if f"cluster_{GROUP_FEATURE}" not in meta:
        raise SystemExit("Run python visual_analysis.py first (it creates data/clusters.csv).")
    table = groups(meta)
    print("=== Development groups ===")
    print(table[["name", "squares", "brightness_2016", "brightness_2025", "growth", "top_districts"]].to_string())
    print("\n=== Method comparison ===")
    print(method_comparison(meta, features))
    print("\n=== Key numbers ===")
    print(key_numbers(meta, table))
    print(f"\nSaved groups_map.png, groups_table.csv, method_comparison.txt, key_numbers.txt to {OUT}/")


if __name__ == "__main__":
    main()
