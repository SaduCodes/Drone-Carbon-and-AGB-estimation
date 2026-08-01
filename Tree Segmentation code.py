

import laspy
import numpy as np
import pandas as pd
from pyproj import Transformer

# =========================
# STEP 1: LOAD LAZ FILE
# =========================
las = laspy.read("Final 7-dense_point_cloud.laz")

x = las.x
y = las.y
z = las.z

points = np.vstack((x, y, z)).transpose()

# =========================
# GLOBAL DEBUG CHECK
# =========================
print("\n===== GLOBAL Z CHECK =====")
print("Z min:", np.min(z))
print("Z max:", np.max(z))
print("Z range:", np.max(z) - np.min(z))

# =========================
# STEP 2: DEFINE ROW GPS
# =========================
rows = [
    (-33.692028, 117.649538),  # Row 2 in this output
    (-33.692029, 117.650080)   # Row 3 in this output
]

# =========================
# STEP 3: DIAMETER VALUES
# =========================
diameter_values = {
    1: [14.4, 8.6, 7.9, 14.8, 9.9, 17.2, 8.5, 8.6, 16.1, 12.5, 9.8, 14.6, 13.2, 18.7],
    2: [8.9, 8.3, 9.4, 12.4, 16.5, 17.4, 10.1, 16.3, 11.4, 18.0, 11.1, 13.2, 13.1, 15.8]
}

# =========================
# STEP 4: CONVERT GPS → UTM
# =========================
transformer = Transformer.from_crs("epsg:4326", "epsg:32750", always_xy=True)

rows_utm = []
for lat, lon in rows:
    x0, y0 = transformer.transform(lon, lat)
    rows_utm.append((x0, y0))

# =========================
# STEP 5: PARAMETERS
# =========================
row_length = 40
row_width = 5
num_trees = 14

data = []

# =========================
# STEP 6: PROCESS EACH ROW
# =========================
for row_id, (x0, y0) in enumerate(rows_utm, start=1):

    print(f"\n===== Processing Row {row_id} =====")

    mask = (
        (x > x0 - row_width) & (x < x0 + row_width) &
        (y > y0) & (y < y0 + row_length)
    )

    row_points = points[mask]

    print("Total points in this row:", len(row_points))

    if len(row_points) == 0:
        print("❌ No points found")
        continue

    # =========================
    # PCA ALIGNMENT
    # =========================
    coords = row_points[:, :2]

    coords_mean = np.mean(coords, axis=0)
    coords_centered = coords - coords_mean

    cov = np.cov(coords_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eig(cov)

    principal_dir = eigvecs[:, np.argmax(eigvals)]

    projected = coords_centered @ principal_dir

    order = np.argsort(projected)
    row_points_sorted = row_points[order]
    projected_sorted = projected[order]

    # =========================
    # DISTANCE SPLIT INTO 14 TREES
    # =========================
    p_min = np.min(projected_sorted)
    p_max = np.max(projected_sorted)

    bins = np.linspace(p_min, p_max, num_trees + 1)

    # =========================
    # FEATURE EXTRACTION
    # =========================
    for i in range(num_trees):

        tree_num = i + 1

        mask_tree = (
            (projected_sorted >= bins[i]) &
            (projected_sorted < bins[i + 1])
        )

        tree = row_points_sorted[mask_tree]

        if len(tree) < 20:
            print(f"Tree {tree_num}: Too few points")
            continue

        z_vals = tree[:, 2]

        ground = np.percentile(z_vals, 10)
        canopy = np.percentile(z_vals, 90)

        tree_height = canopy - ground

        if tree_height < 2:
            print(f"Tree {tree_num}: Ignored (too small: {tree_height:.2f} m)")
            continue

        diameter = diameter_values[row_id][tree_num - 1]

        print(
            f"Tree {tree_num}: "
            f"Height = {tree_height:.2f} m, "
            f"Diameter = {diameter}"
        )

        feature = {
            "Row": row_id,
            "Tree": tree_num,
            "Height": tree_height,
            "Height_std": np.std(z_vals),
            "Point_count": len(z_vals),
            "Diameter": diameter
        }

        data.append(feature)

# =========================
# STEP 7: SAVE OUTPUT
# =========================
df = pd.DataFrame(data)

df.to_csv("FINAL_ML_DATASET.csv", index=False)

print("\n===== DONE =====")
print("Saved file: FINAL_ML_DATASET.csv")
print("\nFinal dataset preview:")
print(df)