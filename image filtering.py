import os
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import pandas as pd

# ==========================================
# EXTRACT GPS INFO
# ==========================================

def get_gps_info(exif_data):

    gps_data = {}

    for key in exif_data:

        if TAGS.get(key) == "GPSInfo":

            for t in exif_data[key]:

                sub_tag = GPSTAGS.get(t)
                gps_data[sub_tag] = exif_data[key][t]

    return gps_data


def convert_to_degrees(value):

    d, m, s = value

    return float(d) + float(m)/60 + float(s)/3600


# ==========================================
# MAIN PROCESS
# ==========================================

data = []

folder = "."   # current folder

for file in os.listdir(folder):

    if file.lower().endswith(".jpg"):

        try:

            path = os.path.join(folder, file)

            img = Image.open(path)

            exif = img._getexif()

            if exif:

                gps = get_gps_info(exif)

                if "GPSLatitude" in gps and "GPSLongitude" in gps:

                    lat = convert_to_degrees(gps["GPSLatitude"])
                    lon = convert_to_degrees(gps["GPSLongitude"])

                    # South latitude
                    if gps["GPSLatitudeRef"] == "S":
                        lat = -lat

                    # West longitude
                    if gps["GPSLongitudeRef"] == "W":
                        lon = -lon

                    # ==========================================
                    # FILTER IMAGES NEAR VALIDATION ROWS
                    # ==========================================

                    if (lat < -33.6915) and (lat > -33.6930):

                        data.append([file, lat, lon])

        except:
            continue


# ==========================================
# SAVE FILTERED CSV
# ==========================================

df = pd.DataFrame(data, columns=["Image", "Latitude", "Longitude"])

df.to_csv("selected_images1.csv", index=False)

print("✅ selected_images1.csv created")
print(df.head())