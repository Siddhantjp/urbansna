import sys

# Force stdout/stderr to use UTF-8 so Unicode prints (like "≈") won't fail on Windows.
# Works on Python 3.7+
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    # older Python where reconfigure isn't available — fallback to environment hint
    pass


import numpy as np
import pandas as pd
import sys
input_csv = sys.argv[1] if len(sys.argv) > 1 else "map.csv"

df = pd.read_csv(input_csv)

df=df.drop(columns=['highway', 'junction', 'name:kn', 'note', 'direction', 'noexit', 'is_in', 'name:ta','place','wheelchair','loc_name','network','operator','public_transport','addr:city','addr:street','religion','atm'])
last_col = df.iloc[:, -1]
df=df.iloc[:, :5]
df=df.drop(columns=['name:en'])
df = df.drop_duplicates(subset=['name'], keep='first')
df = pd.concat([df, last_col], axis=1)
df = df[df['amenity'].notna()]
import pandas as pd
from shapely import wkt
from shapely.geometry import Point, LineString, MultiLineString, Polygon, MultiPolygon, GeometryCollection
from pyproj import CRS, Transformer

# ---- 1) Load & parse WKT ----
# df = pd.read_csv("/content/preprocessed_osm (9).csv")
WKT_COL = "WKT"  # <-- your column name

def safe_loads(s):
    try:
        g = wkt.loads(str(s).strip())
        return None if g.is_empty else g
    except Exception:
        return None

df["geometry"] = df[WKT_COL].apply(safe_loads)
df = df[df["geometry"].notna()].copy()

# ---- 2) Reduce each geometry to a single representative Point ----
def longest_linestring(mls):
    return max(list(mls.geoms), key=lambda ls: ls.length) if len(mls.geoms) else None

def largest_polygon(mp):
    return max(list(mp.geoms), key=lambda p: p.area) if len(mp.geoms) else None

def to_single_point(g):
    if g is None:
        return None
    if isinstance(g, Point):
        return g
    if isinstance(g, LineString):
        return g.interpolate(0.5, normalized=True)
    if isinstance(g, MultiLineString):
        ls = longest_linestring(g)
        return ls.interpolate(0.5, normalized=True) if ls else None
    if isinstance(g, Polygon):
        c = g.centroid
        return c if g.contains(c) else g.representative_point()
    if isinstance(g, MultiPolygon):
        p = largest_polygon(g)
        if p is None: return None
        c = p.centroid
        return c if p.contains(c) else p.representative_point()
    if isinstance(g, GeometryCollection):
        if g.is_empty: return None
        for sub in g.geoms:
            if isinstance(sub, Point):
                return sub
        return g.representative_point()
    # fallback
    return g.representative_point()

df["node_pt"] = df["geometry"].apply(to_single_point)
df = df[df["node_pt"].notna()].copy()

# lon/lat from the point
df["lon"] = df["node_pt"].apply(lambda p: p.x)
df["lat"] = df["node_pt"].apply(lambda p: p.y)

# ---- 3) Build a local Cartesian CRS (meters) & transform to x,y ----
# Use Azimuthal-Equidistant centered on dataset to minimize distortion
center_lon = df["lon"].mean()
center_lat = df["lat"].mean()
local_crs = CRS.from_proj4(f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +units=m +no_defs +ellps=WGS84")
transformer = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)

# Transform all points
xs, ys = transformer.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
df["x"] = xs
df["y"] = ys

# ---- 4) Keep only what you need (x,y) or keep extras as you like ----
# If you want just x,y:
# out = df[["x","y"]].copy()
# out.to_csv("cartesian_points.csv", index=False)

# Or keep original + x,y:
# df.to_csv("features_with_xy.csv", index=False) 
# amenity_equity_folium_dynamic.py
import pandas as pd, numpy as np
import folium
from sklearn.neighbors import NearestNeighbors
from pyproj import Geod
import math

# -------------- CONFIG (tweak these density knobs if you want) --------------
CSV_PATH = "/content/features_with_xy.csv"   # input CSV
K_NEIGH = 3                  # neighbors for topology
BUS_THRESH_M = 500
RAIL_THRESH_M = 1000

# density assumptions (defaults; change if you want stricter/looser)
HOSP_PER_KM2 = 0.3          # hospitals per sq.km (0.3 => 1 hospital per ~3.3 km²)
RESTAURANTS_PER_KM2 = 5.0   # restaurants per sq.km
UTILITIES_PER_KM2 = 1.5     # how many distinct utility categories per sq.km to expect
UTILITY_CATEGORIES = ["bank","pharmacy","school","police","fuel","post_office","clinic","atm","library","college","kindergarten"]
# ----------------------------------------------------------------------------

# load + basic cleanup
# df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["lon","lat"]).copy()
df["amenity"] = df["amenity"].fillna("").astype(str).str.lower()
df = df.reset_index(drop=True)

# geodesic helper
geod = Geod(ellps="WGS84")
def geo_dist(lon1, lat1, lon2, lat2):
    return float(geod.inv(lon1, lat1, lon2, lat2)[2])

# center & bounding radius (meters) and area (km^2)
center_lon = df["lon"].mean(); center_lat = df["lat"].mean()
df["dist_to_center_m"] = df.apply(lambda r: geo_dist(center_lon, center_lat, r["lon"], r["lat"]), axis=1)
radius_m = float(df["dist_to_center_m"].max())
area_km2 = math.pi * (radius_m**2) / 1e6

# dynamic thresholds derived from area
min_hospitals = max(1, round(HOSP_PER_KM2 * area_km2))
min_restaurants = max(1, round(RESTAURANTS_PER_KM2 * area_km2))
min_utility_categories = min(len(UTILITY_CATEGORIES), max(1, round(UTILITIES_PER_KM2 * area_km2)))

# amenity tag groups
HOSP = {"hospital","clinic","health_centre","healthcare","medical_centre"}
FOOD = {"restaurant","fast_food","cafe","food_court"}
BUS = {"bus_stop","bus_station","public_transport","bus"}
RAIL = {"railway_station","metro_station","tram_stop","ferry_terminal","station"}
GREEN = {"park","garden","playground","recreation_ground","green_space"}

# features inside bounding radius
inside = df[df["dist_to_center_m"] <= radius_m].copy()

# counts inside radius
n_hosp = int(inside[inside["amenity"].isin(HOSP)].shape[0])
n_food = int(inside[inside["amenity"].isin(FOOD)].shape[0])
util_counts = {u: int(inside[inside["amenity"]==u].shape[0]) for u in UTILITY_CATEGORIES}
n_util_distinct = sum(1 for v in util_counts.values() if v>0)

# nearest transport from center (search whole dataset)
def nearest_dist_to_set(center_lon, center_lat, df, set_tags):
    cand = df[df["amenity"].isin(set_tags)]
    if cand.empty: return None
    return float(cand.apply(lambda r: geo_dist(center_lon, center_lat, r["lon"], r["lat"]), axis=1).min())

nearest_bus = nearest_dist_to_set(center_lon, center_lat, df, BUS)
nearest_rail = nearest_dist_to_set(center_lon, center_lat, df, RAIL)
transport_ok = ((nearest_bus is not None and nearest_bus <= BUS_THRESH_M) or
                (nearest_rail is not None and nearest_rail <= RAIL_THRESH_M))

# nearest-distance arrays for inequality (per node -> distance to nearest of set)
def nearest_array_for_set(df_nodes, tags):
    cand = df[df["amenity"].isin(tags)]
    if cand.empty: return None
    lons = cand["lon"].to_numpy(); lats = cand["lat"].to_numpy()
    return np.array([min(geo_dist(r["lon"], r["lat"], lon, lat) for lon,lat in zip(lons,lats)) for _,r in df_nodes.iterrows()])

d_hosp = nearest_array_for_set(df, HOSP)
d_food = nearest_array_for_set(df, FOOD)
d_park = nearest_array_for_set(df, GREEN)
d_trans = nearest_array_for_set(df, BUS.union(RAIL))

# inequality metrics
def gini(a):
    a = np.array(a, dtype=float)
    a = a[~np.isnan(a)]
    if a.size==0: return None
    if (a<0).any(): a = a - a.min()
    if a.sum()==0: return 0.0
    a = a + 1e-12
    a_sorted = np.sort(a)
    n = a_sorted.size
    cum = np.cumsum(a_sorted)
    return float((2*np.sum((np.arange(1,n+1)*a_sorted))) / (n*cum[-1]) - (n+1)/n)

def cv(a):
    a = np.array(a, dtype=float)
    a = a[~np.isnan(a)]
    if a.size==0 or a.mean()==0: return None
    return float(a.std()/a.mean())

inequality = {
    "hospital": {"gini": gini(d_hosp), "cv": cv(d_hosp), "median_m": float(np.median(d_hosp)) if d_hosp is not None else None},
    "food":     {"gini": gini(d_food), "cv": cv(d_food), "median_m": float(np.median(d_food)) if d_food is not None else None},
    "park":     {"gini": gini(d_park), "cv": cv(d_park), "median_m": float(np.median(d_park)) if d_park is not None else None},
    "transit":  {"gini": gini(d_trans), "cv": cv(d_trans), "median_m": float(np.median(d_trans)) if d_trans is not None else None}
}

# simple network signals (KNN on x,y)
coords = df[["x","y"]].to_numpy()
if len(coords) > 1:
    k_eff = min(K_NEIGH, len(coords)-1)
    nn = NearestNeighbors(n_neighbors=k_eff+1).fit(coords)
    dists, idxs = nn.kneighbors(coords)
    df["degree"] = [k_eff for _ in range(len(df))]
    # closeness_proxy = 1 / mean neighbor distance (units: 1/meters). also store mean neighbor distance
    df["mean_nbr_dist_m"] = [np.mean(dists[i][1:]) if dists.shape[1]>1 else np.nan for i in range(len(dists))]
    df["closeness_proxy"] = [1.0/(m+1e-9) if not np.isnan(m) else 0.0 for m in df["mean_nbr_dist_m"]]
else:
    df["degree"] = 0; df["mean_nbr_dist_m"] = np.nan; df["closeness_proxy"] = 0.0

# top central nodes by closeness proxy (higher is better: more central / locally well-connected)
top_central = df.sort_values("closeness_proxy", ascending=False).head(8)[["osm_id","name","amenity","closeness_proxy","mean_nbr_dist_m"]]

# classification using dynamic thresholds
hospital_pass = n_hosp >= min_hospitals
restaurant_pass = n_food >= min_restaurants
utility_pass = n_util_distinct >= min_utility_categories
classification = "EQUITABLE" if (hospital_pass and restaurant_pass and utility_pass and transport_ok) else "INEQUITABLE"

# ---- print readable report including interpretation guidance ----
print("\n=== LIVABILITY / EQUITY SUMMARY (dynamic thresholds) ===\n")
print(f"Center (lon,lat): {center_lon:.6f}, {center_lat:.6f}")
print(f"Radius (m): {radius_m:.0f}  | Area ≈ {area_km2:.3f} km²\n")
print("Dynamic thresholds (derived from area):")
print(f"- hospitals required = {min_hospitals}  (HOSP_PER_KM2={HOSP_PER_KM2})")
print(f"- restaurants required = {min_restaurants}  (RESTAURANTS_PER_KM2={RESTAURANTS_PER_KM2})")
print(f"- distinct utility categories required = {min_utility_categories}\n")

print("Counts inside radius:")
print(f"- hospitals: {n_hosp}")
print(f"- restaurants: {n_food}")
print(f"- distinct utility categories present: {n_util_distinct}  (present: {[u for u,v in util_counts.items() if v>0]})\n")

print("Transport accessibility (from center):")
print(f"- nearest bus: {nearest_bus:.0f} m" if nearest_bus is not None else "- nearest bus: no data")
print(f"- nearest rail: {nearest_rail:.0f} m" if nearest_rail is not None else "- nearest rail: no data")
print(f"- transport pass (bus ≤ {BUS_THRESH_M}m or rail ≤ {RAIL_THRESH_M}m): {transport_ok}\n")

print("Inequality metrics (for distance-to-nearest):")
print(" (median) shows typical travel distance; (Gini) shows unequal spread (0 = equal, >0.4 = high inequality); (CV) shows relative dispersion")
for k,v in inequality.items():
    print(f"- {k}: median = {v['median_m']:.0f} m" if v['median_m'] is not None else f"- {k}: no data")
    if v['gini'] is not None:
        print(f"    Gini = {v['gini']:.3f} | CV = {v['cv']:.3f}\n")
    else:
        print(f"    Gini = no data | CV = no data\n")


print("Interpretation guidance (quick):")
print("- HIGH median + HIGH Gini for hospitals => both scarce and very unevenly distributed → health desert risk, target mobile clinics or new facilities in low-access clusters.")
print("- LOW median + HIGH Gini => many people close but some areas very underserved → targeted interventions.")
print("- HIGH CV implies large relative variation; monitor both CV and Gini together.\n")

print("Closeness / proximity meaning (per-row):")
print("- closeness_proxy = 1 / (mean distance to K nearest neighbours).")
print("- larger closeness_proxy → node is locally well-connected (mean neighbor distance small).")
print("- to convert closeness_proxy to mean neighbor distance (meters): mean_m = 1 / closeness_proxy.")
print("- example: closeness_proxy = 0.01 → mean neighbor distance ≈ 100 m.\n")

print("Top central nodes (closeness proxy; mean neighbor distance in m):")
print(top_central.to_string(index=False))
print("\nFinal classification:", classification)
if classification.startswith("INEQUITABLE"):
    print("Missing or insufficient: ",
          [k for k,v in [("hospitals",hospital_pass),("restaurants",restaurant_pass),("utilities",utility_pass),("transport",transport_ok)] if not v])
print("\nMap with markers & KNN edges saved to amenity_equity_map.html (next).")

# ---- Folium map (colored markers + KNN edges) ----
m = folium.Map(location=[center_lat, center_lon], zoom_start=15, control_scale=True)
amenities = df["amenity"].unique().tolist()
palette = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"]
colors = {a: palette[i % len(palette)] for i,a in enumerate(amenities)}

# draw KNN edges (lon,lat) if available
if len(coords) > 1:
    for i in range(len(coords)):
        for j_idx, dist in zip(idxs[i][1:], dists[i][1:]):
            u_lon, u_lat = df.loc[i, "lon"], df.loc[i, "lat"]
            v_lon, v_lat = df.loc[j_idx, "lon"], df.loc[j_idx, "lat"]
            folium.PolyLine(locations=[(u_lat,u_lon),(v_lat,v_lon)], color="#999999", weight=1, opacity=0.6).add_to(m)

# add markers with popup including mean neighbor distance and nearest-service distances
for _, r in df.iterrows():
    name = r["name"] if pd.isna(r["name"]) and r["name"]!="" else str(int(r["osm_id"]))
    am = r["amenity"] or "unknown"
    cl = colors.get(am, "#000000")
    # compute node-level nearest distances (if data exists)
    def node_nearest_to(tags):
        cand = df[df["amenity"].isin(tags)]
        if cand.empty: return None
        return float(cand.apply(lambda row: geo_dist(r["lon"], r["lat"], row["lon"], row["lat"]), axis=1).min())
    nh = node_nearest_to(HOSP); nf = node_nearest_to(FOOD); npk = node_nearest_to(GREEN); nt = node_nearest_to(BUS.union(RAIL))
    popup_html = f"<b>{name}</b><br>Amenity: {am}<br>degree={int(r['degree'])} mean_nbr_dist≈{r['mean_nbr_dist_m']:.0f}m<br>"
    popup_html += f"nearest_hospital: {nh:.0f} m<br>" if nh is not None else "nearest_hospital: no data<br>"
    popup_html += f"nearest_food: {nf:.0f} m<br>" if nf is not None else "nearest_food: no data<br>"
    popup_html += f"nearest_park: {npk:.0f} m<br>" if npk is not None else "nearest_park: no data<br>"
    popup_html += f"nearest_transit: {nt:.0f} m<br>" if nt is not None else "nearest_transit: no data<br>"
    folium.CircleMarker(location=[r["lat"], r["lon"]],
                        radius=4,
                        color=cl,
                        fill=True,
                        fillOpacity=0.9,
                        tooltip=folium.Tooltip(popup_html, sticky=True)).add_to(m)

# legend
legend_html = '<div style="position: fixed; bottom: 20px; left: 20px; z-index:9999; background:white; padding:6px; border-radius:6px;">'
legend_html += "<b>Amenities</b><br>"
for a,c in colors.items():
    legend_html += f'<span style="display:inline-block;width:12px;height:12px;background:{c};margin-right:6px;"></span>{a}<br>'
legend_html += "</div>"
m.get_root().html.add_child(folium.Element(legend_html))

m.save("amenity_equity_map.html")



