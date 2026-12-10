"""
Script 07 (EAS v4.0): Unduh Data Multi-Musim Sentinel-2, DEM, dan ESA WorldCover
================================================================================
Mengunduh seluruh dataset secara otomatis via HTTP Cloud-Optimized GeoTIFF (COG)
tanpa perlu login manual:
  1. Sentinel-2 L2A (2018 & 2026, multi-musim 1 tahun penuh) dari Element84 Earth Search STAC
     - Dilengkapi harmonisasi radiometrik offset (-0.1 pada Baseline >= 04.00)
     - Cloud masking SCL + dilasi 3x3 tepi awan
     - Menghitung median 6 band + persentil fenologi tahunan (NDVI_P90, NDVI_P10, LSWI_P90, LSWI_P10)
  2. Copernicus DEM 30m (AWS S3) -> Elevasi & Kemiringan Lereng (Slope)
  3. ESA WorldCover 10m 2021 (AWS S3) -> Referensi Tutupan Lahan Independen

Cara pakai:
    python scripts/07_download_data_rf.py
"""

import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
DEM_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_S09_00_E115_00_DEM/"
    "Copernicus_DSM_COG_10_S09_00_E115_00_DEM.tif"
)
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/ESA_WorldCover_10m_2021_v200_S09E114_Map.tif"
)

GDAL_ENV = {
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "3",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_TIMEOUT": "60",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "50000000",
}

BAND_ASSETS = ["blue", "green", "red", "nir", "swir16", "swir22"]
BAND_NAMES = ["B02", "B03", "B04", "B08", "B11", "B12"]
S2_COMP_NAMES = BAND_NAMES + ["NDVI_P90", "NDVI_P10", "LSWI_P90", "LSWI_P10"]


def build_master_grid():
    """Bangun grid master 10m EPSG:32750 (UTM 50S) dari batas Kabupaten Badung."""
    if not config.BOUNDARY_FILE.exists():
        raise FileNotFoundError(f"Boundary tidak ditemukan: {config.BOUNDARY_FILE}")

    gdf_wgs = gpd.read_file(config.BOUNDARY_FILE).to_crs(epsg=4326)
    bbox_wgs = [float(x) for x in gdf_wgs.total_bounds]

    gdf_utm = gdf_wgs.to_crs(epsg=32750)
    minx, miny, maxx, maxy = gdf_utm.total_bounds
    res = float(config.TARGET_RESOLUTION)

    minx = np.floor(minx / res) * res
    miny = np.floor(miny / res) * res
    maxx = np.ceil(maxx / res) * res
    maxy = np.ceil(maxy / res) * res

    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    transform = from_bounds(minx, miny, maxx, maxy, width, height)

    inside_mask = rasterize(
        [(geom, 1) for geom in gdf_utm.geometry],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    print(f"Master Grid EPSG:32750 | {width} x {height} px ({res:.0f}m)")
    print(f"Piksel inside Badung  : {np.count_nonzero(inside_mask):,} px ({np.count_nonzero(inside_mask)*0.01:.2f} Ha)")
    return {
        "crs": "EPSG:32750",
        "transform": transform,
        "width": width,
        "height": height,
        "bbox_wgs": bbox_wgs,
        "inside_mask": inside_mask,
    }


def search_stac_scenes(bbox_wgs, date_start, date_end, max_cloud=45):
    """Cari scene Sentinel-2 L2A dari Earth Search STAC API."""
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox_wgs,
        "datetime": f"{date_start}T00:00:00Z/{date_end}T23:59:59Z",
        "limit": 250,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
    }
    req = urllib.request.Request(
        STAC_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("features", [])


def select_multiseason_scenes(features, target_max=12):
    """
    Pilih scene terbaik yang tersebar merata sepanjang bulan/musim.
    Prioritaskan scene 50LKR yang bbox timurnya >= 115.24 (mencakup 100% Badung),
    bukan swath ujung barat yang hanya menyentuh sebagian kecil Badung.
    """
    by_month = defaultdict(list)
    for feat in features:
        props = feat["properties"]
        ym = props["datetime"][:7]
        tile = props.get("mgrs:grid_square", "")
        cloud = float(props.get("eo:cloud_cover", 100.0))
        bbox = feat.get("bbox", [0, 0, 0, 0])
        covers_full_badung = (tile == "KR") and (len(bbox) >= 4) and (bbox[2] >= 115.24)
        if covers_full_badung:
            priority = 0
        elif tile == "LR":
            priority = 1
        else:
            priority = 2
        by_month[ym].append((priority, cloud, feat))

    selected = []
    backup = []
    for ym in sorted(by_month.keys()):
        candidates = sorted(by_month[ym], key=lambda x: (x[0], x[1]))
        selected.append(candidates[0][2])
        for item in candidates[1:]:
            backup.append(item[2])

    backup_sorted = sorted(
        backup,
        key=lambda f: (
            0 if (f["properties"].get("mgrs:grid_square") == "KR" and f.get("bbox", [0, 0, 0, 0])[2] >= 115.24) else 1,
            float(f["properties"].get("eo:cloud_cover", 100.0)),
        ),
    )
    while len(selected) < target_max and backup_sorted:
        selected.append(backup_sorted.pop(0))

    selected.sort(key=lambda f: f["properties"]["datetime"])
    return selected, backup_sorted


def read_warped_band(href, grid, resampling, dtype, nodata=0, retries=3):
    """Baca subset raster COG langsung ke grid master Badung menggunakan WarpedVRT."""
    last_err = None
    for attempt in range(retries):
        try:
            with rasterio.open(href) as src:
                with WarpedVRT(
                    src,
                    crs=grid["crs"],
                    transform=grid["transform"],
                    width=grid["width"],
                    height=grid["height"],
                    resampling=resampling,
                    src_nodata=src.nodata if src.nodata is not None else nodata,
                    nodata=nodata,
                ) as vrt:
                    return vrt.read(1).astype(dtype)
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gagal membaca {href}: {last_err}")


def get_scale_offset(asset, year):
    """
    Ambil parameter skala reflektansi.
    Catatan terverifikasi pada COG Element84 Earth Search v1: file GeoTIFF sudah
    diharmonisasi ke skala 0..10000 (src.offsets=(0.0,)), meski header JSON
    masih mencantumkan offset -0.1 pada Baseline >= 04.00. Jadi gunakan offset=0.0.
    """
    rb = asset.get("raster:bands", [{}])
    info = rb[0] if rb else {}
    scale = float(info.get("scale", 0.0001) or 0.0001)
    return scale, 0.0


def fast_nanpercentiles(mat, percentiles):
    """
    Hitung persentil (termasuk median=50) secara vektorisasi penuh ~100x lebih cepat
    dari np.nanmedian/np.nanpercentile saat ada nilai NaN.
    mat: shape (n_scenes, n_pixels)
    """
    valid_cnt = np.sum(~np.isnan(mat), axis=0)
    sorted_mat = np.sort(mat, axis=0)  # NaN otomatis ditempatkan di indeks paling akhir
    n_rows = mat.shape[0]
    results = []
    for q in percentiles:
        pos = (q / 100.0) * np.maximum(valid_cnt - 1, 0)
        lo = np.clip(np.floor(pos).astype(np.int32), 0, n_rows - 1)
        hi = np.clip(np.ceil(pos).astype(np.int32), 0, n_rows - 1)
        frac = (pos - lo).astype(np.float32)
        v_lo = np.take_along_axis(sorted_mat, lo[None, :], axis=0)[0]
        v_hi = np.take_along_axis(sorted_mat, hi[None, :], axis=0)[0]
        res = np.where(lo == hi, v_lo, v_lo + frac * (v_hi - v_lo)).astype(np.float32)
        res[valid_cnt == 0] = np.nan
        results.append(res)
    return results


def process_sentinel_year(year, date_start, date_end, grid, output_path):
    """Unduh & komposit Sentinel-2 multi-musim untuk satu tahun dengan harmonisasi radiometrik."""
    print(f"\n{'=' * 70}")
    print(f"PROSES KOMPOSIT SENTINEL-2 L2A TAHUN {year} ({date_start} s.d. {date_end})")
    print(f"{'=' * 70}")

    if output_path.exists():
        print(f"[SKIP] File sudah ada: {output_path.name}")
        return

    features = search_stac_scenes(grid["bbox_wgs"], date_start, date_end, max_cloud=45)
    print(f"  Ditemukan {len(features)} scene (<45% awan). Memilih sampel multi-musim...")
    selected, backup = select_multiseason_scenes(features, target_max=14)
    print(f"  Terpilih {len(selected)} scene utama (+ {len(backup)} cadangan jika butuh isi celah awan)")

    inside = grid["inside_mask"]
    n_inside = int(np.count_nonzero(inside))

    band_stacks = {b: [] for b in BAND_NAMES}
    ndvi_stack = []
    lswi_stack = []
    covered_mask = np.zeros(n_inside, dtype=bool)
    kernel_dilate = np.ones((3, 3), dtype=np.uint8)

    def ingest_scene(feat, idx_label):
        props = feat["properties"]
        assets = feat["assets"]
        dt = props["datetime"][:10]
        tile = props.get("mgrs:grid_square", "?")
        cld = props.get("eo:cloud_cover", -1)

        if "scl" not in assets or any(k not in assets for k in BAND_ASSETS):
            print(f"  [{idx_label}] {dt} (50L{tile}) dilewati: aset tidak lengkap.")
            return False

        scl = read_warped_band(assets["scl"]["href"], grid, Resampling.nearest, np.uint8, nodata=0)
        scl_in = scl[inside]

        # Cek dulu apakah ada piksel valid di dalam Badung
        cloud_or_shadow = np.isin(scl, [3, 8, 9, 10])
        cloud_dilated = cv2.dilate(cloud_or_shadow.astype(np.uint8), kernel_dilate, iterations=1).astype(bool)
        bad_scl = np.isin(scl, [0, 1, 11]) | cloud_dilated
        valid_scl_in = ~bad_scl[inside]

        if np.count_nonzero(valid_scl_in) < 0.05 * n_inside:
            print(f"  [{idx_label}] {dt} (50L{tile}, cloud={cld:.1f}%) dilewati: valid <5% di Badung.")
            return False

        scene_bands = {}
        valid_all = valid_scl_in.copy()

        def fetch_one_band(item):
            b_asset, b_name = item
            asset = assets[b_asset]
            scale, offset = get_scale_offset(asset, year)
            raw = read_warped_band(asset["href"], grid, Resampling.bilinear, np.int32, nodata=0)
            raw_in = raw[inside]
            refl = raw_in.astype(np.float32) * scale + offset
            b_valid = (raw_in > 0) & (refl > 0.0) & (refl <= 1.5)
            return b_name, refl, b_valid

        with ThreadPoolExecutor(max_workers=6) as pool:
            for b_name, refl, b_valid in pool.map(fetch_one_band, zip(BAND_ASSETS, BAND_NAMES)):
                valid_all &= b_valid
                scene_bands[b_name] = refl

        valid_count = int(np.count_nonzero(valid_all))
        if valid_count == 0:
            print(f"  [{idx_label}] {dt} (50L{tile}) dilewati: 0 piksel valid.")
            return False

        for b_name in BAND_NAMES:
            arr = np.where(valid_all, scene_bands[b_name], np.nan).astype(np.float16)
            band_stacks[b_name].append(arr)

        nir = scene_bands["B08"]
        red = scene_bands["B04"]
        swir1 = scene_bands["B11"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (nir - red) / (nir + red)
            lswi = (nir - swir1) / (nir + swir1)
        ndvi = np.where(valid_all & np.isfinite(ndvi), ndvi, np.nan).astype(np.float16)
        lswi = np.where(valid_all & np.isfinite(lswi), lswi, np.nan).astype(np.float16)
        ndvi_stack.append(ndvi)
        lswi_stack.append(lswi)

        covered_mask[valid_all] = True
        cov_pct = 100.0 * np.count_nonzero(covered_mask) / n_inside
        print(f"  [{idx_label}] {dt} | 50L{tile} | cloud={cld:4.1f}% | valid_scene={100*valid_count/n_inside:5.1f}% | total_cov={cov_pct:5.1f}%")
        return True

    used = 0
    for i, feat in enumerate(selected, 1):
        if ingest_scene(feat, f"{i:02d}/{len(selected):02d}"):
            used += 1

    # Jika cakupan Badung < 98.5%, tambahkan scene cadangan
    cov_pct = 100.0 * np.count_nonzero(covered_mask) / n_inside
    b_idx = 0
    while cov_pct < 98.5 and b_idx < len(backup) and used < 22:
        b_idx += 1
        if ingest_scene(backup[b_idx - 1], f"+B{b_idx:02d}"):
            used += 1
            cov_pct = 100.0 * np.count_nonzero(covered_mask) / n_inside

    if used == 0:
        raise RuntimeError(f"Tidak ada scene valid yang berhasil diunduh untuk tahun {year}.")

    print(f"\n  Menghitung komposit median & persentil fenologi dari {used} scene...")
    H, W = grid["height"], grid["width"]
    out_stack = np.full((len(S2_COMP_NAMES), H, W), np.nan, dtype=np.float32)

    for bi, b_name in enumerate(BAND_NAMES):
        mat = np.vstack([a.astype(np.float32) for a in band_stacks[b_name]])
        [med] = fast_nanpercentiles(mat, [50])
        out_stack[bi][inside] = med

    ndvi_mat = np.vstack([a.astype(np.float32) for a in ndvi_stack])
    lswi_mat = np.vstack([a.astype(np.float32) for a in lswi_stack])

    ndvi_p90, ndvi_p10 = fast_nanpercentiles(ndvi_mat, [90, 10])
    lswi_p90, lswi_p10 = fast_nanpercentiles(lswi_mat, [90, 10])
    out_stack[6][inside] = ndvi_p90
    out_stack[7][inside] = ndvi_p10
    out_stack[8][inside] = lswi_p90
    out_stack[9][inside] = lswi_p10

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": len(S2_COMP_NAMES),
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": np.nan,
        "compress": "lzw",
        "tiled": True,
    }
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(out_stack)
        dst.descriptions = tuple(S2_COMP_NAMES)

    valid_final = ~np.isnan(out_stack[0][inside])
    print(f"  [OK] Tersimpan: {output_path.name} | Piksel valid: {100*np.count_nonzero(valid_final)/n_inside:.2f}%")
    print(f"       Mean B04={np.nanmean(out_stack[2][inside]):.4f}, B08={np.nanmean(out_stack[3][inside]):.4f}, "
          f"NDVI_P90={np.nanmean(out_stack[6][inside]):.4f}, NDVI_P10={np.nanmean(out_stack[7][inside]):.4f}")


def download_dem_and_slope(grid, output_path):
    """Unduh Copernicus DEM 30m dan hitung kemiringan lereng (Slope dalam derajat)."""
    print(f"\n{'=' * 70}")
    print("PROSES COPERNICUS DEM 30m -> ELEVASI & SLOPE")
    print(f"{'=' * 70}")

    if output_path.exists():
        print(f"[SKIP] File sudah ada: {output_path.name}")
        return

    dem = read_warped_band(DEM_URL, grid, Resampling.bilinear, np.float32, nodata=-9999.0)
    dem[dem < -50.0] = np.nan
    # Hitung slope (derajat) dengan resolusi 10m
    dy, dx = np.gradient(dem, 10.0, 10.0)
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy))).astype(np.float32)

    inside = grid["inside_mask"]
    dem[~inside] = np.nan
    slope_deg[~inside] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": 2,
        "dtype": "float32",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": np.nan,
        "compress": "lzw",
        "tiled": True,
    }
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(dem, 1)
        dst.write(slope_deg, 2)
        dst.descriptions = ("ELEVATION", "SLOPE")

    print(f"  [OK] Tersimpan: {output_path.name}")
    print(f"       Elevasi mean={np.nanmean(dem[inside]):.1f}m (max={np.nanmax(dem[inside]):.1f}m), "
          f"Slope mean={np.nanmean(slope_deg[inside]):.2f}°")


def download_worldcover(grid, output_path):
    """Unduh ESA WorldCover 10m 2021 sebagai peta referensi independen."""
    print(f"\n{'=' * 70}")
    print("PROSES ESA WORLDCOVER 10m (2021)")
    print(f"{'=' * 70}")

    if output_path.exists():
        print(f"[SKIP] File sudah ada: {output_path.name}")
        return

    wc = read_warped_band(WORLDCOVER_URL, grid, Resampling.nearest, np.uint8, nodata=0)
    inside = grid["inside_mask"]
    wc[~inside] = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": 1,
        "dtype": "uint8",
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": 0,
        "compress": "lzw",
        "tiled": True,
    }
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(wc, 1)
        dst.descriptions = ("ESA_WC_2021",)

    vals, cnts = np.unique(wc[inside], return_counts=True)
    print(f"  [OK] Tersimpan: {output_path.name}")
    for v, c in zip(vals, cnts):
        print(f"       Kelas WC {v:3d}: {c:,} px ({c*0.01:.1f} Ha)")


def main():
    print("=" * 70)
    print("Script 07 (EAS v4.0): Download Data Multi-Musim & Referensi Spasial")
    print("=" * 70)

    config.RF_DATA_DIR.mkdir(parents=True, exist_ok=True)
    grid = build_master_grid()

    with rasterio.Env(**GDAL_ENV):
        process_sentinel_year(2018, "2018-01-01", "2018-12-31", grid, config.RF_S2_2018)
        process_sentinel_year(2026, "2026-01-01", "2026-12-03", grid, config.RF_S2_2026)
        download_dem_and_slope(grid, config.RF_DEM_SLOPE)
        download_worldcover(grid, config.RF_WORLDCOVER)

    print("\n[SELESAI] Script 07 selesai! Lanjut ke scripts/08_extract_features_rf.py.")


if __name__ == "__main__":
    main()
