"""
Script 08 (EAS v4.0): Ekstraksi 20 Fitur PCD, Tekstur, Fenologi & Topografi
===========================================================================
Menghitung 20 fitur non-redundan untuk input Random Forest:
  - 6 Band Spektral: B02, B03, B04, B08, B11, B12
  - 5 Indeks Spektral PCD: NDVI, NDBI, MNDWI, BSI, EVI
  - 2 Tekstur Lokal 5x5 (SEBELUM smoothing): TEX_NIR_STD5, TEX_NDVI_STD5
  - 5 Fenologi Tahunan: NDVI_P90, NDVI_P10, NDVI_RANGE, LSWI_P90, LSWI_RANGE
  - 2 Topografi (DEM): ELEVATION, SLOPE

Cara pakai:
    python scripts/08_extract_features_rf.py
"""

import sys
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import numpy as np
import rasterio
from scipy.ndimage import uniform_filter


def normalized_diff(a, b):
    """Hitung (a - b) / (a + b) dengan penanganan pembagian nol."""
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (a - b) / (a + b)
    res[~np.isfinite(res)] = np.nan
    return res.astype(np.float32)


def compute_local_std(array_2d, window_size=5):
    """
    Hitung Local Standard Deviation (sigma) pada jendela WxW (SEBELUM smoothing).
    """
    valid_mask = np.isfinite(array_2d)
    filled = np.where(valid_mask, array_2d, 0.0).astype(np.float32)

    mean = uniform_filter(filled, size=window_size, mode="reflect")
    mean_sq = uniform_filter(filled ** 2, size=window_size, mode="reflect")
    weight = uniform_filter(valid_mask.astype(np.float32), size=window_size, mode="reflect")
    weight = np.where(weight > 0, weight, np.nan)

    mean = mean / weight
    mean_sq = mean_sq / weight
    var = np.maximum(mean_sq - mean ** 2, 0.0)
    local_std = np.sqrt(var).astype(np.float32)
    local_std[~valid_mask] = np.nan
    return local_std


def extract_year_features(s2_path, dem_path, out_path, year):
    """Susun 20 fitur PCD + fenologi + topografi menjadi satu GeoTIFF multi-band."""
    print(f"\n{'=' * 70}")
    print(f"EKSTRAKSI 20 FITUR PCD UNTUK TAHUN {year}")
    print(f"{'=' * 70}")

    with rasterio.open(s2_path) as src:
        s2 = src.read().astype(np.float32)
        meta = src.meta.copy()

    with rasterio.open(dem_path) as dsrc:
        elev = dsrc.read(1).astype(np.float32)
        slope = dsrc.read(2).astype(np.float32)

    b02, b03, b04, b08, b11, b12 = s2[0], s2[1], s2[2], s2[3], s2[4], s2[5]
    ndvi_p90, ndvi_p10, lswi_p90, lswi_p10 = s2[6], s2[7], s2[8], s2[9]

    ndvi = normalized_diff(b08, b04)
    ndbi = normalized_diff(b11, b08)
    mndwi = normalized_diff(b03, b11)
    bsi = normalized_diff(b11 + b04, b08 + b02)

    with np.errstate(divide="ignore", invalid="ignore"):
        evi = 2.5 * (b08 - b04) / (b08 + 6.0 * b04 - 7.5 * b02 + 1.0)
    evi[~np.isfinite(evi)] = np.nan
    evi = np.clip(evi, -1.0, 2.0).astype(np.float32)
    evi[np.isnan(ndvi)] = np.nan

    print("  Menghitung tekstur lokal 5x5 (sebelum smoothing)...")
    tex_nir = compute_local_std(b08, window_size=5)
    tex_ndvi = compute_local_std(ndvi, window_size=5)

    ndvi_range = (ndvi_p90 - ndvi_p10).astype(np.float32)
    lswi_range = (lswi_p90 - lswi_p10).astype(np.float32)

    stack = np.stack([
        b02, b03, b04, b08, b11, b12,
        ndvi, ndbi, mndwi, bsi, evi,
        tex_nir, tex_ndvi,
        ndvi_p90, ndvi_p10, ndvi_range,
        lswi_p90, lswi_range,
        elev, slope,
    ], axis=0).astype(np.float32)

    # Pastikan tidak ada Inf dan samakan valid mask di semua 20 band
    stack[~np.isfinite(stack)] = np.nan
    valid_all = ~np.isnan(stack).any(axis=0)
    stack[:, ~valid_all] = np.nan

    for i, name in enumerate(config.RF_FEATURE_NAMES):
        vals = stack[i][valid_all]
        print(f"  [{i+1:02d}] {name:14s}: mean={np.mean(vals):+8.4f}  std={np.std(vals):7.4f}  "
              f"range=[{np.min(vals):+8.3f}, {np.max(vals):+8.3f}]")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_meta = meta.copy()
    out_meta.update({
        "count": len(config.RF_FEATURE_NAMES),
        "dtype": "float32",
        "nodata": np.nan,
        "compress": "lzw",
        "tiled": True,
    })

    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(stack)
        dst.descriptions = tuple(config.RF_FEATURE_NAMES)

    print(f"  [OK] Tersimpan: {out_path.name} ({stack.shape[0]} bands, {np.count_nonzero(valid_all):,} px valid)")


def main():
    print("=" * 70)
    print("Script 08 (EAS v4.0): Ekstraksi Fitur PCD untuk Random Forest")
    print("=" * 70)

    extract_year_features(config.RF_S2_2018, config.RF_DEM_SLOPE, config.RF_FEATURES_2018, 2018)
    extract_year_features(config.RF_S2_2026, config.RF_DEM_SLOPE, config.RF_FEATURES_2026, 2026)

    print("\n[SELESAI] Script 08 selesai! Lanjut ke scripts/09_generate_samples_rf.py.")


if __name__ == "__main__":
    main()
