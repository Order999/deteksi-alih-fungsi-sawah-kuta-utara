"""
Script 12 (Scope Kecamatan Kuta Utara): Bangkitkan Sampel Latih Khusus Kuta Utara
================================================================================
Mengekstrak batas Kecamatan Kuta Utara lalu membangkitkan dataset sampel ~280 titik
per tahun (2018 & 2026) yang tersebar merata di seluruh Kuta Utara untuk 5 kelas:
  1: Sawah (target 80)
  2: Hutan / Kebun (target 50)
  3: Lahan Terbangun / Vila (target 80)
  4: Tanah Terbuka / Konstruksi (target 35)
  5: Semak / Rumput / Lahan Kering (target 35)

Menyertakan kolom `status_validasi` ("Belum"), `sumber` ("Otomatis"), dan `catatan` ("")
untuk divalidasi/dikoreksi langsung melalui `app_validasi_sampel_kuta_utara.py`.

Cara pakai:
    python scripts/12_generate_samples_kuta_utara.py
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

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import Point


TARGET_COUNTS = {
    1: 80,  # Sawah
    2: 50,  # Hutan / Kebun
    3: 80,  # Lahan Terbangun / Vila
    4: 35,  # Tanah Terbuka / Konstruksi
    5: 35,  # Semak / Rumput / Lahan Kering
}


def extract_kuta_utara_boundary():
    """Ekstrak batas Kecamatan Kuta Utara ke data/boundary/kuta_utara_boundary.geojson."""
    if not config.KECAMATAN_FILE.exists():
        raise FileNotFoundError(f"File kecamatan tidak ditemukan: {config.KECAMATAN_FILE}")
    gdf_kec = gpd.read_file(config.KECAMATAN_FILE)
    ku = gdf_kec[gdf_kec["kecamatan"] == "Kuta Utara"].copy().to_crs(epsg=4326)
    if ku.empty:
        raise ValueError("Kecamatan 'Kuta Utara' tidak ditemukan di badung_kecamatan.geojson")
    config.KUTA_UTARA_BOUNDARY.parent.mkdir(parents=True, exist_ok=True)
    ku.to_file(config.KUTA_UTARA_BOUNDARY, driver="GeoJSON")
    area_ha = float(ku.to_crs(epsg=32750).area.sum() / 10000.0)
    print(f"[OK] Batas Kuta Utara disimpan: {config.KUTA_UTARA_BOUNDARY.name} ({area_ha:.2f} Ha)")
    return ku


def pick_spaced_samples(rows, cols, target_n, rng, min_dist_schedule=(10, 5, 3, 1)):
    """
    Pilih hingga target_n piksel yang tersebar merata (tidak menumpuk di satu petak)
    dengan melonggarkan jarak minimum secara bertahap bila kandidat sedikit.
    """
    n_cand = len(rows)
    if n_cand == 0:
        return np.array([], dtype=int)
    if n_cand <= target_n:
        return np.arange(n_cand, dtype=int)

    order = rng.permutation(n_cand)
    chosen = []
    chosen_set = set()

    for min_d in min_dist_schedule:
        min_d_sq = min_d * min_d
        for idx in order:
            if idx in chosen_set:
                continue
            r, c = int(rows[idx]), int(cols[idx])
            if min_d <= 1:
                chosen.append(idx)
                chosen_set.add(idx)
            else:
                ok = True
                for prev in chosen:
                    dr = r - int(rows[prev])
                    dc = c - int(cols[prev])
                    if (dr * dr + dc * dc) < min_d_sq:
                        ok = False
                        break
                if ok:
                    chosen.append(idx)
                    chosen_set.add(idx)
            if len(chosen) >= target_n:
                return np.array(chosen, dtype=int)

    return np.array(chosen, dtype=int)


def generate_kuta_utara_samples(features_path, wc_path, ku_gdf_wgs, out_geojson, year, seed=101):
    """Bangkitkan ~300 titik sampel awal khusus di dalam Kecamatan Kuta Utara."""
    print(f"\n{'=' * 70}")
    print(f"PEMBANGKITAN SAMPEL KHUSUS KECAMATAN KUTA UTARA - TAHUN {year}")
    print(f"{'=' * 70}")

    rng = np.random.default_rng(seed + int(year))

    with rasterio.open(features_path) as fsrc:
        feats = fsrc.read()
        transform = fsrc.transform
        crs = fsrc.crs
        H, W = fsrc.height, fsrc.width
        descs = list(fsrc.descriptions) if fsrc.descriptions else config.RF_FEATURE_NAMES

    with rasterio.open(wc_path) as wsrc:
        wc = wsrc.read(1)

    ku_utm = ku_gdf_wgs.to_crs(crs)
    in_ku = rasterize(
        [(geom, 1) for geom in ku_utm.geometry],
        out_shape=(H, W),
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    idx_map = {name: i for i, name in enumerate(descs)}
    valid = in_ku & (~np.isnan(feats).any(axis=0))

    ndvi = feats[idx_map["NDVI"]]
    ndbi = feats[idx_map["NDBI"]]
    mndwi = feats[idx_map["MNDWI"]]
    bsi = feats[idx_map["BSI"]]
    ndvi_p90 = feats[idx_map["NDVI_P90"]]
    ndvi_p10 = feats[idx_map["NDVI_P10"]]
    lswi_p90 = feats[idx_map["LSWI_P90"]]

    kernel3 = np.ones((3, 3), dtype=np.uint8)
    wc_sawah_core = cv2.erode((wc == 40).astype(np.uint8), kernel3, iterations=1).astype(bool)
    wc_tree_core = cv2.erode((wc == 10).astype(np.uint8), kernel3, iterations=1).astype(bool)
    wc_built_core = cv2.erode((wc == 50).astype(np.uint8), kernel3, iterations=1).astype(bool)

    masks = {
        1: valid & wc_sawah_core & (ndvi_p90 > 0.45) & (lswi_p90 > 0.14) & (ndbi < 0.02),
        2: valid & wc_tree_core & (ndvi_p10 > 0.42) & (ndvi_p90 > 0.60) & (ndbi < -0.05),
        3: valid & wc_built_core & (ndbi > -0.05) & (ndvi_p90 < 0.55) & (mndwi < 0.0),
        4: valid & ((wc == 60) | ((bsi > 0.12) & (ndvi_p90 < 0.32) & (ndbi > 0.0) & (mndwi < -0.10) & (wc != 50) & (wc != 10))) & (wc != 80),
        5: valid & (wc == 30) & (ndvi_p90 > 0.25) & (ndbi < 0.05),
    }

    records = []
    sample_id = 1

    for cid in sorted(config.KU_LULC_CLASSES.keys()):
        cname = config.KU_LULC_CLASSES[cid]
        cand_rows, cand_cols = np.where(masks[cid])
        n_cand = len(cand_rows)
        target_n = TARGET_COUNTS[cid]

        picked_idx = pick_spaced_samples(cand_rows, cand_cols, target_n, rng)
        sel_rows = cand_rows[picked_idx]
        sel_cols = cand_cols[picked_idx]
        sel_blocks = (sel_rows // 50) * 10000 + (sel_cols // 50)

        xs, ys = rasterio.transform.xy(transform, sel_rows, sel_cols)
        for r, c, b, x, y in zip(sel_rows, sel_cols, sel_blocks, xs, ys):
            records.append({
                "sample_id": sample_id,
                "class_id": int(cid),
                "class_name": cname,
                "block_id": int(b),
                "row": int(r),
                "col": int(c),
                "status_validasi": "Belum",
                "sumber": "Otomatis",
                "catatan": "",
                "geometry": Point(float(x), float(y)),
            })
            sample_id += 1

        print(f"  Kelas {cid} ({cname:29s}): kandidat={n_cand:6,d} px -> terpilih={len(sel_rows):3d} titik "
              f"({len(np.unique(sel_blocks)):2d} blok 500m)")

    gdf = gpd.GeoDataFrame(records, crs=crs).to_crs(epsg=4326)
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_geojson, driver="GeoJSON")
    print(f"  [OK] Tersimpan: {out_geojson.name} (total {len(gdf)} titik sampel)")


def main():
    print("=" * 70)
    print("Script 12: Pembuatan Sampel Training Khusus Kecamatan Kuta Utara")
    print("=" * 70)

    ku_gdf = extract_kuta_utara_boundary()
    generate_kuta_utara_samples(config.RF_FEATURES_2018, config.RF_WORLDCOVER, ku_gdf, config.KU_SAMPLES_2018, 2018)
    generate_kuta_utara_samples(config.RF_FEATURES_2026, config.RF_WORLDCOVER, ku_gdf, config.KU_SAMPLES_2026, 2026)

    print("\n[SELESAI] Script 12 selesai! Silakan validasi sampel melalui:")
    print("          .\\venv\\Scripts\\streamlit.exe run app_validasi_sampel_kuta_utara.py")


if __name__ == "__main__":
    main()
