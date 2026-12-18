r"""
Script 14: Generator 190 Titik Validasi Transisi Independen (Olofsson et al., 2014)
====================================================================================
1. Memperbarui raster & poligon konversi Kuta Utara menggunakan Opening 2x2 bebas
   pergeseran jangkar (anchor=(0,0) erode + anchor=(1,1) dilate) + CCA >= 5 px.
2. Membentuk partisi 8 strata transisi yang saling lepas & menyeluruh (100% piksel valid).
3. Menghapus piksel training 2018 & 2026 (+ buffer 1 px) agar sampel uji benar-benar independen.
4. Membagikan 190 titik Stratified Random Sampling beserta bobot strata (W_h) dan atribut
   metadata citra referensi (untuk uji sensitivitas bukti sezaman vs 2017/2020 & evaluasi
   perbandingan langsung Metode Berbasis Aturan Spektral vs Random Forest).

Cara pakai:
    python scripts/14_generate_transition_validation_samples.py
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
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from shapely.geometry import Point, shape


def zero_shift_opening_cca(binary_mask, min_pixels=5):
    """Opening Rectangular 2x2 tanpa pergeseran 1 piksel + CCA 8-arah >= min_pixels."""
    kernel = np.ones((2, 2), dtype=np.uint8)
    eroded = cv2.erode(
        binary_mask.astype(np.uint8),
        kernel,
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    opened = cv2.dilate(
        eroded,
        kernel,
        anchor=(1, 1),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= min_pixels
    keep[0] = False
    return keep[labels]


def vectorize_conversion(multiclass, meta, out_geojson):
    """Vektorisasi poligon konversi zero-shift ke GeoJSON WGS84."""
    mask_pos = multiclass > 0
    geoms = []
    for geom_dict, val in shapes(multiclass, mask=mask_pos, transform=meta["transform"]):
        poly = shape(geom_dict)
        if not poly.is_valid:
            poly = poly.buffer(0)
        area_m2 = float(poly.area)
        area_ha = area_m2 / 10000.0
        code = int(val)
        cname = "Sawah -> Lahan Terbangun" if code == 1 else "Sawah -> Lahan Terbuka & Semak"
        geoms.append({
            "class_code": code,
            "class_name": cname,
            "area_m2": round(area_m2, 2),
            "area_ha": round(area_ha, 4),
            "geometry": poly,
        })

    gdf_utm = gpd.GeoDataFrame(geoms, crs=meta["crs"]).sort_values("area_ha", ascending=False).reset_index(drop=True)
    gdf_utm["cluster_id"] = np.arange(1, len(gdf_utm) + 1)
    cent_wgs = gpd.GeoSeries(gdf_utm.geometry.centroid, crs=meta["crs"]).to_crs(epsg=4326)
    gdf_wgs = gdf_utm.to_crs(epsg=4326)
    gdf_wgs["centroid_lat"] = cent_wgs.y.round(6).values
    gdf_wgs["centroid_lon"] = cent_wgs.x.round(6).values
    cols = ["cluster_id", "class_code", "class_name", "area_m2", "area_ha", "centroid_lat", "centroid_lon", "geometry"]
    gdf_wgs = gdf_wgs[cols]
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_wgs.to_file(out_geojson, driver="GeoJSON")
    return gdf_wgs


def main():
    print("=" * 72)
    print("Script 14: Bangkitkan 190 Titik Validasi Transisi Independen (Olofsson)")
    print("=" * 72)

    with rasterio.open(config.KU_LULC_2018) as s18, rasterio.open(config.KU_LULC_2026) as s26:
        l18 = s18.read(1)
        l26 = s26.read(1)
        meta = s18.meta.copy()

    common_valid = (l18 > 0) & (l26 > 0)
    H, W = l18.shape
    pixel_area_ha = (abs(meta["transform"][0]) * abs(meta["transform"][4])) / 10000.0

    # 1. Perbarui ku_conversion_multiclass.tif & GeoJSON dengan zero-shift opening
    raw_built = common_valid & (l18 == 1) & (l26 == 3)
    raw_open = common_valid & (l18 == 1) & (l26 == 4)

    built_morphed = zero_shift_opening_cca(raw_built, min_pixels=5)
    open_morphed = zero_shift_opening_cca(raw_open, min_pixels=5) & (~built_morphed)

    assert int(np.count_nonzero(built_morphed & (~raw_built))) == 0, "Ada piksel built_morphed di luar raw_built!"
    assert int(np.count_nonzero(open_morphed & (~raw_open))) == 0, "Ada piksel open_morphed di luar raw_open!"

    multiclass = np.zeros((H, W), dtype=np.uint8)
    multiclass[built_morphed] = 1
    multiclass[open_morphed] = 2

    out_meta = meta.copy()
    out_meta.update({"count": 1, "dtype": "uint8", "nodata": 0, "compress": "lzw"})
    with rasterio.open(config.KU_CONVERSION_MULTICLASS, "w", **out_meta) as dst:
        dst.write(multiclass, 1)
    gdf_poly = vectorize_conversion(multiclass, meta, config.KU_CONVERSION_POLYGONS)
    print(
        f"  [OK] Zero-shift conversion diperbarui: Terbangun={int(built_morphed.sum())*pixel_area_ha:.2f} Ha, "
        f"Terbuka={int(open_morphed.sum())*pixel_area_ha:.2f} Ha ({len(gdf_poly)} klaster, 0 shift)"
    )

    # 2. Rasterisasi prediksi metode berbasis aturan spektral (Rule-Based) di grid Kuta Utara
    rb_mask = np.zeros((H, W), dtype=bool)
    if config.CONVERSION_POLYGONS.exists():
        ku_utm = gpd.read_file(config.KUTA_UTARA_BOUNDARY).to_crs(meta["crs"])
        rb_gdf = gpd.clip(gpd.read_file(config.CONVERSION_POLYGONS).to_crs(meta["crs"]), ku_utm)
        if not rb_gdf.empty:
            rb_ras = rasterize(
                [(geom, 1) for geom in rb_gdf.geometry if not geom.is_empty],
                out_shape=(H, W),
                transform=meta["transform"],
                fill=0,
                all_touched=False,
                dtype="uint8",
            )
            rb_mask = (rb_ras == 1) & common_valid

    # 3. Bangun 8 strata transisi saling lepas & menyeluruh (100% piksel valid)
    s1 = common_valid & (l18 == 1) & (l26 == 1)
    s2 = built_morphed
    s3 = open_morphed
    s4 = common_valid & (l18 == 1) & np.isin(l26, [3, 4]) & (~(built_morphed | open_morphed))
    s5 = common_valid & (l18 == 1) & (l26 == 2)
    s6 = common_valid & (l18 == 3) & (l26 == 1)
    s7 = common_valid & (l18 == 4) & (l26 == 3)
    s8 = common_valid & (~(s1 | s2 | s3 | s4 | s5 | s6 | s7))

    strata_defs = [
        (1, "Sawah Bertahan (1->1)", s1, 25),
        (2, "Sawah -> Terbangun [Morphed]", s2, 35),
        (3, "Sawah -> Terbuka & Semak [Morphed]", s3, 35),
        (4, "Konversi Sawah Tersisih Morfologi/CCA", s4, 30),
        (5, "Sawah -> Hutan / Kebun (1->2)", s5, 10),
        (6, "Lahan Terbangun -> Sawah (3->1)", s6, 10),
        (7, "Lahan Terbuka & Semak -> Terbangun (4->3)", s7, 15),
        (8, "Non-Sawah Tetap / Transisi Lainnya", s8, 30),
    ]

    tot_valid = int(np.count_nonzero(common_valid))
    assert sum(int(np.count_nonzero(m)) for _, _, m, _ in strata_defs) == tot_valid, "Partisi strata tidak lengkap!"

    # 4. Buat exclusion mask dari seluruh titik training 2018 & 2026 (+ buffer 1 px / 3x3)
    excl_mask = np.zeros((H, W), dtype=bool)
    for spath in [config.KU_SAMPLES_2018, config.KU_SAMPLES_2026]:
        gs = gpd.read_file(spath).to_crs(meta["crs"])
        xs = gs.geometry.x.to_numpy()
        ys = gs.geometry.y.to_numpy()
        rows_tr, cols_tr = rasterio.transform.rowcol(meta["transform"], xs, ys)
        for r, c in zip(rows_tr, cols_tr):
            if 0 <= r < H and 0 <= c < W:
                r0, r1 = max(0, r - 1), min(H, r + 2)
                c0, c1 = max(0, c - 1), min(W, c + 2)
                excl_mask[r0:r1, c0:c1] = True

    rng = np.random.default_rng(42)
    records = []
    strata_rows = []

    print("\n  --- Alokasi Stratified Random Sampling (8 Strata) ---")
    for sid, sname, smask, n_alloc in strata_defs:
        n_px = int(np.count_nonzero(smask))
        area_ha = n_px * pixel_area_ha
        weight = n_px / tot_valid

        eligible = smask & (~excl_mask)
        rr, cc = np.where(eligible)
        assert len(rr) >= n_alloc, f"Stratum {sid} ({sname}) hanya punya {len(rr)} piksel bebas training (< {n_alloc})"

        pick = rng.choice(len(rr), size=n_alloc, replace=False)
        sel_r, sel_c = rr[pick], cc[pick]
        xs, ys = rasterio.transform.xy(meta["transform"], sel_r, sel_c)

        for r, c, x, y in zip(sel_r, sel_c, xs, ys):
            records.append({
                "val_id": 0,
                "row": int(r),
                "col": int(c),
                "stratum_id": int(sid),
                "stratum_name": sname,
                "stratum_px": int(n_px),
                "stratum_area_ha": round(area_ha, 2),
                "stratum_weight": round(weight, 6),
                "map_class_2018": int(l18[r, c]),
                "map_class_2026": int(l26[r, c]),
                "map_mc": int(multiclass[r, c]),
                "pred_rulebased": int(rb_mask[r, c]),
                "ref_class_2018": 0,
                "ref_class_2026": 0,
                "ref_transition": "",
                "status_validasi": "Belum",
                "alasan_tolak": "",
                "sumber_ref_2018": "",
                "tanggal_ref_2018": "",
                "sumber_ref_2026": "",
                "tanggal_ref_2026": "",
                "keyakinan": "Tinggi",
                "catatan": "",
                "geometry": Point(float(x), float(y)),
            })

        strata_rows.append({
            "stratum_id": sid,
            "stratum_name": sname,
            "N_h_px": n_px,
            "area_ha": round(area_ha, 2),
            "W_h": round(weight, 6),
            "n_h_sample": n_alloc,
            "eligible_non_train_px": int(len(rr)),
        })
        print(f"    S{sid}: {sname:44s} | {area_ha:7.2f} Ha (W={weight:.4f}) -> n={n_alloc}")

    # Acak urutan titik agar blind saat inspeksi
    perm = rng.permutation(len(records))
    shuffled = [records[i] for i in perm]
    for idx_v, rec in enumerate(shuffled, 1):
        rec["val_id"] = idx_v

    gdf_out = gpd.GeoDataFrame(shuffled, crs=meta["crs"]).to_crs(epsg=4326)
    config.KU_TRANSITION_VAL_SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    gdf_out.to_file(config.KU_TRANSITION_VAL_SAMPLES, driver="GeoJSON")

    df_strata = pd.DataFrame(strata_rows)
    df_strata.to_csv(config.KU_TRANSITION_STRATA_CSV, index=False)

    print(f"\n  [OK] {len(gdf_out)} titik validasi transisi disimpan ke: {config.KU_TRANSITION_VAL_SAMPLES.relative_to(config.PROJECT_ROOT)}")
    print(f"  [OK] Tabel bobot strata disimpan ke: {config.KU_TRANSITION_STRATA_CSV.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
