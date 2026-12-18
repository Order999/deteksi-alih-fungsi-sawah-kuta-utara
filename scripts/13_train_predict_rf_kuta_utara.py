r"""
Script 13: Training Ulang Random Forest & Eksperimen Ilmiah — Kecamatan Kuta Utara (4 Kelas)
===========================================================================================
Pipeline offline khusus Kecamatan Kuta Utara menggunakan sampel tervalidasi
4 kelas (1: Sawah, 2: Hutan / Kebun, 3: Lahan Terbangun, 4: Lahan Terbuka & Semak):
  1. Ekstrak tabel fitur 20-band untuk titik sampel berstatus Valid (2018 & 2026)
  2. Tuning terkontrol + evaluasi 5-Fold StratifiedGroupKFold (berbasis block_id)
  3. Eksperimen A: Ablation Study 4 skenario fitur PCD (S1..S4)
  4. Eksperimen B: Perbandingan 4 model ML (RF, Extra Trees, SVM-RBF, CART)
  5. Prediksi raster terpotong batas Kec. Kuta Utara (2018 & 2026)
  6. Matriks Transisi 4x4, Pasca-Pemrosesan Morfologi PCD (Rect 2x2 + CCA >= 5 px),
     vektorisasi poligon GeoJSON, serta perbandingan dengan PCD Rule-Based (Pra-ETS)
  7. Ekspor 8 CSV statistik & 5 gambar publikasi 300 DPI di output/maps/

Cara pakai:
    python scripts/13_train_predict_rf_kuta_utara.py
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
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
from shapely.geometry import shape
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


CLASS_IDS = sorted(config.KU_LULC_CLASSES.keys())
CLASS_NAMES = [config.KU_LULC_CLASSES[c] for c in CLASS_IDS]
SHORT_LABELS = ["Sawah", "Hutan/\nKebun", "Lahan\nTerbangun", "Terbuka &\nSemak"]

FEATURE_GROUPS = [
    ("S1: Spektral Dasar (6)", ["B02", "B03", "B04", "B08", "B11", "B12"]),
    (
        "S2: + Indeks Spektral (11)",
        ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "NDBI", "MNDWI", "BSI", "EVI"],
    ),
    (
        "S3: + Tekstur Lokal 5x5 (13)",
        [
            "B02", "B03", "B04", "B08", "B11", "B12",
            "NDVI", "NDBI", "MNDWI", "BSI", "EVI",
            "TEX_NIR_STD5", "TEX_NDVI_STD5",
        ],
    ),
    ("S4: Lengkap + Fenologi & Topografi (20)", list(config.RF_FEATURE_NAMES)),
]

FEAT_CATEGORY_MAP = {
    "B02": ("Spektral Dasar", "#4e79a7"),
    "B03": ("Spektral Dasar", "#4e79a7"),
    "B04": ("Spektral Dasar", "#4e79a7"),
    "B08": ("Spektral Dasar", "#4e79a7"),
    "B11": ("Spektral Dasar", "#4e79a7"),
    "B12": ("Spektral Dasar", "#4e79a7"),
    "NDVI": ("Indeks Spektral", "#59a14f"),
    "NDBI": ("Indeks Spektral", "#59a14f"),
    "MNDWI": ("Indeks Spektral", "#59a14f"),
    "BSI": ("Indeks Spektral", "#59a14f"),
    "EVI": ("Indeks Spektral", "#59a14f"),
    "TEX_NIR_STD5": ("Tekstur Lokal 5x5", "#f28e2b"),
    "TEX_NDVI_STD5": ("Tekstur Lokal 5x5", "#f28e2b"),
    "NDVI_P90": ("Fenologi Multitemporal", "#e15759"),
    "NDVI_P10": ("Fenologi Multitemporal", "#e15759"),
    "NDVI_RANGE": ("Fenologi Multitemporal", "#e15759"),
    "LSWI_P90": ("Fenologi Multitemporal", "#e15759"),
    "LSWI_RANGE": ("Fenologi Multitemporal", "#e15759"),
    "ELEVATION": ("Topografi (DEM)", "#b07aa1"),
    "SLOPE": ("Topografi (DEM)", "#b07aa1"),
}


def load_ku_training_table(features_path, samples_geojson):
    """Baca sampel Valid Kuta Utara & ekstrak array fitur 20-band di posisi (row, col)."""
    gdf = gpd.read_file(samples_geojson)
    gdf_valid = gdf[gdf["status_validasi"] == "Valid"].copy().reset_index(drop=True)

    with rasterio.open(features_path) as src:
        feats = src.read()
        descs = list(src.descriptions) if src.descriptions else list(config.RF_FEATURE_NAMES)

    rows = gdf_valid["row"].to_numpy(dtype=int)
    cols = gdf_valid["col"].to_numpy(dtype=int)
    X = feats[:, rows, cols].T.astype(np.float32)
    y = gdf_valid["class_id"].to_numpy(dtype=int)
    groups = gdf_valid["block_id"].to_numpy(dtype=int)

    valid = ~np.isnan(X).any(axis=1)
    return X[valid], y[valid], groups[valid], descs


def build_rf(max_depth=None, min_samples_leaf=1, class_weight=None, seed=42):
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        class_weight=class_weight,
        n_jobs=1,
        random_state=seed,
    )


def eval_estimator_oof(estimator_fn, X, y, groups, n_splits=5):
    """Evaluasi StratifiedGroupKFold: kembalikan OOF predictions & skor per fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_pred = np.zeros_like(y)
    fold_oas, fold_kappas, fold_mf1s = [], [], []

    for tr_idx, te_idx in sgkf.split(X, y, groups=groups):
        est = estimator_fn()
        est.fit(X[tr_idx], y[tr_idx])
        pred = est.predict(X[te_idx])
        oof_pred[te_idx] = pred
        fold_oas.append(accuracy_score(y[te_idx], pred))
        fold_kappas.append(cohen_kappa_score(y[te_idx], pred))
        fold_mf1s.append(f1_score(y[te_idx], pred, labels=CLASS_IDS, average="macro", zero_division=0))

    oof_oa = float(accuracy_score(y, oof_pred))
    oof_kappa = float(cohen_kappa_score(y, oof_pred))
    oof_mf1 = float(f1_score(y, oof_pred, labels=CLASS_IDS, average="macro", zero_division=0))
    oof_wf1 = float(f1_score(y, oof_pred, labels=CLASS_IDS, average="weighted", zero_division=0))
    return {
        "oof_pred": oof_pred,
        "oof_oa": oof_oa,
        "oof_kappa": oof_kappa,
        "oof_macro_f1": oof_mf1,
        "oof_weighted_f1": oof_wf1,
        "cv_oa_mean": float(np.mean(fold_oas)),
        "cv_oa_std": float(np.std(fold_oas)),
        "cv_kappa_mean": float(np.mean(fold_kappas)),
        "cv_kappa_std": float(np.std(fold_kappas)),
        "cv_mf1_mean": float(np.mean(fold_mf1s)),
        "cv_mf1_std": float(np.std(fold_mf1s)),
    }


def tune_and_evaluate_year(year, features_path, samples_geojson, model_out_path):
    """Tuning RF terkontrol pada 5-Fold StratifiedGroupKFold & latih model final."""
    print(f"\n{'=' * 72}")
    print(f"TRAINING & EVALUASI RANDOM FOREST KUTA UTARA (4 KELAS) — TAHUN {year}")
    print(f"{'=' * 72}")

    X, y, groups, feat_names = load_ku_training_table(features_path, samples_geojson)
    print(f"  Sampel Valid: {len(y)} titik | {len(np.unique(groups))} blok spasial unik")

    best_score = (-1.0, -1.0)
    best_params = None
    best_res = None

    for md in [None, 12, 20]:
        for msl in [1, 2, 3]:
            for cw in [None, "balanced"]:
                res = eval_estimator_oof(
                    lambda md=md, msl=msl, cw=cw: build_rf(md, msl, cw, seed=42),
                    X, y, groups, n_splits=5,
                )
                score = (res["oof_macro_f1"], res["oof_kappa"])
                if score > best_score:
                    best_score = score
                    best_params = {"max_depth": md, "min_samples_leaf": msl, "class_weight": cw}
                    best_res = res

    oof_pred = best_res["oof_pred"]
    cm = confusion_matrix(y, oof_pred, labels=CLASS_IDS)
    prec, rec, f1, supp = precision_recall_fscore_support(y, oof_pred, labels=CLASS_IDS, zero_division=0)

    print(f"  Hyperparameter Terbaik : {best_params}")
    print(
        f"  OOF 5-Fold Spatial CV  -> OA = {best_res['oof_oa']*100:.2f}% | "
        f"Kappa = {best_res['oof_kappa']:.4f} | Macro-F1 = {best_res['oof_macro_f1']:.4f}"
    )
    print(
        f"  Rata-rata per Fold     -> OA = {best_res['cv_oa_mean']*100:.2f}% ± {best_res['cv_oa_std']*100:.2f}% | "
        f"Kappa = {best_res['cv_kappa_mean']:.4f} ± {best_res['cv_kappa_std']:.4f}"
    )

    per_class_rows = []
    for i, cid in enumerate(CLASS_IDS):
        per_class_rows.append({
            "tahun": year,
            "class_id": cid,
            "kelas": config.KU_LULC_CLASSES[cid],
            "user_accuracy_precision_pct": round(float(prec[i]) * 100, 2),
            "producer_accuracy_recall_pct": round(float(rec[i]) * 100, 2),
            "f1_score": round(float(f1[i]), 4),
            "support_titik": int(supp[i]),
        })
        print(
            f"    Kelas {cid} ({config.KU_LULC_CLASSES[cid]:22s}): "
            f"UA={prec[i]*100:5.1f}%  PA={rec[i]*100:5.1f}%  F1={f1[i]:.3f}  (n={supp[i]})"
        )

    # Latih model final pada 100% sampel Valid
    rf_final = build_rf(
        max_depth=best_params["max_depth"],
        min_samples_leaf=best_params["min_samples_leaf"],
        class_weight=best_params["class_weight"],
        seed=42,
    )
    rf_final.fit(X, y)
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_final, model_out_path, compress=3)
    print(f"  [OK] Model final disimpan: {model_out_path.name}")

    imp_df = pd.DataFrame({
        "tahun": year,
        "fitur": feat_names,
        "kategori": [FEAT_CATEGORY_MAP.get(f, ("Lainnya", "#7f7f7f"))[0] for f in feat_names],
        "importance_pct": np.round(rf_final.feature_importances_ * 100, 3),
    }).sort_values("importance_pct", ascending=False).reset_index(drop=True)

    summary_row = {
        "tahun": year,
        "n_valid_samples": int(len(y)),
        "n_spatial_blocks": int(len(np.unique(groups))),
        "best_max_depth": str(best_params["max_depth"]),
        "best_min_samples_leaf": int(best_params["min_samples_leaf"]),
        "best_class_weight": str(best_params["class_weight"]),
        "oof_oa_pct": round(best_res["oof_oa"] * 100, 2),
        "oof_kappa": round(best_res["oof_kappa"], 4),
        "oof_macro_f1": round(best_res["oof_macro_f1"], 4),
        "oof_weighted_f1": round(best_res["oof_weighted_f1"], 4),
        "cv5_oa_mean_pct": round(best_res["cv_oa_mean"] * 100, 2),
        "cv5_oa_std_pct": round(best_res["cv_oa_std"] * 100, 2),
        "cv5_kappa_mean": round(best_res["cv_kappa_mean"], 4),
        "cv5_kappa_std": round(best_res["cv_kappa_std"], 4),
    }

    # Ablation Study (S1..S4) dengan parameter terbaik
    ablation_rows = []
    name_to_idx = {n: idx for idx, n in enumerate(feat_names)}
    for s_label, s_cols in FEATURE_GROUPS:
        col_idx = [name_to_idx[c] for c in s_cols]
        res_ab = eval_estimator_oof(
            lambda bp=best_params: build_rf(bp["max_depth"], bp["min_samples_leaf"], bp["class_weight"], seed=42),
            X[:, col_idx], y, groups, n_splits=5,
        )
        ablation_rows.append({
            "tahun": year,
            "skenario": s_label,
            "jumlah_fitur": len(s_cols),
            "oof_oa_pct": round(res_ab["oof_oa"] * 100, 2),
            "oof_kappa": round(res_ab["oof_kappa"], 4),
            "oof_macro_f1": round(res_ab["oof_macro_f1"], 4),
        })

    # Perbandingan 4 Model ML (pada 20 fitur & split identik)
    model_specs = [
        ("Random Forest (Tuned)", lambda bp=best_params: build_rf(bp["max_depth"], bp["min_samples_leaf"], bp["class_weight"], seed=42)),
        ("Extra Trees (300 trees)", lambda: ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=1)),
        ("SVM (RBF + StandardScaler)", lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42))),
        ("Decision Tree (CART)", lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, random_state=42)),
    ]
    comp_rows = []
    for m_label, m_fn in model_specs:
        res_m = eval_estimator_oof(m_fn, X, y, groups, n_splits=5)
        comp_rows.append({
            "tahun": year,
            "model": m_label,
            "oof_oa_pct": round(res_m["oof_oa"] * 100, 2),
            "oof_kappa": round(res_m["oof_kappa"], 4),
            "oof_macro_f1": round(res_m["oof_macro_f1"], 4),
        })

    return rf_final, cm, summary_row, per_class_rows, imp_df, ablation_rows, comp_rows


def get_ku_window_and_mask(feat_path_18, feat_path_26, boundary_path):
    """Hitung window raster & mask poligon tepat untuk Kecamatan Kuta Utara."""
    with rasterio.open(feat_path_18) as s18, rasterio.open(feat_path_26) as s26:
        assert s18.crs == s26.crs, "CRS features 2018 & 2026 berbeda"
        assert s18.transform == s26.transform, "Transform features 2018 & 2026 berbeda"
        assert (s18.height, s18.width) == (s26.height, s26.width), "Dimensi raster berbeda"

        ku_gdf = gpd.read_file(boundary_path).to_crs(s18.crs)
        minx, miny, maxx, maxy = ku_gdf.total_bounds
        win_raw = rasterio.windows.from_bounds(minx, miny, maxx, maxy, s18.transform)
        c0 = max(0, int(np.floor(win_raw.col_off)) - 2)
        r0 = max(0, int(np.floor(win_raw.row_off)) - 2)
        c1 = min(s18.width, int(np.ceil(win_raw.col_off + win_raw.width)) + 2)
        r1 = min(s18.height, int(np.ceil(win_raw.row_off + win_raw.height)) + 2)

        win = Window(c0, r0, c1 - c0, r1 - r0)
        win_transform = s18.window_transform(win)
        out_shape = (r1 - r0, c1 - c0)
        ku_mask = rasterize(
            [(geom, 1) for geom in ku_gdf.geometry],
            out_shape=out_shape,
            transform=win_transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
        meta = {
            "driver": "GTiff",
            "height": out_shape[0],
            "width": out_shape[1],
            "count": 1,
            "dtype": "uint8",
            "crs": s18.crs,
            "transform": win_transform,
            "nodata": 0,
            "compress": "lzw",
        }
    return win, ku_mask, meta, ku_gdf


def predict_ku_raster(features_path, model, win, ku_mask, meta, out_path):
    """Prediksi peta tutupan lahan 4 kelas khusus area Kecamatan Kuta Utara."""
    with rasterio.open(features_path) as src:
        block = src.read(window=win)

    valid = (ku_mask == 1) & (~np.isnan(block).any(axis=0))
    pred = np.zeros((meta["height"], meta["width"]), dtype=np.uint8)
    if np.any(valid):
        X_val = block[:, valid].T
        pred[valid] = model.predict(X_val).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(pred, 1)

    pix_ha = (abs(meta["transform"][0]) * abs(meta["transform"][4])) / 10000.0
    print(f"\n  Luas Kelas di Kuta Utara ({out_path.name}):")
    for cid in CLASS_IDS:
        ha = int(np.count_nonzero(pred == cid)) * pix_ha
        print(f"    {cid}. {config.KU_LULC_CLASSES[cid]:22s}: {ha:8.2f} Ha")
    return pred


def apply_conversion_morphology(binary_mask, min_pixels=5):
    """Opening Rectangular 2x2 bebas pergeseran jangkar + CCA >= min_pixels (500 m2)."""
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


def compute_transition_matrix_4x4(lulc_18, lulc_26, valid_mask, pixel_area_ha):
    """Hitung matriks transisi 4x4 (Ha dan %) 2018 -> 2026."""
    rows = []
    tot_valid_ha = max(int(np.count_nonzero(valid_mask)) * pixel_area_ha, 1e-6)
    for c18 in CLASS_IDS:
        r = {"Kelas 2018": config.KU_LULC_CLASSES[c18]}
        m18 = valid_mask & (lulc_18 == c18)
        row_sum = 0.0
        for c26 in CLASS_IDS:
            ha = round(int(np.count_nonzero(m18 & (lulc_26 == c26))) * pixel_area_ha, 2)
            r[config.KU_LULC_CLASSES[c26]] = ha
            row_sum += ha
        r["Total 2018 (Ha)"] = round(row_sum, 2)
        r["Proporsi 2018 (%)"] = round(100.0 * row_sum / tot_valid_ha, 2)
        rows.append(r)
    return pd.DataFrame(rows)


def vectorize_ku_conversions(multiclass, meta, out_geojson):
    """Vektorisasi poligon konversi sawah Kuta Utara ke GeoJSON WGS84."""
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

    if geoms:
        gdf_utm = gpd.GeoDataFrame(geoms, crs=meta["crs"]).sort_values("area_ha", ascending=False).reset_index(drop=True)
        gdf_utm["cluster_id"] = np.arange(1, len(gdf_utm) + 1)
        cent_wgs = gpd.GeoSeries(gdf_utm.geometry.centroid, crs=meta["crs"]).to_crs(epsg=4326)
        gdf_wgs = gdf_utm.to_crs(epsg=4326)
        gdf_wgs["centroid_lat"] = cent_wgs.y.round(6).values
        gdf_wgs["centroid_lon"] = cent_wgs.x.round(6).values
        cols = ["cluster_id", "class_code", "class_name", "area_m2", "area_ha", "centroid_lat", "centroid_lon", "geometry"]
        gdf_wgs = gdf_wgs[cols]
    else:
        gdf_wgs = gpd.GeoDataFrame(
            columns=["cluster_id", "class_code", "class_name", "area_m2", "area_ha", "centroid_lat", "centroid_lon", "geometry"],
            crs="EPSG:4326",
        )

    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_wgs.to_file(out_geojson, driver="GeoJSON")
    print(f"  [OK] Vektorisasi Kuta Utara disimpan: {out_geojson.name} ({len(gdf_wgs)} klaster)")
    return gdf_wgs


def compare_with_rulebased(built_morphed, total_morphed, common_valid, ku_gdf_utm, meta, pixel_area_ha):
    """Bandingkan hasil deteksi konversi RF 4 kelas vs PCD Rule-Based (Pra-ETS) di Kuta Utara."""
    if not config.CONVERSION_POLYGONS.exists():
        print("  [INFO] File Pra-ETS tidak ditemukan, melewati perbandingan Rule-Based.")
        return None

    rb_gdf = gpd.read_file(config.CONVERSION_POLYGONS).to_crs(meta["crs"])
    rb_ku = gpd.clip(rb_gdf, ku_gdf_utm)

    if rb_ku.empty:
        rb_mask = np.zeros_like(built_morphed, dtype=bool)
    else:
        rb_ras = rasterize(
            [(geom, 1) for geom in rb_ku.geometry if not geom.is_empty],
            out_shape=(meta["height"], meta["width"]),
            transform=meta["transform"],
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
        rb_mask = (rb_ras == 1) & common_valid

    rows = []
    for label, rf_mask in [
        ("RF: Sawah -> Lahan Terbangun (Morphed)", built_morphed),
        ("RF: Sawah -> Terbangun + Terbuka & Semak (Morphed)", total_morphed),
    ]:
        px_rb = int(np.count_nonzero(rb_mask))
        px_rf = int(np.count_nonzero(rf_mask))
        px_ov = int(np.count_nonzero(rb_mask & rf_mask))
        px_un = int(np.count_nonzero(rb_mask | rf_mask))
        iou = (px_ov / px_un) if px_un > 0 else 0.0
        rows.append({
            "perbandingan": label,
            "pra_ets_rulebased_ha": round(px_rb * pixel_area_ha, 2),
            "rf_kuta_utara_ha": round(px_rf * pixel_area_ha, 2),
            "overlap_ha": round(px_ov * pixel_area_ha, 2),
            "iou": round(iou, 4),
            "pra_ets_vector_clusters": int(len(rb_ku)),
            "pra_ets_vector_ha": round(float(rb_ku.geometry.area.sum() / 10000.0), 2) if not rb_ku.empty else 0.0,
        })
    return pd.DataFrame(rows)


def _add_north_arrow(ax, x=0.10, y=0.88):
    ax.annotate(
        "U",
        xy=(x, y + 0.05),
        xytext=(x, y - 0.04),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#111111"),
    )


def _add_scale_bar(ax, length_m=2000):
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x0 = xlim[0] + 0.06 * (xlim[1] - xlim[0])
    y0 = ylim[0] + 0.05 * (ylim[1] - ylim[0])
    ax.plot([x0, x0 + length_m], [y0, y0], color="#111111", linewidth=3.0)
    ax.plot([x0, x0], [y0 - 60, y0 + 60], color="#111111", linewidth=1.8)
    ax.plot([x0 + length_m, x0 + length_m], [y0 - 60, y0 + 60], color="#111111", linewidth=1.8)
    ax.text(
        x0 + length_m / 2.0,
        y0 + 130,
        f"{length_m / 1000:.0f} km",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
    )


def _format_utm_axes(ax):
    ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.1f}k"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.tick_params(labelsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5, color="#555555")


def generate_ku_plots(
    lulc_18, lulc_26, built_morphed, open_morphed, common_valid, ku_gdf_utm, meta,
    cm_18, cm_26, met_18, met_26, imp_df, ab_df, comp_df,
):
    """Hasilkan 5 gambar publikasi 300 DPI di output/maps/."""
    config.OUTPUT_MAPS.mkdir(parents=True, exist_ok=True)
    left, bottom, right, top = rasterio.transform.array_bounds(meta["height"], meta["width"], meta["transform"])
    extent = [left, right, bottom, top]

    # 1. Peta LULC 2018 vs 2026 (4 Kelas)
    cmap_lulc = ListedColormap(["#ffffff", "#33a02c", "#1b5e20", "#e31a1c", "#d9a441"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), sharex=True, sharey=True)
    for ax, arr, yr in [(axes[0], lulc_18, 2018), (axes[1], lulc_26, 2026)]:
        masked = np.ma.masked_where(arr == 0, arr)
        ax.imshow(masked, cmap=cmap_lulc, vmin=0, vmax=4, extent=extent, interpolation="nearest")
        ku_gdf_utm.boundary.plot(ax=ax, edgecolor="#111111", linewidth=1.2)
        ax.set_title(f"Tutupan Lahan Kuta Utara — {yr}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Easting UTM 50S (m)", fontsize=9.5)
        _format_utm_axes(ax)
        _add_north_arrow(ax)
        _add_scale_bar(ax, length_m=2000)
    axes[0].set_ylabel("Northing UTM 50S (m)", fontsize=9.5)
    axes[1].set_ylabel("")

    handles_lulc = [
        Patch(facecolor="#33a02c", label="1. Sawah"),
        Patch(facecolor="#1b5e20", label="2. Hutan / Kebun"),
        Patch(facecolor="#e31a1c", label="3. Lahan Terbangun"),
        Patch(facecolor="#d9a441", label="4. Lahan Terbuka & Semak"),
    ]
    fig.legend(handles=handles_lulc, loc="lower center", ncol=4, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Klasifikasi Tutupan Lahan 4 Kelas — Kecamatan Kuta Utara (Random Forest)", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(config.OUTPUT_MAPS / "ku_lulc_2018_vs_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Peta Alih Fungsi Sawah Kuta Utara (2018 -> 2026)
    change_map = np.zeros_like(lulc_18, dtype=np.uint8)
    change_map[common_valid] = 1  # Non-Sawah / Lainnya
    change_map[common_valid & (lulc_18 == 1) & (lulc_26 == 1)] = 2  # Sawah Bertahan
    change_map[open_morphed] = 3  # Sawah -> Lahan Terbuka & Semak
    change_map[built_morphed] = 4  # Sawah -> Lahan Terbangun

    cmap_chg = ListedColormap(["#ffffff", "#e6e6e6", "#4daf4a", "#ff9800", "#d50000"])
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    masked_chg = np.ma.masked_where(change_map == 0, change_map)
    ax.imshow(masked_chg, cmap=cmap_chg, vmin=0, vmax=4, extent=extent, interpolation="nearest")
    ku_gdf_utm.boundary.plot(ax=ax, edgecolor="#111111", linewidth=1.3)
    ax.set_title("Peta Alih Fungsi Lahan Sawah (2018–2026)\nKecamatan Kuta Utara, Kabupaten Badung", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Easting UTM 50S (m)", fontsize=10)
    ax.set_ylabel("Northing UTM 50S (m)", fontsize=10)
    _format_utm_axes(ax)
    _add_north_arrow(ax)
    _add_scale_bar(ax, length_m=2000)

    handles_chg = [
        Patch(facecolor="#d50000", label="Sawah -> Lahan Terbangun (Morphed)"),
        Patch(facecolor="#ff9800", label="Sawah -> Lahan Terbuka & Semak (Morphed)"),
        Patch(facecolor="#4daf4a", label="Sawah Bertahan (2018–2026)"),
        Patch(facecolor="#e6e6e6", label="Non-Sawah / Tutupan Tetap Lainnya"),
    ]
    fig.legend(handles=handles_chg, loc="lower center", ncol=2, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.08, 1, 0.98])
    fig.savefig(config.OUTPUT_MAPS / "ku_conversion_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrix 4x4 OOF (2018 & 2026)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for ax, cm, met, yr in [(axes[0], cm_18, met_18, 2018), (axes[1], cm_26, met_26, 2026)]:
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASS_IDS)):
            for j in range(len(CLASS_IDS)):
                v = cm[i, j]
                pct = cm_norm[i, j] * 100
                tcol = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{v}\n({pct:.1f}%)", ha="center", va="center", fontsize=9, fontweight="bold", color=tcol)
        ax.set_xticks(range(len(CLASS_IDS)))
        ax.set_yticks(range(len(CLASS_IDS)))
        ax.set_xticklabels(SHORT_LABELS, fontsize=9)
        ax.set_yticklabels(SHORT_LABELS, fontsize=9)
        ax.set_xlabel("Kelas Prediksi Random Forest", fontsize=10, fontweight="bold")
        ax.set_ylabel("Kelas Referensi (Validasi Lapangan/Citra)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"Tahun {yr} | OA: {met['oof_oa_pct']:.2f}% | κ: {met['oof_kappa']:.3f} | Macro-F1: {met['oof_macro_f1']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
    fig.suptitle("Confusion Matrix 4 Kelas (5-Fold Spatial StratifiedGroupKFold Out-of-Fold)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(config.OUTPUT_MAPS / "ku_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Feature Importance Top 15 (berwarna per kategori)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, yr in [(axes[0], 2018), (axes[1], 2026)]:
        sub = imp_df[imp_df["tahun"] == yr].head(15).sort_values("importance_pct", ascending=True)
        colors = [FEAT_CATEGORY_MAP.get(f, ("Lainnya", "#7f7f7f"))[1] for f in sub["fitur"]]
        ax.barh(sub["fitur"], sub["importance_pct"], color=colors)
        for idx_b, val in enumerate(sub["importance_pct"]):
            ax.text(val + 0.15, idx_b, f"{val:.2f}%", va="center", fontsize=8)
        ax.set_xlim(0, float(sub["importance_pct"].max()) * 1.18)
        ax.set_title(f"Top 15 Feature Importance — Model {yr}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Kontribusi Fitur (%)", fontsize=10)
        ax.grid(axis="x", alpha=0.3)

    cat_handles = [Patch(facecolor=col, label=cat) for cat, col in [
        ("Spektral Dasar", "#4e79a7"),
        ("Indeks Spektral", "#59a14f"),
        ("Tekstur Lokal 5x5", "#f28e2b"),
        ("Fenologi Multitemporal", "#e15759"),
        ("Topografi (DEM)", "#b07aa1"),
    ]]
    fig.legend(handles=cat_handles, loc="lower center", ncol=5, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Kontribusi Fitur PCD, Tekstur, Fenologi & Topografi — Kuta Utara", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(config.OUTPUT_MAPS / "ku_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. Ablation Study & Model Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    # Panel A: Ablation Study (OA %)
    ab_piv = ab_df.pivot(index="skenario", columns="tahun", values="oof_oa_pct").reindex([s[0] for s in FEATURE_GROUPS])
    y_pos = np.arange(len(ab_piv))
    h = 0.36
    axes[0].barh(y_pos - h / 2, ab_piv[2018], height=h, color="#4e79a7", label="2018 (OA %)")
    axes[0].barh(y_pos + h / 2, ab_piv[2026], height=h, color="#e15759", label="2026 (OA %)")
    for i, idx_lbl in enumerate(ab_piv.index):
        axes[0].text(ab_piv.loc[idx_lbl, 2018] + 0.4, i - h / 2, f"{ab_piv.loc[idx_lbl, 2018]:.2f}%", va="center", fontsize=8.5)
        axes[0].text(ab_piv.loc[idx_lbl, 2026] + 0.4, i + h / 2, f"{ab_piv.loc[idx_lbl, 2026]:.2f}%", va="center", fontsize=8.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ab_piv.index, fontsize=9)
    axes[0].set_xlim(50, 102)
    axes[0].set_xlabel("Overall Accuracy OOF (%)", fontsize=10)
    axes[0].set_title("(a) Ablation Study Skenario Fitur PCD", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(axis="x", alpha=0.3)

    # Panel B: Perbandingan 4 Model ML (OA %)
    model_order = ["Random Forest (Tuned)", "Extra Trees (300 trees)", "SVM (RBF + StandardScaler)", "Decision Tree (CART)"]
    cp_piv = comp_df.pivot(index="model", columns="tahun", values="oof_oa_pct").reindex(model_order)
    y_pos_m = np.arange(len(cp_piv))
    axes[1].barh(y_pos_m - h / 2, cp_piv[2018], height=h, color="#59a14f", label="2018 (OA %)")
    axes[1].barh(y_pos_m + h / 2, cp_piv[2026], height=h, color="#f28e2b", label="2026 (OA %)")
    for i, idx_lbl in enumerate(cp_piv.index):
        axes[1].text(cp_piv.loc[idx_lbl, 2018] + 0.4, i - h / 2, f"{cp_piv.loc[idx_lbl, 2018]:.2f}%", va="center", fontsize=8.5)
        axes[1].text(cp_piv.loc[idx_lbl, 2026] + 0.4, i + h / 2, f"{cp_piv.loc[idx_lbl, 2026]:.2f}%", va="center", fontsize=8.5)
    axes[1].set_yticks(y_pos_m)
    axes[1].set_yticklabels(cp_piv.index, fontsize=9)
    axes[1].set_xlim(50, 102)
    axes[1].set_xlabel("Overall Accuracy OOF (%)", fontsize=10)
    axes[1].set_title("(b) Perbandingan 4 Model Klasifikasi (20 Fitur)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=9)
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("Eksperimen Komparatif — Kecamatan Kuta Utara (5-Fold Spatial GroupKFold)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(config.OUTPUT_MAPS / "ku_ablation_and_models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] 5 gambar publikasi 300 DPI tersimpan di output/maps/")


def main():
    print("=" * 72)
    print("Script 13: Training & Eksperimen Random Forest Kuta Utara (4 Kelas)")
    print("=" * 72)
    config.OUTPUT_STATS.mkdir(parents=True, exist_ok=True)

    # 1. Training, tuning, CV, ablation, dan model comparison untuk 2018 & 2026
    rf18, cm18, met18, pcls18, imp18, ab18, comp18 = tune_and_evaluate_year(
        2018, config.RF_FEATURES_2018, config.KU_SAMPLES_2018, config.KU_MODEL_2018
    )
    rf26, cm26, met26, pcls26, imp26, ab26, comp26 = tune_and_evaluate_year(
        2026, config.RF_FEATURES_2026, config.KU_SAMPLES_2026, config.KU_MODEL_2026
    )

    pd.DataFrame([met18, met26]).to_csv(config.KU_ACCURACY_CSV, index=False)
    pd.DataFrame(pcls18 + pcls26).to_csv(config.KU_PER_CLASS_CSV, index=False)
    imp_all = pd.concat([imp18, imp26], ignore_index=True)
    imp_all.to_csv(config.KU_FEATURE_IMP_CSV, index=False)
    ab_all = pd.DataFrame(ab18 + ab26)
    ab_all.to_csv(config.KU_ABLATION_CSV, index=False)
    comp_all = pd.DataFrame(comp18 + comp26)
    comp_all.to_csv(config.KU_MODEL_COMP_CSV, index=False)

    print("\n--- Ringkasan Ablation Study (OA / Kappa) ---")
    for _, r in ab_all.iterrows():
        print(f"  {r['tahun']} | {r['skenario']:38s}: OA={r['oof_oa_pct']:5.2f}% | K={r['oof_kappa']:.4f} | F1={r['oof_macro_f1']:.4f}")

    print("\n--- Ringkasan Perbandingan Model ML ---")
    for _, r in comp_all.iterrows():
        print(f"  {r['tahun']} | {r['model']:28s}: OA={r['oof_oa_pct']:5.2f}% | K={r['oof_kappa']:.4f} | F1={r['oof_macro_f1']:.4f}")

    # 2. Prediksi Raster Terpotong Kec. Kuta Utara
    print(f"\n{'=' * 72}")
    print("PREDIKSI RASTER KECAMATAN KUTA UTARA (2018 & 2026)")
    print(f"{'=' * 72}")
    win, ku_mask, meta, ku_gdf_utm = get_ku_window_and_mask(
        config.RF_FEATURES_2018, config.RF_FEATURES_2026, config.KUTA_UTARA_BOUNDARY
    )
    lulc_18 = predict_ku_raster(config.RF_FEATURES_2018, rf18, win, ku_mask, meta, config.KU_LULC_2018)
    lulc_26 = predict_ku_raster(config.RF_FEATURES_2026, rf26, win, ku_mask, meta, config.KU_LULC_2026)

    # 3. Post-Classification Change Detection + Morfologi PCD (Rect 2x2 + CCA >= 5 px)
    print(f"\n{'=' * 72}")
    print("MATRIKS TRANSISI 4x4 & DETEKSI ALIH FUNGSI SAWAH + MORFOLOGI PCD")
    print(f"{'=' * 72}")
    common_valid = (lulc_18 > 0) & (lulc_26 > 0)
    pixel_area_ha = (abs(meta["transform"][0]) * abs(meta["transform"][4])) / 10000.0

    trans_df = compute_transition_matrix_4x4(lulc_18, lulc_26, common_valid, pixel_area_ha)
    trans_df.to_csv(config.KU_TRANSITION_CSV, index=False)
    print(f"\n{trans_df.to_string(index=False)}\n")

    sawah_18_mask = common_valid & (lulc_18 == 1)
    sawah_26_mask = common_valid & (lulc_26 == 1)
    sawah_stay_mask = sawah_18_mask & sawah_26_mask
    sawah_lost_mask = sawah_18_mask & (~sawah_26_mask)

    raw_built = common_valid & (lulc_18 == 1) & (lulc_26 == 3)
    raw_open = common_valid & (lulc_18 == 1) & (lulc_26 == 4)

    built_morphed = apply_conversion_morphology(raw_built, min_pixels=5)
    open_morphed = apply_conversion_morphology(raw_open, min_pixels=5)
    open_morphed = open_morphed & (~built_morphed)
    total_morphed = built_morphed | open_morphed

    multiclass = np.zeros((meta["height"], meta["width"]), dtype=np.uint8)
    multiclass[built_morphed] = 1
    multiclass[open_morphed] = 2

    config.KU_CONVERSION_MULTICLASS.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(config.KU_CONVERSION_MULTICLASS, "w", **meta) as dst:
        dst.write(multiclass, 1)

    gdf_poly = vectorize_ku_conversions(multiclass, meta, config.KU_CONVERSION_POLYGONS)

    tot_ku_ha = int(np.count_nonzero(common_valid)) * pixel_area_ha
    s18_ha = int(np.count_nonzero(sawah_18_mask)) * pixel_area_ha
    s26_ha = int(np.count_nonzero(sawah_26_mask)) * pixel_area_ha
    stay_ha = int(np.count_nonzero(sawah_stay_mask)) * pixel_area_ha
    lost_ha = int(np.count_nonzero(sawah_lost_mask)) * pixel_area_ha
    raw_built_ha = int(np.count_nonzero(raw_built)) * pixel_area_ha
    raw_open_ha = int(np.count_nonzero(raw_open)) * pixel_area_ha
    morph_built_ha = int(np.count_nonzero(built_morphed)) * pixel_area_ha
    morph_open_ha = int(np.count_nonzero(open_morphed)) * pixel_area_ha
    morph_tot_ha = morph_built_ha + morph_open_ha
    years_span = float(config.YEAR_END - config.YEAR_START)

    stats_rows = [
        {"metrik": "Luas Wilayah Valid Kuta Utara", "nilai": round(tot_ku_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah Baseline 2018", "nilai": round(s18_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah Eksisting 2026", "nilai": round(s26_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah Bertahan (2018 -> 2026)", "nilai": round(stay_ha, 2), "satuan": "Ha"},
        {"metrik": "Total Sawah Hilang (Semua Transisi)", "nilai": round(lost_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah -> Lahan Terbangun (Raw)", "nilai": round(raw_built_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah -> Lahan Terbuka & Semak (Raw)", "nilai": round(raw_open_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah -> Lahan Terbangun (Morphed Rect 2x2 + CCA>=5)", "nilai": round(morph_built_ha, 2), "satuan": "Ha"},
        {"metrik": "Sawah -> Lahan Terbuka & Semak (Morphed Rect 2x2 + CCA>=5)", "nilai": round(morph_open_ha, 2), "satuan": "Ha"},
        {"metrik": "Total Konversi Sawah ke Terbangun/Terbuka (Morphed)", "nilai": round(morph_tot_ha, 2), "satuan": "Ha"},
        {"metrik": "Jumlah Klaster Poligon Konversi (Morphed)", "nilai": int(len(gdf_poly)), "satuan": "Klaster"},
        {"metrik": "Laju Konversi Sawah -> Terbangun (Morphed)", "nilai": round(morph_built_ha / years_span, 2), "satuan": "Ha/tahun"},
        {"metrik": "Persentase Sawah 2018 Menjadi Terbangun (Morphed)", "nilai": round(100.0 * morph_built_ha / max(s18_ha, 1e-6), 2), "satuan": "%"},
    ]
    df_stats = pd.DataFrame(stats_rows)
    df_stats.to_csv(config.KU_FINAL_STATS_CSV, index=False)
    print("\n--- Neraca Perubahan Lahan Sawah Kuta Utara ---")
    print(df_stats.to_string(index=False))

    # 4. Perbandingan dengan Pra-ETS PCD Rule-Based
    df_rb = compare_with_rulebased(built_morphed, total_morphed, common_valid, ku_gdf_utm, meta, pixel_area_ha)
    if df_rb is not None:
        df_rb.to_csv(config.KU_RULEBASED_VS_RF_CSV, index=False)
        print("\n--- Perbandingan PCD Rule-Based (Pra-ETS) vs RF Kuta Utara ---")
        print(df_rb.to_string(index=False))

    # 5. Ekspor 5 Grafik Publikasi 300 DPI
    generate_ku_plots(
        lulc_18, lulc_26, built_morphed, open_morphed, common_valid, ku_gdf_utm, meta,
        cm18, cm26, met18, met26, imp_all, ab_all, comp_all,
    )
    print("\n[SELESAI] Script 13 seluruhnya berhasil dijalankan!")


if __name__ == "__main__":
    main()
