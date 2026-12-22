r"""
Script 15: Eksperimen & Visualisasi Revisi SINTA 2 (Menjawab 17 Komentar Dosen)
================================================================================
Menghasilkan seluruh tabel CSV di `output/statistics/sinta2/` dan memperbarui
3 gambar publikasi 300 DPI di `output/maps/`:
  A. Validasi Transisi Independen & Estimasi Luas Olofsson/Stehman 8-Strata
     (All 164, Sensitivity Sezaman 162, Raw vs Morphed, Audit 8 Strata & Penolakan,
      Evaluasi Rule-Based vs RF Raw vs RF Morphed)
  B. Nested Spatial CV (Outer 5-Fold + Inner 3-Fold), Per-Class Uncertainty,
     & Sensitivitas Ukuran Blok (500/750/1000 m) serta Spatial Buffer (100/250 m)
  C. Ablasi Fitur Terpisah (Add-One & Leave-One-Group-Out) + Permutation Importance
     & Audit Korelasi Antarprediktor (|Spearman rho| >= 0.85)
  D. Audit Tahapan Morfologi & Uji Sensitivitas Kernel x CCA
  E. Matriks Transisi 4x4 Lengkap (+ Total 2026 & Bruto/Masuk/Bersih) & Metadata Scene S2
  F. Perbaikan 3 Gambar 300 DPI (ku_feature_importance, ku_ablation_and_models, ku_conversion_map)

Cara pakai:
    python scripts/15_run_sinta2_revisions.py
"""

import json
import math
import sys
import urllib.request
from collections import defaultdict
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
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


OUT_DIR = config.OUTPUT_STATS / "sinta2"
CLASS_IDS = sorted(config.KU_LULC_CLASSES.keys())
TARGET_LABELS = [
    "Sawah Bertahan",
    "Sawah -> Lahan Terbangun",
    "Sawah -> Lahan Terbuka & Semak",
    "Lainnya / Non-Konversi",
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

FEAT_GROUPS = {
    "Spektral": ["B02", "B03", "B04", "B08", "B11", "B12"],
    "Indeks": ["NDVI", "NDBI", "MNDWI", "BSI", "EVI"],
    "Tekstur": ["TEX_NIR_STD5", "TEX_NDVI_STD5"],
    "Fenologi": ["NDVI_P90", "NDVI_P10", "NDVI_RANGE", "LSWI_P90", "LSWI_RANGE"],
    "Topografi": ["ELEVATION", "SLOPE"],
}


def ref_label_from_pair(c18, c26):
    c18, c26 = int(c18), int(c26)
    if c18 == 1 and c26 == 1:
        return "Sawah Bertahan"
    if c18 == 1 and c26 == 3:
        return "Sawah -> Lahan Terbangun"
    if c18 == 1 and c26 == 4:
        return "Sawah -> Lahan Terbuka & Semak"
    return "Lainnya / Non-Konversi"


def map_label_morphed(r):
    if int(r["map_mc"]) == 1:
        return "Sawah -> Lahan Terbangun"
    if int(r["map_mc"]) == 2:
        return "Sawah -> Lahan Terbuka & Semak"
    if int(r["map_class_2018"]) == 1 and int(r["map_class_2026"]) == 1:
        return "Sawah Bertahan"
    return "Lainnya / Non-Konversi"


def map_label_raw(r):
    return ref_label_from_pair(r["map_class_2018"], r["map_class_2026"])


def stehman_olofsson_8strata(df_sub, area_by_sid, map_col, ref_col="ref_target"):
    """Estimator area-weighted Stehman (2014) / Olofsson et al. (2014) berbasis 8 strata."""
    total_ha = float(sum(area_by_sid.values()))
    p_mat = pd.DataFrame(0.0, index=TARGET_LABELS, columns=TARGET_LABELS)
    cm_cnt = pd.DataFrame(0, index=TARGET_LABELS, columns=TARGET_LABELS, dtype=int)

    for _, r in df_sub.iterrows():
        cm_cnt.loc[r[map_col], r[ref_col]] += 1

    # Hitung bobot proporsi per sel (i, j) = sum_h W_h * (n_{h,i,j} / n_h)
    for sid in sorted(area_by_sid.keys()):
        wh = float(area_by_sid[sid]) / total_ha
        sh = df_sub[df_sub["stratum_id"].astype(int) == sid]
        nh = len(sh)
        if nh == 0:
            continue
        for mi in TARGET_LABELS:
            for rj in TARGET_LABELS:
                cnt = int(((sh[map_col] == mi) & (sh[ref_col] == rj)).sum())
                if cnt > 0:
                    p_mat.loc[mi, rj] += wh * (cnt / nh)

    # OA & SE(OA)
    oa = float(np.trace(p_mat.values))
    var_oa = 0.0
    for sid in sorted(area_by_sid.keys()):
        wh = float(area_by_sid[sid]) / total_ha
        sh = df_sub[df_sub["stratum_id"].astype(int) == sid]
        nh = len(sh)
        if nh > 1:
            pc = float((sh[map_col] == sh[ref_col]).sum()) / nh
            var_oa += (wh ** 2) * pc * (1.0 - pc) / (nh - 1)
    se_oa = math.sqrt(max(var_oa, 0.0))

    rows = []
    for lbl in TARGET_LABELS:
        p_ii = float(p_mat.loc[lbl, lbl])
        p_row = float(p_mat.loc[lbl].sum())
        p_col = float(p_mat[lbl].sum())
        ua = (p_ii / p_row) if p_row > 0 else 0.0
        pa = (p_ii / p_col) if p_col > 0 else 0.0

        var_p_col = 0.0
        for sid in sorted(area_by_sid.keys()):
            wh = float(area_by_sid[sid]) / total_ha
            sh = df_sub[df_sub["stratum_id"].astype(int) == sid]
            nh = len(sh)
            if nh > 1:
                phj = float((sh[ref_col] == lbl).sum()) / nh
                var_p_col += (wh ** 2) * phj * (1.0 - phj) / (nh - 1)
        est_ha = total_ha * p_col
        ci95_ha = 1.96 * total_ha * math.sqrt(max(var_p_col, 0.0))
        map_ha = total_ha * p_row

        rows.append({
            "kategori_transisi": lbl,
            "n_map": int(cm_cnt.loc[lbl].sum()),
            "n_ref": int(cm_cnt[lbl].sum()),
            "luas_peta_ha": round(map_ha, 2),
            "luas_terkoreksi_ha": round(est_ha, 2),
            "margin_95ci_ha": round(ci95_ha, 2),
            "ua_pct": round(ua * 100, 2),
            "pa_pct": round(pa * 100, 2),
        })

    return {
        "n_valid": int(len(df_sub)),
        "oa_pct": round(oa * 100, 2),
        "oa_ci95_pct": round(1.96 * se_oa * 100, 2),
        "cm_counts": cm_cnt,
        "p_matrix": p_mat,
        "est_df": pd.DataFrame(rows),
    }


def eval_binary_weighted(df_sub, area_by_sid, pred_bool_col, ref_bool_col):
    """Evaluasi biner (Sawah -> Terbangun) terbobot 8 strata."""
    total_ha = float(sum(area_by_sid.values()))
    tp = fp = fn = tn = 0.0
    for sid in sorted(area_by_sid.keys()):
        wh = float(area_by_sid[sid]) / total_ha
        sh = df_sub[df_sub["stratum_id"].astype(int) == sid]
        nh = len(sh)
        if nh == 0:
            continue
        p = sh[pred_bool_col].to_numpy(dtype=bool)
        t = sh[ref_bool_col].to_numpy(dtype=bool)
        tp += wh * float((p & t).sum()) / nh
        fp += wh * float((p & ~t).sum()) / nh
        fn += wh * float((~p & t).sum()) / nh
        tn += wh * float((~p & ~t).sum()) / nh

    oa = tp + tn
    ua = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    pa = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * ua * pa / (ua + pa)) if (ua + pa) > 0 else 0.0
    return {
        "oa_pct": round(oa * 100, 2),
        "ua_pct": round(ua * 100, 2),
        "pa_pct": round(pa * 100, 2),
        "f1": round(f1, 4),
        "pred_area_ha": round((tp + fp) * total_ha, 2),
    }


def apply_morph(binary_mask, opening_k=2, min_pixels=5):
    m = binary_mask.astype(np.uint8)
    if opening_k == 2:
        k = np.ones((2, 2), dtype=np.uint8)
        m = cv2.erode(m, k, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        m = cv2.dilate(m, k, anchor=(1, 1), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    elif opening_k == 3:
        k = np.ones((3, 3), dtype=np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if min_pixels <= 1:
        num, _, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        return m.astype(bool), max(num - 1, 0)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_pixels
    keep[0] = False
    out = keep[lbl]
    n_kept = int(np.count_nonzero(keep))
    return out, n_kept


def run_part_a_validation():
    print("\n" + "=" * 72)
    print("BAGIAN A: VALIDASI TRANSISI INDEPENDEN (OLOFSSON/STEHMAN 8-STRATA)")
    print("=" * 72)

    g = gpd.read_file(config.KU_TRANSITION_VAL_SAMPLES)
    st_csv = pd.read_csv(config.KU_TRANSITION_STRATA_CSV)
    area_by_sid = dict(zip(st_csv["stratum_id"].astype(int), st_csv["area_ha"].astype(float)))

    gv = g[g["status_validasi"] == "Valid"].copy()
    gv["ref_target"] = [ref_label_from_pair(r["ref_class_2018"], r["ref_class_2026"]) for _, r in gv.iterrows()]
    gv["map_morphed"] = [map_label_morphed(r) for _, r in gv.iterrows()]
    gv["map_raw"] = [map_label_raw(r) for _, r in gv.iterrows()]
    gv["ref_is_built"] = gv["ref_target"] == "Sawah -> Lahan Terbangun"
    gv["rf_morph_built"] = gv["map_morphed"] == "Sawah -> Lahan Terbangun"
    gv["rf_raw_built"] = gv["map_raw"] == "Sawah -> Lahan Terbangun"
    gv["rb_built"] = gv["pred_rulebased"].astype(int) == 1

    # 1. Morphed (semua 164 titik valid)
    res_all = stehman_olofsson_8strata(gv, area_by_sid, "map_morphed")
    res_all["cm_counts"].to_csv(OUT_DIR / "olofsson_morphed_cm_counts.csv")
    df_all = res_all["est_df"].copy()
    df_all["oa_transisi_pct"] = res_all["oa_pct"]
    df_all["oa_ci95_pct"] = res_all["oa_ci95_pct"]
    df_all.to_csv(OUT_DIR / "olofsson_morphed_all164.csv", index=False)
    print(f"  [Morphed, n=164] OA = {res_all['oa_pct']:.2f}% ± {res_all['oa_ci95_pct']:.2f}%")
    print(df_all[["kategori_transisi", "luas_peta_ha", "luas_terkoreksi_ha", "margin_95ci_ha", "ua_pct", "pa_pct"]].to_string(index=False))

    # 2. Uji sensitivitas khusus 162 titik bukti sezaman (2018-12-14)
    gv_2018 = gv[gv["tanggal_ref_2018"].astype(str).str.startswith("2018-12-14")].copy()
    res_162 = stehman_olofsson_8strata(gv_2018, area_by_sid, "map_morphed")
    df_162 = res_162["est_df"].copy()
    df_162["oa_transisi_pct"] = res_162["oa_pct"]
    df_162["oa_ci95_pct"] = res_162["oa_ci95_pct"]
    df_162.to_csv(OUT_DIR / "olofsson_sensitivity_2018_only162.csv", index=False)
    print(f"\n  [Sensitivitas 2018-12-14 saja, n={len(gv_2018)}] OA = {res_162['oa_pct']:.2f}% ± {res_162['oa_ci95_pct']:.2f}%")

    # 3. Perbandingan Raw vs Morphed (164 titik yang sama)
    res_raw = stehman_olofsson_8strata(gv, area_by_sid, "map_raw")
    raw_vs_morph = pd.DataFrame([
        {
            "metode": "RF Raw (Sebelum Opening 2x2 & CCA>=5)",
            "oa_transisi_pct": res_raw["oa_pct"],
            "oa_ci95_pct": res_raw["oa_ci95_pct"],
            **{f"built_{k}": v for k, v in res_raw["est_df"].set_index("kategori_transisi").loc["Sawah -> Lahan Terbangun", ["luas_peta_ha", "luas_terkoreksi_ha", "margin_95ci_ha", "ua_pct", "pa_pct"]].to_dict().items()},
        },
        {
            "metode": "RF Morphed (Opening 2x2 zero-shift + CCA>=5)",
            "oa_transisi_pct": res_all["oa_pct"],
            "oa_ci95_pct": res_all["oa_ci95_pct"],
            **{f"built_{k}": v for k, v in res_all["est_df"].set_index("kategori_transisi").loc["Sawah -> Lahan Terbangun", ["luas_peta_ha", "luas_terkoreksi_ha", "margin_95ci_ha", "ua_pct", "pa_pct"]].to_dict().items()},
        },
    ])
    raw_vs_morph.to_csv(OUT_DIR / "olofsson_raw_vs_morphed.csv", index=False)
    print("\n  [Raw vs Morphed]")
    print(raw_vs_morph.to_string(index=False))

    # 4. Audit per 8 Strata & Penolakan (Validasi Transisi)
    audit_rows = []
    for _, sr in st_csv.iterrows():
        sid = int(sr["stratum_id"])
        s_all = g[g["stratum_id"] == sid]
        s_val = gv[gv["stratum_id"] == sid]
        s_rej = s_all[s_all["status_validasi"] == "Ditolak"]
        ref_dist = s_val["ref_target"].value_counts().to_dict()
        rej_dist = s_rej["alasan_tolak"].value_counts().to_dict()
        audit_rows.append({
            "stratum_id": sid,
            "stratum_name": sr["stratum_name"],
            "luas_ha": sr["area_ha"],
            "W_h": sr["W_h"],
            "n_sample": len(s_all),
            "n_valid": len(s_val),
            "n_ditolak": len(s_rej),
            "match_pct": round(100.0 * (s_val["map_morphed"] == s_val["ref_target"]).mean(), 1) if len(s_val) else 0.0,
            "distribusi_ref": str(ref_dist),
            "alasan_tolak": str(rej_dist),
        })
    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "audit_8_strata_and_rejections.csv", index=False)

    # 5. Rekap titik ditolak pada dataset training (2018: 21, 2026: 29)
    tr_rej_rows = []
    for yr, p in [(2018, config.KU_SAMPLES_2018), (2026, config.KU_SAMPLES_2026)]:
        gt = gpd.read_file(p)
        for cid, cname in config.KU_LULC_CLASSES.items():
            sub = gt[gt["class_id"] == cid]
            tr_rej_rows.append({
                "tahun": yr,
                "class_id": cid,
                "kelas": cname,
                "total_awal": len(sub),
                "valid": int((sub["status_validasi"] == "Valid").sum()),
                "dihapus": int((sub["status_validasi"] == "Dihapus").sum()),
                "persen_dihapus": round(100.0 * (sub["status_validasi"] == "Dihapus").sum() / max(len(sub), 1), 1),
            })
    pd.DataFrame(tr_rej_rows).to_csv(OUT_DIR / "training_rejections_per_class.csv", index=False)

    # 6. Evaluasi Biner Rule-Based vs RF Raw vs RF Morphed pada 164 titik yang sama
    rb_rows = []
    for label, col in [
        ("Metode Aturan Spektral (Rule-Based)", "rb_built"),
        ("Random Forest Raw (Sebelum Morfologi)", "rf_raw_built"),
        ("Random Forest Morphed (Opening 2x2 + CCA>=5)", "rf_morph_built"),
    ]:
        res_b = eval_binary_weighted(gv, area_by_sid, col, "ref_is_built")
        rb_rows.append({"metode": label, **res_b})
    df_rb = pd.DataFrame(rb_rows)
    df_rb.to_csv(OUT_DIR / "rulebased_vs_rf_independent_eval.csv", index=False)
    print("\n  [Rule-Based vs RF pada 164 Titik Independen - Sawah -> Lahan Terbangun]")
    print(df_rb.to_string(index=False))
    return gv, area_by_sid


def load_ku_xy_coords(features_path, samples_path):
    g = gpd.read_file(samples_path)
    gv = g[g["status_validasi"] == "Valid"].copy().reset_index(drop=True)
    with rasterio.open(features_path) as src:
        feats = src.read()
        descs = list(src.descriptions) if src.descriptions else list(config.RF_FEATURE_NAMES)
        g_utm = gv.to_crs(src.crs)
        xs = g_utm.geometry.x.to_numpy(dtype=np.float64)
        ys = g_utm.geometry.y.to_numpy(dtype=np.float64)
    rows = gv["row"].to_numpy(dtype=int)
    cols = gv["col"].to_numpy(dtype=int)
    X = feats[:, rows, cols].T.astype(np.float32)
    y = gv["class_id"].to_numpy(dtype=int)
    groups_500 = gv["block_id"].to_numpy(dtype=int)
    valid = ~np.isnan(X).any(axis=1)
    return X[valid], y[valid], groups_500[valid], rows[valid], cols[valid], xs[valid], ys[valid], descs


def make_block_ids(rows, cols, block_px):
    return (rows // block_px) * 10000 + (cols // block_px)


def eval_nested_rf(X, y, groups):
    """Nested Spatial CV: Outer 5-Fold SGKF, Inner 3-Fold SGKF untuk pemilihan hyperparameter."""
    outer_cv = StratifiedGroupKFold(n_splits=5)
    oof_pred = np.zeros_like(y)
    fold_oa, fold_k, fold_mf1, fold_f1_sawah = [], [], [], []
    chosen_params = []
    fold_pcls = []

    grid = [
        (md, msl, cw)
        for md in [None, 12, 20]
        for msl in [1, 2, 3]
        for cw in [None, "balanced"]
    ]

    for f_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y, groups=groups), 1):
        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        inner_cv = StratifiedGroupKFold(n_splits=3)
        best_sc = (-1.0, -1.0)
        best_p = (None, 2, "balanced")
        for md, msl, cw in grid:
            ipred = np.zeros_like(y_tr)
            for itr, ite in inner_cv.split(X_tr, y_tr, groups=g_tr):
                m = RandomForestClassifier(
                    n_estimators=200, max_depth=md, min_samples_leaf=msl,
                    max_features="sqrt", class_weight=cw, n_jobs=1, random_state=42,
                )
                m.fit(X_tr[itr], y_tr[itr])
                ipred[ite] = m.predict(X_tr[ite])
            sc = (
                float(f1_score(y_tr, ipred, labels=CLASS_IDS, average="macro", zero_division=0)),
                float(cohen_kappa_score(y_tr, ipred)),
            )
            if sc > best_sc:
                best_sc = sc
                best_p = (md, msl, cw)

        chosen_params.append({"fold": f_idx, "max_depth": best_p[0], "min_samples_leaf": best_p[1], "class_weight": best_p[2]})
        rf_outer = RandomForestClassifier(
            n_estimators=300, max_depth=best_p[0], min_samples_leaf=best_p[1],
            max_features="sqrt", class_weight=best_p[2], n_jobs=1, random_state=42,
        )
        rf_outer.fit(X_tr, y_tr)
        pred = rf_outer.predict(X_te)
        oof_pred[te_idx] = pred

        fold_oa.append(accuracy_score(y_te, pred))
        fold_k.append(cohen_kappa_score(y_te, pred))
        prec, rec, f1, supp = precision_recall_fscore_support(y_te, pred, labels=CLASS_IDS, zero_division=0)
        fold_mf1.append(float(np.mean(f1)))
        fold_f1_sawah.append(float(f1[0]))
        fold_pcls.append((prec, rec, f1))

    return {
        "oof_pred": oof_pred,
        "oof_oa_pct": round(float(accuracy_score(y, oof_pred)) * 100, 2),
        "oof_kappa": round(float(cohen_kappa_score(y, oof_pred)), 4),
        "oof_macro_f1": round(float(f1_score(y, oof_pred, labels=CLASS_IDS, average="macro", zero_division=0)), 4),
        "cv_oa_mean_pct": round(float(np.mean(fold_oa)) * 100, 2),
        "cv_oa_std_pct": round(float(np.std(fold_oa)) * 100, 2),
        "cv_k_mean": round(float(np.mean(fold_k)), 4),
        "cv_k_std": round(float(np.std(fold_k)), 4),
        "cv_mf1_mean": round(float(np.mean(fold_mf1)), 4),
        "cv_mf1_std": round(float(np.std(fold_mf1)), 4),
        "cv_f1_sawah_mean": round(float(np.mean(fold_f1_sawah)), 4),
        "cv_f1_sawah_std": round(float(np.std(fold_f1_sawah)), 4),
        "chosen_params": chosen_params,
        "fold_pcls": fold_pcls,
    }


def eval_fixed_outer_cv(est_fn, X, y, groups):
    outer_cv = StratifiedGroupKFold(n_splits=5)
    oof_pred = np.zeros_like(y)
    fold_oa, fold_k, fold_mf1, fold_f1_sawah = [], [], [], []
    for tr_idx, te_idx in outer_cv.split(X, y, groups=groups):
        est = est_fn()
        est.fit(X[tr_idx], y[tr_idx])
        pred = est.predict(X[te_idx])
        oof_pred[te_idx] = pred
        fold_oa.append(accuracy_score(y[te_idx], pred))
        fold_k.append(cohen_kappa_score(y[te_idx], pred))
        _, _, f1, _ = precision_recall_fscore_support(y[te_idx], pred, labels=CLASS_IDS, zero_division=0)
        fold_mf1.append(float(np.mean(f1)))
        fold_f1_sawah.append(float(f1[0]))
    return {
        "oof_oa_pct": round(float(accuracy_score(y, oof_pred)) * 100, 2),
        "oof_kappa": round(float(cohen_kappa_score(y, oof_pred)), 4),
        "oof_macro_f1": round(float(f1_score(y, oof_pred, labels=CLASS_IDS, average="macro", zero_division=0)), 4),
        "cv_oa_mean_pct": round(float(np.mean(fold_oa)) * 100, 2),
        "cv_oa_std_pct": round(float(np.std(fold_oa)) * 100, 2),
        "cv_k_mean": round(float(np.mean(fold_k)), 4),
        "cv_k_std": round(float(np.std(fold_k)), 4),
        "cv_mf1_mean": round(float(np.mean(fold_mf1)), 4),
        "cv_mf1_std": round(float(np.std(fold_mf1)), 4),
        "cv_f1_sawah_mean": round(float(np.mean(fold_f1_sawah)), 4),
        "cv_f1_sawah_std": round(float(np.std(fold_f1_sawah)), 4),
    }


def eval_with_buffer(X, y, rows, cols, xs, ys, block_m, buffer_m):
    block_px = int(block_m // 10)
    groups = make_block_ids(rows, cols, block_px)
    cv = StratifiedGroupKFold(n_splits=5)
    coords = np.column_stack([xs, ys])
    oas, ks, dropped_list = [], [], []
    for tr_idx, te_idx in cv.split(X, y, groups=groups):
        if buffer_m > 0:
            dists = cdist(coords[tr_idx], coords[te_idx])
            min_d = dists.min(axis=1)
            keep_tr = min_d >= buffer_m
            dropped_list.append(int((~keep_tr).sum()))
            tr_use = tr_idx[keep_tr]
        else:
            dropped_list.append(0)
            tr_use = tr_idx
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=42,
        )
        rf.fit(X[tr_use], y[tr_use])
        pred = rf.predict(X[te_idx])
        oas.append(accuracy_score(y[te_idx], pred))
        ks.append(cohen_kappa_score(y[te_idx], pred))
    return {
        "n_blocks": int(len(np.unique(groups))),
        "avg_train_dropped": round(float(np.mean(dropped_list)), 1),
        "cv_oa_mean_pct": round(float(np.mean(oas)) * 100, 2),
        "cv_oa_std_pct": round(float(np.std(oas)) * 100, 2),
        "cv_k_mean": round(float(np.mean(ks)), 4),
        "cv_k_std": round(float(np.std(ks)), 4),
    }


def run_parts_b_c():
    print("\n" + "=" * 72)
    print("BAGIAN B & C: NESTED SPATIAL CV, BLOK/BUFFER, ABLASI TERPISAH & PERM IMP")
    print("=" * 72)

    model_rows = []
    pcls_rows = []
    buf_rows = []
    ab_rows = []
    imp_rows = []
    corr_rows = []

    for yr, fpath, spath in [
        (2018, config.RF_FEATURES_2018, config.KU_SAMPLES_2018),
        (2026, config.RF_FEATURES_2026, config.KU_SAMPLES_2026),
    ]:
        print(f"\n  >>> Tahun {yr} <<<")
        X, y, groups, rows, cols, xs, ys, feat_names = load_ku_xy_coords(fpath, spath)

        # 1. Nested RF
        res_rf = eval_nested_rf(X, y, groups)
        print(
            f"    RF Nested 5x3 SGKF -> OOF OA={res_rf['oof_oa_pct']:.2f}% | "
            f"CV OA={res_rf['cv_oa_mean_pct']:.2f}%±{res_rf['cv_oa_std_pct']:.2f}% | "
            f"K={res_rf['oof_kappa']:.4f} | F1_Sawah={res_rf['cv_f1_sawah_mean']:.3f}±{res_rf['cv_f1_sawah_std']:.3f}"
        )
        model_rows.append({
            "tahun": yr,
            "model": "Random Forest (Nested CV)",
            **{k: v for k, v in res_rf.items() if k not in ("oof_pred", "chosen_params", "fold_pcls")},
        })

        # Per-class uncertainty antar 5 outer fold
        prec_mat = np.array([fp[0] for fp in res_rf["fold_pcls"]])
        rec_mat = np.array([fp[1] for fp in res_rf["fold_pcls"]])
        f1_mat = np.array([fp[2] for fp in res_rf["fold_pcls"]])
        for ci, cid in enumerate(CLASS_IDS):
            pcls_rows.append({
                "tahun": yr,
                "class_id": cid,
                "kelas": config.KU_LULC_CLASSES[cid],
                "ua_mean_pct": round(float(np.mean(prec_mat[:, ci])) * 100, 2),
                "ua_std_pct": round(float(np.std(prec_mat[:, ci])) * 100, 2),
                "pa_mean_pct": round(float(np.mean(rec_mat[:, ci])) * 100, 2),
                "pa_std_pct": round(float(np.std(rec_mat[:, ci])) * 100, 2),
                "f1_mean": round(float(np.mean(f1_mat[:, ci])), 4),
                "f1_std": round(float(np.std(f1_mat[:, ci])), 4),
            })

        # 2. Pembanding 3 algoritma lain pada outer fold IDENTIK
        for m_lbl, m_fn in [
            ("Extra Trees (300 trees)", lambda: ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=1)),
            ("SVM (RBF + StandardScaler)", lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42))),
            ("Decision Tree (CART)", lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, random_state=42)),
        ]:
            rm = eval_fixed_outer_cv(m_fn, X, y, groups)
            model_rows.append({"tahun": yr, "model": m_lbl, **rm})
            print(f"    {m_lbl:28s} -> OOF OA={rm['oof_oa_pct']:.2f}% | CV OA={rm['cv_oa_mean_pct']:.2f}%±{rm['cv_oa_std_pct']:.2f}% | K={rm['oof_kappa']:.4f}")

        # 3. Sensitivitas Ukuran Blok & Buffer Spasial
        for bm, buf in [(500, 0), (500, 100), (500, 250), (750, 0), (1000, 0)]:
            rb = eval_with_buffer(X, y, rows, cols, xs, ys, bm, buf)
            buf_rows.append({"tahun": yr, "block_m": bm, "buffer_m": buf, **rb})

        # 4. Ablasi Terpisah (Add-One & Leave-One-Group-Out)
        name_to_idx = {n: i for i, n in enumerate(feat_names)}
        sp = FEAT_GROUPS["Spektral"]
        ix = FEAT_GROUPS["Indeks"]
        tx = FEAT_GROUPS["Tekstur"]
        ph = FEAT_GROUPS["Fenologi"]
        tp = FEAT_GROUPS["Topografi"]

        scenarios = [
            ("S1: Spektral Dasar (6)", sp),
            ("S1 + Indeks Spektral (11)", sp + ix),
            ("S1 + Tekstur 5x5 (8)", sp + tx),
            ("S1 + Fenologi (11)", sp + ph),
            ("S1 + Topografi DEM (8)", sp + tp),
            ("S1 + Indeks + Fenologi (16)", sp + ix + ph),
            ("Lengkap: 20 Fitur", list(feat_names)),
            ("LOGO: Tanpa Indeks (15)", sp + tx + ph + tp),
            ("LOGO: Tanpa Tekstur (18)", sp + ix + ph + tp),
            ("LOGO: Tanpa Fenologi (15)", sp + ix + tx + tp),
            ("LOGO: Tanpa Topografi (18)", sp + ix + tx + ph),
        ]
        for s_lbl, s_cols in scenarios:
            c_idx = [name_to_idx[c] for c in s_cols]
            ra = eval_fixed_outer_cv(
                lambda: RandomForestClassifier(
                    n_estimators=300, max_depth=None, min_samples_leaf=2,
                    max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=42,
                ),
                X[:, c_idx], y, groups,
            )
            ab_rows.append({"tahun": yr, "skenario": s_lbl, "jumlah_fitur": len(s_cols), **ra})
            print(f"    [Ablasi] {s_lbl:28s}: OA={ra['cv_oa_mean_pct']:.2f}%±{ra['cv_oa_std_pct']:.2f}% | F1_Sawah={ra['cv_f1_sawah_mean']:.3f}")

        # 5. MDI vs OOF Permutation Importance (5-Fold SGKF)
        rf_full = RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=42,
        )
        rf_full.fit(X, y)
        mdi = rf_full.feature_importances_ * 100.0

        outer_cv = StratifiedGroupKFold(n_splits=5)
        perm_scores = []
        for tr_i, te_i in outer_cv.split(X, y, groups=groups):
            m = RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced", n_jobs=1, random_state=42,
            )
            m.fit(X[tr_i], y[tr_i])
            pi = permutation_importance(
                m, X[te_i], y[te_i], n_repeats=15, scoring="f1_macro", random_state=42, n_jobs=1,
            )
            perm_scores.append(pi.importances_mean)
        perm_arr = np.vstack(perm_scores)
        perm_mean = perm_arr.mean(axis=0)
        perm_std = perm_arr.std(axis=0)

        for fi, fn in enumerate(feat_names):
            imp_rows.append({
                "tahun": yr,
                "fitur": fn,
                "kategori": FEAT_CATEGORY_MAP.get(fn, ("Lainnya", "#7f7f7f"))[0],
                "mdi_pct": round(float(mdi[fi]), 3),
                "perm_f1_macro_mean": round(float(perm_mean[fi]), 5),
                "perm_f1_macro_std": round(float(perm_std[fi]), 5),
            })

        # Pasangan korelasi tinggi (|Spearman rho| >= 0.85)
        rho_mat, _ = spearmanr(X, axis=0)
        for i in range(len(feat_names)):
            for j in range(i + 1, len(feat_names)):
                val = float(rho_mat[i, j])
                if abs(val) >= 0.85:
                    corr_rows.append({
                        "tahun": yr,
                        "fitur_1": feat_names[i],
                        "fitur_2": feat_names[j],
                        "spearman_rho": round(val, 4),
                    })

    df_models = pd.DataFrame(model_rows)
    df_models.to_csv(OUT_DIR / "nested_cv_models.csv", index=False)
    pd.DataFrame(pcls_rows).to_csv(OUT_DIR / "nested_cv_per_class_uncertainty.csv", index=False)
    pd.DataFrame(buf_rows).to_csv(OUT_DIR / "spatial_block_buffer_sensitivity.csv", index=False)
    df_ab = pd.DataFrame(ab_rows)
    df_ab.to_csv(OUT_DIR / "ablation_separated.csv", index=False)
    df_imp = pd.DataFrame(imp_rows)
    df_imp.to_csv(OUT_DIR / "feature_importance_mdi_vs_perm.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "high_correlation_pairs.csv", index=False)
    return df_models, df_ab, df_imp


def run_part_d_morphology_sensitivity(gv, area_by_sid):
    print("\n" + "=" * 72)
    print("BAGIAN D: AUDIT TAHAPAN & UJI SENSITIVITAS MORFOLOGI / CCA")
    print("=" * 72)

    with rasterio.open(config.KU_LULC_2018) as s18, rasterio.open(config.KU_LULC_2026) as s26:
        l18 = s18.read(1)
        l26 = s26.read(1)
    valid = (l18 > 0) & (l26 > 0)
    raw_b = valid & (l18 == 1) & (l26 == 3)
    raw_o = valid & (l18 == 1) & (l26 == 4)

    # 1. Tahap bertingkat (Raw -> Opening 2x2 zero-shift -> CCA >= 5)
    stage_rows = []
    for k_lbl, ok, minp in [
        ("Tahap 1: Raw (Sebelum Morfologi)", 0, 1),
        ("Tahap 2: Pasca Opening 2x2 (zero-shift, CCA>=1)", 2, 1),
        ("Tahap 3: Pasca Opening 2x2 + CCA>=5 px (Final)", 2, 5),
    ]:
        mb, nb = apply_morph(raw_b, ok, minp)
        mo, no = apply_morph(raw_o, ok, minp)
        mo = mo & (~mb)
        stage_rows.append({
            "tahap": k_lbl,
            "built_ha": round(int(mb.sum()) * 0.01, 2),
            "built_klaster": nb,
            "open_ha": round(int(mo.sum()) * 0.01, 2),
            "open_klaster": no,
            "total_ha": round((int(mb.sum()) + int(mo.sum())) * 0.01, 2),
        })
    pd.DataFrame(stage_rows).to_csv(OUT_DIR / "morphology_stages.csv", index=False)
    print(pd.DataFrame(stage_rows).to_string(index=False))

    # 2. Grid sensitivitas (Opening: none, 2x2, 3x3) x (CCA: 1, 3, 5, 9)
    rs = gv["row"].to_numpy(dtype=int)
    cs = gv["col"].to_numpy(dtype=int)
    sens_rows = []
    for ok_lbl, ok in [("Tanpa Opening", 0), ("Opening 2x2 (zero-shift)", 2), ("Opening 3x3", 3)]:
        for minp in [1, 3, 5, 9]:
            mb, nb = apply_morph(raw_b, ok, minp)
            mo, no = apply_morph(raw_o, ok, minp)
            mo = mo & (~mb)
            gv_tmp = gv.copy()
            gv_tmp["pred_tmp"] = mb[rs, cs]
            ev = eval_binary_weighted(gv_tmp, area_by_sid, "pred_tmp", "ref_is_built")
            sens_rows.append({
                "opening": ok_lbl,
                "cca_min_px": minp,
                "built_ha": round(int(mb.sum()) * 0.01, 2),
                "built_klaster": nb,
                "open_ha": round(int(mo.sum()) * 0.01, 2),
                "total_ha": round((int(mb.sum()) + int(mo.sum())) * 0.01, 2),
                "built_oa_pct": ev["oa_pct"],
                "built_ua_pct": ev["ua_pct"],
                "built_pa_pct": ev["pa_pct"],
                "built_f1": ev["f1"],
            })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "morphology_sensitivity_grid.csv", index=False)
    print("\n  [Grid Sensitivitas Morfologi x CCA (Sawah -> Terbangun)]")
    print(df_sens.to_string(index=False))


def run_part_e_matrix_and_metadata():
    print("\n" + "=" * 72)
    print("BAGIAN E: MATRIKS TRANSISI LENGKAP & METADATA SCENE SENTINEL-2")
    print("=" * 72)

    df_t = pd.read_csv(config.KU_TRANSITION_CSV)
    cls_cols = [config.KU_LULC_CLASSES[c] for c in CLASS_IDS]
    tot_26 = [round(float(df_t[c].sum()), 2) for c in cls_cols]
    grand_tot = sum(tot_26)
    row_tot = {"Kelas 2018": "Total 2026 (Ha)", **{c: v for c, v in zip(cls_cols, tot_26)}, "Total 2018 (Ha)": round(grand_tot, 2), "Proporsi 2018 (%)": 100.0}
    row_prop = {"Kelas 2018": "Proporsi 2026 (%)", **{c: round(100.0 * v / grand_tot, 2) for c, v in zip(cls_cols, tot_26)}, "Total 2018 (Ha)": 100.0, "Proporsi 2018 (%)": 100.0}
    df_full = pd.concat([df_t, pd.DataFrame([row_tot, row_prop])], ignore_index=True)
    df_full.to_csv(OUT_DIR / "ku_transition_matrix_lengkap.csv", index=False)
    print(df_full.to_string(index=False))

    # Query read-only STAC Element84 untuk metadata tanggal akuisisi scene 2018 & 2026
    try:
        from scripts_helper import dummy  # noqa
    except Exception:
        pass
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("s07", config.PROJECT_ROOT / "scripts" / "07_download_data_rf.py")
        s07 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(s07)
        gdf_wgs = gpd.read_file(config.BOUNDARY_FILE).to_crs(epsg=4326)
        bbox_wgs = [float(x) for x in gdf_wgs.total_bounds]
        sc_rows = []
        for yr, d0, d1 in [(2018, "2018-01-01", "2018-12-31"), (2026, "2026-01-01", "2026-12-03")]:
            feats = s07.search_stac_scenes(bbox_wgs, d0, d1, max_cloud=45)
            sel, _ = s07.select_multiseason_scenes(feats, target_max=14)
            for f in sel:
                pr = f["properties"]
                sc_rows.append({
                    "tahun": yr,
                    "scene_id": f.get("id", ""),
                    "tanggal_akuisisi": pr.get("datetime", "")[:10],
                    "tile_mgrs": f"50L{pr.get('mgrs:grid_square', '')}",
                    "cloud_cover_pct": round(float(pr.get("eo:cloud_cover", -1)), 2),
                    "processing_baseline": pr.get("s2:processing_baseline", ""),
                    "total_kandidat_lt45": len(feats),
                })
        df_sc = pd.DataFrame(sc_rows)
        df_sc.to_csv(OUT_DIR / "sentinel2_scene_metadata.csv", index=False)
        print(f"\n  [OK] Metadata STAC tersimpan: {len(df_sc)} scene kandidat terpilih")
    except Exception as e:
        print(f"\n  [INFO] Query STAC API dilewati (offline/error): {e}")


def run_part_f_plots(df_models, df_ab, df_imp):
    print("\n" + "=" * 72)
    print("BAGIAN F: MEMPERBARUI 3 GAMBAR PUBLIKASI 300 DPI")
    print("=" * 72)
    config.OUTPUT_MAPS.mkdir(parents=True, exist_ok=True)

    # 1. Gambar 2 (ku_feature_importance.png): SKALA SUMBU X IDENTIK (0 - 13%, ticks 0..12)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharex=True)
    for ax, yr in [(axes[0], 2018), (axes[1], 2026)]:
        sub = df_imp[df_imp["tahun"] == yr].sort_values("mdi_pct", ascending=False).head(15).sort_values("mdi_pct", ascending=True)
        colors = [FEAT_CATEGORY_MAP.get(f, ("Lainnya", "#7f7f7f"))[1] for f in sub["fitur"]]
        ax.barh(sub["fitur"], sub["mdi_pct"], color=colors)
        for idx_b, val in enumerate(sub["mdi_pct"]):
            ax.text(val + 0.15, idx_b, f"{val:.2f}%", va="center", fontsize=8)
        ax.set_xlim(0, 13.0)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
        ax.set_title(f"Top 15 Feature Importance (MDI) — Tahun {yr}", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Kontribusi Fitur / Mean Decrease in Impurity (%)", fontsize=9.8)
        ax.grid(axis="x", alpha=0.3)

    cat_handles = [Patch(facecolor=col, label=cat) for cat, col in [
        ("Spektral Dasar", "#4e79a7"),
        ("Indeks Spektral", "#59a14f"),
        ("Tekstur Lokal 5x5", "#f28e2b"),
        ("Fenologi Multitemporal", "#e15759"),
        ("Topografi (DEM)", "#b07aa1"),
    ]]
    fig.legend(handles=cat_handles, loc="lower center", ncol=5, frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Peringkat Kontribusi Fitur Random Forest (Skala Sumbu Identik) — Kuta Utara", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 0.94])
    fig.savefig(config.OUTPUT_MAPS / "ku_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Gambar 3 (ku_ablation_and_models.png): DOT PLOT + ERROR BAR, WARNA TAHUN KONSISTEN
    c18, c26 = "#1f77b4", "#d62728"
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # Panel A: Ablation Study Terpisah (mean ± std CV 5-fold)
    ab_order = [
        "S1: Spektral Dasar (6)",
        "S1 + Indeks Spektral (11)",
        "S1 + Tekstur 5x5 (8)",
        "S1 + Fenologi (11)",
        "S1 + Topografi DEM (8)",
        "S1 + Indeks + Fenologi (16)",
        "Lengkap: 20 Fitur",
        "LOGO: Tanpa Fenologi (15)",
        "LOGO: Tanpa Topografi (18)",
    ]
    y_ab = np.arange(len(ab_order))
    off = 0.16
    for yr, col, shift, mkr in [(2018, c18, -off, "o"), (2026, c26, off, "s")]:
        sub = df_ab[df_ab["tahun"] == yr].set_index("skenario").reindex(ab_order)
        axes[0].errorbar(
            sub["cv_oa_mean_pct"], y_ab + shift, xerr=sub["cv_oa_std_pct"],
            fmt=mkr, color=col, markersize=7, capsize=3.5, elinewidth=1.4, label=f"Tahun {yr}",
        )
        for i, v in enumerate(sub["cv_oa_mean_pct"]):
            axes[0].text(v + sub["cv_oa_std_pct"].iloc[i] + 0.5, i + shift, f"{v:.1f}%", va="center", fontsize=7.5, color=col)
    axes[0].set_yticks(y_ab)
    axes[0].set_yticklabels(ab_order, fontsize=8.7)
    axes[0].set_xlim(62, 100)
    axes[0].set_xlabel("Overall Accuracy 5-Fold Spatial CV (mean ± std, %)", fontsize=9.8)
    axes[0].set_title("(a) Ablasi Kelompok Fitur Terpisah", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower left", fontsize=9)

    # Panel B: 4 Model ML (Nested Spatial CV, outer fold identik)
    m_order = [
        "Decision Tree (CART)",
        "SVM (RBF + StandardScaler)",
        "Extra Trees (300 trees)",
        "Random Forest (Nested CV)",
    ]
    y_m = np.arange(len(m_order))
    for yr, col, shift, mkr in [(2018, c18, -off, "o"), (2026, c26, off, "s")]:
        sub = df_models[df_models["tahun"] == yr].set_index("model").reindex(m_order)
        axes[1].errorbar(
            sub["cv_oa_mean_pct"], y_m + shift, xerr=sub["cv_oa_std_pct"],
            fmt=mkr, color=col, markersize=8, capsize=4, elinewidth=1.6, label=f"Tahun {yr}",
        )
        for i, v in enumerate(sub["cv_oa_mean_pct"]):
            axes[1].text(v + sub["cv_oa_std_pct"].iloc[i] + 0.5, i + shift, f"{v:.1f}%", va="center", fontsize=8.0, color=col)
    axes[1].set_yticks(y_m)
    axes[1].set_yticklabels(m_order, fontsize=9.3)
    axes[1].set_xlim(62, 100)
    axes[1].set_xlabel("Overall Accuracy 5-Fold Spatial CV (mean ± std, %)", fontsize=9.8)
    axes[1].set_title("(b) Perbandingan 4 Model (Outer Fold Identik)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    axes[1].legend(loc="lower left", fontsize=9)

    fig.suptitle("Evaluasi Ablasi Fitur & Perbandingan Algoritma (Dot Plot mean ± std Antar-Fold)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(config.OUTPUT_MAPS / "ku_ablation_and_models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Perbarui Gambar Peta Konversi (zero-shift)
    with rasterio.open(config.KU_LULC_2018) as s18, rasterio.open(config.KU_LULC_2026) as s26, rasterio.open(config.KU_CONVERSION_MULTICLASS) as smc:
        l18 = s18.read(1)
        l26 = s26.read(1)
        mc = smc.read(1)
        meta = s18.meta.copy()
    ku_utm = gpd.read_file(config.KUTA_UTARA_BOUNDARY).to_crs(meta["crs"])
    left, bottom, right, top = rasterio.transform.array_bounds(meta["height"], meta["width"], meta["transform"])
    extent = [left, right, bottom, top]
    common_valid = (l18 > 0) & (l26 > 0)

    change_map = np.zeros_like(l18, dtype=np.uint8)
    change_map[common_valid] = 1
    change_map[common_valid & (l18 == 1) & (l26 == 1)] = 2
    change_map[mc == 2] = 3
    change_map[mc == 1] = 4

    cmap_chg = ListedColormap(["#ffffff", "#e6e6e6", "#4daf4a", "#ff9800", "#d50000"])
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    ax.imshow(np.ma.masked_where(change_map == 0, change_map), cmap=cmap_chg, vmin=0, vmax=4, extent=extent, interpolation="nearest")
    ku_utm.boundary.plot(ax=ax, edgecolor="#111111", linewidth=1.3)
    ax.set_title("Peta Perubahan Tutupan Lahan Sawah (2018–2026)\nKecamatan Kuta Utara (Opening 2×2 Bebas Pergeseran + CCA ≥ 5 px)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Easting UTM 50S (m)", fontsize=10)
    ax.set_ylabel("Northing UTM 50S (m)", fontsize=10)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.1f}k"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5, color="#555555")
    ax.annotate("U", xy=(0.10, 0.93), xytext=(0.10, 0.84), xycoords="axes fraction", ha="center", va="center",
                fontsize=11, fontweight="bold", arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#111111"))
    x0 = extent[0] + 0.06 * (extent[1] - extent[0])
    y0 = extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x0, x0 + 2000], [y0, y0], color="#111111", linewidth=3.0)
    ax.plot([x0, x0], [y0 - 60, y0 + 60], color="#111111", linewidth=1.8)
    ax.plot([x0 + 2000, x0 + 2000], [y0 - 60, y0 + 60], color="#111111", linewidth=1.8)
    ax.text(x0 + 1000, y0 + 130, "2 km", ha="center", va="bottom", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

    handles_chg = [
        Patch(facecolor="#d50000", label="Sawah -> Lahan Terbangun (Indikatif Peta: 100,20 Ha)"),
        Patch(facecolor="#ff9800", label="Sawah -> Lahan Terbuka & Semak (Indikatif Peta: 119,26 Ha)"),
        Patch(facecolor="#4daf4a", label="Sawah Bertahan (247,48 Ha)"),
        Patch(facecolor="#e6e6e6", label="Non-Sawah / Tutupan Tetap Lainnya"),
    ]
    fig.legend(handles=handles_chg, loc="lower center", ncol=2, fontsize=8.4, frameon=True, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.08, 1, 0.98])
    fig.savefig(config.OUTPUT_MAPS / "ku_conversion_map.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [OK] 3 gambar publikasi 300 DPI diperbarui di output/maps/")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gv, area_by_sid = run_part_a_validation()
    df_models, df_ab, df_imp = run_parts_b_c()
    run_part_d_morphology_sensitivity(gv, area_by_sid)
    run_part_e_matrix_and_metadata()
    run_part_f_plots(df_models, df_ab, df_imp)
    print("\n[SELESAI] Seluruh eksperimen revisi SINTA 2 berhasil dijalankan!")


if __name__ == "__main__":
    main()
