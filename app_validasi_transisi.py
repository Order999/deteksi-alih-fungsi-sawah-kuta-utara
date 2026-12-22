r"""
=============================================================================
Aplikasi Validasi Titik Transisi Independen (2018 vs 2026) — Kec. Kuta Utara
=============================================================================
Dirancang untuk validasi peta perubahan Random Forest + Morfologi (Olofsson et al., 2014):
  1. Memeriksa 190 titik uji independen berurutan dengan tombol Next / Prev
     pada DualMap Sinkron (Kiri = 2018, Kanan = 2026).
  2. Warna titik: Hijau (#00E676) = Sudah Valid, Oranye (#FF5722) = Belum,
     Abu-abu (#9e9e9e) = Ditolak, Cincin Kuning = Titik Sedang Diperiksa.
  3. Otomatis mencatat sumber & tanggal basemap referensi 2018 dan 2026 per titik
     (mendukung uji sensitivitas bukti sezaman vs arsip alternatif).
  4. Mode Blind secara default (menyembunyikan prediksi peta selama validasi).
  5. Menghitung langsung Confusion Matrix Transisi dan Estimasi Luas Terkoreksi Galat
     ± Margin of Error 95% (Olofsson et al., 2014).

Cara pakai:
    streamlit run app_validasi_transisi.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config

import folium
from folium import plugins
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Validasi Transisi Independen — Kuta Utara (2018 vs 2026)",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASS_OPTIONS = sorted(config.KU_LULC_CLASSES.keys())

BASEMAP_2018_OPTIONS = [
    (
        "ESRI Wayback 2020-05-20 (Sub-Meter Bebas Awan, ~0.3-0.6 m)",
        config.WAYBACK_2020_CLEAR_URL,
        "Esri Wayback 2020-05-20",
        "ESRI Wayback (~0.3-0.6 m)",
        "2020-05-20",
    ),
    (
        "EOX Sentinel-2 Cloudless 2018 (Sezaman 2018, 10 m)",
        config.EOX_S2_CLOUDLESS_2018_URL,
        "EOX Sentinel-2 Cloudless 2018",
        "EOX Sentinel-2 Cloudless (10 m)",
        "2018-komposit",
    ),
    (
        "ESRI Wayback 2017-01-11 (Bebas Awan Barat Laut, ~0.3-0.6 m)",
        config.WAYBACK_2017_URL,
        "Esri Wayback 2017-01-11",
        "ESRI Wayback (~0.3-0.6 m)",
        "2017-01-11",
    ),
    (
        "ESRI Wayback 2018-12-14 (Sezaman 2018, Ada Awan, ~0.3-0.6 m)",
        config.WAYBACK_2018_URL,
        "Esri Wayback 2018-12-14",
        "ESRI Wayback (~0.3-0.6 m)",
        "2018-12-14",
    ),
]

BASEMAP_2026_OPTIONS = [
    (
        "ESRI Wayback 2026-11-18 (Sub-Meter 2026, ~0.3-0.6 m)",
        config.WAYBACK_2026_URL,
        "Esri Wayback 2026-11-18",
        "ESRI Wayback (~0.3-0.6 m)",
        "2026-11-18",
    ),
    (
        "ESRI World Imagery Terbaru (~0.3-0.6 m)",
        config.ESRI_IMAGERY_URL,
        "Esri World Imagery",
        "ESRI World Imagery (~0.3-0.6 m)",
        "2026-terbaru",
    ),
]

TARGET_LABELS = [
    "Sawah Bertahan",
    "Sawah -> Lahan Terbangun",
    "Sawah -> Lahan Terbuka & Semak",
    "Lainnya / Non-Konversi",
]


def derive_transition_label(c18, c26):
    """Petakan pasangan kelas (2018, 2026) ke 4 kategori transisi utama Olofsson."""
    c18, c26 = int(c18), int(c26)
    if c18 == 1 and c26 == 1:
        return "Sawah Bertahan"
    if c18 == 1 and c26 == 3:
        return "Sawah -> Lahan Terbangun"
    if c18 == 1 and c26 == 4:
        return "Sawah -> Lahan Terbuka & Semak"
    return "Lainnya / Non-Konversi"


def derive_map_target_label(map_c18, map_c26, map_mc):
    """Petakan label peta hasil penyaringan (Opening 2x2 + CCA >= 5 px) ke 4 kategori target."""
    if int(map_mc) == 1:
        return "Sawah -> Lahan Terbangun"
    if int(map_mc) == 2:
        return "Sawah -> Lahan Terbuka & Semak"
    if int(map_c18) == 1 and int(map_c26) == 1:
        return "Sawah Bertahan"
    return "Lainnya / Non-Konversi"


@st.cache_data
def load_ku_boundary():
    if config.KUTA_UTARA_BOUNDARY.exists():
        return gpd.read_file(config.KUTA_UTARA_BOUNDARY).to_crs(epsg=4326)
    return None


def load_val_gdf():
    path = config.KU_TRANSITION_VAL_SAMPLES
    if not path.exists():
        return None
    gdf = gpd.read_file(path).to_crs(epsg=4326)
    for col, default in [
        ("status_validasi", "Belum"),
        ("alasan_tolak", ""),
        ("sumber_ref_2018", ""),
        ("tanggal_ref_2018", ""),
        ("sumber_ref_2026", ""),
        ("tanggal_ref_2026", ""),
        ("keyakinan", "Tinggi"),
        ("catatan", ""),
        ("ref_transition", ""),
    ]:
        if col not in gdf.columns:
            gdf[col] = default
        else:
            gdf[col] = gdf[col].fillna(default)
    for col in ["ref_class_2018", "ref_class_2026"]:
        if col not in gdf.columns:
            gdf[col] = 0
        else:
            gdf[col] = gdf[col].fillna(0).astype(int)
    return gdf.sort_values("val_id").reset_index(drop=True)


def save_val_gdf(gdf):
    path = config.KU_TRANSITION_VAL_SAMPLES
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")


def find_next_index(gdf, cur_idx, skip_valid=True, direction=1, include_cloud_rejected=False):
    n = len(gdf)
    if n == 0:
        return 0
    step = 1 if direction >= 0 else -1
    i = cur_idx + step
    while 0 <= i < n:
        r_i = gdf.iloc[i]
        st_val = str(r_i["status_validasi"])
        is_cloud_rej = (st_val == "Ditolak") and (str(r_i["alasan_tolak"]) == "Tertutup Awan 2018")
        if not skip_valid:
            if st_val != "Ditolak" or (include_cloud_rejected and is_cloud_rej):
                return i
        else:
            if st_val == "Belum" or (include_cloud_rejected and is_cloud_rej):
                return i
        i += step
    return cur_idx


def add_points_to_map(m, gdf, active_vid, show_rejected=False):
    fg_belum = folium.FeatureGroup(name="Belum Divalidasi (Oranye)")
    fg_valid = folium.FeatureGroup(name="Sudah Valid (Hijau)")
    fg_rej = folium.FeatureGroup(name="Ditolak (Abu-abu)")

    for _, r in gdf.iterrows():
        st_val = str(r["status_validasi"])
        if st_val == "Ditolak" and not show_rejected:
            continue
        vid = int(r["val_id"])
        lat_p, lon_p = float(r.geometry.y), float(r.geometry.x)
        tip = f"Titik #{vid} | Status: {st_val}"
        if st_val == "Valid":
            tip += f" | Aktual: {r['ref_transition']}"

        if st_val == "Valid":
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=6,
                color="#006400",
                weight=1.5,
                fill=True,
                fill_color="#00E676",
                fill_opacity=0.90,
                tooltip=tip,
            ).add_to(fg_valid)
        elif st_val == "Ditolak":
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=4,
                color="#555555",
                weight=1,
                fill=True,
                fill_color="#9e9e9e",
                fill_opacity=0.65,
                tooltip=tip,
            ).add_to(fg_rej)
        else:
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=6,
                color="#8B0000",
                weight=1.5,
                fill=True,
                fill_color="#FF5722",
                fill_opacity=0.90,
                tooltip=tip,
            ).add_to(fg_belum)

        if vid == active_vid:
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=15,
                color="#FFFF00",
                weight=3,
                fill=False,
                tooltip=f"SEDANG DIPERIKSA: Titik #{vid}",
            ).add_to(m)

    fg_belum.add_to(m)
    fg_valid.add_to(m)
    if show_rejected:
        fg_rej.add_to(m)


def compute_olofsson_summary(gdf):
    """
    Hitung matriks konfusi & estimator area terkoreksi galat secara tepat per
    masing-masing 8 strata (Stehman, 2014; Olofsson et al., 2014):
        p_ij = sum_{h: m(h)=i} W_h * (n_{h,j} / n_h)
        Var(p_.j) = sum_{h=1}^{8} W_h^2 * p_hat_{hj} * (1 - p_hat_{hj}) / (n_h - 1)
    """
    gv = gdf[gdf["status_validasi"] == "Valid"].copy()
    if gv.empty:
        return None

    gv["map_target"] = [
        derive_map_target_label(r["map_class_2018"], r["map_class_2026"], r["map_mc"])
        for _, r in gv.iterrows()
    ]
    gv["ref_target"] = [
        derive_transition_label(r["ref_class_2018"], r["ref_class_2026"])
        for _, r in gv.iterrows()
    ]

    if config.KU_TRANSITION_STRATA_CSV.exists():
        st_csv = pd.read_csv(config.KU_TRANSITION_STRATA_CSV)
        total_area_ha = float(st_csv["area_ha"].sum())
        area_by_sid = dict(zip(st_csv["stratum_id"].astype(int), st_csv["area_ha"].astype(float)))
    else:
        strata_df = gdf[["stratum_id", "stratum_area_ha"]].drop_duplicates("stratum_id")
        total_area_ha = float(strata_df["stratum_area_ha"].sum())
        area_by_sid = dict(zip(strata_df["stratum_id"].astype(int), strata_df["stratum_area_ha"].astype(float)))

    map_for_stratum = {
        1: "Sawah Bertahan",
        2: "Sawah -> Lahan Terbangun",
        3: "Sawah -> Lahan Terbuka & Semak",
        4: "Lainnya / Non-Konversi",
        5: "Lainnya / Non-Konversi",
        6: "Lainnya / Non-Konversi",
        7: "Lainnya / Non-Konversi",
        8: "Lainnya / Non-Konversi",
    }

    map_areas = {lbl: 0.0 for lbl in TARGET_LABELS}
    for sid, a_ha in area_by_sid.items():
        map_areas[map_for_stratum[sid]] += float(a_ha)

    # Matriks jumlah sampel mentah (baris = kategori peta, kolom = kategori referensi)
    cm_cnt = pd.DataFrame(0, index=TARGET_LABELS, columns=TARGET_LABELS, dtype=int)
    for _, r in gv.iterrows():
        cm_cnt.loc[r["map_target"], r["ref_target"]] += 1

    # Matriks proporsi area p_ij menggunakan bobot W_h masing-masing 8 strata
    p_mat = pd.DataFrame(0.0, index=TARGET_LABELS, columns=TARGET_LABELS)
    stratum_detail_rows = []
    for sid in sorted(area_by_sid.keys()):
        wh = float(area_by_sid[sid]) / max(total_area_ha, 1e-6)
        sub = gv[gv["stratum_id"].astype(int) == sid]
        nh = int(len(sub))
        mi = map_for_stratum[sid]
        match_pct = (100.0 * (sub["map_target"] == sub["ref_target"]).mean()) if nh > 0 else 0.0
        sname = gdf.loc[gdf["stratum_id"].astype(int) == sid, "stratum_name"].iloc[0]
        stratum_detail_rows.append({
            "Stratum": f"S{sid}: {sname}",
            "Luas (Ha)": round(float(area_by_sid[sid]), 2),
            "Bobot W_h": round(wh, 4),
            "n Valid": nh,
            "Cocok (%)": round(float(match_pct), 1),
        })
        if nh > 0:
            for j in TARGET_LABELS:
                p_mat.loc[mi, j] += wh * (float((sub["ref_target"] == j).sum()) / nh)

    oa_est = float(np.trace(p_mat.values))
    est_rows = []
    for lbl in TARGET_LABELS:
        n_i = int(cm_cnt.loc[lbl].sum())
        p_ii = float(p_mat.loc[lbl, lbl])
        p_row = float(p_mat.loc[lbl].sum())
        p_col = float(p_mat[lbl].sum())
        ua = (p_ii / p_row) if p_row > 0 else 0.0
        pa = (p_ii / p_col) if p_col > 0 else 0.0

        # Variansi Stehman (2014) / Olofsson (2014) per masing-masing 8 strata
        se_p_col_sq = 0.0
        for sid in sorted(area_by_sid.keys()):
            wh = float(area_by_sid[sid]) / max(total_area_ha, 1e-6)
            sub = gv[gv["stratum_id"].astype(int) == sid]
            nh = int(len(sub))
            if nh > 1:
                p_hat_hj = float((sub["ref_target"] == lbl).sum()) / nh
                se_p_col_sq += (wh ** 2) * (p_hat_hj * (1.0 - p_hat_hj)) / (nh - 1)

        se_area_ha = total_area_ha * math.sqrt(max(se_p_col_sq, 0.0))
        est_area_ha = total_area_ha * p_col
        ci95_ha = 1.96 * se_area_ha

        est_rows.append({
            "Kategori Transisi": lbl,
            "Sampel Peta (n_i)": n_i,
            "Sampel Ref (n_+j)": int(cm_cnt[lbl].sum()),
            "Luas Peta (Ha)": round(map_areas[lbl], 2),
            "Luas Terkoreksi Olofsson (Ha)": round(est_area_ha, 2),
            "± Margin 95% CI (Ha)": round(ci95_ha, 2),
            "User's Acc (%)": round(ua * 100, 2),
            "Producer's Acc (%)": round(pa * 100, 2),
        })

    return {
        "n_valid": int(len(gv)),
        "cm_counts": cm_cnt,
        "p_matrix": p_mat,
        "oa_olofsson_pct": round(oa_est * 100, 2),
        "est_df": pd.DataFrame(est_rows),
        "stratum_df": pd.DataFrame(stratum_detail_rows),
    }


# -------------------------------------------------------------
# SIDEBAR & STATE INITIALIZATION
# -------------------------------------------------------------
st.sidebar.title("Validasi Transisi Kuta Utara")
st.sidebar.caption("190 Titik Independen (Olofsson et al., 2014)")
st.sidebar.markdown("---")

if "val_trans_gdf" not in st.session_state or st.session_state["val_trans_gdf"] is None:
    st.session_state["val_trans_gdf"] = load_val_gdf()

gdf = st.session_state["val_trans_gdf"]
ku_boundary = load_ku_boundary()

if gdf is None or gdf.empty:
    st.error("File `data/validation/kuta_utara_transition_validation.geojson` belum tersedia. Jalankan `python scripts/14_generate_transition_validation_samples.py`.")
    st.stop()

if "val_trans_idx" not in st.session_state:
    belum_idx = gdf.index[gdf["status_validasi"] == "Belum"].tolist()
    st.session_state["val_trans_idx"] = belum_idx[0] if belum_idx else 0

blind_mode = st.sidebar.checkbox("Mode Blind (Sembunyikan kelas peta)", value=True)
skip_valid_on_next = st.sidebar.checkbox("Lewati titik yang sudah Valid saat Next", value=True)
include_cloud_rej = st.sidebar.checkbox("Sertakan titik Ditolak Awan saat Next", value=False)
show_rejected_pts = st.sidebar.checkbox("Tampilkan titik Ditolak di peta", value=False)
zoom_val = st.sidebar.slider("Zoom DualMap Validasi:", min_value=15, max_value=19, value=18)

st.sidebar.markdown("---")
bm18_labels = [x[0] for x in BASEMAP_2018_OPTIONS]
sel_bm18_lbl = st.sidebar.selectbox(
    "Basemap Kiri (2018):",
    options=bm18_labels,
    index=0,
    help="Default bebas awan: ESRI Wayback 2020-05-20. Untuk bukti sezaman 2018 bebas awan, bisa ganti ke EOX Sentinel-2 Cloudless 2018 atau ESRI 2017-01-11; sumber & tanggal aktif otomatis tersimpan saat klik Simpan.",
)
bm26_labels = [x[0] for x in BASEMAP_2026_OPTIONS]
sel_bm26_lbl = st.sidebar.selectbox("Basemap Kanan (2026):", options=bm26_labels, index=0)

bm18_entry = [x for x in BASEMAP_2018_OPTIONS if x[0] == sel_bm18_lbl][0]
bm26_entry = [x for x in BASEMAP_2026_OPTIONS if x[0] == sel_bm26_lbl][0]

st.sidebar.markdown("---")
st.sidebar.subheader("Progres Validasi Transisi")
n_total = len(gdf)
n_valid = int((gdf["status_validasi"] == "Valid").sum())
n_belum = int((gdf["status_validasi"] == "Belum").sum())
n_rej = int((gdf["status_validasi"] == "Ditolak").sum())
n_checked = n_valid + n_rej

st.sidebar.progress(n_checked / max(n_total, 1))
st.sidebar.write(f"**Selesai Dicek:** {n_checked} / {n_total} titik")
st.sidebar.markdown(f"- 🟢 **Valid:** {n_valid}\n- 🟠 **Belum:** {n_belum}\n- ⚪ **Ditolak:** {n_rej}")

if st.sidebar.button("Lompat ke Titik Belum Divalidasi", use_container_width=True):
    rem = gdf.index[gdf["status_validasi"] == "Belum"].tolist()
    if rem:
        st.session_state["val_trans_idx"] = rem[0]
        st.rerun()
    else:
        st.sidebar.success("Seluruh titik transisi sudah diperiksa!")

n_cloud_rej = int(((gdf["status_validasi"] == "Ditolak") & (gdf["alasan_tolak"] == "Tertutup Awan 2018")).sum())
if st.sidebar.button(f"☁️ Lompat ke Titik Ditolak Awan ({n_cloud_rej})", use_container_width=True):
    crem = gdf.index[(gdf["status_validasi"] == "Ditolak") & (gdf["alasan_tolak"] == "Tertutup Awan 2018")].tolist()
    if crem:
        st.session_state["val_trans_idx"] = crem[0]
        st.rerun()
    else:
        st.sidebar.success("Tidak ada titik berstatus Ditolak Awan.")

st.sidebar.markdown("---")
val_file = config.KU_TRANSITION_VAL_SAMPLES
if val_file.exists():
    with open(val_file, "rb") as f:
        st.sidebar.download_button(
            label="Unduh Hasil Validasi (.geojson)",
            data=f.read(),
            file_name=val_file.name,
            mime="application/geo+json",
            use_container_width=True,
        )

# -------------------------------------------------------------
# HEADER & 3 TAB
# -------------------------------------------------------------
st.title("Validasi Titik Transisi Independen — Kecamatan Kuta Utara (2018 vs 2026)")
st.caption(
    "Kiri = Referensi 2018 | Kanan = Referensi 2026 | 🟢 Hijau = Sudah Valid | 🟠 Oranye = Belum | 🟡 Cincin Kuning = Titik Sedang Diperiksa"
)

tab_val, tab_olof, tab_tbl = st.tabs([
    "Validasi Transisi Berurutan (Next)",
    "Rekap & Estimasi Olofsson (2014)",
    "Tabel Seluruh Titik",
])

with tab_val:
    idx = int(np.clip(st.session_state["val_trans_idx"], 0, len(gdf) - 1))
    row = gdf.iloc[idx]
    vid = int(row["val_id"])
    cur_status = str(row["status_validasi"])
    lat = float(row.geometry.y)
    lon = float(row.geometry.x)

    # Bar Navigasi Atas
    n1, n2, n3, n4 = st.columns([1.0, 2.4, 2.2, 1.0])
    with n1:
        if st.button("Prev", use_container_width=True):
            st.session_state["val_trans_idx"] = find_next_index(
                gdf, idx, skip_valid=False, direction=-1, include_cloud_rejected=include_cloud_rej
            )
            st.rerun()
    with n2:
        def _fmt_opt(v_id):
            r_s = gdf[gdf["val_id"] == v_id].iloc[0]
            icon = "🟢" if r_s["status_validasi"] == "Valid" else ("⚪" if r_s["status_validasi"] == "Ditolak" else "🟠")
            tail = f" | {r_s['ref_transition']}" if r_s["status_validasi"] == "Valid" else ""
            return f"{icon} Titik #{int(v_id)}{tail}"

        chosen_vid = st.selectbox(
            "Pilih Titik:",
            options=gdf["val_id"].tolist(),
            index=idx,
            format_func=_fmt_opt,
            label_visibility="collapsed",
        )
        if chosen_vid != vid:
            st.session_state["val_trans_idx"] = int(gdf.index[gdf["val_id"] == chosen_vid][0])
            st.rerun()
    with n3:
        badge = "🟢 Valid" if cur_status == "Valid" else ("⚪ Ditolak" if cur_status == "Ditolak" else "🟠 Belum")
        st.info(f"**Titik #{vid}** ({idx+1}/{n_total}) | Status: {badge}")
    with n4:
        if st.button("Next", use_container_width=True, type="primary"):
            nxt = find_next_index(
                gdf, idx, skip_valid=skip_valid_on_next, direction=1, include_cloud_rejected=include_cloud_rej
            )
            if nxt == idx and skip_valid_on_next:
                mask_rem = gdf["status_validasi"] == "Belum"
                if include_cloud_rej:
                    mask_rem = mask_rem | ((gdf["status_validasi"] == "Ditolak") & (gdf["alasan_tolak"] == "Tertutup Awan 2018"))
                rem = gdf.index[mask_rem].tolist()
                nxt = rem[0] if rem else min(idx + 1, len(gdf) - 1)
            st.session_state["val_trans_idx"] = nxt
            st.rerun()

    col_map, col_act = st.columns([2.8, 1.0])

    with col_map:
        hl, hr = st.columns(2)
        with hl:
            st.markdown(
                f"<div style='background:#1f4e78;color:white;padding:5px 10px;border-radius:5px;text-align:center;font-weight:bold;'>"
                f"KIRI (2018): {bm18_entry[2]}"
                f"</div>",
                unsafe_allow_html=True,
            )
        with hr:
            st.markdown(
                f"<div style='background:#8b1a1a;color:white;padding:5px 10px;border-radius:5px;text-align:center;font-weight:bold;'>"
                f"KANAN (2026): {bm26_entry[2]}"
                f"</div>",
                unsafe_allow_html=True,
            )

        dm = plugins.DualMap(location=[lat, lon], zoom_start=zoom_val, tiles=None)
        # Tambahkan semua basemap 2018 (yang tidak dipilih show=False, lalu yang dipilih terakhir show=True)
        for entry in BASEMAP_2018_OPTIONS:
            if entry[0] != bm18_entry[0]:
                folium.TileLayer(
                    tiles=entry[1], attr=entry[2], name=entry[2], max_zoom=19, overlay=False, control=True, show=False
                ).add_to(dm.m1)
        folium.TileLayer(
            tiles=bm18_entry[1], attr=bm18_entry[2], name=bm18_entry[2], max_zoom=19, overlay=False, control=True, show=True
        ).add_to(dm.m1)
        folium.TileLayer(tiles=bm26_entry[1], attr=bm26_entry[2], name=bm26_entry[2], max_zoom=19, control=False).add_to(dm.m2)

        for target_m in (dm.m1, dm.m2):
            if ku_boundary is not None:
                folium.GeoJson(
                    ku_boundary,
                    name="Batas Kec. Kuta Utara",
                    style_function=lambda feat: {"fill": False, "color": "#FFD700", "weight": 2.5, "dashArray": "6,4"},
                ).add_to(target_m)
            add_points_to_map(target_m, gdf, active_vid=vid, show_rejected=show_rejected_pts)

        folium.LayerControl(position="topright").add_to(dm.m1)
        components.html(dm._repr_html_(), height=680)

    with col_act:
        st.markdown(f"### Penilaian Visual (Titik #{vid})")
        st.write(f"**Koordinat:** `{lat:.6f}, {lon:.6f}`")
        if not blind_mode:
            m18 = config.KU_LULC_CLASSES.get(int(row["map_class_2018"]), "-")
            m26 = config.KU_LULC_CLASSES.get(int(row["map_class_2026"]), "-")
            st.warning(f"**Stratum S{int(row['stratum_id'])}:** {row['stratum_name']}\n\n**Peta:** `{m18}` → `{m26}`")

        def _cls_idx(val_cid):
            return CLASS_OPTIONS.index(int(val_cid)) if int(val_cid) in CLASS_OPTIONS else 0

        def_18 = int(row["ref_class_2018"]) if int(row["ref_class_2018"]) in CLASS_OPTIONS else 1
        def_26 = int(row["ref_class_2026"]) if int(row["ref_class_2026"]) in CLASS_OPTIONS else 1

        ref_18 = st.radio(
            "Kelas Aktual Tahun 2018 (Kiri):",
            options=CLASS_OPTIONS,
            index=_cls_idx(def_18),
            format_func=lambda k: f"{k}. {config.KU_LULC_CLASSES[k]}",
            key=f"r18_{vid}",
        )
        ref_26 = st.radio(
            "Kelas Aktual Tahun 2026 (Kanan):",
            options=CLASS_OPTIONS,
            index=_cls_idx(def_26),
            format_func=lambda k: f"{k}. {config.KU_LULC_CLASSES[k]}",
            key=f"r26_{vid}",
        )

        trans_lbl = derive_transition_label(ref_18, ref_26)
        st.info(f"**Kategori Transisi:**\n`{trans_lbl}`")

        conf_opts = ["Tinggi", "Sedang", "Rendah"]
        cur_conf = str(row["keyakinan"]) if str(row["keyakinan"]) in conf_opts else "Tinggi"
        keyakinan = st.selectbox("Tingkat Keyakinan:", conf_opts, index=conf_opts.index(cur_conf), key=f"conf_{vid}")
        catatan = st.text_input("Catatan (opsional):", value=str(row["catatan"]), key=f"note_{vid}")

        def _commit_and_next(new_status, alasan_tolak=""):
            st.session_state["val_trans_gdf"].at[idx, "ref_class_2018"] = int(ref_18)
            st.session_state["val_trans_gdf"].at[idx, "ref_class_2026"] = int(ref_26)
            st.session_state["val_trans_gdf"].at[idx, "ref_transition"] = derive_transition_label(ref_18, ref_26) if new_status == "Valid" else ""
            st.session_state["val_trans_gdf"].at[idx, "status_validasi"] = new_status
            st.session_state["val_trans_gdf"].at[idx, "alasan_tolak"] = alasan_tolak
            st.session_state["val_trans_gdf"].at[idx, "sumber_ref_2018"] = bm18_entry[3]
            st.session_state["val_trans_gdf"].at[idx, "tanggal_ref_2018"] = bm18_entry[4]
            st.session_state["val_trans_gdf"].at[idx, "sumber_ref_2026"] = bm26_entry[3]
            st.session_state["val_trans_gdf"].at[idx, "tanggal_ref_2026"] = bm26_entry[4]
            st.session_state["val_trans_gdf"].at[idx, "keyakinan"] = keyakinan
            st.session_state["val_trans_gdf"].at[idx, "catatan"] = catatan
            save_val_gdf(st.session_state["val_trans_gdf"])

            cur_gdf = st.session_state["val_trans_gdf"]
            nxt = find_next_index(
                cur_gdf, idx, skip_valid=skip_valid_on_next, direction=1, include_cloud_rejected=include_cloud_rej
            )
            if nxt == idx and skip_valid_on_next:
                mask_rem = cur_gdf["status_validasi"] == "Belum"
                if include_cloud_rej:
                    mask_rem = mask_rem | ((cur_gdf["status_validasi"] == "Ditolak") & (cur_gdf["alasan_tolak"] == "Tertutup Awan 2018"))
                rem = cur_gdf.index[mask_rem].tolist()
                nxt = rem[0] if rem else min(idx + 1, len(cur_gdf) - 1)
            st.session_state["val_trans_idx"] = nxt
            st.rerun()

        if st.button("Simpan Valid & Next", use_container_width=True, type="primary"):
            _commit_and_next("Valid")

        st.markdown("---")
        alasan_opts = ["Tertutup Awan 2018", "Piksel Campuran / Tepi", "Objek Ambigu", "Lainnya"]
        alasan_sel = st.selectbox("Alasan jika ditolak:", alasan_opts, key=f"rej_reason_{vid}")
        if st.button("Tolak Titik Ini & Next", use_container_width=True):
            _commit_and_next("Ditolak", alasan_tolak=alasan_sel)

with tab_olof:
    st.subheader("Rekap Progres per Stratum & Estimasi Olofsson et al. (2014)")
    prog_rows = []
    for sid in sorted(gdf["stratum_id"].unique()):
        sub = gdf[gdf["stratum_id"] == sid]
        prog_rows.append({
            "Stratum": f"S{int(sid)}: {sub['stratum_name'].iloc[0]}",
            "Luas Peta (Ha)": float(sub["stratum_area_ha"].iloc[0]),
            "Target n": len(sub),
            "Valid": int((sub["status_validasi"] == "Valid").sum()),
            "Belum": int((sub["status_validasi"] == "Belum").sum()),
            "Ditolak": int((sub["status_validasi"] == "Ditolak").sum()),
        })
    st.dataframe(pd.DataFrame(prog_rows), use_container_width=True, hide_index=True)

    olof = compute_olofsson_summary(gdf)
    if olof is None:
        st.info("Belum ada titik berstatus **Valid**. Mulai validasi pada tab pertama untuk melihat matriks konfusi & estimasi luas Olofsson (2014).")
    else:
        st.markdown("---")
        st.metric("Overall Accuracy Transisi (Terbobot 8-Strata / Stehman-Olofsson)", f"{olof['oa_olofsson_pct']:.2f}%", delta=f"Berdasarkan {olof['n_valid']} titik Valid", delta_color="off")

        c_o1, c_o2 = st.columns([1.0, 1.35])
        with c_o1:
            st.markdown("#### Confusion Matrix Sampel (Baris = Peta, Kolom = Referensi)")
            st.dataframe(olof["cm_counts"], use_container_width=True)
        with c_o2:
            st.markdown("#### Estimasi Luas Terkoreksi Galat ± 95% CI (Olofsson/Stehman, 2014)")
            st.dataframe(olof["est_df"], use_container_width=True, hide_index=True)

        st.markdown("#### Rincian Ketepatan per 8 Strata")
        st.dataframe(olof["stratum_df"], use_container_width=True, hide_index=True)

        st.markdown("#### Distribusi Sumber & Tanggal Referensi 2018 (Titik Valid)")
        src_counts = (
            gdf[gdf["status_validasi"] == "Valid"]
            .groupby(["sumber_ref_2018", "tanggal_ref_2018"])
            .size()
            .reset_index(name="jumlah_titik")
        )
        st.dataframe(src_counts, use_container_width=True, hide_index=True)

with tab_tbl:
    st.subheader("Daftar Seluruh Titik Validasi Transisi")
    f1, f2 = st.columns(2)
    with f1:
        f_stat = st.multiselect("Filter Status:", ["Valid", "Belum", "Ditolak"], default=["Valid", "Belum", "Ditolak"])
    with f2:
        f_show_map = st.checkbox("Tampilkan kolom prediksi peta (non-blind)", value=not blind_mode)

    df_v = gdf[gdf["status_validasi"].isin(f_stat)].copy()
    df_v["lat"] = df_v.geometry.y.round(6)
    df_v["lon"] = df_v.geometry.x.round(6)
    cols = ["val_id", "status_validasi", "ref_class_2018", "ref_class_2026", "ref_transition", "sumber_ref_2018", "tanggal_ref_2018", "alasan_tolak", "keyakinan", "lat", "lon", "catatan"]
    if f_show_map:
        cols = ["val_id", "stratum_id", "stratum_name", "map_class_2018", "map_class_2026", "map_mc", "pred_rulebased"] + cols[1:]
    st.dataframe(df_v[cols], use_container_width=True, height=500, hide_index=True)
