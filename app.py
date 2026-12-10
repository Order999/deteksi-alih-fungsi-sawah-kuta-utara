r"""
=============================================================================
Dashboard Interaktif Alih Fungsi Lahan Sawah — Kecamatan Kuta Utara (2018–2026)
Hybrid Pengolahan Citra Digital (PCD) + Random Forest 4 Kelas (Offline Viewer)
=============================================================================
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config

import folium
from folium import plugins
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Dashboard Kuta Utara — Hybrid PCD & Random Forest",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _read_csv_safe(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_ku_statistics():
    return {
        "final": _read_csv_safe(config.KU_FINAL_STATS_CSV),
        "trans": _read_csv_safe(config.KU_TRANSITION_CSV),
        "acc": _read_csv_safe(config.KU_ACCURACY_CSV),
        "pcls": _read_csv_safe(config.KU_PER_CLASS_CSV),
        "imp": _read_csv_safe(config.KU_FEATURE_IMP_CSV),
        "ablation": _read_csv_safe(config.KU_ABLATION_CSV),
        "comp": _read_csv_safe(config.KU_MODEL_COMP_CSV),
        "rb": _read_csv_safe(config.KU_RULEBASED_VS_RF_CSV),
    }


@st.cache_data
def load_ku_geodata():
    bnd = gpd.read_file(config.KUTA_UTARA_BOUNDARY).to_crs(epsg=4326) if config.KUTA_UTARA_BOUNDARY.exists() else None
    poly = gpd.read_file(config.KU_CONVERSION_POLYGONS).to_crs(epsg=4326) if config.KU_CONVERSION_POLYGONS.exists() else None

    s18 = None
    if config.KU_SAMPLES_2018.exists():
        g18 = gpd.read_file(config.KU_SAMPLES_2018).to_crs(epsg=4326)
        s18 = g18[g18["status_validasi"] == "Valid"].copy()

    s26 = None
    if config.KU_SAMPLES_2026.exists():
        g26 = gpd.read_file(config.KU_SAMPLES_2026).to_crs(epsg=4326)
        s26 = g26[g26["status_validasi"] == "Valid"].copy()

    return bnd, poly, s18, s26


def _get_stat_val(df_final, metric_name, default=0.0):
    if df_final is None or df_final.empty:
        return default
    sub = df_final[df_final["metrik"] == metric_name]
    if sub.empty:
        return default
    return float(sub["nilai"].iloc[0])


stats = load_ku_statistics()
gdf_bnd, gdf_poly, gdf_s18, gdf_s26 = load_ku_geodata()

df_final = stats["final"]
df_trans = stats["trans"]
df_acc = stats["acc"]
df_pcls = stats["pcls"]
df_imp = stats["imp"]
df_ab = stats["ablation"]
df_comp = stats["comp"]
df_rb = stats["rb"]

BASEMAP_2018_OPTIONS = {
    "ESRI Wayback 2020-05-20 (Sub-Meter Bebas Awan)": (config.WAYBACK_2020_CLEAR_URL, "Esri Wayback 2020-05-20"),
    "EOX Sentinel-2 Cloudless 2018 (100% Bebas Awan)": (config.EOX_S2_CLOUDLESS_2018_URL, "EOX Sentinel-2 Cloudless 2018"),
    "ESRI Wayback 2017-01-11 (Bebas Awan Barat Laut)": (config.WAYBACK_2017_URL, "Esri Wayback 2017-01-11"),
    "ESRI Wayback 2018-12-14 (Asli, Ada Awan)": (config.WAYBACK_2018_URL, "Esri Wayback 2018-12-14"),
}

TRANSITION_OPTIONS = [
    "Sawah -> Lahan Terbangun",
    "Sawah -> Lahan Terbuka & Semak",
]

# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
st.sidebar.title("🌾 Alih Fungsi Sawah — Kuta Utara")
st.sidebar.caption("2018 vs 2026 • 4 Kelas • Kabupaten Badung, Bali")
st.sidebar.markdown("---")

st.sidebar.subheader("🔍 Filter Peta & Klaster")
selected_classes = st.sidebar.multiselect(
    "Pilih Kelas Konversi Sawah:",
    options=TRANSITION_OPTIONS,
    default=TRANSITION_OPTIONS,
)

min_area_ha = st.sidebar.slider(
    "Luas Minimum Klaster (Ha):",
    min_value=0.00,
    max_value=2.00,
    value=0.00,
    step=0.05,
    help="Saring klaster poligon kecil pada tampilan peta.",
)

selected_bm_2018 = st.sidebar.selectbox(
    "🗺️ Basemap Referensi 2018 (Peta Sinkron):",
    options=list(BASEMAP_2018_OPTIONS.keys()),
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("🌲 Pipeline Kuta Utara (4 Kelas)")
with st.sidebar.expander("Detail Arsitektur & Metode", expanded=False):
    st.markdown(
        r"""
        * **Wilayah Fokus:** Kecamatan Kuta Utara (`3.448,70 Ha` valid)
        * **4 Kelas Tutupan Lahan:** `1. Sawah`, `2. Hutan / Kebun`, `3. Lahan Terbangun`, `4. Lahan Terbuka & Semak`
        * **20 Fitur PCD:** 6 band Sentinel-2 (`B02–B12`), 5 indeks (`NDVI`, `NDBI`, `MNDWI`, `BSI`, `EVI`), 2 tekstur lokal $5\times 5$, 5 fenologi (`P90`, `P10`, `Range`), & 2 DEM (`Elevasi`, `Slope`)
        * **Validasi Jujur:** `5-Fold StratifiedGroupKFold` berbasis blok spasial 500 m × 500 m (265 titik 2018 & 251 titik 2026 tervalidasi)
        * **Pasca-Pemrosesan PCD:** Opening Rectangular $2\times 2$ + CCA $\ge 5$ piksel ($500\text{ m}^2$)
        """
    )

st.sidebar.info(
    "⚡ **Mode Offline Viewer:** Seluruh training & prediksi Random Forest Kuta Utara telah dijalankan offline di `scripts/13_train_predict_rf_kuta_utara.py`."
)

# Filter poligon konversi Kuta Utara sesuai sidebar
filtered_poly = gdf_poly.copy() if gdf_poly is not None else None
if filtered_poly is not None and not filtered_poly.empty:
    if selected_classes:
        filtered_poly = filtered_poly[
            filtered_poly["class_name"].isin(selected_classes) & (filtered_poly["area_ha"] >= min_area_ha)
        ].copy()
    else:
        filtered_poly = filtered_poly.iloc[0:0].copy()

ku_center_lat, ku_center_lon = -8.642, 115.155
if gdf_bnd is not None and not gdf_bnd.empty:
    bnd_utm = gdf_bnd.to_crs(epsg=32750)
    cent_wgs = gpd.GeoSeries(bnd_utm.geometry.centroid, crs="EPSG:32750").to_crs(epsg=4326)
    ku_center_lat, ku_center_lon = float(cent_wgs.y.iloc[0]), float(cent_wgs.x.iloc[0])

# -------------------------------------------------------------
# HEADER & 4 KARTU KPI UTAMA
# -------------------------------------------------------------
st.title("🛰️ Dashboard Alih Fungsi Lahan Sawah — Kecamatan Kuta Utara")
st.markdown("**Deteksi & Analisis Perubahan Sawah Menjadi Lahan Terbangun (2018–2026) | Hybrid PCD & Random Forest 4 Kelas**")

sawah_18_ha = _get_stat_val(df_final, "Sawah Baseline 2018")
sawah_26_ha = _get_stat_val(df_final, "Sawah Eksisting 2026")
conv_built_ha = _get_stat_val(df_final, "Sawah -> Lahan Terbangun (Morphed Rect 2x2 + CCA>=5)")
conv_open_ha = _get_stat_val(df_final, "Sawah -> Lahan Terbuka & Semak (Morphed Rect 2x2 + CCA>=5)")
conv_tot_ha = _get_stat_val(df_final, "Total Konversi Sawah ke Terbangun/Terbuka (Morphed)")
n_clusters = int(_get_stat_val(df_final, "Jumlah Klaster Poligon Konversi (Morphed)"))
rate_built = _get_stat_val(df_final, "Laju Konversi Sawah -> Terbangun (Morphed)")
pct_built = _get_stat_val(df_final, "Persentase Sawah 2018 Menjadi Terbangun (Morphed)")

oa_18, k_18, oa_26, k_26 = 0.0, 0.0, 0.0, 0.0
if df_acc is not None and not df_acc.empty:
    r18 = df_acc[df_acc["tahun"] == 2018]
    r26 = df_acc[df_acc["tahun"] == 2026]
    if not r18.empty:
        oa_18, k_18 = float(r18["oof_oa_pct"].iloc[0]), float(r18["oof_kappa"].iloc[0])
    if not r26.empty:
        oa_26, k_26 = float(r26["oof_oa_pct"].iloc[0]), float(r26["oof_kappa"].iloc[0])

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric(
        "Sawah Baseline 2018",
        f"{sawah_18_ha:,.2f} Ha",
        delta=f"Eksisting 2026: {sawah_26_ha:,.2f} Ha",
        delta_color="off",
    )
with k2:
    st.metric(
        "Sawah → Lahan Terbangun",
        f"{conv_built_ha:,.2f} Ha",
        delta=f"{rate_built:.2f} Ha/thn ({pct_built:.2f}% sawah 2018)",
        delta_color="off",
    )
with k3:
    st.metric(
        "Sawah → Lahan Terbuka & Semak",
        f"{conv_open_ha:,.2f} Ha",
        delta=f"Total Morphed: {conv_tot_ha:,.2f} Ha ({n_clusters:,} klaster)",
        delta_color="off",
    )
with k4:
    st.metric(
        "Akurasi RF 2026 (5-Fold CV)",
        f"{oa_26:.2f}% (κ={k_26:.3f})",
        delta=f"Model 2018: {oa_18:.2f}% (κ={k_18:.3f})",
        delta_color="off",
    )

st.markdown("---")

# -------------------------------------------------------------
# 5 TAB INTERAKTIF KHUSUS KUTA UTARA
# -------------------------------------------------------------
tab_map, tab_sync, tab_lulc, tab_eval, tab_exp = st.tabs([
    "🗺️ Peta Interaktif Alih Fungsi",
    "🪞 Peta Sinkron 2018 vs 2026",
    "🌿 Tutupan Lahan & Matriks Transisi",
    "🌲 Evaluasi Model & Feature Importance",
    "🧪 Eksperimen Ilmiah (Ablation & Komparasi)",
])

# -------------------------------------------------------------
# TAB 1: PETA INTERAKTIF KUTA UTARA
# -------------------------------------------------------------
with tab_map:
    st.subheader("Peta Interaktif Klaster Alih Fungsi Sawah — Kecamatan Kuta Utara")
    st.caption("Overlay klaster poligon hasil Random Forest 4 kelas + morfologi PCD di atas Citra Satelit Resolusi Tinggi ESRI.")

    col_m, col_opt = st.columns([3.2, 1.0])
    with col_opt:
        st.markdown("#### Opsi Lapisan Peta")
        show_esri = st.checkbox("Citra Satelit ESRI Sub-Meter", value=True)
        show_bnd = st.checkbox("Batas Kec. Kuta Utara", value=True)
        show_poly = st.checkbox("Poligon Konversi Sawah", value=True)
        show_samp_18 = st.checkbox("Sampel Valid 2018 (265 titik)", value=False)
        show_samp_26 = st.checkbox("Sampel Valid 2026 (251 titik)", value=False)

        n_fil = len(filtered_poly) if filtered_poly is not None else 0
        ha_fil = float(filtered_poly["area_ha"].sum()) if (filtered_poly is not None and not filtered_poly.empty) else 0.0
        st.info(f"**Klaster Ditampilkan:** {n_fil:,} poligon ({ha_fil:,.2f} Ha)")

        st.markdown("#### Legenda")
        st.markdown(
            """
            <div style="line-height: 1.9;">
            <span style="display:inline-block;width:14px;height:14px;background-color:#D50000;border-radius:2px;margin-right:6px;"></span><b>Sawah → Lahan Terbangun</b><br>
            <span style="display:inline-block;width:14px;height:14px;background-color:#FF9800;border-radius:2px;margin-right:6px;"></span><b>Sawah → Lahan Terbuka &amp; Semak</b><br>
            <span style="display:inline-block;width:14px;height:14px;border:2px solid #FFD700;border-radius:2px;margin-right:6px;"></span><b>Batas Kec. Kuta Utara</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_m:
        m = folium.Map(location=[ku_center_lat, ku_center_lon], zoom_start=13, tiles=None, control_scale=True)
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap", overlay=False, control=True).add_to(m)
        if show_esri:
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri, Maxar, Earthstar Geographics",
                name="ESRI World Imagery (Sub-Meter)",
                max_zoom=19,
                overlay=False,
                control=True,
                show=True,
            ).add_to(m)

        if show_bnd and gdf_bnd is not None and not gdf_bnd.empty:
            folium.GeoJson(
                gdf_bnd,
                name="Batas Kec. Kuta Utara",
                style_function=lambda feat: {"fill": False, "color": "#FFD700", "weight": 3, "dashArray": "6,4"},
            ).add_to(m)

        if show_poly and filtered_poly is not None and not filtered_poly.empty:
            def _poly_style(feat):
                code = int(feat["properties"].get("class_code", 1))
                col = "#D50000" if code == 1 else "#FF9800"
                return {"fillColor": col, "color": col, "weight": 1.2, "fillOpacity": 0.72}

            folium.GeoJson(
                filtered_poly,
                name="Klaster Alih Fungsi Sawah",
                style_function=_poly_style,
                tooltip=folium.GeoJsonTooltip(
                    fields=["cluster_id", "class_name", "area_ha", "area_m2"],
                    aliases=["ID Klaster:", "Transisi:", "Luas (Ha):", "Luas (m²):"],
                ),
            ).add_to(m)

        class_colors = {1: "#33a02c", 2: "#1b5e20", 3: "#e31a1c", 4: "#d9a441"}
        for flag, g_samp, yr_lbl in [(show_samp_18, gdf_s18, "2018"), (show_samp_26, gdf_s26, "2026")]:
            if flag and g_samp is not None and not g_samp.empty:
                fg = folium.FeatureGroup(name=f"Sampel Valid {yr_lbl}")
                for _, r in g_samp.iterrows():
                    c = class_colors.get(int(r["class_id"]), "#ffffff")
                    folium.CircleMarker(
                        location=[float(r.geometry.y), float(r.geometry.x)],
                        radius=4,
                        color="#111111",
                        weight=1,
                        fill=True,
                        fill_color=c,
                        fill_opacity=0.9,
                        tooltip=f"[{yr_lbl}] ID #{int(r['sample_id'])} | {int(r['class_id'])}. {r['class_name']}",
                    ).add_to(fg)
                fg.add_to(m)

        folium.LayerControl(position="topright").add_to(m)
        plugins.Fullscreen().add_to(m)
        st_folium(m, use_container_width=True, height=650, key=f"ku_main_map_{n_fil}_{min_area_ha}_{show_esri}_{show_samp_18}_{show_samp_26}")

    st.markdown("#### 📋 Top 20 Klaster Alih Fungsi Terbesar (Sesuai Filter)")
    if filtered_poly is not None and not filtered_poly.empty:
        top20 = filtered_poly.head(20)[["cluster_id", "class_name", "area_ha", "area_m2", "centroid_lat", "centroid_lon"]].copy()
        st.dataframe(
            top20.style.format({"area_ha": "{:.4f}", "area_m2": "{:,.1f}", "centroid_lat": "{:.6f}", "centroid_lon": "{:.6f}"}),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("Tidak ada klaster yang memenuhi kriteria filter saat ini.")

# -------------------------------------------------------------
# TAB 2: PETA SINKRON 2018 VS 2026
# -------------------------------------------------------------
with tab_sync:
    st.subheader("Peta Sinkron Citra Sub-Meter: 2018 (Kiri) vs 2026 (Kanan)")
    st.caption("Geser atau zoom salah satu peta, maka peta pasangannya otomatis mengikuti ke koordinat yang sama.")

    sc1, sc2, sc3 = st.columns([1.2, 1.2, 2.2])
    with sc1:
        sync_poly = st.checkbox("Tampilkan Poligon Konversi", value=True, key="ku_sync_poly")
    with sc2:
        sync_bnd = st.checkbox("Tampilkan Batas Kuta Utara", value=True, key="ku_sync_bnd")
    with sc3:
        jump_options = ["Seluruh Kecamatan Kuta Utara"]
        jump_coords = {}
        if filtered_poly is not None and not filtered_poly.empty:
            for _, r in filtered_poly.head(15).iterrows():
                lbl = f"Klaster #{int(r['cluster_id'])} | {r['class_name']} ({r['area_ha']:.2f} Ha)"
                jump_options.append(lbl)
                jump_coords[lbl] = (float(r["centroid_lat"]), float(r["centroid_lon"]))
        jump_sel = st.selectbox("🎯 Lompat ke Lokasi Fokus:", options=jump_options, index=0)

    if jump_sel == "Seluruh Kecamatan Kuta Utara":
        s_lat, s_lon, s_zoom = ku_center_lat, ku_center_lon, 13
    else:
        s_lat, s_lon = jump_coords[jump_sel]
        s_zoom = 17

    hl, hr = st.columns(2)
    with hl:
        st.markdown(
            f"<div style='background:#1f4e78;color:white;padding:6px 12px;border-radius:6px;text-align:center;font-weight:bold;'>"
            f"📷 KIRI: Referensi Awal — {selected_bm_2018}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with hr:
        st.markdown(
            "<div style='background:#8b1a1a;color:white;padding:6px 12px;border-radius:6px;text-align:center;font-weight:bold;'>"
            "📷 KANAN: Citra Tahun 2026 (ESRI Wayback 2026-11-18)"
            "</div>",
            unsafe_allow_html=True,
        )

    bm_url_18, bm_attr_18 = BASEMAP_2018_OPTIONS[selected_bm_2018]
    dm = plugins.DualMap(location=[s_lat, s_lon], zoom_start=s_zoom, tiles=None)
    folium.TileLayer(tiles=bm_url_18, attr=bm_attr_18, name="2018", max_zoom=19, control=False).add_to(dm.m1)
    folium.TileLayer(tiles=config.WAYBACK_2026_URL, attr="Esri Wayback 2026-11-18", name="2026", max_zoom=19, control=False).add_to(dm.m2)

    if sync_bnd and gdf_bnd is not None and not gdf_bnd.empty:
        for target_m in (dm.m1, dm.m2):
            folium.GeoJson(
                gdf_bnd,
                name="Batas Kec. Kuta Utara",
                style_function=lambda feat: {"fill": False, "color": "#00BFFF", "weight": 2.2},
            ).add_to(target_m)

    if sync_poly and filtered_poly is not None and not filtered_poly.empty:
        for target_m in (dm.m1, dm.m2):
            folium.GeoJson(
                filtered_poly,
                name="Klaster Alih Fungsi",
                style_function=lambda feat: {
                    "fillColor": "#D50000" if int(feat["properties"].get("class_code", 1)) == 1 else "#FF9800",
                    "color": "#FFFF00",
                    "weight": 1.2,
                    "fillOpacity": 0.35,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["cluster_id", "class_name", "area_ha"],
                    aliases=["ID Klaster:", "Transisi:", "Luas (Ha):"],
                ),
            ).add_to(target_m)

    components.html(dm._repr_html_(), height=650)

# -------------------------------------------------------------
# TAB 3: TUTUPAN LAHAN & MATRIKS TRANSISI 4x4
# -------------------------------------------------------------
with tab_lulc:
    st.subheader("Klasifikasi Tutupan Lahan 4 Kelas (2018 vs 2026) & Matriks Transisi")
    st.caption("Post-Classification Change Detection khusus Kecamatan Kuta Utara dengan gambar kartografi 300 DPI.")

    c_img1, c_img2 = st.columns([1.35, 1.0])
    with c_img1:
        p_lulc = config.OUTPUT_MAPS / "ku_lulc_2018_vs_2026.png"
        if p_lulc.exists():
            st.image(str(p_lulc), caption="Peta Tutupan Lahan 4 Kelas Kuta Utara (2018 vs 2026)", use_container_width=True)
    with c_img2:
        p_conv = config.OUTPUT_MAPS / "ku_conversion_map.png"
        if p_conv.exists():
            st.image(str(p_conv), caption="Peta Sebaran Spasial Alih Fungsi Sawah (2018–2026)", use_container_width=True)

    st.markdown("---")
    c_tbl1, c_tbl2 = st.columns([1.25, 1.0])
    with c_tbl1:
        st.markdown("#### Tabel Matriks Transisi 4×4: 2018 → 2026 (Hektar)")
        if df_trans is not None and not df_trans.empty:
            num_cols = [c for c in df_trans.columns if c != "Kelas 2018"]
            st.dataframe(df_trans.style.format({c: "{:,.2f}" for c in num_cols}), use_container_width=True, hide_index=True)

            cls_cols = [config.KU_LULC_CLASSES[k] for k in sorted(config.KU_LULC_CLASSES.keys())]
            area_18 = df_trans.set_index("Kelas 2018")["Total 2018 (Ha)"].reindex(cls_cols).values
            area_26 = np.array([df_trans[c].sum() for c in cls_cols])

            fig, ax = plt.subplots(figsize=(7.2, 4.0))
            x = np.arange(len(cls_cols))
            w = 0.36
            ax.bar(x - w / 2, area_18, width=w, color="#4e79a7", label="2018 (Ha)")
            ax.bar(x + w / 2, area_26, width=w, color="#e15759", label="2026 (Ha)")
            for i in range(len(cls_cols)):
                ax.text(i - w / 2, area_18[i] + 25, f"{area_18[i]:,.0f}", ha="center", va="bottom", fontsize=8.5)
                ax.text(i + w / 2, area_26[i] + 25, f"{area_26[i]:,.0f}", ha="center", va="bottom", fontsize=8.5)
            ax.set_xticks(x)
            ax.set_xticklabels(["Sawah", "Hutan/\nKebun", "Lahan\nTerbangun", "Terbuka &\nSemak"], fontsize=9)
            ax.set_ylabel("Luas (Hektar)")
            ax.set_ylim(0, max(area_18.max(), area_26.max()) * 1.15)
            ax.set_title("Perbandingan Luas Tutupan Lahan Kuta Utara (2018 vs 2026)")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with c_tbl2:
        st.markdown("#### Neraca Perubahan Lahan Sawah Kuta Utara")
        if df_final is not None and not df_final.empty:
            st.dataframe(
                df_final.style.format({"nilai": "{:,.2f}"}),
                use_container_width=True,
                hide_index=True,
                height=495,
            )

# -------------------------------------------------------------
# TAB 4: EVALUASI MODEL RANDOM FOREST & FEATURE IMPORTANCE
# -------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluasi Model Random Forest & Peringkat Kontribusi Fitur PCD")
    st.caption("Evaluasi Out-of-Fold menggunakan 5-Fold Spatial StratifiedGroupKFold berbasis blok 500 m × 500 m.")

    p_cm = config.OUTPUT_MAPS / "ku_confusion_matrices.png"
    p_fi = config.OUTPUT_MAPS / "ku_feature_importance.png"

    e1, e2 = st.columns(2)
    with e1:
        if p_cm.exists():
            st.image(str(p_cm), caption="Confusion Matrix 4 Kelas (OOF 2018 & 2026)", use_container_width=True)
    with e2:
        if p_fi.exists():
            st.image(str(p_fi), caption="Top 15 Feature Importance berdasarkan Kategori Fitur PCD", use_container_width=True)

    st.markdown("---")
    t1, t2 = st.columns([1.0, 1.35])
    with t1:
        st.markdown("#### Ringkasan Akurasi & Hyperparameter Terbaik")
        if df_acc is not None and not df_acc.empty:
            st.dataframe(df_acc, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("#### Performa per Kelas (User's & Producer's Accuracy)")
        if df_pcls is not None and not df_pcls.empty:
            st.dataframe(
                df_pcls.style.format({
                    "user_accuracy_precision_pct": "{:.2f}%",
                    "producer_accuracy_recall_pct": "{:.2f}%",
                    "f1_score": "{:.4f}",
                    "support_titik": "{:,d}",
                }),
                use_container_width=True,
                hide_index=True,
            )

# -------------------------------------------------------------
# TAB 5: EKSPERIMEN ILMIAH (ABLATION, MODEL ML, & PRA-ETS)
# -------------------------------------------------------------
with tab_exp:
    st.subheader("Eksperimen Komparatif untuk Artikel Ilmiah SINTA")
    st.caption("Menguji kontribusi fitur fenologi/topografi (Ablation Study), membandingkan 4 algoritma ML, serta komparasi dengan PCD Rule-Based Pra-ETS.")

    p_ab = config.OUTPUT_MAPS / "ku_ablation_and_models.png"
    if p_ab.exists():
        st.image(str(p_ab), caption="Ablation Study Fitur PCD (a) dan Perbandingan 4 Algoritma Klasifikasi (b)", use_container_width=True)

    st.markdown("---")
    x1, x2 = st.columns(2)
    with x1:
        st.markdown("#### 1. Ablation Study Skenario Fitur PCD (`S1–S4`)")
        if df_ab is not None and not df_ab.empty:
            st.dataframe(
                df_ab.style.format({"oof_oa_pct": "{:.2f}%", "oof_kappa": "{:.4f}", "oof_macro_f1": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )
    with x2:
        st.markdown("#### 2. Perbandingan 4 Model Klasifikasi (20 Fitur)")
        if df_comp is not None and not df_comp.empty:
            st.dataframe(
                df_comp.style.format({"oof_oa_pct": "{:.2f}%", "oof_kappa": "{:.4f}", "oof_macro_f1": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("#### 3. Komparasi Kuantitatif: PCD Rule-Based (Pra-ETS) vs Random Forest Kuta Utara")
    if df_rb is not None and not df_rb.empty:
        st.dataframe(
            df_rb.style.format({
                "pra_ets_rulebased_ha": "{:,.2f}",
                "rf_kuta_utara_ha": "{:,.2f}",
                "overlap_ha": "{:,.2f}",
                "iou": "{:.4f}",
                "pra_ets_vector_clusters": "{:,d}",
                "pra_ets_vector_ha": "{:,.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

st.markdown("---")
st.caption("PCD Kuta Utara (2018–2026) | Hybrid PCD + Random Forest 4 Kelas | Offline Viewer Streamlit.")
