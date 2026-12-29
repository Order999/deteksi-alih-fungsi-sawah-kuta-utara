r"""
=============================================================================
Aplikasi Validasi & Penambahan Sampel Training RF — Kecamatan Kuta Utara
=============================================================================
Aplikasi Streamlit terpadu untuk memvalidasi, melabeli ulang secara independen
(mendukung mode blind `class_id = 0` tanpa bias label awal), dan menambah titik
sampel Random Forest Kecamatan Kuta Utara (2018 & 2026):
  1. Memeriksa validitas seluruh titik sampel secara berurutan dengan tombol
     Prev / Next.
  2. Warna marker: Hijau (#00E676) = Sudah Valid, Oranye (#FF5722) = Belum
     Divalidasi, Abu-abu (#9e9e9e) = Dihapus, Cincin Kuning = Sedang Diperiksa.
  3. Mengisi / mengoreksi label kelas dengan 1 klik (1..4) atau menghapus titik
     bermasalah agar tidak ikut melatih Random Forest.
  4. Otomatis mencatat sumber & tanggal basemap referensi (`sumber_ref` dan
     `tanggal_ref`) untuk setiap titik yang divalidasi.
  5. Menambahkan titik sampel baru langsung dengan klik pada peta Kuta Utara
     (otomatis cek batas wilayah dan hitung row, col, block_id grid master).

Cara pakai:
    streamlit run app_validasi_sampel.py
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
from pyproj import Transformer
from shapely.geometry import Point
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Validasi Sampel RF — Kecamatan Kuta Utara",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_samples_path(year):
    return config.KU_SAMPLES_2018 if int(year) == 2018 else config.KU_SAMPLES_2026


def format_class_label(cid):
    cid_int = int(cid)
    if cid_int in config.KU_LULC_CLASSES:
        return f"{cid_int}. {config.KU_LULC_CLASSES[cid_int]}"
    return "Belum Dilabeli"


@st.cache_data
def load_kuta_utara_boundary():
    if config.KUTA_UTARA_BOUNDARY.exists():
        return gpd.read_file(config.KUTA_UTARA_BOUNDARY).to_crs(epsg=4326)
    return None


def load_samples_gdf(year):
    path = get_samples_path(year)
    if not path.exists():
        return None
    gdf = gpd.read_file(path).to_crs(epsg=4326)
    if "class_id" not in gdf.columns:
        gdf["class_id"] = 0
    else:
        gdf["class_id"] = gdf["class_id"].fillna(0).astype(int)
    if "class_name" not in gdf.columns:
        gdf["class_name"] = gdf["class_id"].map(
            lambda c: config.KU_LULC_CLASSES.get(int(c), "Belum Dilabeli")
        )
    else:
        gdf["class_name"] = gdf["class_name"].fillna("Belum Dilabeli")
    for col, default in [
        ("status_validasi", "Belum"),
        ("sumber", "Otomatis"),
        ("catatan", ""),
        ("sumber_ref", ""),
        ("tanggal_ref", ""),
    ]:
        if col not in gdf.columns:
            gdf[col] = default
        else:
            gdf[col] = gdf[col].fillna(default)
    gdf = gdf.sort_values("sample_id").reset_index(drop=True)
    return gdf


def save_samples_gdf(gdf, year):
    path = get_samples_path(year)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")


@st.cache_resource
def get_utm_transformer():
    return Transformer.from_crs("EPSG:4326", config.MASTER_CRS, always_xy=True)


def compute_pixel_info_in_kuta_utara(lat, lon, year, ku_gdf_wgs):
    """
    Verifikasi apakah koordinat (lat, lon) berada di dalam Kecamatan Kuta Utara
    dan berada dalam cakupan grid raster master (EPSG:32750, 10 m), lalu
    kembalikan (row, col, block_id) yang identik dengan raster fitur utama.
    """
    if ku_gdf_wgs is None or ku_gdf_wgs.empty:
        return False, "Batas Kecamatan Kuta Utara tidak ditemukan.", None

    pt_wgs = Point(float(lon), float(lat))
    if not ku_gdf_wgs.geometry.contains(pt_wgs).any():
        return False, "Titik berada di luar batas Kecamatan Kuta Utara.", None

    transformer = get_utm_transformer()
    x_utm, y_utm = transformer.transform(float(lon), float(lat))

    col = int(math.floor((x_utm - config.MASTER_ORIGIN_X) / config.MASTER_PIXEL_SIZE))
    row = int(math.floor((config.MASTER_ORIGIN_Y - y_utm) / config.MASTER_PIXEL_SIZE))

    if row < 0 or row >= config.MASTER_HEIGHT or col < 0 or col >= config.MASTER_WIDTH:
        return False, "Koordinat berada di luar dimensi grid raster master.", None

    block_id = (row // 50) * 10000 + (col // 50)
    return True, "OK", {"row": int(row), "col": int(col), "block_id": int(block_id)}


# Format: (label, url, attribution, sumber_meta, tanggal_meta)
BASEMAP_OPTIONS = {
    2018: [
        (
            "ESRI Wayback 2018-12-14 (Sezaman 2018, ~0.3-0.6 m)",
            config.WAYBACK_2018_URL,
            "Esri Wayback 2018-12-14",
            "ESRI Wayback (~0.3-0.6 m)",
            "2018-12-14",
        ),
        (
            "ESRI Wayback 2020-05-20 (Sub-Meter Bebas Awan)",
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
            "ESRI Wayback 2017-01-11 (Bebas Awan Barat Laut)",
            config.WAYBACK_2017_URL,
            "Esri Wayback 2017-01-11",
            "ESRI Wayback (~0.3-0.6 m)",
            "2017-01-11",
        ),
        (
            "OpenStreetMap",
            "OpenStreetMap",
            "OpenStreetMap",
            "OpenStreetMap",
            "osm",
        ),
    ],
    2026: [
        (
            "ESRI Wayback 2026-11-18 (Sub-Meter 2026)",
            config.WAYBACK_2026_URL,
            "Esri Wayback 2026-11-18",
            "ESRI Wayback (~0.3-0.6 m)",
            "2026-11-18",
        ),
        (
            "ESRI World Imagery (Terbaru)",
            config.ESRI_IMAGERY_URL,
            "Esri World Imagery",
            "ESRI World Imagery (~0.3-0.6 m)",
            "2026-terbaru",
        ),
        (
            "OpenStreetMap",
            "OpenStreetMap",
            "OpenStreetMap",
            "OpenStreetMap",
            "osm",
        ),
    ],
}


def get_basemap_entry(year, selected_label):
    for entry in BASEMAP_OPTIONS[int(year)]:
        if entry[0] == selected_label:
            return entry
    return BASEMAP_OPTIONS[int(year)][0]


def add_basemaps(m, year, selected_label):
    """Tambahkan basemap pilihan sebagai layer aktif (ditambah terakhir) + opsi lain di LayerControl."""
    opts = list(BASEMAP_OPTIONS[int(year)])
    alt_year = 2026 if int(year) == 2018 else 2018
    alt_entry = BASEMAP_OPTIONS[alt_year][0]
    all_entries = [(x[0], x[1], x[2]) for x in opts] + [
        (f"{alt_entry[0]} [Pembanding]", alt_entry[1], alt_entry[2])
    ]

    selected_entry = None
    for lbl, url, attr in all_entries:
        if lbl == selected_label:
            selected_entry = (lbl, url, attr)
        else:
            if url == "OpenStreetMap":
                folium.TileLayer("OpenStreetMap", name=lbl, overlay=False, control=True, show=False).add_to(m)
            else:
                folium.TileLayer(tiles=url, attr=attr, name=lbl, max_zoom=19, overlay=False, control=True, show=False).add_to(m)

    if selected_entry is None:
        selected_entry = all_entries[0]
    lbl, url, attr = selected_entry
    if url == "OpenStreetMap":
        folium.TileLayer("OpenStreetMap", name=lbl, overlay=False, control=True, show=True).add_to(m)
    else:
        folium.TileLayer(tiles=url, attr=attr, name=lbl, max_zoom=19, overlay=False, control=True, show=True).add_to(m)


def add_points_layer(m, gdf, active_sid=None, show_deleted=False):
    """Gambar titik sampel: Hijau jika Valid, Oranye jika Belum, Abu-abu jika Dihapus."""
    fg_belum = folium.FeatureGroup(name="Titik Belum Divalidasi (Oranye)")
    fg_valid = folium.FeatureGroup(name="Titik Sudah Valid (Hijau)")
    fg_del = folium.FeatureGroup(name="Titik Dihapus (Abu-abu)")

    for _, r in gdf.iterrows():
        st_val = str(r["status_validasi"])
        if st_val == "Dihapus" and not show_deleted:
            continue
        sid = int(r["sample_id"])
        lat_p, lon_p = float(r.geometry.y), float(r.geometry.x)
        cls_txt = format_class_label(r["class_id"])
        popup_txt = f"ID #{sid} | {cls_txt} | Status: {st_val} ({r['sumber']})"

        if st_val == "Valid":
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=6,
                color="#006400",
                weight=1.5,
                fill=True,
                fill_color="#00E676",
                fill_opacity=0.90,
                tooltip=popup_txt,
            ).add_to(fg_valid)
        elif st_val == "Dihapus":
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=4,
                color="#555555",
                weight=1,
                fill=True,
                fill_color="#9e9e9e",
                fill_opacity=0.60,
                tooltip=popup_txt,
            ).add_to(fg_del)
        else:
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=6,
                color="#8B0000",
                weight=1.5,
                fill=True,
                fill_color="#FF5722",
                fill_opacity=0.90,
                tooltip=popup_txt,
            ).add_to(fg_belum)

        if active_sid is not None and sid == active_sid:
            folium.CircleMarker(
                location=[lat_p, lon_p],
                radius=15,
                color="#FFFF00",
                weight=3,
                fill=False,
                tooltip=f"SEDANG DIPERIKSA: {popup_txt}",
            ).add_to(m)

    fg_belum.add_to(m)
    fg_valid.add_to(m)
    if show_deleted:
        fg_del.add_to(m)


def find_next_index(gdf, cur_idx, skip_valid=False, direction=1):
    """Cari indeks berikutnya (atau sebelumnya) secara berurutan; opsional lewati titik Valid/Dihapus."""
    n = len(gdf)
    if n == 0:
        return 0
    step = 1 if direction >= 0 else -1
    i = cur_idx + step
    while 0 <= i < n:
        st_val = str(gdf.iloc[i]["status_validasi"])
        if not skip_valid:
            if st_val != "Dihapus":
                return i
        else:
            if st_val == "Belum":
                return i
        i += step
    return cur_idx


# -------------------------------------------------------------
# SIDEBAR & STATE INITIALIZATION
# -------------------------------------------------------------
st.sidebar.title("Validasi Sampel Kuta Utara")
st.sidebar.caption("Pelabelan, Verifikasi Ulang & Tambah Sampel Training RF (2018 & 2026)")
st.sidebar.markdown("---")

selected_year = st.sidebar.radio("Pilih Tahun Sampel:", [2018, 2026], horizontal=True)
mode_kerja = st.sidebar.radio(
    "Mode Kerja:",
    ["Validasi Berurutan (Next)", "Tambah Titik Sampel Baru"],
)

state_key = f"ku_gdf_{selected_year}"
idx_key = f"ku_idx_{selected_year}"

if state_key not in st.session_state or st.session_state[state_key] is None:
    st.session_state[state_key] = load_samples_gdf(selected_year)

gdf = st.session_state[state_key]
ku_boundary = load_kuta_utara_boundary()

if gdf is None or gdf.empty:
    st.error(f"File sampel `{get_samples_path(selected_year)}` belum tersedia.")
    st.stop()

if idx_key not in st.session_state:
    belum_list = gdf.index[gdf["status_validasi"] == "Belum"].tolist()
    if belum_list:
        st.session_state[idx_key] = belum_list[0]
    else:
        active_list = gdf.index[gdf["status_validasi"] != "Dihapus"].tolist()
        st.session_state[idx_key] = active_list[0] if active_list else 0

skip_valid_on_next = st.sidebar.checkbox("Lewati titik yang sudah Valid saat Next", value=False)
show_deleted_pts = st.sidebar.checkbox("Tampilkan titik Dihapus di peta", value=False)
zoom_val = st.sidebar.slider("Zoom Peta Validasi:", min_value=15, max_value=19, value=18)

basemap_labels = [x[0] for x in BASEMAP_OPTIONS[int(selected_year)]]
selected_basemap = st.sidebar.selectbox(
    "Pilih Basemap Utama:",
    options=basemap_labels,
    index=0,
    key=f"bm_select_{selected_year}",
    help="Default 2018 menggunakan arsip sezaman ESRI Wayback 2018-12-14. Jika titik tertutup awan, alihkan ke 2020-05-20 (sub-meter), EOX 2018 Cloudless, atau 2017-01-11 — sumber & tanggal basemap akan otomatis tersimpan.",
)
_, _, _, bm_source_meta, bm_date_meta = get_basemap_entry(selected_year, selected_basemap)

st.sidebar.markdown("---")
st.sidebar.subheader("Progres Validasi")
n_total = len(gdf)
n_valid = int((gdf["status_validasi"] == "Valid").sum())
n_belum = int((gdf["status_validasi"] == "Belum").sum())
n_hapus = int((gdf["status_validasi"] == "Dihapus").sum())
n_checked = n_valid + n_hapus

st.sidebar.progress(n_checked / max(n_total, 1))
st.sidebar.write(f"**Selesai Dicek:** {n_checked} / {n_total} titik")
st.sidebar.markdown(
    f"- Hijau (**Valid**): {n_valid}\n"
    f"- Oranye (**Belum**): {n_belum}\n"
    f"- Abu-abu (**Dihapus**): {n_hapus}"
)

if st.sidebar.button("Lompat ke Titik Belum Divalidasi", use_container_width=True):
    rem = gdf.index[gdf["status_validasi"] == "Belum"].tolist()
    if rem:
        st.session_state[idx_key] = rem[0]
        st.rerun()
    else:
        st.sidebar.success("Semua titik sudah divalidasi!")

st.sidebar.markdown("#### Rekap Titik Valid per Kelas")
valid_df = gdf[gdf["status_validasi"] == "Valid"]
rekap_rows = []
for cid, cname in config.KU_LULC_CLASSES.items():
    cnt_v = int((valid_df["class_id"] == cid).sum())
    cnt_all = int(gdf[(gdf["class_id"] == cid) & (gdf["status_validasi"] != "Dihapus")].shape[0])
    rekap_rows.append({"Kelas": f"{cid}. {cname}", "Valid": cnt_v, "Aktif": cnt_all})
st.sidebar.dataframe(pd.DataFrame(rekap_rows), hide_index=True, use_container_width=True)

st.sidebar.markdown("---")
samples_file = get_samples_path(selected_year)
if samples_file.exists():
    with open(samples_file, "rb") as f:
        st.sidebar.download_button(
            label=f"Unduh Sampel {selected_year} (.geojson)",
            data=f.read(),
            file_name=samples_file.name,
            mime="application/geo+json",
            use_container_width=True,
        )

# -------------------------------------------------------------
# HEADER UTAMA
# -------------------------------------------------------------
st.title(f"Validasi Sampel Training RF — Kuta Utara ({selected_year})")
st.caption(
    "Keterangan warna: Hijau = Sudah Valid | Oranye = Belum Divalidasi | Abu-abu = Dihapus | Cincin Kuning = Titik Sedang Diperiksa"
)

tab_main, tab_table = st.tabs([
    f"{mode_kerja}",
    "Tabel & Rekap Sampel",
])

# -------------------------------------------------------------
# TAB 1: VALIDASI BERURUTAN ATAU TAMBAH TITIK BARU
# -------------------------------------------------------------
with tab_main:
    if mode_kerja == "Validasi Berurutan (Next)":
        idx = int(np.clip(st.session_state[idx_key], 0, len(gdf) - 1))
        row = gdf.iloc[idx]
        sid = int(row["sample_id"])
        cur_cid = int(row["class_id"])
        cur_is_labeled = cur_cid in config.KU_LULC_CLASSES
        cur_cls_txt = format_class_label(cur_cid)
        cur_status = str(row["status_validasi"])
        lat = float(row.geometry.y)
        lon = float(row.geometry.x)

        # Bar Navigasi
        n1, n2, n3, n4 = st.columns([1.0, 2.4, 2.2, 1.0])
        with n1:
            if st.button("Prev", use_container_width=True):
                new_i = find_next_index(gdf, idx, skip_valid=False, direction=-1)
                st.session_state[idx_key] = new_i
                st.rerun()
        with n2:
            def _fmt_opt(s_id):
                r_s = gdf[gdf["sample_id"] == s_id].iloc[0]
                return f"ID #{int(s_id)} — {format_class_label(r_s['class_id'])} [{r_s['status_validasi']}]"

            chosen_sid = st.selectbox(
                "Pilih Titik:",
                options=gdf["sample_id"].tolist(),
                index=idx,
                format_func=_fmt_opt,
                label_visibility="collapsed",
            )
            if chosen_sid != sid:
                st.session_state[idx_key] = int(gdf.index[gdf["sample_id"] == chosen_sid][0])
                st.rerun()
        with n3:
            st.info(f"**ID #{sid}** | Kelas: **{cur_cls_txt}** | Status: **{cur_status}**")
        with n4:
            if st.button("Next", use_container_width=True, type="primary"):
                new_i = find_next_index(gdf, idx, skip_valid=skip_valid_on_next, direction=1)
                if new_i == idx and skip_valid_on_next:
                    rem = gdf.index[gdf["status_validasi"] == "Belum"].tolist()
                    new_i = rem[0] if rem else min(idx + 1, len(gdf) - 1)
                st.session_state[idx_key] = new_i
                st.rerun()

        col_map, col_act = st.columns([2.8, 1.0])

        with col_map:
            m = folium.Map(location=[lat, lon], zoom_start=zoom_val, tiles=None, control_scale=True)
            add_basemaps(m, selected_year, selected_basemap)
            if ku_boundary is not None:
                folium.GeoJson(
                    ku_boundary,
                    name="Batas Kec. Kuta Utara",
                    style_function=lambda feat: {"fill": False, "color": "#FFD700", "weight": 3, "dashArray": "6,4"},
                ).add_to(m)
            add_points_layer(m, gdf, active_sid=sid, show_deleted=show_deleted_pts)
            folium.LayerControl(position="topright").add_to(m)
            plugins.Fullscreen().add_to(m)
            st_folium(
                m,
                use_container_width=True,
                height=720,
                key=f"val_map_{selected_year}_{sid}_{n_checked}_{selected_basemap}",
            )

        with col_act:
            st.markdown(f"### Aksi Validasi (ID #{sid})")
            st.write(f"**Koordinat:** `{lat:.6f}, {lon:.6f}`")
            st.write(f"**Label Saat Ini:** `{cur_cls_txt}`")
            st.caption(f"Basemap tercatat: **{bm_source_meta}** ({bm_date_meta})")
            note_input = st.text_input("Catatan (opsional):", value=str(row["catatan"]), key=f"note_{selected_year}_{sid}")

            def _save_and_next(new_cid, new_status):
                cid_int = int(new_cid)
                new_cname = config.KU_LULC_CLASSES.get(cid_int, "Belum Dilabeli")
                st.session_state[state_key].at[idx, "class_id"] = cid_int
                st.session_state[state_key].at[idx, "class_name"] = new_cname
                st.session_state[state_key].at[idx, "status_validasi"] = new_status
                st.session_state[state_key].at[idx, "catatan"] = note_input
                st.session_state[state_key].at[idx, "sumber_ref"] = bm_source_meta
                st.session_state[state_key].at[idx, "tanggal_ref"] = bm_date_meta
                save_samples_gdf(st.session_state[state_key], selected_year)

                nxt = find_next_index(st.session_state[state_key], idx, skip_valid=skip_valid_on_next, direction=1)
                if nxt == idx and skip_valid_on_next:
                    rem = st.session_state[state_key].index[st.session_state[state_key]["status_validasi"] == "Belum"].tolist()
                    nxt = rem[0] if rem else min(idx + 1, len(st.session_state[state_key]) - 1)
                st.session_state[idx_key] = nxt
                st.rerun()

            if cur_is_labeled:
                if st.button("Benar / Valid & Next", use_container_width=True, type="primary"):
                    _save_and_next(cur_cid, "Valid")
                st.markdown("---")
                st.markdown("**Jika label salah, klik kelas yang benar (otomatis Valid & Next):**")
                for cid, cname in config.KU_LULC_CLASSES.items():
                    lbl_btn = f"Ubah ke {cid}. {cname}" if cid != cur_cid else f"Tetap {cid}. {cname}"
                    if st.button(lbl_btn, key=f"fix_{selected_year}_{sid}_{cid}", use_container_width=True):
                        _save_and_next(cid, "Valid")
            else:
                st.markdown("**Mode Blind — Pilih kelas yang terlihat pada citra (otomatis Valid & Next):**")
                for cid, cname in config.KU_LULC_CLASSES.items():
                    if st.button(
                        f"Pilih {cid}. {cname} & Next",
                        key=f"pick_{selected_year}_{sid}_{cid}",
                        use_container_width=True,
                        type="primary",
                    ):
                        _save_and_next(cid, "Valid")

            st.markdown("---")
            if st.button("Hapus Titik Ini & Next", use_container_width=True):
                _save_and_next(cur_cid, "Dihapus")

    else:
        # MODE TAMBAH TITIK SAMPEL BARU
        st.subheader(f"Tambah Titik Sampel Baru di Kecamatan Kuta Utara ({selected_year})")
        st.info("Klik lokasi mana saja di dalam garis batas kuning **Kecamatan Kuta Utara** pada peta, lalu pilih kelasnya dan simpan.")

        col_add_map, col_add_form = st.columns([2.8, 1.0])

        center_lat, center_lon = -8.642, 115.155
        if ku_boundary is not None and not ku_boundary.empty:
            c_pt = ku_boundary.geometry.iloc[0].centroid
            center_lat, center_lon = c_pt.y, c_pt.x

        with col_add_map:
            m_add = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles=None, control_scale=True)
            add_basemaps(m_add, selected_year, selected_basemap)
            if ku_boundary is not None:
                folium.GeoJson(
                    ku_boundary,
                    name="Batas Kec. Kuta Utara",
                    style_function=lambda feat: {"fill": False, "color": "#FFD700", "weight": 3, "dashArray": "6,4"},
                ).add_to(m_add)
            add_points_layer(m_add, gdf, active_sid=None, show_deleted=show_deleted_pts)

            click_lat_key = f"click_lat_{selected_year}"
            click_lon_key = f"click_lon_{selected_year}"
            if click_lat_key in st.session_state and click_lon_key in st.session_state:
                folium.Marker(
                    location=[st.session_state[click_lat_key], st.session_state[click_lon_key]],
                    popup="Calon Titik Baru",
                    icon=folium.Icon(color="blue", icon="plus"),
                ).add_to(m_add)

            folium.LayerControl(position="topright").add_to(m_add)
            plugins.Fullscreen().add_to(m_add)
            map_out = st_folium(
                m_add,
                use_container_width=True,
                height=720,
                key=f"add_map_{selected_year}_{len(gdf)}_{selected_basemap}",
            )

            if map_out and map_out.get("last_clicked"):
                clat = float(map_out["last_clicked"]["lat"])
                clon = float(map_out["last_clicked"]["lng"])
                if (st.session_state.get(click_lat_key) != clat) or (st.session_state.get(click_lon_key) != clon):
                    st.session_state[click_lat_key] = clat
                    st.session_state[click_lon_key] = clon
                    st.rerun()

        with col_add_form:
            st.markdown("### Detail Titik Baru")
            default_lat = st.session_state.get(f"click_lat_{selected_year}", -8.642000)
            default_lon = st.session_state.get(f"click_lon_{selected_year}", 115.155000)

            in_lat = st.number_input("Latitude:", value=float(default_lat), format="%.6f", step=0.0001)
            in_lon = st.number_input("Longitude:", value=float(default_lon), format="%.6f", step=0.0001)

            new_cid = st.selectbox(
                "Pilih Kelas Tutupan Lahan:",
                options=sorted(config.KU_LULC_CLASSES.keys()),
                format_func=lambda k: f"{k}. {config.KU_LULC_CLASSES[k]}",
            )
            new_note = st.text_input("Catatan (opsional):", value="", key=f"manual_note_{selected_year}")
            st.caption(f"Basemap tercatat: **{bm_source_meta}** ({bm_date_meta})")

            if st.button("Simpan Titik Baru (Langsung Valid / Hijau)", use_container_width=True, type="primary"):
                ok, msg, pix = compute_pixel_info_in_kuta_utara(in_lat, in_lon, selected_year, ku_boundary)
                if not ok:
                    st.error(f"Gagal menambahkan titik: {msg}")
                else:
                    new_sid = int(gdf["sample_id"].max()) + 1 if not gdf.empty else 1
                    new_row = gpd.GeoDataFrame([{
                        "sample_id": new_sid,
                        "class_id": int(new_cid),
                        "class_name": config.KU_LULC_CLASSES[int(new_cid)],
                        "block_id": pix["block_id"],
                        "row": pix["row"],
                        "col": pix["col"],
                        "status_validasi": "Valid",
                        "sumber": "Manual",
                        "catatan": new_note,
                        "sumber_ref": bm_source_meta,
                        "tanggal_ref": bm_date_meta,
                        "geometry": Point(float(in_lon), float(in_lat)),
                    }], crs="EPSG:4326")

                    updated = pd.concat([st.session_state[state_key], new_row], ignore_index=True)
                    st.session_state[state_key] = gpd.GeoDataFrame(updated, crs="EPSG:4326")
                    save_samples_gdf(st.session_state[state_key], selected_year)
                    st.success(f"Titik baru ID #{new_sid} ({config.KU_LULC_CLASSES[int(new_cid)]}) berhasil disimpan & berstatus Valid (Hijau)!")
                    st.rerun()

# -------------------------------------------------------------
# TAB 2: TABEL & REKAP SAMPEL
# -------------------------------------------------------------
with tab_table:
    st.subheader(f"Daftar Seluruh Titik Sampel Kuta Utara ({selected_year})")
    class_filter_opts = sorted(config.KU_LULC_CLASSES.keys())
    if (gdf["class_id"] == 0).any():
        class_filter_opts = [0] + class_filter_opts

    f1, f2 = st.columns(2)
    with f1:
        filter_status = st.multiselect(
            "Filter Status Validasi:",
            ["Valid", "Belum", "Dihapus"],
            default=["Valid", "Belum"],
        )
    with f2:
        filter_kelas = st.multiselect(
            "Filter Kelas:",
            class_filter_opts,
            default=class_filter_opts,
            format_func=format_class_label,
        )

    df_view = gdf[gdf["status_validasi"].isin(filter_status) & gdf["class_id"].isin(filter_kelas)].copy()
    df_view["lat"] = df_view.geometry.y.round(6)
    df_view["lon"] = df_view.geometry.x.round(6)
    cols_show = [
        "sample_id", "class_id", "class_name", "status_validasi",
        "sumber", "sumber_ref", "tanggal_ref", "block_id", "lat", "lon", "catatan",
    ]
    st.dataframe(df_view[cols_show], use_container_width=True, height=480, hide_index=True)
