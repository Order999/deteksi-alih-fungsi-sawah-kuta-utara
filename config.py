"""
Konfigurasi proyek Deteksi Alih Fungsi Lahan Sawah - Kabupaten Badung
=====================================================================
Semua parameter, path, dan threshold dikumpulkan di sini agar mudah diubah.
Mendukung Upgrade Algoritma V2 (Bilateral Filter, LSWI, Tekstur NIR,
Multitemporal Differential Change Detection, Morfologi Rect 2x2 & CCA).
"""

from pathlib import Path

# ============================================================================
# PATH PROYEK
# ============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BOUNDARY_DIR = DATA_DIR / "boundary"
PROCESSED_DIR = DATA_DIR / "processed"
INDICES_DIR = DATA_DIR / "indices"
RESULTS_DIR = DATA_DIR / "results"
VALIDATION_DIR = PROJECT_ROOT / "validation" / "highres_tiles"
OUTPUT_MAPS = PROJECT_ROOT / "output" / "maps"
OUTPUT_STATS = PROJECT_ROOT / "output" / "statistics"

# ============================================================================
# WILAYAH PENELITIAN - KABUPATEN BADUNG
# ============================================================================
# Bounding box (digunakan untuk download citra & clipping awal)
BADUNG_BBOX = {
    "west": 115.05,
    "south": -8.88,
    "east": 115.46,
    "north": -8.55,
}

# File boundary
BOUNDARY_FILE = BOUNDARY_DIR / "badung_boundary.geojson"
KECAMATAN_FILE = BOUNDARY_DIR / "badung_kecamatan.geojson"

# Sentinel-2 tile IDs yang mencakup Badung
SENTINEL2_TILES = ["T50LKR", "T50LLR"]

# ============================================================================
# PERIODE PENGAMATAN
# ============================================================================
YEAR_START = 2018
YEAR_END = 2026
MONTH = 10  # Oktober

DATE_START_2018 = "2018-10-01"
DATE_END_2018 = "2018-10-31"

DATE_START_2026 = "2026-10-13"
DATE_END_2026 = "2026-10-18"

# ============================================================================
# SENTINEL-2 BAND CONFIGURATION
# ============================================================================
BANDS_10M = ["B02", "B03", "B04", "B08"]        # Blue, Green, Red, NIR
BANDS_20M = ["B11", "B12"]                       # SWIR-1, SWIR-2
BANDS_SCL = ["SCL"]                              # Scene Classification Layer
ALL_BANDS = BANDS_10M + BANDS_20M + BANDS_SCL

TARGET_RESOLUTION = 10

# ============================================================================
# CLOUD MASKING - KELAS SCL YANG DI-MASK
# ============================================================================
SCL_MASK_VALUES = [0, 1, 3, 8, 9, 10, 11]
SCL_VALID_VALUES = [2, 4, 5, 6, 7]

# ============================================================================
# PARAMETER BILATERAL FILTER & BICUBIC RESAMPLING (ALGORITMA V2)
# ============================================================================
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 0.05
BILATERAL_SIGMA_SPACE = 5.0

# ============================================================================
# THRESHOLD INDEKS SPEKTRAL (ALGORITMA V2 - LSWI & MULTITEMPORAL DIFFERENTIAL)
# ============================================================================
# Tekstur NIR: Standar Deviasi Lokal 5x5 (sawah homogen < 0.045)
TH_SIGMA_NIR = 0.045
TEXTURE_WINDOW_SIZE = 5

# Aturan Sawah 2018 (2 Fase: Vegetatif & Genangan Air Subak)
# 1. Fase Vegetatif
TH_NDVI_SAWAH_VEG = 0.45
TH_LSWI_SAWAH_VEG = 0.18

# 2. Fase Genangan Subak / Pengolahan Tanah
TH_NDVI_SAWAH_WATER_MIN = 0.10
TH_NDVI_SAWAH_WATER_MAX = 0.45
TH_LSWI_SAWAH_WATER = 0.25
TH_NDBI_SAWAH_WATER = -0.10

# Aturan Target Konversi (Vila Tropis & Bangunan 2026)
TH_DELTA_NDBI = 0.10       # Δ NDBI > 0.10 (material kedap air / atap / semen bertambah)
TH_DELTA_LSWI = -0.05      # Δ LSWI < -0.05 (kelembapan / fasa basah sawah hilang drastis)
TH_DELTA_BSI = 0.10        # Δ BSI > 0.10 (lahan urukan / tanah konstruksi)
TH_NDBI_BUILT_2026 = 0.05  # NDBI 2026 terbangun

# ============================================================================
# OPERASI MORFOLOGI & CONNECTED COMPONENT ANALYSIS (CCA)
# ============================================================================
# Sawah Awal: Ellipse 3x3 + CCA >= 15 piksel (1.500 m²)
MORPH_SAWAH_KERNEL_SHAPE = "ellipse"
MORPH_SAWAH_KERNEL_SIZE = 3
MIN_SAWAH_PIXELS = 15

# Konversi / Bangunan: Rectangular 2x2 (menjaga kavling vila kecil tidak terhapus)
MORPH_BUILD_KERNEL_SHAPE = "rect"
MORPH_BUILD_KERNEL_SIZE = 2
MIN_CONVERSION_PIXELS = 5   # 500 m² (kavling vila / perumahan)

# Data Referensi Resmi Dinas Pertanian / Satu Data Badung
REF_KUTA_UTARA_HA = 871.86

# ============================================================================
# OPENEO CONFIGURATION (CDSE)
# ============================================================================
OPENEO_BACKEND_URL = "openeo.dataspace.copernicus.eu"
OPENEO_COLLECTION = "SENTINEL2_L2A"

# ============================================================================
# VALIDASI HIGH-RES
# ============================================================================
ESRI_IMAGERY_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ESRI_ZOOM_LEVEL = 17

# ============================================================================
# OUTPUT FILE NAMES
# ============================================================================
COMPOSITE_2018 = PROCESSED_DIR / "composite_2018_oct.tif"
COMPOSITE_2026 = PROCESSED_DIR / "composite_2026_oct.tif"

NDVI_2018 = INDICES_DIR / "ndvi_2018.tif"
NDVI_2026 = INDICES_DIR / "ndvi_2026.tif"
LSWI_2018 = INDICES_DIR / "lswi_2018.tif"
LSWI_2026 = INDICES_DIR / "lswi_2026.tif"
NDBI_2018 = INDICES_DIR / "ndbi_2018.tif"
NDBI_2026 = INDICES_DIR / "ndbi_2026.tif"
NDWI_2018 = INDICES_DIR / "ndwi_2018.tif"
NDWI_2026 = INDICES_DIR / "ndwi_2026.tif"
BSI_2018 = INDICES_DIR / "bsi_2018.tif"
BSI_2026 = INDICES_DIR / "bsi_2026.tif"
TEXTURE_NIR_2018 = INDICES_DIR / "texture_nir_2018.tif"
TEXTURE_NIR_2026 = INDICES_DIR / "texture_nir_2026.tif"

# Hasil deteksi
CANDIDATE_MASK = RESULTS_DIR / "candidate_transition.tif"
CANDIDATE_MORPHED = RESULTS_DIR / "candidate_transition_morphed.tif"
CONVERSION_MULTICLASS = RESULTS_DIR / "conversion_multiclass_morphed.tif"
CONVERSION_POLYGONS = RESULTS_DIR / "conversion_polygons.geojson"

# Luaran Peta & Statistik
DUALMAP_HTML = OUTPUT_MAPS / "peta_dualmap_klaster.html"
KECAMATAN_BREAKDOWN_CSV = OUTPUT_STATS / "kecamatan_breakdown.csv"
ACCURACY_REPORT_CSV = OUTPUT_STATS / "accuracy_report.csv"
FINAL_STATS_CSV = OUTPUT_STATS / "final_statistics.csv"
VALIDATION_POINTS_GEOJSON = PROJECT_ROOT / "output" / "validation" / "validation_points.geojson"

# ============================================================================
# KONFIGURASI EAS v4.0 - HYBRID PCD + RANDOM FOREST (OFFLINE PIPELINE)
# ============================================================================
RF_DATA_DIR = DATA_DIR / "rf"
TRAINING_DIR = DATA_DIR / "training"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_VALIDATION = PROJECT_ROOT / "output" / "validation"

LULC_CLASSES = {
    1: "Sawah",
    2: "Hutan / Kebun",
    3: "Lahan Terbangun / Vila",
    4: "Tanah Terbuka / Konstruksi",
    5: "Badan Air",
    6: "Semak / Rumput / Lahan Kering",
}

RF_FEATURE_NAMES = [
    "B02", "B03", "B04", "B08", "B11", "B12",
    "NDVI", "NDBI", "MNDWI", "BSI", "EVI",
    "TEX_NIR_STD5", "TEX_NDVI_STD5",
    "NDVI_P90", "NDVI_P10", "NDVI_RANGE",
    "LSWI_P90", "LSWI_RANGE",
    "ELEVATION", "SLOPE",
]

# Input & intermediate raster RF
RF_S2_2018 = RF_DATA_DIR / "s2_composite_2018.tif"
RF_S2_2026 = RF_DATA_DIR / "s2_composite_2026.tif"
RF_DEM_SLOPE = RF_DATA_DIR / "dem_slope_badung.tif"
RF_WORLDCOVER = RF_DATA_DIR / "esa_worldcover_2021.tif"
RF_FEATURES_2018 = RF_DATA_DIR / "features_2018.tif"
RF_FEATURES_2026 = RF_DATA_DIR / "features_2026.tif"

# Sampel latih/uji & model
RF_SAMPLES_2018 = TRAINING_DIR / "samples_2018.geojson"
RF_SAMPLES_2026 = TRAINING_DIR / "samples_2026.geojson"
RF_MODEL_2018 = MODELS_DIR / "rf_badung_2018.joblib"
RF_MODEL_2026 = MODELS_DIR / "rf_badung_2026.joblib"

# Hasil klasifikasi & deteksi perubahan RF
RF_LULC_2018 = RF_DATA_DIR / "lulc_2018.tif"
RF_LULC_2026 = RF_DATA_DIR / "lulc_2026.tif"
RF_CONVERSION_MULTICLASS = RESULTS_DIR / "rf_conversion_multiclass.tif"
RF_CONVERSION_POLYGONS = RESULTS_DIR / "rf_conversion_polygons.geojson"

# Statistik & validasi RF
RF_KECAMATAN_CSV = OUTPUT_STATS / "rf_kecamatan_breakdown.csv"
RF_FINAL_STATS_CSV = OUTPUT_STATS / "rf_final_statistics.csv"
RF_TRANSITION_CSV = OUTPUT_STATS / "rf_transition_matrix.csv"
RF_ACCURACY_CSV = OUTPUT_STATS / "rf_accuracy_report.csv"
RF_PER_CLASS_CSV = OUTPUT_STATS / "rf_per_class_metrics.csv"
RF_FEATURE_IMP_CSV = OUTPUT_STATS / "rf_feature_importance.csv"
RF_VALIDATION_POINTS = OUTPUT_VALIDATION / "rf_validation_points.geojson"

# ESRI World Imagery Wayback (Citra Resolusi Sub-Meter 2018 vs 2026) & Ground Truth Visual
WAYBACK_2018_URL = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/"
    "World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/23448/{z}/{y}/{x}"
)
WAYBACK_2017_URL = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/"
    "World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/577/{z}/{y}/{x}"
)
WAYBACK_2020_CLEAR_URL = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/"
    "World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/32645/{z}/{y}/{x}"
)
EOX_S2_CLOUDLESS_2018_URL = (
    "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2018_3857/default/g/{z}/{y}/{x}.jpg"
)
WAYBACK_2026_URL = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/"
    "World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/3692/{z}/{y}/{x}"
)
GROUND_TRUTH_GEOJSON = OUTPUT_VALIDATION / "ground_truth_badung_2018_2026.geojson"
GROUND_TRUTH_CSV = OUTPUT_STATS / "ground_truth_visual_accuracy.csv"

# Konfigurasi Khusus Kecamatan Kuta Utara (Retraining RF)
KUTA_UTARA_BOUNDARY = BOUNDARY_DIR / "kuta_utara_boundary.geojson"
KU_SAMPLES_2018 = TRAINING_DIR / "kuta_utara_samples_2018.geojson"
KU_SAMPLES_2026 = TRAINING_DIR / "kuta_utara_samples_2026.geojson"
KU_LULC_CLASSES = {
    1: "Sawah",
    2: "Hutan / Kebun",
    3: "Lahan Terbangun",
    4: "Lahan Terbuka & Semak",
}
KU_MODEL_2018 = MODELS_DIR / "rf_kuta_utara_2018.joblib"
KU_MODEL_2026 = MODELS_DIR / "rf_kuta_utara_2026.joblib"
KU_LULC_2018 = RF_DATA_DIR / "ku_lulc_2018.tif"
KU_LULC_2026 = RF_DATA_DIR / "ku_lulc_2026.tif"
KU_CONVERSION_MULTICLASS = RESULTS_DIR / "ku_conversion_multiclass.tif"
KU_CONVERSION_POLYGONS = RESULTS_DIR / "ku_conversion_polygons.geojson"
KU_ACCURACY_CSV = OUTPUT_STATS / "ku_accuracy_report.csv"
KU_PER_CLASS_CSV = OUTPUT_STATS / "ku_per_class_metrics.csv"
KU_FEATURE_IMP_CSV = OUTPUT_STATS / "ku_feature_importance.csv"
KU_ABLATION_CSV = OUTPUT_STATS / "ku_ablation_study.csv"
KU_MODEL_COMP_CSV = OUTPUT_STATS / "ku_model_comparison.csv"
KU_TRANSITION_CSV = OUTPUT_STATS / "ku_transition_matrix.csv"
KU_FINAL_STATS_CSV = OUTPUT_STATS / "ku_final_statistics.csv"
KU_RULEBASED_VS_RF_CSV = OUTPUT_STATS / "ku_rulebased_vs_rf.csv"
KU_TRANSITION_VAL_DIR = DATA_DIR / "validation"
KU_TRANSITION_VAL_SAMPLES = KU_TRANSITION_VAL_DIR / "kuta_utara_transition_validation.geojson"
KU_TRANSITION_STRATA_CSV = OUTPUT_STATS / "ku_transition_strata_weights.csv"

# Metadata grid raster master (identik dengan features_2018.tif / 2026.tif)
# agar penambahan titik sampel manual tidak bergantung pada file GeoTIFF lokal
MASTER_CRS = "EPSG:32750"
MASTER_ORIGIN_X = 289250.0
MASTER_ORIGIN_Y = 9088800.0
MASTER_PIXEL_SIZE = 10.0
MASTER_WIDTH = 1816
MASTER_HEIGHT = 6749
