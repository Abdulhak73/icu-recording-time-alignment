# ==============================================================================
# 01_yardimcilar.py — Genel yardımcı fonksiyonlar
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : — (statik değişken listesi, model adları, tohum sabitleme, SQL yardımcıları)
# Ürettiği çıktılar : —
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# Bölüm 3.2.2: statik hasta özellikleri
def get_stat_cols():
    cols = ['age', 'is_male', 'hx_copd', 'hx_hf', 'aki_lm', 'emergency_adm', 'has_note']
    cols += [f'lm_{L}' for L in LANDMARKS[1:]]
    if not INCLUDE_VENT_OUTCOME:
        cols.append('vent_before')
    return cols


def model_names():
    return [f'{r.upper()} {a}' for r in RNN_TYPES for a in ABLATIONS]


# Tekrarlanabilirlik: tüm rastgele sayı üreteçleri SEED ile sabitlenir (Tablo 3.3)
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ids_sql(values):
    return ', '.join(str(v) for v in values)


def hr_expr(t):
    return f"CAST(FLOOR(DATETIME_DIFF({t}, st.intime, MINUTE) / 60) AS INT64)"


def safe_tag(name):
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')
