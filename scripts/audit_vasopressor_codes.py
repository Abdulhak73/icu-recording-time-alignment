# ==============================================================================
# VAZOPRESSÖR KOD DENETİMİ — kendi başına çalışan Colab hücresi
# ------------------------------------------------------------------------------
# Amaç: MIMIC-IV v2.2 ve v3.1'de vazopressör itemid'lerinin dönemlere (anchor_year_group)
# göre kullanımını TOPLU olarak saymak; 2020–2022'de tezin sabit listesi dışında bir
# kod kullanılıp kullanılmadığını görmek.
# Çıktı: yalnızca toplu sayımlar (itemid × dönem). 11'den küçük hücreler "<11" olarak
# gizlenir (PhysioNet küçük hücre kuralı). Hasta kimliği yazılmaz.
# Sonuç klasörü: vazopressor_denetimi/  → zip'i paylaşabilirsiniz.
# ==============================================================================
import os, re, json, zipfile
import pandas as pd

# --- AYARLAR ---
GCP_PROJE_KIMLIGI = ''   # boş bırakılırsa hesabınızdaki projeden otomatik bulunur

# --- Ortam: BigQuery girişi ve proje kimliği ---
import sys, subprocess
from google.colab import auth
auth.authenticate_user()
try:
    from google.cloud import bigquery
    import db_dtypes  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'google-cloud-bigquery', 'db-dtypes'], check=True)
    from google.cloud import bigquery

if not GCP_PROJE_KIMLIGI.strip():
    GCP_PROJE_KIMLIGI = os.environ.get('GCP_PROJECT_ID', '')
if not GCP_PROJE_KIMLIGI.strip():
    r = subprocess.run(['gcloud', 'projects', 'list', '--format=value(projectId)'], capture_output=True, text=True, timeout=120)
    projeler = r.stdout.split()
    if len(projeler) != 1:
        raise ValueError(f"GCP proje kimliğini en üstteki GCP_PROJE_KIMLIGI satırına yazın. Hesaptaki projeler: {projeler}")
    GCP_PROJE_KIMLIGI = projeler[0]
print('GCP projesi bulundu.')
client = bigquery.Client(project=GCP_PROJE_KIMLIGI)

# Sabit, sürümü belirtilmiş tablo adları.
SURUMLER = {
    'v2.2': ('physionet-data.mimiciv_2_2_hosp', 'physionet-data.mimiciv_2_2_icu'),
    'v3.1': ('physionet-data.mimiciv_3_1_hosp', 'physionet-data.mimiciv_3_1_icu'),
}
TEZ_LISTESI = [221906, 221289, 221662, 222315, 221749]
# Ad ile arama (büyük/küçük harf duyarsız). Geniş tutuldu; inotroplar ayrıca işaretlenir.
DESEN = r'(norepi|noradren|levophed|epineph|adrenalin|phenyleph|neo.?synephrine|vasopressin|pitressin|dopamin|dobutamin|milrinon|angiotensin|giapreza|ephedrin|isoproterenol|isuprel|methylene blue)'
KUCUK = 11
CIKTI = 'vazopressor_denetimi'
os.makedirs(CIKTI, exist_ok=True)


def q(sql):
    return client.query(sql).to_dataframe()


def gizle(df, kolonlar, yuzdeler=None):
    """Küçük hücreleri '<11' yapar; ilgili yüzde kolonlarını da gizler (geri hesaplanmasın diye)."""
    df = df.copy()
    yuzdeler = yuzdeler or {}
    for k in kolonlar:
        v = pd.to_numeric(df[k], errors='coerce')
        kucuk = v.notna() & (v < KUCUK)
        df[k] = [('<11' if kk else ('' if pd.isna(x) else int(x))) for x, kk in zip(v, kucuk)]
        for y in yuzdeler.get(k, []):
            df[y] = df[y].astype(object).where(~kucuk, '<11')
    return df


sonuclar = {}
for surum, (_vh, _vi) in SURUMLER.items():
    print(f'\n=== {surum} ===')
    # 1) d_items: ada göre vazopressör adayları
    items = q(f"""
        SELECT itemid, label, abbreviation, linksto, category, unitname
        FROM `{_vi}.d_items`
        WHERE REGEXP_CONTAINS(LOWER(label), r'{DESEN}')
           OR REGEXP_CONTAINS(LOWER(IFNULL(abbreviation,'')), r'{DESEN}')
           OR itemid IN ({','.join(map(str, TEZ_LISTESI))})
        ORDER BY itemid""")
    items['tez_listesinde'] = items.itemid.isin(TEZ_LISTESI)
    items.to_csv(f'{CIKTI}/{surum}_d_items_vazopressor_adaylari.csv', index=False)
    ids = ','.join(map(str, items.itemid.tolist()))

    # 2) inputevents: itemid × dönem (satır, ICU yatışı, hasta sayısı)
    say = q(f"""
        SELECT ie.itemid, p.anchor_year_group AS donem,
               COUNT(*) AS satir, COUNT(DISTINCT ie.stay_id) AS yatis,
               COUNT(DISTINCT ie.subject_id) AS hasta
        FROM `{_vi}.inputevents` ie
        JOIN `{_vh}.patients` p USING (subject_id)
        WHERE ie.itemid IN ({ids})
        GROUP BY 1, 2""")
    say = say.merge(items[['itemid', 'label', 'tez_listesinde']], on='itemid', how='left')

    # 3) Payda: dönem başına ICU yatışı
    payda = q(f"""
        SELECT p.anchor_year_group AS donem, COUNT(DISTINCT i.stay_id) AS toplam_yatis
        FROM `{_vi}.icustays` i JOIN `{_vh}.patients` p USING (subject_id)
        GROUP BY 1""")
    say = say.merge(payda, on='donem', how='left')
    say['yatis_yuzde'] = (100 * say.yatis / say.toplam_yatis).round(2)
    say = say.sort_values(['itemid', 'donem'])

    # 4) Dönem başına herhangi bir tez-listesi vazopressörü alan yatış oranı
    tez = q(f"""
        SELECT p.anchor_year_group AS donem, COUNT(DISTINCT ie.stay_id) AS tez_vazo_yatis
        FROM `{_vi}.inputevents` ie JOIN `{_vh}.patients` p USING (subject_id)
        WHERE ie.itemid IN ({','.join(map(str, TEZ_LISTESI))})
        GROUP BY 1""").merge(payda, on='donem')
    genis = q(f"""
        SELECT p.anchor_year_group AS donem, COUNT(DISTINCT ie.stay_id) AS genis_vazo_yatis
        FROM `{_vi}.inputevents` ie JOIN `{_vh}.patients` p USING (subject_id)
        WHERE ie.itemid IN ({ids})
        GROUP BY 1""")
    oran = tez.merge(genis, on='donem', how='outer')
    oran['tez_yuzde'] = (100 * oran.tez_vazo_yatis / oran.toplam_yatis).round(2)
    oran['genis_yuzde'] = (100 * oran.genis_vazo_yatis / oran.toplam_yatis).round(2)
    oran = oran.sort_values('donem')

    # 5) Hastane tarafı çapraz kontrol: eMAR'da vazopressör adları (dönem başına hasta sayısı)
    try:
        emar = q(f"""
            SELECT p.anchor_year_group AS donem,
                   REGEXP_EXTRACT(LOWER(e.medication), r'{DESEN}') AS ilac,
                   COUNT(*) AS satir, COUNT(DISTINCT e.subject_id) AS hasta
            FROM `{_vh}.emar` e JOIN `{_vh}.patients` p USING (subject_id)
            WHERE REGEXP_CONTAINS(LOWER(e.medication), r'{DESEN}')
            GROUP BY 1, 2 ORDER BY 2, 1""")
    except Exception as ex:
        print('eMAR sorgusu atlandı:', ex)
        emar = pd.DataFrame()

    gizle(say, ['satir', 'yatis', 'hasta'], {'yatis': ['yatis_yuzde']}).to_csv(f'{CIKTI}/{surum}_inputevents_itemid_donem.csv', index=False)
    gizle(oran, ['tez_vazo_yatis', 'genis_vazo_yatis', 'toplam_yatis'], {'tez_vazo_yatis': ['tez_yuzde'], 'genis_vazo_yatis': ['genis_yuzde']}).to_csv(f'{CIKTI}/{surum}_donem_vazopressor_orani.csv', index=False)
    if len(emar):
        gizle(emar, ['satir', 'hasta']).to_csv(f'{CIKTI}/{surum}_emar_vazopressor_donem.csv', index=False)

    print(gizle(oran, ['tez_vazo_yatis', 'genis_vazo_yatis', 'toplam_yatis'], {'tez_vazo_yatis': ['tez_yuzde'], 'genis_vazo_yatis': ['genis_yuzde']}).to_string(index=False))
    # Tez listesinde olmayan ama 2020–2022'de kullanılan kodlar
    yeni = say[(~say.tez_listesinde) & (say.donem == '2020 - 2022')]
    if len(yeni):
        print('\nTez listesi DIŞINDA, 2020–2022’de kullanılan adaylar:')
        print(gizle(yeni, ['satir', 'yatis', 'hasta'], {'yatis': ['yatis_yuzde']})[['itemid', 'label', 'satir', 'yatis', 'yatis_yuzde']].to_string(index=False))
    sonuclar[surum] = oran

# 6) Aynı dönemler için v2.2 ile v3.1 karşılaştırması (2008–2019 verisi iki sürümde tutarlı mı?)
if len(sonuclar) == 2:
    k = sonuclar['v2.2'][['donem', 'tez_yuzde', 'genis_yuzde']].merge(
        sonuclar['v3.1'][['donem', 'tez_yuzde', 'genis_yuzde']], on='donem', how='outer', suffixes=('_v22', '_v31'))
    k.to_csv(f'{CIKTI}/surum_karsilastirma.csv', index=False)
    print('\nSürüm karşılaştırması (ICU yatışlarının %’si):')
    print(k.to_string(index=False))

with open(f'{CIKTI}/ayarlar.json', 'w') as f:
    json.dump({'tez_listesi': TEZ_LISTESI, 'desen': DESEN, 'kucuk_hucre': KUCUK, 'surumler': list(SURUMLER)}, f, indent=1)
with zipfile.ZipFile('vazopressor_denetimi.zip', 'w') as z:
    for fn in os.listdir(CIKTI):
        z.write(os.path.join(CIKTI, fn))
print('\nBitti: vazopressor_denetimi.zip (yalnızca toplu sayımlar).')
