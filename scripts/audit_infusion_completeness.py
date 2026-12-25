# ==============================================================================
# YBÜ KAYIT TAMLIĞI KONTROLÜ — kendi başına çalışan Colab hücresi (yalnızca toplu sayım)
# ------------------------------------------------------------------------------
# Soru: 2020–2022'de vazopressörlerin YBÜ infüzyon kaydında (inputevents) azalması gerçek mi,
# yoksa kayıt eksikliği mi?
#   (1) Dönem başına: hiç inputevents satırı olmayan YBÜ yatışı oranı; hiç chartevents satırı
#       olmayan yatış oranı (karşılaştırma için).
#   (2) eMAR'da YBÜ yatışı SÜRESİ İÇİNDE (intime–outtime) norepinefrin / vazopressin /
#       fenilefrin / epinefrin uygulanmış yatışlardan, inputevents'te aynı ilacın
#       herhangi bir kodu bulunanların oranı (dönem ve ilaç bazında).
# Çıktı: ciktilar_yayin/icu_kayit_tamligi/*.csv ve icu_kayit_tamligi.zip; 11'den küçük sayımlar "<11".
# ==============================================================================
import os, sys, json, zipfile, subprocess
import pandas as pd

GCP_PROJE_KIMLIGI = ''   # boş bırakılırsa hesabınızdaki projeden otomatik bulunur
MAKALE = '/content/drive/MyDrive/makale_calismalari'
CIKTI = os.path.join(MAKALE, 'ciktilar_yayin')
KUCUK = 11
TABLOLAR = {
    'v2.2': ('physionet-data.mimiciv_2_2_hosp', 'physionet-data.mimiciv_2_2_icu'),
    'v3.1': ('physionet-data.mimiciv_3_1_hosp', 'physionet-data.mimiciv_3_1_icu'),
}
# İlaç → (eMAR ad deseni, inputevents itemid'leri: tez + aynı ilacın yeni kodları)
ILACLAR = {
    'norepinefrin': (r'norepi|levophed', [221906]),
    'vazopressin':  (r'vasopressin', [222315]),
    'fenilefrin':   (r'phenyleph|neo.?synephrine', [221749, 229630, 229632]),
    'epinefrin':    (r'^epineph|[^a-z]epineph', [221289, 229617]),
}

from google.colab import drive, auth
if not os.path.isdir('/content/drive/MyDrive'):
    drive.mount('/content/drive')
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
q = lambda sql: client.query(sql).to_dataframe()


def gizle(df, sayim, oranlar=()):
    df = df.copy()
    for k in sayim:
        v = pd.to_numeric(df[k], errors='coerce')
        kucuk = v.notna() & (v < KUCUK)
        df[k] = [('<11' if kk else ('' if pd.isna(x) else int(x))) for x, kk in zip(v, kucuk)]
        for o in oranlar:
            df[o] = df[o].astype(object).where(~kucuk, '<11')
    return df


od = os.path.join(CIKTI, 'icu_kayit_tamligi'); os.makedirs(od, exist_ok=True)
t1_hepsi, t2_hepsi = [], []
for surum, (_vh, _vi) in TABLOLAR.items():
    print(f'\n=== {surum} ===')
    # (1) Hiç inputevents / chartevents satırı olmayan yatışlar
    t1 = q(f"""
    WITH ie AS (SELECT DISTINCT stay_id FROM `{_vi}.inputevents`),
         ce AS (SELECT DISTINCT stay_id FROM `{_vi}.chartevents`)
    SELECT p.anchor_year_group AS donem, COUNT(*) AS yatis,
           COUNTIF(ie.stay_id IS NULL) AS inputevents_yok,
           COUNTIF(ce.stay_id IS NULL) AS chartevents_yok
    FROM `{_vi}.icustays` s JOIN `{_vh}.patients` p USING (subject_id)
    LEFT JOIN ie USING (stay_id) LEFT JOIN ce USING (stay_id)
    GROUP BY 1 ORDER BY 1""")
    t1['inputevents_yok_%'] = (100 * t1.inputevents_yok / t1.yatis).round(2)
    t1['chartevents_yok_%'] = (100 * t1.chartevents_yok / t1.yatis).round(2)
    t1.insert(0, 'Sürüm', surum)
    t1_hepsi.append(gizle(t1, ['yatis', 'inputevents_yok', 'chartevents_yok'],
                          ['inputevents_yok_%', 'chartevents_yok_%']))

    # (2) eMAR'da YBÜ süresi içinde uygulanmış → inputevents'te var mı?
    for ilac, (desen, kodlar) in ILACLAR.items():
        t2 = q(f"""
        WITH em AS (
          SELECT DISTINCT s.stay_id
          FROM `{_vh}.emar` e
          JOIN `{_vi}.icustays` s ON s.hadm_id = e.hadm_id
           AND e.charttime >= s.intime AND e.charttime <= s.outtime
          WHERE REGEXP_CONTAINS(LOWER(e.medication), r'{desen}')
            AND REGEXP_CONTAINS(LOWER(IFNULL(e.event_txt, '')), r'administered|started|new bag|restarted|rate change')
        ),
        ie AS (SELECT DISTINCT stay_id FROM `{_vi}.inputevents` WHERE itemid IN ({','.join(map(str, kodlar))}))
        SELECT p.anchor_year_group AS donem,
               COUNT(*) AS emar_yatis, COUNTIF(ie.stay_id IS NOT NULL) AS inputevents_de_var
        FROM em JOIN `{_vi}.icustays` s USING (stay_id) JOIN `{_vh}.patients` p USING (subject_id)
        LEFT JOIN ie USING (stay_id)
        GROUP BY 1 ORDER BY 1""")
        t2['inputevents_de_var_%'] = (100 * t2.inputevents_de_var / t2.emar_yatis).round(1)
        t2.insert(0, 'İlaç', ilac); t2.insert(0, 'Sürüm', surum)
        t2_hepsi.append(gizle(t2, ['emar_yatis', 'inputevents_de_var'], ['inputevents_de_var_%']))

T1 = pd.concat(t1_hepsi, ignore_index=True)
T2 = pd.concat(t2_hepsi, ignore_index=True)
pd.set_option('display.width', 200)
print('\n(1) Hiç kaydı olmayan YBÜ yatışları\n', T1.to_string(index=False))
print('\n(2) eMAR’da YBÜ içinde uygulanan → inputevents’te de olan\n', T2.to_string(index=False))
T1.to_csv(os.path.join(od, 'kayitsiz_yatis_orani.csv'), index=False)
T2.to_csv(os.path.join(od, 'emar_inputevents_uyumu.csv'), index=False)
with open(os.path.join(od, 'ayarlar.json'), 'w') as f:
    json.dump({'ilaclar': ILACLAR, 'tablolar': TABLOLAR, 'kucuk_hucre': KUCUK}, f, indent=1)
zp = os.path.join(CIKTI, 'icu_kayit_tamligi.zip')
with zipfile.ZipFile(zp, 'w') as z:
    for fn in os.listdir(od):
        z.write(os.path.join(od, fn), arcname=os.path.join('icu_kayit_tamligi', fn))
print('\nKaydedildi:', zp, '(yalnızca toplu sayımlar)')
