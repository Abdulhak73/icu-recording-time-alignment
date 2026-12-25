# ==============================================================================
# ANA ANALİZ — tek hücrelik Colab betiği (E1–E4, E6, E7, E7b, E8, Ek takip, EK8)
# ------------------------------------------------------------------------------
# Kullanım: Colab'da GPU (T4) seçin; "1. ADIM: AYARLAR" bölümündeki yolları düzeltip çalıştırın.
# Kesilirse aynı hücreyi yeniden çalıştırın: tamamlanan sorgular ve eğitimler kontrol noktalarından okunur.
#
#   E1  : girdi tanımları K1–K7 (zamansal sızıntı denetimi)
#   E2  : zamansal doğrulama (eğitim 2008–2013, doğrulama 2014–2016, test 2017–2019)
#   E3  : radyoloji metninin koşullu katkısı (tabakalar, heterojenlik)
#   E4  : güçlü referans modeller ve metin temsilleri
#   E6  : karar eğrisi, kalibrasyon, alarm yükü, alt gruplar (eğitim yok)
#   E7  : eICU-CRD v2.0'da kısmi dış doğrulama;  E7b: taşınan eşik için hastane-kümeli GA'lar
#   E8  : K2 / K5 / K7 / K7s, 5 tohum
#   EK  : erken YBÜ taburculuğu duyarlılık analizi ve hasta başına tekrar eden alarmlar
#   EK8 : eğitimsiz ek hesaplar (storetime eksikliği, saatlik birleştirme, kümeli GA'lar, benzersiz hasta)
#
# Tez kodu (kaynak_kod/) değiştirilmez, yalnızca okunur. Çıktılar:
#   <CIKTI>/E1 … E8, Ek_takip, EK8, Kohort  -> toplu tablolar ve grafikler (paylaşılabilir)
#   <CIKTI>/hasta_duzeyi_PAYLASMAYIN        -> hasta düzeyi; PhysioNet DUA gereği PAYLAŞMAYIN
#   <MAKALE>/makale_toplu_sonuclar.zip      -> yalnızca toplu tablolar
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. ADIM: AYARLAR (yalnızca burayı düzenleyin)
# ------------------------------------------------------------------------------
import os, sys
GCP_PROJE_KIMLIGI = ''   # ← BURAYA tezde kullandığınız Google Cloud proje kimliğini yazın, ör. 'mimic-arastirma-123456'.
                         #   Boş bırakırsanız hesabınızdaki projeler listelenir; tek proje varsa o kullanılır.

KAYNAK_KOD = '/content/drive/MyDrive/kaynak_kod'                    # tezin kod klasörü
TEZ_CIKTI  = os.path.join(KAYNAK_KOD, 'outputs_clinicalbert_rnn')   # tezin çıktı klasörü (yalnızca okunur)
MAKALE     = '/content/drive/MyDrive/makale_calismalari'            # yeni çıktıların yazılacağı klasör
CIKTI      = os.path.join(MAKALE, 'ciktilar_yayin')     # boş/yeni bir klasör olmalı (eski kontrol noktaları karışmasın)
TEZ_VAZOPRESSOR = (221906, 221289, 221662, 222315, 221749)   # tezin sabit listesi (00_ayarlar.py)
YENI_KODLAR     = (229630, 229632, 229617)                   # aynı ilaçların yeni kodları (fenilefrin ×2, epinefrin)
ANJIYOTENSIN_EKLE = False   # True: 229764 ve 229709 (Angiotensin II) de eklenir (makalede kullanılmadı)
VAZOPRESSOR_LISTESI = TEZ_VAZOPRESSOR + YENI_KODLAR + ((229764, 229709) if ANJIYOTENSIN_EKLE else ())
BEKLENEN_KOHORT = (13802, 733)  # makaledeki kohort (örnek, pozitif)
KOHORT_SAPMASI_KABUL = False  # kohort beklentiden belirgin saparsa hücre EĞİTİMDEN ÖNCE durur; kontrol edildiyse True yapın

CALISTIR_KONTROL = True    # kohort akışı + kayıt gecikmesi
CALISTIR_E1      = True    # E1 yedi kol
CALISTIR_E2      = True    # E2 zamansal doğrulama
CALISTIR_E3      = True    # E3 metin katkısı
CALISTIR_E4      = True    # E4 metin temsilleri / füzyon
CALISTIR_E6      = True    # E6
CALISTIR_E7      = True    # E7 eICU (model MIMIC-IV’te eğitilir)
CALISTIR_E7B     = True    # eICU'da MIMIC eşiği, hastane-kümeli GA'lar (eğitim yok)
CALISTIR_E8      = True    # K2/K5/K7/K7s, 5 tohum (eğitim; kontrol noktalı)
CALISTIR_EK      = True    # erken taburculuk duyarlılığı + tekrar eden alarmlar (E8'den sonra)
CALISTIR_EK8     = True    # eğitimsiz ek hesaplar (storetime eksikliği, saatlik birleştirme, kümeli GA'lar, benzersiz hasta)
N_BOOT_EK8       = 1000    # EK8 hasta-kümeli bootstrap tekrar sayısı
N_TOHUM_IJMI     = 5       # E8 tohum sayısı
E1_KOLLARI = None          # None = yedi kolun tamamı
E2_KOLU    = 'K7_kati_tam' # 'K2_orantili' = tez tanımı
E3_KOLU    = 'K7_kati_tam'
E4_KOLU    = 'K7_kati_tam'
E6_KOLU    = 'K7_kati_tam'
E7_KOLU    = 'K7_kati_tam'
N_TOHUM_E7 = 5             # GRU tohumları (LR deterministik, bir kez)
N_TOHUM_E1 = 1             # 1 = tezdeki tohumlar
N_TOHUM_E2 = 5             # protokol: 5 tohum
N_TOHUM_E3 = 5             # protokol: 5 tohum
N_TOHUM_E4 = 5             # derin modeller için; E3 ile aynı 5 tohum (süre kısıtlıysa 3 yapılabilir)
E4_CXR_BERT = True         # False: CXR-BERT kolları atlanır (Hugging Face indirmesi gerekmez)
N_BOOT     = 2000          # protokol: hasta-kümeli eşleştirilmiş bootstrap
COLAB      = True          # Colab dışında çalıştırıyorsanız False

# ------------------------------------------------------------------------------
# 2. ADIM: ORTAM
# ------------------------------------------------------------------------------
if COLAB:
    import subprocess
    from google.colab import drive
    drive.mount('/content/drive')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'captum', 'google-cloud-bigquery',
                    'db-dtypes', 'transformers', 'shap', 'xgboost', 'lightgbm'], check=True)
os.makedirs(MAKALE, exist_ok=True)


def _proje_kimligi_bul(verilen):
    """BigQuery sorgu ücretinin yazılacağı GCP projesi. Boşsa veya örnek değer kaldıysa, giriş yapılan
    Google hesabındaki projeler listelenir."""
    verilen = (verilen or '').strip()
    if verilen and not verilen.startswith('BURAYA'):
        return verilen
    import subprocess
    if COLAB:
        from google.colab import auth
        auth.authenticate_user()
    try:
        r = subprocess.run(['gcloud', 'projects', 'list', '--format=value(projectId)'],
                           capture_output=True, text=True, timeout=120)
        projeler = r.stdout.split()
    except Exception as e:
        projeler = []
        print('gcloud ile proje listesi alınamadı:', e)
    if len(projeler) == 1:
        print('GCP proje kimliği otomatik bulundu:', projeler[0])
        return projeler[0]
    raise ValueError(
        'GCP proje kimliği girilmedi. Dosyanın başındaki şu satıra proje kimliğinizi yazın:\n'
        "    GCP_PROJE_KIMLIGI = 'proje-kimliginiz'\n"
        + (f'Hesabınızdaki projeler: {projeler}' if projeler else
           'Hesabınızda proje bulunamadı; kimliği https://console.cloud.google.com adresinin üst çubuğundan alabilirsiniz.'))


GCP_PROJE_KIMLIGI = _proje_kimligi_bul(GCP_PROJE_KIMLIGI)
os.environ['GCP_PROJECT_ID'] = GCP_PROJE_KIMLIGI


def _kaynak_kod_bul(verilen):
    """Verilen yol yoksa Drive'da calistir.py + 00_ayarlar.py içeren klasörü arar; bulamazsa
    Drive'daki kaynak_kod.zip dosyasını /content/kaynak_kod içine açar."""
    if os.path.exists(os.path.join(verilen, 'calistir.py')):
        return verilen
    kok = '/content/drive/MyDrive' if os.path.isdir('/content/drive/MyDrive') else os.path.expanduser('~')
    print(f'{verilen} bulunamadı; {kok} içinde tez kodu aranıyor...')
    adaylar, ziplar = [], []
    for d, alt, dosyalar in os.walk(kok):
        alt[:] = [a for a in alt if not a.startswith('.') and a not in ('outputs_clinicalbert_rnn', 'hasta_duzeyi_PAYLASMAYIN', 'kontrol_noktalari')]
        if 'calistir.py' in dosyalar and '00_ayarlar.py' in dosyalar:
            adaylar.append(d)
        ziplar += [os.path.join(d, f) for f in dosyalar if f.lower() == 'kaynak_kod.zip']
    if adaylar:
        print('  Bulunan tez kodu klasörleri:', adaylar, '-> kullanılan:', adaylar[0])
        return adaylar[0]
    if ziplar:
        import zipfile
        print('  kaynak_kod.zip bulundu, açılıyor:', ziplar[0])
        zipfile.ZipFile(ziplar[0]).extractall('/content')
        for d, _, dosyalar in os.walk('/content'):
            if 'calistir.py' in dosyalar and '00_ayarlar.py' in dosyalar and '/drive/' not in d:
                return d
    raise FileNotFoundError('Tez kodu (calistir.py, 00_ayarlar.py) Drive\'da bulunamadı. kaynak_kod klasörünü '
                            've tezin outputs_clinicalbert_rnn klasörünü Drive\'a yükleyip KAYNAK_KOD yolunu düzeltin.')


_eski_kk = KAYNAK_KOD
KAYNAK_KOD = _kaynak_kod_bul(KAYNAK_KOD)
if TEZ_CIKTI == os.path.join(_eski_kk, 'outputs_clinicalbert_rnn'):
    TEZ_CIKTI = os.path.join(KAYNAK_KOD, 'outputs_clinicalbert_rnn')
if not os.path.isdir(TEZ_CIKTI):
    print(f'UYARI: tez çıktı klasörü yok ({TEZ_CIKTI}). Deneyler yine çalışır; ancak ClinicalBERT gömmeleri '
          'yeniden hesaplanır (daha uzun sürer) ve tez tekrar kontrolü atlanır.')
print('KAYNAK_KOD =', KAYNAK_KOD, '| TEZ_CIKTI =', TEZ_CIKTI)


# ==============================================================================
# ORTAK KOD (makale_ortak.py)
# ==============================================================================
# ==============================================================================
# makale_ortak.py — Makale deneyleri (E1 sızıntı kolları, E2 zamansal doğrulama) için ortak kod
# ------------------------------------------------------------------------------
# Bu dosya tez kodunu DEĞİŞTİRMEZ. Tez modüllerini (kaynak_kod/) kendi ad alanına yükler,
# yalnızca okur ve fonksiyonlarını yeniden kullanır. Tüm yeni çıktılar ayrı bir klasöre yazılır:
#   <CIKTI_DIZINI>/E1, <CIKTI_DIZINI>/E2            -> yalnızca toplu (özet) tablolar, paylaşılabilir
#   <CIKTI_DIZINI>/hasta_duzeyi_PAYLASMAYIN          -> veri önbelleği, OOF tahminleri (MIMIC DUA:
#                                                       üçüncü kişilerle veya çevrimiçi araçlarla paylaşmayın)
#
# Protokol: "Faz 0: Literatür, özgünlük ve deney protokolü" belgesi, Bölüm 5–6 (E1, E2).
# ==============================================================================
import gc
import json
import os
import runpy
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# ------------------------------------------------------------------------------
# 0. Tez kodunun yüklenmesi
# ------------------------------------------------------------------------------
def tez_yukle(kaynak_kod_dizini, tez_cikti_dizini, cikti_dizini):
    """Tez modüllerini (00–16) tek ad alanına yükler (calistir.yukle(calistir=False)).
    Tez çıktı klasörü yalnızca okunur. Gömme önbelleği gibi dosyalar özel klasöre kopyalanır;
    tezin kendi klasörüne hiçbir şey yazılmaz."""
    kaynak_kod_dizini = os.path.abspath(kaynak_kod_dizini)
    tez_cikti_dizini = os.path.abspath(tez_cikti_dizini)
    cikti_dizini = os.path.abspath(cikti_dizini)
    ozel = os.path.join(cikti_dizini, 'hasta_duzeyi_PAYLASMAYIN')
    for d in [cikti_dizini, ozel, os.path.join(cikti_dizini, 'E1'), os.path.join(cikti_dizini, 'E2')]:
        os.makedirs(d, exist_ok=True)
    eski = os.getcwd()
    try:
        os.chdir(kaynak_kod_dizini)
        cal = runpy.run_path(os.path.join(kaynak_kod_dizini, 'calistir.py'), run_name='kutuphane')
        ns = cal['yukle'](calistir=False)
    finally:
        os.chdir(eski)
    # Tezin fonksiyonları OUT_DIR'i çağrı anında okur. Özel klasöre yönlendirilir ki
    # gömme önbelleği vb. tezin klasörüne yazılmasın.
    ns['OUT_DIR'] = ozel
    tez_onbellek = os.path.join(tez_cikti_dizini, ns['EMB_CACHE'])
    if os.path.exists(tez_onbellek) and not os.path.exists(os.path.join(ozel, ns['EMB_CACHE'])):
        shutil.copy2(tez_onbellek, os.path.join(ozel, ns['EMB_CACHE']))
        print('Tezin ClinicalBERT gömme önbelleği özel klasöre kopyalandı (tez klasörü değişmedi).')
    if not ns['SIZINTI_DUZELTMESI']:
        raise RuntimeError('Tez ayarlarında SIZINTI_DUZELTMESI=False. Ana analiz düzeltilmiş tanımlarla yapılmalı.')
    ns['_MAKALE'] = {'kaynak': kaynak_kod_dizini, 'tez_cikti': tez_cikti_dizini,
                     'cikti': cikti_dizini, 'ozel': ozel}
    return ns


# ------------------------------------------------------------------------------
# 1. Ek SQL sorguları (BigQuery). Tez sorgularıyla aynı filtreler; yalnızca ek sütunlar.
# ------------------------------------------------------------------------------
def sivi_kayit_sql(ns):
    """inputevents sıvı kayıtları (mL), kayıt düzeyinde. Tezle aynı filtre:
    amount > 0, amountuom = mL, starttime ∈ [intime, intime + MAX_LM).
    start_hr tezdeki hr_expr ile (dakika tabanlı) hesaplanır; böylece orantılı dağıtım birebir aynıdır."""
    ICU, MAX_LM, hr_expr = ns['ICU'], ns['MAX_LM'], ns['hr_expr']
    return f"""
WITH st AS (
    SELECT stay_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
)
SELECT st.stay_id,
    {hr_expr('inp.starttime')} AS start_hr,
    DATETIME_DIFF(inp.starttime, st.intime, SECOND) AS start_s,
    DATETIME_DIFF(inp.endtime, st.intime, SECOND) AS end_s,
    DATETIME_DIFF(COALESCE(inp.storetime, inp.endtime), st.intime, SECOND) AS store_s,
    DATETIME_DIFF(inp.endtime, inp.starttime, SECOND) AS dur_s,
    inp.amount
FROM st JOIN `{ICU}.inputevents` inp ON inp.stay_id = st.stay_id
WHERE inp.amount IS NOT NULL AND inp.amount > 0 AND LOWER(inp.amountuom) = 'ml'
  AND inp.starttime >= st.intime AND inp.starttime < DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)
"""


def chart_storetime_sql(ns):
    """Vital bulgular, GCS ve idrar çıkışı: tezdeki tanımların aynısı; erişilebilirlik saati
    charttime yerine storetime'dan (saat içindeki en geç storetime: MAX)."""
    ICU, MAX_LM, hr_expr, ids_sql = ns['ICU'], ns['MAX_LM'], ns['hr_expr'], ns['ids_sql']
    end = f"DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)"
    return f"""
WITH st AS (
    SELECT stay_id, subject_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
),
vit_raw AS (
    SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr,
        {hr_expr('COALESCE(ce.storetime, ce.charttime)')} AS store_hr,
        CASE
            WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 1 AND 300 THEN 'heart_rate'
            WHEN ce.itemid = 220210 AND ce.valuenum BETWEEN 1 AND 80 THEN 'resp_rate'
            WHEN ce.itemid IN (220052, 220181) AND ce.valuenum BETWEEN 10 AND 250 THEN 'mean_bp'
            WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 10 AND 100 THEN 'spo2'
            WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 77 AND 113 THEN 'temp_celsius'
            WHEN ce.itemid = 223762 AND ce.valuenum BETWEEN 25 AND 45 THEN 'temp_celsius'
        END AS feature,
        IF(ce.itemid = 223761, (ce.valuenum - 32) * 5 / 9, ce.valuenum) AS val
    FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
    WHERE ce.itemid IN (220045, 220210, 220052, 220181, 220277, 223761, 223762)
      AND ce.valuenum IS NOT NULL AND ce.charttime >= st.intime AND ce.charttime < {end}
),
vit AS (
    SELECT stay_id, hr, feature, AVG(val) AS val, MAX(store_hr) AS avail_hr
    FROM vit_raw WHERE feature IS NOT NULL GROUP BY stay_id, hr, feature
),
gcs_comp AS (
    SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr, ce.itemid, AVG(ce.valuenum) AS v,
        MAX({hr_expr('COALESCE(ce.storetime, ce.charttime)')}) AS store_hr
    FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
    WHERE ce.itemid IN ({ids_sql(ns['GCS_ITEMIDS'])})
      AND ce.valuenum IS NOT NULL AND ce.charttime >= st.intime AND ce.charttime < {end}
    GROUP BY st.stay_id, hr, ce.itemid
),
gcs AS (
    SELECT stay_id, hr, 'gcs' AS feature, SUM(v) AS val, MAX(store_hr) AS avail_hr
    FROM gcs_comp GROUP BY stay_id, hr
    HAVING COUNT(DISTINCT itemid) = 3
),
uo_raw AS (
    SELECT st.stay_id, {hr_expr('oe.charttime')} AS hr,
        {hr_expr('COALESCE(oe.storetime, oe.charttime)')} AS store_hr,
        IF(oe.itemid = 227488, -oe.value, oe.value) AS val
    FROM st JOIN `{ICU}.outputevents` oe ON oe.stay_id = st.stay_id
    WHERE oe.itemid IN ({ids_sql(ns['URINE_ITEMIDS'])}) AND oe.value IS NOT NULL
      AND oe.charttime >= st.intime AND oe.charttime < {end}
),
uo AS (
    SELECT stay_id, hr, 'urine_output' AS feature, SUM(val) AS val, MAX(store_hr) AS avail_hr
    FROM uo_raw GROUP BY stay_id, hr
)
SELECT stay_id, hr, feature, val, avail_hr FROM vit WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM gcs WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM uo WHERE hr BETWEEN 0 AND {MAX_LM - 1}
"""


def not_charttime_sql(ns):
    """Radyoloji raporları; tezdeki sorgunun aynısı, ancak üst sınır storetime yerine charttime'a
    göre (kol 6: raporların charttime ile hizalandığı 'sızıntılı' karşılaştırma kolu)."""
    ICU, NOTE, MAX_LM, hr_expr = ns['ICU'], ns['NOTE'], ns['MAX_LM'], ns['hr_expr']
    return f"""
WITH st AS (
    SELECT stay_id, subject_id, hadm_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
)
SELECT st.stay_id, r.note_id,
    {hr_expr('r.charttime')} AS chart_hr,
    {hr_expr('COALESCE(r.storetime, r.charttime)')} AS store_hr,
    r.text
FROM st JOIN `{NOTE}.radiology` r ON r.subject_id = st.subject_id
WHERE r.charttime >= DATETIME_SUB(st.intime, INTERVAL {ns['NOTE_LOOKBACK_H']} HOUR)
  AND r.charttime < DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)
"""


def gecikme_ozeti_sql(ns):
    """Kayıt zamanı (storetime) ile ölçüm/olay zamanı arasındaki gecikmenin toplu özeti (dakika).
    Yalnızca toplu sayılar döner; hasta düzeyi veri dönmez."""
    ICU, HOSP, NOTE, MAX_LM, ids_sql = ns['ICU'], ns['HOSP'], ns['NOTE'], ns['MAX_LM'], ns['ids_sql']
    end = f"DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)"
    q = lambda x: (f"COUNT(*) AS n, APPROX_QUANTILES({x}, 100)[OFFSET(50)] AS p50, "
                   f"APPROX_QUANTILES({x}, 100)[OFFSET(75)] AS p75, APPROX_QUANTILES({x}, 100)[OFFSET(90)] AS p90, "
                   f"APPROX_QUANTILES({x}, 100)[OFFSET(99)] AS p99, AVG(IF({x} > 60, 1, 0)) AS oran_60dk_ustu, "
                   f"AVG(IF({x} > 240, 1, 0)) AS oran_4sa_ustu")
    return f"""
WITH st AS (
    SELECT stay_id, subject_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
)
SELECT 'Vital bulgular (chartevents): storetime − charttime' AS kaynak, {q('DATETIME_DIFF(ce.storetime, ce.charttime, MINUTE)')}
FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
WHERE ce.itemid IN (220045, 220210, 220052, 220181, 220277, 223761, 223762) AND ce.storetime IS NOT NULL
  AND ce.charttime >= st.intime AND ce.charttime < {end}
UNION ALL
SELECT 'GCS (chartevents): storetime − charttime', {q('DATETIME_DIFF(ce.storetime, ce.charttime, MINUTE)')}
FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
WHERE ce.itemid IN ({ids_sql(ns['GCS_ITEMIDS'])}) AND ce.storetime IS NOT NULL
  AND ce.charttime >= st.intime AND ce.charttime < {end}
UNION ALL
SELECT 'İdrar çıkışı (outputevents): storetime − charttime', {q('DATETIME_DIFF(oe.storetime, oe.charttime, MINUTE)')}
FROM st JOIN `{ICU}.outputevents` oe ON oe.stay_id = st.stay_id
WHERE oe.itemid IN ({ids_sql(ns['URINE_ITEMIDS'])}) AND oe.storetime IS NOT NULL
  AND oe.charttime >= st.intime AND oe.charttime < {end}
UNION ALL
SELECT 'Laboratuvar (labevents): storetime − charttime', {q('DATETIME_DIFF(le.storetime, le.charttime, MINUTE)')}
FROM st JOIN `{HOSP}.labevents` le ON le.subject_id = st.subject_id
WHERE le.itemid IN (50813, 50912, 50931, 50809, 51301, 51300, 51265, 50882, 50820, 50831, 50821)
  AND le.storetime IS NOT NULL AND le.charttime >= st.intime AND le.charttime < {end}
UNION ALL
SELECT 'Sıvı girişi (inputevents): storetime − endtime', {q('DATETIME_DIFF(inp.storetime, inp.endtime, MINUTE)')}
FROM st JOIN `{ICU}.inputevents` inp ON inp.stay_id = st.stay_id
WHERE inp.amount > 0 AND LOWER(inp.amountuom) = 'ml' AND inp.storetime IS NOT NULL
  AND inp.starttime >= st.intime AND inp.starttime < {end}
UNION ALL
SELECT 'Sıvı girişi (inputevents): endtime − starttime (süre)', {q('DATETIME_DIFF(inp.endtime, inp.starttime, MINUTE)')}
FROM st JOIN `{ICU}.inputevents` inp ON inp.stay_id = st.stay_id
WHERE inp.amount > 0 AND LOWER(inp.amountuom) = 'ml'
  AND inp.starttime >= st.intime AND inp.starttime < {end}
UNION ALL
SELECT 'Radyoloji raporu: storetime − charttime', {q('DATETIME_DIFF(r.storetime, r.charttime, MINUTE)')}
FROM st JOIN `{NOTE}.radiology` r ON r.subject_id = st.subject_id
WHERE r.storetime IS NOT NULL AND r.charttime >= DATETIME_SUB(st.intime, INTERVAL {ns['NOTE_LOOKBACK_H']} HOUR)
  AND r.charttime < {end}
"""


# ------------------------------------------------------------------------------
# 2. Ham verinin çekilmesi ve özel klasörde önbelleğe alınması
# ------------------------------------------------------------------------------
HAM_PARCALAR = ('samples', 'ts', 'notes', 'sivi', 'chart_st', 'notes_ct')


def ham_veri(ns, client=None, yeniden=False):
    """Kohort ve tüm ham tablolar. İlk çalıştırmada BigQuery'den çekilir, sonra özel klasörden okunur."""
    ozel = ns['_MAKALE']['ozel']
    yol = lambda k: os.path.join(ozel, f'ham_{k}.pkl')
    if not yeniden and all(os.path.exists(yol(k)) for k in HAM_PARCALAR):
        print('Ham veri özel önbellekten okunuyor.')
        H = {k: pd.read_pickle(yol(k)) for k in HAM_PARCALAR}
        H['flow'] = pd.read_csv(os.path.join(ozel, 'kohort_akisi.csv'))
        return H
    if client is None:
        client = ns['get_bq_client']()
    rq = ns['run_query']
    print('Kohort sorgusu (tez cohort_sql, düzeltilmiş tanımlar)...')
    samples, flow, _ = ns['apply_exclusions'](ns['load_cohort'](client, duzeltilmis=True))
    sid = np.unique(samples.stay_id.values)
    print(f'  {len(samples)} örnek, {samples.subject_id.nunique()} hasta, {int(samples.label.sum())} pozitif')
    t0 = time.time()
    H = {'samples': samples, 'flow': flow}
    print('Zaman serisi (tez timeseries_sql, düzeltilmiş)...'); H['ts'] = ns['load_timeseries'](client, sid, duzeltilmis=True)
    print('Radyoloji raporları (tez notes_sql)...'); H['notes'] = ns['load_notes'](client, sid)
    print('Sıvı kayıtları (kayıt düzeyi)...'); H['sivi'] = rq(client, sivi_kayit_sql(ns), sid)
    print('Vital/GCS/idrar storetime...'); H['chart_st'] = rq(client, chart_storetime_sql(ns), sid)
    print('Radyoloji raporları (charttime sınırı)...'); H['notes_ct'] = rq(client, not_charttime_sql(ns), sid)
    print(f'  Sorgular {time.time() - t0:.0f} sn sürdü.')
    for k in HAM_PARCALAR:
        H[k].to_pickle(yol(k))
    flow.to_csv(os.path.join(ozel, 'kohort_akisi.csv'), index=False)
    return H


def gecikme_ozeti(ns, H, client=None):
    if client is None:
        client = ns['get_bq_client']()
    return ns['run_query'](client, gecikme_ozeti_sql(ns), np.unique(H['samples'].stay_id.values))


# ------------------------------------------------------------------------------
# 3. Sıvı dengesi kolları (Python'da; tez SQL'inin orantılı dağıtımıyla birebir aynı kural)
# ------------------------------------------------------------------------------
def sivi_parcalari(ns, sivi, yontem):
    """Kayıt → saatlik giriş parçaları. yontem: 'eski' (tüm miktar başlangıç saatine) |
    'orantili' (tezdeki düzeltilmiş kural). Dönen tabloda kaydın erişilebilirlik saniyesi de vardır:
    erisim_s = max(endtime, storetime) (kolu 'kati' için)."""
    MAX_LM = ns['MAX_LM']
    s = sivi.dropna(subset=['start_hr', 'amount']).copy()
    s['start_hr'] = s.start_hr.astype(np.int64)
    s['erisim_s'] = np.fmax(s.end_s.astype(float), s.store_s.astype(float))
    if yontem == 'eski':
        return pd.DataFrame({'stay_id': s.stay_id.values, 'hr': s.start_hr.values,
                             'part': s.amount.values.astype(float), 'erisim_s': s.erisim_s.values})
    if yontem != 'orantili':
        raise ValueError(yontem)
    dur = s.dur_s.astype(float).values
    end_s = s.end_s.astype(float).values
    start_s = s.start_s.astype(float).values
    # Tez: end_hr = FLOOR((DATETIME_DIFF(endtime, intime, SECOND) - 1) / 3600)
    end_hr = np.floor((end_s - 1) / 3600).astype(np.int64)
    sh = s.start_hr.values
    son = np.minimum(MAX_LM - 1, np.maximum(sh, end_hr))
    k = (son - sh + 1).clip(min=1)
    rep = np.repeat(np.arange(len(s)), k)
    h = sh[rep] + (np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k))
    ov = np.maximum(0.0, np.minimum(end_s[rep], (h + 1) * 3600.0) - np.maximum(start_s[rep], h * 3600.0))
    amt = s.amount.values.astype(float)[rep]
    part = np.where(dur[rep] <= 0, amt, amt * ov / np.where(dur[rep] <= 0, 1.0, dur[rep]))
    return pd.DataFrame({'stay_id': s.stay_id.values[rep], 'hr': h, 'part': part,
                         'erisim_s': s.erisim_s.values[rep]})


def sivi_dengesi_satirlari(ns, parcalar, uo, L=None, uo_kayit=None):
    """Saatlik sıvı dengesi = giriş − idrar (tezdeki fluid_bal ile aynı). L verilirse (katı kollar):
    yalnızca kaydın tamamı (bitiş ve kayıt zamanı) landmark öncesinde olan girişler alınır VE
    idrar yalnızca landmark öncesinde kaydedilmişse çıkarılır: uo_kayit (chart_st idrar satırları;
    hr = ölçüm saati, avail_hr = o saatteki en geç kayıt saati) içinden avail_hr < L.
    L verilip uo_kayit verilmezse hata verilir (sızıntının sessizce geri gelmemesi için)."""
    p = parcalar
    if L is not None:
        p = p[p.erisim_s < L * 3600.0]
        if uo_kayit is None:
            raise ValueError('Katı sıvı dengesi için idrar kayıt zamanı (uo_kayit) gerekli.')
        uo = uo_kayit[uo_kayit.avail_hr < L][['stay_id', 'hr', 'val']]
    gin = p.groupby(['stay_id', 'hr'], as_index=False).part.sum().rename(columns={'part': 'in_val'})
    u = uo.groupby(['stay_id', 'hr'], as_index=False).val.sum().rename(columns={'val': 'uo'})
    m = gin.merge(u, on=['stay_id', 'hr'], how='outer')
    m = m[(m.hr >= 0) & (m.hr <= ns['MAX_LM'] - 1)]
    return pd.DataFrame({'stay_id': m.stay_id.values, 'hr': m.hr.values.astype(np.int64),
                         'feature': 'fluid_balance',
                         'val': (m.in_val.fillna(0) - m.uo.fillna(0)).values,
                         'avail_hr': m.hr.values.astype(np.int64)})

# ------------------------------------------------------------------------------
# 4. E1 kolları
# ------------------------------------------------------------------------------
E1_KOLLAR = {
    'K1_eski_infuzyon': 'Eski infüzyon yöntemi (tüm miktar başlangıç saatine)',
    'K2_orantili': 'Düzeltilmiş orantılı infüzyon (tez ana analizi)',
    'K3_kati': 'Katı: yalnızca bitiş ve kayıt zamanı landmark öncesi olan sıvı kayıtları; idrar kayıt zamanı < L',
    'K4_sivisiz': 'Sıvı dengesi değişkeni çıkarılmış',
    'K5_vital_storetime': 'Vital/GCS/idrar erişilebilirliği storetime ile',
    'K6_not_charttime': 'Radyoloji raporları charttime ile hizalanmış (sızıntılı karşılaştırma)',
    'K7_kati_tam': 'Katı ana tanım: vital/GCS/idrar storetime + katı sıvı (K3 + K5; sıvı dengesindeki idrar da kayıt zamanıyla)',
}
ANA_KOL = 'K7_kati_tam'
REFERANS_KOL = 'K2_orantili'


def _dinamik_landmark_bazli(ns, ts_fn, samples):
    """ts_fn(L) → o landmark için uzun biçim tablo. build_dynamic her landmark için ayrı çağrılır."""
    n, F, W = len(samples), len(ns['DYN_COLS']), ns['WINDOW_H']
    vals = np.full((n, W, F), np.nan); mask = np.zeros((n, W, F), np.float32); delta = np.zeros((n, W, F), np.float32)
    for L in ns['LANDMARKS']:
        pos = np.where(samples.lm.values == L)[0]
        if not len(pos):
            continue
        v, m, d = ns['build_dynamic'](ts_fn(L), samples.iloc[pos].reset_index(drop=True))
        vals[pos], mask[pos], delta[pos] = v, m, d
    return vals, mask, delta


def dinamik_kol(ns, H, kol):
    """Kolun zaman serisi girdisi (vals, mask, delta). Notlarla ilgili kollarda (K6) TS referansla aynıdır."""
    samples = H['samples']
    ts = H['ts']
    base = ts[ts.feature != 'fluid_balance']
    uo = base[base.feature == 'urine_output'][['stay_id', 'hr', 'val']]
    # Katı sıvı dengesinde idrar kayıt zamanıyla. K7s'de (kaydırılmış H) kaydırılmamış satırlar kullanılır:
    # sıvı dengesi yalnızca dışlama kuralıyla değişir, ölçümler sıvı dengesinde kayıt saatine taşınmaz.
    cs0 = H.get('chart_st_sivi', H['chart_st'])
    uo_kayit = cs0[cs0.feature == 'urine_output'][['stay_id', 'hr', 'val', 'avail_hr']]
    fb = ns['DYN_COLS'].index('fluid_balance')
    if kol in ('K2_orantili', 'K4_sivisiz', 'K6_not_charttime'):
        v, m, d = ns['build_dynamic'](ts, samples)          # tezin kendi düzeltilmiş tablosu
        if kol == 'K4_sivisiz':
            v[:, :, fb] = 0.0; m[:, :, fb] = 0.0; d[:, :, fb] = 1.0
        return v, m, d
    if kol == 'K1_eski_infuzyon':
        fbr = sivi_dengesi_satirlari(ns, sivi_parcalari(ns, H['sivi'], 'eski'), uo)
        return ns['build_dynamic'](pd.concat([base, fbr], ignore_index=True), samples)
    if kol == 'K3_kati':
        par = sivi_parcalari(ns, H['sivi'], 'orantili')
        return _dinamik_landmark_bazli(
            ns, lambda L: pd.concat([base, sivi_dengesi_satirlari(ns, par, uo, L=L, uo_kayit=uo_kayit)],
                                    ignore_index=True), samples)
    if kol == 'K7_kati_tam':
        cs = H['chart_st']
        degisen = set(cs.feature.unique())
        b2 = pd.concat([base[~base.feature.isin(degisen)], cs], ignore_index=True)
        par = sivi_parcalari(ns, H['sivi'], 'orantili')
        return _dinamik_landmark_bazli(
            ns, lambda L: pd.concat([b2, sivi_dengesi_satirlari(ns, par, uo, L=L, uo_kayit=uo_kayit)],
                                    ignore_index=True), samples)
    if kol == 'K5_vital_storetime':
        cs = H['chart_st']
        degisen = set(cs.feature.unique())
        b2 = pd.concat([base[~base.feature.isin(degisen)], cs], ignore_index=True)
        ts2 = pd.concat([b2, ts[ts.feature == 'fluid_balance']], ignore_index=True)
        return ns['build_dynamic'](ts2, samples)
    raise ValueError(kol)


def notlar_kol(ns, H, kol):
    """(emb, note_idx, note_age, LN). K6'da raporlar charttime ile hizalanır; diğer kollarda tezle aynı."""
    samples = H['samples']
    if kol != 'K6_not_charttime':
        emb, idx, age, LN, _, _ = ns['build_note_sequences'](H['notes'], samples, embed_fn=ns['embed_texts'])
        return emb, idx, age, LN
    notes = H['notes_ct'].copy()
    notes['avail_hr'] = notes['chart_hr']                   # sızıntılı hizalama (yalnızca karşılaştırma)
    notes = notes.dropna(subset=['text']).drop_duplicates(subset=['stay_id', 'note_id'])
    uniq = notes.drop_duplicates('note_id')[['note_id', 'text']].reset_index(drop=True)
    emb = _gomme_birlestir(ns, uniq)
    onceki = ns['EMB_CACHE']
    ns['EMB_CACHE'] = 'note_embeddings_cache_E1_K6.npz'
    try:
        out = ns['build_note_sequences'](notes[['stay_id', 'note_id', 'chart_hr', 'avail_hr', 'text']], samples,
                                         embed_fn=lambda texts: emb)
    finally:
        ns['EMB_CACHE'] = onceki
    emb, idx, age, LN, _, _ = out
    return emb, idx, age, LN


def _gomme_birlestir(ns, uniq):
    """Tezin gömme önbelleğindeki notları yeniden kullanır, yalnızca yeni notları gömer."""
    yol = os.path.join(ns['OUT_DIR'], ns['EMB_CACHE'])
    tablo = {}
    if os.path.exists(yol):
        z = np.load(yol, allow_pickle=True)
        if bool(z['masked']) == ns['MASK_KEYWORDS']:
            tablo = {nid: i for i, nid in enumerate(z['note_ids'])}
            E = z['emb']
    dim = 768 if not tablo else E.shape[1]
    out = np.zeros((len(uniq), dim), np.float32)
    eksik = []
    for i, nid in enumerate(uniq.note_id.values):
        j = tablo.get(nid)
        if j is None:
            eksik.append(i)
        else:
            out[i] = E[j]
    if eksik:
        print(f'  K6: {len(eksik)} yeni rapor ClinicalBERT ile gömülüyor (diğerleri önbellekten).')
        out[eksik] = ns['embed_texts']([ns['clean_text'](t) for t in uniq.text.values[eksik]])
    return out


def kol_verisi(ns, H, kol, _not_onbellek={}):
    samples = H['samples'].copy()
    vals, mask, delta = dinamik_kol(ns, H, kol)
    nkey = 'K6' if kol == 'K6_not_charttime' else 'tez'
    if nkey not in _not_onbellek:
        _not_onbellek[nkey] = notlar_kol(ns, H, kol)
    emb, idx, age, LN = _not_onbellek[nkey]
    samples['has_note'] = (LN > 0).astype(np.float32)
    S_raw = samples[ns['get_stat_cols']()].values.astype(np.float32)
    Z = ns['summary_features'](vals, mask, S_raw)
    return {'kol': kol, 'samples': samples, 'vals': vals, 'mask': mask, 'delta': delta, 'S_raw': S_raw,
            'emb': emb, 'note_idx': idx, 'note_age': age, 'LN': LN, 'Z_lr': Z}


def sizinti_ozeti(ns, ref, D):
    """Bir kolun referans kola (K2) göre girdisini değiştirdiği örnekler ve değişimin büyüklüğü."""
    y = ref['samples'].label.values.astype(int)
    a = np.nan_to_num(ref['vals'], nan=-9e9); b = np.nan_to_num(D['vals'], nan=-9e9)
    ts_deg = (np.abs(a - b) > 1e-6).any(axis=(1, 2)) | (ref['mask'] != D['mask']).any(axis=(1, 2))
    not_deg = (ref['LN'] != D['LN']) | (np.abs(ref['note_age'] - D['note_age']) > 1e-6).any(axis=1)
    degisen = ts_deg | not_deg
    fb = ns['DYN_COLS'].index('fluid_balance')
    son_fb = np.nan_to_num(D['vals'][:, -1, fb]) - np.nan_to_num(ref['vals'][:, -1, fb])
    olcum = D['mask'].sum(axis=(1, 2)) - ref['mask'].sum(axis=(1, 2))
    ek_not = D['LN'] - ref['LN']
    sat = []
    for ad, sel in [('Tüm kohort', np.ones(len(y), bool)), ('Pozitif', y == 1), ('Negatif', y == 0)]:
        e = sel & degisen
        sat.append({
            'Kol': D['kol'], 'Grup': ad, 'Örnek': int(sel.sum()), 'Girdisi değişen örnek': int(e.sum()),
            'Değişen (%)': 100 * e.sum() / max(sel.sum(), 1),
            'Son saat kümülatif sıvı farkı, mL (medyan, değişenlerde)': float(np.median(son_fb[e])) if e.any() else 0.0,
            'Gözlenen saatlik ölçüm farkı (medyan, değişenlerde)': float(np.median(olcum[e])) if e.any() else 0.0,
            'Rapor sayısı farkı (ortalama, değişenlerde)': float(ek_not[e].mean()) if e.any() else 0.0})
    # Değişimin sonucu tek başına ayırt etme gücü (0,5 = bilgi yok); tezdeki R6.2 ile aynı mantık
    fark = son_fb if np.abs(son_fb).sum() > 0 else (olcum if np.abs(olcum).sum() > 0 else ek_not)
    auc = roc_auc_score(y, fark) if np.abs(fark).sum() > 0 and len(np.unique(y)) == 2 else np.nan
    for r in sat:
        r['Farkın sonucu ayırt etme AUROC’u'] = auc
    return pd.DataFrame(sat)


# ------------------------------------------------------------------------------
# 5. Modeller ve eğitim
# ------------------------------------------------------------------------------
LR = 'Lojistik Regresyon'
MODEL_TANIMLARI = {   # ad: (rnn, zaman serisi, statik, metin modu)
    'GRU TS': ('gru', True, False, 'none'),
    'GRU TS+Statik': ('gru', True, True, 'none'),
    'GRU TS+Statik+Not(ort)': ('gru', True, True, 'mean'),
    'GRU TS+Statik+Not(sıralı)': ('gru', True, True, 'seq'),
    'GRU Yalnız Not(sıralı)': ('gru', False, False, 'seq'),
    'LSTM TS+Statik+Not(sıralı)': ('lstm', True, True, 'seq'),
}


def tohum(ns, rep, fold, k):
    # k = 0 tezdeki tohumla birebir aynıdır (SEED + 1000*rep + fold)
    return ns['SEED'] + 1000 * rep + fold + 7919 * k


def egit_tahmin(ns, D, modeller, tr, va, te, seed):
    """Bir bölme için: özellik hazırlığı yalnızca tr'de; erken durdurma, Platt ve eşik yalnızca va'da.
    Dönen: {model: (p_va, p_te, esik)} (Platt sonrası olasılıklar)."""
    y = D['samples'].label.values.astype(int)
    ns['YGLOBAL'] = y
    out = {}
    if LR in modeller:
        sv, st = ns['fit_predict_lr'](D['Z_lr'], tr, va, te)
        out[LR] = (sv, st)
    derin = [m for m in modeller if m != LR]
    if derin:
        Xd, Xs, Xt = ns['prepare_features'](tr, D['vals'], D['mask'], D['delta'], D['S_raw'],
                                            D['emb'], D['note_idx'], D['note_age'])
        data = (Xd, Xs, Xt, D['LN'], y.astype(np.float32))
        for m in derin:
            rnn, ut, us, tm = MODEL_TANIMLARI[m]
            mdl = ns['train_rnn'](rnn, ut, us, tm, data, tr, va, seed)
            out[m] = (ns['predict_logits'](mdl, Xd[va], Xs[va], Xt[va], D['LN'][va]),
                      ns['predict_logits'](mdl, Xd[te], Xs[te], Xt[te], D['LN'][te]))
            del mdl
        del Xd, Xs, Xt, data
    sonuc = {}
    for m, (sv, st) in out.items():
        p_va, p_te = ns['platt'](sv, y[va], st)
        sonuc[m] = (p_va, p_te, ns['threshold_for_sensitivity'](y[va], p_va))
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return sonuc


def cd_bolmeleri(ns, samples):
    """Tezdeki 2×5 hasta-gruplu bölmenin aynısı: (rep, fold, tr, va, te)."""
    y = samples.label.values.astype(int); g = samples.subject_id.values; n = len(y)
    for rep in range(ns['N_REPEATS']):
        outer = StratifiedGroupKFold(n_splits=ns['N_FOLDS'], shuffle=True, random_state=ns['SEED'] + rep)
        for fold, (dev, te) in enumerate(outer.split(np.zeros(n), y, g)):
            inner = StratifiedGroupKFold(n_splits=ns['INNER_VAL_FOLDS'], shuffle=True,
                                         random_state=ns['SEED'] + 100 * rep + fold)
            tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], g[dev]))
            yield rep, fold, dev[tr_rel], dev[va_rel], te


def cd_calistir(ns, D, modeller, n_tohum, ad, egitici=None):
    """Kontrol noktalı çapraz doğrulama: her (tekrar, kat, tohum) sonucu özel klasöre yazılır;
    Colab bağlantısı koparsa kaldığı yerden devam eder. Dönen: OOF olasılıkları ve kat ölçütleri."""
    ozel = os.path.join(ns['_MAKALE']['ozel'], 'kontrol_noktalari', ad)
    os.makedirs(ozel, exist_ok=True)
    samples = D['samples']; y = samples.label.values.astype(int); n = len(y)
    oof = {(m, rep, k): np.full(n, np.nan) for m in modeller for rep in range(ns['N_REPEATS']) for k in range(n_tohum)}
    kat_rows = []
    atlanan = 0
    for rep, fold, tr, va, te in cd_bolmeleri(ns, samples):
        for k in range(n_tohum):
            dosya = os.path.join(ozel, f'rep{rep}_kat{fold}_tohum{k}.npz')
            if os.path.exists(dosya):
                z = np.load(dosya, allow_pickle=True)
                sonuc = {m: (None, z[f'{m}||p'], float(z[f'{m}||t'])) for m in modeller if f'{m}||p' in z.files}
                eksik = [m for m in modeller if m not in sonuc]
            else:
                sonuc, eksik = {}, list(modeller)
            if not eksik:
                atlanan += 1
            if eksik:
                t0 = time.time()
                sonuc.update((egitici or egit_tahmin)(ns, D, eksik, tr, va, te, tohum(ns, rep, fold, k)))
                # Dosyadaki diğer modellerin kayıtları korunur (yalnızca yeni modeller eklenir)
                eski = {}
                if os.path.exists(dosya):
                    z0 = np.load(dosya, allow_pickle=True)
                    eski = {k2: z0[k2] for k2 in z0.files if k2 != 'te'}
                eski.update({f'{m}||p': sonuc[m][1] for m in sonuc}); eski.update({f'{m}||t': sonuc[m][2] for m in sonuc})
                np.savez_compressed(dosya, te=te, **eski)
                print(f'  [{ad}] tekrar {rep + 1} kat {fold + 1} tohum {k}: {time.time() - t0:.0f} sn')
            for m in modeller:
                p_te, thr = sonuc[m][1], sonuc[m][2]
                oof[(m, rep, k)][te] = p_te
                r = ns['point_metrics'](y[te], p_te, thr)
                r.update({'Kol/Tasarım': ad, 'Model': m, 'Tekrar': rep + 1, 'Kat': fold + 1, 'Tohum': k})
                kat_rows.append(r)
    if atlanan:
        print(f'  [{ad}] {atlanan} (tekrar, kat, tohum) eğitimi tamamlanmış; kontrol noktasından okundu, atlandı '
              f'(modeller: {", ".join(modeller)}).')
    return oof, pd.DataFrame(kat_rows)


# ------------------------------------------------------------------------------
# 6. Değerlendirme ve istatistik
# ------------------------------------------------------------------------------
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def kalibrasyon(y, p, n_bin=10):
    """Kalibrasyon eğimi, kalibrasyon kesişimi (calibration-in-the-large; ofsetli lojistik),
    ECE (eşit frekanslı 10 kutu) ve beklenen/gözlenen oranı."""
    lg = _logit(p)
    egim = LogisticRegression(C=1e9, max_iter=1000).fit(lg.reshape(-1, 1), y).coef_[0, 0]
    a = 0.0
    for _ in range(50):                       # Newton: ortalama(sigmoid(a + logit p)) = ortalama(y)
        q = 1 / (1 + np.exp(-(a + lg)))
        g = (y - q).sum(); h = (q * (1 - q)).sum()
        if h <= 0:
            break
        a += g / h
        if abs(g) < 1e-8:
            break
    o = np.argsort(p, kind='stable'); kutular = np.array_split(o, n_bin)
    ece = sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in kutular if len(b))
    return {'Kal. eğimi': float(egim), 'Kal. kesişimi': float(a), 'ECE': float(ece),
            'Beklenen/Gözlenen': float(p.mean() / max(y.mean(), 1e-12))}


def metrikler(y, p):
    r = {'AUROC': roc_auc_score(y, p), 'AUPRC': average_precision_score(y, p), 'Brier': brier_score_loss(y, p)}
    r.update(kalibrasyon(y, p))
    return r


def kumeli_bootstrap(y, preds, groups, kontrastlar=(), n_boot=2000, seed=42, metrik=('AUROC', 'AUPRC', 'Brier')):
    """Hasta (subject_id) kümeli, eşleştirilmiş bootstrap. preds: {ad: olasılık}.
    kontrastlar: [(etiket, {model: katsayı})] — ör. {'B': 1, 'A': -1} = B − A;
    fark-içinde-fark için dört model. Dönen: model GA tablosu, kontrast tablosu (Holm düzeltmeli)."""
    fn = {'AUROC': roc_auc_score, 'AUPRC': average_precision_score, 'Brier': brier_score_loss}
    rng = np.random.default_rng(seed)
    gidx = {}
    for i, g in enumerate(groups):
        gidx.setdefault(g, []).append(i)
    gidx = [np.asarray(v) for v in gidx.values()]
    gerekli = sorted(set(preds) | {m for _, c in kontrastlar for m in c})
    B = {(m, k): [] for m in gerekli for k in metrik}
    for _ in range(n_boot):
        ix = np.concatenate([gidx[j] for j in rng.integers(0, len(gidx), len(gidx))])
        if y[ix].min() == y[ix].max():
            continue
        for m in gerekli:
            for k in metrik:
                B[(m, k)].append(fn[k](y[ix], preds[m][ix]))
    B = {key: np.asarray(v) for key, v in B.items()}
    nokta = {(m, k): fn[k](y, preds[m]) for m in gerekli for k in metrik}
    rows = []
    for m in preds:
        r = {'Model': m}
        for k in metrik:
            lo, hi = np.percentile(B[(m, k)], [2.5, 97.5])
            r[k] = nokta[(m, k)]; r[f'{k} %95 GA'] = f'{lo:.3f}–{hi:.3f}'
        rows.append(r)
    krow = []
    for lab, c in kontrastlar:
        r = {'Karşılaştırma': lab}
        for k in metrik:
            d = sum(w * B[(m, k)] for m, w in c.items())
            est = sum(w * nokta[(m, k)] for m, w in c.items())
            lo, hi = np.percentile(d, [2.5, 97.5])
            r[f'Δ{k}'] = est; r[f'Δ{k} alt'] = lo; r[f'Δ{k} üst'] = hi
            r[f'p ({k})'] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        krow.append(r)
    K = pd.DataFrame(krow)
    if len(K):
        for k in metrik:
            K[f'p Holm ({k})'] = ns_holm(K[f'p ({k})'].values)
            K[f'Δ{k} (%95 GA)'] = [f'{a:+.4f} ({b:+.4f}, {c:+.4f})'
                                  for a, b, c in zip(K[f'Δ{k}'], K[f'Δ{k} alt'], K[f'Δ{k} üst'])]
    return pd.DataFrame(rows), K


def ns_holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def pratik_esdegerlik(alt, ust, sinir=0.01):
    """Protokol Bölüm 5: |Δ| < 0,01 ve GA tamamen (−0,01, +0,01) içindeyse 'pratik olarak eşdeğer'."""
    if alt > -sinir and ust < sinir:
        return 'pratik olarak eşdeğer'
    if alt > 0:
        return 'artış'
    if ust < 0:
        return 'azalış'
    return 'fark gösterilemedi'


def guvenli_ayarlar(ns, ek=None):
    """Ayarları yazar; PROJECT_ID ve dosya yolları gibi kişisel bilgiler yazılmaz."""
    d = {k: v for k, v in ns.items() if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple))
         and k not in ('PROJECT_ID', 'OUT_DIR', 'R3_DIR', 'R3_OOF', 'R3_SAMPLES', 'R4_DIR', 'R2EK_DIR',
                       'R6_DIR', 'R5_ESIK_DOSYASI', 'KAYNAK_KOD_DIZINI')}
    if ek:
        d.update(ek)
    return json.loads(json.dumps(d, default=str))


# ==============================================================================
# DENEYLER (makale_deneyler.py)
# ==============================================================================
# ==============================================================================
# makale_deneyler.py — E1 (zamansal sızıntı kolları) ve E2 (bağımsız zamansal doğrulama)
# ------------------------------------------------------------------------------
# Protokol: "Faz 0: Literatür, özgünlük ve deney protokolü", Bölüm 6 (E1, E2).
# Yalnızca toplu tablolar <CIKTI>/E1 ve <CIKTI>/E2'ye yazılır. Hasta düzeyi tahminler
# <CIKTI>/hasta_duzeyi_PAYLASMAYIN klasöründe kalır (E3 analizleri için gereklidir).
# ==============================================================================
import gc
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


E1_MODELLER = [LR, 'GRU TS+Statik', 'GRU TS+Statik+Not(sıralı)']
E2_MODELLER = [LR, 'GRU TS', 'GRU TS+Statik', 'GRU TS+Statik+Not(ort)', 'GRU TS+Statik+Not(sıralı)',
               'LSTM TS+Statik+Not(sıralı)']
TAM = 'GRU TS+Statik+Not(sıralı)'
TSS = 'GRU TS+Statik'


def _yaz(df, yol, ad):
    df.to_csv(os.path.join(yol, ad), index=False)
    print(f'  yazıldı: {ad}')


# ------------------------------------------------------------------------------
# Ön kontroller
# ------------------------------------------------------------------------------
def sivi_dogrulama(ns, H):
    """Python'daki orantılı dağıtımın tezin SQL sonucuyla aynı olduğunu sınar (beklenen fark ≈ 0)."""
    ts = H['ts']
    base = ts[ts.feature != 'fluid_balance']
    uo = base[base.feature == 'urine_output'][['stay_id', 'hr', 'val']]
    py = sivi_dengesi_satirlari(ns, sivi_parcalari(ns, H['sivi'], 'orantili'), uo)
    sql = ts[ts.feature == 'fluid_balance'][['stay_id', 'hr', 'val']]
    m = sql.merge(py[['stay_id', 'hr', 'val']], on=['stay_id', 'hr'], how='outer', suffixes=('_sql', '_py'))
    fark = (m.val_sql.fillna(0) - m.val_py.fillna(0)).abs()
    sonuc = pd.DataFrame([{'Kontrol': 'Orantılı sıvı dengesi: tez SQL ile Python yeniden hesaplaması',
                           'Satır (SQL)': len(sql), 'Satır (Python)': len(py),
                           'Yalnız bir tarafta olan satır': int(m.val_sql.isna().sum() + m.val_py.isna().sum()),
                           'Maks. mutlak fark (mL)': float(fark.max()) if len(fark) else 0.0,
                           '0,01 mL üzeri farklı satır': int((fark > 0.01).sum())}])
    print(sonuc.T.to_string(header=False))
    return sonuc


def tez_tekrar_kontrolu(ns, oof_k2, samples):
    """K2 kolu tohum 0 ile tezdeki OOF tahminlerini karşılaştırır (aynı veri, bölme ve tohum).
    GPU deterministik olmadığından küçük farklar beklenir."""
    yol = os.path.join(ns['_MAKALE']['tez_cikti'], 'oof_tahminleri.npz')
    orn = os.path.join(ns['_MAKALE']['tez_cikti'], 'oof_ornekler.csv')
    if not (os.path.exists(yol) and os.path.exists(orn)):
        return pd.DataFrame([{'Kontrol': 'Tez OOF dosyaları bulunamadı', 'Sonuç': 'karşılaştırılmadı'}])
    S = pd.read_csv(orn)
    ayni = len(S) == len(samples) and (S.stay_id.values == samples.stay_id.values).all() \
        and (S.lm.values == samples.lm.values).all() and (S.label.values == samples.label.values).all()
    rows = [{'Kontrol': 'Örnek sırası ve etiketler tezdeki OOF ile aynı', 'Sonuç': str(bool(ayni))}]
    if ayni:
        z = np.load(yol); y = samples.label.values
        for m in E1_MODELLER:
            for rep in range(ns['N_REPEATS']):
                k = f'rep{rep}||{m}'
                if k not in z.files or (m, rep, 0) not in oof_k2:
                    continue
                a, b = z[k], oof_k2[(m, rep, 0)]
                rows.append({'Kontrol': f'{m}, tekrar {rep + 1}: AUROC tez / yeni',
                             'Sonuç': f'{roc_auc_score(y, a):.4f} / {roc_auc_score(y, b):.4f}'})
                rows.append({'Kontrol': f'{m}, tekrar {rep + 1}: tahmin korelasyonu (Pearson)',
                             'Sonuç': f'{np.corrcoef(a, b)[0, 1]:.4f}'})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# E1
# ------------------------------------------------------------------------------
def e1_calistir(ns, H, kollar=None, modeller=None, n_tohum=1, n_boot=2000):
    kollar = list(kollar or E1_KOLLAR)
    if REFERANS_KOL not in kollar:
        kollar = [REFERANS_KOL] + kollar
    kollar = [REFERANS_KOL] + [k for k in kollar if k != REFERANS_KOL]
    modeller = list(modeller or E1_MODELLER)
    od = os.path.join(ns['_MAKALE']['cikti'], 'E1')
    ozel = ns['_MAKALE']['ozel']
    y = H['samples'].label.values.astype(int); g = H['samples'].subject_id.values
    ref = kol_verisi(ns, H, REFERANS_KOL)
    siz, perf, katlar, P, kontrol = [], [], [], {}, None
    for kol in kollar:
        print(f'\n=== E1 {kol}: {E1_KOLLAR[kol]} ===')
        D = ref if kol == REFERANS_KOL else kol_verisi(ns, H, kol)
        assert (D['samples'].label.values == y).all(), 'Kollar arasında örnekler/etiketler aynı olmalı'
        if kol != REFERANS_KOL:
            s = sizinti_ozeti(ns, ref, D); siz.append(s)
            print(s[['Grup', 'Girdisi değişen örnek', 'Değişen (%)']].to_string(index=False))
        mods = modeller + (['GRU Yalnız Not(sıralı)'] if kol == 'K6_not_charttime' else [])
        oof, kat = cd_calistir(ns, D, mods, n_tohum, f'E1_{kol}')
        katlar.append(kat)
        if kol == REFERANS_KOL:
            kontrol = tez_tekrar_kontrolu(ns, oof, H['samples'])
        for m in mods:
            anahtarlar = [k for k in oof if k[0] == m]
            for (_, rep, t) in anahtarlar:
                r = metrikler(y, oof[(m, rep, t)]); r.update({'Kol': kol, 'Model': m, 'Tekrar': rep + 1, 'Tohum': t})
                perf.append(r)
            P[f'{kol}|{m}'] = np.mean([oof[k] for k in anahtarlar], axis=0)
        if D is not ref:
            del D
    np.savez_compressed(os.path.join(ozel, 'E1_oof_ortalama.npz'), **P)

    perf = pd.DataFrame(perf)
    ozet = perf.groupby(['Kol', 'Model'])[['AUROC', 'AUPRC', 'Brier', 'Kal. eğimi', 'ECE']].agg(['mean', 'std'])
    ozet.columns = [f'{a} {"ort." if b == "mean" else "SS"}' for a, b in ozet.columns]
    ozet = ozet.reset_index()
    ozet['Kol açıklaması'] = ozet.Kol.map(E1_KOLLAR)

    # Eşleştirilmiş karşılaştırmalar (tekrar ve tohum ortalaması alınmış OOF; hasta-kümeli bootstrap)
    kontr = []
    for kol in kollar[1:]:
        for m in modeller:
            kontr.append((f'{kol} − {REFERANS_KOL} | {m}', {f'{kol}|{m}': 1, f'{REFERANS_KOL}|{m}': -1}))
    if 'K6_not_charttime' in kollar and TAM in modeller and TSS in modeller:
        r, c = REFERANS_KOL, 'K6_not_charttime'
        kontr += [(f'Metin katkısı ({r}): {TAM} − {TSS}', {f'{r}|{TAM}': 1, f'{r}|{TSS}': -1}),
                  (f'Metin katkısı ({c}): {TAM} − {TSS}', {f'{c}|{TAM}': 1, f'{c}|{TSS}': -1}),
                  ('H2 fark-içinde-fark: metin katkısı (charttime) − metin katkısı (storetime)',
                   {f'{c}|{TAM}': 1, f'{c}|{TSS}': -1, f'{r}|{TAM}': -1, f'{r}|{TSS}': 1})]
    ci, K = kumeli_bootstrap(y, P, g, kontr, n_boot=n_boot, seed=ns['SEED'])
    for k in ('AUROC', 'AUPRC'):
        K[f'Yorum ({k})'] = [pratik_esdegerlik(a, b) for a, b in zip(K[f'Δ{k} alt'], K[f'Δ{k} üst'])]
    ci[['Kol', 'Model']] = ci.Model.str.split('|', n=1, expand=True)

    _yaz(pd.concat(siz, ignore_index=True) if siz else pd.DataFrame(), od, 'E1_sizinti_oranlari.csv')
    _yaz(ozet.round(4), od, 'E1_performans_tekrar_tohum_ozeti.csv')
    _yaz(ci, od, 'E1_performans_ortalama_OOF_GA.csv')
    _yaz(K, od, 'E1_karsilastirmalar.csv')
    _yaz(pd.concat(katlar, ignore_index=True).round(4), od, 'E1_kat_sonuclari.csv')
    _yaz(kontrol, od, 'E1_tez_tekrar_kontrolu.csv')
    with open(os.path.join(od, 'E1_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E1_kollar': kollar, 'E1_modeller': modeller, 'E1_n_tohum': n_tohum,
                                       'E1_n_boot': n_boot}), f, ensure_ascii=False, indent=1)
    return {'sizinti': siz, 'ozet': ozet, 'ci': ci, 'karsilastirma': K, 'kontrol': kontrol}


# ------------------------------------------------------------------------------
# E2
# ------------------------------------------------------------------------------
EGITIM_DONEM = ['2008 - 2010', '2011 - 2013']
DOGRULAMA_DONEM = ['2014 - 2016']
TEST_DONEM = ['2017 - 2019']


def donem_ozeti(ns, D):
    s = D['samples']; ayg = s.anchor_year_group.astype(str)
    rows = []
    for d in sorted(ayg.unique()):
        m = (ayg == d).values
        rows.append({'Dönem (anchor_year_group)': d, 'Örnek': int(m.sum()), 'Hasta': int(s.subject_id[m].nunique()),
                     'Pozitif': int(s.label[m].sum()), 'Prevalans': float(s.label[m].mean()),
                     'Yeni vazopressör': int(s.vaso_outcome[m].sum()), 'Ölüm': int(s.death_outcome[m].sum()),
                     'KOAH öyküsü (%)': 100 * float(s.hx_copd[m].mean()), 'KY öyküsü (%)': 100 * float(s.hx_hf[m].mean()),
                     'ABH (%)': 100 * float(s.aki_lm[m].mean()), 'Notu olan (%)': 100 * float((D['LN'][m] > 0).mean()),
                     'Ort. rapor sayısı': float(D['LN'][m].mean())})
    return pd.DataFrame(rows)


def e2_bolmeleri(ns, samples):
    ayg = samples.anchor_year_group.astype(str).values
    y = samples.label.values.astype(int); g = samples.subject_id.values
    te = np.where(np.isin(ayg, TEST_DONEM))[0]
    b = {'Birincil (eğitim 2008–2013, doğrulama 2014–2016)':
             (np.where(np.isin(ayg, EGITIM_DONEM))[0], np.where(np.isin(ayg, DOGRULAMA_DONEM))[0], te)}
    dev = np.where(np.isin(ayg, EGITIM_DONEM + DOGRULAMA_DONEM))[0]
    inner = StratifiedGroupKFold(n_splits=ns['INNER_VAL_FOLDS'], shuffle=True, random_state=ns['SEED'])
    tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], g[dev]))
    b['Duyarlılık (2008–2016, hasta-gruplu iç doğrulama)'] = (dev[tr_rel], dev[va_rel], te)
    for ad, (tr, va, t) in b.items():
        st = lambda ix: set(g[ix])
        assert not (st(tr) & st(t)) and not (st(va) & st(t)) and not (st(tr) & st(va)), f'{ad}: hasta çakışması'
    return b


def e2_calistir(ns, H, modeller=None, n_tohum=5, n_boot=2000, kol=REFERANS_KOL):
    """kol: girdi tanımı. K2 = tez tanımı (çıktılar E2/), diğerleri E2_<kol>/ klasörüne yazılır."""
    modeller = list(modeller or E2_MODELLER)
    alt = 'E2' if kol == REFERANS_KOL else f'E2_{kol}'
    od = os.path.join(ns['_MAKALE']['cikti'], alt); os.makedirs(od, exist_ok=True)
    ozel = os.path.join(ns['_MAKALE']['ozel'], 'kontrol_noktalari', alt); os.makedirs(ozel, exist_ok=True)
    D = kol_verisi(ns, H, kol)
    s = D['samples']; y = s.label.values.astype(int); g = s.subject_id.values
    _yaz(donem_ozeti(ns, D).round(4), od, 'E2_donem_ozeti.csv')
    bolmeler = e2_bolmeleri(ns, s)
    cak = [{'Tasarım': ad, 'Eğitim örnek/pozitif': f'{len(tr)}/{y[tr].sum()}',
            'Doğrulama örnek/pozitif': f'{len(va)}/{y[va].sum()}', 'Test örnek/pozitif': f'{len(te)}/{y[te].sum()}',
            'Eğitim∩test hasta': 0, 'Doğrulama∩test hasta': 0, 'Eğitim∩doğrulama hasta': 0}
           for ad, (tr, va, te) in bolmeler.items()]
    _yaz(pd.DataFrame(cak), od, 'E2_bolmeler_ve_cakisma.csv')

    tohum_rows, ci_all, K_all, kal_rows, ens = [], [], [], [], {}
    for bi, (ad, (tr, va, te)) in enumerate(bolmeler.items()):
        print(f'\n=== E2 {ad} | test n={len(te)}, pozitif={y[te].sum()} ===')
        P = {m: [] for m in modeller}
        for k in range(n_tohum):
            dosya = os.path.join(ozel, f'tasarim{bi}_tohum{k}.npz')
            if os.path.exists(dosya):
                z = np.load(dosya)
                sonuc = {m: (None, z[f'{m}||p'], float(z[f'{m}||t'])) for m in modeller if f'{m}||p' in z.files}
            else:
                sonuc = {}
            eksik = [m for m in modeller if m not in sonuc]
            if not eksik:
                print(f'  E2 {ad} tohum {k}: kontrol noktasından okundu, atlandı.')
            if eksik:
                sonuc.update(egit_tahmin(ns, D, eksik, tr, va, te, ns['SEED'] + 7919 * k))
                eski = {}
                if os.path.exists(dosya):
                    z0 = np.load(dosya)
                    eski = {k2: z0[k2] for k2 in z0.files}
                eski.update({f'{m}||p': sonuc[m][1] for m in sonuc}); eski.update({f'{m}||t': sonuc[m][2] for m in sonuc})
                np.savez_compressed(dosya, **eski)
                print(f'  tohum {k} tamamlandı')
            for m in modeller:
                p, thr = sonuc[m][1], sonuc[m][2]
                P[m].append(p)
                r = metrikler(y[te], p)
                pm = ns['point_metrics'](y[te], p, thr)
                r.update({k2: pm[k2] for k2 in ('Eşik', 'Duyarlılık', 'Özgüllük', 'PPD', 'NPD')})
                alarm = p >= thr
                r['Alarm / 100 örnek'] = 100 * alarm.mean()
                r['Doğru alarm başına yanlış alarm'] = float((alarm & (y[te] == 0)).sum() / max((alarm & (y[te] == 1)).sum(), 1))
                r.update({'Tasarım': ad, 'Model': m, 'Tohum': k})
                tohum_rows.append(r)
        Pm = {m: np.mean(P[m], axis=0) for m in modeller}
        ens[ad] = Pm
        kontr = [('GRU: statik ekleme', {'GRU TS+Statik': 1, 'GRU TS': -1}),
                 ('GRU: ClinicalBERT (ortalama) ekleme', {'GRU TS+Statik+Not(ort)': 1, TSS: -1}),
                 ('GRU: ClinicalBERT (sıralı) ekleme', {TAM: 1, TSS: -1}),
                 ('GRU tam model − lojistik regresyon', {TAM: 1, LR: -1}),
                 ('GRU TS+Statik − lojistik regresyon', {TSS: 1, LR: -1}),
                 ('LSTM tam − GRU tam', {'LSTM TS+Statik+Not(sıralı)': 1, TAM: -1})]
        kontr = [(a, c) for a, c in kontr if all(m in Pm for m in c)]
        ci, K = kumeli_bootstrap(y[te], Pm, g[te], kontr, n_boot=n_boot, seed=ns['SEED'])
        for k2 in ('AUROC', 'AUPRC'):
            K[f'Yorum ({k2})'] = [pratik_esdegerlik(a, b) for a, b in zip(K[f'Δ{k2} alt'], K[f'Δ{k2} üst'])]
        ci.insert(0, 'Tasarım', ad); K.insert(0, 'Tasarım', ad)
        for m in modeller:
            r = metrikler(y[te], Pm[m]); r.update({'Tasarım': ad, 'Model': m}); kal_rows.append(r)
        ci_all.append(ci); K_all.append(K)
    np.savez_compressed(os.path.join(ns['_MAKALE']['ozel'], f'{alt}_test_tahminleri.npz'),
                        **{f'{a}||{m}': p for a, d in ens.items() for m, p in d.items()},
                        test_indeksi=list(bolmeler.values())[0][2])

    T = pd.DataFrame(tohum_rows)
    sutun = ['AUROC', 'AUPRC', 'Brier', 'Kal. eğimi', 'Kal. kesişimi', 'ECE', 'Duyarlılık', 'Özgüllük', 'PPD',
             'Alarm / 100 örnek', 'Doğru alarm başına yanlış alarm']
    oz = T.groupby(['Tasarım', 'Model'])[sutun].agg(['mean', 'std'])
    oz.columns = [f'{a} {"ort." if b == "mean" else "SS"}' for a, b in oz.columns]
    _yaz(T.round(4), od, 'E2_tohum_sonuclari.csv')
    _yaz(oz.reset_index().round(4), od, 'E2_tohum_ozeti.csv')
    _yaz(pd.concat(ci_all, ignore_index=True), od, 'E2_performans_tohum_ortalamasi_GA.csv')
    _yaz(pd.DataFrame(kal_rows).round(4), od, 'E2_kalibrasyon.csv')
    _yaz(pd.concat(K_all, ignore_index=True), od, 'E2_karsilastirmalar.csv')
    _yaz(e2_cd_karsilastirma(ns, D, ens, modeller, kol), od, 'E2_capraz_dogrulama_ile_karsilastirma.csv')
    with open(os.path.join(od, 'E2_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E2_kol': kol, 'E2_modeller': modeller, 'E2_n_tohum': n_tohum, 'E2_n_boot': n_boot,
                                       'E2_egitim': EGITIM_DONEM, 'E2_dogrulama': DOGRULAMA_DONEM,
                                       'E2_test': TEST_DONEM}), f, ensure_ascii=False, indent=1)
    return {'tohum': T, 'ci': pd.concat(ci_all), 'karsilastirma': pd.concat(K_all)}


def e2_cd_karsilastirma(ns, D, ens, modeller, kol=REFERANS_KOL):
    """Zamansal test sonuçlarını, E1 K2 kolundaki çapraz doğrulama OOF'u ile (tüm kohort ve yalnız
    2017–2019 örnekleri) yan yana koyar. E1 henüz çalışmadıysa yalnızca zamansal sonuçlar yazılır."""
    s = D['samples']; y = s.label.values.astype(int)
    te = np.isin(s.anchor_year_group.astype(str).values, TEST_DONEM)
    yol = os.path.join(ns['_MAKALE']['ozel'], 'E1_oof_ortalama.npz')
    cd = np.load(yol) if os.path.exists(yol) else None
    rows = []
    for m in modeller:
        r = {'Model': m}
        for ad, Pm in ens.items():
            r[f'AUROC – {ad}'] = roc_auc_score(y[te], Pm[m]); r[f'AUPRC – {ad}'] = average_precision_score(y[te], Pm[m])
        k = f'{kol}|{m}'
        if cd is not None and k in cd.files:
            p = cd[k]
            r['AUROC – ÇD tüm kohort'] = roc_auc_score(y, p); r['AUPRC – ÇD tüm kohort'] = average_precision_score(y, p)
            r['AUROC – ÇD yalnız 2017–2019'] = roc_auc_score(y[te], p[te])
            r['AUPRC – ÇD yalnız 2017–2019'] = average_precision_score(y[te], p[te])
        rows.append(r)
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------------------
# E3 — Metnin koşullu katkısı (protokol Bölüm 6, E3; hipotez H3)
# ------------------------------------------------------------------------------
# Ana tanım (K7, katı) üzerinde, E1 ile aynı 2×5 hasta-gruplu bölmeler ve aynı tohumlar.
# E1'in kontrol noktaları (E1_<kol>) yeniden kullanılır; yalnızca eksik (model, tohum) eğitilir.
# (a) Önceden belirlenmiş tabakalarda eşleştirilmiş ΔAUROC/ΔAUPRC (metinli − TS+Statik),
#     ortak hasta-kümeli bootstrap; ≥ 50 pozitifli tabakalarda çıkarımsal test, Holm.
# (b) Heterojenlik: her düzeyin Δ'sı − referans düzeyin Δ'sı (aynı bootstrap), Holm.
# (c) Örnek başına log-kayıp farkının hasta-kümeli (CR1) doğrusal regresyonu.
# (d) Tez R3.4'ün tüm tekrar ve tohumlarla yinelenmesi (risk değişiminin ayırt ediciliği).
# Önceden belirlenen (veriyi görmeden yazılan) E5 ön koşulu: TAM − TSS için en az bir heterojenlik
# karşıtlığında Holm p < 0,05 VE o düzeyde ΔAUPRC ya da ΔAUROC'un %95 GA'sının tamamen 0'ın üstünde olması.
ORT = 'GRU TS+Statik+Not(ort)'
E3_MODELLER = [TSS, TAM, ORT]
E3_MIN_POZITIF = 50


def _hizli_auroc(y, p):
    from scipy.stats import rankdata
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _hizli_auprc(y, p):
    """sklearn average_precision_score ile aynı (bağlı skorlar dahil)."""
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind='mergesort'); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    son = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]
    tp, fp = tp[son], fp[son]
    prec = tp / (tp + fp); rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


_E3_FN = {'AUROC': _hizli_auroc, 'AUPRC': _hizli_auprc}


def e3_tabakalar(ns, D, P, sd_tss):
    """Önceden belirlenmiş tabakalar: {değişken: (düzey etiketleri dizisi, düzey sırası, referans düzey)}."""
    s = D['samples']; LN = D['LN']; n = len(s)
    span = float(ns['WINDOW_H'] + ns['NOTE_LOOKBACK_H'])
    yas = np.full(n, np.nan)
    var = LN > 0
    yas[var] = D['note_age'][np.where(var)[0], LN[var] - 1] * span
    T = {}
    T['Rapor sayısı'] = (np.where(LN == 0, '0', np.where(LN == 1, '1', '≥2')), ['0', '1', '≥2'], '0')
    T['Son raporun yaşı'] = (np.where(~var, 'Rapor yok', np.where(yas < 12, '<12 sa', '12–36 sa')),
                             ['Rapor yok', '<12 sa', '12–36 sa'], 'Rapor yok')

    def ucte(x, ad):
        q = np.quantile(x, [1 / 3, 2 / 3])
        e = np.where(x <= q[0], f'{ad} düşük', np.where(x <= q[1], f'{ad} orta', f'{ad} yüksek'))
        return e, [f'{ad} düşük', f'{ad} orta', f'{ad} yüksek'], f'{ad} düşük'

    T['Fizyolojik eksiklik (üçte bir)'] = ucte(1 - D['mask'].mean(axis=(1, 2)), 'Eksiklik')
    lm = s.lm.values.astype(int)
    T['Landmark'] = (np.array([f'{L}. sa' for L in lm]), [f'{L}. sa' for L in ns['LANDMARKS']],
                     f'{ns["LANDMARKS"][0]}. sa')
    T['Risk (TS+Statik tahmini, üçte bir)'] = ucte(P[TSS], 'Risk')
    for ad, c in [('KOAH öyküsü', 'hx_copd'), ('KY öyküsü', 'hx_hf'), ('Landmark öncesi ABH', 'aki_lm')]:
        T[ad] = (np.where(s[c].values.astype(int) == 1, 'Var', 'Yok'), ['Yok', 'Var'], 'Yok')
    if sd_tss is not None:
        T['TS+Statik belirsizliği (tohumlar arası SS, üçte bir)'] = ucte(sd_tss, 'Belirsizlik')
    return T


def e3_bootstrap(y, P, g, T, kontr, n_boot, seed):
    """Tüm tabakalar için ortak hasta-kümeli bootstrap. Dönen: tabaka tablosu, heterojenlik tablosu."""
    rng = np.random.default_rng(seed)
    gidx = {}
    for i, k in enumerate(g):
        gidx.setdefault(k, []).append(i)
    gidx = [np.asarray(v) for v in gidx.values()]
    duzeyler = [('Tüm örnekler', 'Tümü', np.ones(len(y), bool))]
    for v, (lab, sira, _) in T.items():
        duzeyler += [(v, d, lab == d) for d in sira]
    modeller = sorted({m for c in kontr.values() for m in c})
    B = {(v, d, m, k): [] for v, d, _ in duzeyler for m in modeller for k in _E3_FN}
    for _ in range(n_boot):
        ix = np.concatenate([gidx[j] for j in rng.integers(0, len(gidx), len(gidx))])
        for v, d, sel in duzeyler:
            jj = ix[sel[ix]]
            yy = y[jj]
            ok = 0 < yy.sum() < len(yy)
            for m in modeller:
                for k, f in _E3_FN.items():
                    B[(v, d, m, k)].append(f(yy, P[m][jj]) if ok else np.nan)
    B = {key: np.asarray(val) for key, val in B.items()}
    rows, het = [], []
    for v, d, sel in duzeyler:
        yy = y[sel]
        r = {'Değişken': v, 'Düzey': d, 'Örnek': int(sel.sum()), 'Hasta': int(len(np.unique(g[sel]))),
             'Pozitif': int(yy.sum()), 'Prevalans': float(yy.mean()) if sel.any() else np.nan,
             'Çıkarımsal': bool(yy.sum() >= E3_MIN_POZITIF and (len(yy) - yy.sum()) >= E3_MIN_POZITIF)}
        for m in modeller:
            for k, f in _E3_FN.items():
                r[f'{k} {m}'] = f(yy, P[m][sel]) if 0 < yy.sum() < len(yy) else np.nan
        for ad, c in kontr.items():
            for k in _E3_FN:
                d_b = sum(w * B[(v, d, m, k)] for m, w in c.items())
                est = sum(w * r[f'{k} {m}'] for m, w in c.items())
                d_b = d_b[np.isfinite(d_b)]
                lo, hi = np.percentile(d_b, [2.5, 97.5]) if len(d_b) else (np.nan, np.nan)
                r[f'Δ{k} {ad}'] = est; r[f'Δ{k} {ad} alt'] = lo; r[f'Δ{k} {ad} üst'] = hi
                r[f'p Δ{k} {ad}'] = (float(min(1.0, 2 * min((d_b <= 0).mean(), (d_b >= 0).mean())))
                                     if r['Çıkarımsal'] and len(d_b) else np.nan)
        rows.append(r)
    R = pd.DataFrame(rows)
    # Heterojenlik: düzey Δ − referans düzey Δ
    for v, (lab, sira, ref) in T.items():
        rr = R[(R['Değişken'] == v) & (R['Düzey'] == ref)].iloc[0]
        for d in sira:
            if d == ref:
                continue
            rd = R[(R['Değişken'] == v) & (R['Düzey'] == d)].iloc[0]
            h = {'Değişken': v, 'Düzey': d, 'Referans': ref, 'Pozitif (düzey/referans)': f'{rd.Pozitif}/{rr.Pozitif}',
                 'Çıkarımsal': bool(rd['Çıkarımsal'] and rr['Çıkarımsal'])}
            for ad, c in kontr.items():
                for k in _E3_FN:
                    a = sum(w * B[(v, d, m, k)] for m, w in c.items())
                    b = sum(w * B[(v, ref, m, k)] for m, w in c.items())
                    dd = (a - b)[np.isfinite(a - b)]
                    h[f'Δ{k} farkı {ad}'] = rd[f'Δ{k} {ad}'] - rr[f'Δ{k} {ad}']
                    lo, hi = np.percentile(dd, [2.5, 97.5]) if len(dd) else (np.nan, np.nan)
                    h[f'Δ{k} farkı {ad} alt'] = lo; h[f'Δ{k} farkı {ad} üst'] = hi
                    h[f'p {k} {ad}'] = (float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))
                                        if h['Çıkarımsal'] and len(dd) else np.nan)
            het.append(h)
    H = pd.DataFrame(het)
    # Holm: her (karşıtlık, metrik) ailesi içinde, yalnızca çıkarımsal satırlarda
    for tab, onek in ((R, 'p Δ'), (H, 'p ')):
        for ad in kontr:
            for k in _E3_FN:
                c = f'{onek}{k} {ad}'
                if c not in tab:
                    continue
                m = tab[c].notna().values
                tab[c.replace('p ', 'p Holm ', 1)] = np.nan
                if m.any():
                    tab.loc[m, c.replace('p ', 'p Holm ', 1)] = ns_holm(tab.loc[m, c].values)
    return R, H


def _ols_cr1(X, yv, g):
    """Hasta-kümeli (CR1) standart hatalı OLS. Dönen: katsayı, kovaryans, küme sayısı."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ yv
    u = yv - X @ b
    df = pd.DataFrame(X * u[:, None]); df['g'] = g
    S = df.groupby('g').sum().values
    meat = S.T @ S
    G, N, K = S.shape[0], X.shape[0], X.shape[1]
    V = (G / (G - 1)) * ((N - 1) / (N - K)) * XtX_inv @ meat @ XtX_inv
    return b, V, G


def e3_logkayip_regresyon(y, P, g, T, kontr):
    """Örnek başına log-kayıp farkı d = LL(TS+Statik) − LL(metinli); d > 0 metnin yararına."""
    from scipy import stats
    eps = 1e-7
    ll = {m: -(y * np.log(np.clip(P[m], eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - P[m], eps, 1 - eps)))
          for m in P}
    rows = []
    for ad, c in kontr.items():
        d = -sum(w * ll[m] for m, w in c.items())         # c = {metinli: 1, TSS: -1} → LL(TSS) − LL(metinli)
        b, V, G = _ols_cr1(np.ones((len(y), 1)), d, g)
        se = np.sqrt(V[0, 0]); t = b[0] / se
        rows.append({'Karşıtlık': ad, 'Model': 'Yalnız kesişim', 'Değişken': 'Ortalama fark', 'Düzey': '–',
                     'Katsayı': b[0], 'SH (CR1)': se, 'GA alt': b[0] - stats.t.ppf(.975, G - 1) * se,
                     'GA üst': b[0] + stats.t.ppf(.975, G - 1) * se, 'p': 2 * stats.t.sf(abs(t), G - 1),
                     'Ortak Wald p': np.nan})
        # Tek değişkenli modeller ve çok değişkenli model
        tasarimlar = {f'Tek değişkenli: {v}': [v] for v in T}
        cok = [v for v in T if v != 'Son raporun yaşı']
        tasarimlar['Çok değişkenli'] = cok + ['_son_rapor_12']
        for tad, degiskenler in tasarimlar.items():
            sut, adlar, bloklar = [np.ones(len(y))], [('Kesişim', '–')], {}
            for v in degiskenler:
                if v == '_son_rapor_12':
                    lab = T['Son raporun yaşı'][0]
                    bloklar['Son rapor <12 sa (rapor olanlarda)'] = [len(sut)]
                    sut.append((lab == '<12 sa').astype(float)); adlar.append(('Son rapor <12 sa', 'Evet'))
                    continue
                lab, sira, ref = T[v]
                bloklar[v] = []
                for dz in sira:
                    x = (lab == dz).astype(float)
                    if dz == ref or x.min() == x.max():      # referans ya da değişmeyen (boş/tam) düzey
                        continue
                    bloklar[v].append(len(sut)); sut.append((lab == dz).astype(float)); adlar.append((v, dz))
            X = np.column_stack(sut)
            b, V, G = _ols_cr1(X, d, g)
            se = np.sqrt(np.clip(np.diag(V), 0, None)); q = stats.t.ppf(.975, G - 1)
            wald = {}
            for v, ix in bloklar.items():
                if not ix:
                    continue
                bb = b[ix]; VV = V[np.ix_(ix, ix)]
                F = float(bb @ np.linalg.pinv(VV) @ bb) / len(ix)
                wald[v] = float(stats.f.sf(F, len(ix), G - 1))
            for j, (v, dz) in enumerate(adlar):
                vk = 'Son rapor <12 sa (rapor olanlarda)' if v == 'Son rapor <12 sa' else v
                rows.append({'Karşıtlık': ad, 'Model': tad, 'Değişken': v, 'Düzey': dz, 'Katsayı': b[j],
                             'SH (CR1)': se[j], 'GA alt': b[j] - q * se[j], 'GA üst': b[j] + q * se[j],
                             'p': 2 * stats.t.sf(abs(b[j] / se[j]), G - 1) if se[j] > 0 else np.nan,
                             'Ortak Wald p': wald.get(vk, np.nan) if j else np.nan})
    R = pd.DataFrame(rows)
    # Holm: tek değişkenli modellerin ortak Wald testleri, karşıtlık başına bir aile
    R['Ortak Wald p Holm'] = np.nan
    for ad in kontr:
        m = (R['Karşıtlık'] == ad) & R['Model'].str.startswith('Tek değişkenli') & R['Ortak Wald p'].notna()
        if m.any():
            R.loc[m, 'Ortak Wald p Holm'] = ns_holm(R.loc[m, 'Ortak Wald p'].values)
    return R


def _r3_ciftler(s):
    d = s.reset_index(drop=True).reset_index().rename(columns={'index': 'row'}).sort_values(['stay_id', 'lm'])
    d['row_next'] = d.groupby('stay_id').row.shift(-1)
    d = d.dropna(subset=['row_next'])
    d['lm_next'] = s.lm.values[d.row_next.values.astype(int)]
    return pd.DataFrame({'subject_id': d.subject_id.values, 'i0': d.row.values.astype(int),
                         'i1': d.row_next.values.astype(int), 'lm0': d.lm.values.astype(int),
                         'lm1': d.lm_next.values.astype(int)})


def e3_risk_degisimi(y, P, s, n_boot, seed):
    """Tez R3.4'ün tüm tekrar ve tohumların ortalamasıyla yinelenmesi."""
    ciftler = _r3_ciftler(s)
    rows = []
    for txt in (ORT, TAM):
        for (a, b2), cg in ciftler.groupby(['lm0', 'lm1']):
            i0, i1 = cg.i0.values, cg.i1.values; y1 = y[i1]
            if y1.sum() < 5 or y1.sum() == len(y1):
                continue
            db = P[TSS][i1] - P[TSS][i0]; dt = P[txt][i1] - P[txt][i0]
            rng = np.random.default_rng(seed); gidx = {}
            for i, k in enumerate(cg.subject_id.values):
                gidx.setdefault(k, []).append(i)
            gidx = [np.asarray(v) for v in gidx.values()]
            bs = []
            for _ in range(n_boot):
                ix = np.concatenate([gidx[j] for j in rng.integers(0, len(gidx), len(gidx))])
                if 0 < y1[ix].sum() < len(ix):
                    bs.append(_hizli_auroc(y1[ix], dt[ix]) - _hizli_auroc(y1[ix], db[ix]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({'Karşılaştırma': f'{txt} − {TSS}', 'Geçiş': f'{a}→{b2} sa', 'Çift': len(cg),
                         'Sonraki landmarkta pozitif': int(y1.sum()),
                         'AUROC(Δrisk) metinsiz': _hizli_auroc(y1, db), 'AUROC(Δrisk) metinli': _hizli_auroc(y1, dt),
                         'Fark': _hizli_auroc(y1, dt) - _hizli_auroc(y1, db), 'Fark alt': lo, 'Fark üst': hi,
                         'Δrisk korelasyonu (Spearman)': pd.Series(db).corr(pd.Series(dt), method='spearman'),
                         'Yön uyuşmazlığı oranı': float(np.mean(np.sign(db) != np.sign(dt)))})
    return pd.DataFrame(rows)


def e3_calistir(ns, H, kol=ANA_KOL, n_tohum=5, n_boot=2000, D=None):
    od = os.path.join(ns['_MAKALE']['cikti'], 'E3'); os.makedirs(od, exist_ok=True)
    D = D if D is not None else kol_verisi(ns, H, kol)
    s = D['samples']; y = s.label.values.astype(int); g = s.subject_id.values
    print(f'\n=== E3 metnin koşullu katkısı | kol {kol} | {n_tohum} tohum × {ns["N_REPEATS"]} tekrar ===')
    oof, kat = cd_calistir(ns, D, E3_MODELLER, n_tohum, f'E1_{kol}')    # E1 kontrol noktaları paylaşılır
    P = {m: np.mean([oof[(m, r, k)] for r in range(ns['N_REPEATS']) for k in range(n_tohum)], axis=0)
         for m in E3_MODELLER}
    for m in E3_MODELLER:
        assert np.isfinite(P[m]).all(), f'{m}: OOF eksik'
    sd_tss = None
    if n_tohum >= 2:
        sd_tss = np.mean([np.std([oof[(TSS, r, k)] for k in range(n_tohum)], axis=0, ddof=1)
                          for r in range(ns['N_REPEATS'])], axis=0)
    else:
        print('  Uyarı: n_tohum < 2; belirsizlik tabakası atlandı.')
    np.savez_compressed(os.path.join(ns['_MAKALE']['ozel'], f'E3_{kol}_oof_ortalama.npz'),
                        **P, **({'sd_tss': sd_tss} if sd_tss is not None else {}))
    T = e3_tabakalar(ns, D, P, sd_tss)
    kontr = {'(sıralı not − TS+Statik)': {TAM: 1, TSS: -1}, '(ortalama not − TS+Statik)': {ORT: 1, TSS: -1}}
    print('  Tabaka bootstrap’ı çalışıyor...')
    R, Het = e3_bootstrap(y, P, g, T, kontr, n_boot, ns['SEED'])
    for ad in kontr:
        for k in _E3_FN:
            R[f'Yorum Δ{k} {ad}'] = [pratik_esdegerlik(a, b) if np.isfinite(a) else 'GA hesaplanamadı'
                                     for a, b in zip(R[f'Δ{k} {ad} alt'], R[f'Δ{k} {ad} üst'])]
    print('  Log-kayıp regresyonu...')
    LL = e3_logkayip_regresyon(y, P, g, T, kontr)
    print('  Risk değişimi (R3.4 yinelemesi)...')
    RD = e3_risk_degisimi(y, P, s, n_boot, ns['SEED'])

    # Önceden belirlenen E5 ön koşulu (yalnızca sıralı not karşıtlığı)
    ad = '(sıralı not − TS+Statik)'
    adaylar = []
    for _, h in Het.iterrows():
        for k in _E3_FN:
            ph = h.get(f'p Holm {k} {ad}')
            if pd.notna(ph) and ph < 0.05:
                rd = R[(R['Değişken'] == h['Değişken']) & (R['Düzey'] == h['Düzey'])].iloc[0]
                if rd[f'Δ{k} {ad} alt'] > 0:
                    adaylar.append(f"{h['Değişken']} = {h['Düzey']} ({k})")
    oz = pd.DataFrame([
        {'Ölçüt': 'Tüm örneklerde ΔAUROC (sıralı not − TS+Statik)',
         'Değer': R.iloc[0][f'ΔAUROC {ad}'], 'GA': f"{R.iloc[0][f'ΔAUROC {ad} alt']:+.4f}, {R.iloc[0][f'ΔAUROC {ad} üst']:+.4f}"},
        {'Ölçüt': 'Tüm örneklerde ΔAUPRC (sıralı not − TS+Statik)',
         'Değer': R.iloc[0][f'ΔAUPRC {ad}'], 'GA': f"{R.iloc[0][f'ΔAUPRC {ad} alt']:+.4f}, {R.iloc[0][f'ΔAUPRC {ad} üst']:+.4f}"},
        {'Ölçüt': 'Holm sonrası anlamlı heterojenlik + pozitif katkı gösteren düzeyler',
         'Değer': len(adaylar), 'GA': '; '.join(adaylar) if adaylar else 'yok'},
        {'Ölçüt': 'Önceden belirlenen E5 ön koşulu karşılandı mı', 'Değer': bool(adaylar),
         'GA': 'Evet: E5 (uyarlanabilir füzyon) yürütülür' if adaylar else 'Hayır: E5 olumsuz bulgu olarak raporlanır'}])

    _yaz(R.round(5), od, 'E3_tabakalar.csv')
    _yaz(Het.round(5), od, 'E3_heterojenlik.csv')
    _yaz(LL.round(6), od, 'E3_logkayip_regresyon.csv')
    _yaz(RD.round(4), od, 'E3_risk_degisimi_R3_4.csv')
    _yaz(oz, od, 'E3_ozet_ve_E5_kosulu.csv')
    _yaz(kat.round(4), od, 'E3_kat_sonuclari.csv')
    with open(os.path.join(od, 'E3_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E3_kol': kol, 'E3_modeller': E3_MODELLER, 'E3_n_tohum': n_tohum,
                                       'E3_n_boot': n_boot, 'E3_min_pozitif': E3_MIN_POZITIF,
                                       'E3_tabakalar': {v: list(t[1]) for v, t in T.items()},
                                       'E3_referanslar': {v: t[2] for v, t in T.items()}}),
                  f, ensure_ascii=False, indent=1)
    print('\n' + oz.to_string(index=False))
    return {'tabakalar': R, 'heterojenlik': Het, 'logkayip': LL, 'risk_degisimi': RD, 'ozet': oz}


# ------------------------------------------------------------------------------
# E4 — Güçlü referans modeller (protokol Bölüm 6, E4)
# ------------------------------------------------------------------------------
# Ana tanım (K7) ve E1/E3 ile aynı 2×5 hasta-gruplu bölmeler, aynı tohum fonksiyonu.
# Bütün özellik hazırlığı (ölçekleme, TF-IDF sözlüğü, SVD, PCA) yalnızca eğitim katında uydurulur;
# erken durdurma, Platt ve eşik yalnızca iç doğrulamada. Karşılaştırma modelleri (LR, GRU TS+Statik,
# ClinicalBERT ortalama/sıralı) E1/E3 kontrol noktalarından okunur, yeniden eğitilmez.
CXR_BERT_ADI = 'microsoft/BiomedVLP-CXR-BERT-specialized'
TFIDF_SVD_DIM = 32
E4_TABLO = ['XGBoost', 'LightGBM', 'MLP']
M_TFIDF_LR = 'Yalnız metin: TF-IDF + LR'
M_CB_LR = 'Yalnız metin: ClinicalBERT ort. + LR'
M_CXR_LR = 'Yalnız metin: CXR-BERT ort. + LR'
E4_METIN = [M_TFIDF_LR, M_CB_LR, M_CXR_LR]
# ad: (zaman serisi kodlayıcı, metin kaynağı, metin modu)
E4_DERIN_TANIM = {
    'GRU-D TS+Statik': ('grud', None, 'none'),
    'Transformer TS+Statik': ('transformer', None, 'none'),
    'TCN TS+Statik': ('tcn', None, 'none'),
    'GRU TS+Statik+TF-IDF(ort)': ('gru', 'tfidf', 'mean'),
    'GRU TS+Statik+TF-IDF(sıralı)': ('gru', 'tfidf', 'seq'),
    'GRU TS+Statik+CXR-BERT(ort)': ('gru', 'cxr', 'mean'),
    'GRU TS+Statik+CXR-BERT(sıralı)': ('gru', 'cxr', 'seq'),
    'Transformer TS+Statik+TF-IDF(ort) ara füzyon': ('transformer', 'tfidf', 'mean'),
}
E4_DERIN = list(E4_DERIN_TANIM)


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def _kodlayici_sinifi():
    """Transformer ve TCN zaman serisi kodlayıcıları. forward imzası tezdeki MultimodalRNN ile aynıdır,
    böylece tezin make_loader / predict_logits fonksiyonları doğrudan kullanılır."""
    torch, nn = _torch()

    class TCNBlok(nn.Module):
        def __init__(self, c_in, c_out, d, dropout):
            super().__init__()
            self.pad = 2 * d
            self.c1 = nn.Conv1d(c_in, c_out, 3, dilation=d)
            self.c2 = nn.Conv1d(c_out, c_out, 3, dilation=d)
            self.drop = nn.Dropout(dropout)
            self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

        def forward(self, x):                                      # nedensel (yalnızca geçmiş saatler)
            h = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
            h = self.drop(torch.relu(self.c2(nn.functional.pad(h, (self.pad, 0)))))
            return torch.relu(h + self.res(x))

    class TSKodlayici(nn.Module):
        def __init__(self, tur, dyn_dim, stat_dim, text_dim, text_mode, window, hidden=32, dropout=0.3):
            super().__init__()
            self.tur, self.text_mode = tur, text_mode
            if tur == 'transformer':
                self.inp = nn.Linear(dyn_dim, hidden)
                self.pos = nn.Parameter(torch.zeros(1, window, hidden))
                katman = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout,
                                                    batch_first=True)
                self.enc = nn.TransformerEncoder(katman, num_layers=2)
            else:
                self.enc = nn.Sequential(*[TCNBlok(dyn_dim if i == 0 else hidden, hidden, 2 ** i, dropout)
                                           for i in range(4)])          # alıcı alan 31 saat ≥ 24 saatlik pencere
            self.ts_norm = nn.LayerNorm(hidden)
            fused = hidden
            if text_mode == 'mean':
                self.text_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(text_dim, 16), nn.ReLU(), nn.Dropout(dropout))
                fused += 16
            self.stat_proj = nn.Sequential(nn.Linear(stat_dim, 8), nn.ReLU())
            fused += 8
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fused, 1))

        def forward(self, x_dyn, x_stat, x_text, lengths):
            if self.tur == 'transformer':
                h = self.enc(self.inp(x_dyn) + self.pos[:, :x_dyn.shape[1]]).mean(1)
            else:
                h = self.enc(x_dyn.transpose(1, 2))[:, :, -1]
            feats = [self.ts_norm(h)]
            if self.text_mode == 'mean':
                lengths = lengths.long()
                steps = torch.arange(x_text.shape[1], device=x_text.device)[None, :]
                m = (steps < lengths[:, None]).float().unsqueeze(-1)
                pooled = (x_text * m).sum(1) / m.sum(1).clamp(min=1.0)
                feats.append(self.text_proj(pooled) * (lengths > 0).float().unsqueeze(1))
            feats.append(self.stat_proj(x_stat))
            return self.head(torch.cat(feats, dim=1))

    return TSKodlayici


def e4_egit_ag(ns, kur, data, tr, va, seed):
    """Tezin train_rnn döngüsünün aynısı (AdamW, ReduceLROnPlateau, iç doğrulama AUPRC'siyle erken durdurma);
    yalnızca model sınıfı dışarıdan verilir."""
    torch, nn = _torch()
    ns['set_seed'](seed)
    Xd, Xs, Xt, LN, y = data
    model = kur().to(ns['DEVICE'])
    opt = torch.optim.AdamW(model.parameters(), lr=ns['LEARNING_RATE'], weight_decay=ns['WEIGHT_DECAY'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3)
    crit = nn.BCEWithLogitsLoss()
    loader = ns['make_loader'](Xd[tr], Xs[tr], Xt[tr], LN[tr], y[tr], True)
    dev = ns['DEVICE']
    best, best_state, wait = -1.0, None, 0
    for _ in range(ns['MAX_EPOCHS']):
        model.train()
        for d, s, t, ln, yy in loader:
            opt.zero_grad()
            loss = crit(model(d.to(dev), s.to(dev), t.to(dev), ln.to(dev)), yy.to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        score = average_precision_score(y[va], ns['predict_logits'](model, Xd[va], Xs[va], Xt[va], LN[va]))
        sched.step(score)
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= ns['PATIENCE']:
                break
    model.load_state_dict(best_state)
    return model


def _gomme_modelle(ns, ad, metinler):
    """Tezdeki embed_texts ile aynı parçalama ve ortalama havuzlama; yalnızca model adı farklı.
    CXR-BERT özel kod içerdiğinden önce trust_remote_code ile, olmazsa düz BERT olarak yüklenir."""
    torch, _ = _torch()
    from transformers import AutoModel, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(ad, trust_remote_code=True)
        mdl = AutoModel.from_pretrained(ad, trust_remote_code=True)
        yukleme = 'AutoModel (trust_remote_code)'
    except Exception as e:
        print(f'  {ad}: özel sınıf yüklenemedi ({type(e).__name__}); düz BERT olarak yükleniyor.')
        from transformers import BertModel, BertTokenizerFast
        tok = BertTokenizerFast.from_pretrained(ad)
        mdl = BertModel.from_pretrained(ad)
        yukleme = 'BertModel'
    dev = ns['DEVICE']
    mdl = mdl.to(dev).eval()
    dim = mdl.config.hidden_size
    out = np.zeros((len(metinler), dim), dtype=np.float32)
    amp = dev.type == 'cuda'
    B, CB, ML, ST, MC = ns['BERT_DOC_BATCH'], ns['BERT_CHUNK_BATCH'], ns['BERT_MAX_LEN'], ns['BERT_STRIDE'], ns['BERT_MAX_CHUNKS']
    for i in range(0, len(metinler), B):
        batch = metinler[i:i + B]
        enc = tok(batch, truncation=True, max_length=ML, stride=ST, return_overflowing_tokens=True, padding=True,
                  return_tensors='pt')
        mapping = enc.pop('overflow_to_sample_mapping').numpy()
        keep, seen = [], {}
        for j, m in enumerate(mapping):
            if seen.get(m, 0) < MC:
                keep.append(j)
            seen[m] = seen.get(m, 0) + 1
        enc = {k: v[torch.tensor(keep)] for k, v in enc.items() if k in ('input_ids', 'attention_mask', 'token_type_ids')}
        mapping = mapping[keep]
        sums, cnts = np.zeros((len(batch), dim)), np.zeros(len(batch))
        with torch.no_grad():
            for s in range(0, len(keep), CB):
                sub = {k: v[s:s + CB].to(dev) for k, v in enc.items()}
                with torch.autocast(device_type=dev.type, enabled=amp):
                    o = mdl(**sub)
                h = (o.last_hidden_state if hasattr(o, 'last_hidden_state') else o[0]).float()
                msk = sub['attention_mask'].unsqueeze(-1).float()
                e = ((h * msk).sum(1) / msk.sum(1).clamp(min=1.0)).cpu().numpy()
                np.add.at(sums, mapping[s:s + CB], e)
                np.add.at(cnts, mapping[s:s + CB], 1)
        out[i:i + len(batch)] = (sums / np.maximum(cnts, 1)[:, None]).astype(np.float32)
        if (i // B) % 100 == 0:
            print(f'  {ad.split("/")[-1]}: {min(i + B, len(metinler))}/{len(metinler)} rapor')
    del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, yukleme


def e4_metin_kaynaklari(ns, H, D, cxr=True):
    """Gömme satırlarıyla (D['emb']) hizalı rapor metinleri ve CXR-BERT gömmeleri (önbellekli)."""
    notes = H['notes'].dropna(subset=['text']).drop_duplicates(subset=['stay_id', 'note_id'])
    uniq = notes.drop_duplicates('note_id')[['note_id', 'text']].reset_index(drop=True)
    assert len(uniq) == len(D['emb']), 'Rapor metinleri ile ClinicalBERT gömmeleri hizalı değil'
    metin = [ns['clean_text'](t) for t in uniq.text.values]           # MASK_KEYWORDS ayarına uyar
    E = {'metin': metin, 'note_ids': uniq.note_id.values, 'cxr': None, 'cxr_durum': 'istenmedi', '_kat': {}}
    if not cxr:
        return E
    yol = os.path.join(ns['_MAKALE']['ozel'], 'E4_cxrbert_gommeleri.npz')
    if os.path.exists(yol):
        z = np.load(yol, allow_pickle=True)
        if list(z['note_ids']) == list(E['note_ids']) and bool(z['masked']) == ns['MASK_KEYWORDS']:
            E['cxr'], E['cxr_durum'] = z['emb'], f'önbellek ({z["yukleme"]})'
            print('  CXR-BERT gömmeleri önbellekten yüklendi.')
            return E
    try:
        print(f'  {len(metin)} rapor CXR-BERT ile gömülüyor...')
        emb, yukleme = _gomme_modelle(ns, CXR_BERT_ADI, metin) if len(metin) else (np.zeros((0, 768), np.float32), '-')
        np.savez_compressed(yol, emb=emb, note_ids=E['note_ids'], masked=ns['MASK_KEYWORDS'], yukleme=yukleme)
        E['cxr'], E['cxr_durum'] = emb, yukleme
    except Exception as e:
        E['cxr_durum'] = f'çalıştırılamadı: {type(e).__name__}: {str(e)[:200]}'
        print('  UYARI: CXR-BERT gömmeleri hesaplanamadı; CXR-BERT modelleri atlanacak.', E['cxr_durum'])
    return E


def _e4_kat(ns, D, E, tr):
    """Kat (eğitim kümesi) başına bir kez: TF-IDF + SVD (yalnızca eğitim raporlarıyla) ve metin tensörleri."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    anahtar = hash(tr.tobytes())
    if E['_kat'].get('anahtar') == anahtar:
        return E['_kat']
    idx = D['note_idx']
    rows = np.unique(idx[tr][idx[tr] >= 0])
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, max_features=50000, sublinear_tf=True,
                          stop_words='english')
    try:
        Xtr = vec.fit_transform([E['metin'][r] for r in rows])
    except ValueError:                                              # çok küçük sözlük (sentetik sınama)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        Xtr = vec.fit_transform([E['metin'][r] for r in rows])
    k = int(min(TFIDF_SVD_DIM, Xtr.shape[1] - 1, max(len(rows) - 1, 1)))
    svd = TruncatedSVD(k, random_state=ns['SEED']).fit(Xtr)
    emb_tfidf = np.zeros((len(E['metin']), TFIDF_SVD_DIM), np.float32)
    if len(E['metin']):
        emb_tfidf[:, :k] = svd.transform(vec.transform(E['metin']))
    K = {'anahtar': anahtar, 'tfidf': ns['prepare_text'](tr, emb_tfidf, idx, D['note_age'])}
    if E['cxr'] is not None:
        K['cxr'] = ns['prepare_text'](tr, E['cxr'], idx, D['note_age'])
    E['_kat'] = K
    return K


def _platt_esik(ns, y, va, s_va, s_te):
    p_va, p_te = ns['platt'](s_va, y[va], s_te)
    return p_va, p_te, ns['threshold_for_sensitivity'](y[va], p_va)


def e4_egitici_derin(E):
    def egit(ns, D, modeller, tr, va, te, seed):
        y = D['samples'].label.values.astype(int); ns['YGLOBAL'] = y
        Xd, Xs, Xt0 = ns['prepare_features'](tr, D['vals'], D['mask'], D['delta'], D['S_raw'], D['emb'],
                                             D['note_idx'], D['note_age'])
        LN = D['LN']; yf = y.astype(np.float32)
        K = _e4_kat(ns, D, E, tr)
        Sinif = _kodlayici_sinifi()
        out = {}
        for m in modeller:
            tur, kaynak, mod = E4_DERIN_TANIM[m]
            Xt = Xt0 if kaynak is None else K[kaynak]
            if tur == 'grud':
                x, mm, dl = ns['r2ek_grud_inputs'](D, tr)
                mdl, _ = ns['r2ek_train_grud'](x, mm, dl, Xs, y, tr, va, seed)
                sv, st = ns['r2ek_predict'](mdl, x, mm, dl, Xs, va), ns['r2ek_predict'](mdl, x, mm, dl, Xs, te)
            else:
                data = (Xd, Xs, Xt, LN, yf)
                if tur == 'gru':
                    mdl = ns['train_rnn']('gru', True, True, mod, data, tr, va, seed)
                else:
                    mdl = e4_egit_ag(ns, lambda: Sinif(tur, Xd.shape[-1], Xs.shape[-1], Xt.shape[-1], mod,
                                                       Xd.shape[1]), data, tr, va, seed)
                sv = ns['predict_logits'](mdl, Xd[va], Xs[va], Xt[va], LN[va])
                st = ns['predict_logits'](mdl, Xd[te], Xs[te], Xt[te], LN[te])
            out[m] = _platt_esik(ns, y, va, sv, st)
            del mdl
        gc.collect()
        return out
    return egit


def e4_egitici_sabit(E):
    """Tohumdan bağımsız modeller: tablo referansları (tezdeki R2 ayarları) ve yalnız-metin LR'leri."""
    def egit(ns, D, modeller, tr, va, te, seed):
        from sklearn.decomposition import PCA
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        y = D['samples'].label.values.astype(int); ns['YGLOBAL'] = y
        idx, LN = D['note_idx'], D['LN']
        out = {}
        for m in modeller:
            if m in E4_TABLO:
                pv, pt = ns['r4_fit_tabular'](m, D['Z_lr'], y, tr, va, te)
                sv, st = ns['to_logit'](pv), ns['to_logit'](pt)
            elif m == M_TFIDF_LR:
                docs = [' '.join(E['metin'][r] for r in idx[i, :LN[i]]) for i in range(len(y))]
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, max_features=50000,
                                      sublinear_tf=True, stop_words='english')
                try:
                    Xtr = vec.fit_transform([docs[i] for i in tr])
                except ValueError:
                    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
                    Xtr = vec.fit_transform([docs[i] for i in tr])
                lr = LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced').fit(Xtr, y[tr])
                f = lambda ix: lr.decision_function(vec.transform([docs[i] for i in ix]))
                sv, st = f(va), f(te)
            else:
                emb = D['emb'] if m == M_CB_LR else E['cxr']
                Z = np.zeros((len(y), emb.shape[1]), np.float32)
                for i in np.where(LN > 0)[0]:
                    Z[i] = emb[idx[i, :LN[i]]].mean(0)
                pc = int(min(ns['TEXT_PCA_DIM'], len(tr) - 1, emb.shape[1]))
                pipe = make_pipeline(StandardScaler(), PCA(pc, random_state=ns['SEED']),
                                     LogisticRegression(C=0.1, max_iter=3000, class_weight='balanced')).fit(Z[tr], y[tr])
                sv, st = pipe.decision_function(Z[va]), pipe.decision_function(Z[te])
            out[m] = _platt_esik(ns, y, va, sv, st)
        return out
    return egit


def e4_calistir(ns, H, kol=ANA_KOL, n_tohum=3, n_boot=2000, cxr=True, D=None):
    od = os.path.join(ns['_MAKALE']['cikti'], 'E4'); os.makedirs(od, exist_ok=True)
    D = D if D is not None else kol_verisi(ns, H, kol)
    s = D['samples']; y = s.label.values.astype(int); g = s.subject_id.values
    print(f'\n=== E4 güçlü referans modeller | kol {kol} | derin modellerde {n_tohum} tohum × {ns["N_REPEATS"]} tekrar ===')
    E = e4_metin_kaynaklari(ns, H, D, cxr=cxr)
    cxr_var = E['cxr'] is not None
    derin = [m for m in E4_DERIN if cxr_var or E4_DERIN_TANIM[m][1] != 'cxr']
    sabit = E4_TABLO + [m for m in E4_METIN if cxr_var or m != M_CXR_LR]
    atlanan = [m for m in E4_DERIN + E4_TABLO + E4_METIN if m not in derin + sabit]

    oof, katlar = {}, []
    for liste, nt, ad, eg in ((sabit, 1, f'E4_{kol}_sabit', e4_egitici_sabit(E)),
                              (derin, n_tohum, f'E4_{kol}_derin', e4_egitici_derin(E)),
                              ([LR], 1, f'E1_{kol}', None),
                              ([TSS, ORT, TAM], n_tohum, f'E1_{kol}', None)):     # E1/E3 kontrol noktaları
        o, k = cd_calistir(ns, D, liste, nt, ad, egitici=eg)
        oof.update(o); katlar.append(k)
    modeller = [LR, TSS, ORT, TAM] + sabit + derin
    P, perf = {}, []
    for m in modeller:
        an = [k for k in oof if k[0] == m]
        for (_, rep, t) in an:
            r = metrikler(y, oof[(m, rep, t)]); r.update({'Model': m, 'Tekrar': rep + 1, 'Tohum': t}); perf.append(r)
        P[m] = np.mean([oof[k] for k in an], axis=0)
        assert np.isfinite(P[m]).all(), f'{m}: OOF eksik'
    np.savez_compressed(os.path.join(ns['_MAKALE']['ozel'], f'E4_{kol}_oof_ortalama.npz'), **P)

    perf = pd.DataFrame(perf)
    oz = perf.groupby('Model')[['AUROC', 'AUPRC', 'Brier', 'Kal. eğimi', 'ECE']].agg(['mean', 'std'])
    oz.columns = [f'{a} {"ort." if b == "mean" else "SS"}' for a, b in oz.columns]
    oz = oz.reindex(modeller).reset_index()
    oz['Çalıştırma sayısı (tekrar×tohum)'] = [int((perf.Model == m).sum()) for m in modeller]

    kontr = [(f'{m} − {TSS}', {m: 1, TSS: -1}) for m in E4_TABLO + derin if m in P]
    kontr += [(f'{m} − {LR}', {m: 1, LR: -1}) for m in E4_TABLO]
    temsil = [('GRU TS+Statik+TF-IDF(ort)', ORT), ('GRU TS+Statik+TF-IDF(sıralı)', TAM),
              ('GRU TS+Statik+CXR-BERT(ort)', ORT), ('GRU TS+Statik+CXR-BERT(sıralı)', TAM),
              (M_TFIDF_LR, M_CB_LR), (M_CXR_LR, M_CB_LR),
              ('Transformer TS+Statik+TF-IDF(ort) ara füzyon', 'Transformer TS+Statik')]
    kontr += [(f'{a} − {b}', {a: 1, b: -1}) for a, b in temsil if a in P and b in P]
    ci, K = kumeli_bootstrap(y, P, g, kontr, n_boot=n_boot, seed=ns['SEED'])
    for k2 in ('AUROC', 'AUPRC'):
        K[f'Yorum ({k2})'] = [pratik_esdegerlik(a, b) for a, b in zip(K[f'Δ{k2} alt'], K[f'Δ{k2} üst'])]

    has = D['LN'] > 0                      # yalnız-metin modelleri raporu olan örneklerde de
    metin_m = [m for m in [M_TFIDF_LR, M_CB_LR, M_CXR_LR, TSS, TAM] if m in P]
    ci_n, _ = kumeli_bootstrap(y[has], {m: P[m][has] for m in metin_m}, g[has], [], n_boot=n_boot, seed=ns['SEED'])
    ci_n.insert(0, 'Alt küme', f'Landmark öncesi ≥1 rapor (n={int(has.sum())}, pozitif={int(y[has].sum())})')

    durum = pd.DataFrame([{'Bileşen': 'CXR-BERT gömmeleri', 'Durum': E['cxr_durum']}] +
                         [{'Bileşen': m, 'Durum': 'çalıştırılmadı (CXR-BERT yok)'} for m in atlanan])
    _yaz(oz.round(4), od, 'E4_performans_tekrar_tohum_ozeti.csv')
    _yaz(ci, od, 'E4_performans_ortalama_OOF_GA.csv')
    _yaz(K, od, 'E4_karsilastirmalar.csv')
    _yaz(ci_n, od, 'E4_yalniz_metin_raporlu_alt_kume.csv')
    _yaz(pd.concat(katlar, ignore_index=True).round(4), od, 'E4_kat_sonuclari.csv')
    _yaz(durum, od, 'E4_calistirma_durumu.csv')
    with open(os.path.join(od, 'E4_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E4_kol': kol, 'E4_n_tohum_derin': n_tohum, 'E4_n_boot': n_boot,
                                       'E4_derin': {m: list(E4_DERIN_TANIM[m]) for m in derin},
                                       'E4_sabit': sabit, 'E4_tfidf_svd': TFIDF_SVD_DIM,
                                       'E4_cxr_bert': CXR_BERT_ADI, 'E4_cxr_durum': E['cxr_durum'],
                                       'E4_transformer': 'd=32, 4 baş, 2 katman, öğrenilen konum, ortalama havuz',
                                       'E4_tcn': '4 nedensel blok, çekirdek 3, genişleme 1-2-4-8, 32 kanal'}),
                  f, ensure_ascii=False, indent=1)
    print(oz[['Model', 'AUROC ort.', 'AUPRC ort.']].round(4).to_string(index=False))
    return {'ozet': oz, 'ci': ci, 'karsilastirma': K, 'metin_alt_kume': ci_n, 'durum': durum}


# ------------------------------------------------------------------------------
# E6 — Klinik fayda (protokol Bölüm 6, E6). Eğitim yok: kayıtlı tahminlerden.
# ------------------------------------------------------------------------------
# ÇD: E1/E3/E4 kontrol noktalarındaki kat dışı tahminler ve her katın KENDİ iç doğrulamasında
# seçilmiş %80 duyarlılık eşiği. Diğer hedef duyarlılıklar (%60/70/90) için doğrulama tahmini
# saklanmadığından eşik değerlendirme kümesinde sabitlenir: bunlar betimleyici işletim noktalarıdır
# ve tabloda böyle etiketlenir. Zamansal test: E2 (K7) birincil tasarımının 5 tohum ortalaması.
E6_MODELLER = [LR, 'XGBoost', TSS, 'GRU-D TS+Statik', TAM, 'GRU TS+Statik+CXR-BERT(sıralı)']
E6_HEDEFLER = (0.6, 0.7, 0.8, 0.9)
E6_DCA_ESIKLERI = tuple(np.round(np.arange(0.01, 0.3001, 0.01), 2))
E6_DCA_KARSILASTIRMA_ESIKLERI = (0.05, 0.10, 0.15, 0.20)


def _e6_kat_kayitlari(ns, kol, m):
    """Modelin kontrol noktası klasörünü bulur; [(tekrar, kat, tohum, te, p, eşik)] döner."""
    kok = os.path.join(ns['_MAKALE']['ozel'], 'kontrol_noktalari')
    for ad in (f'E1_{kol}', f'E4_{kol}_derin', f'E4_{kol}_sabit'):
        d = os.path.join(kok, ad); f0 = os.path.join(d, 'rep0_kat0_tohum0.npz')
        if not os.path.exists(f0) or f'{m}||p' not in np.load(f0, allow_pickle=True).files:
            continue
        kay = []
        for f in sorted(os.listdir(d)):
            z = np.load(os.path.join(d, f), allow_pickle=True)
            if f'{m}||p' not in z.files:
                continue
            r, k, t = [int(x) for x in f[3:-4].replace('_kat', ' ').replace('_tohum', ' ').split()]
            kay.append((r, k, t, z['te'], z[f'{m}||p'], float(z[f'{m}||t'])))
        return kay
    return []


def _karisiklik(y, alarm):
    tp = int((alarm & (y == 1)).sum()); fp = int((alarm & (y == 0)).sum())
    fn = int((~alarm & (y == 1)).sum()); tn = int((~alarm & (y == 0)).sum())
    return tp, fp, fn, tn


def _alarm_olcutleri(y, alarm, s=None):
    tp, fp, fn, tn = _karisiklik(y, alarm); n = len(y)
    r = {'Duyarlılık': tp / max(tp + fn, 1), 'Özgüllük': tn / max(tn + fp, 1), 'PPD': tp / max(tp + fp, 1),
         'NPD': tn / max(tn + fn, 1), 'Doğru alarm başına yanlış alarm': fp / max(tp, 1),
         'Alarm / 100 örnek': 100 * (tp + fp) / n, 'Alarm başına yakalanan olay (NNA)': (tp + fp) / max(tp, 1)}
    if s is not None:
        for ad, c in (('ölüm', 'death_outcome'), ('yeni vazopressör', 'vaso_outcome')):
            pos = s[c].values.astype(int) == 1
            r[f'Duyarlılık ({ad})'] = float(alarm[pos].mean()) if pos.any() else np.nan
    return r


def _esik_sabit_duyarlilik(y, p, hedef):
    o = np.argsort(-p, kind='stable')
    sens = np.cumsum(y[o] == 1) / max(1, (y == 1).sum())
    k = int(np.argmax(sens >= hedef)) if (sens >= hedef).any() else len(p) - 1
    return float(p[o][k])


def _net_fayda(y, p, t):
    n = len(y); al = p >= t
    return ((al & (y == 1)).sum() - (al & (y == 0)).sum() * t / (1 - t)) / n


def _kume_dizinleri(g):
    d = {}
    for i, k in enumerate(g):
        d.setdefault(k, []).append(i)
    return [np.asarray(v) for v in d.values()]


def e6_dca(y, P, g, kume, n_boot, seed):
    prev = y.mean(); rows = []
    for t in E6_DCA_ESIKLERI:
        rows.append({'Küme': kume, 'Model': 'Herkese müdahale', 'Eşik olasılığı': t,
                     'Net fayda': prev - (1 - prev) * t / (1 - t)})
        rows.append({'Küme': kume, 'Model': 'Hiç kimseye', 'Eşik olasılığı': t, 'Net fayda': 0.0})
        for m, p in P.items():
            rows.append({'Küme': kume, 'Model': m, 'Eşik olasılığı': t, 'Net fayda': _net_fayda(y, p, t)})
    D = pd.DataFrame(rows); D['Standartlaştırılmış net fayda'] = D['Net fayda'] / prev
    D['Net fayda / 100 hasta örneği'] = 100 * D['Net fayda']
    # Eşleştirilmiş NB farkları (hasta-kümeli bootstrap)
    ciftler = [(a, b) for a, b in ((TSS, LR), (TAM, TSS), ('XGBoost', LR), ('GRU TS+Statik+CXR-BERT(sıralı)', TSS))
               if a in P and b in P]
    rng = np.random.default_rng(seed); gi = _kume_dizinleri(g)
    B = {(a, b, t): [] for a, b in ciftler for t in E6_DCA_KARSILASTIRMA_ESIKLERI}
    for _ in range(n_boot):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))])
        for a, b in ciftler:
            for t in E6_DCA_KARSILASTIRMA_ESIKLERI:
                B[(a, b, t)].append(_net_fayda(y[ix], P[a][ix], t) - _net_fayda(y[ix], P[b][ix], t))
    K = []
    for (a, b, t), v in B.items():
        v = np.asarray(v); lo, hi = np.percentile(v, [2.5, 97.5])
        K.append({'Küme': kume, 'Karşılaştırma': f'{a} − {b}', 'Eşik olasılığı': t,
                  'ΔNet fayda / 100': 100 * (_net_fayda(y, P[a], t) - _net_fayda(y, P[b], t)),
                  'GA alt / 100': 100 * lo, 'GA üst / 100': 100 * hi,
                  'p': float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))})
    K = pd.DataFrame(K)
    if len(K):
        K['p Holm'] = ns_holm(K['p'].values)
    return D, K


def e6_kalibrasyon_egrisi(y, P, kume, n_bin=10):
    from scipy.stats import beta
    rows = []
    for m, p in P.items():
        o = np.argsort(p, kind='stable')
        for b, ix in enumerate(np.array_split(o, n_bin)):
            k, n = int(y[ix].sum()), len(ix)
            lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0           # Clopper-Pearson
            hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
            rows.append({'Küme': kume, 'Model': m, 'Kutu': b + 1, 'n': n, 'Ortalama tahmin': float(p[ix].mean()),
                         'Gözlenen oran': k / n, 'Gözlenen GA alt': lo, 'Gözlenen GA üst': hi})
    return pd.DataFrame(rows)


def e6_sabit_duyarlilik(y, P, g, s, kume, n_boot, seed):
    """Değerlendirme kümesinde sabitlenmiş duyarlılıkta alarm yükü (betimleyici) ve modeller arası
    doğru alarm başına yanlış alarm farkı (eşik her bootstrap örneğinde yeniden sabitlenir)."""
    rows = []
    for m, p in P.items():
        for h in E6_HEDEFLER:
            t = _esik_sabit_duyarlilik(y, p, h)
            r = {'Küme': kume, 'Model': m, 'Hedef duyarlılık': h, 'Eşik': t,
                 'Eşik seçimi': 'değerlendirme kümesinde sabitlendi (betimleyici)'}
            r.update(_alarm_olcutleri(y, p >= t, s)); rows.append(r)
    R = pd.DataFrame(rows)
    ciftler = [(a, b) for a, b in ((TSS, LR), (TAM, TSS), ('XGBoost', LR), ('GRU-D TS+Statik', TSS),
                                   ('GRU TS+Statik+CXR-BERT(sıralı)', TSS)) if a in P and b in P]
    fa = lambda yy, pp, h: (lambda tp, fp, fn, tn: fp / max(tp, 1))(*_karisiklik(yy, pp >= _esik_sabit_duyarlilik(yy, pp, h)))
    rng = np.random.default_rng(seed); gi = _kume_dizinleri(g)
    B = {(a, b, h): [] for a, b in ciftler for h in E6_HEDEFLER}
    for _ in range(n_boot):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))])
        cache = {}
        for a, b in ciftler:
            for h in E6_HEDEFLER:
                for m in (a, b):
                    if (m, h) not in cache:
                        cache[(m, h)] = fa(y[ix], P[m][ix], h)
                B[(a, b, h)].append(cache[(a, h)] - cache[(b, h)])
    K = []
    for (a, b, h), v in B.items():
        v = np.asarray(v); lo, hi = np.percentile(v, [2.5, 97.5])
        K.append({'Küme': kume, 'Karşılaştırma': f'{a} − {b}', 'Hedef duyarlılık': h,
                  'Δ Doğru alarm başına yanlış alarm': fa(y, P[a], h) - fa(y, P[b], h), 'GA alt': lo, 'GA üst': hi,
                  'p': float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))})
    K = pd.DataFrame(K)
    if len(K):
        K['p Holm'] = ns_holm(K['p'].values)
    return R, K


def e6_bilesenler(s, P, g, kume, n_boot, seed):
    """Birleşik sonuçla eğitilmiş modellerin ölüm ve yeni vazopressör bileşenlerini ayrı ayırt etmesi."""
    out = []
    for ad, c in (('Birleşik sonuç', 'label'), ('Ölüm', 'death_outcome'), ('Yeni vazopressör', 'vaso_outcome')):
        yy = s[c].values.astype(int)
        ci, _ = kumeli_bootstrap(yy, P, g, [], n_boot=n_boot, seed=seed)
        ci.insert(0, 'Sonuç', ad); ci.insert(0, 'Küme', kume)
        ci.insert(2, 'Pozitif', int(yy.sum()))
        out.append(ci)
    return pd.concat(out, ignore_index=True)


def e6_alt_gruplar(s, LN, P, g, kume, n_boot, seed, min_pozitif=20):
    yas = s['age'].values
    gruplar = [('Yaş', '< 65', yas < 65), ('Yaş', '≥ 65', yas >= 65),
               ('Cinsiyet', 'Erkek', s.is_male.values == 1), ('Cinsiyet', 'Kadın', s.is_male.values == 0)]
    gruplar += [('Landmark', f'{L}. sa', s.lm.values == L) for L in sorted(s.lm.unique())]
    for ad, c in (('KOAH öyküsü', 'hx_copd'), ('KY öyküsü', 'hx_hf'), ('Landmark öncesi ABH', 'aki_lm'),
                  ('Kısıtlı bakım kararı', 'limited_care_lm')):
        if c in s:
            gruplar += [(ad, 'Var', s[c].values == 1), (ad, 'Yok', s[c].values == 0)]
    gruplar += [('Landmark öncesi rapor', 'Var', LN > 0), ('Landmark öncesi rapor', 'Yok', LN == 0)]
    y = s.label.values.astype(int); out = []
    for v, d, sel in gruplar:
        k = int(y[sel].sum())
        if k < min_pozitif or k == sel.sum():
            out.append(pd.DataFrame([{'Küme': kume, 'Değişken': v, 'Düzey': d, 'Örnek': int(sel.sum()), 'Pozitif': k,
                                      'Not': f'< {min_pozitif} pozitif: analiz edilmedi'}]))
            continue
        ci, _ = kumeli_bootstrap(y[sel], {m: p[sel] for m, p in P.items()}, g[sel], [], n_boot=n_boot, seed=seed)
        ci.insert(0, 'Pozitif', k); ci.insert(0, 'Örnek', int(sel.sum()))
        ci.insert(0, 'Düzey', d); ci.insert(0, 'Değişken', v); ci.insert(0, 'Küme', kume)
        ci['Not'] = 'çıkarımsal (≥ 50 pozitif)' if k >= E3_MIN_POZITIF else 'betimleyici (20–49 pozitif)'
        out.append(ci)
    return pd.concat(out, ignore_index=True)


def _e6_grafikler(od, dca, kal):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for kume in dca['Küme'].unique():
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        d = dca[dca['Küme'] == kume]
        for m, dd in d.groupby('Model', sort=False):
            st = dict(ls='--', color='grey') if m == 'Herkese müdahale' else dict(ls=':', color='black') if m == 'Hiç kimseye' else {}
            ax[0].plot(dd['Eşik olasılığı'], dd['Net fayda / 100 hasta örneği'], label=m, **st)
        ax[0].set_ylim(-0.5, max(0.5, d['Net fayda / 100 hasta örneği'].max() * 1.1))
        ax[0].set_xlabel('Eşik olasılığı'); ax[0].set_ylabel('Net fayda (100 örnek başına)')
        ax[0].set_title(f'Karar eğrisi — {kume}'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7)
        k = kal[kal['Küme'] == kume]
        for m, kk in k.groupby('Model', sort=False):
            ax[1].errorbar(kk['Ortalama tahmin'], kk['Gözlenen oran'],
                           yerr=[kk['Gözlenen oran'] - kk['Gözlenen GA alt'], kk['Gözlenen GA üst'] - kk['Gözlenen oran']],
                           marker='o', ms=3, capsize=2, lw=1, label=m)
        mx = float(max(k['Ortalama tahmin'].max(), k['Gözlenen oran'].max())) * 1.05
        ax[1].plot([0, mx], [0, mx], color='grey', ls='--', lw=1)
        ax[1].set_xlabel('Ortalama tahmin (ondalık dilim)'); ax[1].set_ylabel('Gözlenen olay oranı')
        ax[1].set_title(f'Kalibrasyon — {kume}'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=7)
        fig.tight_layout()
        ad = 'E6_dca_kalibrasyon_' + ('CD' if kume.startswith('Çapraz') else 'zamansal_test') + '.png'
        fig.savefig(os.path.join(od, ad), dpi=150); plt.close(fig)
        print(f'  yazıldı: {ad}')


def e6_calistir(ns, H, kol=ANA_KOL, n_boot=2000, modeller=None):
    od = os.path.join(ns['_MAKALE']['cikti'], 'E6'); os.makedirs(od, exist_ok=True)
    s = H['samples'].reset_index(drop=True); y = s.label.values.astype(int); g = s.subject_id.values
    LN = ns['build_note_sequences'](H['notes'], s, embed_fn=ns['embed_texts'])[3]
    modeller = list(modeller or E6_MODELLER)
    print(f'\n=== E6 klinik fayda | kol {kol} | eğitim yok ===')
    P, val80, bulunamayan = {}, [], []
    if LR in modeller and not _e6_kat_kayitlari(ns, kol, LR):
        # LR deterministiktir ve saniyeler içinde eğitilir; kaydı yoksa E1 bölmeleriyle yeniden uydurulur
        print('  LR kaydı bulunamadı; E1 bölmeleriyle yeniden uyduruluyor (tohumdan bağımsız).')
        cd_calistir(ns, kol_verisi(ns, H, kol), [LR], 1, f'E1_{kol}')
    for m in modeller:
        kay = _e6_kat_kayitlari(ns, kol, m)
        if not kay:
            bulunamayan.append(m); continue
        calis = sorted({(r, t) for r, _, t, *_ in kay})
        oofs = []
        for (r, t) in calis:
            p_oof = np.full(len(y), np.nan); al = np.zeros(len(y), bool)
            for (r2, _, t2, te, p, thr) in kay:
                if (r2, t2) == (r, t):
                    p_oof[te] = p; al[te] = p >= thr
            assert np.isfinite(p_oof).all(), f'{m}: tekrar {r} tohum {t} eksik'
            oofs.append(p_oof)
            row = {'Model': m, 'Tekrar': r + 1, 'Tohum': t}; row.update(_alarm_olcutleri(y, al, s)); val80.append(row)
        P[m] = np.mean(oofs, axis=0)
    if bulunamayan:
        print('  Kontrol noktası bulunamayan modeller (atlandı):', bulunamayan)
    V = pd.DataFrame(val80)
    sut = [c for c in V.columns if c not in ('Model', 'Tekrar', 'Tohum')]
    Vo = V.groupby('Model', sort=False)[sut].agg(['mean', 'std'])
    Vo.columns = [f'{a} {"ort." if b == "mean" else "SS"}' for a, b in Vo.columns]
    Vo = Vo.reset_index(); Vo.insert(1, 'Çalıştırma (tekrar×tohum)', V.groupby('Model', sort=False).size().values)
    Vo.insert(1, 'Eşik seçimi', 'her katın iç doğrulamasında %80 duyarlılık (tez yöntemi)')

    kumeler = [('Çapraz doğrulama (2×5, kat dışı)', s, y, g, P, LN)]
    yol = os.path.join(ns['_MAKALE']['ozel'], f'E2_{kol}_test_tahminleri.npz' if kol != REFERANS_KOL else 'E2_test_tahminleri.npz')
    if os.path.exists(yol):
        z = np.load(yol, allow_pickle=True); te = z['test_indeksi']
        birincil = [k for k in z.files if k.startswith('Birincil') and '||' in k]
        Pt = {k.split('||', 1)[1]: z[k] for k in birincil if k.split('||', 1)[1] in modeller}
        st = s.iloc[te].reset_index(drop=True)
        kumeler.append(('Zamansal test 2017–2019 (birincil tasarım)', st, y[te], g[te], Pt, LN[te]))
    else:
        print('  E2 test tahminleri bulunamadı; zamansal test analizleri atlandı.')

    dca, dcaK, kal, sab, sabK, bil, alt = [], [], [], [], [], [], []
    for kume, ss, yy, gg, PP, ln in kumeler:
        print(f'  {kume}: {len(yy)} örnek, {int(yy.sum())} pozitif, modeller: {list(PP)}')
        a, b = e6_dca(yy, PP, gg, kume, n_boot, ns['SEED']); dca.append(a); dcaK.append(b)
        kal.append(e6_kalibrasyon_egrisi(yy, PP, kume))
        a, b = e6_sabit_duyarlilik(yy, PP, gg, ss, kume, n_boot, ns['SEED']); sab.append(a); sabK.append(b)
        bil.append(e6_bilesenler(ss, PP, gg, kume, n_boot, ns['SEED']))
        alt.append(e6_alt_gruplar(ss, ln, PP, gg, kume, n_boot, ns['SEED']))
    dca, kal = pd.concat(dca, ignore_index=True), pd.concat(kal, ignore_index=True)
    _yaz(Vo.round(4), od, 'E6_alarm_yuku_dogrulama_esigi_80.csv')
    _yaz(V.round(4), od, 'E6_alarm_yuku_dogrulama_esigi_80_calistirma.csv')
    _yaz(pd.concat(sab, ignore_index=True).round(4), od, 'E6_alarm_yuku_sabit_duyarlilik.csv')
    _yaz(pd.concat(sabK, ignore_index=True).round(4), od, 'E6_alarm_yuku_karsilastirmalar.csv')
    _yaz(dca.round(5), od, 'E6_karar_egrisi.csv')
    _yaz(pd.concat(dcaK, ignore_index=True).round(4), od, 'E6_karar_egrisi_karsilastirmalar.csv')
    _yaz(kal.round(5), od, 'E6_kalibrasyon_egrisi.csv')
    _yaz(pd.concat(bil, ignore_index=True), od, 'E6_sonuc_bilesenleri.csv')
    _yaz(pd.concat(alt, ignore_index=True), od, 'E6_alt_gruplar.csv')
    _e6_grafikler(od, dca, kal)
    with open(os.path.join(od, 'E6_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E6_kol': kol, 'E6_modeller': list(P), 'E6_atlanan': bulunamayan,
                                       'E6_hedef_duyarliliklar': list(E6_HEDEFLER), 'E6_n_boot': n_boot,
                                       'E6_dca_esikleri': [float(t) for t in E6_DCA_ESIKLERI]}),
                  f, ensure_ascii=False, indent=1)
    print(Vo[['Model', 'Duyarlılık ort.', 'PPD ort.', 'Doğru alarm başına yanlış alarm ort.']].round(3).to_string(index=False))
    return {'dogrulama80': Vo, 'dca': dca}


# ==============================================================================
# E7 FİZİBİLİTE (makale_e7_fizibilite.py)
# ==============================================================================
# ==============================================================================
# makale_e7_fizibilite.py — E7 (eICU-CRD v2.0 kısmi dış doğrulama) için FİZİBİLİTE sorguları
# ------------------------------------------------------------------------------
# Protokol "Faz 0", Bölüm 6, E7 ilk adımı: model uygulanmadan önce, tezdeki kohort ve sonuç
# tanımlarının eICU karşılıklarıyla kohort büyüklüğü, olay sayıları ve 16 değişkenin kapsamı.
# Yalnızca toplu tablolar <CIKTI>/E7_fizibilite klasörüne yazılır. Hasta düzeyi tablo diske yazılmaz.
# Hastane kimlikleri dışarı verilmez; hastane bilgisi yalnızca sayı ve dağılım olarak raporlanır.
#
# eICU'da mutlak zaman yoktur; tüm zamanlar ICU birimine kabulden itibaren DAKİKA (offset).
# Tanım eşlemesi (MIMIC-IV tezi → eICU):
#   İlk ICU yatışı      : uniquepid başına (hospitaldischargeyear, patienthealthsystemstayid, unitvisitnumber) sırası
#   Yaş                 : patient.age ('> 89' → 90)
#   Landmark'ta ICU'da  : unitdischargeoffset ≥ L·60
#   Ölüm (önce/sonuç)   : hospitaldischargestatus = 'Expired' ve hospitaldischargeoffset < L·60 / [L·60, (L+24)·60)
#   KOAH/KY öyküsü      : pasthistory (yol metninde COPD / Congestive Heart Failure), landmark öncesi girilmiş
#                         [MIMIC'te önceki yatış tanıları; eICU'da önceki yatış yok → en yakın karşılık]
#   ABH (KDIGO)         : lab 'creatinine', tezle aynı 48 sa / 7 gün kuralı, tüm ölçümler landmark öncesi
#   Vazopressör         : infusiondrug (norepinefrin, epinefrin, vazopressin, fenilefrin, dopamin; hız > 0)
#   IMV (statik)        : treatment metninde 'mechanical ventilation', landmark öncesi
#   Kısıtlı bakım       : careplangeneral 'Care Limitation', 'Full therapy' dışındaki son değer
#   Acil yatış          : hospitaladmitsource / unitadmitsource = 'Emergency Department'
# ==============================================================================
import os

import numpy as np
import pandas as pd

E7_LANDMARKS = (24, 36, 48)
E7_UFUK = 24
E7_PENCERE = 24
EICU = 'physionet-data.eicu_crd'
VAZO_REGEX = r'norepinephrine|levophed|epinephrine|adrenalin|vasopressin|phenylephrine|neo-synephrine|neosynephrine|dopamine'


def _lms():
    return 'lms AS (SELECT lm FROM UNNEST([' + ', '.join(str(L) for L in E7_LANDMARKS) + ']) AS lm)'


def e7_kohort_sql(E=EICU):
    M = max(E7_LANDMARKS)
    return f"""
WITH {_lms()},
pt AS (
    SELECT p.patientunitstayid AS stay_id, p.uniquepid, p.hospitalid,
        CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END AS age,
        IF(p.gender = 'Male', 1, 0) AS is_male,
        p.unitdischargeoffset / 60.0 AS los_h,
        IF(p.hospitaldischargestatus = 'Expired', p.hospitaldischargeoffset, NULL) AS death_off,
        IF(p.hospitaladmitsource = 'Emergency Department' OR p.unitadmitsource = 'Emergency Department', 1, 0) AS emergency_adm,
        p.hospitaldischargeyear,
        ROW_NUMBER() OVER (PARTITION BY p.uniquepid
                           ORDER BY p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber) AS stay_rank
    FROM `{E}.patient` p
),
bl AS (SELECT pt.*, l.lm FROM pt CROSS JOIN lms l),
hx AS (
    SELECT ph.patientunitstayid AS stay_id, l.lm,
        MAX(IF(REGEXP_CONTAINS(LOWER(ph.pasthistorypath), r'copd'), 1, 0)) AS hx_copd,
        MAX(IF(REGEXP_CONTAINS(LOWER(ph.pasthistorypath), r'congestive heart failure'), 1, 0)) AS hx_hf
    FROM `{E}.pasthistory` ph CROSS JOIN lms l
    WHERE ph.pasthistoryenteredoffset < l.lm * 60
    GROUP BY 1, 2
),
dxs AS (
    SELECT d.patientunitstayid AS stay_id, l.lm,
        MAX(IF(REGEXP_CONTAINS(COALESCE(d.icd9code, ''), r'(^|, )(491|492|496|J44)'), 1, 0)) AS dx_copd,
        MAX(IF(REGEXP_CONTAINS(COALESCE(d.icd9code, ''), r'(^|, )(428|I50)'), 1, 0)) AS dx_hf
    FROM `{E}.diagnosis` d CROSS JOIN lms l
    WHERE d.diagnosisoffset < l.lm * 60
    GROUP BY 1, 2
),
creat AS (
    SELECT patientunitstayid AS stay_id, labresultoffset AS off, labresult AS val
    FROM `{E}.lab`
    WHERE labname = 'creatinine' AND labresult BETWEEN 0.1 AND 25
      AND labresultoffset >= -7 * 24 * 60 AND labresultoffset < {M} * 60
),
aki_pairs AS (
    SELECT l.lm, cur.stay_id, cur.off, cur.val AS cur_val,
        MIN(IF(ref.off >= cur.off - 48 * 60, ref.val, NULL)) AS min48, MIN(ref.val) AS min7d
    FROM creat cur
    CROSS JOIN lms l
    JOIN creat ref ON ref.stay_id = cur.stay_id
    WHERE cur.off >= -48 * 60 AND cur.off < l.lm * 60
      AND ref.off < cur.off AND ref.off >= cur.off - 7 * 24 * 60
    GROUP BY 1, 2, 3, 4
),
aki AS (
    SELECT stay_id, lm, MAX(IF(cur_val - min48 >= 0.3 OR cur_val / NULLIF(min7d, 0) >= 1.5, 1, 0)) AS aki_lm
    FROM aki_pairs GROUP BY 1, 2
),
vp AS (
    SELECT patientunitstayid AS stay_id, infusionoffset AS off
    FROM `{E}.infusiondrug`
    WHERE REGEXP_CONTAINS(LOWER(drugname), r'{VAZO_REGEX}')
      AND SAFE_CAST(drugrate AS FLOAT64) > 0
),
vaso AS (
    SELECT bl.stay_id, bl.lm,
        MAX(IF(vp.off < bl.lm * 60, 1, 0)) AS vaso_before,
        MAX(IF(vp.off >= bl.lm * 60 AND vp.off < (bl.lm + {E7_UFUK}) * 60, 1, 0)) AS vaso_outcome
    FROM bl JOIN vp ON vp.stay_id = bl.stay_id
    GROUP BY 1, 2
),
vent AS (
    SELECT t.patientunitstayid AS stay_id, l.lm, 1 AS vent_before
    FROM `{E}.treatment` t CROSS JOIN lms l
    WHERE REGEXP_CONTAINS(LOWER(t.treatmentstring), r'mechanical ventilation') AND t.treatmentoffset < l.lm * 60
    GROUP BY 1, 2
),
cpl AS (
    SELECT c.patientunitstayid AS stay_id, l.lm,
        MAX(IF(c.cplitemvalue != 'Full therapy', 1, 0)) AS limited_care_lm
    FROM `{E}.careplangeneral` c CROSS JOIN lms l
    WHERE c.cplgroup = 'Care Limitation' AND c.cplitemoffset < l.lm * 60
    GROUP BY 1, 2
),
inf_any AS (SELECT DISTINCT patientunitstayid AS stay_id FROM `{E}.infusiondrug`),
hosp AS (
    SELECT p.hospitalid, COUNT(*) AS hosp_n_stay, COUNT(i.stay_id) AS hosp_n_inf
    FROM `{E}.patient` p LEFT JOIN inf_any i ON i.stay_id = p.patientunitstayid
    GROUP BY 1
)
SELECT
    bl.stay_id, bl.uniquepid, bl.hospitalid, bl.lm, bl.stay_rank, bl.age, bl.is_male, bl.los_h,
    bl.emergency_adm, bl.hospitaldischargeyear,
    IF(bl.death_off IS NOT NULL AND bl.death_off < bl.lm * 60, 1, 0) AS death_before,
    IF(bl.death_off >= bl.lm * 60 AND bl.death_off < (bl.lm + {E7_UFUK}) * 60, 1, 0) AS death_outcome,
    COALESCE(h.hx_copd, 0) AS hx_copd, COALESCE(h.hx_hf, 0) AS hx_hf,
    COALESCE(d.dx_copd, 0) AS dx_copd, COALESCE(d.dx_hf, 0) AS dx_hf,
    COALESCE(a.aki_lm, 0) AS aki_lm,
    COALESCE(v.vaso_before, 0) AS vaso_before, COALESCE(v.vaso_outcome, 0) AS vaso_outcome,
    COALESCE(m.vent_before, 0) AS vent_before, COALESCE(c.limited_care_lm, 0) AS limited_care_lm,
    IF(ia.stay_id IS NULL, 0, 1) AS has_infusion_any,
    ho.hosp_n_inf / ho.hosp_n_stay AS hosp_inf_rate
FROM bl
LEFT JOIN hx h ON h.stay_id = bl.stay_id AND h.lm = bl.lm
LEFT JOIN dxs d ON d.stay_id = bl.stay_id AND d.lm = bl.lm
LEFT JOIN aki a ON a.stay_id = bl.stay_id AND a.lm = bl.lm
LEFT JOIN vaso v ON v.stay_id = bl.stay_id AND v.lm = bl.lm
LEFT JOIN vent m ON m.stay_id = bl.stay_id AND m.lm = bl.lm
LEFT JOIN cpl c ON c.stay_id = bl.stay_id AND c.lm = bl.lm
LEFT JOIN inf_any ia ON ia.stay_id = bl.stay_id
LEFT JOIN hosp ho ON ho.hospitalid = bl.hospitalid
WHERE bl.stay_rank = 1
"""


# 16 değişkenin eICU kaynakları: (özellik, tablo, zaman sütunu, giriş zamanı sütunu ya da None, koşul)
E7_DEGISKENLER = [
    ('heart_rate', 'vitalperiodic', 'observationoffset', None, 'heartrate IS NOT NULL'),
    ('resp_rate', 'vitalperiodic', 'observationoffset', None, 'respiration IS NOT NULL'),
    ('mean_bp', 'vitalperiodic', 'observationoffset', None, 'systemicmean IS NOT NULL'),
    ('mean_bp', 'vitalaperiodic', 'observationoffset', None, 'noninvasivemean IS NOT NULL'),
    ('spo2', 'vitalperiodic', 'observationoffset', None, 'sao2 IS NOT NULL'),
    ('temp_celsius', 'vitalperiodic', 'observationoffset', None, 'temperature IS NOT NULL'),
    ('temp_celsius', 'nursecharting', 'nursingchartoffset', 'nursingchartentryoffset',
     "nursingchartcelltypevalname = 'Temperature (C)'"),
    ('heart_rate', 'nursecharting', 'nursingchartoffset', 'nursingchartentryoffset',
     "nursingchartcelltypevalname = 'Heart Rate'"),
    ('gcs', 'nursecharting', 'nursingchartoffset', 'nursingchartentryoffset',
     "nursingchartcelltypevalname = 'GCS Total'"),
    ('lactate', 'lab', 'labresultoffset', None, "labname = 'lactate'"),
    ('creatinine', 'lab', 'labresultoffset', None, "labname = 'creatinine'"),
    ('glucose', 'lab', 'labresultoffset', None, "labname IN ('glucose', 'bedside glucose')"),
    ('wbc', 'lab', 'labresultoffset', None, "labname = 'WBC x 1000'"),
    ('platelet', 'lab', 'labresultoffset', None, "labname = 'platelets x 1000'"),
    ('bicarbonate', 'lab', 'labresultoffset', None, "labname IN ('bicarbonate', 'HCO3')"),
    ('ph', 'lab', 'labresultoffset', None, "labname = 'pH'"),
    ('pao2', 'lab', 'labresultoffset', None, "labname = 'paO2'"),
    ('urine_output', 'intakeoutput', 'intakeoutputoffset', 'intakeoutputentryoffset',
     "LOWER(cellpath) LIKE '%output%' AND LOWER(celllabel) LIKE '%urine%'"),
    ('fluid_balance', 'intakeoutput', 'intakeoutputoffset', 'intakeoutputentryoffset', 'nettotal IS NOT NULL'),
]


def e7_kapsam_sql(E=EICU):
    M = max(E7_LANDMARKS)
    parcalar = []
    for f, tab, t, giris, kosul in E7_DEGISKENLER:
        g = f'{giris} - {t}' if giris else 'NULL'
        parcalar.append(f"""    SELECT patientunitstayid AS stay_id, {t} AS off, CAST({g} AS FLOAT64) AS gecikme,
        '{f}' AS feature, '{tab}' AS kaynak
    FROM `{E}.{tab}`
    WHERE patientunitstayid IN (SELECT stay_id FROM k) AND {t} < {M} * 60 AND {t} >= {min(E7_LANDMARKS) - E7_PENCERE} * 60
      AND {kosul}""")
    obs = '\n    UNION ALL\n'.join(parcalar)
    return f"""
WITH {_lms()},
k AS (SELECT stay_id FROM UNNEST(@stay_ids) AS stay_id),
obs AS (
{obs}
)
SELECT o.stay_id, l.lm, o.feature, o.kaynak, COUNT(*) AS n,
    APPROX_QUANTILES(o.gecikme, 2)[SAFE_OFFSET(1)] AS gecikme_medyan_dk
FROM obs o CROSS JOIN lms l
WHERE o.off >= (l.lm - {E7_PENCERE}) * 60 AND o.off < l.lm * 60
GROUP BY 1, 2, 3, 4
"""


def e7_dislama(df):
    """Tezdeki apply_exclusions adımlarının eICU karşılığı (ilk yatış SQL'de uygulandı)."""
    steps = []

    def rec(ad, d):
        r = {'Adım': ad}
        r.update({f'{L}. sa': int((d.lm == L).sum()) for L in E7_LANDMARKS})
        r.update({'Toplam örnek': len(d), 'Hasta': int(d.uniquepid.nunique()), 'Hastane': int(d.hospitalid.nunique())})
        steps.append(r)

    rec('Hasta başına ilk ICU yatışı × landmark', df)
    df = df[df.age >= 18]; rec('Yaş ≥ 18', df)
    df = df[df.los_h >= df.lm]; rec("Landmark saatinde hâlâ ICU'da", df)
    df = df[df.death_before == 0]; rec('Landmark saatinde hayatta', df)
    df = df[(df.hx_copd == 1) | (df.hx_hf == 1) | (df.aki_lm == 1)]
    rec('KOAH/KY öyküsü (pasthistory) veya ABH (KDIGO, landmark öncesi)', df)
    df = df[df.vaso_before == 0]; rec('Landmark öncesi vazopressör almamış', df)
    df = df.assign(label=((df.vaso_outcome == 1) | (df.death_outcome == 1)).astype(int))
    return df.reset_index(drop=True), pd.DataFrame(steps)


def _sonuc_ozeti(s, ad):
    rows = []
    for L in list(E7_LANDMARKS) + ['Toplam']:
        d = s if L == 'Toplam' else s[s.lm == L]
        rows.append({'Alt küme': ad, 'Landmark': L if L == 'Toplam' else f'{L}. sa', 'Örnek': len(d),
                     'Hasta': int(d.uniquepid.nunique()), 'Hastane': int(d.hospitalid.nunique()),
                     'Pozitif': int(d.label.sum()), 'Prevalans': float(d.label.mean()) if len(d) else np.nan,
                     'Yeni vazopressör': int(d.vaso_outcome.sum()), 'Ölüm': int(d.death_outcome.sum())})
    return rows


def e7_fizibilite(client, run_query, cikti, E=EICU):
    od = os.path.join(cikti, 'E7_fizibilite'); os.makedirs(od, exist_ok=True)
    yaz = lambda d, ad: (d.to_csv(os.path.join(od, ad), index=False), print(f'  yazıldı: {ad}'))
    print('eICU kohort sorgusu...')
    ham = run_query(client, e7_kohort_sql(E))
    s, akis = e7_dislama(ham)
    print(akis.to_string(index=False))

    oz = _sonuc_ozeti(s, 'Tüm hastaneler')
    for esik in (0.10, 0.25):
        oz += _sonuc_ozeti(s[s.hosp_inf_rate >= esik],
                           f'infusiondrug kaydı olan yatış oranı ≥ %{int(100 * esik)} olan hastaneler')
    oz = pd.DataFrame(oz)

    # Statik özellikler ve tanım duyarlılığı
    st = [{'Özellik': 'Yaş (ortalama)', 'Değer': float(s.age.mean())},
          {'Özellik': 'Erkek (%)', 'Değer': 100 * float(s.is_male.mean())},
          {'Özellik': 'KOAH öyküsü, pasthistory (%)', 'Değer': 100 * float(s.hx_copd.mean())},
          {'Özellik': 'KY öyküsü, pasthistory (%)', 'Değer': 100 * float(s.hx_hf.mean())},
          {'Özellik': 'ABH, KDIGO landmark öncesi (%)', 'Değer': 100 * float(s.aki_lm.mean())},
          {'Özellik': 'Acil yatış (%)', 'Değer': 100 * float(s.emergency_adm.mean())},
          {'Özellik': 'Landmark öncesi IMV (%)', 'Değer': 100 * float(s.vent_before.mean())},
          {'Özellik': 'Kısıtlı bakım kararı, landmark öncesi (%)', 'Değer': 100 * float(s.limited_care_lm.mean())},
          {'Özellik': 'Herhangi bir infusiondrug kaydı olan yatış (%)', 'Değer': 100 * float(s.has_infusion_any.mean())}]
    on = ham[(ham.age >= 18) & (ham.los_h >= ham.lm) & (ham.death_before == 0) & (ham.vaso_before == 0)]
    alt = ((on.dx_copd == 1) | (on.dx_hf == 1) | (on.aki_lm == 1))
    st += [{'Özellik': 'Duyarlılık: KOAH/KY için diagnosis tablosu (landmark öncesi) kullanılırsa örnek sayısı',
            'Değer': int(alt.sum())},
           {'Özellik': 'Duyarlılık: aynı tanımla pozitif sayısı',
            'Değer': int(((on.vaso_outcome == 1) | (on.death_outcome == 1))[alt].sum())}]
    hs = s.groupby('hospitalid').size()
    st += [{'Özellik': 'Hastane başına örnek (medyan)', 'Değer': float(hs.median())},
           {'Özellik': 'Hastane başına örnek (25.–75. yüzdelik)', 'Değer': f'{hs.quantile(.25):.0f}–{hs.quantile(.75):.0f}'},
           {'Özellik': '≥ 10 pozitif olan hastane sayısı', 'Değer': int((s.groupby('hospitalid').label.sum() >= 10).sum())},
           {'Özellik': 'Taburculuk yılı aralığı', 'Değer': f'{int(s.hospitaldischargeyear.min())}–{int(s.hospitaldischargeyear.max())}'}]
    st = pd.DataFrame(st)

    print('Değişken kapsamı sorgusu (16 değişken, landmark öncesi 24 sa pencere)...')
    kap = run_query(client, e7_kapsam_sql(E), stay_ids=np.unique(s.stay_id.values))
    anahtar = s[['stay_id', 'lm']].copy()
    rows = []
    for (f, kaynak), g in kap.groupby(['feature', 'kaynak']):
        m = anahtar.merge(g[['stay_id', 'lm', 'n', 'gecikme_medyan_dk']], on=['stay_id', 'lm'], how='left')
        n = m.n.fillna(0)
        rows.append({'Değişken': f, 'eICU kaynağı': kaynak, 'Ölçümü olan örnek (%)': 100 * float((n > 0).mean()),
                     'Örnek başına ölçüm (medyan, olanlarda)': float(n[n > 0].median()) if (n > 0).any() else 0.0,
                     'Giriş gecikmesi, dk (örnek medyanlarının medyanı)':
                         float(m.gecikme_medyan_dk.dropna().median()) if m.gecikme_medyan_dk.notna().any() else np.nan})
    for f in sorted({d[0] for d in E7_DEGISKENLER}):
        alt_k = kap[kap.feature == f]
        m = anahtar.merge(alt_k.groupby(['stay_id', 'lm']).n.sum().reset_index(), on=['stay_id', 'lm'], how='left')
        n = m.n.fillna(0)
        rows.append({'Değişken': f, 'eICU kaynağı': 'TÜM KAYNAKLAR', 'Ölçümü olan örnek (%)': 100 * float((n > 0).mean()),
                     'Örnek başına ölçüm (medyan, olanlarda)': float(n[n > 0].median()) if (n > 0).any() else 0.0,
                     'Giriş gecikmesi, dk (örnek medyanlarının medyanı)': np.nan})
    kap_oz = pd.DataFrame(rows).sort_values(['Değişken', 'eICU kaynağı']).reset_index(drop=True)
    print(kap_oz[kap_oz['eICU kaynağı'] == 'TÜM KAYNAKLAR'].round(1).to_string(index=False))

    esleme = pd.DataFrame([
        {'Öğe': 'Zaman ekseni', 'MIMIC-IV (tez)': 'intime’dan itibaren saat; storetime (K7)',
         'eICU': 'birim kabulünden dakika (offset); vital/laboratuvar için kayıt zamanı yok',
         'Not': 'K7 storetime hizalaması yalnızca nursecharting ve intakeoutput için yaklaşık uygulanabilir'},
        {'Öğe': 'KOAH/KY öyküsü', 'MIMIC-IV (tez)': 'önceki yatışların ICD tanıları',
         'eICU': 'pasthistory (landmark öncesi girilmiş)', 'Not': 'duyarlılık: diagnosis tablosu'},
        {'Öğe': 'ABH', 'MIMIC-IV (tez)': 'KDIGO 48 sa/7 gün, storetime < landmark',
         'eICU': 'KDIGO 48 sa/7 gün, labresultoffset < landmark', 'Not': 'kayıt zamanı yok'},
        {'Öğe': 'Vazopressör', 'MIMIC-IV (tez)': 'inputevents 5 ilaç',
         'eICU': 'infusiondrug aynı 5 ilaç, hız > 0', 'Not': 'hastane düzeyinde kayıt eksikliği olası; duyarlılık alt kümeleri'},
        {'Öğe': 'Ölüm', 'MIMIC-IV (tez)': 'admissions.deathtime', 'eICU': 'hospitaldischargeoffset + Expired', 'Not': ''},
        {'Öğe': 'Radyoloji raporları', 'MIMIC-IV (tez)': 'MIMIC-IV-Note', 'eICU': 'yok',
         'Not': 'yalnızca yapılandırılmış modeller (GRU TS+Statik, LR): kısmi dış doğrulama'}])

    yaz(akis, 'E7_kohort_akisi.csv'); yaz(oz, 'E7_sonuc_ozeti.csv'); yaz(st, 'E7_statik_ve_duyarlilik.csv')
    yaz(kap_oz, 'E7_degisken_kapsami.csv'); yaz(esleme, 'E7_tanim_esleme.csv')
    print(oz.to_string(index=False))
    return {'akis': akis, 'ozet': oz, 'statik': st, 'kapsam': kap_oz}


# ==============================================================================
# E7 (makale_e7.py)
# ==============================================================================
# ==============================================================================
# makale_e7.py — E7: eICU-CRD v2.0'da KISMİ dış doğrulama (yalnızca yapılandırılmış modeller)
# ------------------------------------------------------------------------------
# Protokol "Faz 0", Bölüm 6, E7. Fizibilite (makale_e7_fizibilite.py) sonrası tam analiz.
#   * Modeller MIMIC-IV K7 (katı tam) kohortunun TAMAMINDA eğitilir: GRU TS+Statik, GRU TS, LR.
#     Statik girdiden 'has_note' çıkarılır (eICU'da radyoloji raporu yoktur). eICU'da yeniden eğitim,
#     yeniden kalibrasyon veya eşik ayarı YAPILMAZ: ön işleme, Platt ve %80 duyarlılık eşiği MIMIC'ten gelir.
#   * Ana analiz (protokolden sapma ii): infusiondrug kaydı olan yatış oranı ≥ %25 olan hastaneler.
#     Duyarlılık: tüm hastaneler, ≥ %10, KOAH/KY için diagnosis tablosu, yalnızca ölüm sonucu, landmark'lar.
#   * Belirsizlik: HASTANE-kümeli eşleştirilmiş bootstrap; hastane düzeyinde AUROC için rastgele etkili
#     meta-analiz (≥ 10 pozitif ve ≥ 10 negatif örneği olan hastaneler). Hastane kimlikleri dışarı verilmez.
#   * Çok modlu (metinli) modeller dış doğrulanmaz; sonuçlar "kısmi dış doğrulama" olarak raporlanır.
# Hasta düzeyi ara dosyalar yalnızca <CIKTI>/hasta_duzeyi_PAYLASMAYIN altına yazılır.
# ==============================================================================
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


E7_MODELLER = [LR, 'GRU TS', TSS]
E7_ANA_ESIK = 0.25                 # protokolden sapma (ii), 21.12.2026: ana analiz ≥ %25 hastaneler
E7_DUYARLILIK_ESIKLERI = (0.0, 0.10)
E7_META_MIN = 10


# ------------------------------------------------------------------------------
# 1. eICU zaman serisi (tezdeki timeseries_sql'in karşılığı; saat = birim kabulünden ⌊dakika/60⌋)
# ------------------------------------------------------------------------------
def e7_ts_sql(E=EICU, max_lm=48, lab_geri_sa=6):
    M = max_lm
    nc = {  # nursecharting değer adı → özellik, aralık
        'Heart Rate': ('heart_rate', 1, 300), 'Respiratory Rate': ('resp_rate', 1, 80),
        'Non-Invasive BP Mean': ('mean_bp', 10, 250), 'Invasive BP Mean': ('mean_bp', 10, 250),
        'O2 Saturation': ('spo2', 10, 100), 'Temperature (C)': ('temp_celsius', 25, 45),
        'GCS Total': ('gcs', 3, 15)}
    nc_case = '\n'.join(f"            WHEN nursingchartcelltypevalname = '{k}' AND v BETWEEN {a} AND {b} THEN '{f}'"
                        for k, (f, a, b) in nc.items())
    labs = {'lactate': ("'lactate'", 0.1, 30), 'creatinine': ("'creatinine'", 0.1, 25),
            'glucose': ("'glucose'", 10, 2000), 'wbc': ("'WBC x 1000'", 0, 500),
            'platelet': ("'platelets x 1000'", 1, 2000), 'bicarbonate': ("'bicarbonate'", 2, 60),
            'ph': ("'pH'", 6.5, 8.0), 'pao2': ("'paO2'", 15, 800)}
    lab_case = '\n'.join(f"            WHEN labname = {n} AND labresult BETWEEN {a} AND {b} THEN '{f}'"
                         for f, (n, a, b) in labs.items())
    lab_adlari = ', '.join(n for n, _, _ in labs.values())
    hr = lambda c: f'CAST(FLOOR({c} / 60) AS INT64)'
    return f"""
WITH k AS (SELECT stay_id FROM UNNEST(@stay_ids) AS stay_id),
vp AS (
    SELECT patientunitstayid AS stay_id, {hr('observationoffset')} AS hr,
        heartrate, respiration, systemicmean, sao2, temperature
    FROM `{E}.vitalperiodic`
    WHERE patientunitstayid IN (SELECT stay_id FROM k) AND observationoffset >= 0 AND observationoffset < {M} * 60
),
vit_raw AS (
    SELECT stay_id, hr, 'heart_rate' AS feature, heartrate AS val FROM vp WHERE heartrate BETWEEN 1 AND 300
    UNION ALL SELECT stay_id, hr, 'resp_rate', respiration FROM vp WHERE respiration BETWEEN 1 AND 80
    UNION ALL SELECT stay_id, hr, 'mean_bp', systemicmean FROM vp WHERE systemicmean BETWEEN 10 AND 250
    UNION ALL SELECT stay_id, hr, 'spo2', sao2 FROM vp WHERE sao2 BETWEEN 10 AND 100
    UNION ALL SELECT stay_id, hr, 'temp_celsius', temperature FROM vp WHERE temperature BETWEEN 25 AND 45
    UNION ALL
    SELECT patientunitstayid, {hr('observationoffset')}, 'mean_bp', noninvasivemean
    FROM `{E}.vitalaperiodic`
    WHERE patientunitstayid IN (SELECT stay_id FROM k) AND observationoffset >= 0 AND observationoffset < {M} * 60
      AND noninvasivemean BETWEEN 10 AND 250
    UNION ALL
    SELECT stay_id, hr, feature, v FROM (
        SELECT patientunitstayid AS stay_id, {hr('nursingchartoffset')} AS hr, v,
            CASE
{nc_case}
            END AS feature
        FROM (SELECT *, SAFE_CAST(nursingchartvalue AS FLOAT64) AS v FROM `{E}.nursecharting`
              WHERE patientunitstayid IN (SELECT stay_id FROM k)
                AND nursingchartoffset >= 0 AND nursingchartoffset < {M} * 60)
    ) WHERE feature IS NOT NULL
),
vit AS (SELECT stay_id, hr, feature, AVG(val) AS val FROM vit_raw GROUP BY 1, 2, 3),
io AS (
    SELECT patientunitstayid AS stay_id, {hr('intakeoutputoffset')} AS hr,
        IF(LOWER(cellpath) LIKE '%output%' AND REGEXP_CONTAINS(LOWER(CONCAT(cellpath, ' ', COALESCE(celllabel, ''))),
                                                               r'urine|foley|void|nephrostomy'), cellvaluenumeric, NULL) AS uo,
        IF(LOWER(cellpath) LIKE '%intake%', cellvaluenumeric, NULL) AS inn
    FROM `{E}.intakeoutput`
    WHERE patientunitstayid IN (SELECT stay_id FROM k) AND intakeoutputoffset >= 0 AND intakeoutputoffset < {M} * 60
      AND cellvaluenumeric > 0 AND cellvaluenumeric < 10000
),
io_h AS (SELECT stay_id, hr, SUM(uo) AS uo, SUM(inn) AS inn FROM io GROUP BY 1, 2),
lab AS (
    SELECT stay_id, GREATEST(0, hr) AS hr, feature, val FROM (
        SELECT patientunitstayid AS stay_id, {hr('labresultoffset')} AS hr, labresult AS val,
            CASE
{lab_case}
            END AS feature
        FROM `{E}.lab`
        WHERE patientunitstayid IN (SELECT stay_id FROM k) AND labname IN ({lab_adlari})
          AND labresultoffset >= -{lab_geri_sa} * 60 AND labresultoffset < {M} * 60
    ) WHERE feature IS NOT NULL
)
SELECT stay_id, hr, feature, val, hr AS avail_hr FROM vit WHERE hr BETWEEN 0 AND {M - 1}
UNION ALL
SELECT stay_id, hr, 'urine_output', uo, hr FROM io_h WHERE uo IS NOT NULL AND hr BETWEEN 0 AND {M - 1}
UNION ALL
SELECT stay_id, hr, 'fluid_balance', COALESCE(inn, 0) - COALESCE(uo, 0), hr FROM io_h WHERE hr BETWEEN 0 AND {M - 1}
UNION ALL
SELECT stay_id, hr, feature, val, hr FROM lab WHERE hr BETWEEN 0 AND {M - 1}
"""


# ------------------------------------------------------------------------------
# 2. eICU örnekleri: ana kohort (pasthistory) ∪ duyarlılık kohortu (diagnosis tablosu)
# ------------------------------------------------------------------------------
def e7_ornekler(ham):
    d = ham[(ham.stay_rank == 1) & (ham.age >= 18) & (ham.los_h >= ham.lm) & (ham.death_before == 0)
            & (ham.vaso_before == 0)].copy()
    d['k_ana'] = ((d.hx_copd == 1) | (d.hx_hf == 1) | (d.aki_lm == 1)).astype(int)
    d['k_dx'] = ((d.dx_copd == 1) | (d.dx_hf == 1) | (d.aki_lm == 1)).astype(int)
    d = d[(d.k_ana == 1) | (d.k_dx == 1)].copy()
    d['label'] = ((d.vaso_outcome == 1) | (d.death_outcome == 1)).astype(int)
    d['subject_id'] = d.uniquepid
    for L in E7_LANDMARKS[1:]:
        d[f'lm_{L}'] = (d.lm == L).astype(int)
    return d.sort_values(['stay_id', 'lm']).reset_index(drop=True)


def e7_stat_sutunlari(ns):
    return [c for c in ns['get_stat_cols']() if c != 'has_note']


# ------------------------------------------------------------------------------
# 3. Birleşik veri: MIMIC (eğitim/doğrulama) + eICU (iki test bloğu: pasthistory ve diagnosis statiği)
# ------------------------------------------------------------------------------
def e7_birlesik_veri(ns, Dm, es, ts_e):
    sc = e7_stat_sutunlari(ns)
    v_e, m_e, d_e = ns['build_dynamic'](ts_e, es)
    blok_dx = es.k_dx.values == 1
    es2 = es[blok_dx].copy()
    es2['hx_copd'], es2['hx_hf'] = es2.dx_copd, es2.dx_hf
    S_m = Dm['samples'][sc].values.astype(np.float32)
    S_e1 = es[sc].values.astype(np.float32); S_e2 = es2[sc].values.astype(np.float32)
    vals = np.concatenate([Dm['vals'], v_e, v_e[blok_dx]])
    mask = np.concatenate([Dm['mask'], m_e, m_e[blok_dx]])
    delta = np.concatenate([Dm['delta'], d_e, d_e[blok_dx]])
    S = np.concatenate([S_m, S_e1, S_e2])
    nm, ne, nd = len(S_m), len(S_e1), len(S_e2)
    ortak = ['subject_id', 'lm', 'label']
    sm = Dm['samples'][ortak].copy(); sm['subject_id'] = 'M' + sm.subject_id.astype(str)
    samples = pd.concat([sm, es[ortak], es2[ortak]], ignore_index=True)
    ni = np.concatenate([Dm['note_idx'], np.full((ne + nd,) + Dm['note_idx'].shape[1:], -1, Dm['note_idx'].dtype)])
    na = np.concatenate([Dm['note_age'], np.zeros((ne + nd,) + Dm['note_age'].shape[1:], Dm['note_age'].dtype)])
    LN = np.concatenate([Dm['LN'], np.zeros((ne + nd,) + Dm['LN'].shape[1:], Dm['LN'].dtype)])
    D = {'kol': 'E7', 'samples': samples, 'vals': vals, 'mask': mask, 'delta': delta, 'S_raw': S,
         'emb': Dm['emb'], 'note_idx': ni, 'note_age': na, 'LN': LN, 'Z_lr': ns['summary_features'](vals, mask, S)}
    idx = {'mimic': np.arange(nm), 'ana': np.arange(nm, nm + ne), 'dx': np.arange(nm + ne, nm + ne + nd)}
    return D, idx, es2


def e7_mimic_bolme(ns, s):
    y = s.label.values.astype(int); g = s.subject_id.values
    inner = StratifiedGroupKFold(n_splits=ns['INNER_VAL_FOLDS'], shuffle=True, random_state=ns['SEED'])
    tr, va = next(inner.split(np.zeros(len(y)), y, g))
    return tr, va


# ------------------------------------------------------------------------------
# 4. Değerlendirme
# ------------------------------------------------------------------------------
def _auc_se_hanley(auc, n1, n0):
    q1 = auc / (2 - auc); q2 = 2 * auc ** 2 / (1 + auc)
    v = (auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)
    return np.sqrt(max(v, 1e-12))


def e7_meta_analiz(y, P, hosp, kume, min_n=E7_META_MIN):
    """Hastane başına AUROC (logit ölçeği, Hanley–McNeil SH), DerSimonian–Laird rastgele etkiler.
    Yalnızca toplu sonuç ve dağılım yazılır; hastane kimliği yazılmaz."""
    from scipy.stats import norm, t as tdist
    rows = []
    hs = pd.Series(hosp)
    uygun = [h for h, ix in hs.groupby(hs).groups.items()
             if y[np.asarray(ix)].sum() >= min_n and (1 - y[np.asarray(ix)]).sum() >= min_n]
    for m, p in P.items():
        th, vh, aucs = [], [], []
        for h in uygun:
            ix = np.where(hosp == h)[0]; yy = y[ix]
            a = _hizli_auroc(yy, p[ix]); a = min(max(a, 1e-3), 1 - 1e-3)
            se = _auc_se_hanley(a, yy.sum(), len(yy) - yy.sum())
            th.append(np.log(a / (1 - a))); vh.append((se / (a * (1 - a))) ** 2); aucs.append(a)
        th, vh = np.asarray(th), np.asarray(vh); k = len(th)
        if k < 3:
            rows.append({'Küme': kume, 'Model': m, 'Hastane sayısı': k}); continue
        w = 1 / vh; mu_f = (w * th).sum() / w.sum(); Q = (w * (th - mu_f) ** 2).sum()
        tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        ws = 1 / (vh + tau2); mu = (ws * th).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
        z = norm.ppf(0.975); tq = tdist.ppf(0.975, k - 2)
        inv = lambda x: 1 / (1 + np.exp(-x))
        rows.append({'Küme': kume, 'Model': m, 'Hastane sayısı': k,
                     'Havuzlanmış AUROC': inv(mu), 'GA alt': inv(mu - z * se), 'GA üst': inv(mu + z * se),
                     'Öngörü aralığı alt': inv(mu - tq * np.sqrt(tau2 + se ** 2)),
                     'Öngörü aralığı üst': inv(mu + tq * np.sqrt(tau2 + se ** 2)),
                     'τ² (logit)': tau2, 'I² (%)': 100 * max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0,
                     'Hastane AUROC medyanı': float(np.median(aucs)),
                     'Hastane AUROC 25. yüzdelik': float(np.percentile(aucs, 25)),
                     'Hastane AUROC 75. yüzdelik': float(np.percentile(aucs, 75))})
    return pd.DataFrame(rows)


def e7_tanimlayici(ns, Dm, D, idx, es, sc):
    """Tablo 1 karşılığı: MIMIC (eğitim kohortu) ile eICU ana kohortunun toplu karşılaştırması."""
    rows = []
    kumeler = [('MIMIC-IV K7 (eğitim)', idx['mimic'], None)]
    ana = idx['ana'][es.k_ana.values == 1]
    kumeler.append(('eICU ana kohort, tüm hastaneler', ana, None))
    sel = ana[es.hosp_inf_rate.values[es.k_ana.values == 1] >= E7_ANA_ESIK]
    kumeler.append((f'eICU ana analiz (infusiondrug ≥ %{int(100 * E7_ANA_ESIK)})', sel, None))
    s = D['samples']
    for ad, ix, _ in kumeler:
        r = {'Küme': ad, 'Örnek': len(ix), 'Pozitif': int(s.label.values[ix].sum()),
             'Prevalans (%)': 100 * float(s.label.values[ix].mean())}
        for j, c in enumerate(sc):
            r[f'{c} (ort. / %)'] = float(D['S_raw'][ix, j].mean() * (1 if c == 'age' else 100))
        for j, f in enumerate(ns['DYN_COLS']):
            r[f'{f}: ölçümü olan örnek (%)'] = 100 * float((D['mask'][ix, :, j].sum(1) > 0).mean())
            with np.errstate(all='ignore'):
                r[f'{f}: son değer medyanı'] = float(np.nanmedian(np.where(D['mask'][ix, :, j] > 0, D['vals'][ix, :, j], np.nan)[:, -1])) \
                    if (D['mask'][ix, -1, j] > 0).any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows).T.reset_index().rename(columns={'index': 'Özellik'})


def e7_degerlendir(y, P, esik, hosp, s, kume, n_boot, seed, tam=True):
    kontr = [('GRU TS+Statik − lojistik regresyon', {TSS: 1, LR: -1}),
             ('GRU TS − lojistik regresyon', {'GRU TS': 1, LR: -1}),
             ('GRU: statik ekleme (TS+Statik − TS)', {TSS: 1, 'GRU TS': -1})]
    kontr = [(a, c) for a, c in kontr if all(m in P for m in c)]
    ci, K = kumeli_bootstrap(y, P, hosp, kontr, n_boot=n_boot, seed=seed)
    ci.insert(0, 'Küme', kume); K.insert(0, 'Küme', kume)
    ci.insert(1, 'Örnek', len(y)); ci.insert(2, 'Pozitif', int(y.sum())); ci.insert(3, 'Hastane', len(np.unique(hosp)))
    out = {'ci': ci, 'K': K}
    if not tam:
        return out
    kal, alarm = [], []
    for m, p in P.items():
        r = metrikler(y, p); r.update({'Küme': kume, 'Model': m, 'Ortalama tahmin': float(p.mean()),
                                       'Gözlenen oran': float(y.mean())})
        kal.append(r)
        a = {'Küme': kume, 'Model': m, 'MIMIC eşiği': esik[m]}
        a.update(_alarm_olcutleri(y, p >= esik[m], s)); alarm.append(a)
    out['kal'] = pd.DataFrame(kal); out['alarm'] = pd.DataFrame(alarm)
    out['egri'] = e6_kalibrasyon_egrisi(y, P, kume)
    out['dca'], out['dca_K'] = e6_dca(y, P, hosp, kume, n_boot, seed)
    return out


# ------------------------------------------------------------------------------
# 5. Ana akış
# ------------------------------------------------------------------------------
def e7_calistir(ns, H, client, kol=ANA_KOL, n_tohum=5, n_boot=2000, E=EICU):
    od = os.path.join(ns['_MAKALE']['cikti'], 'E7'); os.makedirs(od, exist_ok=True)
    ozel = os.path.join(ns['_MAKALE']['ozel'], 'E7'); os.makedirs(ozel, exist_ok=True)
    ham_yol = os.path.join(ozel, 'eicu_kohort.pkl'); ts_yol = os.path.join(ozel, 'eicu_ts.pkl')
    if os.path.exists(ham_yol):
        ham = pd.read_pickle(ham_yol)
    else:
        print('eICU kohort sorgusu...'); ham = ns['run_query'](client, e7_kohort_sql(E)); ham.to_pickle(ham_yol)
    es = e7_ornekler(ham); del ham
    print(f'eICU örnekleri: {len(es)} (ana {es.k_ana.sum()}, diagnosis {es.k_dx.sum()})')
    if os.path.exists(ts_yol):
        ts_e = pd.read_pickle(ts_yol)
    else:
        print('eICU zaman serisi sorgusu (birkaç dakika sürebilir)...')
        ts_e = ns['run_query'](client, e7_ts_sql(E, ns['MAX_LM'], ns['LAB_LOOKBACK_H']), np.unique(es.stay_id.values))
        ts_e.to_pickle(ts_yol)
    print('eICU zaman serisi satırı:', len(ts_e))

    Dm = kol_verisi(ns, H, kol)
    sc = e7_stat_sutunlari(ns)
    D, idx, es2 = e7_birlesik_veri(ns, Dm, es, ts_e); del ts_e
    s = D['samples']; y_all = s.label.values.astype(int)
    tr, va = e7_mimic_bolme(ns, s.iloc[idx['mimic']])
    te = np.concatenate([idx['ana'], idx['dx']])
    print(f'MIMIC eğitim {len(tr)} / doğrulama {len(va)} | eICU test {len(te)}')

    P_va, P_te, thr_tohum = {m: [] for m in E7_MODELLER}, {m: [] for m in E7_MODELLER}, []
    for k in range(n_tohum):
        dosya = os.path.join(ozel, f'tohum{k}.npz')
        z = dict(np.load(dosya)) if os.path.exists(dosya) else {}
        eksik = [m for m in E7_MODELLER if f'{m}||te' not in z and not (m == LR and k > 0)]
        if not eksik:
            print(f'  E7 tohum {k}: kontrol noktasından okundu, atlandı.')
        if eksik:
            snc = egit_tahmin(ns, D, eksik, tr, va, te, ns['SEED'] + 7919 * k)
            for m, (pv, pt, t) in snc.items():
                z[f'{m}||va'], z[f'{m}||te'], z[f'{m}||t'] = pv, pt, t
            np.savez_compressed(dosya, **z); print(f'  E7 tohum {k} tamamlandı')
        for m in E7_MODELLER:
            if f'{m}||te' in z:
                P_va[m].append(z[f'{m}||va']); P_te[m].append(z[f'{m}||te'])
                thr_tohum.append({'Model': m, 'Tohum': k, 'Eşik': float(z[f'{m}||t'])})
    # LR deterministiktir: tek kez eğitilir. GRU: tohum ortalaması (olasılık), eşik ortalama doğrulama tahmininden
    pva = {m: np.mean(v, axis=0) for m, v in P_va.items()}
    pte = {m: np.mean(v, axis=0) for m, v in P_te.items()}
    yva = y_all[idx['mimic']][va]
    esik = {m: float(ns['threshold_for_sensitivity'](yva, pva[m])) for m in E7_MODELLER}

    # Test bloklarını ayır
    ne = len(idx['ana'])
    P1 = {m: p[:ne] for m, p in pte.items()}; P2 = {m: p[ne:] for m, p in pte.items()}
    sonuc = {k2: [] for k2 in ('ci', 'K', 'kal', 'alarm', 'egri', 'dca', 'dca_K')}
    meta = []

    def ekle(o):
        for k2, v in o.items():
            sonuc[k2].append(v)

    hosp1 = es.hospitalid.values; ana = es.k_ana.values == 1; ir = es.hosp_inf_rate.values
    tanim = [(f'ANA: infusiondrug ≥ %{int(100 * E7_ANA_ESIK)} hastaneler', ana & (ir >= E7_ANA_ESIK))]
    tanim += [('Duyarlılık: tüm hastaneler' if e == 0 else f'Duyarlılık: infusiondrug ≥ %{int(100 * e)} hastaneler',
               ana & (ir >= e)) for e in E7_DUYARLILIK_ESIKLERI]
    for ad, sel in tanim:
        y = es.label.values[sel]
        ekle(e7_degerlendir(y, {m: p[sel] for m, p in P1.items()}, esik, hosp1[sel], es[sel], ad, n_boot, ns['SEED']))
        meta.append(e7_meta_analiz(y, {m: p[sel] for m, p in P1.items()}, hosp1[sel], ad))
    # Landmark'lar (ana küme)
    sel0 = tanim[0][1]
    for L in E7_LANDMARKS:
        sel = sel0 & (es.lm.values == L)
        ekle(e7_degerlendir(es.label.values[sel], {m: p[sel] for m, p in P1.items()}, esik, hosp1[sel], es[sel],
                            f'Ana küme, {L}. sa landmark', n_boot, ns['SEED'], tam=False))
    # Sonuç bileşenleri (ana küme ve tüm hastaneler): yalnızca ayırt etme
    for ad, sel in (tanim[0], tanim[1]):
        for c, cad in (('death_outcome', 'yalnızca ölüm'), ('vaso_outcome', 'yalnızca yeni vazopressör')):
            ekle(e7_degerlendir(es[c].values[sel].astype(int), {m: p[sel] for m, p in P1.items()}, esik, hosp1[sel],
                                es[sel], f'{ad} | sonuç: {cad}', n_boot, ns['SEED'], tam=False))
    # Duyarlılık: KOAH/KY tanımı diagnosis tablosundan (statik girdi de diagnosis'ten)
    ir2 = es2.hosp_inf_rate.values
    for ad, sel in ((f'Duyarlılık: diagnosis kohortu, infusiondrug ≥ %{int(100 * E7_ANA_ESIK)}', ir2 >= E7_ANA_ESIK),
                    ('Duyarlılık: diagnosis kohortu, tüm hastaneler', np.ones(len(es2), bool))):
        ekle(e7_degerlendir(es2.label.values[sel], {m: p[sel] for m, p in P2.items()}, esik, es2.hospitalid.values[sel],
                            es2[sel], ad, n_boot, ns['SEED']))

    # MIMIC iç doğrulama (erken durdurma ve Platt için kullanıldığından iyimser; yalnızca başvuru)
    ref = [{'Küme': 'MIMIC-IV iç doğrulama (iyimser başvuru)', 'Model': m, 'Örnek': len(va), 'Pozitif': int(yva.sum()),
            **metrikler(yva, pva[m])} for m in E7_MODELLER]

    birles = lambda L: pd.concat([x for x in L if x is not None and len(x)], ignore_index=True)
    K = birles(sonuc['K'])
    if len(K):     # Holm: her kümenin kendi karşılaştırma ailesi içinde
        for k2 in ('AUROC', 'AUPRC', 'Brier'):
            K[f'p Holm ({k2})'] = K.groupby('Küme')[f'p ({k2})'].transform(lambda p: ns_holm(p.values))
    _yaz(birles(sonuc['ci']), od, 'E7_performans_GA.csv')
    _yaz(K, od, 'E7_karsilastirmalar.csv')
    _yaz(birles(sonuc['kal']).round(4), od, 'E7_kalibrasyon.csv')
    _yaz(birles(sonuc['alarm']).round(4), od, 'E7_mimic_esiginde_alarm.csv')
    _yaz(birles(sonuc['egri']).round(4), od, 'E7_kalibrasyon_egrisi.csv')
    _yaz(birles(sonuc['dca']).round(5), od, 'E7_dca.csv')
    _yaz(birles(sonuc['dca_K']).round(5), od, 'E7_dca_karsilastirma.csv')
    _yaz(birles(meta).round(4), od, 'E7_hastane_meta_analizi.csv')
    _yaz(pd.DataFrame(ref).round(4), od, 'E7_mimic_ic_dogrulama.csv')
    _yaz(pd.DataFrame(thr_tohum).round(4), od, 'E7_tohum_esikleri.csv')
    _yaz(e7_tanimlayici(ns, Dm, D, idx, es, sc), od, 'E7_kohort_karsilastirma.csv')
    with open(os.path.join(od, 'E7_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E7_kol': kol, 'E7_modeller': E7_MODELLER, 'E7_n_tohum': n_tohum,
                                       'E7_n_boot': n_boot, 'E7_ana_esik': E7_ANA_ESIK, 'E7_statik': sc,
                                       'E7_esikler_MIMIC': esik}), f, ensure_ascii=False, indent=1)
    _e7_grafik(od, birles(sonuc['dca']), birles(sonuc['egri']), tanim[0][0])
    return {'ci': birles(sonuc['ci']), 'K': K, 'meta': birles(meta)}


def _e7_grafik(od, dca, kal, ana_ad):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    d = dca[dca['Küme'] == ana_ad]
    for m, g in d.groupby('Model'):
        ax[0].plot(g['Eşik olasılığı'], g['Net fayda / 100 hasta örneği'], label=m,
                   ls='--' if m in ('Herkese müdahale', 'Hiç kimseye') else '-')
    ax[0].set_xlabel('Eşik olasılığı'); ax[0].set_ylabel('Net fayda / 100 örnek'); ax[0].legend(fontsize=7)
    ax[0].set_ylim(bottom=-0.5); ax[0].set_title('Karar eğrisi (eICU ana küme)')
    k = kal[kal['Küme'] == ana_ad]
    for m, g in k.groupby('Model'):
        ax[1].plot(g['Ortalama tahmin'], g['Gözlenen oran'], marker='o', label=m)
    mx = float(max(k['Ortalama tahmin'].max(), k['Gözlenen oran'].max())) if len(k) else 1
    ax[1].plot([0, mx], [0, mx], 'k:', lw=1); ax[1].set_xlabel('Ortalama tahmin'); ax[1].set_ylabel('Gözlenen oran')
    ax[1].set_title('Kalibrasyon (eICU ana küme, ondalık kutular)'); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(od, 'E7_dca_kalibrasyon.png'), dpi=150); plt.close(fig)
    print('  yazıldı: E7_dca_kalibrasyon.png')


# ==============================================================================
# IJMI EK ANALİZLERİ (makale_ijmi.py)
# ==============================================================================
# ==============================================================================
# makale_ijmi.py — IJMI revizyonu için ek analizler (sonradan eklenen analizler)
# ------------------------------------------------------------------------------
#   E8  : K2–K7 farkının çok tohumlu doğrulaması ve ayrıştırılması (MIMIC-IV v2.2, aynı 2×5 hasta bölmeleri)
#           K2  = tez tanımı (orantılı sıvı; vital/GCS/idrar charttime saatinde, kayıt zamanı denetlenmez)
#           K5  = K2 + vital/GCS/idrar için landmark'ta henüz KAYDEDİLMEMİŞ ölçümler dışlanır
#                 (değer ölçüm [charttime] saatinde kalır; yalnızca dışlama)
#           K7  = K5 + katı sıvı dengesi (birincil tanım)
#           K7s = K7 + kaydedilmiş ölçümler KAYIT (storetime) saatine yerleştirilir (dışlama + kaydırma)
#         Karşılaştırmalar: K7−K2 (birincil), K5−K2 (dışlama etkisi), K7−K5 (sıvı), K7s−K7 (saat kaydırma etkisi)
#   E7b : eICU'da MIMIC eşiğinin (%80 duyarlılık hedefi) davranışı: hastane-kümeli GA'lar (duyarlılık, özgüllük,
#         PPD, alarm yükü, AUROC, B/G, net fayda ve LR'ye göre farklar), hastane düzeyinde alarm yükü dağılımı,
#         hasta başına tekrar eden alarmlar. Yeniden eğitim yok: E7 tohum önbelleklerinden.
#   EK  : Erken YBÜ taburculuğu duyarlılık analizi ve MIMIC'te hasta başına tekrar eden alarmlar (K7, OOF).
# Yalnızca toplu tablolar <CIKTI>/E8, E7b, Ek_takip altına yazılır; hasta düzeyi ara dosyalar
# <CIKTI>/hasta_duzeyi_PAYLASMAYIN altında kalır.
# ==============================================================================
import json
import os

import numpy as np
import pandas as pd


KAYDIRMA_KOLLARI = {'K7s_kayit_saati': 'K7_kati_tam', 'K5s_kayit_saati': 'K5_vital_storetime'}
IJMI_KOLLAR = {
    'K2_orantili': 'Tez tanımı: vital/GCS/idrar ölçüm (charttime) saatinde; kayıt zamanı denetlenmez; orantılı sıvı',
    'K5_vital_storetime': 'K2 + landmark anında henüz kaydedilmemiş vital/GCS/idrar ölçümleri dışlanır (değer ölçüm saatinde kalır)',
    'K7_kati_tam': 'K5 + katı sıvı dengesi (yalnızca landmark öncesi kaydedilmiş sıvı) — birincil tanım',
    'K7s_kayit_saati': 'K7 + kaydedilmiş vital/GCS/idrar ölçümleri kayıt (storetime) saatine yerleştirilir',
}
IJMI_KARSILASTIRMALAR = [
    ('K7 − K2 (birincil)', 'K7_kati_tam', 'K2_orantili'),
    ('K5 − K2 (kaydedilmemiş ölçümlerin dışlanması)', 'K5_vital_storetime', 'K2_orantili'),
    ('K7 − K5 (katı sıvı dengesi)', 'K7_kati_tam', 'K5_vital_storetime'),
    ('K7s − K7 (ölçümün kayıt saatine yerleştirilmesi)', 'K7s_kayit_saati', 'K7_kati_tam'),
    ('K7s − K2 (dışlama + kaydırma + katı sıvı)', 'K7s_kayit_saati', 'K2_orantili'),
]
NB_ESIKLERI = (0.05, 0.10, 0.15, 0.20)


# ------------------------------------------------------------------------------
# 0. Kollar
# ------------------------------------------------------------------------------
def kayit_saatine_kaydir(cs, max_lm):
    """chart_st satırlarını kayıt saatine taşır: hr := max(hr, avail_hr). Aynı saate düşen değerler yeniden
    birleştirilir (idrar: toplam; diğerleri: ortalama). Kayıt saati = yeni saat (avail_hr = hr)."""
    c = cs.copy()
    c['hr'] = np.maximum(c.hr.values.astype(float), c.avail_hr.values.astype(float))
    c = c[c.hr <= max_lm - 1]
    c['hr'] = c.hr.astype(int)
    uo = c.feature == 'urine_output'
    a = c[~uo].groupby(['stay_id', 'hr', 'feature'], as_index=False).val.mean()
    b = c[uo].groupby(['stay_id', 'hr', 'feature'], as_index=False).val.sum()
    out = pd.concat([a, b], ignore_index=True)
    out['avail_hr'] = out.hr
    return out[['stay_id', 'hr', 'feature', 'val', 'avail_hr']]


def _kaydirilmis_H(ns, H):
    H2 = dict(H)
    H2['chart_st'] = kayit_saatine_kaydir(H['chart_st'], ns['MAX_LM'])
    H2['chart_st_sivi'] = H['chart_st']          # sıvı dengesindeki idrar yalnızca dışlama kuralıyla
    return H2


def dinamik_kol_ijmi(ns, H, kol):
    if kol in KAYDIRMA_KOLLARI:
        return dinamik_kol(ns, _kaydirilmis_H(ns, H), KAYDIRMA_KOLLARI[kol])
    return dinamik_kol(ns, H, kol)


def kol_verisi_ijmi(ns, H, kol):
    if kol in KAYDIRMA_KOLLARI:
        D = kol_verisi(ns, _kaydirilmis_H(ns, H), KAYDIRMA_KOLLARI[kol])
        D['kol'] = kol
        return D
    return kol_verisi(ns, H, kol)


def zaman_kaydirma_ozeti(ns, cs, kume):
    """Toplu özet: ölçüm saati ile kayıt saati farkı; her landmark'ta dışlanan ve kaydırılan ölçüm oranı."""
    c = cs[(cs.hr >= 0) & (cs.hr <= ns['MAX_LM'] - 1)]
    fark = c.avail_hr.values.astype(float) - c.hr.values.astype(float)
    rows = []
    for f in ['Tümü'] + sorted(c.feature.unique()):
        s = np.ones(len(c), bool) if f == 'Tümü' else (c.feature.values == f)
        d = fark[s]
        r = {'Kohort': kume, 'Değişken': f, 'Saatlik ölçüm satırı': int(s.sum()),
             'Kayıt saati > ölçüm saati (%)': 100 * float((d > 0).mean()) if len(d) else np.nan,
             'Saat farkı ≥ 2 (%)': 100 * float((d >= 2).mean()) if len(d) else np.nan,
             'Saat farkı p50': float(np.percentile(d, 50)) if len(d) else np.nan,
             'Saat farkı p90': float(np.percentile(d, 90)) if len(d) else np.nan,
             'Saat farkı p99': float(np.percentile(d, 99)) if len(d) else np.nan}
        for L in ns['LANDMARKS']:
            w = s & (c.hr.values < L) & (c.hr.values >= L - ns['WINDOW_H'])
            av = c.avail_hr.values.astype(float)
            n = max(int(w.sum()), 1)
            r[f'L{L}: dışlanan (kayıt ≥ L) %'] = 100 * float((w & (av >= L)).sum()) / n
            r[f'L{L}: kaydırılan (ölçüm < kayıt < L) %'] = 100 * float((w & (av < L) & (av > c.hr.values)).sum()) / n
        rows.append(r)
    return pd.DataFrame(rows)


def kol_kurallari():
    return {'kollar': IJMI_KOLLAR, 'karsilastirmalar': [{'ad': a, 'kol': b, 'referans': c} for a, b, c in IJMI_KARSILASTIRMALAR],
            'saat_tanimi': 'hr = ⌊(charttime − YBÜ kabul) / 1 sa⌋; avail_hr = aynı saat içindeki en geç COALESCE(storetime, charttime) saati',
            'landmark_kurali': 'bir satır L landmark’ında yalnızca hr < L ve avail_hr < L ise kullanılır (tez build_dynamic)',
            'kaydirma_kurali': 'K7s: hr := max(hr, avail_hr); aynı saatte birleşen değerler ortalama (idrar: toplam)',
            'sivi_dengesi': 'K3, K7, K7s: giriş yalnızca bitiş ve kayıt zamanı < L; idrar yalnızca avail_hr < L '
                               '(K7s dahil, ölçüm saatinde; sıvı dengesi kayıt saatine kaydırılmaz). '
                               'K1, K2, K5: tezdeki sıvı dengesi (idrar ölçüm saatiyle).',
            'laboratuvar': 'tüm kollarda laboratuvar değerleri tezdeki gibi COALESCE(storetime, charttime) ile denetlenir',
            'sabitlendi': '2026-12-23, sonuçlar görülmeden önce',
            'duzeltme': '2026-12-24: katı sıvı dengesinde idrar da kayıt zamanıyla denetlenir'}


def _kontrastlar(kollar, modeller):
    out = []
    for ad, a, b in IJMI_KARSILASTIRMALAR:
        if a in kollar and b in kollar:
            for m in modeller:
                out.append((f'{ad} | {m}', {f'{a}|{m}': 1, f'{b}|{m}': -1}))
    return out


def _yorumla(K):
    for k in ('AUROC', 'AUPRC'):
        if f'Δ{k} alt' in K:
            K[f'Yorum ({k})'] = [pratik_esdegerlik(a, b) for a, b in zip(K[f'Δ{k} alt'], K[f'Δ{k} üst'])]
    return K


def _tohum_ozeti(Kt):
    """Tohum düzeyi farkların dağılımı (her tohum: tekrarların ortalaması alınmış OOF)."""
    rows = []
    for lab, g in Kt.groupby('Karşılaştırma', sort=False):
        r = {'Karşılaştırma': lab, 'Tohum sayısı': len(g)}
        for k in ('AUROC', 'AUPRC'):
            d = g[f'Δ{k}'].values
            r.update({f'Δ{k} ort.': d.mean(), f'Δ{k} SS': d.std(ddof=1) if len(d) > 1 else np.nan,
                      f'Δ{k} min': d.min(), f'Δ{k} maks': d.max(), f'Δ{k} < 0 olan tohum': int((d < 0).sum()),
                      f'GA 0’ı dışlayan tohum ({k})': int(((g[f'Δ{k} üst'] < 0) | (g[f'Δ{k} alt'] > 0)).sum())})
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# E8: çok tohumlu çapraz doğrulama
# ------------------------------------------------------------------------------
def e8_calistir(ns, H, kollar=None, modeller=(TSS, LR), n_tohum=5, n_boot=2000, n_boot_tohum=500):
    kollar = list(kollar or IJMI_KOLLAR)
    od = os.path.join(ns['_MAKALE']['cikti'], 'E8'); os.makedirs(od, exist_ok=True)
    s = H['samples']; y = s.label.values.astype(int); g = s.subject_id.values
    with open(os.path.join(od, 'E8_kol_kurallari.json'), 'w', encoding='utf-8') as f:
        json.dump(kol_kurallari(), f, ensure_ascii=False, indent=1)
    _yaz(zaman_kaydirma_ozeti(ns, H['chart_st'], 'MIMIC-IV v2.2 (geliştirme)'), od, 'E8_zaman_farki_ozeti.csv')
    Pt, perf, siz, ref = {}, [], [], None
    for kol in kollar:
        print(f'\n=== E8 {kol}: {IJMI_KOLLAR.get(kol, "")} ===')
        D = kol_verisi_ijmi(ns, H, kol)
        assert (D['samples'].label.values == y).all()
        if kol == REFERANS_KOL:
            ref = D
        elif ref is not None:
            siz.append(sizinti_ozeti(ns, ref, D))
        oof, _ = cd_calistir(ns, D, list(modeller), n_tohum, f'E1_{kol}')
        for m in modeller:
            for k in range(n_tohum):
                reps = [oof[(m, r, k)] for r in range(ns['N_REPEATS'])]
                for r, p in enumerate(reps):
                    perf.append({'Kol': kol, 'Model': m, 'Tohum': k, 'Tekrar': r + 1,
                                 'AUROC': _hizli_auroc(y, p), 'AUPRC': _hizli_auprc(y, p)})
                Pt[(kol, m, k)] = np.mean(reps, axis=0)
        if D is not ref:
            del D
    kontr = _kontrastlar(kollar, modeller)
    # (a) Tohum düzeyi: her tohum ayrı, hasta-kümeli eşleştirilmiş bootstrap (tohum 0 = önceki E1 sonucu)
    Kt = []
    for k in range(n_tohum):
        P = {f'{kol}|{m}': Pt[(kol, m, k)] for kol in kollar for m in modeller}
        _, K = kumeli_bootstrap(y, P, g, kontr, n_boot=n_boot_tohum, seed=ns['SEED'] + k)
        K.insert(1, 'Tohum', k); Kt.append(K)
    Kt = pd.concat(Kt, ignore_index=True)
    # (b) Tohum ortalaması alınmış OOF: birincil çok tohumlu tahmin, hasta-kümeli %95 GA, Holm
    P = {f'{kol}|{m}': np.mean([Pt[(kol, m, k)] for k in range(n_tohum)], axis=0) for kol in kollar for m in modeller}
    ci, K = kumeli_bootstrap(y, P, g, kontr, n_boot=n_boot, seed=ns['SEED'])
    K = _yorumla(K)
    ci[['Kol', 'Model']] = ci.Model.str.split('|', n=1, expand=True)
    oz = _tohum_ozeti(Kt).merge(K[['Karşılaştırma', 'ΔAUROC (%95 GA)', 'p Holm (AUROC)', 'Yorum (AUROC)',
                                    'ΔAUPRC (%95 GA)', 'p Holm (AUPRC)', 'Yorum (AUPRC)']], on='Karşılaştırma', how='left')
    perf = pd.DataFrame(perf)
    _yaz(perf.round(4), od, 'E8_tohum_tekrar_performansi.csv')
    _yaz(ci, od, 'E8_performans_tohum_ortalamasi_GA.csv')
    _yaz(K, od, 'E8_karsilastirmalar_tohum_ortalamasi.csv')
    _yaz(Kt, od, 'E8_karsilastirmalar_tohum_duzeyi.csv')
    _yaz(oz, od, 'E8_karsilastirma_ozeti.csv')
    _yaz(pd.concat(siz, ignore_index=True) if siz else pd.DataFrame(), od, 'E8_girdi_degisimi.csv')
    with open(os.path.join(od, 'E8_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump(guvenli_ayarlar(ns, {'E8_kollar': kollar, 'E8_modeller': list(modeller), 'E8_n_tohum': n_tohum,
                                       'E8_n_boot': n_boot, 'E8_n_boot_tohum': n_boot_tohum}), f, ensure_ascii=False, indent=1)
    return {'ozet': oz, 'K': K, 'ci': ci}


# ------------------------------------------------------------------------------
# Tekrar eden alarmlar (hasta başına)
# ------------------------------------------------------------------------------
def tekrar_eden_alarmlar(y, alarm, hasta, lm):
    d = pd.DataFrame({'h': hasta, 'y': y.astype(int), 'a': alarm.astype(int), 'lm': lm}).sort_values(['h', 'lm'])
    d['onceki_alarm'] = d.groupby('h').a.cumsum() - d.a           # aynı hastada daha önce alarm var mı
    d['tekrar'] = (d.a == 1) & (d.onceki_alarm > 0)
    h = d.groupby('h').agg(n=('a', 'size'), alarm=('a', 'sum'), olay=('y', 'max'))
    ah = h[h.alarm > 0]
    ilk = d[(d.a == 1) & (d.onceki_alarm == 0)]                    # yalnızca ilk alarm (sonrakiler susturulursa)
    yakalanan_olayli_hasta = d[(d.a == 1) & (d.y == 1)].h.nunique()
    olayli_hasta = int((h.olay == 1).sum())
    r = {'Örnek': len(d), 'Hasta': len(h), 'Alarm / 100 örnek': 100 * d.a.mean(),
         'Alarm alan hasta (%)': 100 * len(ah) / len(h),
         'Olay yaşamayan hastalarda alarm alan (%)': 100 * float((h[h.olay == 0].alarm > 0).mean()) if (h.olay == 0).any() else np.nan,
         'Olaylı hastalarda olaylı landmark’ta alarm (%)': 100 * yakalanan_olayli_hasta / max(olayli_hasta, 1),
         'Alarm alan hasta başına alarm (ort.)': float(ah.alarm.mean()) if len(ah) else np.nan,
         'Alarm alan hastalarda ≥ 2 alarm (%)': 100 * float((ah.alarm >= 2).mean()) if len(ah) else np.nan,
         'Tekrar alarm oranı (tüm alarmlar içinde, %)': 100 * float(d.tekrar.sum()) / max(int(d.a.sum()), 1),
         'Yalnızca ilk alarm: alarm / 100 örnek': 100 * len(ilk) / len(d),
         'Yalnızca ilk alarm: olaylı örnek duyarlılığı': float(((d.a == 1) & (d.y == 1) & (d.onceki_alarm == 0)).sum()) / max(int(d.y.sum()), 1),
         '≥ 2 landmark’lı, olaysız hastalarda her landmark’ta alarm (%)':
             100 * float(((h.n >= 2) & (h.olay == 0) & (h.alarm == h.n)).sum()) / max(int(((h.n >= 2) & (h.olay == 0)).sum()), 1)}
    for k in (1, 2, 3):
        r[f'Alarm alan hastalarda tam {k} alarm (%)'] = 100 * float((ah.alarm == k).mean()) if len(ah) else np.nan
    return r


# ------------------------------------------------------------------------------
# E7b: eICU'da MIMIC eşiği — hastane-kümeli GA'lar
# ------------------------------------------------------------------------------
def _e7b_olcutler(y, P, esik):
    out = {}
    for m, p in P.items():
        a = p >= esik[m]; tp = int((a & (y == 1)).sum()); fp = int((a & (y == 0)).sum())
        fn = int((~a & (y == 1)).sum()); tn = int((~a & (y == 0)).sum())
        out[(m, 'Duyarlılık')] = tp / max(tp + fn, 1); out[(m, 'Özgüllük')] = tn / max(tn + fp, 1)
        out[(m, 'PPD')] = tp / max(tp + fp, 1); out[(m, 'NPD')] = tn / max(tn + fn, 1)
        out[(m, 'Alarm / 100 örnek')] = 100 * (tp + fp) / len(y)
        out[(m, 'Doğru alarm başına yanlış alarm')] = fp / max(tp, 1)
        out[(m, 'AUROC')] = _hizli_auroc(y, p); out[(m, 'AUPRC')] = _hizli_auprc(y, p)
        out[(m, 'Beklenen/Gözlenen')] = p.mean() / max(y.mean(), 1e-12)
        for t in NB_ESIKLERI:
            out[(m, f'Net fayda / 100 (eşik %{int(100 * t)})')] = 100 * _net_fayda(y, p, t)
    prev = y.mean()
    for t in NB_ESIKLERI:
        out[('Herkese müdahale', f'Net fayda / 100 (eşik %{int(100 * t)})')] = 100 * (prev - (1 - prev) * t / (1 - t))
    return out


def e7b_hastane_bootstrap(y, P, esik, hosp, kume, n_boot, seed):
    nokta = _e7b_olcutler(y, P, esik)
    rng = np.random.default_rng(seed); gi = _kume_dizinleri(hosp)
    B = {k: [] for k in nokta}
    for _ in range(n_boot):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))])
        if y[ix].min() == y[ix].max():
            continue
        o = _e7b_olcutler(y[ix], {m: p[ix] for m, p in P.items()}, esik)
        for k in B:
            B[k].append(o[k])
    B = {k: np.asarray(v, float) for k, v in B.items()}
    rows = []
    for (m, olc), v in nokta.items():
        lo, hi = np.nanpercentile(B[(m, olc)], [2.5, 97.5])
        rows.append({'Küme': kume, 'Model': m, 'Ölçüt': olc, 'Değer': v, 'GA alt': lo, 'GA üst': hi})
    fark = []
    for m in P:
        if m == LR or LR not in P:
            continue
        for olc in sorted({o for (mm, o) in nokta if mm == m}):
            d = B[(m, olc)] - B[(LR, olc)]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            fark.append({'Küme': kume, 'Karşılaştırma': f'{m} − {LR}', 'Ölçüt': olc,
                         'Fark': nokta[(m, olc)] - nokta[(LR, olc)], 'GA alt': lo, 'GA üst': hi,
                         'p': float(min(1.0, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0))))})
    F = pd.DataFrame(fark)
    if len(F):
        nb = F['Ölçüt'].str.startswith('Net fayda')
        F['p Holm (net fayda, küme içinde)'] = np.nan
        F.loc[nb, 'p Holm (net fayda, küme içinde)'] = ns_holm(F.loc[nb, 'p'].values)
    return pd.DataFrame(rows), F


def e7b_hastane_dagilimi(y, P, esik, hosp, kume, min_n=20):
    rows = []
    for m, p in P.items():
        d = pd.DataFrame({'h': hosp, 'y': y, 'a': p >= esik[m]})
        g = d.groupby('h').agg(n=('y', 'size'), pos=('y', 'sum'), a=('a', 'mean'))
        g = g[g.n >= min_n]
        sens = d[d.y == 1].groupby('h').a.mean().reindex(g.index[g.pos >= 5]).dropna()
        q = lambda v: np.percentile(v, [50, 25, 75]) if len(v) else [np.nan] * 3
        al, se = q(100 * g.a.values), q(sens.values)
        rows.append({'Küme': kume, 'Model': m, f'Hastane (≥ {min_n} örnek)': len(g),
                     'Hastane alarm / 100 örnek, medyan': al[0], 'ÇAA alt': al[1], 'ÇAA üst': al[2],
                     'Hastane alarm / 100 örnek, min': float(100 * g.a.min()) if len(g) else np.nan,
                     'Hastane alarm / 100 örnek, maks': float(100 * g.a.max()) if len(g) else np.nan,
                     'Hastane (≥ 5 pozitif)': len(sens), 'Hastane duyarlılığı, medyan': se[0],
                     'Duyarlılık ÇAA alt': se[1], 'Duyarlılık ÇAA üst': se[2]})
    return pd.DataFrame(rows)


def e7b_calistir(ns, H, n_tohum=5, n_boot=2000):
    od = os.path.join(ns['_MAKALE']['cikti'], 'E7b'); os.makedirs(od, exist_ok=True)
    ozel = os.path.join(ns['_MAKALE']['ozel'], 'E7')
    ham_yol = os.path.join(ozel, 'eicu_kohort.pkl')
    if not os.path.exists(ham_yol) or not os.path.exists(os.path.join(ozel, 'tohum0.npz')):
        print('E7b: E7 önbelleği bulunamadı (önce E7 çalıştırılmalı); atlandı.'); return None
    es = e7_ornekler(pd.read_pickle(ham_yol)); ne = len(es)
    P_va, P_te = {m: [] for m in E7_MODELLER}, {m: [] for m in E7_MODELLER}
    for k in range(n_tohum):
        f = os.path.join(ozel, f'tohum{k}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f)
        for m in E7_MODELLER:
            if f'{m}||te' in z.files:
                P_va[m].append(z[f'{m}||va']); P_te[m].append(z[f'{m}||te'])
    pva = {m: np.mean(v, axis=0) for m, v in P_va.items() if v}
    pte = {m: np.mean(v, axis=0)[:ne] for m, v in P_te.items() if v}
    smi = H['samples'][['subject_id', 'lm', 'label']].copy(); smi['subject_id'] = 'M' + smi.subject_id.astype(str)
    _, va = e7_mimic_bolme(ns, smi)
    yva = smi.label.values.astype(int)[va]
    assert all(len(v) == len(va) for v in pva.values()), 'E7 doğrulama bölmesi yeniden üretilemedi'
    esik = {m: float(ns['threshold_for_sensitivity'](yva, p)) for m, p in pva.items()}
    kayit = os.path.join(ns['_MAKALE']['cikti'], 'E7', 'E7_ayarlar.json')
    if os.path.exists(kayit):
        eski = json.load(open(kayit, encoding='utf-8')).get('E7_esikler_MIMIC', {})
        for m in esik:
            if m in eski:
                assert abs(eski[m] - esik[m]) < 1e-9, f'Eşik E7 ile uyuşmuyor: {m}'
    print('E7b MIMIC eşikleri:', {m: round(t, 4) for m, t in esik.items()})
    hosp = es.hospitalid.values; ana = es.k_ana.values == 1; ir = es.hosp_inf_rate.values; y = es.label.values.astype(int)
    tanim = [(f'ANA: infusiondrug ≥ %{int(100 * E7_ANA_ESIK)} hastaneler', ana & (ir >= E7_ANA_ESIK)),
             ('Duyarlılık: tüm hastaneler', ana), ('Duyarlılık: infusiondrug ≥ %10 hastaneler', ana & (ir >= 0.10))]
    R, F, Dg, T = [], [], [], []
    for ad, sel in tanim:
        P = {m: p[sel] for m, p in pte.items()}
        r, f = e7b_hastane_bootstrap(y[sel], P, esik, hosp[sel], ad, n_boot, ns['SEED'])
        r.insert(1, 'Örnek', int(sel.sum())); r.insert(2, 'Pozitif', int(y[sel].sum())); r.insert(3, 'Hastane', len(np.unique(hosp[sel])))
        R.append(r); F.append(f); Dg.append(e7b_hastane_dagilimi(y[sel], P, esik, hosp[sel], ad))
        for m, p in P.items():
            t = tekrar_eden_alarmlar(y[sel], p >= esik[m], es.subject_id.values[sel], es.lm.values[sel])
            T.append({'Küme': ad, 'Model': m, 'MIMIC eşiği': esik[m], **t})
    _yaz(pd.concat(R, ignore_index=True).round(5), od, 'E7b_mimic_esigi_hastane_kumeli_GA.csv')
    _yaz(pd.concat(F, ignore_index=True).round(5), od, 'E7b_LR_farklari_hastane_kumeli_GA.csv')
    _yaz(pd.concat(Dg, ignore_index=True).round(3), od, 'E7b_hastane_duzeyi_alarm_dagilimi.csv')
    _yaz(pd.DataFrame(T).round(3), od, 'E7b_tekrar_eden_alarmlar.csv')
    with open(os.path.join(od, 'E7b_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump({'n_boot': n_boot, 'n_tohum': n_tohum, 'kume': 'hastane', 'esikler_MIMIC': esik,
                   'net_fayda_esikleri': list(NB_ESIKLERI)}, f, ensure_ascii=False, indent=1)
    return {'R': pd.concat(R, ignore_index=True), 'F': pd.concat(F, ignore_index=True)}


# ------------------------------------------------------------------------------
# EK: erken YBÜ taburculuğu duyarlılık analizi ve tekrar eden alarmlar (MIMIC, K7 OOF)
# ------------------------------------------------------------------------------
def _taburculuk_sorgulari(ns):
    ICU, HOSP, HZ, MAXLM = ns['ICU'], ns['HOSP'], ns['HORIZON_H'], ns['MAX_LM']
    vaso = ', '.join(str(int(v)) for v in ns['VASOPRESSOR_ITEMIDS'])
    q1 = f"""
SELECT ie.stay_id, ie.intime, ie.outtime, adm.dischtime, adm.deathtime, pat.dod
FROM `{ICU}.icustays` ie
JOIN `{HOSP}.admissions` adm ON adm.hadm_id = ie.hadm_id
JOIN `{HOSP}.patients` pat ON pat.subject_id = ie.subject_id
WHERE ie.stay_id IN UNNEST(@stay_ids)"""
    q2 = f"""
WITH idx AS (
  SELECT stay_id AS idx_stay, subject_id, intime AS idx_in FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
)
SELECT idx.idx_stay, ie2.intime AS later_in, inp.starttime AS vaso_start
FROM idx
JOIN `{ICU}.icustays` ie2
  ON ie2.subject_id = idx.subject_id AND ie2.stay_id != idx.idx_stay
 AND ie2.intime > idx.idx_in AND ie2.intime < DATETIME_ADD(idx.idx_in, INTERVAL {MAXLM + HZ} HOUR)
LEFT JOIN `{ICU}.inputevents` inp
  ON inp.stay_id = ie2.stay_id AND inp.itemid IN ({vaso})
 AND inp.starttime < DATETIME_ADD(idx.idx_in, INTERVAL {MAXLM + HZ} HOUR)"""
    return q1, q2


def taburculuk_bayraklari(ns, client, s, ozel):
    yol = os.path.join(ozel, 'taburculuk_bayraklari.pkl')
    if os.path.exists(yol):
        return pd.read_pickle(yol)
    q1, q2 = _taburculuk_sorgulari(ns)
    sid = np.unique(s.stay_id.values)
    b = ns['run_query'](client, q1, sid); r = ns['run_query'](client, q2, sid)
    for c in ['intime', 'outtime', 'dischtime', 'deathtime', 'dod']:
        b[c] = pd.to_datetime(b[c])
    for c in ['later_in', 'vaso_start']:
        r[c] = pd.to_datetime(r[c])
    d = s[['stay_id', 'lm', 'label', 'vaso_outcome', 'death_outcome']].reset_index(drop=True).copy()
    d['_sira'] = np.arange(len(d))
    d = d.merge(b, on='stay_id', how='left')
    assert d.intime.notna().all()
    d['lm_t'] = d.intime + pd.to_timedelta(d.lm, unit='h'); d['end_t'] = d.lm_t + pd.Timedelta(hours=ns['HORIZON_H'])
    d['ybu_cikis'] = d.outtime < d.end_t
    d['hastane_cikis_sag'] = d.deathtime.isna() & (d.dischtime < d.end_t)
    d['olum_ybu_icinde'] = (d.death_outcome == 1) & d.deathtime.notna() & (d.deathtime <= d.outtime)
    nd = lambda x: x.dt.normalize()
    d['taburcu_sonrasi_olum'] = (d.hastane_cikis_sag & d.dod.notna() & (nd(d.dod) >= nd(d.dischtime))
                                 & (nd(d.dod) >= nd(d.lm_t)) & (nd(d.dod) <= nd(d.end_t)))
    rr = d[['_sira', 'stay_id', 'lm_t', 'end_t']].merge(r, left_on='stay_id', right_on='idx_stay', how='inner')
    rr['vaso'] = rr.vaso_start.notna() & (rr.vaso_start >= rr.lm_t) & (rr.vaso_start < rr.end_t)
    v = rr.groupby('_sira').vaso.any()
    d['sonraki_yatista_vazo'] = d._sira.map(v).fillna(False).astype(bool)
    d['ek_olay'] = (d.label == 0) & (d.sonraki_yatista_vazo | d.taburcu_sonrasi_olum)
    d = d.sort_values('_sira').reset_index(drop=True)
    out = d[['ybu_cikis', 'hastane_cikis_sag', 'olum_ybu_icinde', 'ek_olay']].copy()
    out.to_pickle(yol)
    return out


def _fold_alarmlari(kayitlar, n):
    """[(tekrar, kat, tohum, te, p, eşik)] → {(tekrar, tohum): alarm vektörü}; ayrıca tohum/tekrar ortalaması OOF."""
    A, P = {}, {}
    for r, k, t, te, p, thr in kayitlar:
        A.setdefault((r, t), np.zeros(n, bool))[te] = p >= thr
        P.setdefault((r, t), np.full(n, np.nan))[te] = p
    return A, np.mean(list(P.values()), axis=0)


def ek_takip_calistir(ns, H, client, kol=ANA_KOL, modeller=(TSS, LR), n_boot=2000):
    od = os.path.join(ns['_MAKALE']['cikti'], 'Ek_takip'); os.makedirs(od, exist_ok=True)
    ozel = os.path.join(ns['_MAKALE']['ozel'], 'Ek_takip'); os.makedirs(ozel, exist_ok=True)
    s = H['samples']; y = s.label.values.astype(int); g = s.subject_id.values; n = len(y)
    A, P, cal = {}, {}, {}
    for m in modeller:
        kay = _e6_kat_kayitlari(ns, kol, m)
        if not kay:
            print(f'EK: {kol} / {m} kontrol noktası yok; atlandı.'); continue
        A[m], P[m] = _fold_alarmlari(kay, n)
        cal[m] = sorted({(r, t) for r, _, t, _, _, _ in kay})
    if not P:
        return None
    # (1) Tekrar eden alarmlar: her (tekrar, tohum) koşusunun kat-içi eşikleri; koşular arasında ortalama ve aralık
    T = []
    for m in P:
        koşular = [tekrar_eden_alarmlar(y, a, g, s.lm.values) for a in A[m].values()]
        df = pd.DataFrame(koşular)
        r = {'Model': m, 'Koşu (tekrar × tohum)': len(df)}
        for c in df.columns:
            r[c] = df[c].mean()
            if c not in ('Örnek', 'Hasta'):
                r[f'{c} [min]'] = df[c].min(); r[f'{c} [maks]'] = df[c].max()
        T.append(r)
    _yaz(pd.DataFrame(T).round(3), od, 'Ek_tekrar_eden_alarmlar_MIMIC.csv')
    # (2) Erken YBÜ taburculuğu duyarlılık analizi
    try:
        b = taburculuk_bayraklari(ns, client, s, ozel)
    except Exception as e:
        print('EK: taburculuk sorgusu çalışmadı:', type(e).__name__, e); b = None
    if b is not None:
        tam_izlem = (~b.ybu_cikis.values) | (s.vaso_outcome.values == 1) | b.olum_ybu_icinde.values
        analizler = [('A0 Ana analiz (tüm örnekler)', np.ones(n, bool), y),
                     ('A1 Tam YBÜ izlemi: pencere bitmeden YBÜ’den canlı çıkanlar dışlandı', tam_izlem, y),
                     ('A2 Pencere bitmeden hastaneden canlı taburcu olanlar dışlandı', ~b.hastane_cikis_sag.values, y),
                     ('A3 Mevcut kayıtlarda saptanan ek olaylar pozitif sayıldı', np.ones(n, bool),
                      np.maximum(y, b.ek_olay.values.astype(int)))]
        rows, Ks = [], []
        for ad, sel, yy in analizler:
            ys = yy[sel]
            ci, K = kumeli_bootstrap(ys, {m: p[sel] for m, p in P.items()}, g[sel],
                                     [(f'{TSS} − {LR}', {TSS: 1, LR: -1})] if TSS in P and LR in P else [],
                                     n_boot=n_boot, seed=ns['SEED'], metrik=('AUROC', 'AUPRC'))
            for _, c in ci.iterrows():
                m = c['Model']
                sens = [float((a[sel] & (ys == 1)).sum()) / max(int(ys.sum()), 1) for a in A[m].values()]
                yuk = [100 * float(a[sel].mean()) for a in A[m].values()]
                rows.append({'Analiz': ad, 'Örnek': int(sel.sum()), 'Pozitif': int(ys.sum()), 'Prevalans': ys.mean(),
                             'Model': m, 'AUROC': c['AUROC'], 'AUROC %95 GA': c['AUROC %95 GA'],
                             'AUPRC': c['AUPRC'], 'AUPRC %95 GA': c['AUPRC %95 GA'],
                             'Beklenen/Gözlenen': float(P[m][sel].mean() / max(ys.mean(), 1e-12)),
                             'Duyarlılık (kat eşikleri, koşu ort.)': np.mean(sens),
                             'Alarm / 100 örnek (kat eşikleri, koşu ort.)': np.mean(yuk)})
            if len(K):
                K.insert(0, 'Analiz', ad); Ks.append(K)
        sayim = pd.DataFrame([{'Ölçüt': 'Pencere bitmeden YBÜ’den çıkış', 'Sayı': int(b.ybu_cikis.sum())},
                              {'Ölçüt': 'Pencere bitmeden hastaneden canlı taburculuk', 'Sayı': int(b.hastane_cikis_sag.sum())},
                              {'Ölçüt': 'A1 dışlanan örnek', 'Sayı': int((~tam_izlem).sum())},
                              {'Ölçüt': 'Mevcut kayıtlarda saptanan ek olay (negatif etiketli örnekte)', 'Sayı': int(b.ek_olay.sum())}])
        sayim['Örnek'] = n
        _yaz(pd.DataFrame(rows).round(4), od, 'Ek_taburculuk_duyarlilik.csv')
        _yaz(pd.concat(Ks, ignore_index=True) if Ks else pd.DataFrame(), od, 'Ek_taburculuk_duyarlilik_farklar.csv')
        _yaz(sayim, od, 'Ek_taburculuk_sayilari.csv')
    with open(os.path.join(od, 'Ek_takip_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump({'kol': kol, 'modeller': list(P), 'n_boot': n_boot,
                   'kosular': {m: len(v) for m, v in cal.items()},
                   'alarm_esigi': 'her katın iç doğrulama kümesinde %80 duyarlılık (tez kuralı)'}, f, ensure_ascii=False, indent=1)
    return True


# ------------------------------------------------------------------------------
# EK8: eğitimsiz ek hesaplar (yalnızca toplu sonuç yazılır)
# ------------------------------------------------------------------------------
KUCUK_HUCRE = 11


def _maskele(df, sayim):
    df = df.copy()
    for k in sayim:
        v = pd.to_numeric(df[k], errors='coerce')
        kucuk = v.notna() & (v > 0) & (v < KUCUK_HUCRE)
        df[k] = [('<11' if kk else ('' if pd.isna(x) else int(x))) for x, kk in zip(v, kucuk)]
    return df


def storetime_eksik_sql(ns):
    """Kayıt zamanı eksik satır sayıları; kurallarda COALESCE(storetime, charttime/endtime) kullanılır."""
    ICU, HOSP, NOTE, MAX_LM, ids_sql = ns['ICU'], ns['HOSP'], ns['NOTE'], ns['MAX_LM'], ns['ids_sql']
    end = f"DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)"
    q = "COUNT(*) AS satir, COUNTIF({x}.storetime IS NULL) AS storetime_eksik"
    return f"""
WITH st AS (
    SELECT stay_id, subject_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
)
SELECT 'Vital bulgular (chartevents)' AS kaynak, 'charttime' AS yerine_kullanilan, {q.format(x='ce')}
FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
WHERE ce.itemid IN (220045, 220210, 220052, 220181, 220277, 223761, 223762) AND ce.valuenum IS NOT NULL
  AND ce.charttime >= st.intime AND ce.charttime < {end}
UNION ALL
SELECT 'GCS bileşenleri (chartevents)', 'charttime', {q.format(x='ce')}
FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
WHERE ce.itemid IN ({ids_sql(ns['GCS_ITEMIDS'])}) AND ce.valuenum IS NOT NULL
  AND ce.charttime >= st.intime AND ce.charttime < {end}
UNION ALL
SELECT 'İdrar çıkışı (outputevents)', 'charttime', {q.format(x='oe')}
FROM st JOIN `{ICU}.outputevents` oe ON oe.stay_id = st.stay_id
WHERE oe.itemid IN ({ids_sql(ns['URINE_ITEMIDS'])}) AND oe.value IS NOT NULL
  AND oe.charttime >= st.intime AND oe.charttime < {end}
UNION ALL
SELECT 'Laboratuvar (labevents)', 'charttime', {q.format(x='le')}
FROM st JOIN `{HOSP}.labevents` le ON le.subject_id = st.subject_id
WHERE le.itemid IN (50813, 50912, 50931, 50809, 51301, 51300, 51265, 50882, 50820, 50831, 50821)
  AND le.charttime >= st.intime AND le.charttime < {end}
UNION ALL
SELECT 'Sıvı girişi (inputevents, mL)', 'endtime', {q.format(x='inp')}
FROM st JOIN `{ICU}.inputevents` inp ON inp.stay_id = st.stay_id
WHERE inp.amount > 0 AND LOWER(inp.amountuom) = 'ml'
  AND inp.starttime >= st.intime AND inp.starttime < {end}
UNION ALL
SELECT 'Radyoloji raporu', 'charttime', {q.format(x='r')}
FROM st JOIN `{NOTE}.radiology` r ON r.subject_id = st.subject_id
WHERE r.charttime >= DATETIME_SUB(st.intime, INTERVAL {ns['NOTE_LOOKBACK_H']} HOUR) AND r.charttime < {end}
"""


def saatlik_birlestirme_sql(ns, L):
    """Landmark L'deki 24 saatlik pencerede, saatlik hücre (stay, saat, değişken) kuralı:
    hücre yalnızca içindeki EN GEÇ kayıt < L ise kullanılır. Dışlanan hücrelerde zamanında kaydedilmiş
    ham ölçüm sayısı. Yöntem değiştirilmez; yalnızca büyüklük raporlanır."""
    ICU, hr_expr, ids_sql, W = ns['ICU'], ns['hr_expr'], ns['ids_sql'], ns['WINDOW_H']
    end = f"DATETIME_ADD(st.intime, INTERVAL {L} HOUR)"
    return f"""
WITH st AS (
    SELECT stay_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
),
ham AS (
    SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr, {hr_expr('COALESCE(ce.storetime, ce.charttime)')} AS store_hr,
        ce.itemid,
        CASE
            WHEN ce.itemid = 220045 AND ce.valuenum BETWEEN 1 AND 300 THEN 'heart_rate'
            WHEN ce.itemid = 220210 AND ce.valuenum BETWEEN 1 AND 80 THEN 'resp_rate'
            WHEN ce.itemid IN (220052, 220181) AND ce.valuenum BETWEEN 10 AND 250 THEN 'mean_bp'
            WHEN ce.itemid = 220277 AND ce.valuenum BETWEEN 10 AND 100 THEN 'spo2'
            WHEN ce.itemid = 223761 AND ce.valuenum BETWEEN 77 AND 113 THEN 'temp_celsius'
            WHEN ce.itemid = 223762 AND ce.valuenum BETWEEN 25 AND 45 THEN 'temp_celsius'
            WHEN ce.itemid IN ({ids_sql(ns['GCS_ITEMIDS'])}) THEN 'gcs'
        END AS feature
    FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
    WHERE ce.itemid IN (220045, 220210, 220052, 220181, 220277, 223761, 223762, {ids_sql(ns['GCS_ITEMIDS'])})
      AND ce.valuenum IS NOT NULL AND ce.charttime >= st.intime AND ce.charttime < {end}
    UNION ALL
    SELECT st.stay_id, {hr_expr('oe.charttime')}, {hr_expr('COALESCE(oe.storetime, oe.charttime)')}, oe.itemid,
        'urine_output'
    FROM st JOIN `{ICU}.outputevents` oe ON oe.stay_id = st.stay_id
    WHERE oe.itemid IN ({ids_sql(ns['URINE_ITEMIDS'])}) AND oe.value IS NOT NULL
      AND oe.charttime >= st.intime AND oe.charttime < {end}
),
hucre AS (
    SELECT stay_id, feature, hr, MAX(store_hr) AS mx, COUNT(*) AS n_ham, COUNTIF(store_hr < {L}) AS n_zamaninda,
        COUNT(DISTINCT itemid) AS n_item
    FROM ham WHERE feature IS NOT NULL AND hr BETWEEN {L - W} AND {L - 1}
    GROUP BY stay_id, feature, hr
    HAVING feature != 'gcs' OR COUNT(DISTINCT itemid) = 3
)
SELECT feature, COUNT(*) AS hucre, COUNTIF(mx >= {L}) AS hucre_dislanan,
    COUNTIF(mx >= {L} AND n_zamaninda > 0) AS dislanan_hucrede_zamaninda_olcum_var,
    SUM(n_ham) AS ham_olcum, SUM(n_zamaninda) AS ham_zamaninda,
    SUM(IF(mx >= {L}, n_zamaninda, 0)) AS ham_zamaninda_ama_dislanan
FROM hucre GROUP BY feature
"""


def _kume_matrisi(y, bin_id, g, n_bin):
    """Küme × kutu sayıları (örnek ve pozitif)."""
    _, gi = np.unique(g, return_inverse=True); C = gi.max() + 1
    N = np.zeros((C, n_bin)); K = np.zeros((C, n_bin))
    np.add.at(N, (gi, bin_id), 1); np.add.at(K, (gi, bin_id), y)
    return N, K, C


def kalibrasyon_kumeli(y, P, gruplar, kume, n_bin=10, n_boot=1000, seed=42):
    """Kalibrasyon eğrisi: e6_kalibrasyon_egrisi ile aynı kutular (tahmin sırasına göre eşit
    büyüklükte 10 kutu); Clopper–Pearson GA'nın yanına küme bootstrap yüzdelik GA'ları (kutu üyeliği sabit)."""
    from scipy.stats import beta
    rng = np.random.default_rng(seed); rows = []
    for m, p in P.items():
        o = np.argsort(p, kind='stable'); bin_id = np.empty(len(p), int)
        for b, ix in enumerate(np.array_split(o, n_bin)):
            bin_id[ix] = b
        r0 = {}
        for gad, g in gruplar.items():
            N, K, C = _kume_matrisi(y.astype(float), bin_id, g, n_bin)
            w = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(n_boot)])
            nb, kb = w @ N, w @ K
            oran = np.where(nb > 0, kb / np.maximum(nb, 1), np.nan)
            r0[gad] = (np.nanpercentile(oran, 2.5, axis=0), np.nanpercentile(oran, 97.5, axis=0))
        for b in range(n_bin):
            ix = bin_id == b; k, n = int(y[ix].sum()), int(ix.sum())
            r = {'Küme': kume, 'Model': m, 'Kutu': b + 1, 'n': n, 'Ortalama tahmin': float(p[ix].mean()),
                 'Gözlenen oran': k / n,
                 'Clopper–Pearson alt': beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0,
                 'Clopper–Pearson üst': beta.ppf(0.975, k + 1, n - k) if k < n else 1.0}
            for gad, (lo, hi) in r0.items():
                r[f'{gad}-kümeli bootstrap alt'] = float(lo[b]); r[f'{gad}-kümeli bootstrap üst'] = float(hi[b])
            rows.append(r)
    return pd.DataFrame(rows)


def e7_meta_analiz_kumeli(y, P, hosp, hasta, kume, min_n=E7_META_MIN, n_boot=1000, seed=42):
    """e7_meta_analiz ile aynı hastaneler ve DerSimonian–Laird havuzlama; hastane içi logit-AUROC
    standart hatası Hanley–McNeil yerine HASTA-kümeli bootstrap ile. İki yöntem yan yana yazılır."""
    from scipy.stats import norm, t as tdist
    rng = np.random.default_rng(seed)
    hs = pd.Series(hosp)
    uygun = [h for h, ix in hs.groupby(hs).groups.items()
             if y[np.asarray(ix)].sum() >= min_n and (1 - y[np.asarray(ix)]).sum() >= min_n]
    yer = {h: np.where(hosp == h)[0] for h in uygun}
    gruplar = {}
    for h in uygun:
        ix = yer[h]; _, gi = np.unique(hasta[ix], return_inverse=True)
        gruplar[h] = [ix[gi == c] for c in range(gi.max() + 1)]
    rows = []
    for m, p in P.items():
        th, vh_h, vh_b, oran = [], [], [], []
        for h in uygun:
            ix = yer[h]; yy = y[ix]
            a = min(max(_hizli_auroc(yy, p[ix]), 1e-3), 1 - 1e-3)
            th.append(np.log(a / (1 - a)))
            vh_h.append((_auc_se_hanley(a, yy.sum(), len(yy) - yy.sum()) / (a * (1 - a))) ** 2)
            G = gruplar[h]; bs = []
            for _ in range(n_boot):
                sec = np.concatenate([G[c] for c in rng.integers(0, len(G), len(G))])
                yb = y[sec]
                if 0 < yb.sum() < len(yb):
                    ab = min(max(_hizli_auroc(yb, p[sec]), 1e-3), 1 - 1e-3); bs.append(np.log(ab / (1 - ab)))
            vh_b.append(np.var(bs, ddof=1)); oran.append(np.sqrt(vh_b[-1] / vh_h[-1]))
        th = np.asarray(th); k = len(th)
        for yontem, vh in (('Hanley–McNeil', np.asarray(vh_h)), ('Hasta-kümeli bootstrap', np.asarray(vh_b))):
            if k < 3:
                rows.append({'Küme': kume, 'Model': m, 'SH yöntemi': yontem, 'Hastane sayısı': k}); continue
            w = 1 / vh; mu_f = (w * th).sum() / w.sum(); Q = (w * (th - mu_f) ** 2).sum()
            tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
            ws = 1 / (vh + tau2); mu = (ws * th).sum() / ws.sum(); se = np.sqrt(1 / ws.sum())
            z = norm.ppf(0.975); tq = tdist.ppf(0.975, k - 2); inv = lambda x: 1 / (1 + np.exp(-x))
            rows.append({'Küme': kume, 'Model': m, 'SH yöntemi': yontem, 'Hastane sayısı': k,
                         'Havuzlanmış AUROC': inv(mu), 'GA alt': inv(mu - z * se), 'GA üst': inv(mu + z * se),
                         'Öngörü aralığı alt': inv(mu - tq * np.sqrt(tau2 + se ** 2)),
                         'Öngörü aralığı üst': inv(mu + tq * np.sqrt(tau2 + se ** 2)),
                         'τ² (logit)': tau2, 'I² (%)': 100 * max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0,
                         'SH oranı bootstrap/Hanley (medyan)': float(np.median(oran))})
    return pd.DataFrame(rows)


def benzersiz_hasta_sayilari(s):
    """Pozitif örneklerin kaç benzersiz hastadan geldiği (toplam ve bileşenlere göre)."""
    rows = []
    tanim = [('Birleşik sonlanım (pozitif örnek)', s.label.values == 1)]
    for c, ad in (('vaso_outcome', 'Yeni vazopressör başlangıcı'), ('death_outcome', 'Hastane içi ölüm')):
        if c in s.columns:
            tanim.append((ad, s[c].values == 1))
    for ad, sel in tanim:
        g = s.subject_id.values[sel]
        vc = pd.Series(g).value_counts()
        rows.append({'Tanım': ad, 'Pozitif örnek': int(sel.sum()), 'Benzersiz hasta': int(len(vc)),
                     '≥ 2 pozitif örneği olan hasta': int((vc >= 2).sum()),
                     '3 pozitif örneği olan hasta': int((vc >= 3).sum()),
                     'Hasta başına pozitif örnek (ort.)': float(vc.mean()) if len(vc) else np.nan})
    rows.append({'Tanım': 'Tüm kohort', 'Pozitif örnek': int((s.label == 1).sum()), 'Benzersiz hasta': int(s.subject_id.nunique())})
    return _maskele(pd.DataFrame(rows), ['Pozitif örnek', 'Benzersiz hasta', '≥ 2 pozitif örneği olan hasta',
                                         '3 pozitif örneği olan hasta'])


def _e7_tahminleri(ns, n_tohum=5):
    ozel = os.path.join(ns['_MAKALE']['ozel'], 'E7')
    ham_yol = os.path.join(ozel, 'eicu_kohort.pkl')
    if not os.path.exists(ham_yol) or not os.path.exists(os.path.join(ozel, 'tohum0.npz')):
        return None, None
    es = e7_ornekler(pd.read_pickle(ham_yol)); ne = len(es)
    P_te = {m: [] for m in E7_MODELLER}
    for k in range(n_tohum):
        f = os.path.join(ozel, f'tohum{k}.npz')
        if os.path.exists(f):
            z = np.load(f)
            for m in E7_MODELLER:
                if f'{m}||te' in z.files:
                    P_te[m].append(z[f'{m}||te'])
    return es, {m: np.mean(v, axis=0)[:ne] for m, v in P_te.items() if v}


def ek8_calistir(ns, H, client, kol=ANA_KOL, n_boot=1000):
    od = os.path.join(ns['_MAKALE']['cikti'], 'EK8'); os.makedirs(od, exist_ok=True)
    s = H['samples'].reset_index(drop=True); y = s.label.values.astype(int); g = s.subject_id.values
    print('\n=== EK8: eğitimsiz ek hesaplar ===')
    # (15) benzersiz hasta
    _yaz(benzersiz_hasta_sayilari(s), od, 'EK8_benzersiz_hasta.csv')
    # (4) storetime eksik
    try:
        d = ns['run_query'](client, storetime_eksik_sql(ns), np.unique(s.stay_id.values))
        d['storetime_eksik_%'] = 100 * d.storetime_eksik / d.satir.clip(lower=1)
        _yaz(_maskele(d, ['satir', 'storetime_eksik']), od, 'EK8_storetime_eksik.csv')
    except Exception as e:
        print('EK8 (4) sorgu çalışmadı:', type(e).__name__, e)
    # (5) saatlik birleştirme
    try:
        R = []
        for L in ns['LANDMARKS']:
            sid = np.unique(s.stay_id.values[s.lm.values == L])
            d = ns['run_query'](client, saatlik_birlestirme_sql(ns, L), sid); d.insert(0, 'Landmark', L)
            R.append(d)
        R = pd.concat(R, ignore_index=True)
        top = R.drop(columns='feature').groupby('Landmark', as_index=False).sum(); top.insert(1, 'feature', 'Tümü')
        R = pd.concat([R, top], ignore_index=True)
        R['Dışlanan hücre (%)'] = 100 * R.hucre_dislanan / R.hucre.clip(lower=1)
        R['Dışlanan hücrelerden zamanında ölçümü olan (%)'] = 100 * R.dislanan_hucrede_zamaninda_olcum_var / R.hucre_dislanan.clip(lower=1)
        R['Zamanında kaydedilmiş ölçümlerden dışlanan (%)'] = 100 * R.ham_zamaninda_ama_dislanan / R.ham_zamaninda.clip(lower=1)
        _yaz(_maskele(R, ['hucre', 'hucre_dislanan', 'dislanan_hucrede_zamaninda_olcum_var', 'ham_olcum',
                          'ham_zamaninda', 'ham_zamaninda_ama_dislanan']), od, 'EK8_saatlik_birlestirme.csv')
    except Exception as e:
        print('EK8 (5) sorgu çalışmadı:', type(e).__name__, e)
    # (9) kalibrasyon: MIMIC çapraz doğrulama ve zamansal test
    K = []
    P = {}
    for m in (TSS, LR):
        kay = _e6_kat_kayitlari(ns, kol, m)
        if kay:
            P[m] = _fold_alarmlari(kay, len(y))[1]
    if P:
        K.append(kalibrasyon_kumeli(y, P, {'Hasta': g}, 'MIMIC çapraz doğrulama (2×5, kat dışı)', n_boot=n_boot, seed=ns['SEED']))
    yol = os.path.join(ns['_MAKALE']['ozel'], f'E2_{kol}_test_tahminleri.npz')
    if os.path.exists(yol):
        z = np.load(yol, allow_pickle=True); te = z['test_indeksi']
        Pt = {k.split('||', 1)[1]: z[k] for k in z.files if k.startswith('Birincil') and '||' in k
              and k.split('||', 1)[1] in (TSS, LR)}
        if Pt:
            K.append(kalibrasyon_kumeli(y[te], Pt, {'Hasta': g[te]}, 'MIMIC zamansal test 2017–2019', n_boot=n_boot, seed=ns['SEED']))
    es, pte = _e7_tahminleri(ns)
    M = []
    if es is not None:
        hosp = es.hospitalid.values; ana = es.k_ana.values == 1; ir = es.hosp_inf_rate.values; ye = es.label.values.astype(int)
        for ad, sel in ((f'eICU ANA: infusiondrug ≥ %{int(100 * E7_ANA_ESIK)} hastaneler', ana & (ir >= E7_ANA_ESIK)),
                        ('eICU tüm hastaneler', ana)):
            Ps = {m: p[sel] for m, p in pte.items() if m in (TSS, LR)}
            K.append(kalibrasyon_kumeli(ye[sel], Ps, {'Hasta': es.subject_id.values[sel], 'Hastane': hosp[sel]}, ad,
                                        n_boot=n_boot, seed=ns['SEED']))
            # (8) hastane meta-analizi: hasta-kümeli SH
            M.append(e7_meta_analiz_kumeli(ye[sel], Ps, hosp[sel], es.subject_id.values[sel], ad, n_boot=n_boot, seed=ns['SEED']))
    else:
        print('EK8: E7 tahminleri bulunamadı; eICU kalibrasyonu ve meta-analiz atlandı.')
    if K:
        _yaz(pd.concat(K, ignore_index=True).round(5), od, 'EK8_kalibrasyon_kumeli_GA.csv')
    if M:
        _yaz(pd.concat(M, ignore_index=True).round(5), od, 'EK8_hastane_meta_analizi_kumeli_SH.csv')
    with open(os.path.join(od, 'EK8_ayarlar.json'), 'w', encoding='utf-8') as f:
        json.dump({'n_boot': n_boot, 'kol': kol, 'kucuk_hucre_maskesi': f'< {KUCUK_HUCRE}',
                   'kalibrasyon': '10 eşit büyüklükte kutu (tahmin sırası); kutu üyeliği sabit; küme bootstrap yüzdelik GA',
                   'meta_analiz': 'hastane içi logit-AUROC SH: hasta-kümeli bootstrap; havuzlama DerSimonian–Laird',
                   'saatlik_birlestirme': 'yöntem değiştirilmedi; yalnızca dışlanan zamanında ölçümlerin oranı raporlandı'},
                  f, ensure_ascii=False, indent=1)
    return True


# ==============================================================================
# 3. ADIM: ÇALIŞTIRMA
# ==============================================================================
if __name__ == '__main__' and not globals().get('_SINAMA_MODU', False):
    ns = tez_yukle(KAYNAK_KOD, TEZ_CIKTI, CIKTI)
    assert tuple(ns['VASOPRESSOR_ITEMIDS']) == TEZ_VAZOPRESSOR, \
        f"Tez listesi beklenenden farklı: {ns['VASOPRESSOR_ITEMIDS']}"
    ns['VASOPRESSOR_ITEMIDS'] = VAZOPRESSOR_LISTESI   # kohort sorgusu, etiket ve Ek takip çağrı anında okur
    import json as _json
    od_k = os.path.join(CIKTI, 'Kohort'); os.makedirs(od_k, exist_ok=True)
    with open(os.path.join(od_k, 'vazopressor_listesi.json'), 'w') as _f:
        _json.dump({'tez_listesi': TEZ_VAZOPRESSOR, 'eklenen': YENI_KODLAR,
                    'anjiyotensin_eklendi': ANJIYOTENSIN_EKLE, 'kullanilan': VAZOPRESSOR_LISTESI}, _f, indent=1)
    print('Vazopressör itemid listesi:', VAZOPRESSOR_LISTESI)
    ns['PROJECT_ID'] = GCP_PROJE_KIMLIGI      # tez ayarındaki yer tutucu değeri ezer
    print('Cihaz:', ns['DEVICE'], '| SIZINTI_DUZELTMESI =', ns['SIZINTI_DUZELTMESI'], '| ana kol:', ANA_KOL)
    client = ns['get_bq_client']()
    H = ham_veri(ns, client)
    print(H['flow'].to_string(index=False))
    H['flow'].to_csv(os.path.join(od_k, 'kohort_akisi.csv'), index=False)
    _n, _p = len(H['samples']), int(H['samples'].label.sum())
    print(f'Kohort: {_n} örnek, {_p} pozitif (makalede {BEKLENEN_KOHORT[0]} / {BEKLENEN_KOHORT[1]})')
    if abs(_n - BEKLENEN_KOHORT[0]) > 0.01 * BEKLENEN_KOHORT[0] or abs(_p - BEKLENEN_KOHORT[1]) > 0.05 * BEKLENEN_KOHORT[1]:
        if not KOHORT_SAPMASI_KABUL:
            raise RuntimeError('Kohort makaledekinden belirgin farklı (örnek ±%1 veya pozitif ±%5 dışında). Eğitim '
                               'başlatılmadı. <CIKTI>/Kohort/kohort_akisi.csv dosyasını inceleyin; fark bekleniyorsa '
                               'KOHORT_SAPMASI_KABUL = True yapın.')
        print('UYARI: kohort sapması kabul edildi (KOHORT_SAPMASI_KABUL = True).')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

    if CALISTIR_KONTROL:
        print('\n=== ÖN KONTROLLER ===')
        kontrol = sivi_dogrulama(ns, H)
        gecikme = gecikme_ozeti(ns, H, client)
        kontrol.to_csv(os.path.join(CIKTI, 'E1', 'E1_sivi_dogrulama.csv'), index=False)
        gecikme.to_csv(os.path.join(CIKTI, 'E1', 'E1_kayit_gecikmesi_ozeti.csv'), index=False)
        print(gecikme.round(2).to_string(index=False))

    if CALISTIR_E1:
        r1 = e1_calistir(ns, H, kollar=E1_KOLLARI, n_tohum=N_TOHUM_E1, n_boot=N_BOOT)
        print(r1['kontrol'].to_string(index=False))
        print(r1['karsilastirma'][['Karşılaştırma', 'ΔAUROC (%95 GA)', 'p Holm (AUROC)', 'Yorum (AUROC)',
                                   'ΔAUPRC (%95 GA)', 'p Holm (AUPRC)']].to_string(index=False))
        del r1

    if CALISTIR_E2:
        r2 = e2_calistir(ns, H, n_tohum=N_TOHUM_E2, n_boot=N_BOOT, kol=E2_KOLU)
        print(r2['ci'].to_string(index=False))
        del r2

    if CALISTIR_E3:
        r3 = e3_calistir(ns, H, kol=E3_KOLU, n_tohum=N_TOHUM_E3, n_boot=N_BOOT)
        del r3

    if CALISTIR_E4:
        r4 = e4_calistir(ns, H, kol=E4_KOLU, n_tohum=N_TOHUM_E4, n_boot=N_BOOT, cxr=E4_CXR_BERT)
        print(r4['karsilastirma'][['Karşılaştırma', 'ΔAUROC (%95 GA)', 'p Holm (AUROC)',
                                   'ΔAUPRC (%95 GA)', 'p Holm (AUPRC)']].to_string(index=False))
        print(r4['durum'].to_string(index=False))
        del r4

    if CALISTIR_E6:
        r6 = e6_calistir(ns, H, kol=E6_KOLU, n_boot=N_BOOT)
        del r6

    if CALISTIR_E7:
        r7 = e7_calistir(ns, H, client, kol=E7_KOLU, n_tohum=N_TOHUM_E7, n_boot=N_BOOT)
        print(r7['ci'][['Küme', 'Örnek', 'Pozitif', 'Hastane', 'Model', 'AUROC', 'AUROC %95 GA', 'AUPRC',
                        'AUPRC %95 GA']].to_string(index=False))
        print(r7['meta'].iloc[:, :8].round(3).to_string(index=False))
        del r7

    if CALISTIR_E7B:
        rb = e7b_calistir(ns, H, n_tohum=N_TOHUM_E7, n_boot=N_BOOT)
        if rb is not None:
            print(rb['F'][rb['F']['Ölçüt'].str.startswith('Net fayda')].round(3).to_string(index=False))
        del rb

    if CALISTIR_E8:
        r8 = e8_calistir(ns, H, n_tohum=N_TOHUM_IJMI, n_boot=N_BOOT)
        print(r8['ozet'][['Karşılaştırma', 'ΔAUPRC ort.', 'ΔAUPRC SS', 'ΔAUPRC (%95 GA)', 'ΔAUROC (%95 GA)']].to_string(index=False))
        del r8

    if CALISTIR_EK:
        ek_takip_calistir(ns, H, client, n_boot=N_BOOT)

    if CALISTIR_EK8:
        ek8_calistir(ns, H, client, n_boot=N_BOOT_EK8)

    # Paylaşılacak paket: yalnızca toplu tablolar (hasta düzeyi klasör ASLA dahil edilmez)
    import zipfile
    zip_yol = os.path.join(MAKALE, 'makale_toplu_sonuclar.zip')
    with zipfile.ZipFile(zip_yol, 'w', zipfile.ZIP_DEFLATED) as z:
        for alt in sorted(os.listdir(CIKTI)):
            d = os.path.join(CIKTI, alt)
            if alt == 'hasta_duzeyi_PAYLASMAYIN' or not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith(('.csv', '.json', '.png')):
                    z.write(os.path.join(d, f), arcname=f'{alt}/{f}')
    print('\nToplu sonuç paketi:', zip_yol)
