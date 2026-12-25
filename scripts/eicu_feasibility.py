# ==============================================================================
# MAKALE E7 — eICU-CRD v2.0 FİZİBİLİTE (kısmi dış doğrulama ön adımı) — TEK HÜCRELİK COLAB SÜRÜMÜ
# ------------------------------------------------------------------------------
# Kullanım: Colab'da yeni bir not defteri açın (GPU GEREKMEZ), bu dosyanın tamamını TEK bir hücreye
# yapıştırıp çalıştırın. Tez kodu ve MIMIC verisi KULLANILMAZ; model eğitilmez veya uygulanmaz.
# Yalnızca eICU'da tezdeki kohort ve sonuç tanımlarının karşılıkları sayılır ve 16 değişkenin
# kapsamı ölçülür. Hasta düzeyi tablo diske yazılmaz; hastane kimlikleri dışarı verilmez.
#
# Sorgu ücreti GCP_PROJE_KIMLIGI projesine (faturalandırma hesabına) yazılır. Çalıştırmadan önce
# taranacak veri miktarı yazdırılır (eICU'nun tamamı birkaç on GB'dır; BigQuery'de aylık ilk 1 TB ücretsizdir).
#
# Çıktılar:
#   <MAKALE>/ciktilar_yayin/E7_fizibilite/*.csv   -> toplu tablolar
#   <MAKALE>/E7_fizibilite_sonuclari.zip     -> toplu tablolar
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. ADIM: AYARLAR
# ------------------------------------------------------------------------------
import os, sys
GCP_PROJE_KIMLIGI = ''   # ← tezde kullandığınız Google Cloud proje kimliği (boşsa otomatik aranır)
MAKALE = '/content/drive/MyDrive/makale_calismalari'
CIKTI  = os.path.join(MAKALE, 'ciktilar_yayin')
COLAB  = True

# ------------------------------------------------------------------------------
# 2. ADIM: ORTAM
# ------------------------------------------------------------------------------
if COLAB:
    import subprocess
    from google.colab import drive
    drive.mount('/content/drive')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'google-cloud-bigquery', 'db-dtypes'], check=True)
os.makedirs(CIKTI, exist_ok=True)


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
# 3. ADIM: ÇALIŞTIRMA
# ==============================================================================
def bq_istemci():
    from google.cloud import bigquery
    if COLAB:
        from google.colab import auth
        auth.authenticate_user()
    return bigquery.Client(project=GCP_PROJE_KIMLIGI)


def run_query(client, sql, stay_ids=None):
    from google.cloud import bigquery
    params = [bigquery.ArrayQueryParameter('stay_ids', 'INT64', [int(x) for x in stay_ids])] if stay_ids is not None else []
    kuru = client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params, dry_run=True, use_query_cache=False))
    print(f'  taranacak veri: {kuru.total_bytes_processed / 1e9:.1f} GB')
    return client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).to_dataframe()


def erisim_sina(client):
    try:
        n = client.query(f'SELECT COUNT(*) AS n FROM `{EICU}.patient`').to_dataframe().n.iloc[0]
    except Exception as e:
        raise RuntimeError(
            "eICU tablolarına erişilemedi. Kontrol edin: (1) PhysioNet'te eICU-CRD erişiminiz onaylı ve PhysioNet "
            "hesabınıza bağlı Google e-postasıyla Colab'a giriş yaptınız; (2) BigQuery konsolunda '+ADD DATA → Star a "
            "project by name → physionet-data' yapıldı; (3) GCP_PROJE_KIMLIGI projesi etkin bir faturalandırma "
            f"hesabına bağlı.\nAyrıntı: {e}")
    print(f'eICU erişimi tamam: patient tablosunda {n:,} ICU yatışı.')


if __name__ == '__main__' and not globals().get('_SINAMA_MODU', False):
    import zipfile
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    client = bq_istemci()
    erisim_sina(client)
    e7_fizibilite(client, run_query, CIKTI)
    zp = os.path.join(MAKALE, 'E7_fizibilite_sonuclari.zip')
    od = os.path.join(CIKTI, 'E7_fizibilite')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(od)):
            if f.endswith('.csv'):
                z.write(os.path.join(od, f), arcname=os.path.join('E7_fizibilite', f))
    print('\nToplu sonuç paketi:', zp)
    if COLAB:
        from google.colab import files
        try:
            files.download(zp)
        except Exception:
            pass
