# ==============================================================================
# 02_veri_cekme_bigquery.py — MIMIC-IV verisinin BigQuery SQL sorguları ile çekilmesi
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.1 (veri seti ve kohort), 3.1.1 (dahil etme/dışlama), 3.1.2 (sonuç tanımı),
#                     3.2.1 (zaman serisi), 3.2.3 (radyoloji raporları)
# Ürettiği çıktılar : — (veriyi belleğe yükler; diske hasta düzeyi veri yazmaz)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Gerekli erişim: PhysioNet MIMIC-IV v2.2 ve MIMIC-IV-Note kimlik doğrulamalı erişimi
# ve bu erişimin BigQuery (physionet-data) üzerinde etkinleştirilmiş olması.
# ==============================================================================

# ------------------------------------------------------------------------------
# 2. BIGQUERY
# ------------------------------------------------------------------------------
def get_bq_client():
    from google.cloud import bigquery
    # [DÜZENLEME] Colab dışında da çalışsın diye kimlik doğrulama koşullu yapıldı.
    # Colab dışında önce terminalde: gcloud auth application-default login
    try:
        from google.colab import auth
    except ImportError:
        auth = None
    if auth is not None:
        auth.authenticate_user()
    return bigquery.Client(project=PROJECT_ID)


def run_query(client, sql, stay_ids=None):
    from google.cloud import bigquery
    params = []
    if stay_ids is not None:
        params.append(bigquery.ArrayQueryParameter('stay_ids', 'INT64', [int(s) for s in stay_ids]))
    return client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).to_dataframe()


# Bölüm 3.1, 3.1.1, 3.1.2: kohort, sızıntısız tanı ölçütü (önceki yatış tanıları),
# landmark öncesi KDIGO ABH (güncel ve referans kreatinin storetime ile), vazopressör/ölüm sonucu, kod durumu.
def cohort_sql(duzeltilmis=None):
    copd = ("((d.icd_version = 10 AND STARTS_WITH(d.icd_code, 'J44')) OR (d.icd_version = 9 AND "
            "(STARTS_WITH(d.icd_code, '491') OR STARTS_WITH(d.icd_code, '492') OR STARTS_WITH(d.icd_code, '496'))))")
    hf = "((d.icd_version = 10 AND STARTS_WITH(d.icd_code, 'I50')) OR (d.icd_version = 9 AND STARTS_WITH(d.icd_code, '428')))"
    aki = "((d.icd_version = 10 AND STARTS_WITH(d.icd_code, 'N17')) OR (d.icd_version = 9 AND STARTS_WITH(d.icd_code, '584')))"
    # [DÜZELTME] ABH (KDIGO) referans kreatinin değerleri.
    # Eski sürüm: 48 sa / 7 gün en düşük referans değerleri pencere fonksiyonuyla TÜM ölçümlerden
    # hesaplanıyor, yalnızca güncel ölçümün landmark öncesi erişilebilirliği denetleniyordu.
    # Yeni sürüm: her landmark için güncel ölçüm VE referans ölçümlerin tümü landmark öncesinde
    # sisteme düşmüş olmalıdır (avail_time = COALESCE(storetime, charttime) < lm_time).
    if duzeltilmis is None:
        duzeltilmis = SIZINTI_DUZELTMESI
    if duzeltilmis:
        aki_cte = """aki_pairs AS (
    SELECT bl.stay_id, bl.lm, cur.charttime, cur.valuenum AS cur_val,
        MIN(IF(ref.charttime >= DATETIME_SUB(cur.charttime, INTERVAL 48 HOUR), ref.valuenum, NULL)) AS min48,
        MIN(ref.valuenum) AS min7d
    FROM bl
    JOIN creat cur ON cur.stay_id = bl.stay_id
    JOIN creat ref ON ref.stay_id = bl.stay_id
    WHERE cur.charttime >= DATETIME_SUB(bl.intime, INTERVAL 48 HOUR)
      AND cur.avail_time < bl.lm_time
      AND ref.avail_time < bl.lm_time
      AND ref.charttime < cur.charttime
      AND ref.charttime >= DATETIME_SUB(cur.charttime, INTERVAL 7 DAY)
    GROUP BY bl.stay_id, bl.lm, cur.charttime, cur.valuenum
),
aki AS (
    SELECT stay_id, lm,
        MAX(IF(cur_val - min48 >= 0.3 OR cur_val / NULLIF(min7d, 0) >= 1.5, 1, 0)) AS aki_lm
    FROM aki_pairs GROUP BY stay_id, lm
),"""
    else:   # eski (sızıntılı) tanım; yalnızca R6 karşılaştırması için tutuldu
        aki_cte = """creat_w AS (
    SELECT c.*,
        MIN(c.valuenum) OVER w48 AS min48, MIN(c.valuenum) OVER w7d AS min7d
    FROM creat c
    WINDOW
      w48 AS (PARTITION BY c.stay_id ORDER BY UNIX_SECONDS(TIMESTAMP(c.charttime))
              RANGE BETWEEN 172800 PRECEDING AND 1 PRECEDING),
      w7d AS (PARTITION BY c.stay_id ORDER BY UNIX_SECONDS(TIMESTAMP(c.charttime))
              RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING)
),
aki AS (
    SELECT bl.stay_id, bl.lm,
        MAX(IF(c.valuenum - c.min48 >= 0.3 OR c.valuenum / NULLIF(c.min7d, 0) >= 1.5, 1, 0)) AS aki_lm
    FROM bl JOIN creat_w c ON c.stay_id = bl.stay_id
    WHERE c.charttime >= DATETIME_SUB(bl.intime, INTERVAL 48 HOUR) AND c.avail_time < bl.lm_time
    GROUP BY bl.stay_id, bl.lm
),"""
    return f"""
WITH lms AS (SELECT lm FROM UNNEST([{ids_sql(LANDMARKS)}]) AS lm),
base AS (
    SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime, ie.outtime,
        ROW_NUMBER() OVER (PARTITION BY ie.subject_id ORDER BY ie.intime) AS stay_rank,
        pat.anchor_age + DATETIME_DIFF(ie.intime, DATETIME(pat.anchor_year, 1, 1, 0, 0, 0), YEAR) AS age,
        IF(pat.gender = 'M', 1, 0) AS is_male, pat.anchor_year_group,
        adm.admittime, adm.deathtime,
        IF(adm.admission_type IN ('EW EMER.', 'DIRECT EMER.', 'URGENT', 'EU OBSERVATION'), 1, 0) AS emergency_adm,
        DATETIME_DIFF(ie.outtime, ie.intime, MINUTE) / 60.0 AS los_h
    FROM `{ICU}.icustays` ie
    JOIN `{HOSP}.patients` pat ON ie.subject_id = pat.subject_id
    JOIN `{HOSP}.admissions` adm ON ie.hadm_id = adm.hadm_id
),
bl AS (
    SELECT b.*, l.lm,
        DATETIME_ADD(b.intime, INTERVAL l.lm HOUR) AS lm_time,
        DATETIME_ADD(b.intime, INTERVAL l.lm + {HORIZON_H} HOUR) AS hz_end
    FROM base b CROSS JOIN lms l
),
prior_dx AS (
    SELECT b.stay_id, MAX(IF({copd}, 1, 0)) AS hx_copd, MAX(IF({hf}, 1, 0)) AS hx_hf
    FROM base b
    JOIN `{HOSP}.admissions` pa ON pa.subject_id = b.subject_id AND pa.dischtime <= b.admittime
    JOIN `{HOSP}.diagnoses_icd` d ON d.hadm_id = pa.hadm_id
    GROUP BY b.stay_id
),
disch_dx AS (
    SELECT b.stay_id, MAX(IF({copd}, 1, 0)) AS dx_copd, MAX(IF({hf}, 1, 0)) AS dx_hf, MAX(IF({aki}, 1, 0)) AS dx_aki
    FROM base b JOIN `{HOSP}.diagnoses_icd` d ON d.hadm_id = b.hadm_id
    GROUP BY b.stay_id
),
creat AS (
    SELECT b.stay_id, le.charttime, COALESCE(le.storetime, le.charttime) AS avail_time, le.valuenum
    FROM base b
    JOIN `{HOSP}.labevents` le ON le.subject_id = b.subject_id
    WHERE le.itemid = 50912 AND le.valuenum BETWEEN 0.1 AND 25
      AND le.charttime >= DATETIME_SUB(b.intime, INTERVAL 7 DAY)
      AND le.charttime < DATETIME_ADD(b.intime, INTERVAL {MAX_LM} HOUR)
),
{aki_cte}
vaso AS (
    SELECT bl.stay_id, bl.lm,
        MAX(IF(inp.starttime < bl.lm_time AND inp.endtime > bl.intime, 1, 0)) AS vaso_before,
        MAX(IF(inp.starttime >= bl.lm_time AND inp.starttime < bl.hz_end, 1, 0)) AS vaso_outcome
    FROM bl JOIN `{ICU}.inputevents` inp ON inp.stay_id = bl.stay_id
    WHERE inp.itemid IN ({ids_sql(VASOPRESSOR_ITEMIDS)})
    GROUP BY bl.stay_id, bl.lm
),
vent AS (
    SELECT bl.stay_id, bl.lm,
        MAX(IF(pe.starttime < bl.lm_time AND pe.endtime > bl.intime, 1, 0)) AS vent_before,
        MAX(IF(pe.starttime >= bl.lm_time AND pe.starttime < bl.hz_end, 1, 0)) AS vent_outcome
    FROM bl JOIN `{ICU}.procedureevents` pe ON pe.stay_id = bl.stay_id
    WHERE pe.itemid = {INVASIVE_VENT_ITEMID}
    GROUP BY bl.stay_id, bl.lm
),
-- Landmark öncesi EN SON kod durumu (DNR/DNI/CMO duyarlılık analizi için)
codes AS (
    SELECT bl.stay_id, bl.lm,
        LOWER(ARRAY_AGG(ce.value ORDER BY ce.charttime DESC LIMIT 1)[OFFSET(0)]) AS last_code
    FROM bl JOIN `{ICU}.chartevents` ce ON ce.stay_id = bl.stay_id
    WHERE ce.itemid = {CODE_STATUS_ITEMID} AND ce.value IS NOT NULL AND ce.charttime < bl.lm_time
    GROUP BY bl.stay_id, bl.lm
)
SELECT
    bl.subject_id, bl.hadm_id, bl.stay_id, bl.lm, bl.stay_rank, bl.age, bl.is_male, bl.anchor_year_group,
    bl.emergency_adm, bl.los_h,
    IF(bl.deathtime IS NOT NULL AND bl.deathtime < bl.lm_time, 1, 0) AS death_before,
    IF(bl.deathtime >= bl.lm_time AND bl.deathtime < bl.hz_end, 1, 0) AS death_outcome,
    COALESCE(p.hx_copd, 0) AS hx_copd, COALESCE(p.hx_hf, 0) AS hx_hf, COALESCE(a.aki_lm, 0) AS aki_lm,
    COALESCE(dd.dx_copd, 0) AS dx_copd, COALESCE(dd.dx_hf, 0) AS dx_hf, COALESCE(dd.dx_aki, 0) AS dx_aki,
    COALESCE(v.vaso_before, 0) AS vaso_before, COALESCE(v.vaso_outcome, 0) AS vaso_outcome,
    COALESCE(m.vent_before, 0) AS vent_before, COALESCE(m.vent_outcome, 0) AS vent_outcome,
    cs.last_code AS code_status_lm,
    IF(COALESCE(cs.last_code, '') LIKE '%comfort%', 1, 0) AS cmo_lm,
    IF(REGEXP_CONTAINS(COALESCE(cs.last_code, ''), r'dnr|dni|comfort|not indicate'), 1, 0) AS limited_care_lm
FROM bl
LEFT JOIN prior_dx p ON p.stay_id = bl.stay_id
LEFT JOIN disch_dx dd ON dd.stay_id = bl.stay_id
LEFT JOIN aki a ON a.stay_id = bl.stay_id AND a.lm = bl.lm
LEFT JOIN vaso v ON v.stay_id = bl.stay_id AND v.lm = bl.lm
LEFT JOIN vent m ON m.stay_id = bl.stay_id AND m.lm = bl.lm
LEFT JOIN codes cs ON cs.stay_id = bl.stay_id AND cs.lm = bl.lm
"""


# Bölüm 3.2.1, Tablo 3.1: saatlik vital ve laboratuvar değişkenleri.
# Laboratuvarlarda erişilebilirlik zamanı = COALESCE(storetime, charttime) (avail_hr).
def timeseries_sql(duzeltilmis=None):
    end = f"DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)"
    # [DÜZELTME] İnfüzyon (sıvı girişi) miktarları.
    # Eski sürüm: bir inputevents kaydının TÜM miktarı başlangıç saatine yazılıyordu; landmark
    # öncesinde başlayıp sonrasında süren infüzyonlarda landmark sonrası verilecek sıvı da girdiye
    # giriyordu (ileri bilgi sızıntısı).
    # Yeni sürüm: miktar, [starttime, endtime) aralığına süreyle orantılı olarak saatlere dağıtılır;
    # her saate yalnızca o saatte fiilen verilen kısım yazılır (avail_hr = hr). build_dynamic
    # hr < L koşuluyla landmark sonrası kısmı zaten dışarıda bırakır. Süresi sıfır olan (bolus)
    # kayıtların tamamı başlangıç saatine yazılır.
    if duzeltilmis is None:
        duzeltilmis = SIZINTI_DUZELTMESI
    if duzeltilmis:
        fluid_cte = f"""fluid_rows AS (
    SELECT st.stay_id, st.intime, inp.starttime, inp.endtime, inp.amount,
        DATETIME_DIFF(inp.endtime, inp.starttime, SECOND) AS dur_s,
        {hr_expr('inp.starttime')} AS start_hr,
        CAST(FLOOR((DATETIME_DIFF(inp.endtime, st.intime, SECOND) - 1) / 3600) AS INT64) AS end_hr
    FROM st JOIN `{ICU}.inputevents` inp ON inp.stay_id = st.stay_id
    WHERE inp.amount IS NOT NULL AND inp.amount > 0 AND LOWER(inp.amountuom) = 'ml'
      AND inp.starttime >= st.intime AND inp.starttime < {end}
),
fluid_hours AS (
    SELECT f.stay_id, h AS hr,
        IF(f.dur_s <= 0, f.amount,
           f.amount * GREATEST(0, DATETIME_DIFF(
               LEAST(f.endtime, DATETIME_ADD(f.intime, INTERVAL h + 1 HOUR)),
               GREATEST(f.starttime, DATETIME_ADD(f.intime, INTERVAL h HOUR)), SECOND)) / f.dur_s) AS part
    FROM fluid_rows f,
    UNNEST(GENERATE_ARRAY(f.start_hr, LEAST({MAX_LM - 1}, GREATEST(f.start_hr, f.end_hr)))) AS h
),
fluid_in AS (
    SELECT stay_id, hr, SUM(part) AS in_val FROM fluid_hours GROUP BY stay_id, hr
),"""
    else:   # eski (sızıntılı) tanım; yalnızca R6 karşılaştırması için tutuldu
        fluid_cte = f"""fluid_in AS (
    SELECT st.stay_id, {hr_expr('inp.starttime')} AS hr, SUM(inp.amount) AS in_val
    FROM st JOIN `{ICU}.inputevents` inp ON inp.stay_id = st.stay_id
    WHERE inp.amount IS NOT NULL AND inp.amount > 0 AND LOWER(inp.amountuom) = 'ml'
      AND inp.starttime >= st.intime AND inp.starttime < {end}
    GROUP BY st.stay_id, hr
),"""
    return f"""
WITH st AS (
    SELECT stay_id, subject_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
),
vit_raw AS (
    SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr,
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
    SELECT stay_id, hr, feature, AVG(val) AS val, hr AS avail_hr
    FROM vit_raw WHERE feature IS NOT NULL GROUP BY stay_id, hr, feature
),
gcs_comp AS (
    SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr, ce.itemid, AVG(ce.valuenum) AS v
    FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
    WHERE ce.itemid IN ({ids_sql(GCS_ITEMIDS)})
      AND ce.valuenum IS NOT NULL AND ce.charttime >= st.intime AND ce.charttime < {end}
    GROUP BY st.stay_id, hr, ce.itemid
),
gcs AS (
    SELECT stay_id, hr, 'gcs' AS feature, SUM(v) AS val, hr AS avail_hr
    FROM gcs_comp GROUP BY stay_id, hr
    HAVING COUNT(DISTINCT itemid) = 3
),
uo_raw AS (
    SELECT st.stay_id, {hr_expr('oe.charttime')} AS hr, IF(oe.itemid = 227488, -oe.value, oe.value) AS val
    FROM st JOIN `{ICU}.outputevents` oe ON oe.stay_id = st.stay_id
    WHERE oe.itemid IN ({ids_sql(URINE_ITEMIDS)}) AND oe.value IS NOT NULL
      AND oe.charttime >= st.intime AND oe.charttime < {end}
),
uo AS (
    SELECT stay_id, hr, 'urine_output' AS feature, SUM(val) AS val, hr AS avail_hr
    FROM uo_raw GROUP BY stay_id, hr
),
{fluid_cte}
fluid_bal AS (
    SELECT COALESCE(i.stay_id, u.stay_id) AS stay_id, COALESCE(i.hr, u.hr) AS hr,
           'fluid_balance' AS feature,
           (COALESCE(i.in_val, 0) - COALESCE(u.val, 0)) AS val,
           COALESCE(i.hr, u.hr) AS avail_hr
    FROM fluid_in i
    FULL OUTER JOIN uo u ON u.stay_id = i.stay_id AND u.hr = i.hr
),
lab AS (
    SELECT st.stay_id, GREATEST(0, {hr_expr('le.charttime')}) AS hr,
        CASE
            WHEN le.itemid = 50813 AND le.valuenum BETWEEN 0.1 AND 30 THEN 'lactate'
            WHEN le.itemid = 50912 AND le.valuenum BETWEEN 0.1 AND 25 THEN 'creatinine'
            WHEN le.itemid IN (50931, 50809) AND le.valuenum BETWEEN 10 AND 2000 THEN 'glucose'
            WHEN le.itemid IN (51301, 51300) AND le.valuenum BETWEEN 0 AND 500 THEN 'wbc'
            WHEN le.itemid = 51265 AND le.valuenum BETWEEN 1 AND 2000 THEN 'platelet'
            WHEN le.itemid = 50882 AND le.valuenum BETWEEN 2 AND 60 THEN 'bicarbonate'
            WHEN le.itemid IN (50820, 50831) AND le.valuenum BETWEEN 6.5 AND 8.0 THEN 'ph'
            WHEN le.itemid = 50821 AND le.valuenum BETWEEN 15 AND 800 THEN 'pao2'
        END AS feature,
        le.valuenum AS val,
        GREATEST(0, {hr_expr('COALESCE(le.storetime, le.charttime)')}) AS avail_hr
    FROM st JOIN `{HOSP}.labevents` le ON le.subject_id = st.subject_id
    WHERE le.itemid IN (50813, 50912, 50931, 50809, 51301, 51300, 51265, 50882, 50820, 50831, 50821)
      AND le.valuenum IS NOT NULL
      AND le.charttime >= DATETIME_SUB(st.intime, INTERVAL {LAB_LOOKBACK_H} HOUR)
      AND le.charttime < {end}
)
SELECT stay_id, hr, feature, val, avail_hr FROM vit WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM gcs WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM uo WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM fluid_bal WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM lab WHERE feature IS NOT NULL AND hr BETWEEN 0 AND {MAX_LM - 1}
"""


# Bölüm 3.2.3: yalnızca radyoloji raporları (taburcu özetleri sızıntı nedeniyle dışlandı)
def notes_sql():
    # MIMIC-IV-Note yalnızca radyoloji raporları ve taburcu özetleri içerir; taburcu özeti
    # landmark anında erişilebilir olmadığından yalnızca radyoloji raporları kullanılır.
    return f"""
WITH st AS (
    SELECT stay_id, subject_id, hadm_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
)
SELECT st.stay_id, r.note_id,
    {hr_expr('r.charttime')} AS chart_hr,
    {hr_expr('COALESCE(r.storetime, r.charttime)')} AS avail_hr,
    r.text
FROM st JOIN `{NOTE}.radiology` r ON r.subject_id = st.subject_id
WHERE r.charttime >= DATETIME_SUB(st.intime, INTERVAL {NOTE_LOOKBACK_H} HOUR)
  AND COALESCE(r.storetime, r.charttime) < DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)
"""


def load_cohort(client, duzeltilmis=None):
    return run_query(client, cohort_sql(duzeltilmis))


def load_timeseries(client, stay_ids, duzeltilmis=None):
    return run_query(client, timeseries_sql(duzeltilmis), stay_ids)


def load_notes(client, stay_ids):
    return run_query(client, notes_sql(), stay_ids)
