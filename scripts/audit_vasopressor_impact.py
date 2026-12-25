# ==============================================================================
# VAZOPRESSÖR KOD ETKİSİ — kendi başına çalışan Colab hücresi (yalnızca toplu sayım)
# ------------------------------------------------------------------------------
# Soru: Tezin sabit listesinde OLMAYAN ama aynı ilaçları kodlayan itemid'ler
#   229630 Phenylephrine (50/250), 229632 Phenylephrine (200/250), 229617 Epinephrine.
#   (+ ayrı satırda 229764 Angiotensin II; makalede listeye eklenmedi)
# tez listesiyle kurulan kohortta kaç örneği etkiliyor?
#   (a) landmark ÖNCESİNDE başlamış → düzeltilmiş tanımla kohorttan DIŞLANIRDI
#   (b) negatif etiketli ve pencere [L, L+24 sa) içinde başlamış → POZİTİFE dönerdi
# Kohort, tez listesiyle (YENI_KODLAR = ()) yapılmış bir main_analysis çalıştırmasının önbelleğinden okunur:
#   <CIKTI>/hasta_duzeyi_PAYLASMAYIN/ham_samples.pkl (beklenen 14327 / 759)
# İnotroplar (dobutamin, milrinon, izoproterenol) EKLENMEZ: tez tanımını değiştirir.
# Çıktı: ciktilar_tez_listesi/vazopressor_etki/*.csv ve vazopressor_etki.zip — 11'den küçük sayımlar "<11".
# ==============================================================================
import os, sys, json, zipfile, subprocess
import numpy as np, pandas as pd

# --- AYARLAR ---
GCP_PROJE_KIMLIGI = ''   # boş bırakılırsa hesabınızdaki projeden otomatik bulunur
MAKALE = '/content/drive/MyDrive/makale_calismalari'
CIKTI = os.path.join(MAKALE, 'ciktilar_tez_listesi')
HZ = 24
TEZ = [221906, 221289, 221662, 222315, 221749]
AYNI_ILAC_YENI_KOD = [229630, 229632, 229617]        # fenilefrin ×2, epinefrin
ANJIYOTENSIN = [229764]                              # yeni ilaç: ayrı raporlanır
KUCUK = 11
TABLOLAR = {
    'v2.2': ('physionet-data.mimiciv_2_2_hosp', 'physionet-data.mimiciv_2_2_icu'),
    'v3.1': ('physionet-data.mimiciv_3_1_hosp', 'physionet-data.mimiciv_3_1_icu'),
}

# --- Ortam ---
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


def ozel_bul(alt):
    yol = os.path.join(CIKTI, 'hasta_duzeyi_PAYLASMAYIN', *alt)
    if os.path.exists(yol):
        return yol
    return None


def kohort_oku(yol):
    s = pd.read_pickle(yol)
    if 'label' not in s.columns:
        s['label'] = ((s.vaso_outcome == 1) | (s.death_outcome == 1)).astype(int)
    # Ham önbellek uygunluk filtresinden önceyse, tezdeki filtreler uygulanır (sütun varsa).
    m = pd.Series(True, index=s.index)
    for k, kosul in [('age', lambda x: x >= 18), ('los_h', None), ('death_before', lambda x: x == 0),
                     ('vaso_before', lambda x: x == 0)]:
        if k == 'los_h' and 'los_h' in s.columns:
            m &= s.los_h >= s.lm
        elif k in s.columns and kosul is not None:
            m &= kosul(s[k])
    return s[m].reset_index(drop=True)


def say(x):
    x = int(x)
    return '<11' if 0 < x < KUCUK else x


def etki(s, surum):
    hosp, icu = TABLOLAR[surum]
    sid = [int(v) for v in np.unique(s.stay_id.values)]
    kodlar = TEZ + AYNI_ILAC_YENI_KOD + ANJIYOTENSIN
    sql = f"""
    SELECT ie.stay_id, p.anchor_year_group AS donem, inp.itemid,
           DATETIME_DIFF(inp.starttime, ie.intime, MINUTE) / 60.0 AS saat
    FROM `{icu}.icustays` ie
    JOIN `{hosp}.patients` p USING (subject_id)
    JOIN `{icu}.inputevents` inp ON inp.stay_id = ie.stay_id
    WHERE ie.stay_id IN UNNEST(@sid) AND inp.itemid IN ({','.join(map(str, kodlar))})"""
    cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter('sid', 'INT64', sid)])
    v = client.query(sql, job_config=cfg).to_dataframe()
    don = client.query(f"""SELECT ie.stay_id, p.anchor_year_group AS donem FROM `{icu}.icustays` ie
        JOIN `{hosp}.patients` p USING (subject_id) WHERE ie.stay_id IN UNNEST(@sid)""", job_config=cfg).to_dataframe()

    d = s[['stay_id', 'lm', 'label']].merge(don, on='stay_id', how='left')
    d['_i'] = np.arange(len(d))
    x = d.merge(v[['stay_id', 'itemid', 'saat']], on='stay_id', how='inner')
    once = x.saat < x.lm
    pen = (x.saat >= x.lm) & (x.saat < x.lm + HZ)

    def bayrak(kod, maske):
        idx = x.loc[maske & x.itemid.isin(kod), '_i'].unique()
        b = np.zeros(len(d), bool); b[idx] = True
        return b

    # Kontrol: tez listesiyle landmark öncesi başlangıç olmamalı (kohort zaten dışlamış olmalı)
    d['kontrol_tez_once'] = bayrak(TEZ, once)
    for ad, kod in [('yeni_kod', AYNI_ILAC_YENI_KOD), ('anjiyotensin', ANJIYOTENSIN)]:
        d[f'{ad}_once'] = bayrak(kod, once)
        d[f'{ad}_pencere_neg'] = bayrak(kod, pen) & (d.label == 0) & ~d[f'{ad}_once']
    d['ikisi_once'] = d.yeni_kod_once | d.anjiyotensin_once
    d['ikisi_pencere_neg'] = (bayrak(AYNI_ILAC_YENI_KOD + ANJIYOTENSIN, pen) & (d.label == 0) & ~d.ikisi_once)

    satirlar = []
    gruplar = [('Tümü', d)] + [(f'L={int(L)}', d[d.lm == L]) for L in sorted(d.lm.unique())] \
        + [(f'Dönem {g}', d[d.donem == g]) for g in sorted(d.donem.dropna().unique())]
    for ad, g in gruplar:
        n, pos = len(g), int(g.label.sum())
        r = {'Sürüm': surum, 'Alt küme': ad, 'Örnek': say(n), 'Pozitif': say(pos),
             'Kontrol: tez kodu landmark öncesi (0 olmalı)': say(g.kontrol_tez_once.sum())}
        for k, et in [('yeni_kod', 'Fenilefrin/epinefrin yeni kod'), ('anjiyotensin', 'Anjiyotensin II'),
                      ('ikisi', 'İkisi birlikte')]:
            a, b = int(g[f'{k}_once'].sum()), int(g[f'{k}_pencere_neg'].sum())
            kalan_n = n - a
            kalan_pos = pos - int((g[f'{k}_once'] & (g.label == 1)).sum()) + b
            r[f'{et}: L öncesi → dışlanır'] = say(a)
            r[f'{et}: negatif → pozitif'] = say(b)
            r[f'{et}: düzeltilmiş örnek'] = say(kalan_n)
            r[f'{et}: düzeltilmiş pozitif'] = say(kalan_pos)
            r[f'{et}: düzeltilmiş prevalans %'] = round(100 * kalan_pos / kalan_n, 2) if kalan_n >= KUCUK and kalan_pos >= KUCUK else '<11'
        r['Mevcut prevalans %'] = round(100 * pos / n, 2) if pos >= KUCUK else '<11'
        satirlar.append(r)
    del v, x, d
    return pd.DataFrame(satirlar)


od = os.path.join(CIKTI, 'vazopressor_etki'); os.makedirs(od, exist_ok=True)
sonuc = []
for surum, alt, beklenen in [('v2.2', ['ham_samples.pkl'], '14327 / 759')]:
    yol = ozel_bul(alt)
    if yol is None:
        print(f'{surum}: önbellek bulunamadı ({"/".join(alt)}); atlandı.')
        continue
    s = kohort_oku(yol)
    print(f'\n{surum}: {len(s)} örnek, {int(s.label.sum())} pozitif (beklenen {beklenen})')
    t = etki(s, surum)
    sonuc.append(t)
    del s
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(t.T.to_string())

if sonuc:
    tum = pd.concat(sonuc, ignore_index=True)
    tum.to_csv(os.path.join(od, 'vazopressor_kod_etkisi.csv'), index=False)
    with open(os.path.join(od, 'ayarlar.json'), 'w') as f:
        json.dump({'tez': TEZ, 'ayni_ilac_yeni_kod': AYNI_ILAC_YENI_KOD, 'anjiyotensin': ANJIYOTENSIN,
                   'ufuk_saat': HZ, 'kucuk_hucre': KUCUK, 'tablolar': TABLOLAR}, f, indent=1)
    zp = os.path.join(CIKTI, 'vazopressor_etki.zip')
    with zipfile.ZipFile(zp, 'w') as z:
        for fn in os.listdir(od):
            z.write(os.path.join(od, fn), arcname=os.path.join('vazopressor_etki', fn))
    print('\nKaydedildi:', zp, '(yalnızca toplu sayımlar; hasta düzeyi tablo kaydedilmedi)')
