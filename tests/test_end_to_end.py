"""Sentetik MIMIC-IV ve eICU benzeri tablolarla uçtan uca sınama (gerçek veri, BigQuery ve GPU gerekmez).
Kullanım: python tests/test_end_to_end.py [çıktı klasörü]
BigQuery sorguları sqlglot ile DuckDB'ye çevrilir; metin gömmeleri sahtedir; eğitim 3 epoch ile sınırlıdır.
Üretilen sayılar bilimsel sonuç DEĞİLDİR. Gerekli ek paketler: duckdb, sqlglot."""
import hashlib, os, sys, tempfile
import duckdb, numpy as np, pandas as pd, sqlglot

BURASI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BURASI)
BETIK = os.environ.get('BETIK', os.path.join(BURASI, '..', 'scripts', 'main_analysis.py'))
KAYNAK = os.environ.get('KAYNAK_KOD', os.path.join(BURASI, '..', 'kaynak_kod'))
CIKTI = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
metin = open(BETIK, encoding='utf-8').read()     # yalnızca tanımlar yüklenir; ayar ve çalıştırma bölümleri atlanır
G = {'__name__': 'sinama'}
exec(compile(metin[metin.index('# ORTAK KOD (makale_ortak.py)'):metin.index('# 3. ADIM: ÇALIŞTIRMA')], BETIK, 'exec'), G)

KOK = tempfile.mkdtemp()
ns = G['tez_yukle'](KAYNAK, KOK + '/tez_out', CIKTI)
ns['MAX_EPOCHS'] = 3; ns['PATIENCE'] = 2
rng = np.random.default_rng(0)
N = 700
base = pd.Timestamp('2150-01-01 00:00:37')
st = pd.DataFrame({'stay_id': np.arange(N) + 30000000, 'subject_id': np.arange(N) + 10000000,
                   'hadm_id': np.arange(N) + 20000000})
st['intime'] = [base + pd.Timedelta(days=int(d), seconds=int(s)) for d, s in zip(rng.integers(0, 3000, N), rng.integers(0, 86400, N))]
st['outtime'] = st.intime + pd.to_timedelta(rng.integers(30, 200, N), unit='h')
risk = rng.random(N)                      # gizli risk: sonuç ve sızıntı sinyali buna bağlı
# --- sentetik kohort (cohort_sql yerine) ---
rows = []
ayg = rng.choice(['2008 - 2010', '2011 - 2013', '2014 - 2016', '2017 - 2019'], N, p=[.4, .23, .19, .18])
for i in range(N):
    for L in [24, 36, 48]:
        pos = int(rng.random() < 0.05 + 0.35 * risk[i] ** 3)
        rows.append(dict(subject_id=st.subject_id[i], hadm_id=st.hadm_id[i], stay_id=st.stay_id[i], lm=L, stay_rank=1,
                         age=int(rng.integers(20, 90)), is_male=int(rng.random() < .5), anchor_year_group=ayg[i],
                         emergency_adm=1, los_h=float((st.outtime[i] - st.intime[i]).total_seconds() / 3600),
                         death_before=0, death_outcome=int(pos and rng.random() < .3), hx_copd=int(rng.random() < .4),
                         hx_hf=int(rng.random() < .5), aki_lm=1, dx_copd=0, dx_hf=0, dx_aki=0, vaso_before=0,
                         vaso_outcome=pos, vent_before=int(rng.random() < .3), vent_outcome=0,
                         code_status_lm='full code', cmo_lm=0, limited_care_lm=int(rng.random() < .05)))
cohort = pd.DataFrame(rows)
POS = cohort.groupby('stay_id').vaso_outcome.max()
# --- olay tabloları ---
def t(i, h):  # intime + h saat (float)
    return st.intime[i] + pd.Timedelta(seconds=float(h) * 3600)
ce, oe, inp, le, rad = [], [], [], [], []
for i in range(N):
    for h in range(0, 48):
        for item, mu in [(220045, 80 + 30 * risk[i]), (220210, 18), (220052, 75 - 10 * risk[i]), (220277, 96)]:
            if rng.random() < .9:
                c = t(i, h + rng.random())
                ce.append((st.stay_id[i], item, c, c + pd.Timedelta(minutes=float(rng.exponential(40))), mu + rng.normal(0, 5), None))
        if rng.random() < .3:
            c = t(i, h + rng.random())
            for it, v in [(220739, 4), (223900, 5), (223901, 6)]:
                ce.append((st.stay_id[i], it, c, c + pd.Timedelta(minutes=10), v, None))
        if rng.random() < .6:
            c = t(i, h + rng.random()); oe.append((st.stay_id[i], 226559, c, c + pd.Timedelta(minutes=float(rng.exponential(60))), 60 + rng.normal(0, 20)))
    # sıvılar: bazıları landmark üzerinden süren infüzyonlar; yüksek riskte daha büyük
    for _ in range(rng.integers(3, 12)):
        s0 = rng.uniform(0, 47.9); dur = rng.choice([0, rng.uniform(0.2, 20)])
        e0 = s0 + dur; stt = t(i, s0)
        inp.append((st.stay_id[i], 225158, stt, t(i, e0), t(i, e0 + rng.exponential(1)), float(rng.uniform(50, 400) * (1 + 3 * risk[i])), 'mL'))
    for h in range(-6, 48, 6):
        for item in [50813, 50912, 50931, 51301, 51265, 50882, 50820, 50821]:
            if rng.random() < .5:
                c = t(i, h + rng.random()); le.append((st.subject_id[i], item, c, c + pd.Timedelta(minutes=float(rng.exponential(90))), float(rng.uniform(1, 9))))
    for k in range(rng.integers(0, 5)):
        c = t(i, rng.uniform(-10, 47)); lag = rng.exponential(5)
        word = 'effusion edema' if POS[st.stay_id[i]] else 'clear lungs'
        rad.append((st.subject_id[i], f'N{i}_{k}', c, c + pd.Timedelta(hours=float(lag)), f'chest xray {word} shock {k}'))
con = duckdb.connect()
con.register('icu_icustays', st)
for name, data, cols in [('icu_chartevents', ce, ['stay_id', 'itemid', 'charttime', 'storetime', 'valuenum', 'value']),
                         ('icu_outputevents', oe, ['stay_id', 'itemid', 'charttime', 'storetime', 'value']),
                         ('icu_inputevents', inp, ['stay_id', 'itemid', 'starttime', 'endtime', 'storetime', 'amount', 'amountuom']),
                         ('hosp_labevents', le, ['subject_id', 'itemid', 'charttime', 'storetime', 'valuenum']),
                         ('note_radiology', rad, ['subject_id', 'note_id', 'charttime', 'storetime', 'text'])]:
    df = pd.DataFrame(data, columns=cols); con.register(name, df)
print('olay sayıları:', len(ce), len(oe), len(inp), len(le), len(rad))

from synthetic_eicu import eicu_tablolari
for _ad, _df in eicu_tablolari().items():
    con.register('eicu_' + _ad, _df)
def run_query(client, sql, stay_ids=None):
    sql = sql.replace('`physionet-data.eicu_crd.', '`eicu_')
    s = sql.replace(f"`{ns['ICU']}.", '`icu_').replace(f"`{ns['HOSP']}.", '`hosp_').replace(f"`{ns['NOTE']}.", '`note_')
    if stay_ids is not None:
        s = s.replace('FROM UNNEST(@stay_ids)', 'FROM UNNEST([' + ', '.join(str(int(x)) for x in stay_ids) + '])')
        s = s.replace('UNNEST(@stay_ids)', '(' + ', '.join(str(int(x)) for x in stay_ids) + ')')
    d = sqlglot.transpile(s, read='bigquery', write='duckdb')[0]
    return con.execute(d).df()
ns['run_query'] = run_query
ns['get_bq_client'] = lambda: None
ns['load_cohort'] = lambda client, duzeltilmis=None: cohort.copy()
def fake_embed(texts):
    return np.stack([np.frombuffer(hashlib.sha256(x.encode()).digest() * 24, dtype=np.uint8)[:768].astype(np.float32) / 255 for x in texts])
ns['embed_texts'] = fake_embed
H = G['ham_veri'](ns)
print(H['samples'].shape, H['samples'].label.mean())
print(G['sivi_dogrulama'](ns, H).T)
print(G['gecikme_ozeti'](ns, H).round(1).to_string())

# --- hastane çıkışı tabloları (Ek takip) ---
adm = st[['hadm_id']].copy(); adm['dischtime'] = st.outtime + pd.to_timedelta(rng.integers(-30, 72, N), unit='h')
adm['deathtime'] = [o if r > .9 else pd.NaT for o, r in zip(st.outtime, risk)]
con.register('hosp_admissions', adm)
pat = st[['subject_id']].copy(); pat['dod'] = [d.normalize() if r > .85 else pd.NaT for d, r in zip(adm.dischtime, risk)]
con.register('hosp_patients', pat)

G['_gomme_modelle'] = lambda ns_, ad, metinler: (fake_embed(metinler), 'sahte (sınama)')
G['e1_calistir'](ns, H, n_tohum=1, n_boot=50)
G['e2_calistir'](ns, H, n_tohum=2, n_boot=50, kol=G['ANA_KOL'])
G['e3_calistir'](ns, H, n_tohum=2, n_boot=50)
G['e4_calistir'](ns, H, n_tohum=2, n_boot=50)
G['e6_calistir'](ns, H, n_boot=50)
G['e7_calistir'](ns, H, None, n_tohum=2, n_boot=50)
G['e7b_calistir'](ns, H, n_tohum=2, n_boot=50)
G['e8_calistir'](ns, H, n_tohum=2, n_boot=50, n_boot_tohum=50)
G['ek_takip_calistir'](ns, H, None, n_boot=50)
G['ek8_calistir'](ns, H, None, n_boot=50)
bekl = {'E1', 'E2_K7_kati_tam', 'E3', 'E4', 'E6', 'E7', 'E7b', 'E8', 'Ek_takip', 'EK8'}
var = {d for d in os.listdir(CIKTI) if any(f.endswith('.csv') for f in os.listdir(os.path.join(CIKTI, d)))}
assert bekl <= var, f'eksik çıktı: {bekl - var}'
print('GEÇTİ: tüm deneyler uçtan uca çalıştı ->', CIKTI)
