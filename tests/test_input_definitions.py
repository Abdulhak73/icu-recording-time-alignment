"""Girdi tanımı kurallarının (K3, K7, K7s), kontrol noktalarının ve EK8 yardımcılarının sentetik sınaması
(gerçek veri yok). Kullanım: python tests/test_input_definitions.py"""
import contextlib, io, os, shutil, sys, tempfile
import numpy as np, pandas as pd

BURASI = os.path.dirname(os.path.abspath(__file__))
HUCRE = os.path.join(BURASI, '..', 'scripts', 'main_analysis.py'); KK = os.path.join(BURASI, '..', 'kaynak_kod')
metin = open(HUCRE, encoding='utf-8').read()
a = metin.index('# ORTAK KOD (makale_ortak.py)')
b = metin.index('# 3. ADIM: ÇALIŞTIRMA')
G = {'__name__': 'sinama'}
exec(compile(metin[a:b], 'tanimlar', 'exec'), G)

# Tezden yalnızca build_dynamic ve _grid (05) — sabitler 00_ayarlar.py ile aynı
T = {'np': np, 'pd': pd, 'DYN_COLS': ['heart_rate', 'resp_rate', 'mean_bp', 'spo2', 'temp_celsius', 'lactate',
     'creatinine', 'glucose', 'wbc', 'platelet', 'bicarbonate', 'urine_output', 'ph', 'pao2', 'gcs', 'fluid_balance'],
     'LANDMARKS': [24, 36, 48], 'WINDOW_H': 24, 'MAX_LM': 48}
kod05 = open(os.path.join(KK, '05_zaman_serisi_ozellikler.py'), encoding='utf-8').read()
kod05 = kod05[:kod05.index('class DynPreprocessor')]
exec(kod05, T)
hr_expr = lambda t: f"CAST(FLOOR(DATETIME_DIFF({t}, st.intime, MINUTE) / 60) AS INT64)"
tmp = tempfile.mkdtemp()
ns = dict(T); ns.update({'build_dynamic': T['build_dynamic'], 'EMB_CACHE': 'note_embeddings_cache.npz', 'SEED': 42,
                         'N_REPEATS': 2, 'N_FOLDS': 5, 'INNER_VAL_FOLDS': 5, 'hr_expr': hr_expr,
                         'ids_sql': lambda v: ', '.join(str(x) for x in v), 'ICU': 'p.icu', 'HOSP': 'p.hosp',
                         'NOTE': 'p.note', 'NOTE_LOOKBACK_H': 12, 'GCS_ITEMIDS': (220739, 223900, 223901),
                         'URINE_ITEMIDS': (226559, 226560), '_MAKALE': {'ozel': tmp + '/ozel', 'cikti': tmp + '/cikti'},
                         'point_metrics': lambda y, p, t: {}})
os.makedirs(ns['_MAKALE']['ozel']); os.makedirs(ns['_MAKALE']['cikti'])
SONUC = []


def ayni(a, b):
    return a.shape == b.shape and np.array_equal(np.nan_to_num(a, nan=-9e9), np.nan_to_num(b, nan=-9e9))


def sina(ad, kosul):
    SONUC.append((ad, bool(kosul))); print(('GEÇTİ  ' if kosul else 'KALDI  ') + ad)


# ------------------------------------------------------------------------------
# Sentetik H: 40 yatış × 3 landmark; idrarın bir kısmı landmark'tan sonra kaydediliyor
# ------------------------------------------------------------------------------
rng = np.random.default_rng(1)
N = 40; sids = np.arange(N) + 1000
samples = pd.DataFrame([{'stay_id': s, 'subject_id': s + 5000, 'lm': L, 'label': int(rng.random() < .2)}
                        for s in sids for L in (24, 36, 48)])
ts, cs, sivi = [], [], []
for s in sids:
    for h in range(48):
        for f in ('heart_rate', 'mean_bp', 'urine_output', 'gcs'):
            if rng.random() < .8:
                v = float(rng.normal(80, 10)) if f != 'urine_output' else float(rng.uniform(10, 120))
                gecik = int(rng.choice([0, 0, 0, 1, 2, 3]))
                ts.append((s, h, f, v, h if f in ('heart_rate', 'mean_bp', 'urine_output', 'gcs') else h))
                cs.append((s, h, f, v, h + gecik))
    for _ in range(6):
        st0 = rng.uniform(0, 47); dur = rng.uniform(0, 10); end = st0 + dur
        sivi.append((s, int(np.floor(st0)), st0 * 3600, end * 3600, (end + rng.exponential(1)) * 3600, dur * 3600,
                     float(rng.uniform(50, 500))))
ts = pd.DataFrame(ts, columns=['stay_id', 'hr', 'feature', 'val', 'avail_hr'])
cs = pd.DataFrame(cs, columns=['stay_id', 'hr', 'feature', 'val', 'avail_hr'])
sivi = pd.DataFrame(sivi, columns=['stay_id', 'start_hr', 'start_s', 'end_s', 'store_s', 'dur_s', 'amount'])
# Tezdeki fluid_balance (orantılı, idrar ölçüm saatiyle) Python yeniden hesaplamasıyla aynıdır (sivi_dogrulama)
uo0 = ts[ts.feature == 'urine_output'][['stay_id', 'hr', 'val']]
fb_tez = G['sivi_dengesi_satirlari'](ns, G['sivi_parcalari'](ns, sivi, 'orantili'), uo0)
ts = pd.concat([ts, fb_tez], ignore_index=True)
H = {'samples': samples, 'ts': ts, 'chart_st': cs, 'sivi': sivi}

# ------------------------------------------------------------------------------
# T1. Geç kaydedilen idrar katı sıvı dengesine girmiyor (elle hesapla karşılaştırma)
# ------------------------------------------------------------------------------
fb = ns['DYN_COLS'].index('fluid_balance')
k7 = G['dinamik_kol'](ns, H, 'K7_kati_tam'); k5 = G['dinamik_kol'](ns, H, 'K5_vital_storetime')
par = G['sivi_parcalari'](ns, sivi, 'orantili')
hata = []
for i, r in samples.iterrows():
    L = r.lm
    gin = par[(par.stay_id == r.stay_id) & (par.erisim_s < L * 3600) & (par.hr < L)].part.sum()
    u_kayitli = cs[(cs.stay_id == r.stay_id) & (cs.feature == 'urine_output') & (cs.hr < L) & (cs.avail_hr < L)].val.sum()
    hata.append(abs(k7[0][i, -1, fb] - (gin - u_kayitli)))
sina('T1a K7 son saat sıvı dengesi = giriş(kayıtlı) − idrar(kayıtlı)', max(hata) < 1e-6)
sina('T1b sentetik veride K7 ile K5 sıvı dengesi farklı (sınama anlamlı)', max(abs(k7[0][:, -1, fb] - k5[0][:, -1, fb])) > 1)
v3 = G['dinamik_kol'](ns, H, 'K3_kati')
h3 = []
for i, r in samples.iterrows():
    L = r.lm
    gin = par[(par.stay_id == r.stay_id) & (par.erisim_s < L * 3600) & (par.hr < L)].part.sum()
    u_kayitli = cs[(cs.stay_id == r.stay_id) & (cs.feature == 'urine_output') & (cs.hr < L) & (cs.avail_hr < L)].val.sum()
    h3.append(abs(v3[0][i, -1, fb] - (gin - u_kayitli)))
sina('T1c K3 aynı katı sıvı kuralı', max(h3) < 1e-6)
# T1d. K7 = K5 + katı sıvı dengesi: diğer kanallar aynı
diger = [j for j in range(len(ns['DYN_COLS'])) if j != fb]
sina('T1d K7 ile K5 yalnızca sıvı dengesinde ayrılıyor',
     ayni(k7[0][:, :, diger], k5[0][:, :, diger]) and ayni(k7[1][:, :, diger], k5[1][:, :, diger]))

# T2. K7s: sıvı dengesi K7 ile aynı (yalnızca dışlama), diğer kanallar kaydırılmış
v7s = G['dinamik_kol_ijmi'](ns, H, 'K7s_kayit_saati')
sina('T2a K7s sıvı dengesi = K7 sıvı dengesi (kaydırma sıvıya uygulanmaz)', ayni(v7s[0][:, :, fb], k7[0][:, :, fb]))
hrc = ns['DYN_COLS'].index('heart_rate')
sina('T2b K7s nabız kanalı K7 ile farklı (kaydırma uygulanıyor)', not ayni(v7s[0][:, :, hrc], k7[0][:, :, hrc]))

# T4. Katı kolda idrar kayıt zamanı verilmezse hata
try:
    G['sivi_dengesi_satirlari'](ns, par, uo0, L=24); hata = False
except ValueError:
    hata = True
sina('T4 L verilip uo_kayit verilmezse hata (sızıntı sessizce dönemez)', hata)

# ------------------------------------------------------------------------------
# T6. cd_calistir: tamamlanmış eğitim atlanır ve ekrana yazılır; eksik olan eğitilir
# ------------------------------------------------------------------------------
D = {'samples': samples}
cagri = []


def egitici(ns_, D_, modeller, tr, va, te, seed):
    cagri.append(tuple(modeller)); return {m: (None, np.full(len(te), .1), .5) for m in modeller}


with contextlib.redirect_stdout(io.StringIO()):
    G['cd_calistir'](ns, D, ['A'], 1, 'S_test', egitici=egitici)
n1 = len(cagri)
with contextlib.redirect_stdout(io.StringIO()) as c2:
    G['cd_calistir'](ns, D, ['A'], 1, 'S_test', egitici=egitici)
sina('T6a ikinci çalıştırmada eğitim yok', len(cagri) == n1 == 10)
sina('T6b atlanan eğitim ekrana yazıldı', 'kontrol noktasından okundu, atlandı' in c2.getvalue())
with contextlib.redirect_stdout(io.StringIO()):
    G['cd_calistir'](ns, D, ['A', 'B'], 1, 'S_test', egitici=egitici)
sina('T6c yalnızca eksik model eğitildi', all(c == ('B',) for c in cagri[n1:]) and len(cagri) == 20)

# ------------------------------------------------------------------------------
# T7. EK8 yardımcıları
# ------------------------------------------------------------------------------
y = rng.integers(0, 2, 3000); p = np.clip(y * .3 + rng.random(3000) * .7, 0, 1); g = np.repeat(np.arange(1000), 3)
K = G['kalibrasyon_kumeli'](y, {'m': p}, {'Hasta': g}, 'k', n_boot=300)
sina('T7a kalibrasyon: 10 kutu, gözlenen oran bootstrap GA içinde',
     len(K) == 10 and ((K['Hasta-kümeli bootstrap alt'] <= K['Gözlenen oran'] + 1e-9) &
                       (K['Gözlenen oran'] <= K['Hasta-kümeli bootstrap üst'] + 1e-9)).all())
K0 = G['e6_kalibrasyon_egrisi'](y, {'m': p}, 'k')
sina('T7b kalibrasyon: kutular ve Clopper–Pearson E6 ile aynı',
     np.allclose(K0['Gözlenen oran'], K['Gözlenen oran']) and np.allclose(K0['Gözlenen GA alt'], K['Clopper–Pearson alt']))
hosp = np.repeat(np.arange(30), 100); hasta = np.repeat(np.arange(1000), 3)
M = G['e7_meta_analiz_kumeli'](y, {'m': p}, hosp, hasta, 'k', min_n=10, n_boot=200)
M0 = G['e7_meta_analiz'](y, {'m': p}, hosp, 'k', min_n=10)
sina('T7c meta-analiz: Hanley satırı e7_meta_analiz ile aynı',
     np.isclose(M[M['SH yöntemi'].str.startswith('Hanley')]['Havuzlanmış AUROC'].iloc[0], M0['Havuzlanmış AUROC'].iloc[0]))
sina('T7d meta-analiz: kümeli SH satırı üretildi', M['SH yöntemi'].str.startswith('Hasta').any())
s15 = pd.DataFrame({'subject_id': [1, 1, 2, 3, 3, 3] + list(range(10, 30)), 'label': [1, 1, 1, 1, 1, 1] + [0] * 20,
                    'vaso_outcome': [1, 0, 1, 1, 1, 0] + [0] * 20, 'death_outcome': [0, 1, 0, 0, 0, 1] + [0] * 20})
B = G['benzersiz_hasta_sayilari'](s15)
sina('T7e benzersiz hasta: 6 pozitif örnek → 3 hasta (küçük hücre maskesi <11)', (B.iloc[0]['Pozitif örnek'] == '<11') and B.iloc[0]['Benzersiz hasta'] == '<11')
s15b = pd.DataFrame({'subject_id': np.repeat(np.arange(20), 3), 'label': 1})
B2 = G['benzersiz_hasta_sayilari'](s15b)
sina('T7f benzersiz hasta: 60 pozitif örnek, 20 hasta, 20 hastada ≥2', B2.iloc[0]['Pozitif örnek'] == 60 and
     B2.iloc[0]['Benzersiz hasta'] == 20 and B2.iloc[0]['≥ 2 pozitif örneği olan hasta'] == 20)
try:
    import sqlglot
    for ad, q in (('storetime_eksik', G['storetime_eksik_sql'](ns)), ('saatlik_birlestirme', G['saatlik_birlestirme_sql'](ns, 36))):
        sqlglot.parse_one(q.replace('@stay_ids', '[1]'), read='bigquery')
    sina('T7g EK8 SQL sorguları BigQuery sözdizimiyle ayrıştırılıyor', True)
except ImportError:
    print('sqlglot yok; SQL sınaması atlandı')

shutil.rmtree(tmp)
print(f'\n{sum(k for _, k in SONUC)}/{len(SONUC)} sınama geçti')
sys.exit(0 if all(k for _, k in SONUC) else 1)
