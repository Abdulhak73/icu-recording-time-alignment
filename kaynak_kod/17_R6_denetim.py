# ==============================================================================
# 17_R6_denetim.py — R6 denetimi: hasta çakışması, zamansal sızıntı (infüzyon, ABH referans kreatinin),
#                     kat içi eşik protokolü, bağımsız etiket kontrolü, ortam kaydı
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.4.1 (hasta-gruplu bölme), 3.1.1–3.2.1 (zamansal sızıntı denetimi),
#                     3.4.2 / 4.6 (kat içi eşik protokolü), Bölüm 4.11 (kısıtlılıklar)
# [DÜZELTME] R6.2 (infüzyon), R6.3 (ABH referans kreatinin) ve R6.4 (eşik protokolü)
# eklendi. Düzeltilmiş main() çalıştırıldıktan SONRA çalıştırılmalıdır (kat_ici_esikler.npz gerekir).
# Ürettiği çıktılar : OUT_DIR/R6/: R6_1_hasta_cakismasi.csv, R6_2_infuzyon_sizintisi.csv, R6_3_abh_referans_kohort.csv,
#                     R6_3_abh_capraz_tablo.csv, R6_4_esik_protokolu.csv, R6_4_esik_eski_yeni.csv,
#                     R6_7_taburcu_duyarlilik.csv, R6_7_taburcu_sayilari.csv,
#                     R6_8_anchor_year_group.csv, R6_11_tekil_pozitif.csv, R6_13_ortam.json, R6_13_pip_freeze.txt, R6_ozet.csv
# Kaynak            : tez-guncel/R6/R6_ek_denetim_hucresi.py (tamamı)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Bu dosya fonksiyon değil betik olarak yazılmıştır; calistir.py yalnızca R6_CALISTIR = True ise
# yükler ve o anda çalışır. Model eğitmez; kohort sorgusu ve kayıtlı OOF dosyalarını kullanır.
# ==============================================================================

# =============================================================================
# R6 EK DENETİM HÜCRESİ  (model EĞİTMEZ; yalnızca kohort sorgusu + kayıtlı OOF)
# -----------------------------------------------------------------------------
# Kullanım (Colab): ana kod hücresini, en alttaki bayrakların TÜMÜ False olacak
# şekilde bir kez çalıştırarak fonksiyonları tanımlayın; sonra bu hücreyi
# çalıştırın. Gerekli dosyalar OUT_DIR içinde olmalıdır:
#   oof_ornekler.csv, oof_tahminleri.npz  (ana analiz çıktıları)
# Çıktılar: OUT_DIR/R6/ klasörüne yalnızca TOPLU (agregat) tablolar yazılır.
# Hasta düzeyinde hiçbir satır dışarı yazılmaz (MIMIC DUA).
# =============================================================================
# [TEKRAR] os, json, numpy, pandas ve sklearn içe aktarmaları 00_ayarlar.py'de de var; hücre bağımsız
# çalışabilsin diye bırakılmış, zararsız.
import os, sys, json, platform, subprocess, importlib
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

# [TAŞINDI → 00_ayarlar.py] R6_DIR = os.path.join(OUT_DIR, 'R6')
os.makedirs(R6_DIR, exist_ok=True)
R6_MODELLER = ['GRU TS+Statik+Not(sıralı)', 'GRU TS+Statik', 'LSTM TS+Statik+Not(sıralı)',
               'Lojistik Regresyon', 'GRU Yalnız Not(sıralı)']
ozet = []
def kaydet(df, ad):
    df.to_csv(os.path.join(R6_DIR, ad), index=False)
    print(f'\n--- {ad} ---\n' + df.to_string(index=False))

# ---------- Kohortu yeniden kur (ana analizle aynı fonksiyonlar) ----------
client = get_bq_client()
if not SIZINTI_DUZELTMESI:
    print('[R6] UYARI: SIZINTI_DUZELTMESI=False. Denetim düzeltilmiş tanımlarla çalıştırılmalıdır.')
raw_yeni = load_cohort(client, duzeltilmis=True)
samples, _, _ = apply_exclusions(raw_yeni.copy())
y = samples.label.values.astype(int); groups = samples.subject_id.values; n = len(y)

# Kayıtlı OOF örnek sırası ile birebir aynı mı?
S = pd.read_csv(R3_SAMPLES)
ayni_sira = (len(S) == n and (S.stay_id.values == samples.stay_id.values).all()
             and (S.lm.values == samples.lm.values).all() and (S.label.values == y).all())
print('Kayıtlı OOF ile örnek sırası/etiket aynı mı:', ayni_sira)
ozet.append({'Kontrol': 'Örnek sırası ve etiketler kayıtlı OOF ile aynı', 'Sonuç': str(ayni_sira)})

# VERİ SIZINTISI KONTROLÜ: eğitim / doğrulama / test kümeleri arasında ortak hasta olmamalı (beklenen: 0).
# ---------- R6.1 Hasta çakışması (ana döngüdeki bölmelerin aynısı) ----------
rows = []
r6_kat = {rep: np.full(n, -1, dtype=np.int64) for rep in range(N_REPEATS)}
for rep in range(N_REPEATS):
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + rep)
    for fold, (dev, te) in enumerate(outer.split(np.zeros(n), y, groups)):
        inner = StratifiedGroupKFold(n_splits=INNER_VAL_FOLDS, shuffle=True,
                                     random_state=SEED + 100 * rep + fold)
        tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], groups[dev]))
        tr, va = dev[tr_rel], dev[va_rel]
        r6_kat[rep][te] = fold
        g = lambda ix: set(groups[ix])
        rows.append({'Tekrar': rep + 1, 'Kat': fold + 1, 'n_eğitim': len(tr), 'n_doğrulama': len(va),
                     'n_test': len(te), 'test_pozitif': int(y[te].sum()),
                     'eğitim∩test hasta': len(g(tr) & g(te)), 'eğitim∩doğrulama hasta': len(g(tr) & g(va)),
                     'doğrulama∩test hasta': len(g(va) & g(te))})
r61 = pd.DataFrame(rows); kaydet(r61, 'R6_1_hasta_cakismasi.csv')
cak = int(r61[['eğitim∩test hasta', 'eğitim∩doğrulama hasta', 'doğrulama∩test hasta']].values.sum())
ozet.append({'Kontrol': 'R6.1 toplam çakışan hasta (tüm kat/tekrar)', 'Sonuç': cak})

# ---------- R6.2 İnfüzyon miktarları: landmark sonrasına taşan sıvı ----------
# Eski yöntem, landmark öncesinde başlayıp sonrasında süren infüzyonun TÜM miktarını başlangıç
# saatine yazıyordu. Burada her örnek için eski yöntemin girdiye kattığı landmark SONRASI miktar
# (sızan mL) hesaplanır. Düzeltilmiş yöntemde (orantılı dağıtım) bu miktar sıfırdır.
sql_inf = f"""
WITH st AS (SELECT stay_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)),
lmx AS (SELECT st.stay_id, st.intime, lm, DATETIME_ADD(st.intime, INTERVAL lm HOUR) AS lm_time
        FROM st CROSS JOIN UNNEST([{ids_sql(LANDMARKS)}]) AS lm)
SELECT l.stay_id, l.lm,
    COUNTIF(inp.starttime < l.lm_time AND inp.endtime > l.lm_time) AS n_suren,
    SUM(IF(inp.starttime < l.lm_time AND inp.endtime > l.lm_time,
           inp.amount * DATETIME_DIFF(inp.endtime, l.lm_time, SECOND)
           / GREATEST(DATETIME_DIFF(inp.endtime, inp.starttime, SECOND), 1), 0)) AS sizan_ml,
    SUM(IF(inp.starttime < l.lm_time, inp.amount, 0)) AS eski_giris_ml
FROM lmx l JOIN `{ICU}.inputevents` inp ON inp.stay_id = l.stay_id
WHERE inp.amount IS NOT NULL AND inp.amount > 0 AND LOWER(inp.amountuom) = 'ml'
  AND inp.starttime >= l.intime
GROUP BY l.stay_id, l.lm
"""
inf = run_query(client, sql_inf, np.unique(samples.stay_id.values))
inf = samples[['stay_id', 'lm', 'label']].merge(inf, on=['stay_id', 'lm'], how='left').fillna(
    {'n_suren': 0, 'sizan_ml': 0.0, 'eski_giris_ml': 0.0})
inf['etkilenen'] = (inf.sizan_ml > 0).astype(int)
inf['sizan_pay'] = np.where(inf.eski_giris_ml > 0, inf.sizan_ml / inf.eski_giris_ml.where(inf.eski_giris_ml > 0), 0.0)
def _inf_ozet(d, ad):
    e = d[d.etkilenen == 1]
    q = lambda v, k: float(np.percentile(v, k)) if len(v) else np.nan
    return {'Grup': ad, 'Örnek': len(d), 'Etkilenen örnek': int(len(e)), 'Etkilenen (%)': 100 * len(e) / max(len(d), 1),
            'Sızan mL medyan (etkilenen)': q(e.sizan_ml, 50), 'Sızan mL Ç1': q(e.sizan_ml, 25),
            'Sızan mL Ç3': q(e.sizan_ml, 75), 'Sızan / eski toplam giriş medyan (%)': 100 * q(e.sizan_pay, 50)}
r62 = pd.DataFrame([_inf_ozet(inf, 'Tüm kohort'), _inf_ozet(inf[inf.label == 1], 'Pozitif (kötüleşen)'),
                    _inf_ozet(inf[inf.label == 0], 'Negatif')]
                   + [_inf_ozet(inf[inf.lm == L], f'{L}. sa landmark') for L in LANDMARKS])
kaydet(r62.round(3), 'R6_2_infuzyon_sizintisi.csv')
auc_sizan = roc_auc_score(inf.label.values, inf.sizan_ml.values) if inf.label.nunique() == 2 else np.nan
ozet.append({'Kontrol': 'R6.2 landmark sonrasına taşan infüzyon içeren örnek (eski yöntem)', 'Sonuç': int(inf.etkilenen.sum())})
ozet.append({'Kontrol': 'R6.2 sızan mL miktarının sonucu ayırt etme AUROC’u (0,5 = bilgi yok)', 'Sonuç': round(float(auc_sizan), 4)})

# ---------- R6.3 ABH referans kreatinin: eski ve düzeltilmiş tanım ----------
raw_eski = load_cohort(client, duzeltilmis=False)
samples_eski, _, _ = apply_exclusions(raw_eski.copy())
k = ['stay_id', 'lm']
ham = raw_eski[k + ['aki_lm']].merge(raw_yeni[k + ['aki_lm']], on=k, suffixes=('_eski', '_yeni'))
r63c = pd.crosstab(ham.aki_lm_eski, ham.aki_lm_yeni).rename_axis(index='aki_lm eski', columns='aki_lm yeni')
r63c = r63c.reset_index(); r63c.columns = [str(c) for c in r63c.columns]
kaydet(r63c, 'R6_3_abh_capraz_tablo.csv')
m = samples_eski[k + ['label']].merge(samples[k + ['label']], on=k, how='outer', suffixes=('_eski', '_yeni'), indicator=True)
def _grp(mask, ad, col):
    d = m[mask]
    return {'Grup': ad, 'Örnek': int(len(d)), 'Pozitif': int(d[col].sum()) if len(d) else 0,
            'Prevalans': float(d[col].mean()) if len(d) else np.nan}
r63 = pd.DataFrame([
    {'Grup': 'Eski kohort', 'Örnek': len(samples_eski), 'Pozitif': int(samples_eski.label.sum()),
     'Prevalans': float(samples_eski.label.mean())},
    {'Grup': 'Düzeltilmiş kohort', 'Örnek': len(samples), 'Pozitif': int(samples.label.sum()),
     'Prevalans': float(samples.label.mean())},
    _grp(m._merge == 'both', 'Her iki kohortta', 'label_yeni'),
    _grp(m._merge == 'left_only', 'Yalnız eski kohortta (düzeltmeyle çıkan)', 'label_eski'),
    _grp(m._merge == 'right_only', 'Yalnız düzeltilmiş kohortta', 'label_yeni')])
kaydet(r63.round(4), 'R6_3_abh_referans_kohort.csv')
ozet.append({'Kontrol': 'R6.3 aki_lm değeri değişen örnek (dışlama öncesi tüm yatış×landmark)',
             'Sonuç': int((ham.aki_lm_eski != ham.aki_lm_yeni).sum())})
ozet.append({'Kontrol': 'R6.3 düzeltmeyle kohorttan çıkan örnek', 'Sonuç': int((m._merge == 'left_only').sum())})

# ---------- R6.4 Bölüm 4.6 eşik protokolü ----------
rows = []; cmp_rows = []
if os.path.exists(R5_ESIK_DOSYASI) and ayni_sira:
    E = np.load(R5_ESIK_DOSYASI)
    for rep in range(N_REPEATS):
        if f'rep{rep}||kat' in E.files:
            rows.append({'Kontrol': f'Tekrar {rep + 1}: kayıtlı kat kimlikleri ana bölmeyle aynı',
                         'Sonuç': str(bool((E[f"rep{rep}||kat"] == r6_kat[rep]).all()))})
    kat0 = E['rep0||kat']
    sabit = all(np.allclose(E[key][kat0 == f], E[key][kat0 == f][0])
                for key in E.files if key.startswith('rep0||') and not key.endswith('||kat') for f in range(N_FOLDS))
    rows.append({'Kontrol': 'Her katta her model/hedef için tek eşik', 'Sonuç': str(sabit)})
    ks = os.path.join(OUT_DIR, 'kat_sonuclari.csv')
    if os.path.exists(ks):
        K = pd.read_csv(ks); K = K[K.Tekrar == 1]; fark = []
        for _, r in K.iterrows():
            key = f"rep0||{r.Model}||{TARGET_SENS}"
            if key in E.files:
                fark.append(abs(float(E[key][kat0 == r.Kat - 1][0]) - float(r['Eşik'])))
        rows.append({'Kontrol': f'%{int(TARGET_SENS * 100)} hedefte R5 eşiği = ana analiz iç doğrulama eşiği (maks. mutlak fark)',
                     'Sonuç': f'{max(fark):.2e}' if fark else 'karşılaştırılamadı'})
    # Betimleyici: eski "diğer katların OOF'u" yöntemiyle yeni kat içi yöntemin karşılaştırması
    def _eski_thr(yv, pv, t):
        o = np.sort(pv[yv == 1])[::-1]; return o[max(int(np.ceil(t * len(o))) - 1, 0)]
    P0 = {kk.split('||')[1]: z0[kk] for z0 in [np.load(R3_OOF)] for kk in z0.files if kk.startswith('rep0||')}
    for mdl in ['GRU TS+Statik+Not(sıralı)', 'Lojistik Regresyon']:
        if mdl not in P0:
            continue
        p = P0[mdl]
        for t in R5_HEDEFLER:
            th_y = E[f'rep0||{mdl}||{t}']; th_e = np.empty(n)
            for f in range(N_FOLDS):
                o = kat0 != f; th_e[kat0 == f] = _eski_thr(y[o], p[o], t)
            for ad, th in [('Kat içi doğrulama (yeni)', th_y), ('Diğer katların OOF’u (eski)', th_e)]:
                pr = p >= th
                cmp_rows.append({'Model': mdl, 'Hedef': t, 'Yöntem': ad, 'Eşik ort.': float(np.mean(th)),
                                 'Duyarlılık': float(pr[y == 1].mean()), 'Özgüllük': float((~pr[y == 0]).mean()),
                                 'Alarm/100': 100 * float(pr.mean())})
else:
    rows.append({'Kontrol': 'kat_ici_esikler.npz bulunamadı veya örnek sırası farklı',
                 'Sonuç': 'Düzeltilmiş main() yeniden çalıştırılmalı'})
r64 = pd.DataFrame(rows); kaydet(r64, 'R6_4_esik_protokolu.csv'); ozet += rows
if cmp_rows:
    kaydet(pd.DataFrame(cmp_rows).round(4), 'R6_4_esik_eski_yeni.csv')

# ---------- R6.6 Etiketlerin bağımsız sorguyla yeniden hesaplanması ----------
sql = f"""
SELECT ie.stay_id, ie.intime, ie.outtime, adm.deathtime, adm.dischtime,
       ARRAY(SELECT AS STRUCT inp.starttime, inp.endtime FROM `{ICU}.inputevents` inp
             WHERE inp.stay_id = ie.stay_id AND inp.itemid IN ({ids_sql(VASOPRESSOR_ITEMIDS)})) AS vaso
FROM `{ICU}.icustays` ie JOIN `{HOSP}.admissions` adm ON adm.hadm_id = ie.hadm_id
WHERE ie.stay_id IN UNNEST(@stay_ids)
"""
ind = run_query(client, sql, np.unique(samples.stay_id.values)).set_index('stay_id')
def yeniden(r):
    s = ind.loc[r.stay_id]; lm_t = s.intime + pd.Timedelta(hours=int(r.lm)); hz = lm_t + pd.Timedelta(hours=HORIZON_H)
    v = list(s.vaso) if s.vaso is not None else []
    vaso_out = any(lm_t <= x['starttime'] < hz for x in v)
    olum = pd.notna(s.deathtime) and lm_t <= s.deathtime < hz
    taburcu_once = s.outtime < hz                     # ICU çıkışı ufuk bitmeden
    hastane_taburcu_once = s.dischtime < hz and not olum
    return pd.Series({'etiket2': int(vaso_out or olum), 'icu_cikis_ufuk_oncesi': int(taburcu_once),
                      'hastane_taburcu_ufuk_oncesi': int(hastane_taburcu_once)})
ek = samples[['stay_id', 'lm']].apply(yeniden, axis=1)
uyusmayan = int((ek.etiket2.values != y).sum())
ozet.append({'Kontrol': 'R6.6 bağımsız yeniden hesaplanan etiketle uyuşmayan örnek', 'Sonuç': uyusmayan})

# ---------- R6.7 Ufuk tamamlanmadan ICU'dan çıkanlar + duyarlılık ----------
z = np.load(R3_OOF)
reps = sorted({int(k.split('||')[0][3:]) for k in z.files})
def perf(mask, ad):
    out = []
    for m in R6_MODELLER:
        keys = [f'rep{r}||{m}' for r in reps if f'rep{r}||{m}' in z.files]
        if not keys or y[mask].min() == y[mask].max():
            continue
        out.append({'Alt küme': ad, 'Model': m, 'n': int(mask.sum()), 'Pozitif': int(y[mask].sum()),
                    'AUROC (tekrar ort.)': np.mean([roc_auc_score(y[mask], z[k][mask]) for k in keys]),
                    'AUPRC (tekrar ort.)': np.mean([average_precision_score(y[mask], z[k][mask]) for k in keys])})
    return out
icu_once = ek.icu_cikis_ufuk_oncesi.values == 1
r67 = pd.DataFrame(perf(np.ones(n, bool), 'Tüm kohort') + perf(~icu_once, 'Ufuk boyunca ICU’da kalanlar')
                   + perf(icu_once, 'Ufuk bitmeden ICU’dan çıkanlar'))
kaydet(r67.round(4), 'R6_7_taburcu_duyarlilik.csv')
d67 = pd.DataFrame([{'Grup': 'Ufuk bitmeden ICU’dan çıkan', 'Örnek': int(icu_once.sum()),
                     'Pozitif': int(y[icu_once].sum()), 'Ölüm': int(samples.death_outcome.values[icu_once].sum())},
                    {'Grup': 'Ufuk bitmeden hastaneden taburcu (ölüm dışı)',
                     'Örnek': int(ek.hastane_taburcu_ufuk_oncesi.sum()),
                     'Pozitif': int(y[ek.hastane_taburcu_ufuk_oncesi.values == 1].sum()), 'Ölüm': 0}])
kaydet(d67, 'R6_7_taburcu_sayilari.csv')

# ---------- R6.8 MIMIC-III örtüşmesi: anchor_year_group duyarlılığı ----------
ayg = samples.anchor_year_group.astype(str).values
rows = []
for gname in sorted(set(ayg)):
    rows += perf(ayg == gname, f'anchor_year_group {gname}')
rows += perf(np.isin(ayg, ['2014 - 2016', '2017 - 2019', '2020 - 2022']), 'anchor_year_group ≥ 2014')
kaydet(pd.DataFrame(rows).round(4), 'R6_8_anchor_year_group.csv')

# ---------- R6.11 Tekil hasta / tekrarlayan olay ----------
pos = samples[samples.label == 1]
r611 = pd.DataFrame([
    {'Ölçü': 'Örnek', 'Değer': n}, {'Ölçü': 'Tekil hasta', 'Değer': samples.subject_id.nunique()},
    {'Ölçü': 'Pozitif örnek', 'Değer': int(y.sum())}, {'Ölçü': 'Tekil pozitif hasta', 'Değer': pos.subject_id.nunique()},
    {'Ölçü': '2 landmarkta pozitif hasta', 'Değer': int((pos.groupby('subject_id').size() == 2).sum())},
    {'Ölçü': '3 landmarkta pozitif hasta', 'Değer': int((pos.groupby('subject_id').size() == 3).sum())},
    {'Ölçü': 'Tekil vazopressör olayı (hasta)', 'Değer': pos[pos.vaso_outcome == 1].subject_id.nunique()},
    {'Ölçü': 'Tekil ölüm (hasta)', 'Değer': pos[pos.death_outcome == 1].subject_id.nunique()}])
kaydet(r611, 'R6_11_tekil_pozitif.csv')

# ---------- R6.13 Ortam, sürüm, donanım ----------
env = {'python': sys.version.split()[0], 'platform': platform.platform()}
for lib in ['numpy', 'pandas', 'scipy', 'sklearn', 'torch', 'transformers', 'captum', 'shap',
            'google.cloud.bigquery', 'db_dtypes', 'matplotlib']:
    try:
        env[lib] = importlib.import_module(lib).__version__
    except Exception as e:
        env[lib] = f'yok ({type(e).__name__})'
try:
    import torch
    env['cuda'] = torch.version.cuda
    env['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    env['cudnn'] = torch.backends.cudnn.version()
except Exception:
    pass
try:
    from huggingface_hub import model_info
    env['bert_revision'] = model_info(BERT_MODEL_NAME).sha
except Exception as e:
    env['bert_revision'] = f'alınamadı ({type(e).__name__})'
env['SEED'] = SEED; env['MIMIC_HOSP'] = HOSP; env['MIMIC_ICU'] = ICU; env['MIMIC_NOTE'] = NOTE
json.dump(env, open(os.path.join(R6_DIR, 'R6_13_ortam.json'), 'w'), ensure_ascii=False, indent=2)
open(os.path.join(R6_DIR, 'R6_13_pip_freeze.txt'), 'w').write(
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
print('\nORTAM:', json.dumps(env, ensure_ascii=False, indent=1))

kaydet(pd.DataFrame(ozet), 'R6_ozet.csv')
print(f'\nR6 çıktıları: {R6_DIR}  (yalnızca toplu tablolar; hasta düzeyi veri yok)')
