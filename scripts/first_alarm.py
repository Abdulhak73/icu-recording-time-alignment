# ==============================================================================
# EK9: ilk-alarm kuralında hasta düzeyi yakalama (eğitim YOK, BigQuery YOK, GPU YOK)
# ------------------------------------------------------------------------------
# Yalnızca ana analizin (main_analysis) Drive'daki kayıtlı dosyalarını okur:
#   ciktilar_yayin/hasta_duzeyi_PAYLASMAYIN/ham_samples.pkl
#   ciktilar_yayin/hasta_duzeyi_PAYLASMAYIN/kontrol_noktalari/E1_K7_kati_tam/*.npz  (veya E4_K7_kati_tam_*)
#   ciktilar_yayin/hasta_duzeyi_PAYLASMAYIN/E7/eicu_kohort.pkl ve tohum0.npz … tohum4.npz
# Yazdığı tek paylaşılabilir dosya:
#   ciktilar_yayin/EK9_ilk_alarm/EK9_ilk_alarm_hasta_yakalama.csv  (+ EK9_yazilim_surumleri.json)
# ==============================================================================
import os, sys, json, time

MAKALE = '/content/drive/MyDrive/makale_calismalari'      # gerekirse düzeltin
CIKTI = os.path.join(MAKALE, 'ciktilar_yayin')
OZEL = os.path.join(CIKTI, 'hasta_duzeyi_PAYLASMAYIN')
ANA_KOL = 'K7_kati_tam'
N_TOHUM_E7 = 5
E7_ANA_ESIK = 0.25            # ana eICU kümesi: infusiondrug kaydı ≥ %25 olan hastaneler
HEDEF_DUYARLILIK = 0.80       # tez TARGET_SENS
TEZ_SEED, INNER_VAL_FOLDS = 42, 5   # tez 00_ayarlar.py
TSS, LR = 'GRU TS+Statik', 'Lojistik Regresyon'
BEKLENEN = {('MIMIC', TSS): 82.514, ('eICU ANA', TSS): 77.235}

T0 = time.time()
def adim(msg):
    print(f'[{time.time() - T0:6.1f} sn] {msg}', flush=True)

class EksikDosya(Exception):
    pass

def gerekli(yol):
    if not os.path.exists(yol):
        raise EksikDosya(f'EKSİK DOSYA: {yol}')
    return yol

# --- 1. Yazılım sürümleri (paketleri içe aktarmadan, hızlı) ---
def paket_surumleri():
    from importlib import metadata
    s = {'python': sys.version.split()[0]}
    for ad in ('torch', 'scikit-learn', 'xgboost', 'lightgbm', 'transformers', 'pandas', 'numpy', 'scipy',
               'google-cloud-bigquery'):
        try:
            s[ad] = metadata.version(ad)
        except Exception:
            s[ad] = 'yüklü değil'
    return s

SURUMLER = paket_surumleri()
print('YAZILIM SÜRÜMLERİ:', json.dumps(SURUMLER, ensure_ascii=False), flush=True)

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# --- 2. Drive ---
if not os.path.isdir(MAKALE) and os.path.isdir('/content'):
    adim('Google Drive bağlanıyor...')
    from google.colab import drive
    drive.mount('/content/drive')

# --- 3. Hesap fonksiyonları ---
def ilk_alarm_hasta_olcutleri(y, alarm, hasta, lm):
    d = pd.DataFrame({'h': hasta, 'y': np.asarray(y).astype(int), 'a': np.asarray(alarm).astype(int),
                      'lm': lm}).sort_values(['h', 'lm'], kind='stable')
    d['onceki_alarm'] = d.groupby('h').a.cumsum() - d.a
    olayli = set(d.loc[d.y == 1, 'h'])
    n_olayli = max(len(olayli), 1)
    tum = d[(d.a == 1) & (d.y == 1)].h.nunique()
    ilk = d[(d.a == 1) & (d.onceki_alarm == 0)]
    ilk_olayli_lm = ilk[ilk.y == 1].h.nunique()
    ilk_olay_lm = d[d.y == 1].groupby('h').lm.min()
    ilk_alarm_lm = ilk.set_index('h').lm
    ortak = ilk_olay_lm.index.intersection(ilk_alarm_lm.index)
    erken = int((ilk_alarm_lm.loc[ortak] <= ilk_olay_lm.loc[ortak]).sum())
    return {'Olaylı hasta': len(olayli),
            '(a) Tüm alarmlar: olaylı landmarkta alarm alan olaylı hasta (%)': 100 * tum / n_olayli,
            '(b) İlk alarm: ilk alarmı olaylı landmarkta olan olaylı hasta (%)': 100 * ilk_olayli_lm / n_olayli,
            '(c) İlk alarm: ilk alarmı ilk olaylı landmarkta veya öncesinde olan olaylı hasta (%)':
                100 * erken / n_olayli,
            'İlk alarm: alarm / 100 örnek': 100 * len(ilk) / len(d),
            'İlk alarm: olaylı örnek duyarlılığı':
                float(((d.a == 1) & (d.y == 1) & (d.onceki_alarm == 0)).sum()) / max(int(d.y.sum()), 1)}

def esik_duyarlilik(y, p, hedef=HEDEF_DUYARLILIK):     # tez threshold_for_sensitivity ile aynı
    o = np.argsort(-p, kind='stable')
    sens = np.cumsum(y[o] == 1) / max(1, (y == 1).sum())
    k = int(np.argmax(sens >= hedef)) if (sens >= hedef).any() else len(p) - 1
    return float(p[o][k])

def kontrol_noktasi_klasoru(m):
    kok = gerekli(os.path.join(OZEL, 'kontrol_noktalari'))
    for ad in (f'E1_{ANA_KOL}', f'E4_{ANA_KOL}_derin', f'E4_{ANA_KOL}_sabit'):
        d = os.path.join(kok, ad); f0 = os.path.join(d, 'rep0_kat0_tohum0.npz')
        if os.path.exists(f0) and f'{m}||p' in np.load(f0, allow_pickle=True).files:
            return d
    raise EksikDosya(f'EKSİK: {m} için {kok} altında E1_{ANA_KOL} / E4_{ANA_KOL}_* kontrol noktası yok')

def e7_ornekler(ham):   # makale hücresindeki e7_ornekler ile aynı
    d = ham[(ham.stay_rank == 1) & (ham.age >= 18) & (ham.los_h >= ham.lm) & (ham.death_before == 0)
            & (ham.vaso_before == 0)].copy()
    d['k_ana'] = ((d.hx_copd == 1) | (d.hx_hf == 1) | (d.aki_lm == 1)).astype(int)
    d['k_dx'] = ((d.dx_copd == 1) | (d.dx_hf == 1) | (d.aki_lm == 1)).astype(int)
    d = d[(d.k_ana == 1) | (d.k_dx == 1)].copy()
    d['label'] = ((d.vaso_outcome == 1) | (d.death_outcome == 1)).astype(int)
    d['subject_id'] = d.uniquepid
    return d.sort_values(['stay_id', 'lm']).reset_index(drop=True)

# --- 4. Çalıştırma ---
def calistir():
    R = []
    adim('MIMIC örnekleri okunuyor (ham_samples.pkl)...')
    s = pd.read_pickle(gerekli(os.path.join(OZEL, 'ham_samples.pkl')))
    y = s.label.values.astype(int); g = s.subject_id.values; lm = s.lm.values; n = len(y)
    adim(f'  {n} örnek, {int(y.sum())} olay, {s.subject_id.nunique()} hasta (beklenen 13.802 / 733)')

    for m in (TSS, LR):
        d = kontrol_noktasi_klasoru(m)
        dosyalar = sorted(f for f in os.listdir(d) if f.endswith('.npz'))
        adim(f'{m}: {os.path.basename(d)} klasöründe {len(dosyalar)} kat dosyası okunuyor...')
        A = {}
        for i, f in enumerate(dosyalar, 1):
            z = np.load(os.path.join(d, f), allow_pickle=True)
            if f'{m}||p' not in z.files:
                continue
            r, k, t = [int(x) for x in f[3:-4].replace('_kat', ' ').replace('_tohum', ' ').split()]
            A.setdefault((r, t), np.zeros(n, bool))[z['te']] = z[f'{m}||p'] >= float(z[f'{m}||t'])
            if i % 10 == 0:
                adim(f'  {i}/{len(dosyalar)} dosya')
        adim(f'  {len(A)} koşu (tekrar × tohum) için ölçütler hesaplanıyor...')
        df = pd.DataFrame([ilk_alarm_hasta_olcutleri(y, a, g, lm) for a in A.values()])
        r = {'Küme': 'MIMIC-IV çapraz doğrulama (kat-içi eşikler)', 'Model': m, 'Koşu': len(df)}
        for c in df.columns:
            r[c] = df[c].mean()
            if c != 'Olaylı hasta':
                r[f'{c} [min]'] = df[c].min(); r[f'{c} [maks]'] = df[c].max()
        R.append(r)

    ozel7 = os.path.join(OZEL, 'E7')
    adim('eICU kohortu okunuyor (E7/eicu_kohort.pkl)...')
    es = e7_ornekler(pd.read_pickle(gerekli(os.path.join(ozel7, 'eicu_kohort.pkl')))); ne = len(es)
    adim(f'  {ne} eICU örneği')
    Pva, Pte = {TSS: [], LR: []}, {TSS: [], LR: []}
    for k in range(N_TOHUM_E7):
        f = os.path.join(ozel7, f'tohum{k}.npz')
        if not os.path.exists(f):
            if k == 0:
                gerekli(f)
            adim(f'  tohum{k}.npz yok; atlandı'); continue
        z = np.load(f)
        for m in (TSS, LR):
            if f'{m}||te' in z.files:
                Pva[m].append(z[f'{m}||va']); Pte[m].append(z[f'{m}||te'])
        adim(f'  tohum{k} okundu')
    smi = s[['subject_id', 'lm', 'label']].copy(); smi['subject_id'] = 'M' + smi.subject_id.astype(str)
    yy = smi.label.values.astype(int)
    adim('MIMIC iç doğrulama bölmesi kuruluyor (E7 ile aynı)...')
    inner = StratifiedGroupKFold(n_splits=INNER_VAL_FOLDS, shuffle=True, random_state=TEZ_SEED)
    _, va = next(inner.split(np.zeros(len(yy)), yy, smi.subject_id.values))
    esik = {}
    for m in (TSS, LR):
        if not Pva[m]:
            print(f'UYARI: E7 dosyalarında {m} yok'); continue
        pva = np.mean(Pva[m], axis=0)
        if len(pva) != len(va):
            raise EksikDosya(f'E7 doğrulama tahmini uzunluğu ({len(pva)}) bölmeyle ({len(va)}) uyuşmuyor; '
                             'ham_samples.pkl E7 çalıştırmasındakiyle aynı değil.')
        esik[m] = esik_duyarlilik(yy[va], pva)
    adim('MIMIC eşikleri (E7b ile aynı olmalı: GRU TS+Statik 0.034, LR 0.037): '
         + str({m: round(t, 4) for m, t in esik.items()}))
    ana = es.k_ana.values == 1; ir = es.hosp_inf_rate.values; ye = es.label.values.astype(int)
    for ad, sel in [(f'eICU ANA: infusiondrug ≥ %{int(100 * E7_ANA_ESIK)} hastaneler', ana & (ir >= E7_ANA_ESIK)),
                    ('eICU duyarlılık: tüm hastaneler', ana)]:
        for m in esik:
            p = np.mean(Pte[m], axis=0)[:ne]
            R.append({'Küme': ad, 'Model': m, 'Koşu': 1,
                      **ilk_alarm_hasta_olcutleri(ye[sel], p[sel] >= esik[m], es.subject_id.values[sel],
                                                  es.lm.values[sel])})
    return pd.DataFrame(R)

try:
    out = calistir().round(3)
    od = os.path.join(CIKTI, 'EK9_ilk_alarm'); os.makedirs(od, exist_ok=True)
    out.to_csv(os.path.join(od, 'EK9_ilk_alarm_hasta_yakalama.csv'), index=False)
    with open(os.path.join(od, 'EK9_yazilim_surumleri.json'), 'w', encoding='utf-8') as f:
        json.dump(SURUMLER, f, ensure_ascii=False, indent=1)
    adim(f'Yazıldı: {od}/EK9_ilk_alarm_hasta_yakalama.csv')
    ca = '(a) Tüm alarmlar: olaylı landmarkta alarm alan olaylı hasta (%)'
    print('\nDENETİM: (a) sütunu önceki sonuçlarla uyuşmalı')
    for (kume, m), bek in BEKLENEN.items():
        satir = out[out.Küme.str.startswith('MIMIC' if kume == 'MIMIC' else 'eICU ANA') & (out.Model == m)]
        if satir.empty:
            print(f'  {kume} {m}: satır yok'); continue
        v = float(satir[ca].iloc[0])
        print(f'  {kume} {m}: {v:.3f} (beklenen {bek}) -> {"UYUŞUYOR" if abs(v - bek) < 0.05 else "UYUŞMUYOR"}')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print('\n' + out[[c for c in out.columns if '[m' not in c]].to_string(index=False))
except EksikDosya as e:
    print('\nDURDU. ' + str(e))
    print('Bu dosya olmadan hesap yapılamaz. Klasör yolunu (MAKALE) kontrol edin.')
