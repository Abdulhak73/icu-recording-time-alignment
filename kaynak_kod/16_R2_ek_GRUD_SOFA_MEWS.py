# ==============================================================================
# 16_R2_ek_GRUD_SOFA_MEWS.py — R2.4 GRU-D ve R2.5 klinik skorlar (SOFA, MEWS)
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 4.8; Tablo 4.13b
# Ürettiği çıktılar : OUT_DIR/R2_EK/: R2_EK_ozet.csv, R2_EK_havuzlanmis.csv, R2_EK_karsilastirmalar.csv,
#                     R2_EK_ham_skorlar.csv, R2_EK_SOFA_bilesenleri.csv, R2_EK_skor_eksiklik.csv, R2_EK_ayarlar.json
#                     (oof_R2_EK.npz hasta düzeyidir; paylaşmayın)
# Kaynak            : tez-guncel/R2_ek/R2_ek_GRUD_SOFA_MEWS.py (tamamı)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Yeni eğitim gerektirir (yalnızca tekrar 1, ana analizle aynı 5 dış kat).
# ==============================================================================

# ==============================================================================
# 14. R2.4 + R2.5 — GRU-D (eksik veri farkındalıklı RNN) VE KLİNİK SKORLAR (SOFA, MEWS)
# ==============================================================================
# Bu blok kodun EN ALTINA yapıştırılır ve ana kodun fonksiyonlarını kullanır.
# Bölüm 13 (R4/R2) ile AYNI dış ve iç katlar kullanılır (yalnızca tekrar 1, 5 dış kat).
#
# R2.4 : GRU-D (Che vd., 2018). Eksik değerleri öğrenilen bir sönümleme ile ampirik ortalamaya
#        yaklaştırır; gizli durum da son ölçümden geçen süreye göre sönümlenir. Girdi: zaman serisi
#        + statik kol (karşılaştırması GRU TS+Statik ile doğrudan yapılır).
# R2.5 : Landmark öncesi verilerle hesaplanan klinik skorlar (yeniden eğitim yok, yalnızca Platt):
#        - SOFA (yaklaşık): son 24 saatin en kötü değerleri. Solunum (PaO2/FiO2), pıhtılaşma
#          (trombosit), karaciğer (bilirubin), kardiyovasküler (OAB < 70), MSS (GCS), böbrek
#          (kreatinin, idrar). Kohort landmark öncesi vazopressör almadığından KV puanı en fazla 1’dir.
#        - MEWS (Subbe vd., 2001): sistolik KB, nabız, solunum sayısı, ateş, bilinç (AVPU, GCS’den
#          yaklaşık). Landmark’tan önceki son saat ve son 24 saatin en yüksek saatlik değeri.
# Kurallar: hiperparametreler sabit; erken durdurma, Platt ve eşik yalnızca iç doğrulama kümesinde;
# test katı yalnızca değerlendirmede kullanılır. Eksik bileşen 0 puan (normal) kabul edilir.
# Çıktılar: OUT_DIR/R2_EK/ — yalnızca TOPLU tablolar paylaşılmalıdır (oof_R2_EK.npz hasta düzeyidir).
# ==============================================================================
# [TEKRAR] Aşağıdaki içe aktarmaların hepsi 00_ayarlar.py'de zaten var ("copy" kullanılmıyor).
# Özgün hücre ana koddan bağımsız yapıştırılabilsin diye bırakılmış; zararsız.
import time, json, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

# [TAŞINDI → 00_ayarlar.py] R2EK_DIR = os.path.join(OUT_DIR, 'R2_EK')
R2EK_REF = 'GRU TS+Statik+Not(sıralı)'
R2EK_GRUD = 'GRU-D TS+Statik'
R2EK_SBP_ITEMIDS = (220050, 220179)     # arteriyel / non-invaziv sistolik KB
R2EK_FIO2_ITEMID = 223835               # Inspired O2 Fraction (FiO2)
R2EK_BILI_ITEMID = 50885                # Total bilirubin (labevents)
R2EK_MIN_UO_SAAT = 12                   # idrar ölçütü için pencerede gereken en az ölçümlü saat


# ---------- 14.1 Ek değişkenler (SBP, FiO2, bilirubin) ----------
def r2ek_extra_sql():
    end = f"DATETIME_ADD(st.intime, INTERVAL {MAX_LM} HOUR)"
    return f"""
WITH st AS (
  SELECT stay_id, subject_id, intime FROM `{ICU}.icustays` WHERE stay_id IN UNNEST(@stay_ids)
),
sbp AS (
  SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr, 'sbp' AS feature, ce.valuenum AS val,
         {hr_expr('ce.charttime')} AS avail_hr
  FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
  WHERE ce.itemid IN ({ids_sql(R2EK_SBP_ITEMIDS)}) AND ce.valuenum BETWEEN 20 AND 300
    AND ce.charttime >= st.intime AND ce.charttime < {end}
),
fio2 AS (
  SELECT st.stay_id, {hr_expr('ce.charttime')} AS hr, 'fio2' AS feature,
         IF(ce.valuenum <= 1, ce.valuenum * 100, ce.valuenum) AS val,
         {hr_expr('ce.charttime')} AS avail_hr
  FROM st JOIN `{ICU}.chartevents` ce ON ce.stay_id = st.stay_id
  WHERE ce.itemid = {R2EK_FIO2_ITEMID} AND ce.valuenum IS NOT NULL
    AND ce.charttime >= st.intime AND ce.charttime < {end}
),
bili AS (
  SELECT st.stay_id, GREATEST(0, {hr_expr('le.charttime')}) AS hr, 'bilirubin' AS feature,
         le.valuenum AS val,
         GREATEST(0, {hr_expr('COALESCE(le.storetime, le.charttime)')}) AS avail_hr
  FROM st JOIN `{HOSP}.labevents` le ON le.subject_id = st.subject_id
  WHERE le.itemid = {R2EK_BILI_ITEMID} AND le.valuenum BETWEEN 0.1 AND 80
    AND le.charttime >= DATETIME_SUB(st.intime, INTERVAL {LAB_LOOKBACK_H} HOUR)
    AND le.charttime < {end}
)
SELECT stay_id, hr, feature, val, avail_hr FROM sbp WHERE hr BETWEEN 0 AND {MAX_LM - 1}
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM fio2 WHERE hr BETWEEN 0 AND {MAX_LM - 1} AND val BETWEEN 21 AND 100
UNION ALL
SELECT stay_id, hr, feature, val, avail_hr FROM bili WHERE hr BETWEEN 0 AND {MAX_LM - 1}
"""


def r2ek_grid(long_df, samples, feats):
    """build_dynamic ile aynı mantık: landmark öncesi erişilebilir kayıtlar, saatlik ortalama,
    yalnızca geçmişten ileri taşıma, son WINDOW_H saat. Döner: {özellik: (değer[n,T], maske[n,T])}."""
    n = len(samples)
    out = {f: (np.full((n, WINDOW_H), np.nan), np.zeros((n, WINDOW_H), dtype=np.float32)) for f in feats}
    for L in LANDMARKS:
        pos = np.where(samples.lm.values == L)[0]
        if not len(pos):
            continue
        sids = samples.stay_id.values[pos]
        sub = long_df[(long_df.hr < L) & (long_df.avail_hr < L) & long_df.stay_id.isin(sids)]
        agg = sub.groupby(['stay_id', 'hr', 'feature']).val.mean().unstack('feature')
        full = pd.MultiIndex.from_product([sids, range(L)], names=['stay_id', 'hr'])
        raw = agg.reindex(full).reindex(columns=feats).values.reshape(len(sids), L, len(feats)).astype(float)
        msk = ~np.isnan(raw)
        for t in range(1, L):
            raw[:, t] = np.where(np.isnan(raw[:, t]), raw[:, t - 1], raw[:, t])
        for j, f in enumerate(feats):
            out[f][0][pos] = raw[:, L - WINDOW_H:, j]
            out[f][1][pos] = msk[:, L - WINDOW_H:, j]
    return out


# ---------- 14.2 SOFA (yaklaşık) ve MEWS ----------
def _worst(v, m, fn):
    """Pencerede ölçülen değerlerin en kötüsü; hiç ölçüm yoksa ileri taşınan son değer; o da yoksa NaN."""
    obs = np.where(m > 0, v, np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        w = fn(obs, axis=1)
    return np.where(np.isnan(w), v[:, -1], w)


def _pts(x, cuts, pts, default=0):
    """cuts: (koşul fonksiyonu, puan) listesi; ilk sağlanan koşulun puanı. NaN → default."""
    out = np.full(len(x), default, dtype=float)
    done = np.isnan(x)
    for cond, p in zip(cuts, pts):
        hit = (~done) & cond(np.nan_to_num(x, nan=0.0))
        out[hit] = p; done |= hit
    return out


# Tablo 4.13b: yaklaşık SOFA ve MEWS skorları
def r2ek_scores(D, extra):
    vals, mask = D['vals'], D['mask']
    g = lambda name: (vals[:, :, DYN_COLS.index(name)], mask[:, :, DYN_COLS.index(name)])
    # --- SOFA ---
    pao2_v, pao2_m = g('pao2')
    fio2 = np.where(np.isnan(extra['fio2'][0]), 21.0, extra['fio2'][0])
    pf = _worst(pao2_v / (fio2 / 100.0), pao2_m, np.nanmin)
    s_resp = _pts(pf, [lambda x: x < 100, lambda x: x < 200, lambda x: x < 300, lambda x: x < 400], [4, 3, 2, 1])
    plt_ = _worst(*g('platelet'), np.nanmin)
    s_coag = _pts(plt_, [lambda x: x < 20, lambda x: x < 50, lambda x: x < 100, lambda x: x < 150], [4, 3, 2, 1])
    bili = _worst(*extra['bilirubin'], np.nanmax)
    s_liver = _pts(bili, [lambda x: x >= 12, lambda x: x >= 6, lambda x: x >= 2, lambda x: x >= 1.2], [4, 3, 2, 1])
    mbp = _worst(*g('mean_bp'), np.nanmin)
    s_cv = _pts(mbp, [lambda x: x < 70], [1])
    gcs = _worst(*g('gcs'), np.nanmin)
    s_cns = _pts(gcs, [lambda x: x < 6, lambda x: x < 10, lambda x: x < 13, lambda x: x < 15], [4, 3, 2, 1])
    cr = _worst(*g('creatinine'), np.nanmax)
    s_cr = _pts(cr, [lambda x: x >= 5, lambda x: x >= 3.5, lambda x: x >= 2, lambda x: x >= 1.2], [4, 3, 2, 1])
    uo_v, uo_m = g('urine_output')
    uo_h = uo_m.sum(1)
    uo24 = np.where(uo_h >= R2EK_MIN_UO_SAAT, np.nansum(np.where(uo_m > 0, uo_v, 0.0), axis=1), np.nan)
    s_uo = _pts(uo24, [lambda x: x < 200, lambda x: x < 500], [4, 3])
    s_renal = np.maximum(s_cr, s_uo)
    sofa = s_resp + s_coag + s_liver + s_cv + s_cns + s_renal
    # --- MEWS (saatlik; ileri taşınan değerlerle) ---
    def mews_hour(t):
        sbp = extra['sbp'][0][:, t]
        hr = vals[:, t, DYN_COLS.index('heart_rate')]
        rr = vals[:, t, DYN_COLS.index('resp_rate')]
        tc = vals[:, t, DYN_COLS.index('temp_celsius')]
        gc = vals[:, t, DYN_COLS.index('gcs')]
        p = _pts(sbp, [lambda x: x <= 70, lambda x: x <= 80, lambda x: x <= 100, lambda x: x >= 200], [3, 2, 1, 2])
        p += _pts(hr, [lambda x: x < 40, lambda x: x <= 50, lambda x: x <= 100, lambda x: x <= 110,
                       lambda x: x < 130, lambda x: x >= 130], [2, 1, 0, 1, 2, 3])
        p += _pts(rr, [lambda x: x < 9, lambda x: x <= 14, lambda x: x <= 20, lambda x: x < 30, lambda x: x >= 30],
                  [2, 0, 1, 2, 3])
        p += _pts(tc, [lambda x: x < 35, lambda x: x >= 38.5], [2, 2])
        p += _pts(gc, [lambda x: x <= 8, lambda x: x <= 12, lambda x: x <= 14], [3, 2, 1])   # AVPU yaklaşımı
        return p
    mews_all = np.stack([mews_hour(t) for t in range(WINDOW_H)], axis=1)
    comp = pd.DataFrame({'SOFA solunum': s_resp, 'SOFA pıhtılaşma': s_coag, 'SOFA karaciğer': s_liver,
                         'SOFA KV': s_cv, 'SOFA MSS': s_cns, 'SOFA böbrek': s_renal})
    eksik = pd.DataFrame({'PaO2 yok': np.isnan(pf), 'Trombosit yok': np.isnan(plt_), 'Bilirubin yok': np.isnan(bili),
                          'OAB yok': np.isnan(mbp), 'GCS yok': np.isnan(gcs), 'Kreatinin yok': np.isnan(cr),
                          'İdrar (<12 sa) yok': np.isnan(uo24),
                          'SKB yok (son saat)': np.isnan(extra['sbp'][0][:, -1])}).mean()
    return {'SOFA (yaklaşık, 24 sa en kötü)': sofa, 'MEWS (son saat)': mews_all[:, -1],
            'MEWS (24 sa maks.)': mews_all.max(1)}, comp, eksik


# ---------- 14.3 GRU-D ----------
# Bölüm 4.8, Tablo 4.13b: GRU-D (Che vd., 2018)
class GRUD(nn.Module):
    """Che vd. (2018) GRU-D. x: standartlaştırılmış ileri taşınmış değer (gözlenmemişse 0 = eğitim
    ortalaması), m: ölçüm maskesi, dl: son ölçümden geçen süre (ana koddaki ölçekle)."""
    def __init__(self, n_feat, stat_dim, hidden=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.w_gx = nn.Parameter(torch.zeros(n_feat)); self.b_gx = nn.Parameter(torch.zeros(n_feat))
        self.gamma_h = nn.Linear(n_feat, hidden)
        self.cell = nn.GRUCell(2 * n_feat, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.stat_proj = nn.Sequential(nn.Linear(stat_dim, 8), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 8, 1))
        self.hidden = hidden

    def forward(self, x, m, dl, s):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden)
        for t in range(T):
            xt, mt, dt = x[:, t], m[:, t], dl[:, t]
            gx = torch.exp(-torch.relu(self.w_gx * dt + self.b_gx))
            x_hat = mt * xt + (1 - mt) * gx * xt          # x_last = xt (ileri taşınmış), ortalama = 0
            h = torch.exp(-torch.relu(self.gamma_h(dt))) * h
            h = self.cell(torch.cat([x_hat, mt], dim=1), h)
        return self.head(torch.cat([self.norm(h), self.stat_proj(s)], dim=1))


def r2ek_grud_inputs(D, tr):
    vals, mask, delta = D['vals'], D['mask'], D['delta']
    F = vals.shape[-1]
    obs = np.where(mask[tr] > 0, vals[tr], np.nan).reshape(-1, F)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu, sd = np.nanmean(obs, 0), np.nanstd(obs, 0)
    mu = np.where(np.isnan(mu), 0.0, mu); sd = np.where(np.isnan(sd) | (sd < 1e-6), 1.0, sd)
    x = np.nan_to_num((vals - mu) / sd, nan=0.0).astype(np.float32)
    return x, mask.astype(np.float32), delta.astype(np.float32)


def r2ek_train_grud(x, m, dl, Xs, y, tr, va, seed):
    set_seed(seed)
    model = GRUD(x.shape[-1], Xs.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3)
    crit = nn.BCEWithLogitsLoss()
    T = lambda a, ix: torch.from_numpy(a[ix])
    loader = DataLoader(TensorDataset(T(x, tr), T(m, tr), T(dl, tr), T(Xs, tr),
                                      torch.tensor(y[tr], dtype=torch.float32).unsqueeze(1)),
                        batch_size=BATCH_SIZE, shuffle=True)
    best, best_state, wait = -1.0, None, 0
    for ep in range(MAX_EPOCHS):
        model.train()
        for a, b, c, s, yy in loader:
            opt.zero_grad()
            loss = crit(model(a.to(DEVICE), b.to(DEVICE), c.to(DEVICE), s.to(DEVICE)), yy.to(DEVICE))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        score = average_precision_score(y[va], r2ek_predict(model, x, m, dl, Xs, va))
        sched.step(score)
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, ep + 1


@torch.no_grad()
def r2ek_predict(model, x, m, dl, Xs, ix):
    model.eval()
    out = []
    for i in range(0, len(ix), 1024):
        j = ix[i:i + 1024]
        out.append(model(*(torch.from_numpy(a[j]).to(DEVICE) for a in (x, m, dl, Xs))).cpu().numpy().ravel())
    return np.concatenate(out)


# ---------- 14.4 Ana akış ----------
def run_r2_ek():
    t_all = time.time()
    os.makedirs(R2EK_DIR, exist_ok=True)
    D = r4_prepare_data()
    y, groups, samples = D['y'], D['groups'], D['samples']
    n = len(y)
    print('\n[R2-EK] Ek değişkenler (SKB, FiO2, bilirubin) çekiliyor...')
    ext_long = run_query(get_bq_client(), r2ek_extra_sql(), np.unique(samples.stay_id.values))
    extra = r2ek_grid(ext_long, samples, ['sbp', 'fio2', 'bilirubin'])
    del ext_long
    scores, comp, eksik = r2ek_scores(D, extra)

    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + R4_REP)
    folds = list(outer.split(np.zeros(n), y, groups))
    # [KULLANILMIYOR] "cal_rows" bu fonksiyonda doldurulmuyor (zararsız; dokunulmadı).
    perf, oof, cal_rows = [], {}, []
    for k, (dev, te) in enumerate(folds):
        print(f'\n=== [R2-EK] Kat {k + 1}/{N_FOLDS} (test n={len(te)}, pozitif={y[te].sum()}) ===')
        inner = StratifiedGroupKFold(n_splits=INNER_VAL_FOLDS, shuffle=True, random_state=SEED + 100 * R4_REP + k)
        tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], groups[dev]))
        tr, va = dev[tr_rel], dev[va_rel]
        assert not (set(groups[tr]) & set(groups[te])) and not (set(groups[va]) & set(groups[te]))
        Xd, Xs, Xt = prepare_features(tr, D['vals'], D['mask'], D['delta'], D['S_raw'], D['emb'],
                                      D['note_idx'], D['note_age'])
        seed = SEED + 1000 * R4_REP + k

        def record(name, s_va, s_te, sec, extra_info=None):
            p_va, p_te = platt(np.asarray(s_va, float), y[va], np.asarray(s_te, float))
            thr = threshold_for_sensitivity(y[va], p_va)
            perf.append({'Model': name, 'Kat': k + 1, 'AUROC': roc_auc_score(y[te], p_te),
                         'AUPRC': average_precision_score(y[te], p_te), 'Süre (sn)': sec,
                         **r4_point(y[te], p_te, thr), **r4_cal_metrics(y[te], p_te), **(extra_info or {})})
            oof.setdefault(name, np.full(n, np.nan))[te] = p_te
            print(f'  {name:<34s} AUROC {perf[-1]["AUROC"]:.3f}  AUPRC {perf[-1]["AUPRC"]:.3f}  ({sec:.0f} sn)')

        # R2.4 GRU-D
        t0 = time.time()
        x, m, dl = r2ek_grud_inputs(D, tr)
        mdl, ep = r2ek_train_grud(x, m, dl, Xs, y, tr, va, seed)
        record(R2EK_GRUD, r2ek_predict(mdl, x, m, dl, Xs, va), r2ek_predict(mdl, x, m, dl, Xs, te),
               time.time() - t0, {'Epok': ep})
        del mdl
        # Karşılaştırma modelleri (aynı kat, aynı tohum)
        data = (Xd, Xs, Xt, D['LN'], y.astype(np.float32))
        for nm, (ut, us, tm) in [('GRU TS+Statik', (True, True, 'none')), (R2EK_REF, (True, True, 'seq'))]:
            t0 = time.time()
            mdl = train_rnn('gru', ut, us, tm, data, tr, va, seed)
            record(nm, predict_logits(mdl, Xd[va], Xs[va], Xt[va], D['LN'][va]),
                   predict_logits(mdl, Xd[te], Xs[te], Xt[te], D['LN'][te]), time.time() - t0)
            del mdl
        t0 = time.time()
        s_va, s_te = r4_fit_tabular(LR_NAME, D['Z_lr'], y, tr, va, te)
        record(LR_NAME, to_logit(s_va), to_logit(s_te), time.time() - t0)
        # R2.5 klinik skorlar (eğitim yok; yalnızca Platt ve eşik iç doğrulamada)
        for nm, sc in scores.items():
            record(nm, sc[va], sc[te], 0.0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save = lambda df, nm, idx=False: df.to_csv(os.path.join(R2EK_DIR, nm), index=idx)
    line = lambda t: print('\n' + '=' * 110 + f'\n{t}\n' + '=' * 110)
    P = pd.DataFrame(perf); save(P, 'R2_EK_kat_sonuclari.csv')
    cols = ['AUROC', 'AUPRC', 'Brier', 'Kal. eğimi', 'ECE', 'Duyarlılık', 'Özgüllük', 'PPD', 'F1', 'YP/DP']
    order = P.groupby('Model').AUROC.mean().sort_values(ascending=False).index
    ozet = pd.DataFrame({c: P.groupby('Model')[c].mean().map('{:.3f}'.format) + ' ± ' +
                         P.groupby('Model')[c].std().map('{:.3f}'.format) for c in cols}).loc[order]
    line('R2.4 + R2.5 — MODEL KARŞILAŞTIRMASI (tekrar 1, kat ortalaması ± SS)')
    print(ozet.to_string()); save(ozet, 'R2_EK_ozet.csv', True)
    pooled = pd.DataFrame([{'Model': mm, 'AUROC (havuz)': roc_auc_score(y, p), 'AUPRC (havuz)': average_precision_score(y, p)}
                           for mm, p in oof.items()]).sort_values('AUROC (havuz)', ascending=False)
    raw = pd.DataFrame([{'Skor': nm, 'AUROC (ham skor)': roc_auc_score(y, sc), 'AUPRC (ham skor)': average_precision_score(y, sc),
                         'Ortalama (olay yok)': sc[y == 0].mean(), 'Ortalama (olay var)': sc[y == 1].mean()}
                        for nm, sc in scores.items()])
    print('\nHavuzlanmış OOF:\n' + pooled.round(4).to_string(index=False)); save(pooled, 'R2_EK_havuzlanmis.csv')
    print('\nHam skorlar (kalibrasyonsuz):\n' + raw.round(4).to_string(index=False)); save(raw, 'R2_EK_ham_skorlar.csv')
    comp_tbl = comp.groupby(y).mean().T.rename(columns={0: 'Olay yok (ort.)', 1: 'Olay var (ort.)'})
    save(comp_tbl, 'R2_EK_SOFA_bilesenleri.csv', True)
    save(eksik.rename('Oran').to_frame(), 'R2_EK_skor_eksiklik.csv', True)
    print('\nSOFA bileşenleri:\n' + comp_tbl.round(3).to_string()); print('\nEksik bileşen oranı:\n' + eksik.round(3).to_string())
    np.savez_compressed(os.path.join(R2EK_DIR, 'oof_R2_EK.npz'), **oof)   # hasta düzeyi: paylaşmayın
    _bs = globals().get('_r3_orig_bootstrap', bootstrap)
    pairs = [(mm, R2EK_REF, f'{R2EK_REF} − {mm}') for mm in oof if mm != R2EK_REF]
    pairs.append(('GRU TS+Statik', R2EK_GRUD, f'{R2EK_GRUD} − GRU TS+Statik'))
    _, comp_df, _ = _bs(y, oof, groups, pairs)
    line('R2.4 + R2.5 — Karşılaştırmalar (kümeli bootstrap, Holm)')
    print(comp_df.to_string(index=False)); save(comp_df, 'R2_EK_karsilastirmalar.csv')
    with open(os.path.join(R2EK_DIR, 'R2_EK_ayarlar.json'), 'w') as fh:
        json.dump({'tekrar': R4_REP + 1, 'kat': N_FOLDS, 'SEED': SEED, 'GRU-D gizli boyut': HIDDEN_DIM,
                   'SKB itemid': list(R2EK_SBP_ITEMIDS), 'FiO2 itemid': R2EK_FIO2_ITEMID,
                   'Bilirubin itemid': R2EK_BILI_ITEMID, 'İdrar için en az ölçümlü saat': R2EK_MIN_UO_SAAT,
                   'Not': 'SOFA yaklaşık: KV ≤1 (landmark öncesi vazopressör yok), solunum puanı ventilasyon '
                          'koşulu aranmadan PaO2/FiO2 ile; FiO2 yoksa %21. MEWS bilinç puanı GCS’den yaklaşık. '
                          'Eksik bileşen 0 puan.',
                   'Toplam süre (dk)': round((time.time() - t_all) / 60, 1),
                   'sürümler': {'torch': torch.__version__, 'numpy': np.__version__}}, fh, ensure_ascii=False, indent=2)
    print(f"\n[R2-EK] Tamamlandı ({(time.time() - t_all) / 60:.1f} dk). Çıktılar: '{R2EK_DIR}/' "
          "(oof_R2_EK.npz hasta düzeyidir, paylaşmayın).")


# [TAŞINDI → calistir.py] Çalıştırma bayrağı ve çağrı calistir.py içindedir:
# R2_EK_CALISTIR = True    # R2.4 GRU-D + R2.5 SOFA/MEWS
# if __name__ == '__main__' and R2_EK_CALISTIR:
    #     run_r2_ek()
