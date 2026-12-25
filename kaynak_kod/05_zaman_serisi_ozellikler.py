# ==============================================================================
# 05_zaman_serisi_ozellikler.py — Saatlik ızgara, ölçüm maskesi, geçen süre, ön işleme ve LR özellikleri
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.2.1 (zaman serisi, maske, geçen süre), 3.2.2 (statik), 3.2.3 (kat içi PCA),
#                     3.3.3 (lojistik regresyon referansı)
# Ürettiği çıktılar : eksiklik_oranlari.csv — yazma işlemi 11_ana_akis.py içinde
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Sızıntı önlemi: doldurma medyanı, ölçekleyiciler ve PCA yalnızca eğitim katında (tr) öğrenilir.
# ==============================================================================

# ------------------------------------------------------------------------------
# 5. ZAMAN SERİSİ VE ÖZNİTELİKLER
# ------------------------------------------------------------------------------
# Yalnızca geçmişe doğru ileri taşıma (forward fill); gelecekten bilgi alınmaz
def _grid(raw, cap):
    N, T, F = raw.shape
    mask = (~np.isnan(raw)).astype(np.float32)
    delta = np.zeros((N, T, F), dtype=np.float32)
    last = np.full((N, F), -1.0)
    filled = raw.copy()
    for t in range(T):
        last = np.where(mask[:, t, :] > 0, t, last)
        delta[:, t, :] = np.where(last < 0, cap, np.minimum(t - last, cap)) / cap
        if t > 0:
            filled[:, t, :] = np.where(np.isnan(filled[:, t, :]), filled[:, t - 1, :], filled[:, t, :])
    u = DYN_COLS.index('urine_output')
    filled[:, :, u] = np.clip(np.nan_to_num(raw[:, :, u], nan=0.0), 0, None)
    fb = DYN_COLS.index('fluid_balance')
    filled[:, :, fb] = np.cumsum(np.nan_to_num(raw[:, :, fb], nan=0.0), axis=1)
    return filled, mask, delta


# Landmark öncesi erişilebilir kayıtlar (hr < L ve avail_hr < L), son WINDOW_H saat
def build_dynamic(ts_long, samples):
    n, F = len(samples), len(DYN_COLS)
    vals = np.full((n, WINDOW_H, F), np.nan)
    mask = np.zeros((n, WINDOW_H, F), dtype=np.float32)
    delta = np.zeros((n, WINDOW_H, F), dtype=np.float32)
    for L in LANDMARKS:
        pos = np.where(samples.lm.values == L)[0]
        if not len(pos):
            continue
        sids = samples.stay_id.values[pos]
        sub = ts_long[(ts_long.hr < L) & (ts_long.avail_hr < L) & ts_long.stay_id.isin(sids)]
        agg = sub.groupby(['stay_id', 'hr', 'feature']).val.mean().unstack('feature')
        full = pd.MultiIndex.from_product([sids, range(L)], names=['stay_id', 'hr'])
        raw = agg.reindex(full).reindex(columns=DYN_COLS).values.reshape(len(sids), L, F).astype(np.float64)
        f_, m_, d_ = _grid(raw, MAX_LM)
        vals[pos], mask[pos], delta[pos] = f_[:, L - WINDOW_H:], m_[:, L - WINDOW_H:], d_[:, L - WINDOW_H:]
    return vals, mask, delta


class DynPreprocessor:
    def fit(self, vals):
        flat = vals.reshape(-1, vals.shape[-1])
        med = np.nanmedian(flat, axis=0)
        self.median_ = np.where(np.isnan(med), 0.0, med)
        imp = np.where(np.isnan(flat), self.median_, flat)
        self.mean_, self.std_ = imp.mean(0), imp.std(0) + 1e-6
        return self

    def transform(self, vals, mask, delta):
        v = np.where(np.isnan(vals), self.median_[None, None, :], vals)
        v = (v - self.mean_) / self.std_
        return np.concatenate([v, mask, delta], axis=-1).astype(np.float32)


def prepare_text(tr, emb, note_idx, note_age):
    n = len(note_idx)
    Xt = np.zeros((n, MAX_NOTES, TEXT_PCA_DIM + 1), dtype=np.float32)
    tr_rows = np.unique(note_idx[tr][note_idx[tr] >= 0])
    if len(tr_rows) <= TEXT_PCA_DIM + 1:
        return Xt
    sc = StandardScaler().fit(emb[tr_rows])
    pca = PCA(n_components=TEXT_PCA_DIM, whiten=True, random_state=SEED).fit(sc.transform(emb[tr_rows]))
    red = pca.transform(sc.transform(emb)).astype(np.float32)
    valid = note_idx >= 0
    Xt[valid, :TEXT_PCA_DIM] = red[note_idx[valid]]
    Xt[valid, TEXT_PCA_DIM] = note_age[valid]
    return Xt


# Her dış katta yalnızca eğitim indeksleri (tr) ile uydurulur
def prepare_features(tr, vals, mask, delta, S_raw, emb, note_idx, note_age):
    pre = DynPreprocessor().fit(vals[tr])
    Xd = pre.transform(vals, mask, delta)
    Xs = S_raw.copy()
    sc_age = StandardScaler().fit(S_raw[tr][:, [0]])
    Xs[:, 0] = sc_age.transform(S_raw[:, [0]]).ravel()
    Xt = prepare_text(tr, emb, note_idx, note_age)
    return Xd, Xs.astype(np.float32), Xt


# Bölüm 3.3.3: lojistik regresyon için 24 saatlik özet istatistikler
def summary_features(vals, mask, S_raw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        last = vals[:, -1, :]
        mean = np.nanmean(vals, axis=1)
        mn = np.nanmin(vals, axis=1)
        mx = np.nanmax(vals, axis=1)
    frac = mask.mean(axis=1)
    return np.concatenate([last, mean, mn, mx, frac, S_raw], axis=1).astype(np.float64)


def fit_predict_lr(Z, tr, va, te):
    med = np.nanmedian(Z[tr], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Zi = np.where(np.isnan(Z), med, Z)
    sc = StandardScaler().fit(Zi[tr])
    lr = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Zi[tr]), YGLOBAL[tr])
    f = lambda ix: lr.decision_function(sc.transform(Zi[ix]))
    return f(va), f(te)


# main() / r4_prepare_data() içinde etiket vektörü ile doldurulur (fit_predict_lr kullanır)
YGLOBAL = None
