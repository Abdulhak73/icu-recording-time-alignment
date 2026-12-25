# ==============================================================================
# 07_degerlendirme_istatistik.py — Kalibrasyon, eşik seçimi, metrikler, bootstrap, alt grup ve duyarlılık
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.4.2 (Platt kalibrasyonu, eşik seçimi, ölçütler), 3.4.3 (kümeli bootstrap, Holm),
#                     3.4.4 (ölçütlerin tanımı); Tablo 4.4, 4.4b, 4.5, 4.6; Şekil 4.6
# Ürettiği çıktılar : — (tablolar 11_ana_akis.py içinde yazılır)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Not: bootstrap ve subgroup_table, 12_R3_hastalik_seyri.py içinde OOF kaydı için sarmalanır.
# ==============================================================================

# ------------------------------------------------------------------------------
# 7. DEĞERLENDİRME VE İSTATİSTİK
# ------------------------------------------------------------------------------
def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# Bölüm 3.4.2: Platt ölçekleme yalnızca iç doğrulama kümesinde uydurulur
def platt(val_score, y_val, test_score):
    lr = LogisticRegression(C=1e9, max_iter=1000).fit(val_score.reshape(-1, 1), y_val)
    return lr.predict_proba(val_score.reshape(-1, 1))[:, 1], lr.predict_proba(test_score.reshape(-1, 1))[:, 1]


# Bölüm 3.4.2: KARAR EŞİĞİ. Doğrulama kümesinde duyarlılığı >= TARGET_SENS yapan en yüksek eşik.
# Test katı eşik seçiminde kullanılmaz (Şekil 4.7, Tablo 4.4b).
def threshold_for_sensitivity(y, p, target=TARGET_SENS):
    o = np.argsort(-p, kind='stable')
    sens = np.cumsum(y[o] == 1) / max(1, (y == 1).sum())
    k = int(np.argmax(sens >= target)) if (sens >= target).any() else len(p) - 1
    return float(p[o][k])


# Tablo 4.4b: kat düzeyi ölçütler (AUROC, AUPRC, Brier, kalibrasyon, duyarlılık, ...)
def point_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    slope = LogisticRegression(C=1e9, max_iter=1000).fit(to_logit(p).reshape(-1, 1), y).coef_[0, 0]
    return {'AUROC': roc_auc_score(y, p), 'AUPRC': average_precision_score(y, p), 'Brier': brier_score_loss(y, p),
            'Kal. eğimi': float(slope), 'Kal. CITL': float(y.mean() - p.mean()), 'Eşik': thr,
            'Duyarlılık': tp / max(1, tp + fn), 'Özgüllük': tn / max(1, tn + fp),
            'PPD': tp / max(1, tp + fp), 'NPD': tn / max(1, tn + fn), 'F1': f1_score(y, pred, zero_division=0)}


def cluster_index(groups):
    d = {}
    for i, g in enumerate(groups):
        d.setdefault(g, []).append(i)
    return {k: np.asarray(v) for k, v in d.items()}


# Bölüm 3.4.3: Holm çoklu karşılaştırma düzeltmesi (Tablo 4.5)
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


# Bölüm 3.4.3: hasta (subject_id) düzeyinde kümeli bootstrap; Tablo 4.4 GA, Tablo 4.5, Şekil 4.3
def bootstrap(y, preds, groups, pairs, n_boot=N_BOOT):
    rng = np.random.default_rng(SEED)
    idx_by_g = cluster_index(groups)
    uniq = np.array(list(idx_by_g.keys()), dtype=object)
    boots = {m: {'AUROC': [], 'AUPRC': [], 'Brier': []} for m in preds}
    for _ in range(n_boot):
        ix = np.concatenate([idx_by_g[k] for k in rng.choice(uniq, len(uniq), replace=True)])
        if y[ix].min() == y[ix].max():
            continue
        for m, p in preds.items():
            boots[m]['AUROC'].append(roc_auc_score(y[ix], p[ix]))
            boots[m]['AUPRC'].append(average_precision_score(y[ix], p[ix]))
            boots[m]['Brier'].append(brier_score_loss(y[ix], p[ix]))
    ci = {}
    for m in preds:
        r = {}
        for k, v in boots[m].items():
            if len(v) == 0:
                r[f'{k} %95 GA'] = 'hesaplanamadı'
                continue
            lo, hi = np.percentile(v, [2.5, 97.5]); r[f'{k} %95 GA'] = f'{lo:.3f}–{hi:.3f}'
        ci[m] = r
    rows, diff_rows = [], []
    for a, b, lab in pairs:
        row, drow = {'Karşılaştırma': lab}, {'Karşılaştırma': lab}
        for met in ['AUROC', 'AUPRC']:
            d = np.array(boots[b][met]) - np.array(boots[a][met])
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[f'Δ{met} (%95 GA)'] = f'{d.mean():+.3f} ({lo:+.3f}, {hi:+.3f})'
            row[f'p ({met})'] = round(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 4)
            drow[f'{met}_mean'], drow[f'{met}_lo'], drow[f'{met}_hi'] = d.mean(), lo, hi
        rows.append(row); diff_rows.append(drow)
    comp = pd.DataFrame(rows)
    for met in ['AUROC', 'AUPRC']:
        comp[f'p Holm ({met})'] = np.round(holm(comp[f'p ({met})'].values), 4)
    return pd.DataFrame(ci).T, comp, pd.DataFrame(diff_rows)


# Şekil 4.6: alt grup analizi
def subgroup_table(samples, y, pred, groups, n_boot=SUBGROUP_BOOT):
    sg = {
        'Cinsiyet: Erkek': samples['is_male'].values == 1,
        'Cinsiyet: Kadın': samples['is_male'].values == 0,
        'Yaş ≥ 65': samples['age'].values >= 65,
        'Yaş < 65': samples['age'].values < 65,
        'KOAH öyküsü': samples['hx_copd'].values == 1,
        'KY öyküsü': samples['hx_hf'].values == 1,
        'ABH (KDIGO)': samples['aki_lm'].values == 1,
        'Klinik not var': samples['has_note'].values == 1,
        'Klinik not yok': samples['has_note'].values == 0,
        'DNR/DNI/CMO kararı yok': samples['limited_care_lm'].values == 0,
        'DNR/DNI/CMO kararı var': samples['limited_care_lm'].values == 1,
    }
    for L in LANDMARKS:
        sg[f'Landmark {L}. sa'] = samples['lm'].values == L
    rng = np.random.default_rng(SEED)
    rows = []
    for name, m in sg.items():
        m = np.asarray(m, bool)
        if m.sum() < 30 or len(np.unique(y[m])) < 2:
            continue
        idx = np.where(m)[0]
        cl = cluster_index(groups[idx]); keys = np.array(list(cl.keys()), dtype=object)
        au, ap = [], []
        for _ in range(n_boot):
            ix = idx[np.concatenate([cl[k] for k in rng.choice(keys, len(keys), replace=True)])]
            if y[ix].min() == y[ix].max():
                continue
            au.append(roc_auc_score(y[ix], pred[ix])); ap.append(average_precision_score(y[ix], pred[ix]))
        rows.append({'Alt grup': name, 'n': int(m.sum()), 'Pozitif': int(y[m].sum()), 'Prevalans': y[m].mean(),
                     'AUROC': roc_auc_score(y[m], pred[m]),
                     'AUROC_lo': np.percentile(au, 2.5), 'AUROC_hi': np.percentile(au, 97.5),
                     'AUPRC': average_precision_score(y[m], pred[m]),
                     'AUPRC_lo': np.percentile(ap, 2.5), 'AUPRC_hi': np.percentile(ap, 97.5)})
    return pd.DataFrame(rows)


# Tablo 4.6: duyarlılık analizleri (yeniden eğitim yok)
def sensitivity_table(samples, y, oof, models):
    """Eğitilmiş modellerin OOF tahminleri alt kümelerde ve alternatif sonuç tanımlarında değerlendirilir
    (yeniden eğitim yok; yeniden eğitim için OUTCOME_DEF / EXCLUDE_LIMITED_CARE kullanın)."""
    n = len(y)
    allm = np.ones(n, bool)
    vaso = samples.vaso_outcome.values.astype(int)
    death = samples.death_outcome.values.astype(int)
    hasn = samples.has_note.values > 0
    lim = samples.limited_care_lm.values > 0
    specs = [('Ana analiz (tüm kohort)', allm, y),
             ('Notu olan örnekler', hasn, y),
             ('Notu olmayan örnekler', ~hasn, y),
             ('Landmark öncesi DNR/DNI/CMO kararı yok', ~lim, y),
             ('Landmark öncesi DNR/DNI/CMO kararı var', lim, y),
             ('Sonuç: yalnız yeni vazopressör', allm, vaso),
             ('Sonuç: yalnız ölüm', allm, death)]
    rows = []
    for name, m, yy in specs:
        if m.sum() < 30 or len(np.unique(yy[m])) < 2:
            continue
        for mod in models:
            rows.append({'Analiz': name, 'Model': mod, 'n': int(m.sum()), 'Pozitif': int(yy[m].sum()),
                         'AUROC': np.mean([roc_auc_score(yy[m], oof[r][mod][m]) for r in range(N_REPEATS)]),
                         'AUPRC': np.mean([average_precision_score(yy[m], oof[r][mod][m])
                                           for r in range(N_REPEATS)])})
    return pd.DataFrame(rows), [s[0] for s in specs]
