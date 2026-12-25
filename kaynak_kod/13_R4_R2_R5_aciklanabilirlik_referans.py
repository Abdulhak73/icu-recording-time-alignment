# ==============================================================================
# 13_R4_R2_R5_aciklanabilirlik_referans.py — R4 açıklanabilirlik doğrulaması, R2 referans modeller, R5.4 kalibrasyon
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 4.8 ve 4.10; Tablo 4.12, 4.13, 4.14, 4.18, 4.19; Şekil 4.13, 4.14, 4.17, 4.18, 4.19
# Ürettiği çıktılar : OUT_DIR/R4_R2_R5/ altındaki tüm CSV, PNG ve R4_ayarlar.json dosyaları
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Yeni eğitim gerektirir (yalnızca tekrar 1, ana analizle aynı 5 dış kat).
# ==============================================================================

# ==============================================================================
# 13. R4 + R2 + R5.4 — AÇIKLANABİLİRLİK DOĞRULAMASI, GÜÇLÜ REFERANS MODELLER, KALİBRASYON
# ==============================================================================
# Tek bir eğitim çalıştırması (yalnızca tekrar 1, 5 dış kat; ana analizle AYNI katlar):
#   R4.1/R4.2/R4.3 : Test katında modalite permütasyonu ve metnin çıkarılması → ΔAUROC/ΔAUPRC
#   R4.4           : Integrated Gradients için 4 farklı referans girdisi → modalite payları
#   R4.5           : Açıklamaların katlar arası ve rastgele tohumlar arası kararlılığı (Spearman)
#   R4.7/R4.8      : Değer / ölçüm maskesi / geçen süre atıf payları; yalnız-değer ve yalnız-örüntü modelleri
#   R2.1–R2.3      : XGBoost, LightGBM, MLP (lojistik regresyonla aynı özet özellikler, aynı katlar)
#   R5.4           : Platt kalibrasyonu öncesi ve sonrası Brier, kalibrasyon eğimi, CITL, ECE
# Kurallar: hiperparametreler sabittir; erken durdurma ve Platt yalnızca iç doğrulama kümesinde;
# test katı yalnızca değerlendirmede kullanılır. Kat kimlikleri de kaydedilir (sonraki analizler için).

import time
from scipy.stats import spearmanr

# [TAŞINDI → 00_ayarlar.py] R4_DIR = os.path.join(OUT_DIR, 'R4_R2_R5')
R4_REP = 0                          # yalnızca tekrar 1 (ana analizle aynı katlar)
R4_PERM_N = 10                      # permütasyon tekrar sayısı
R4_IG_N = 200                       # kat başına IG uygulanan test örneği
R4_IG_RAND_BASE = 3                 # "rastgele eğitim örneği" referansı için örnek sayısı
R4_SEEDS = [SEED, SEED + 1, SEED + 2]   # R4.5 tohum kararlılığı (yalnızca kat 1)
R4_DEEP = ['gru', 'lstm']           # permütasyon ve IG yapılan tam modeller


# [TEKRAR] main() içindeki veri hazırlığının aynısı (bilinçli; R4/R2-EK ayrı çalıştırılabilsin diye).
def r4_prepare_data():
    """main() içindeki veri hazırlığının aynısı (eğitim yok)."""
    global YGLOBAL
    os.makedirs(R4_DIR, exist_ok=True); set_seed(SEED)
    stat_cols = get_stat_cols()
    client = get_bq_client()
    samples, _, _ = apply_exclusions(load_cohort(client))
    stay_ids = np.unique(samples.stay_id.values)
    ts_long = load_timeseries(client, stay_ids)
    notes = load_notes(client, stay_ids)
    emb, note_idx, note_age, LN, note_lists, note_text = build_note_sequences(notes, samples)
    samples['has_note'] = (LN > 0).astype(np.float32)
    vals, mask, delta = build_dynamic(ts_long, samples)
    del ts_long; gc.collect()
    S_raw = samples[stat_cols].values.astype(np.float32)
    y = samples.label.values.astype(int)
    YGLOBAL = y
    groups = samples.subject_id.values
    Z_lr = summary_features(vals, mask, S_raw)
    return dict(samples=samples, stat_cols=stat_cols, emb=emb, note_idx=note_idx, note_age=note_age, LN=LN,
                vals=vals, mask=mask, delta=delta, S_raw=S_raw, y=y, groups=groups, Z_lr=Z_lr)


# Tablo 4.14 / Şekil 4.14: Brier, kalibrasyon eğimi, CITL, ECE.
# [BENZER İŞLEV] point_metrics ile kısmen örtüşür (ECE eklidir); sonuçları korumak için ayrı tutuldu.
def r4_cal_metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    slope = LogisticRegression(C=1e9, max_iter=1000).fit(to_logit(p).reshape(-1, 1), y).coef_[0, 0]
    bins = pd.qcut(p, 10, labels=False, duplicates='drop')
    ece = sum(np.abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins))
    return {'Brier': brier_score_loss(y, p), 'Kal. eğimi': float(slope), 'CITL': float(y.mean() - p.mean()),
            'ECE': float(ece), 'Maks. tahmin': float(p.max())}


# [BENZER İŞLEV] point_metrics'in eşik bölümüyle aynı hesaplar (+ YP/DP); ayrı tutuldu.
def r4_point(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    se = tp / max(tp + fn, 1); ppv = tp / max(tp + fp, 1)
    return {'Duyarlılık': se, 'Özgüllük': tn / max(tn + fp, 1), 'PPD': ppv,
            'F1': 2 * se * ppv / max(se + ppv, 1e-9), 'YP/DP': fp / max(tp, 1)}


# [BENZER İŞLEV] fit_predict_lr içindeki medyan doldurmanın aynısı (yalnızca eğitim katı medyanı).
def r4_impute(Z, tr):
    med = np.nanmedian(Z[tr], axis=0); med = np.where(np.isnan(med), 0.0, med)
    return np.where(np.isnan(Z), med, Z)


# Bölüm 3.3.3 ve Tablo 4.12: XGBoost, LightGBM, MLP, lojistik regresyon
def r4_fit_tabular(kind, Z, y, tr, va, te):
    """Sabit hiperparametreler; erken durdurma yalnızca va üzerinde. Ham skor döner (va, te)."""
    Zi = r4_impute(Z, tr)
    if kind == 'XGBoost':
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, eval_metric='aucpr',
                              early_stopping_rounds=100, random_state=SEED, n_jobs=-1, tree_method='hist')
        m.fit(Zi[tr], y[tr], eval_set=[(Zi[va], y[va])], verbose=False)
        f = lambda ix: m.predict_proba(Zi[ix])[:, 1]
    elif kind == 'LightGBM':
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=SEED, verbose=-1)
        m.fit(Zi[tr], y[tr], eval_set=[(Zi[va], y[va])], eval_metric='average_precision',  # yalnız iç doğrulama
              callbacks=[lgb.early_stopping(100, verbose=False)])
        f = lambda ix: m.predict_proba(Zi[ix])[:, 1]
    elif kind == 'MLP':
        from sklearn.neural_network import MLPClassifier
        sc = StandardScaler().fit(Zi[tr])
        # [TEKRAR] "warnings" 00_ayarlar.py'de zaten içe aktarılıyor; burada _w takma adıyla yeniden alınıyor.
        import copy, warnings as _w
        # sklearn'ün yerleşik erken durdurması doğruluğa bakar ve dengesiz veride erken çöker;
        # bu yüzden epok epok eğitilip iç doğrulama AUPRC'sine göre erken durdurulur.
        m = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=1,
                          warm_start=True, random_state=SEED)
        Xtr, Xva = sc.transform(Zi[tr]), sc.transform(Zi[va])
        best, best_m, wait = -1, None, 0
        with _w.catch_warnings():
            _w.simplefilter('ignore')
            for _ in range(300):
                m.fit(Xtr, y[tr])
                sc_va = average_precision_score(y[va], m.predict_proba(Xva)[:, 1])
                if sc_va > best + 1e-4:
                    best, best_m, wait = sc_va, copy.deepcopy(m), 0
                else:
                    wait += 1
                    if wait >= 15:
                        break
        f = lambda ix: best_m.predict_proba(sc.transform(Zi[ix]))[:, 1]
    elif kind == LR_NAME:
        sc = StandardScaler().fit(Zi[tr])
        m = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Zi[tr]), y[tr])
        f = lambda ix: m.predict_proba(sc.transform(Zi[ix]))[:, 1]
    return f(va), f(te)


def r4_auc_pair(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def r4_ig_modal(model, Xd, Xs, Xt, LN, base):
    A_d, A_s, A_t, dl, _, _ = compute_ig(model, Xd, Xs, Xt, LN, base)
    F = len(DYN_COLS)
    mod = pd.DataFrame({'Zaman serisi': np.abs(A_d.sum((1, 2))), 'Klinik notlar': np.abs(A_t.sum((1, 2))),
                        'Statik': np.abs(A_s.sum(1))})
    share = (mod.div(mod.sum(1) + 1e-12, axis=0).mean() * 100).to_dict()
    parts = {'Değer': np.abs(A_d[:, :, :F].sum(1)).sum(1).mean(),
             'Ölçüm maskesi': np.abs(A_d[:, :, F:2 * F].sum(1)).sum(1).mean(),
             'Geçen süre': np.abs(A_d[:, :, 2 * F:].sum(1)).sum(1).mean()}
    var_imp = np.abs(deep_variable_attr(A_d, A_s, A_t)).mean(0)
    return share, parts, var_imp, float(np.abs(dl).mean())


# Tablo 4.12 → R2_R4_8_ozet.csv, R2_havuzlanmis.csv | Tablo 4.13, Şekil 4.13 → R2_karsilastirmalar.csv
# Tablo 4.14, Şekil 4.14 → R5_4_kalibrasyon_ozet.csv | Tablo 4.18 → R4_3_permutasyon_ozet.csv
# Tablo 4.19, Şekil 4.18 → R4_4_ig_referanslari_ozet.csv | Şekil 4.19 → R4_5_degisken_onemleri.csv,
# R4_5_kararlilik.csv | Bölüm 4.10 → R4_7_deger_maske_sure_ozet.csv
# kat_kimlikleri_tekrar1.csv ve oof_R4_R2.npz hasta düzeyidir (paylaşmayın).
def run_r4_r2_r5():
    t_all = time.time()
    D = r4_prepare_data()
    y, groups, samples, LN = D['y'], D['groups'], D['samples'], D['LN']
    n = len(y); F = len(DYN_COLS)
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + R4_REP)
    folds = list(outer.split(np.zeros(n), y, groups))
    fold_id = np.empty(n, dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    samples[['stay_id', 'subject_id', 'lm', 'label']].assign(kat=fold_id + 1).to_csv(
        os.path.join(R4_DIR, 'kat_kimlikleri_tekrar1.csv'), index=False)

    perf, perm, igb, parts_rows, cal_rows, var_imp_rows, seed_rows = [], [], [], [], [], [], []
    oof = {}
    for k, (dev, te) in enumerate(folds):
        print(f'\n=== [R4/R2] Kat {k + 1}/{N_FOLDS} (test n={len(te)}, pozitif={y[te].sum()}) ===')
        inner = StratifiedGroupKFold(n_splits=INNER_VAL_FOLDS, shuffle=True, random_state=SEED + 100 * R4_REP + k)
        tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], groups[dev]))
        tr, va = dev[tr_rel], dev[va_rel]
        Xd, Xs, Xt = prepare_features(tr, D['vals'], D['mask'], D['delta'], D['S_raw'], D['emb'],
                                      D['note_idx'], D['note_age'])
        yf = y.astype(np.float32)

        def record(name, s_va, s_te, sec, is_logit):
            raw_va = 1 / (1 + np.exp(-s_va)) if is_logit else s_va
            raw_te = 1 / (1 + np.exp(-s_te)) if is_logit else s_te
            p_va, p_te = platt(to_logit(raw_va) if not is_logit else s_va, y[va],
                               to_logit(raw_te) if not is_logit else s_te)
            thr = threshold_for_sensitivity(y[va], p_va)
            au, ap = r4_auc_pair(y[te], p_te)
            perf.append({'Model': name, 'Kat': k + 1, 'AUROC': au, 'AUPRC': ap, 'Eğitim süresi (sn)': sec,
                         **r4_point(y[te], p_te, thr), **r4_cal_metrics(y[te], p_te)})
            for stage, p in (('Platt öncesi (ham)', raw_te), ('Platt sonrası', p_te)):
                cal_rows.append({'Model': name, 'Kat': k + 1, 'Aşama': stage, **r4_cal_metrics(y[te], p)})
            oof.setdefault(name, np.full(n, np.nan))[te] = p_te
            print(f'  {name:<34s} AUROC {au:.3f}  AUPRC {ap:.3f}  ({sec:.0f} sn)')

        # ---- R2: tablo modelleri ----
        for kind in (LR_NAME, 'XGBoost', 'LightGBM', 'MLP'):
            t0 = time.time()
            try:
                s_va, s_te = r4_fit_tabular(kind, D['Z_lr'], y, tr, va, te)
                record(kind, s_va, s_te, time.time() - t0, False)
            except ImportError as e:
                print(f'  {kind} atlandı (kütüphane yok: {e}). Colab: !pip install -q xgboost lightgbm')

        # ---- R4.8: değer / örüntü ayrıştırma (GRU TS+Statik) ----
        for nm, sl in (('GRU TS+Statik', slice(None)), ('GRU TS+Statik (yalnız değer)', slice(0, F)),
                       ('GRU TS+Statik (yalnız ölçüm örüntüsü)', slice(F, 3 * F))):
            t0 = time.time()
            Xd_s = np.ascontiguousarray(Xd[:, :, sl])
            mdl = train_rnn('gru', True, True, 'none', (Xd_s, Xs, Xt, LN, yf), tr, va, SEED + 1000 * R4_REP + k)
            record(nm, predict_logits(mdl, Xd_s[va], Xs[va], Xt[va], LN[va]),
                   predict_logits(mdl, Xd_s[te], Xs[te], Xt[te], LN[te]), time.time() - t0, True)
            del mdl

        # ---- Tam modeller: permütasyon + IG ----
        rng = np.random.default_rng(SEED + k)
        sel = np.sort(rng.choice(te, min(R4_IG_N, len(te)), replace=False))
        for rnn in R4_DEEP:
            nm = f'{rnn.upper()} TS+Statik+Not(sıralı)'
            seeds = R4_SEEDS if (k == 0 and rnn == 'gru') else [SEED + 1000 * R4_REP + k]
            for si, sd in enumerate(seeds):
                t0 = time.time()
                mdl = train_rnn(rnn, True, True, 'seq', (Xd, Xs, Xt, LN, yf), tr, va, sd)
                sec = time.time() - t0
                base_te = predict_logits(mdl, Xd[te], Xs[te], Xt[te], LN[te])
                if si == 0:
                    record(nm, predict_logits(mdl, Xd[va], Xs[va], Xt[va], LN[va]), base_te, sec, True)
                    # R4.2 / R4.3: permütasyon ve metnin çıkarılması
                    au0, ap0 = r4_auc_pair(y[te], base_te)
                    for target in ('Klinik notlar', 'Zaman serisi', 'Statik'):
                        for r in range(R4_PERM_N):
                            pi = te[rng.permutation(len(te))]
                            d_, s_, t_, l_ = Xd[te], Xs[te], Xt[te], LN[te]
                            if target == 'Klinik notlar':
                                t_, l_ = Xt[pi], LN[pi]
                            elif target == 'Zaman serisi':
                                d_ = Xd[pi]
                            else:
                                s_ = Xs[pi]
                            au, ap = r4_auc_pair(y[te], predict_logits(mdl, d_, s_, t_, l_))
                            perm.append({'Model': nm, 'Kat': k + 1, 'İşlem': f'Permütasyon: {target}', 'Tekrar': r + 1,
                                         'ΔAUROC': au - au0, 'ΔAUPRC': ap - ap0})
                    au, ap = r4_auc_pair(y[te], predict_logits(mdl, Xd[te], Xs[te], np.zeros_like(Xt[te]),
                                                               np.zeros_like(LN[te])))
                    perm.append({'Model': nm, 'Kat': k + 1, 'İşlem': 'Metin çıkarıldı (not yok)', 'Tekrar': 1,
                                 'ΔAUROC': au - au0, 'ΔAUPRC': ap - ap0})
                    # R4.4: IG referansları
                    mu_d = Xd[tr].mean((0, 1), keepdims=True).repeat(WINDOW_H, axis=1)
                    mu_s = Xs[tr].mean(0, keepdims=True)
                    z_t = np.zeros((1,) + Xt.shape[1:], np.float32)
                    mu_t = Xt[tr][LN[tr] > 0].mean(0, keepdims=True)
                    bases = {'Ana (eğitim ortalaması, metin=0)': (mu_d, mu_s, z_t),
                             'Tümü sıfır': (np.zeros_like(mu_d), np.zeros_like(mu_s), z_t),
                             'Eğitim ortalaması (metin dahil)': (mu_d, mu_s, mu_t)}
                    for bname, base in bases.items():
                        sh, pa, vi, dl = r4_ig_modal(mdl, Xd[sel], Xs[sel], Xt[sel], LN[sel], base)
                        igb.append({'Model': nm, 'Kat': k + 1, 'Referans': bname, **sh, 'Ort. |yakınsama hatası|': dl})
                        if bname.startswith('Ana'):
                            parts_rows.append({'Model': nm, 'Kat': k + 1, **pa})
                            var_imp_rows.append({'Model': nm, 'Kat': k + 1, 'Tohum': sd, 'imp': vi})
                    rb = []
                    for j in rng.choice(tr, R4_IG_RAND_BASE, replace=False):
                        sh, _, _, _ = r4_ig_modal(mdl, Xd[sel], Xs[sel], Xt[sel], LN[sel],
                                                  (Xd[j:j + 1], Xs[j:j + 1], Xt[j:j + 1]))
                        rb.append(sh)
                    igb.append({'Model': nm, 'Kat': k + 1, 'Referans': f'Rastgele eğitim örneği (ort. {R4_IG_RAND_BASE})',
                                **pd.DataFrame(rb).mean().to_dict(), 'Ort. |yakınsama hatası|': np.nan})
                else:
                    # R4.5: aynı kat, farklı tohum
                    au, ap = r4_auc_pair(y[te], base_te)
                    _, _, vi, _ = r4_ig_modal(mdl, Xd[sel], Xs[sel], Xt[sel], LN[sel],
                                              (Xd[tr].mean((0, 1), keepdims=True).repeat(WINDOW_H, axis=1),
                                               Xs[tr].mean(0, keepdims=True), np.zeros((1,) + Xt.shape[1:], np.float32)))
                    var_imp_rows.append({'Model': nm, 'Kat': k + 1, 'Tohum': sd, 'imp': vi})
                    seed_rows.append({'Model': nm, 'Tohum': sd, 'AUROC': au, 'AUPRC': ap})
                del mdl
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        del Xd, Xs, Xt; gc.collect()

    # ---------------- Tablolar ----------------
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    save = lambda df, nm: df.to_csv(os.path.join(R4_DIR, nm), index=False)
    line = lambda t: print('\n' + '=' * 110 + f'\n{t}\n' + '=' * 110)
    fmt = lambda g, cols: pd.DataFrame({c: g[c].mean().map('{:.3f}'.format) + ' ± ' + g[c].std().map('{:.3f}'.format)
                                        for c in cols})

    P = pd.DataFrame(perf); save(P, 'R2_R4_8_kat_sonuclari.csv')
    line('R2 + R4.8 — MODEL KARŞILAŞTIRMASI (tekrar 1, kat ortalaması ± SS)')
    cols = ['AUROC', 'AUPRC', 'Brier', 'Kal. eğimi', 'Duyarlılık', 'Özgüllük', 'PPD', 'F1', 'YP/DP', 'Eğitim süresi (sn)']
    t = fmt(P.groupby('Model'), cols).loc[P.groupby('Model').AUROC.mean().sort_values(ascending=False).index]
    print(t.to_string()); t.to_csv(os.path.join(R4_DIR, 'R2_R4_8_ozet.csv'))
    pooled = pd.DataFrame([{'Model': m, 'AUROC (havuz)': roc_auc_score(y, p), 'AUPRC (havuz)': average_precision_score(y, p)}
                           for m, p in oof.items() if not np.isnan(p).any()]).sort_values('AUROC (havuz)', ascending=False)
    print('\nHavuzlanmış OOF:\n' + pooled.round(4).to_string(index=False)); save(pooled, 'R2_havuzlanmis.csv')
    np.savez_compressed(os.path.join(R4_DIR, 'oof_R4_R2.npz'), **oof)

    ref = 'GRU TS+Statik+Not(sıralı)'
    if ref in oof:
        comps = [(m, ref, f'{ref} − {m}') for m in oof if m != ref]
        _bs = globals().get('_r3_orig_bootstrap', bootstrap)   # R3 sarmalayıcısı OOF dosyasının üzerine yazmasın
        _, comp_df, _ = _bs(y, oof, groups, comps)
        line(f'R2 — {ref} ile karşılaştırmalar (kümeli bootstrap, Holm)')
        print(comp_df.to_string(index=False)); save(comp_df, 'R2_karsilastirmalar.csv')

    Q = pd.DataFrame(perm); save(Q, 'R4_3_permutasyon_ham.csv')
    line('R4.2 / R4.3 — PERMÜTASYON VE METNİN ÇIKARILMASI (test katında; negatif = performans kaybı)')
    qs = Q.groupby(['Model', 'İşlem'])[['ΔAUROC', 'ΔAUPRC']].agg(['mean', 'std', 'min', 'max']).round(4)
    print(qs.to_string()); qs.to_csv(os.path.join(R4_DIR, 'R4_3_permutasyon_ozet.csv'))

    B = pd.DataFrame(igb); save(B, 'R4_4_ig_referanslari_ham.csv')
    line('R4.1 / R4.4 — IG MODALİTE PAYLARI (%) REFERANS GİRDİYE GÖRE')
    bs = B.groupby(['Model', 'Referans'])[['Zaman serisi', 'Klinik notlar', 'Statik']].agg(['mean', 'std']).round(2)
    print(bs.to_string()); bs.to_csv(os.path.join(R4_DIR, 'R4_4_ig_referanslari_ozet.csv'))

    A = pd.DataFrame(parts_rows); save(A, 'R4_7_deger_maske_sure_ham.csv')
    A[['Değer', 'Ölçüm maskesi', 'Geçen süre']] = A[['Değer', 'Ölçüm maskesi', 'Geçen süre']].div(
        A[['Değer', 'Ölçüm maskesi', 'Geçen süre']].sum(1), axis=0) * 100
    line('R4.7 — ZAMAN SERİSİ ATFININ BİLEŞENLERİ (%; ana referans)')
    a7 = A.groupby('Model')[['Değer', 'Ölçüm maskesi', 'Geçen süre']].agg(['mean', 'std']).round(2)
    print(a7.to_string()); a7.to_csv(os.path.join(R4_DIR, 'R4_7_deger_maske_sure_ozet.csv'))

    line('R4.5 — AÇIKLAMA KARARLILIĞI (değişken önem sıralaması, Spearman ρ)')
    V = pd.DataFrame(var_imp_rows)
    stab = []
    for m, g in V.groupby('Model'):
        main_seed = g.drop_duplicates('Kat')          # her katın ilk (ana) tohumu
        imps = np.vstack(main_seed.imp.values)
        rho = [spearmanr(imps[i], imps[j]).correlation for i in range(len(imps)) for j in range(i + 1, len(imps))]
        stab.append({'Model': m, 'Karşılaştırma': 'Katlar arası', 'Çift': len(rho),
                     'ρ ortalama': np.mean(rho), 'ρ min': np.min(rho)})
        gs = g[g.Kat == 1]
        if len(gs) > 1:
            imps = np.vstack(gs.imp.values)
            rho = [spearmanr(imps[i], imps[j]).correlation for i in range(len(imps)) for j in range(i + 1, len(imps))]
            stab.append({'Model': m, 'Karşılaştırma': 'Tohumlar arası (kat 1)', 'Çift': len(rho),
                         'ρ ortalama': np.mean(rho), 'ρ min': np.min(rho)})
    stab = pd.DataFrame(stab); print(stab.round(3).to_string(index=False)); save(stab, 'R4_5_kararlilik.csv')
    labels = [DYN_LABELS[c] for c in DYN_COLS] + [STAT_LABELS[c] for c in D['stat_cols']] + ['Klinik notlar (ClinicalBERT)']
    imp_tab = pd.DataFrame({f'{r.Model} | kat {r.Kat} | tohum {r.Tohum}': r.imp for r in V.itertuples()}, index=labels)
    imp_tab.to_csv(os.path.join(R4_DIR, 'R4_5_degisken_onemleri.csv'))
    if seed_rows:
        sr = pd.DataFrame(seed_rows); print('\nTohumlar arası performans (kat 1):\n' + sr.round(4).to_string(index=False))
        save(sr, 'R4_5_tohum_performans.csv')

    C = pd.DataFrame(cal_rows); save(C, 'R5_4_kalibrasyon_ham.csv')
    line('R5.4 — PLATT KALİBRASYONU ÖNCESİ VE SONRASI (test katı, kat ortalaması)')
    c4 = C.groupby(['Model', 'Aşama'])[['Brier', 'Kal. eğimi', 'CITL', 'ECE', 'Maks. tahmin']].mean().round(4)
    print(c4.to_string()); c4.to_csv(os.path.join(R4_DIR, 'R5_4_kalibrasyon_ozet.csv'))

    # Grafik: permütasyon
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=Q, x='ΔAUROC', y='İşlem', hue='Model', ax=ax)
    ax.axvline(0, color='k', lw=0.8); ax.set_title('R4.3 — Test katında modalite permütasyonu: ΔAUROC', fontweight='bold')
    plt.tight_layout(); plt.savefig(os.path.join(R4_DIR, 'R4_3_permutasyon.png'), dpi=300); plt.show()

    with open(os.path.join(R4_DIR, 'R4_ayarlar.json'), 'w', encoding='utf-8') as fh:
        json.dump({'R4_REP': R4_REP, 'R4_PERM_N': R4_PERM_N, 'R4_IG_N': R4_IG_N, 'R4_IG_RAND_BASE': R4_IG_RAND_BASE,
                   'R4_SEEDS': R4_SEEDS, 'R4_DEEP': R4_DEEP, 'SEED': SEED,
                   'surumler': {'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
                                'sklearn': __import__('sklearn').__version__}}, fh, ensure_ascii=False, indent=2)
    try:
        run_r4_grafikler()
    except Exception as e:
        print(f'  [Grafikler] Hata: {e}')
    print(f"\nR4 / R2 / R5.4 tamamlandı ({(time.time() - t_all) / 60:.1f} dk). Çıktılar '{R4_DIR}/' klasöründe.")
    print('Not: Özellik atıfları nedensel klinik etkiler değildir.')
