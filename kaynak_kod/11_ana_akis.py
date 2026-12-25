# ==============================================================================
# 11_ana_akis.py — Ana analiz: veri, tekrarlı hasta-gruplu çapraz doğrulama, tablolar, grafikler, XAI
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.4.1 (eğitim stratejisi) ve Bölüm 4.1–4.5:
#                     Tablo 4.1, 4.2, 4.3, 4.3b, 4.4, 4.4b, 4.5, 4.6, 4.9; Şekil 4.1–4.11d
# Ürettiği çıktılar : kohort_akisi.csv (T4.1), sonuc_dagilimi.csv (T4.2), not_kapsami.csv (T4.3),
#                     kod_durumu_sonuc.csv (T4.3b), ozet_havuzlanmis_oof.csv (T4.4), kat_sonuclari.csv ve
#                     ozet_kat_ortalama.csv (T4.4b, T4.9), karsilastirmalar_bootstrap.csv (T4.5),
#                     duyarlilik_analizleri.csv (T4.6), landmark_sonuclari.csv (Ş4.5), alt_grup_sonuclari.csv (Ş4.6),
#                     eksiklik_oranlari.csv, ayarlar.json, tüm 01–10 grafikleri ve SHAP çıktıları;
#                     ayrıca R3 sarmalayıcıları sayesinde oof_tahminleri.npz ve oof_ornekler.csv (hasta düzeyi)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Sızıntı önlemleri bu fonksiyonda: dış kat hasta-gruplu (StratifiedGroupKFold, subject_id),
# iç doğrulama yalnızca geliştirme kümesinden; Platt, eşik ve erken durdurma yalnızca iç
# doğrulama kümesinde; test katı yalnızca değerlendirmede kullanılır.
# Uyarı: ayarlar.json, PROJECT_ID dahil tüm büyük harfli ayarları yazar; paylaşmadan önce kontrol edin.
# ==============================================================================

# ------------------------------------------------------------------------------
# 12. ANA AKIŞ
# ------------------------------------------------------------------------------
def main():
    global YGLOBAL
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    stat_cols = get_stat_cols()
    print(f'Cihaz: {DEVICE} | Landmark: {LANDMARKS} | ClinicalBERT: {BERT_MODEL_NAME} | '
          f'Sonuç: {OUTCOME_DEF} | DNR/CMO dışlama: {EXCLUDE_LIMITED_CARE}')

    # --- Veri ---
    client = get_bq_client()
    print('Kohort sorgusu çalışıyor...')
    samples, flow, outcome = apply_exclusions(load_cohort(client))
    if samples.empty:
        raise RuntimeError('Dışlama ölçütlerinden sonra kohort boş kaldı; SQL ve kohort ayarlarını kontrol edin.')
    if samples['label'].nunique() < 2:
        raise RuntimeError('Kohortta yalnızca tek sonuç sınıfı var; sınıflandırma eğitimi yapılamaz.')
    print('\nKOHORT AKIŞI:\n' + flow.to_string(index=False))
    print('\nSONUÇ DAĞILIMI:\n' + outcome.round(4).to_string())
    flow.to_csv(os.path.join(OUT_DIR, 'kohort_akisi.csv'), index=False)
    outcome.to_csv(os.path.join(OUT_DIR, 'sonuc_dagilimi.csv'))

    print('\nLANDMARK ÖNCESİ SON KOD DURUMU (ilk 15):')
    print(samples.code_status_lm.fillna('(kayıt yok)').value_counts().head(15).to_string())
    lc = samples.groupby(samples.limited_care_lm.map({0: 'DNR/DNI/CMO yok', 1: 'DNR/DNI/CMO var'})).agg(
        Örnek=('label', 'size'), Pozitif=('label', 'sum'), Prevalans=('label', 'mean'),
        Ölüm=('death_outcome', 'sum'), Vazopressör=('vaso_outcome', 'sum'))
    print('\nKOD DURUMU × SONUÇ:\n' + lc.round(3).to_string())
    # Tablo 4.3b
    lc.to_csv(os.path.join(OUT_DIR, 'kod_durumu_sonuc.csv'))

    stay_ids = np.unique(samples.stay_id.values)
    print('\nZaman serisi ve radyoloji raporları çekiliyor...')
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
    n = len(samples)
    Z_lr = summary_features(vals, mask, S_raw)

    cov = note_coverage_table(samples, LN, y)
    print('\nKLİNİK NOT KAPSAMI (radyoloji raporları):\n' + cov.to_string(index=False))
    cov.to_csv(os.path.join(OUT_DIR, 'not_kapsami.csv'), index=False)
    miss = pd.Series(1 - mask.mean((0, 1)), index=[DYN_LABELS[c] for c in DYN_COLS]).round(3)
    print('\nSaatlik eksiklik oranı:\n' + miss.to_string())
    miss.to_csv(os.path.join(OUT_DIR, 'eksiklik_oranlari.csv'))

    all_models = model_names() + [LR_NAME]
    seq_models = [f'{r.upper()} TS+Statik+Not(sıralı)' for r in RNN_TYPES]
    oof = {rep: {m: np.full(n, np.nan) for m in all_models} for rep in range(N_REPEATS)}
    oof_thr = {m: np.full(n, np.nan) for m in all_models}
    # [DÜZELTME] Bölüm 4.6: her hedef duyarlılık için kat içi doğrulama eşiği
    # (test örneğinin ait olduğu katın iç doğrulama kümesinden) ve dış kat kimlikleri.
    esik_kat = {rep: {(m, t): np.full(n, np.nan) for m in all_models for t in R5_HEDEFLER}
                for rep in range(N_REPEATS)}
    kat_id = {rep: np.full(n, -1, dtype=np.int64) for rep in range(N_REPEATS)}
    fold_rows = []
    xai = {m: {k: [] for k in ['idx', 'A_d', 'A_s', 'A_t', 'delta', 'logit', 'base']} for m in seq_models}
    fold_store = []
    train_history = None

    # --- Tekrarlı, hasta-gruplu çapraz doğrulama ---
    # Bölüm 3.4.1: 2 tekrar × 5 dış kat; iç bölünme yalnızca geliştirme kümesinden (dev)
    for rep in range(N_REPEATS):
        outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + rep)
        for fold, (dev, te) in enumerate(outer.split(np.zeros(n), y, groups)):
            print(f'\n=== Tekrar {rep + 1}/{N_REPEATS} | Kat {fold + 1}/{N_FOLDS} '
                  f'(test n={len(te)}, pozitif={y[te].sum()}) ===')
            inner = StratifiedGroupKFold(n_splits=INNER_VAL_FOLDS, shuffle=True, random_state=SEED + 100 * rep + fold)
            tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], groups[dev]))
            tr, va = dev[tr_rel], dev[va_rel]
            kat_id[rep][te] = fold
            Xd, Xs, Xt = prepare_features(tr, vals, mask, delta, S_raw, emb, note_idx, note_age)
            data = (Xd, Xs, Xt, LN, y.astype(np.float32))

            scores, deep_models = {}, {}
            scores[LR_NAME] = fit_predict_lr(Z_lr, tr, va, te)
            for rnn in RNN_TYPES:
                for abl, (ut, us, tm) in ABLATIONS.items():
                    nm = f'{rnn.upper()} {abl}'
                    seed = SEED + 1000 * rep + fold
                    if rep == 0 and fold == 0 and nm == HISTORY_MODEL:
                        mdl, train_history = train_rnn(rnn, ut, us, tm, data, tr, va, seed, record_history=True)
                    else:
                        mdl = train_rnn(rnn, ut, us, tm, data, tr, va, seed)
                    scores[nm] = (predict_logits(mdl, Xd[va], Xs[va], Xt[va], LN[va]),
                                  predict_logits(mdl, Xd[te], Xs[te], Xt[te], LN[te]))
                    if nm in seq_models:
                        deep_models[nm] = mdl
                    print(f'  {nm:<32s} test AUROC {roc_auc_score(y[te], scores[nm][1]):.3f}')
            print(f'  {LR_NAME:<32s} test AUROC {roc_auc_score(y[te], scores[LR_NAME][1]):.3f}')

            if rep == 0:
                fold_store.append({'tr': tr, 'te': te,
                                   'states': {nm: {k: v.detach().cpu().clone()
                                                   for k, v in deep_models[nm].state_dict().items()}
                                              for nm in seq_models}})

            for nm, (sv, st) in scores.items():
                p_va, p_te = platt(sv, y[va], st)
                # Bölüm 3.4.2: eşik iç doğrulama kümesinden (test katı kullanılmaz)
                thr = threshold_for_sensitivity(y[va], p_va)
                for t in R5_HEDEFLER:   # Bölüm 4.6: aynı iç doğrulama kümesinden, farklı hedefler
                    esik_kat[rep][(nm, t)][te] = threshold_for_sensitivity(y[va], p_va, target=t)
                oof[rep][nm][te] = p_te
                if rep == 0:
                    oof_thr[nm][te] = thr
                r = point_metrics(y[te], p_te, thr); r.update({'Tekrar': rep + 1, 'Kat': fold + 1, 'Model': nm})
                fold_rows.append(r)

            if rep == 0:
                rng = np.random.default_rng(SEED + fold)
                sel = np.sort(rng.choice(te, min(XAI_PER_FOLD, len(te)), replace=False))
                base = (Xd[tr].mean((0, 1), keepdims=True).repeat(WINDOW_H, axis=1),
                        Xs[tr].mean(0, keepdims=True), np.zeros((1,) + Xt.shape[1:], dtype=np.float32))
                for nm in seq_models:
                    A_d, A_s, A_t, dl, lg, bs = compute_ig(deep_models[nm], Xd[sel], Xs[sel], Xt[sel], LN[sel], base)
                    for key, val in zip(['idx', 'A_d', 'A_s', 'A_t', 'delta', 'logit', 'base'],
                                        [sel, A_d, A_s, A_t, dl, lg, bs]):
                        xai[nm][key].append(val)
            del deep_models, Xd, Xs, Xt, data; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # [DÜZELTME] Kat içi doğrulama eşiklerini R5 (Bölüm 4.6) için kaydet
    esik_flat = {f'rep{r}||{m}||{t}': v.astype(np.float32) for r, d in esik_kat.items() for (m, t), v in d.items()}
    esik_flat.update({f'rep{r}||kat': v for r, v in kat_id.items()})
    np.savez_compressed(R5_ESIK_DOSYASI, **esik_flat)
    print(f'  [R5] Kat içi doğrulama eşikleri kaydedildi: {R5_ESIK_DOSYASI}')

    # --- Sonuç tabloları ---
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(os.path.join(OUT_DIR, 'kat_sonuclari.csv'), index=False)
    mcols = ['AUROC', 'AUPRC', 'Brier', 'Kal. eğimi', 'Duyarlılık', 'Özgüllük', 'PPD', 'NPD', 'F1']
    summ = fold_df.groupby('Model')[mcols].agg(['mean', 'std'])
    # Tablo 4.4b ve Tablo 4.9 → ozet_kat_ortalama.csv
    fmt = pd.DataFrame({c: summ[c]['mean'].map('{:.3f}'.format) + ' ± ' + summ[c]['std'].map('{:.3f}'.format)
                        for c in mcols}).loc[summ['AUROC']['mean'].sort_values(ascending=False).index]
    print('\n' + '=' * 110 + '\nKAT DÜZEYİ SONUÇLAR (ortalama ± SS):\n' + '=' * 110)
    print(fmt.to_string()); fmt.to_csv(os.path.join(OUT_DIR, 'ozet_kat_ortalama.csv'))

    pooled = pd.DataFrame([{'Model': m, 'Tekrar': rep + 1, 'AUROC': roc_auc_score(y, oof[rep][m]),
                            'AUPRC': average_precision_score(y, oof[rep][m]), 'Brier': brier_score_loss(y, oof[rep][m])}
                           for rep in range(N_REPEATS) for m in all_models])
    pooled_mean = pooled.groupby('Model')[['AUROC', 'AUPRC', 'Brier']].mean()

    pairs = []
    for R in RNN_TYPES:
        R = R.upper()
        pairs += [(f'{R} TS', f'{R} TS+Statik', f'{R}: statik ekleme'),
                  (f'{R} TS+Statik', f'{R} TS+Statik+Not(ort)', f'{R}: ClinicalBERT (ortalama) ekleme'),
                  (f'{R} TS+Statik', f'{R} TS+Statik+Not(sıralı)', f'{R}: ClinicalBERT (sıralı) ekleme'),
                  (f'{R} TS+Statik+Not(ort)', f'{R} TS+Statik+Not(sıralı)', f'{R}: sıralı vs ortalama not'),
                  (f'{R} Yalnız Not(sıralı)', f'{R} TS+Statik+Not(sıralı)', f'{R}: tam model vs yalnız not'),
                  (LR_NAME, f'{R} TS+Statik+Not(sıralı)', f'{R}: tam model vs lojistik regresyon')]
    if len(RNN_TYPES) == 2:
        a, b = [f'{r.upper()} TS+Statik+Not(sıralı)' for r in RNN_TYPES]
        pairs.append((a, b, f'{RNN_TYPES[1].upper()} vs {RNN_TYPES[0].upper()} (tam model)'))

    # Tablo 4.4 (GA) ve Tablo 4.5; R3 sarmalayıcısı burada tekrar 1 OOF'unu diske yazar
    ci, comp_df, diff_df = bootstrap(y, {m: oof[0][m] for m in all_models}, groups, pairs)
    pooled_tbl = pooled_mean.join(ci).sort_values('AUROC', ascending=False)
    print('\nHAVUZLANMIŞ OOF (tekrar ortalaması) + %95 GA:\n' + pooled_tbl.round(4).to_string())
    pooled_tbl.to_csv(os.path.join(OUT_DIR, 'ozet_havuzlanmis_oof.csv'))
    print('\nKARŞILAŞTIRMALAR (kümeli bootstrap, tekrar 1 OOF; Holm düzeltmeli p):\n' + comp_df.to_string(index=False))
    comp_df.to_csv(os.path.join(OUT_DIR, 'karsilastirmalar_bootstrap.csv'), index=False)

    lm_rows = []
    for L in LANDMARKS:
        s = samples.lm.values == L
        if len(np.unique(y[s])) < 2:
            continue
        for m in all_models:
            lm_rows.append({'Landmark': f'{L}. sa', 'Model': m, 'n': int(s.sum()), 'Prevalans': y[s].mean(),
                            'AUROC': np.mean([roc_auc_score(y[s], oof[r][m][s]) for r in range(N_REPEATS)]),
                            'AUPRC': np.mean([average_precision_score(y[s], oof[r][m][s]) for r in range(N_REPEATS)])})
    lm_df = pd.DataFrame(lm_rows)
    lm_df.to_csv(os.path.join(OUT_DIR, 'landmark_sonuclari.csv'), index=False)

    best_m = max(seq_models, key=lambda m: pooled_mean.loc[m, 'AUROC'])
    p0, thr0 = oof[0][best_m], oof_thr[best_m]
    print(f'\nEn iyi tam model (havuzlanmış AUROC): {best_m}')

    # --- Grafikler ---
    print('\nGrafikler üretiliyor...')
    curve_models = [LR_NAME] + [f'{r.upper()} {a}' for r in RNN_TYPES
                                for a in ('TS+Statik', 'TS+Statik+Not(sıralı)')]
    plot_curves(y, {m: oof[0][m] for m in curve_models}, os.path.join(OUT_DIR, '01_roc_pr_kalibrasyon.png'))
    plot_decision_curve(y, {m: oof[0][m] for m in curve_models}, os.path.join(OUT_DIR, '02_dca_klinik_fayda.png'))
    lm_models = [LR_NAME] + [f'{r.upper()} {a}' for r in RNN_TYPES
                             for a in ('Yalnız Not(sıralı)', 'TS', 'TS+Statik+Not(sıralı)')]
    if not lm_df.empty:
        plot_landmark_performance(lm_df[lm_df['Model'].isin(lm_models)],
                                  os.path.join(OUT_DIR, '03_landmark_performans.png'))
    plot_ablation_forest(diff_df, os.path.join(OUT_DIR, '04_ablasyon_orman_grafigi.png'))
    if train_history is not None:
        plot_learning_curves(train_history, HISTORY_MODEL, os.path.join(OUT_DIR, '05_ogrenme_egrileri.png'))

    sg_df = subgroup_table(samples, y, p0, groups)
    sg_df.to_csv(os.path.join(OUT_DIR, 'alt_grup_sonuclari.csv'), index=False)
    if not sg_df.empty:
        plot_subgroup_forest(sg_df, {'AUROC': roc_auc_score(y, p0), 'AUPRC': average_precision_score(y, p0)},
                             best_m, os.path.join(OUT_DIR, '06_alt_grup_orman_grafigi.png'))

    plot_risk_trajectories(samples, y, p0, best_m, os.path.join(OUT_DIR, '07_landmark_risk_seyri.png'))
    det_sid, st_sid = pick_trajectory_stays(samples, y, p0)
    plot_patient_trajectory(det_sid, 'Kötüleşen hasta: landmark risk seyri ve klinik gidiş', samples, vals, mask,
                            y, p0, thr0, LN, os.path.join(OUT_DIR, '08a_bireysel_seyir_kotulesen.png'))
    plot_patient_trajectory(st_sid, 'Stabil hasta: landmark risk seyri ve klinik gidiş', samples, vals, mask,
                            y, p0, thr0, LN, os.path.join(OUT_DIR, '08b_bireysel_seyir_stabil.png'))
    plot_confusion(y, p0, thr0, best_m, os.path.join(OUT_DIR, '09_karmasiklik_matrisi.png'))

    # --- Duyarlılık analizleri ---
    sens_models = [LR_NAME] + [f'{r.upper()} {a}' for r in RNN_TYPES
                               for a in ('Yalnız Not(sıralı)', 'TS+Statik', 'TS+Statik+Not(sıralı)')]
    # Tablo 4.6
    sens_df, sens_order = sensitivity_table(samples, y, oof, sens_models)
    sens_df.to_csv(os.path.join(OUT_DIR, 'duyarlilik_analizleri.csv'), index=False)
    if not sens_df.empty:
        piv = sens_df.pivot(index='Analiz', columns='Model', values='AUROC')
        piv = piv.reindex([s for s in sens_order if s in piv.index])[sens_models]
        print('\nDUYARLILIK ANALİZLERİ (AUROC, OOF tahminleri; yeniden eğitim yok):\n' + piv.round(3).to_string())

    # --- XAI (Integrated Gradients) ---
    X = {m: {k: np.concatenate(v) for k, v in xai[m].items()} for m in seq_models}
    var_list = DYN_COLS + stat_cols + ['text']
    imp_shares, mod_shares = {}, {}
    for m in seq_models:
        tag = safe_tag(m)
        mod_shares[m] = plot_deep_xai(m, X[m]['A_d'], X[m]['A_s'], X[m]['A_t'], stat_cols,
                                      os.path.join(OUT_DIR, f'10_xai_{tag}.png'))
        V = deep_variable_attr(X[m]['A_d'], X[m]['A_s'], X[m]['A_t'])
        imp_shares[m] = pd.Series(np.abs(V).mean(0), index=var_list)
        note_position_attr(X[m]['A_t'], LN[X[m]['idx']]).to_csv(
            os.path.join(OUT_DIR, f'xai_not_sirasi_{tag}.csv'), index=False)
    comp = pd.DataFrame({k: v / v.sum() * 100 for k, v in imp_shares.items()})
    comp.index = [VAR_LABELS[v] for v in comp.index]
    comp.loc[comp.mean(1).sort_values().index].to_csv(os.path.join(OUT_DIR, 'xai_degisken_paylari.csv'))
    pd.DataFrame(mod_shares).to_csv(os.path.join(OUT_DIR, 'xai_modalite_paylari.csv'))

    # --- Vaka analizi (IG) ---
    Xm = X[best_m]
    pos_in_X = {int(i): k for k, i in enumerate(Xm['idx'])}
    for cname, i in select_cases(Xm['idx'], y, p0, thr0).items():
        tag = re.sub(r'[^A-Z]', '', cname.split('(')[-1])
        plot_case(cname, int(i), pos_in_X[int(i)], best_m, Xm, samples, vals, mask, S_raw, stat_cols,
                  note_lists, note_text, y, p0, thr0,
                  os.path.join(OUT_DIR, f'10_vaka_{tag}.png'), os.path.join(OUT_DIR, f'vaka_{tag}.txt'))

    # --- SHAP: iyileşen vs kötüleşen hasta ---
    run_shap_pair(seq_models, pooled_mean, fold_store, oof, oof_thr, samples, vals, mask, delta,
                  S_raw, emb, note_idx, note_age, LN, y, stat_cols)

    with open(os.path.join(OUT_DIR, 'ayarlar.json'), 'w', encoding='utf-8') as fh:
        json.dump({k: v for k, v in globals().items()
                   if k.isupper() and isinstance(v, (int, float, str, list, bool, dict))
                   and k not in ('YGLOBAL',)}, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\nAnaliz tamamlandı. Çıktılar '{OUT_DIR}/' klasöründe.")
