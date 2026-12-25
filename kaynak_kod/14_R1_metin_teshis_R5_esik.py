# ==============================================================================
# 14_R1_metin_teshis_R5_esik.py — R1 metin modalitesi teşhis ve ek deneyleri, R5 eşik ve alarm yükü
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 4.6 (Tablo 4.7, 4.8, Şekil 4.12) ve Bölüm 4.7 (Tablo 4.10, 4.11)
# Ürettiği çıktılar : R1_ek_deneyler.csv, R1_8_alt_grup_sayilari.csv, R1_10_yalniz_not_egriler.csv,
#                     R1_10_ogrenme_*_yalniz_not.png, OUT_DIR/R5/ altındaki dosyalar
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# R5 eğitim gerektirmez: oof_tahminleri.npz, oof_ornekler.csv ve kat_ici_esikler.npz
# (main() tarafından yazılan kat içi doğrulama eşikleri ve kat kimlikleri) dosyalarını okur.
# ==============================================================================

# ==============================================================================
# 14. R1 — METİN MODALİTESİ TEŞHİS VE EK DENEYLERİ  /  R5 — EŞİK VE ALARM YÜKÜ
# ==============================================================================
# [KULLANILMIYOR] Modül düzeyindeki bu içe aktarma kullanılmıyor; run_not_teshis kendi içinde yeniden alıyor.
from sklearn.model_selection import GroupKFold

# Bölüm 4.7: not hattının teknik doğruluk kontrolü (R1.9); sonuçlar ekrana yazdırılır
def run_not_teshis():
    """R1.9 — Not hattının teknik doğruluk kontrolü (eşleştirme, kapsam, önbellek, basit LR)."""
    from sklearn.pipeline import make_pipeline
    # [TEKRAR] GroupKFold yukarıda da içe aktarılmıştı.
    from sklearn.model_selection import GroupKFold
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)
    client = get_bq_client()
    samples, _flow, _outcome = apply_exclusions(load_cohort(client))
    stay_ids = np.unique(samples.stay_id.values)
    notes = load_notes(client, stay_ids)
    emb, note_idx, note_age, LN, note_lists, note_text = build_note_sequences(notes, samples)
    y = samples.label.values.astype(int)
    groups = samples.subject_id.values

    def fold_auc(Z, yy, gg, n_splits=5, pca_dim=None, C=0.1):
        oof = np.full(len(yy), np.nan)
        for tr_, te_ in GroupKFold(n_splits).split(Z, yy, gg):
            steps = [StandardScaler()]
            if pca_dim: steps.append(PCA(pca_dim, random_state=0))
            steps.append(LogisticRegression(C=C, max_iter=2000, class_weight='balanced'))
            m = make_pipeline(*steps).fit(Z[tr_], yy[tr_])
            oof[te_] = m.predict_proba(Z[te_])[:, 1]
        return roc_auc_score(yy, oof), average_precision_score(yy, oof)

    print('=' * 70)
    print('1) KAPSAM')
    print('=' * 70)
    has = LN > 0
    print(f'Örnek sayısı             : {len(y)}')
    print(f'Notu olan örnek oranı    : {has.mean():.3f}  ({has.sum()} örnek)')
    print(f'Ortalama not sayısı (>0) : {LN[has].mean():.2f}')
    print(f'Pozitif oranı - tümü     : {y.mean():.4f}')
    print(f'Pozitif oranı - notlu    : {y[has].mean():.4f}')
    print(f'Pozitif oranı - notsuz   : {y[~has].mean():.4f}')
    print(f'Ham not sayısı           : {len(notes)}   | benzersiz: {notes.note_id.nunique()}')
    print(f'emb şekli                : {emb.shape}')
    if 'avail_hr' in notes and 'chart_hr' in notes:
        lag = (notes.avail_hr - notes.chart_hr)
        print(f'avail_hr - chart_hr (saat) medyan: {lag.median():.1f}, %90: {lag.quantile(.9):.1f}')

    print('\n' + '=' * 70)
    print('2) EŞLEŞTİRME KONTROLÜ (note_idx -> emb satırı -> note_id)')
    print('=' * 70)
    uniq_ids = notes.dropna(subset=['text']).drop_duplicates('note_id').note_id.values
    bad = 0; checked = 0
    for i in np.where(has)[0][:2000]:
        ids_from_idx = [uniq_ids[r] for r in note_idx[i, :LN[i]]]
        checked += 1
        if ids_from_idx != list(note_lists[i]):
            bad += 1
    print(f'Kontrol edilen örnek: {checked}, uyuşmayan: {bad}')
    print(f'Padding doğru mu (LN sonrası hep -1)? '
          f'{bool(np.all([np.all(note_idx[i, LN[i]:] == -1) for i in range(len(LN))]))}')
    print(f'Sıfır norm embedding sayısı: {(np.linalg.norm(emb, axis=1) < 1e-6).sum()}')
    print(f'Embedding satırlarının ort. std (çeşitlilik): {emb.std(0).mean():.4f}')

    print('\n' + '=' * 70)
    print('3) METİNDE SİNYAL VAR MI? (anahtar kelime -> etiket)')
    print('=' * 70)
    # [TEKRAR] 04 dosyasındaki LEAK_PATTERN ile aynı anahtar kelimeler.
    kw = r'(shock|decompensat\w*|cardiac arrest|arrest|intubat\w*|respiratory failure|death|expired|died|critical)'
    pat = re.compile(r'\b' + kw + r'\b', re.I)
    kw_note = {nid: bool(pat.search(str(t))) for nid, t in note_text.items()}
    kw_flag = np.array([any(kw_note.get(n, False) for n in note_lists[i]) for i in range(len(y))])
    print(f'Anahtar kelimeli not içeren örnek oranı (notlular içinde): {kw_flag[has].mean():.3f}')
    if kw_flag.sum():
        print(f'Pozitif oranı - kelime VAR : {y[kw_flag].mean():.4f}  (n={kw_flag.sum()})')
        print(f'Pozitif oranı - kelime YOK : {y[has & ~kw_flag].mean():.4f}  (n={(has & ~kw_flag).sum()})')
        print(f'Kelime bayrağı AUROC (notlular): {roc_auc_score(y[has], kw_flag[has]):.3f}')

    print('\n' + '=' * 70)
    print('4) BASİT LOJİSTİK REGRESYON (ortalama ham embedding, GroupKFold)')
    print('=' * 70)
    Z = np.zeros((len(y), emb.shape[1]), dtype=np.float32)
    for i in np.where(has)[0]:
        Z[i] = emb[note_idx[i, :LN[i]]].mean(0)
    idx = np.where(has)[0]
    if len(np.unique(y[idx])) == 2:
        a, p = fold_auc(Z[idx], y[idx], groups[idx])
        print(f'Notlular, ham 768-boyut      : AUROC {a:.3f}  AUPRC {p:.3f}  (taban {y[idx].mean():.3f})')
        a, p = fold_auc(Z[idx], y[idx], groups[idx], pca_dim=32)
        print(f'Notlular, PCA-32             : AUROC {a:.3f}  AUPRC {p:.3f}')
        a, p = fold_auc(np.c_[Z, has], y, groups)
        print(f'Tüm örnekler (+not var bayrağı): AUROC {a:.3f}  AUPRC {p:.3f}')
        a, p = fold_auc(has[:, None].astype(float), y, groups)
        print(f'Sadece "not var mı" bayrağı  : AUROC {a:.3f}  AUPRC {p:.3f}')

    print('\n' + '=' * 70)
    print('5) ÖNBELLEK')
    print('=' * 70)
    cp = os.path.join(OUT_DIR, EMB_CACHE)
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=True)
        print(f'Önbellek masked={bool(z["masked"])}, MASK_KEYWORDS={MASK_KEYWORDS}, '
              f'değişme: {pd.Timestamp(os.path.getmtime(cp), unit="s")}')


# Bölüm 4.7: Tablo 4.10 → R1_ek_deneyler.csv | Tablo 4.11 → R1_10_yalniz_not_egriler.csv
# R1_8_alt_grup_sayilari.csv, R1_10_ogrenme_*_yalniz_not.png
# [BAĞIMLILIK] "time" modülü 13 numaralı dosyada içe aktarılır; dosya sırası korunmalıdır.
def run_r1():
    """R1.1, R1.2, R1.5, R1.7, R1.8, R1.10 — metin modalitesinin ek deneyleri."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    # ---------- Veri (önceki hücrede yüklendiyse tekrar yüklenmez) ----------
    os.makedirs(OUT_DIR, exist_ok=True); set_seed(SEED)
    client = get_bq_client()
    samples, _flow, _outcome = apply_exclusions(load_cohort(client))
    stay_ids = np.unique(samples.stay_id.values)
    notes = load_notes(client, stay_ids)
    emb, note_idx, note_age, LN, note_lists, note_text = build_note_sequences(notes, samples)
    y = samples.label.values.astype(int)
    groups = samples.subject_id.values
    n = len(y)
    has = LN > 0
    print(f'MASK_KEYWORDS = {MASK_KEYWORDS} | TEXT_PCA_DIM = {TEXT_PCA_DIM}')

    # Dış katlar ana çalışmayla aynı
    FOLDS = []
    for rep in range(N_REPEATS):
        outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + rep)
        for fold, (dev, te) in enumerate(outer.split(np.zeros(n), y, groups)):
            FOLDS.append((rep, fold, dev, te))

    def cv_eval(make_model, X, idx=None, name=''):
        """X: (n, d) dizi veya örnek-bazlı metin listesi. idx: değerlendirilecek alt küme (None = tümü)."""
        sel = np.ones(n, bool) if idx is None else idx
        rows = []
        for rep, fold, dev, te in FOLDS:
            tr_, te_ = dev[sel[dev]], te[sel[te]]
            if len(np.unique(y[te_])) < 2 or len(np.unique(y[tr_])) < 2:
                continue
            Xtr = [X[i] for i in tr_] if isinstance(X, list) else X[tr_]
            Xte = [X[i] for i in te_] if isinstance(X, list) else X[te_]
            m = make_model().fit(Xtr, y[tr_])
            p = m.predict_proba(Xte)[:, 1]
            rows.append(dict(AUROC=roc_auc_score(y[te_], p), AUPRC=average_precision_score(y[te_], p),
                             Brier=brier_score_loss(y[te_], p), n_test=len(te_), poz_test=int(y[te_].sum())))
        d = pd.DataFrame(rows)
        out = {'Deney': name, 'n': int(sel.sum()), 'Pozitif oranı': round(y[sel].mean(), 4),
               'Kat sayısı': len(d)}
        for c in ['AUROC', 'AUPRC', 'Brier']:
            out[c] = f'{d[c].mean():.3f} ± {d[c].std():.3f}'
        return out

    LR = lambda C=0.1: LogisticRegression(C=C, max_iter=3000, class_weight='balanced')
    results = []
    t0 = time.time()

    # ---------- R1.1: TF-IDF + Lojistik Regresyon ----------
    print('\nR1.1 TF-IDF + LR...')
    txt_by_id = {nid: clean_text(t) for nid, t in note_text.items()}   # MASK_KEYWORDS ayarına uyar
    docs_all = [' '.join(txt_by_id.get(nid, '') for nid in note_lists[i]) for i in range(n)]
    docs_last = [txt_by_id.get(note_lists[i][-1], '') if LN[i] > 0 else '' for i in range(n)]
    tfidf = lambda: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, max_features=50000,
                        sublinear_tf=True, stop_words='english'), LR(C=1.0))
    results.append(cv_eval(tfidf, docs_all, has, 'R1.1 TF-IDF+LR (tüm raporlar, notlular)'))
    results.append(cv_eval(tfidf, docs_last, has, 'R1.1 TF-IDF+LR (son rapor, notlular)'))

    # ---------- ClinicalBERT temsilleri ----------
    Z_mean = np.zeros((n, emb.shape[1]), np.float32)
    Z_last = np.zeros((n, emb.shape[1]), np.float32)
    for i in np.where(has)[0]:
        rows_i = note_idx[i, :LN[i]]
        Z_mean[i] = emb[rows_i].mean(0)
        Z_last[i] = emb[rows_i[-1]]
    bert = lambda: make_pipeline(StandardScaler(), PCA(TEXT_PCA_DIM, random_state=SEED), LR())
    bert768 = lambda: make_pipeline(StandardScaler(), LR(C=0.01))

    print('R1.2 / R1.5 ClinicalBERT + LR...')
    results.append(cv_eval(bert768, Z_mean, has, 'R1.2 BERT ortalama, 768 boyut (notlular)'))
    results.append(cv_eval(bert, Z_mean, has, f'BERT ortalama, PCA-{TEXT_PCA_DIM} (notlular)'))
    # ---------- R1.5: Yalnızca en güncel rapor ----------
    results.append(cv_eval(bert, Z_last, has, f'R1.5 BERT son rapor, PCA-{TEXT_PCA_DIM} (notlular)'))

    # ---------- R1.7: Metin içeriği olmadan meta bilgiler ----------
    print('R1.7 Meta özellikler...')
    last_age = np.array([note_age[i, LN[i] - 1] if LN[i] > 0 else 1.0 for i in range(n)])
    first_age = np.array([note_age[i, 0] if LN[i] > 0 else 1.0 for i in range(n)])
    META = np.c_[has.astype(float), LN, np.log1p(LN), last_age, first_age]
    results.append(cv_eval(lambda: make_pipeline(StandardScaler(), LR(1.0)), META, None,
                           'R1.7 Meta: varlık+sayı+zaman (tüm örnekler)'))
    results.append(cv_eval(lambda: make_pipeline(StandardScaler(), LR(1.0)), META, has,
                           'R1.7 Meta: varlık+sayı+zaman (notlular)'))

    # ---------- R1.8: En az 2 / 3 / 4 rapor ----------
    print('R1.8 Alt gruplar...')
    for k in (2, 3, 4):
        sub = LN >= k
        results.append(cv_eval(bert, Z_mean, sub, f'R1.8 BERT ortalama, ≥{k} rapor'))
        results.append(cv_eval(tfidf, docs_all, sub, f'R1.8 TF-IDF+LR, ≥{k} rapor'))

    res_df = pd.DataFrame(results)
    print('\n' + '=' * 100 + '\nR1 SONUÇLARI (kat ortalaması ± SS, ana çalışmayla aynı dış katlar)\n' + '=' * 100)
    print(res_df.to_string(index=False))
    res_df.to_csv(os.path.join(OUT_DIR, 'R1_ek_deneyler.csv'), index=False)

    # Alt grup dağılımı
    cnt = pd.DataFrame([{'Grup': f'≥{k} rapor', 'Örnek': int((LN >= k).sum()),
                         'Pozitif': int(y[LN >= k].sum()), 'Pozitif oranı': round(y[LN >= k].mean(), 4)}
                        for k in (1, 2, 3, 4)])
    print('\nR1.8 alt grup büyüklükleri:\n' + cnt.to_string(index=False))
    cnt.to_csv(os.path.join(OUT_DIR, 'R1_8_alt_grup_sayilari.csv'), index=False)

    # ---------- R1.10: Yalnız-Not RNN kayıp eğrileri (tüm katlar, tekrar 1) ----------
    print('\nR1.10 Yalnız-Not RNN öğrenme eğrileri (tekrar 1, 5 kat, GRU ve LSTM)...')
    Xd_dummy = np.zeros((n, 1, 1), np.float32)      # use_ts=False: kullanılmaz
    Xs_dummy = np.zeros((n, 1), np.float32)         # use_stat=False: kullanılmaz
    curves = []
    for rep, fold, dev, te in FOLDS:
        if rep != 0:
            continue
        inner = StratifiedGroupKFold(n_splits=INNER_VAL_FOLDS, shuffle=True, random_state=SEED + 100 * rep + fold)
        tr_rel, va_rel = next(inner.split(np.zeros(len(dev)), y[dev], groups[dev]))
        tr, va = dev[tr_rel], dev[va_rel]
        Xt = prepare_text(tr, emb, note_idx, note_age)
        data = (Xd_dummy, Xs_dummy, Xt, LN, y.astype(np.float32))
        for rnn in RNN_TYPES:
            mdl, hist = train_rnn(rnn, False, False, 'seq', data, tr, va, SEED + fold, record_history=True)
            p_tr = predict_logits(mdl, Xd_dummy[tr], Xs_dummy[tr], Xt[tr], LN[tr])
            p_te = predict_logits(mdl, Xd_dummy[te], Xs_dummy[te], Xt[te], LN[te])
            best_ep = int(np.argmax(hist['val_auprc'])) + 1
            curves.append(dict(Model=f'{rnn.upper()} Yalnız Not(sıralı)', Kat=fold + 1, Epok=len(hist['train_loss']),
                               Seçilen_epok=best_ep,
                               İlk_eğitim_kaybı=round(hist['train_loss'][0], 4),
                               Son_eğitim_kaybı=round(hist['train_loss'][-1], 4),
                               En_iyi_doğr_AUPRC=round(max(hist['val_auprc']), 4),
                               Eğitim_AUROC=round(roc_auc_score(y[tr], p_tr), 3),
                               Test_AUROC=round(roc_auc_score(y[te], p_te), 3),
                               Logit_SS_test=round(float(np.std(p_te)), 4)))
            if fold == 0:
                plot_learning_curves(hist, f'{rnn.upper()} Yalnız Not(sıralı)',
                                     os.path.join(OUT_DIR, f'R1_10_ogrenme_{rnn}_yalniz_not.png'))
    cur_df = pd.DataFrame(curves)
    print('\nR1.10 ÖZET:\n' + cur_df.to_string(index=False))
    cur_df.to_csv(os.path.join(OUT_DIR, 'R1_10_yalniz_not_egriler.csv'), index=False)
    print(f'\nToplam süre: {(time.time() - t0) / 60:.1f} dk')
    print('Yorum ipuçları: Seçilen_epok ≈ 1 ve Logit_SS_test ≈ 0 ise model taban orana çöküyor; '
          'Eğitim_AUROC >> Test_AUROC ise aşırı öğrenme var.')


# Bölüm 4.6 KARAR EŞİKLERİ VE ALARM YÜKÜ: Tablo 4.7 → R5/R5_esik_karsilastirma.csv,
# Tablo 4.8 → R5/R5_sonuc_ve_kod_durumu.csv, Şekil 4.12 → R5/G_R5_alarm_yuku.png
# [DÜZELTME] Her katın eşiği, o katın KENDİ iç doğrulama kümesinden (Platt
# sonrası) seçilir; ana analizdeki eşik protokolüyle (Bölüm 3.4.2) aynıdır. Eşikler main() içinde
# hesaplanıp R5_ESIK_DOSYASI'na yazılır; bu fonksiyon yalnızca okur. Eski sürümdeki "diğer katların
# OOF tahminlerinden eşik" yöntemi kaldırıldı.
def run_r5():
    """R5.1–R5.3, R5.6, R5.7 — hedef duyarlılığa göre eşikler ve alarm yükü (OOF dosyalarından, eğitimsiz).
    Her katın eşiği o katın kendi iç doğrulama kümesinden seçilmiştir (main() → R5_ESIK_DOSYASI)."""
    eksik = [f for f in (R3_SAMPLES, R3_OOF, R5_ESIK_DOSYASI) if not os.path.exists(f)]
    if eksik:
        print(f"[R5] Gerekli dosyalar bulunamadı: {eksik}. Kat içi doğrulama eşikleri yalnızca düzeltilmiş "
              "main() tarafından üretilir; ANA_ANALIZ_CALISTIR=True ile yeniden çalıştırın. R5 atlandı.")
        return
    S=pd.read_csv(R3_SAMPLES); z=np.load(R3_OOF); E=np.load(R5_ESIK_DOSYASI); out=os.path.join(OUT_DIR,'R5')
    y=S.label.values; n=len(y)
    fid=E['rep0||kat'].astype(int)
    assert len(fid)==n and fid.min()>=0, 'Kat kimlikleri OOF örnekleriyle uyuşmuyor; main() yeniden çalıştırılmalı.'
    print('[R5] Ana analizin kat kimlikleri ve kat içi doğrulama eşikleri kullanılıyor (Tekrar 1).')
    P={k.split('||')[1]:z[k] for k in z.files if k.startswith('rep0||')}
    print('Kat AUROC (LR):',[round(roc_auc_score(y[fid==k],P['Lojistik Regresyon'][fid==k]),4) for k in range(N_FOLDS)])
    models=['Lojistik Regresyon','GRU TS+Statik','GRU TS+Statik+Not(sıralı)','LSTM TS+Statik','LSTM TS+Statik+Not(sıralı)']
    def cm(yy,pp,th):
        pr=pp>=th; tp=int((pr&(yy==1)).sum()); fp=int((pr&(yy==0)).sum()); fn=int((~pr&(yy==1)).sum()); tn=int((~pr&(yy==0)).sum()); return tp,fp,fn,tn
    def mets(tp,fp,fn,tn):
        se=tp/max(tp+fn,1); sp=tn/max(tn+fp,1); ppv=tp/max(tp+fp,1); npv=tn/max(tn+fn,1)
        return dict(Duyarlılık=se,Özgüllük=sp,Kesinlik_PPD=ppv,NPD=npv,F1=2*ppv*se/max(ppv+se,1e-9),
                    YP_başına_DP=fp/max(tp,1),Yanlış_alarm_oranı=fp/max(fp+tn,1),Alarm_oranı=(tp+fp)/(tp+fp+fn+tn),
                    Alarm_100_örnek=100*(tp+fp)/(tp+fp+fn+tn),NNA=(tp+fp)/max(tp,1))
    rows=[];sub=[];thrs={}
    for m in models:
        p=P[m]
        for t in R5_HEDEFLER:
            th=E[f'rep0||{m}||{t}'].astype(np.float64); fr=[]
            for k in range(N_FOLDS):
                th_k=th[fid==k][0]
                assert np.allclose(th[fid==k],th_k), 'Bir katın içinde tek eşik olmalı.'
                fr.append(mets(*cm(y[fid==k],p[fid==k],th_k)))   # eşik yalnız o katın iç doğrulamasından
            thrs[(m,t)]=th
            pooled=mets(*[sum(cm(y[fid==k],p[fid==k],th[fid==k][0])[i] for k in range(N_FOLDS)) for i in range(4)])
            fd=pd.DataFrame(fr)
            r={'Model':m,'Hedef duyarlılık':t,'Eşik (ort.)':th.mean()}
            for c,v in pooled.items(): r[c]=v; r[c+' SS']=fd[c].std()
            rows.append(r)
            pr=p>=th
            for gname,mask,yy in [('Sonuç: yalnız ölüm',np.ones(n,bool),S.death_outcome.values),
                                  ('Sonuç: yalnız yeni vazopressör',np.ones(n,bool),S.vaso_outcome.values),
                                  ('DNR/DNI/CMO yok',S.limited_care_lm.values==0,y),('DNR/DNI/CMO var',S.limited_care_lm.values==1,y)]:
                yy=yy[mask]; q=pr[mask]
                tp=int((q&(yy==1)).sum()); fp=int((q&(yy==0)).sum()); fn=int((~q&(yy==1)).sum()); tn=int((~q&(yy==0)).sum())
                sub.append({'Model':m,'Hedef duyarlılık':t,'Grup/sonuç':gname,'n':int(mask.sum()),'Olay':int(yy.sum()),**mets(tp,fp,fn,tn)})
    R=pd.DataFrame(rows); U=pd.DataFrame(sub)
    os.makedirs(out,exist_ok=True); R.to_csv(out+'/R5_esik_karsilastirma.csv',index=False); U.to_csv(out+'/R5_sonuc_ve_kod_durumu.csv',index=False)
    pd.set_option('display.width',300); pd.set_option('display.max_columns',40)
    print(R[['Model','Hedef duyarlılık','Eşik (ort.)','Duyarlılık','Özgüllük','Kesinlik_PPD','NPD','F1','YP_başına_DP','Alarm_100_örnek']].round(3).to_string(index=False))
    print(U[U.Model.isin(['GRU TS+Statik+Not(sıralı)','Lojistik Regresyon'])][['Model','Hedef duyarlılık','Grup/sonuç','n','Olay','Duyarlılık','Özgüllük','Kesinlik_PPD','YP_başına_DP']].round(3).to_string(index=False))
    run_r5_grafik(out)
