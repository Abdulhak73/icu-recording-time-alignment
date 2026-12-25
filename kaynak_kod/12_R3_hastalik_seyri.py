# ==============================================================================
# 12_R3_hastalik_seyri.py — R3 — Hastalık seyri ve dinamik risk analizleri (eğitimsiz, OOF dosyalarından)
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 4.9; Tablo 4.15, 4.16, 4.17; Şekil 4.15, 4.16
# Ürettiği çıktılar : OUT_DIR/R3/ altındaki R3_*.csv, R3_5_bireysel_seyirler.png, R3_6_risk_seyri_GA.png, R3_ayarlar.json
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# ==============================================================================
# 12. R3 — HASTALIK SEYRİ VE DİNAMİK RİSK TAHMİNİ ANALİZLERİ
# ==============================================================================
# Bu blok ana analizin (main) OOF tahminlerini diske kaydeder ve ardından R3 analizlerini
# eğitimi tekrar çalıştırmadan bu dosyalardan üretir.
#   - main() hiç değiştirilmedi. Kayıt, main()'in zaten çağırdığı iki fonksiyonun
#     (bootstrap ve run_shap_pair) etrafına sarmalayıcı (wrapper) eklenerek yapılır.
#   - R3_SADECE_ANALIZ = True ve kayıtlı dosyalar varsa main() tekrar çalışmaz,
#     yalnızca R3 analizleri yapılır.
#   - Tüm tahminler hasta-gruplu dış çapraz doğrulamanın OOF (test katı) tahminleridir;
#     R3'te hiçbir model eğitilmez, hiçbir eşik veya parametre seçilmez.
#   - Güven aralıkları hasta (subject_id) düzeyinde kümeli bootstrap ile hesaplanır.
#   - Risk tahminleri nedensel hastalık ilerlemesi veya tedavi etkisi olarak YORUMLANMAMALIDIR.

from scipy.stats import wilcoxon, mannwhitneyu

# [KULLANILMIYOR] R3_SADECE_ANALIZ hiçbir yerde okunmuyor; main()'in çalışıp çalışmayacağı
# calistir.py'deki ANA_ANALIZ_CALISTIR ve R3_CALISTIR bayraklarıyla belirlenir.
R3_SADECE_ANALIZ = True             # True: kayıt varsa main() atlanır | False: main() her zaman çalışır
R3_BOOT = 1000                      # kümeli bootstrap tekrar sayısı
R3_DEGISIM_ESIGI = 0.02             # mutlak risk değişimi eşiği (artış / azalış / sabit)
R3_MIN_OLAY = 20                    # alt grup analizi için en az pozitif sayısı
# [TAŞINDI → 00_ayarlar.py] R3_DIR = os.path.join(OUT_DIR, 'R3')
# [TAŞINDI → 00_ayarlar.py] R3_OOF = os.path.join(OUT_DIR, 'oof_tahminleri.npz')
# [TAŞINDI → 00_ayarlar.py] R3_SAMPLES = os.path.join(OUT_DIR, 'oof_ornekler.csv')
R3_SAMPLE_COLS = ['stay_id', 'subject_id', 'lm', 'label', 'death_outcome', 'vaso_outcome',
                  'hx_copd', 'hx_hf', 'aki_lm', 'has_note', 'limited_care_lm', 'age', 'is_male']


# ---------- 12.1 OOF kaydı: main() içindeki çağrılara sarmalayıcı ----------
def _r3_save_oof(oof_dict, tag):
    flat = {f'rep{r}||{m}': np.asarray(v, dtype=np.float32) for r, d in oof_dict.items() for m, v in d.items()}
    np.savez_compressed(R3_OOF, **flat)
    print(f'  [R3] OOF tahminleri kaydedildi ({tag}): {R3_OOF}')


# [ÖNEMLİ] Aşağıdaki üç fonksiyon, 07 ve 10 numaralı dosyalardaki aynı adlı fonksiyonların
# yerine geçer (sarmalayıcı). main() çağrı anında bu yeni sürümleri kullanır ve OOF tahminlerini
# diske kaydeder; hesaplama sonucu değişmez. Bu yüzden dosyalar aynı ad alanında ve bu sırayla
# yüklenmelidir (calistir.py).
_r3_orig_bootstrap = bootstrap
_r3_orig_run_shap_pair = run_shap_pair
_r3_orig_subgroup_table = subgroup_table


def bootstrap(y, preds, groups, pairs, n_boot=N_BOOT):
    # Tekrar 1 OOF'u erken kaydeder (sonraki XAI adımlarında hata olsa bile veri kaybolmaz)
    try:
        _r3_save_oof({0: preds}, 'tekrar 1')
    except Exception as e:
        print(f'  [R3] OOF kaydı başarısız: {e}')
    return _r3_orig_bootstrap(y, preds, groups, pairs, n_boot=n_boot)


def subgroup_table(samples, y, pred, groups, n_boot=SUBGROUP_BOOT):
    try:
        cols = [c for c in R3_SAMPLE_COLS if c in samples.columns]
        samples[cols].assign(label=y).to_csv(R3_SAMPLES, index=False)
        print(f'  [R3] Örnek bilgileri kaydedildi: {R3_SAMPLES}')
    except Exception as e:
        print(f'  [R3] Örnek kaydı başarısız: {e}')
    return _r3_orig_subgroup_table(samples, y, pred, groups, n_boot=n_boot)


def run_shap_pair(seq_models, pooled_mean, fold_store, oof, *args, **kwargs):
    # Tüm tekrarların OOF'unu kaydeder (tekrar 1 kaydının üzerine yazar)
    try:
        _r3_save_oof(oof, 'tüm tekrarlar')
    except Exception as e:
        print(f'  [R3] OOF kaydı başarısız: {e}')
    return _r3_orig_run_shap_pair(seq_models, pooled_mean, fold_store, oof, *args, **kwargs)


# ---------- 12.2 Yardımcılar ----------
def r3_load():
    z = np.load(R3_OOF)
    reps = sorted({int(k.split('||')[0][3:]) for k in z.files})
    models = sorted({k.split('||')[1] for k in z.files})
    # Tekrar ortalaması (yalnızca tüm tekrarları bulunan modeller için)
    P = {m: np.mean([z[f'rep{r}||{m}'] for r in reps if f'rep{r}||{m}' in z.files], axis=0) for m in models}
    S = pd.read_csv(R3_SAMPLES)
    assert len(S) == len(next(iter(P.values()))), 'Örnek sayısı OOF ile uyuşmuyor; main() yeniden çalıştırılmalı.'
    print(f'[R3] {len(S)} örnek, {len(models)} model, {len(reps)} tekrar ortalaması yüklendi.')
    return S, P, len(reps)


def r3_cluster_ci(stat_fn, idx, groups, n_boot=R3_BOOT, seed=SEED):
    """stat_fn(ix) -> float. idx: örnek indeksleri. Hasta düzeyinde kümeli bootstrap %95 GA."""
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    cl = {}
    for i, k in zip(idx, groups[idx]):
        cl.setdefault(k, []).append(i)
    blocks = [np.array(v) for v in cl.values()]
    vals = []
    for _ in range(n_boot):
        ix = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        try:
            v = stat_fn(ix)
            if np.isfinite(v):
                vals.append(v)
        except ValueError:
            continue
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def r3_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def r3_key_models(P):
    km = [LR_NAME]
    for R in RNN_TYPES:
        R = R.upper()
        km += [f'{R} TS+Statik', f'{R} TS+Statik+Not(ort)', f'{R} TS+Statik+Not(sıralı)', f'{R} Yalnız Not(sıralı)']
    return [m for m in km if m in P]


def r3_pairs(S):
    """Aynı yatışın ardışık landmark çiftleri: (önceki satır, sonraki satır)."""
    d = S.reset_index().rename(columns={'index': 'row'}).sort_values(['stay_id', 'lm'])
    d['row_next'] = d.groupby('stay_id').row.shift(-1)
    d['lm_next'] = d.groupby('stay_id').lm.shift(-1)
    d = d.dropna(subset=['row_next'])
    return pd.DataFrame({'stay_id': d.stay_id.values, 'subject_id': d.subject_id.values,
                         'i0': d.row.values.astype(int), 'i1': d.row_next.values.astype(int),
                         'lm0': d.lm.values.astype(int), 'lm1': d.lm_next.values.astype(int)})


# ---------- 12.3 R3.1: Landmark başına hasta ve olay sayıları ----------
def r3_1_counts(S):
    rows = []
    for L in LANDMARKS:
        s = S[S.lm == L]
        pos_pat = s[s.label == 1].subject_id.nunique()
        rows.append({'Landmark': f'{L}. sa', 'Örnek': len(s), 'Yatış': s.stay_id.nunique(),
                     'Hasta': s.subject_id.nunique(), 'Pozitif örnek': int(s.label.sum()),
                     'Pozitif hasta': int(pos_pat), 'Prevalans': round(s.label.mean(), 4),
                     'Ölüm sonucu': int(s.death_outcome.sum()) if 'death_outcome' in s else np.nan,
                     'Vazopressör sonucu': int(s.vaso_outcome.sum()) if 'vaso_outcome' in s else np.nan})
    rows.append({'Landmark': 'Toplam', 'Örnek': len(S), 'Yatış': S.stay_id.nunique(), 'Hasta': S.subject_id.nunique(),
                 'Pozitif örnek': int(S.label.sum()), 'Pozitif hasta': int(S[S.label == 1].subject_id.nunique()),
                 'Prevalans': round(S.label.mean(), 4),
                 'Ölüm sonucu': int(S.death_outcome.sum()) if 'death_outcome' in S else np.nan,
                 'Vazopressör sonucu': int(S.vaso_outcome.sum()) if 'vaso_outcome' in S else np.nan})
    df = pd.DataFrame(rows)
    k = S.groupby('stay_id').lm.agg(lambda x: tuple(sorted(x)))
    pat = k.value_counts().rename_axis('Landmark örüntüsü').reset_index(name='Yatış')
    pat['Landmark örüntüsü'] = pat['Landmark örüntüsü'].map(lambda t: ' → '.join(f'{v}sa' for v in t))
    pos_stays = S.groupby('stay_id').label.max()
    rep = S.groupby('subject_id').label.sum()
    extra = pd.DataFrame([{'Ölçüt': 'Tekil pozitif hasta', 'Değer': int((rep > 0).sum())},
                          {'Ölçüt': 'Birden fazla pozitif örneği olan hasta', 'Değer': int((rep > 1).sum())},
                          {'Ölçüt': 'Pozitif yatış', 'Değer': int(pos_stays.sum())},
                          {'Ölçüt': 'Birden fazla landmark örneği olan yatış', 'Değer': int((S.groupby('stay_id').size() > 1).sum())}])
    return df, pat, extra


# ---------- 12.4 R3.2 / R3.5: Eşleştirilmiş risk değişimi ----------
# Tablo 4.15 → R3_2_risk_degisimi_ayirt_edicilik.csv; R3_2_risk_degisimi.csv
def r3_2_changes(S, P, models, pairs):
    y = S.label.values
    # [KULLANILMIYOR] "groups" bu fonksiyonda kullanılmıyor (zararsız; dokunulmadı).
    groups = S.subject_id.values
    rows, cls_rows = [], []
    for m in models:
        p = P[m]
        for (a, b), g in pairs.groupby(['lm0', 'lm1']):
            i0, i1 = g.i0.values, g.i1.values
            d = p[i1] - p[i0]
            y1 = y[i1]
            for grp, sel in [('Sonraki landmarkta kötüleşen', y1 == 1), ('Kötüleşmeyen', y1 == 0)]:
                if sel.sum() < 5:
                    continue
                dd = d[sel]
                try:
                    pw = wilcoxon(p[i1][sel], p[i0][sel]).pvalue
                except ValueError:
                    pw = np.nan
                rows.append({'Model': m, 'Geçiş': f'{a}→{b} sa', 'Grup': grp, 'Çift': int(sel.sum()),
                             'Önceki risk (medyan)': np.median(p[i0][sel]), 'Sonraki risk (medyan)': np.median(p[i1][sel]),
                             'Δ medyan': np.median(dd), 'Δ ortalama': dd.mean(),
                             f'Artış (>{R3_DEGISIM_ESIGI})': (dd > R3_DEGISIM_ESIGI).mean(),
                             f'Azalış (<-{R3_DEGISIM_ESIGI})': (dd < -R3_DEGISIM_ESIGI).mean(),
                             'Sabit': (np.abs(dd) <= R3_DEGISIM_ESIGI).mean(),
                             'Wilcoxon p (önceki vs sonraki)': pw})
            # Risk değişimi sonraki landmarktaki kötüleşmeyi ayırt ediyor mu?
            if len(np.unique(y1)) == 2 and y1.sum() >= 5:
                pos = np.arange(len(g))
                auc_d = r3_auc(y1, d)
                lo, hi = r3_cluster_ci(lambda ix: r3_auc(y1[ix], d[ix]), pos, g.subject_id.values)
                auc_prev = r3_auc(y1, p[i0]); auc_curr = r3_auc(y1, p[i1])
                gain = r3_cluster_ci(lambda ix: r3_auc(y1[ix], p[i1][ix]) - r3_auc(y1[ix], p[i0][ix]),
                                     pos, g.subject_id.values)
                cls_rows.append({'Model': m, 'Geçiş': f'{a}→{b} sa', 'Çift': len(g), 'Sonraki pozitif': int(y1.sum()),
                                 'AUROC(Δrisk)': auc_d, 'AUROC(Δrisk) %95 GA': f'{lo:.3f}–{hi:.3f}',
                                 'AUROC(önceki risk)': auc_prev, 'AUROC(güncel risk)': auc_curr,
                                 'Güncelleme kazancı': auc_curr - auc_prev,
                                 'Kazanç %95 GA': f'{gain[0]:.3f}–{gain[1]:.3f}',
                                 'MWU p (Δ: pozitif vs negatif)': mannwhitneyu(d[y1 == 1], d[y1 == 0]).pvalue})
    return pd.DataFrame(rows), pd.DataFrame(cls_rows)


# ---------- 12.5 R3.3: Üç landmarkta da bulunan sabit kohort ----------
# Bölüm 4.9: sabit kohort (üç landmarkta da bulunan yatışlar) → R3_3_sabit_kohort.csv
def r3_3_fixed_cohort(S, P, models):
    full = S.groupby('stay_id').lm.nunique()
    stays = full[full == len(LANDMARKS)].index
    sel = S.stay_id.isin(stays).values
    y = S.label.values; groups = S.subject_id.values
    rows = []
    for m in models:
        for L in LANDMARKS:
            idx = np.where(sel & (S.lm.values == L))[0]
            if len(np.unique(y[idx])) < 2:
                continue
            lo, hi = r3_cluster_ci(lambda ix: r3_auc(y[ix], P[m][ix]), idx, groups)
            rows.append({'Model': m, 'Landmark': f'{L}. sa', 'n': len(idx), 'Pozitif': int(y[idx].sum()),
                         'AUROC': r3_auc(y[idx], P[m][idx]), 'AUROC %95 GA': f'{lo:.3f}–{hi:.3f}',
                         'AUPRC': average_precision_score(y[idx], P[m][idx]),
                         'Ortalama risk': P[m][idx].mean()})
    return pd.DataFrame(rows), sel, len(stays)


# ---------- 12.6 R3.4: ClinicalBERT bireysel risk değişimine katkı sağlıyor mu? ----------
# Bölüm 4.9: metnin risk değişimine katkısı → R3_4_metin_katkisi_risk_degisimi.csv
def r3_4_text_contribution(S, P, pairs):
    """TS+Statik vs TS+Statik+Not: Δrisk'in sonraki kötüleşmeyi ayırt etmesindeki fark (kümeli bootstrap)."""
    y = S.label.values
    rows = []
    for R in RNN_TYPES:
        R = R.upper()
        base = f'{R} TS+Statik'
        for txt in (f'{R} TS+Statik+Not(ort)', f'{R} TS+Statik+Not(sıralı)'):
            if base not in P or txt not in P:
                continue
            for (a, b), g in pairs.groupby(['lm0', 'lm1']):
                i0, i1 = g.i0.values, g.i1.values
                y1 = y[i1]
                if len(np.unique(y1)) < 2 or y1.sum() < 5:
                    continue
                d_b = P[base][i1] - P[base][i0]; d_t = P[txt][i1] - P[txt][i0]
                pos = np.arange(len(g))
                diff = r3_auc(y1, d_t) - r3_auc(y1, d_b)
                lo, hi = r3_cluster_ci(lambda ix: r3_auc(y1[ix], d_t[ix]) - r3_auc(y1[ix], d_b[ix]),
                                       pos, g.subject_id.values)
                rows.append({'Karşılaştırma': f'{txt} − {base}', 'Geçiş': f'{a}→{b} sa', 'Çift': len(g),
                             'AUROC(Δrisk) metinsiz': r3_auc(y1, d_b), 'AUROC(Δrisk) metinli': r3_auc(y1, d_t),
                             'Fark': diff, 'Fark %95 GA': f'{lo:.3f}–{hi:.3f}',
                             'GA 0 içeriyor mu': 'Evet' if lo <= 0 <= hi else 'Hayır',
                             'Δrisk korelasyonu (Spearman)': pd.Series(d_b).corr(pd.Series(d_t), method='spearman'),
                             'Yön uyuşmazlığı oranı': np.mean(np.sign(d_b) != np.sign(d_t))})
    return pd.DataFrame(rows)


# ---------- 12.7 R3.6: Güven aralıklı risk seyri grafikleri ----------
# Şekil 4.15 → R3/R3_6_risk_seyri_GA.png (+ .csv)
def r3_6_plot(S, P, models, fixed_sel, path):
    # [KULLANILMIYOR] "y" bu fonksiyonda kullanılmıyor (zararsız; dokunulmadı).
    y = S.label.values
    stay_pos = S.groupby('stay_id').label.transform('max').values
    groups = S.subject_id.values
    n = len(models)
    ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 4.3 * nrow), squeeze=False)
    colors = {1: '#C44E52', 0: '#2E8B57'}
    labels = {1: 'Takipte kötüleşen yatış', 0: 'Kötüleşmeyen yatış'}
    rows = []
    for ax, m in zip(axes.ravel(), models):
        for grp in (1, 0):
            mu, lo, hi = [], [], []
            for L in LANDMARKS:
                idx = np.where(fixed_sel & (S.lm.values == L) & (stay_pos == grp))[0]
                if not len(idx):
                    mu.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                c = r3_cluster_ci(lambda ix: P[m][ix].mean(), idx, groups, n_boot=500)
                mu.append(P[m][idx].mean()); lo.append(c[0]); hi.append(c[1])
                rows.append({'Model': m, 'Grup': labels[grp], 'Landmark': L, 'n': len(idx),
                             'Ortalama risk': mu[-1], 'GA alt': c[0], 'GA üst': c[1]})
            ax.plot(LANDMARKS, mu, marker='o', color=colors[grp], lw=2, label=labels[grp])
            ax.fill_between(LANDMARKS, lo, hi, color=colors[grp], alpha=0.18)
        ax.set_title(m, fontsize=10, fontweight='bold'); ax.set_xticks(LANDMARKS)
        ax.set_xlabel('Landmark (saat)'); ax.set_ylabel('Ortalama OOF risk'); ax.grid(True, ls='--', alpha=0.4)
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'R3.6 — Üç landmarkta da bulunan yatışlarda risk seyri (± %95 kümeli bootstrap GA)',
                 fontweight='bold')
    fig.text(0.01, 0.005, 'Risk tahminleri nedensel hastalık ilerlemesi veya tedavi etkisi olarak yorumlanmamalıdır.',
             fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 0.96)); plt.savefig(path, dpi=300); plt.show()
    return pd.DataFrame(rows)


# Şekil 4.16 → R3/R3_5_bireysel_seyirler.png
def r3_6_individual_plot(S, P, model, fixed_sel, path, k=30):
    stay_pos = S.groupby('stay_id').label.transform('max').values
    d = S.assign(p=P[model], grp=stay_pos)[fixed_sel]
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, grp, col, ttl in [(axes[0], 1, '#C44E52', 'Takipte kötüleşen'), (axes[1], 0, '#2E8B57', 'Kötüleşmeyen')]:
        sids = d[d.grp == grp].stay_id.unique()
        for sid in rng.choice(sids, min(k, len(sids)), replace=False):
            g = d[d.stay_id == sid].sort_values('lm')
            ax.plot(g.lm, g.p, color=col, alpha=0.35, lw=1)
            ax.scatter(g[g.label == 1].lm, g[g.label == 1].p, color='black', s=14, zorder=3)
        ax.set_title(f'{ttl} ({len(sids)} yatış, {min(k, len(sids))} gösteriliyor)', fontweight='bold', fontsize=10)
        ax.set_xticks(LANDMARKS); ax.set_xlabel('Landmark (saat)'); ax.grid(True, ls='--', alpha=0.4)
    axes[0].set_ylabel('OOF risk')
    fig.suptitle(f'R3.5 — Bireysel risk seyirleri: {model} (siyah nokta = o landmark sonrası kötüleşme)',
                 fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


# ---------- 12.8 R3.7: Örtüşen pencereler ve değişen uygunluk ----------
# Tablo 4.16 → R3_7_ortusen_pencereler.csv; R3_7_uygunluk_gecisleri.csv
def r3_7_overlap(S, P, models):
    """Her yatıştan tek örnek alındığında (ilk / son / rastgele landmark) performans değişiyor mu?"""
    y = S.label.values; groups = S.subject_id.values
    d = S.reset_index().rename(columns={'index': 'row'})
    rng = np.random.default_rng(SEED)
    subsets = {'Tüm örnekler (örtüşen pencereler)': d.row.values,
               'Yatış başına ilk landmark': d.sort_values('lm').groupby('stay_id').row.first().values,
               'Yatış başına son landmark': d.sort_values('lm').groupby('stay_id').row.last().values,
               'Yatış başına rastgele landmark': d.groupby('stay_id').row.apply(lambda s: rng.choice(s.values)).values,
               'Hasta başına tek örnek (rastgele)': d.groupby('subject_id').row.apply(lambda s: rng.choice(s.values)).values}
    rows = []
    for m in models:
        for name, idx in subsets.items():
            idx = np.sort(idx)
            lo, hi = r3_cluster_ci(lambda ix: r3_auc(y[ix], P[m][ix]), idx, groups, n_boot=500)
            rows.append({'Model': m, 'Alt küme': name, 'n': len(idx), 'Pozitif': int(y[idx].sum()),
                         'Prevalans': y[idx].mean(), 'AUROC': r3_auc(y[idx], P[m][idx]),
                         'AUROC %95 GA': f'{lo:.3f}–{hi:.3f}',
                         'AUPRC': average_precision_score(y[idx], P[m][idx])})
    # Uygunluk: sonraki landmarka hangi yatışlar taşınıyor?
    elig = []
    for a, b in zip(LANDMARKS[:-1], LANDMARKS[1:]):
        s0 = S[S.lm == a]
        nxt = set(S[S.lm == b].stay_id)
        carried = s0.stay_id.isin(nxt)
        elig.append({'Geçiş': f'{a}→{b} sa', f'{a} sa örnek': len(s0),
                     'Sonraki landmarka taşınan': int(carried.sum()),
                     'Taşınan oranı': carried.mean(),
                     'Prevalans (taşınan)': s0[carried].label.mean(),
                     'Prevalans (taşınmayan)': s0[~carried].label.mean() if (~carried).any() else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(elig)


# ---------- 12.9 R3.8: KOAH, KY ve ABH alt grupları ----------
# Tablo 4.17 → R3_8_klinik_alt_gruplar.csv
def r3_8_clinical_groups(S, P, models):
    y = S.label.values; groups = S.subject_id.values
    defs = {'KOAH öyküsü': 'hx_copd', 'KY öyküsü': 'hx_hf', 'ABH (KDIGO, landmark)': 'aki_lm'}
    rows = []
    for gname, col in defs.items():
        if col not in S:
            continue
        for L in [None] + LANDMARKS:
            sel = (S[col].values == 1) & (np.ones(len(S), bool) if L is None else S.lm.values == L)
            idx = np.where(sel)[0]
            npos = int(y[idx].sum())
            base = {'Alt grup': gname, 'Landmark': 'Tümü' if L is None else f'{L}. sa',
                    'n': len(idx), 'Pozitif': npos, 'Prevalans': y[idx].mean() if len(idx) else np.nan}
            if npos < R3_MIN_OLAY or len(idx) - npos < R3_MIN_OLAY:
                rows.append({**base, 'Model': '—', 'Not': f'Yetersiz olay (<{R3_MIN_OLAY}); analiz yapılmadı'})
                continue
            for m in models:
                lo, hi = r3_cluster_ci(lambda ix: r3_auc(y[ix], P[m][ix]), idx, groups, n_boot=500)
                rows.append({**base, 'Model': m, 'AUROC': r3_auc(y[idx], P[m][idx]),
                             'AUROC %95 GA': f'{lo:.3f}–{hi:.3f}',
                             'AUPRC': average_precision_score(y[idx], P[m][idx]), 'Not': ''})
    return pd.DataFrame(rows)


# ---------- 12.10 Ana R3 akışı ----------
def run_r3():
    os.makedirs(R3_DIR, exist_ok=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    S, P, n_rep = r3_load()
    models = r3_key_models(P)
    pairs = r3_pairs(S)
    out = lambda df, name: df.to_csv(os.path.join(R3_DIR, name), index=False)
    line = lambda t: print('\n' + '=' * 110 + f'\n{t}\n' + '=' * 110)

    line('R3.1 — LANDMARK BAŞINA HASTA VE OLAY SAYILARI')
    c, pat, extra = r3_1_counts(S)
    print(c.to_string(index=False)); print('\nLandmark örüntüleri:\n' + pat.to_string(index=False))
    print('\n' + extra.to_string(index=False))
    out(c, 'R3_1_landmark_sayilari.csv'); out(pat, 'R3_1_landmark_oruntuleri.csv'); out(extra, 'R3_1_tekil_hasta.csv')

    line(f'R3.2 / R3.5 — ARDIŞIK LANDMARKLAR ARASI RİSK DEĞİŞİMİ ({len(pairs)} eşleştirilmiş çift)')
    ch, cls = r3_2_changes(S, P, models, pairs)
    print(ch.round(4).to_string(index=False))
    print('\nRisk değişiminin sonraki landmarktaki kötüleşmeyi ayırt etmesi:\n' + cls.round(4).to_string(index=False))
    out(ch, 'R3_2_risk_degisimi.csv'); out(cls, 'R3_2_risk_degisimi_ayirt_edicilik.csv')

    line('R3.3 — ÜÇ LANDMARKTA DA BULUNAN SABİT KOHORT')
    fx, fixed_sel, n_fixed = r3_3_fixed_cohort(S, P, models)
    print(f'Üç landmarkta da bulunan yatış: {n_fixed}')
    print(fx.round(4).to_string(index=False)); out(fx, 'R3_3_sabit_kohort.csv')

    line('R3.4 — CLINICALBERT BİREYSEL RİSK DEĞİŞİMİNE KATKI SAĞLIYOR MU? (metinli − metinsiz)')
    tc = r3_4_text_contribution(S, P, pairs)
    print(tc.round(4).to_string(index=False)); out(tc, 'R3_4_metin_katkisi_risk_degisimi.csv')

    line('R3.6 — GÜVEN ARALIKLI RİSK SEYRİ GRAFİKLERİ')
    plot_models = [m for m in models if 'Yalnız Not' not in m]
    if fixed_sel.sum():
        traj = r3_6_plot(S, P, plot_models, fixed_sel, os.path.join(R3_DIR, 'R3_6_risk_seyri_GA.png'))
        out(traj, 'R3_6_risk_seyri_GA.csv')
        best = max([m for m in models if 'TS+Statik+Not(sıralı)' in m],
                   key=lambda m: r3_auc(S.label.values, P[m]), default=models[0])
        r3_6_individual_plot(S, P, best, fixed_sel, os.path.join(R3_DIR, 'R3_5_bireysel_seyirler.png'))
    else:
        print('Üç landmarkta da bulunan yatış yok; grafik atlandı.')

    line('R3.7 — ÖRTÜŞEN TAHMİN PENCERELERİ VE DEĞİŞEN UYGUNLUK')
    ov, el = r3_7_overlap(S, P, models)
    print(ov.round(4).to_string(index=False)); print('\nUygunluk geçişleri:\n' + el.round(4).to_string(index=False))
    out(ov, 'R3_7_ortusen_pencereler.csv'); out(el, 'R3_7_uygunluk_gecisleri.csv')

    line(f'R3.8 — KLİNİK ALT GRUPLAR (en az {R3_MIN_OLAY} pozitif ve negatif)')
    cg = r3_8_clinical_groups(S, P, models)
    print(cg.round(4).to_string(index=False)); out(cg, 'R3_8_klinik_alt_gruplar.csv')

    with open(os.path.join(R3_DIR, 'R3_ayarlar.json'), 'w', encoding='utf-8') as fh:
        json.dump({'R3_BOOT': R3_BOOT, 'R3_DEGISIM_ESIGI': R3_DEGISIM_ESIGI, 'R3_MIN_OLAY': R3_MIN_OLAY,
                   'OOF_tekrar_sayisi': n_rep, 'SEED': SEED, 'LANDMARKS': LANDMARKS, 'HORIZON_H': HORIZON_H,
                   'Modeller': models}, fh, ensure_ascii=False, indent=2)
    print(f"\nR3 analizleri tamamlandı. Çıktılar '{R3_DIR}/' klasöründe.")
    print('Not: Risk tahminleri klinik kötüleşme riskini ifade eder; nedensel hastalık ilerlemesi, '
          'hastalık evresi veya tedavi etkisi olarak yorumlanmamalıdır.')
