# ==============================================================================
# 15_R_grafikler.py — R2 / R4 / R5 grafikleri (kayıtlı CSV/NPZ dosyalarından, eğitimsiz)
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Şekil 4.12, 4.13, 4.14, 4.17, 4.18, 4.19
# Ürettiği çıktılar : R4_R2_R5/G_R2_orman.png (Ş4.13), G_R5_4_kalibrasyon.png (Ş4.14), G_R4_1_atif_vs_katki.png (Ş4.17),
#                     G_R4_4_ig_referanslari.png (Ş4.18), G_R4_5_kararlilik.png (Ş4.19), G_R2_roc_pr_kalibrasyon.png,
#                     G_R2_kat_performans_sure.png, G_R4_3_permutasyon.png, G_R4_7_deger_maske_sure.png;
#                     R5/G_R5_alarm_yuku.png (Ş4.12)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# ==============================================================================
# 15. R2 / R4 / R5 GRAFİKLERİ (kayıtlı CSV/NPZ dosyalarından; eğitim gerektirmez)
# ==============================================================================
def _parse_ci(s):
    """'+0.003 (-0.009, +0.003)' → (0.003, -0.009, 0.003)"""
    m = re.findall(r'[-+]?\d*\.\d+|[-+]?\d+', str(s))
    return tuple(float(v) for v in m[:3]) if len(m) >= 3 else (np.nan, np.nan, np.nan)


def run_r4_grafikler():
    d = R4_DIR
    f = lambda nm: os.path.join(d, nm)
    ok = lambda nm: os.path.exists(f(nm))
    save = lambda fig, nm: (fig.savefig(f(nm), dpi=300, bbox_inches='tight'), plt.show(), print(f'  Grafik: {f(nm)}'))
    print(f"\n[Grafikler] '{d}/' klasöründeki dosyalardan çiziliyor...")

    # --- R2: ROC / PR / kalibrasyon (havuzlanmış OOF) ---
    if ok('oof_R4_R2.npz') and ok('kat_kimlikleri_tekrar1.csv'):
        z = np.load(f('oof_R4_R2.npz')); y = pd.read_csv(f('kat_kimlikleri_tekrar1.csv')).label.values
        fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
        for m in z.files:
            p = z[m]
            if np.isnan(p).any():
                continue
            fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
            ls = '--' if 'yalnız' in m else '-'
            ax[0].plot(fpr, tpr, ls, lw=1.6, label=f'{m} ({roc_auc_score(y, p):.3f})')
            ax[1].plot(rc, pr, ls, lw=1.6, label=f'{m} ({average_precision_score(y, p):.3f})')
            fp_, mp_ = calibration_curve(y, p, n_bins=10, strategy='quantile')
            ax[2].plot(mp_, fp_, marker='o', ms=3, ls=ls, label=m)
        ax[0].plot([0, 1], [0, 1], 'k:', lw=0.8); ax[1].axhline(y.mean(), color='k', ls=':', lw=0.8)
        mx = max(a.get_xlim()[1] for a in ax[2:]); ax[2].plot([0, mx], [0, mx], 'k:', lw=0.8)
        for a, t, xl, yl in zip(ax, ['ROC (havuzlanmış OOF)', 'Precision–Recall', 'Kalibrasyon (Platt sonrası)'],
                                ['Yanlış pozitif oranı', 'Duyarlılık', 'Tahmin edilen risk'],
                                ['Duyarlılık', 'PPD', 'Gözlenen oran']):
            a.set_title(t, fontweight='bold'); a.set_xlabel(xl); a.set_ylabel(yl); a.legend(fontsize=7); a.grid(ls='--', alpha=0.4)
        fig.suptitle('R2 — Referans modeller ve derin modeller (tekrar 1)', fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R2_roc_pr_kalibrasyon.png')

    # --- R2: kat bazında AUROC/AUPRC ve eğitim süresi ---
    if ok('R2_R4_8_kat_sonuclari.csv'):
        P = pd.read_csv(f('R2_R4_8_kat_sonuclari.csv'))
        order = P.groupby('Model').AUROC.mean().sort_values(ascending=False).index
        fig, ax = plt.subplots(1, 3, figsize=(20, 0.45 * len(order) + 2.5), sharey=True)
        for a, c in zip(ax, ['AUROC', 'AUPRC', 'Eğitim süresi (sn)']):
            sns.boxplot(data=P, x=c, y='Model', order=order, color='#A1C9F4', ax=a, fliersize=0)
            sns.stripplot(data=P, x=c, y='Model', order=order, color='#1F4E79', size=4, ax=a)
            a.set_title(c, fontweight='bold'); a.grid(ls='--', alpha=0.4); a.set_ylabel('')
        ax[2].set_xscale('log')
        fig.suptitle('R2 / R4.8 — Kat bazında performans ve hesaplama maliyeti', fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R2_kat_performans_sure.png')

    # --- R2: tam modele göre farklar (orman grafiği) ---
    if ok('R2_karsilastirmalar.csv'):
        C = pd.read_csv(f('R2_karsilastirmalar.csv'))
        fig, ax = plt.subplots(1, 2, figsize=(15, 0.5 * len(C) + 2))
        for a, col, lab in zip(ax, ['ΔAUROC (%95 GA)', 'ΔAUPRC (%95 GA)'], ['ΔAUROC', 'ΔAUPRC']):
            v = np.array([_parse_ci(s) for s in C[col]])
            yy = np.arange(len(C))
            a.errorbar(v[:, 0], yy, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', color='#2B5C8A',
                       ecolor='#D55E00', capsize=4, lw=2)
            a.axvline(0, color='k', ls='--', lw=1); a.set_yticks(yy); a.set_yticklabels(C['Karşılaştırma'], fontsize=8)
            a.invert_yaxis(); a.set_xlabel(f'{lab} (%95 GA, kümeli bootstrap)'); a.grid(ls='--', alpha=0.4)
        fig.suptitle('R2 — GRU TS+Statik+Not(sıralı) ile karşılaştırmalar (pozitif = tam model daha iyi)', fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R2_orman.png')

    # --- R4.3: permütasyon ---
    if ok('R4_3_permutasyon_ham.csv'):
        Q = pd.read_csv(f('R4_3_permutasyon_ham.csv'))
        fig, ax = plt.subplots(1, 2, figsize=(16, 4.8), sharey=True)
        for a, c in zip(ax, ['ΔAUROC', 'ΔAUPRC']):
            sns.boxplot(data=Q, x=c, y='İşlem', hue='Model', ax=a, fliersize=2)
            a.axvline(0, color='k', lw=0.8); a.set_title(c, fontweight='bold'); a.grid(ls='--', alpha=0.4); a.set_ylabel('')
        ax[1].get_legend().remove() if ax[1].get_legend() else None
        fig.suptitle('R4.2 / R4.3 — Test katında modalite permütasyonu ve metnin çıkarılması (negatif = performans kaybı)',
                     fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R4_3_permutasyon.png')

    # --- R4.1 / R4.4: atıf payı vs gerçek katkı, referans girdiler ---
    if ok('R4_4_ig_referanslari_ham.csv'):
        B = pd.read_csv(f('R4_4_ig_referanslari_ham.csv'))
        long = B.melt(id_vars=['Model', 'Kat', 'Referans'], value_vars=['Zaman serisi', 'Klinik notlar', 'Statik'],
                      var_name='Modalite', value_name='Pay (%)')
        models = list(B.Model.unique())
        fig, ax = plt.subplots(1, len(models), figsize=(8 * len(models), 5), sharey=True, squeeze=False)
        for a, m in zip(ax[0], models):
            sns.barplot(data=long[long.Model == m], x='Pay (%)', y='Referans', hue='Modalite', errorbar='sd', ax=a)
            a.set_title(m, fontweight='bold'); a.grid(ls='--', alpha=0.4); a.set_ylabel('')
        fig.suptitle('R4.4 — IG modalite payları referans girdiye göre (ort. ± SS, 5 kat)', fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R4_4_ig_referanslari.png')
        if ok('R4_3_permutasyon_ham.csv'):
            Q = pd.read_csv(f('R4_3_permutasyon_ham.csv'))
            mp = {'Permütasyon: Klinik notlar': 'Klinik notlar', 'Permütasyon: Zaman serisi': 'Zaman serisi',
                  'Permütasyon: Statik': 'Statik'}
            q = Q[Q['İşlem'].isin(mp)].assign(Modalite=lambda x: x['İşlem'].map(mp))
            loss = q.groupby(['Model', 'Modalite'])['ΔAUROC'].mean().mul(-1)
            share = B[B.Referans.str.startswith('Ana')].groupby('Model')[['Zaman serisi', 'Klinik notlar', 'Statik']].mean()
            mods = ['Zaman serisi', 'Klinik notlar', 'Statik']
            fig, ax = plt.subplots(len(models), 2, figsize=(13, 3.2 * len(models)), squeeze=False)
            for i, m in enumerate(models):
                ax[i, 0].barh(mods, [share.loc[m, c] for c in mods], color='#55A868')
                ax[i, 0].set_xlabel('IG atıf payı (%)'); ax[i, 0].set_title(f'{m} — atıf payı', fontweight='bold')
                lv = [loss.get((m, c), np.nan) for c in mods]
                ax[i, 1].barh(mods, lv, color=['#C44E52' if v > 0 else '#8C8C8C' for v in lv])
                ax[i, 1].axvline(0, color='k', lw=0.8)
                ax[i, 1].set_xlabel('Permütasyonda AUROC kaybı (pozitif = modalite performansa katkı sağlıyor)')
                ax[i, 1].set_title(f'{m} — gerçek katkı', fontweight='bold')
                for a in ax[i]:
                    a.invert_yaxis(); a.grid(ls='--', alpha=0.4)
            fig.suptitle('R4.1 — Atıf payı ile gerçek performans katkısının karşılaştırılması', fontweight='bold')
            plt.tight_layout(); save(fig, 'G_R4_1_atif_vs_katki.png')

    # --- R4.5: kararlılık ısı haritası ---
    if ok('R4_5_degisken_onemleri.csv'):
        V = pd.read_csv(f('R4_5_degisken_onemleri.csv'), index_col=0)
        R = V.rank(ascending=False)
        R = R.loc[R.mean(axis=1).sort_values().index]
        fig, ax = plt.subplots(figsize=(max(8, 0.9 * R.shape[1] + 4), 0.32 * len(R) + 2))
        sns.heatmap(R, cmap='viridis_r', annot=True, fmt='.0f', annot_kws={'size': 6}, cbar_kws={'label': 'Önem sırası'}, ax=ax)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=7)
        title = 'R4.5 — Değişken önem sıralamasının katlar ve tohumlar arası kararlılığı'
        if ok('R4_5_kararlilik.csv'):
            S = pd.read_csv(f('R4_5_kararlilik.csv'))
            title += '\n' + ' | '.join(f"{r.Model} – {r['Karşılaştırma']}: ρ={r['ρ ortalama']:.2f}" for _, r in S.iterrows())
        ax.set_title(title, fontweight='bold', fontsize=9)
        plt.tight_layout(); save(fig, 'G_R4_5_kararlilik.png')

    # --- R4.7: değer / maske / süre ---
    if ok('R4_7_deger_maske_sure_ham.csv'):
        A = pd.read_csv(f('R4_7_deger_maske_sure_ham.csv'))
        cols = ['Değer', 'Ölçüm maskesi', 'Geçen süre']
        A[cols] = A[cols].div(A[cols].sum(axis=1), axis=0) * 100
        m = A.groupby('Model')[cols].mean()
        fig, ax = plt.subplots(figsize=(9, 0.8 * len(m) + 1.8))
        m.plot.barh(stacked=True, ax=ax, color=['#4C72B0', '#A1C9F4', '#DD8452'])
        for i, (_, r) in enumerate(m.iterrows()):
            x0 = 0
            for c in cols:
                ax.text(x0 + r[c] / 2, i, f'{r[c]:.0f}%', ha='center', va='center', fontsize=8, color='white')
                x0 += r[c]
        ax.set_xlabel('Zaman serisi atfı içindeki pay (%)'); ax.set_ylabel('')
        ax.set_title('R4.7 — Fizyolojik değer, ölçüm maskesi ve geçen süre katkıları', fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R4_7_deger_maske_sure.png')

    # --- R5.4: kalibrasyon öncesi / sonrası ---
    if ok('R5_4_kalibrasyon_ham.csv'):
        C = pd.read_csv(f('R5_4_kalibrasyon_ham.csv'))
        mets = ['Brier', 'ECE', 'Kal. eğimi', 'CITL']
        fig, ax = plt.subplots(1, 4, figsize=(22, 0.45 * C.Model.nunique() + 2.5), sharey=True)
        for a, c in zip(ax, mets):
            sns.barplot(data=C, x=c, y='Model', hue='Aşama', errorbar='sd', ax=a)
            if c == 'Kal. eğimi':
                a.axvline(1, color='k', ls='--', lw=0.8)
            if c == 'CITL':
                a.axvline(0, color='k', ls='--', lw=0.8)
            a.set_title(c, fontweight='bold'); a.grid(ls='--', alpha=0.4); a.set_ylabel('')
            if a is not ax[0] and a.get_legend():
                a.get_legend().remove()
        fig.suptitle('R5.4 — Platt kalibrasyonu öncesi ve sonrası (test katı, ort. ± SS)', fontweight='bold')
        plt.tight_layout(); save(fig, 'G_R5_4_kalibrasyon.png')


def run_r5_grafik(out=None):
    out = out or os.path.join(OUT_DIR, 'R5')
    fn = os.path.join(out, 'R5_esik_karsilastirma.csv')
    if not os.path.exists(fn):
        return
    R = pd.read_csv(fn)
    fig, ax = plt.subplots(1, 3, figsize=(19, 5))
    for m, g in R.groupby('Model'):
        g = g.sort_values('Hedef duyarlılık'); ls = '-' if 'Not' in m else '--'
        ax[0].plot(g['Hedef duyarlılık'] * 100, g['YP_başına_DP'], ls, marker='o', label=m)
        ax[1].plot(g['Hedef duyarlılık'] * 100, g['Alarm_100_örnek'], ls, marker='o', label=m)
        ax[2].plot(g['Hedef duyarlılık'] * 100, g['Kesinlik_PPD'], ls, marker='o', label=m)
    for a, t in zip(ax, ['Doğru alarm başına yanlış alarm', '100 hasta-landmark başına alarm', 'Kesinlik (PPD)']):
        a.set_title(t, fontweight='bold'); a.set_xlabel('Hedef duyarlılık (%)'); a.grid(ls='--', alpha=0.4)
        a.set_xticks([60, 70, 80, 90])
    ax[0].legend(fontsize=7)
    fig.suptitle('R5.1–R5.3 — Hedef duyarlılığa göre alarm yükü (eşikler her katın iç doğrulama kümesinden seçildi)', fontweight='bold')
    plt.tight_layout(); p = os.path.join(out, 'G_R5_alarm_yuku.png')
    fig.savefig(p, dpi=300, bbox_inches='tight'); plt.show(); print(f'  Grafik: {p}')
