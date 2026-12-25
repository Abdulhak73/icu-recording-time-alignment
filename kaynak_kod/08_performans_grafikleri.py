# ==============================================================================
# 08_performans_grafikleri.py — Performans, landmark, alt grup ve risk seyri grafikleri
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 4.2–4.4; Şekil 4.1–4.9b
# Ürettiği çıktılar : 01_roc_pr_kalibrasyon.png … 09_karmasiklik_matrisi.png (çağrılar 11_ana_akis.py içinde)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# ------------------------------------------------------------------------------
# 8. PERFORMANS GRAFİKLERİ
# ------------------------------------------------------------------------------
# Şekil 4.1 → 01_roc_pr_kalibrasyon.png
def plot_curves(y, preds, path):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    for m, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr, label=f'{m} ({roc_auc_score(y, p):.3f})')
        pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, label=f'{m} ({average_precision_score(y, p):.3f})')
        fp_, mp_ = calibration_curve(y, p, n_bins=10, strategy='quantile'); ax[2].plot(mp_, fp_, marker='o', ms=3, label=m)
    ax[0].plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax[1].axhline(y.mean(), color='k', ls='--', lw=0.8)
    lim = max(p.max() for p in preds.values()); ax[2].plot([0, lim], [0, lim], 'k--', lw=0.8)
    for a, (t, xl, yl) in zip(ax, [('ROC (havuzlanmış OOF)', 'Yanlış pozitif oranı', 'Duyarlılık'),
                                   ('Precision–Recall', 'Duyarlılık', 'PPD'),
                                   ('Kalibrasyon (Platt sonrası)', 'Tahmin edilen risk', 'Gözlenen oran')]):
        a.set_title(t, fontweight='bold'); a.set_xlabel(xl); a.set_ylabel(yl); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


# Şekil 4.2 → 02_dca_klinik_fayda.png (Bölüm 3.4.3, karar eğrisi analizi)
def plot_decision_curve(y, preds, path, thresholds=np.linspace(0.01, 0.70, 70)):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    N = len(y)
    prev = y.mean()
    ax.plot(thresholds, prev - (1 - prev) * (thresholds / (1 - thresholds)), 'k--',
            label='Tümüne müdahale', alpha=0.6)
    ax.axhline(0, color='gray', linestyle=':', label='Hiçbirine müdahale')
    colors = plt.cm.tab10(np.arange(len(preds)) % 10)
    for c, (name, p) in zip(colors, preds.items()):
        nb = [(np.sum((p >= pt) & (y == 1)) / N) - (np.sum((p >= pt) & (y == 0)) / N) * (pt / (1 - pt))
              for pt in thresholds]
        ax.plot(thresholds, nb, label=name, color=c, lw=1.8)
    ax.set_xlim(0, 0.65)
    ax.set_ylim(-0.05, max(prev * 1.15, 0.05))
    ax.set_xlabel('Risk eşiği ($p_t$)', fontweight='bold')
    ax.set_ylabel('Net fayda', fontweight='bold')
    ax.set_title('Karar Eğrisi Analizi (DCA) — Net Klinik Fayda', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


# Şekil 4.5 → 03_landmark_performans.png
def plot_landmark_performance(lm_df, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    markers = ['o', 's', '^', 'v', 'D', 'x', '*', '<', '>']
    for ax, met in zip(axes, ['AUROC', 'AUPRC']):
        for idx, m in enumerate(lm_df['Model'].unique()):
            sub = lm_df[lm_df['Model'] == m]
            ax.plot(sub['Landmark'], sub[met], marker=markers[idx % len(markers)], label=m, lw=1.6, ms=6)
        if met == 'AUPRC':
            prev = lm_df.drop_duplicates('Landmark')
            ax.plot(prev['Landmark'], prev['Prevalans'], 'k:', label='Prevalans')
        ax.set_title(f"Landmark'a göre {met}", fontweight='bold')
        ax.set_xlabel('Landmark (ICU girişinden itibaren)'); ax.set_ylabel(met)
        ax.grid(True, linestyle='--', alpha=0.5); ax.legend(fontsize=7.5, loc='best')
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


# Şekil 4.3 → 04_ablasyon_orman_grafigi.png
def plot_ablation_forest(diff_df, path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.5 * len(diff_df) + 2.5))
    y_pos = np.arange(len(diff_df))
    for ax, m in zip(axes, ['AUROC', 'AUPRC']):
        means, lows, highs = diff_df[f'{m}_mean'], diff_df[f'{m}_lo'], diff_df[f'{m}_hi']
        ax.errorbar(means, y_pos, xerr=[means - lows, highs - means], fmt='o', color='#2b5c8f',
                    ecolor='#d95f02', elinewidth=2, capsize=4, ms=6)
        ax.axvline(0, color='black', linestyle='--', lw=1)
        ax.set_yticks(y_pos); ax.set_yticklabels(diff_df['Karşılaştırma'], fontsize=9)
        ax.set_xlabel(f'Δ{m} (%95 GA, kümeli bootstrap)', fontweight='bold')
        ax.set_title(f'Ablasyon karşılaştırması ({m})', fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


# Şekil 4.4 → 05_ogrenme_egrileri.png
def plot_learning_curves(history, model_name, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    best_ep = int(np.argmax(history['val_auprc'])) + 1
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Eğitim kaybı')
    axes[0].plot(epochs, history['val_loss'], 'r--', label='Doğrulama kaybı')
    axes[0].set_title('Kayıp (BCEWithLogits)', fontweight='bold')
    axes[1].plot(epochs, history['val_auprc'], 'g-', label='Doğrulama AUPRC')
    axes[1].set_title('Doğrulama AUPRC', fontweight='bold')
    for a in axes:
        a.axvline(best_ep, color='gray', ls=':', label=f'Seçilen epok ({best_ep})')
        a.set_xlabel('Epok'); a.legend(); a.grid(True, linestyle='--', alpha=0.4)
    fig.suptitle(f'Öğrenme eğrileri — {model_name} (temsilî: tekrar 1, kat 1)', fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


# Şekil 4.6 → 06_alt_grup_orman_grafigi.png
def plot_subgroup_forest(df, overall, model_name, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.45 * len(df) + 2.5))
    yy = np.arange(len(df))
    labels = [f'{a} (n={n}, +{p})' for a, n, p in zip(df['Alt grup'], df['n'], df['Pozitif'])]
    for ax, met in zip(axes, ['AUROC', 'AUPRC']):
        ax.errorbar(df[met], yy, xerr=[df[met] - df[f'{met}_lo'], df[f'{met}_hi'] - df[met]],
                    fmt='s', color='#2b5c8f', ecolor='#7f7f7f', elinewidth=1.8, capsize=3, ms=6)
        ax.axvline(overall[met], color='#d62728', ls='--', lw=1, label=f'Tüm kohort ({overall[met]:.3f})')
        if met == 'AUPRC':
            ax.scatter(df['Prevalans'], yy, marker='|', s=150, color='k', label='Alt grup prevalansı')
        ax.set_yticks(yy); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
        ax.set_xlabel(f'{met} (%95 GA, kümeli bootstrap)', fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4); ax.legend(fontsize=8, loc='lower right')
    fig.suptitle(f'Alt grup analizi — {model_name}', fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches='tight'); plt.show()


# Şekil 4.8 → 07_landmark_risk_seyri.png
def plot_risk_trajectories(samples, y, p, model_name, path):
    """Aynı yatışın ardışık landmark tahminlerini birleştirerek risk seyrini gösterir."""
    df = samples[['stay_id', 'lm']].assign(y=y, p=p)
    df = df[df.groupby('stay_id').lm.transform('size') >= 2].copy()
    if df.empty:
        print('  Risk seyri: en az iki landmark tahmini olan yatış yok, grafik atlandı.')
        return
    df['Grup'] = np.where(df.groupby('stay_id').y.transform('max') == 1,
                          'Takipte kötüleşen', 'Kötüleşmeyen')
    colors = {'Takipte kötüleşen': '#C44E52', 'Kötüleşmeyen': '#2E8B57'}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for grp, g in df.groupby('Grup'):
        s = g.groupby('lm').p.agg(['mean', 'std', 'size'])
        ci = 1.96 * s['std'].fillna(0) / np.sqrt(s['size'])
        axes[0].errorbar(s.index, s['mean'], yerr=ci, marker='o', capsize=4, lw=2, color=colors[grp],
                         label=f'{grp} ({g.stay_id.nunique()} yatış)')
        for L, row in s.iterrows():
            axes[0].annotate(f'n={int(row["size"])}', (L, row['mean']), textcoords='offset points',
                             xytext=(5, 6), fontsize=7, color=colors[grp])
    axes[0].set_title('Grup ortalaması (± %95 GA)', fontweight='bold')
    rng = np.random.default_rng(SEED)
    for grp, g in df.groupby('Grup'):
        sids = g.stay_id.unique()
        for sid in rng.choice(sids, min(N_TRAJ_LINES, len(sids)), replace=False):
            d = g[g.stay_id == sid].sort_values('lm')
            axes[1].plot(d.lm, d.p, color=colors[grp], alpha=0.35, lw=1)
            pos = d[d.y == 1]
            axes[1].scatter(pos.lm, pos.p, color=colors[grp], s=18, zorder=3)
    axes[1].set_title(f'Bireysel seyirler (grup başına en çok {N_TRAJ_LINES}; nokta = o landmark sonrası kötüleşme)',
                      fontweight='bold', fontsize=10)
    for a in axes:
        a.set_xticks(LANDMARKS); a.set_xlabel('Landmark (ICU girişinden itibaren saat)')
        a.set_ylabel('Kalibre risk (OOF)'); a.grid(True, linestyle='--', alpha=0.4)
    axes[0].legend(fontsize=9)
    fig.suptitle(f'Landmark risk seyri — {model_name}', fontweight='bold')
    fig.text(0.01, 0.005, 'Not: Landmark öncesi vazopressör başlananlar sonraki landmarklarda kohorttan çıktığı için '
                          'kötüleşen yatışların seyri genellikle olaydan önce sona erer.', fontsize=8)
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(path, dpi=300); plt.show()


def pick_trajectory_stays(samples, y, p):
    df = samples[['stay_id', 'lm']].assign(y=y, p=p).sort_values(['stay_id', 'lm'])
    rows = []
    for sid, d in df.groupby('stay_id'):
        rows.append({'stay_id': sid, 'k': len(d), 'pos': int(d.y.max()),
                     'rise': d.p.iloc[-1] - d.p.iloc[0], 'last': d.p.iloc[-1]})
    c = pd.DataFrame(rows)
    multi = c[c.k >= 2]
    pool = multi if len(multi) else c
    det = pool[pool.pos == 1]
    det_sid = (det.sort_values(['rise', 'last']).stay_id.iloc[-1] if len(det)
               else c.sort_values('last').stay_id.iloc[-1])
    st = pool[pool.pos == 0]
    st_sid = (st.sort_values(['k', 'last'], ascending=[False, True]).stay_id.iloc[0] if len(st)
              else c.sort_values('last').stay_id.iloc[0])
    return det_sid, st_sid


# Şekil 4.9a / 4.9b → 08a_bireysel_seyir_kotulesen.png, 08b_bireysel_seyir_stabil.png
def plot_patient_trajectory(sid, title, samples, vals, mask, y, p, thr, LN, path):
    """Bir yatışın tüm landmark tahminleri ve ICU girişinden itibaren klinik seyri."""
    rows = np.where(samples.stay_id.values == sid)[0]
    rows = rows[np.argsort(samples.lm.values[rows])]
    lms = samples.lm.values[rows]
    T = int(lms.max())
    F = len(DYN_COLS)
    full = np.full((T, F), np.nan); fmask = np.zeros((T, F))
    for r, L in zip(rows, lms):
        full[L - WINDOW_H:L] = vals[r]; fmask[L - WINDOW_H:L] = mask[r]
    hours = np.arange(T)

    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True,
                             gridspec_kw={'height_ratios': [1.1, 1, 1, 1]})
    ax = axes[0]
    ax.plot(lms, p[rows], '-o', color='#d62728', lw=2, ms=8, label='Kalibre risk (landmark tahmini)')
    ax.axhline(thr[rows[0]], color='gray', ls='--', lw=1, label=f'Eşik ({thr[rows[0]]:.2f})')
    for r, L in zip(rows, lms):
        ax.annotate(f'{p[r]:.2f}\nsonuç: {"+" if y[r] else "−"}\nnot: {int(LN[r])}', (L, p[r]),
                    textcoords='offset points', xytext=(6, 6), fontsize=8)
    ax.axvspan(lms[-1], lms[-1] + HORIZON_H, color='#d62728', alpha=0.07, label='Son tahmin ufku (24 sa)')
    ax.set_ylim(0, 1.05); ax.set_ylabel('Risk', fontweight='bold')
    ax.set_title(f'{title} — stay_id {sid}', fontweight='bold')
    ax.legend(fontsize=8, loc='upper left'); ax.grid(True, linestyle='--', alpha=0.4)

    # [KULLANILMIYOR] "twin" parametresi fonksiyon içinde okunmuyor (zararsız; dokunulmadı).
    def draw(a, var, color, marker, twin=False):
        j = DYN_COLS.index(var)
        a.plot(hours, full[:, j], color=color, lw=1.3, label=f'{DYN_LABELS[var]} ({UNITS[var]})')
        m = fmask[:, j] > 0
        a.scatter(hours[m], full[m, j], color=color, s=14, marker=marker, zorder=3)
        return a.get_legend_handles_labels()

    draw(axes[1], 'heart_rate', '#1f77b4', 'o'); draw(axes[1], 'mean_bp', '#9467bd', 's')
    axes[1].axhline(65, color='#9467bd', ls=':', lw=0.8)
    axes[1].set_ylabel('Hemodinamik', fontweight='bold'); axes[1].legend(fontsize=8, loc='upper right')
    draw(axes[2], 'spo2', '#17becf', 'o'); draw(axes[2], 'resp_rate', '#8c564b', '^')
    axes[2].set_ylabel('Solunum', fontweight='bold'); axes[2].legend(fontsize=8, loc='upper right')
    tw = axes[3].twinx()
    h1, l1 = draw(axes[3], 'lactate', '#d62728', '^')
    h2, l2 = draw(tw, 'urine_output', '#2ca02c', 'd')
    axes[3].set_ylabel('Laktat (mmol/L)', fontweight='bold'); tw.set_ylabel('İdrar (mL/sa)', fontweight='bold')
    axes[3].legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')
    axes[3].set_xlabel('ICU girişinden itibaren saat (nokta = gerçek ölçüm)', fontweight='bold')
    for a in axes:
        for L in lms:
            a.axvline(L, color='k', ls=':', lw=0.7)
        a.grid(True, linestyle='--', alpha=0.3)
    axes[0].set_xlim(0, lms[-1] + HORIZON_H)
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches='tight'); plt.show()


# Şekil 4.7 → 09_karmasiklik_matrisi.png
def plot_confusion(y, pred, threshold, model_name, path):
    y_hat = (np.asarray(pred) >= np.asarray(threshold)).astype(int)
    cm = confusion_matrix(y, y_hat, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['Tahmin: Negatif', 'Tahmin: Pozitif'],
                yticklabels=['Gerçek: Negatif', 'Gerçek: Pozitif'], annot_kws={'size': 13})
    ax.set_title(f'Karmaşıklık matrisi — {model_name}\n(her katın doğrulama eşiği, hedef duyarlılık '
                 f'{TARGET_SENS:.0%})', fontweight='bold', fontsize=10)
    ax.set_xlabel('Model tahmini'); ax.set_ylabel('Gerçek sınıf')
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches='tight'); plt.show()
