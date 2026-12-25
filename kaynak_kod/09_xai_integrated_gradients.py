# ==============================================================================
# 09_xai_integrated_gradients.py — Integrated Gradients (küresel) ve vaka analizleri
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.5.1, 3.5.3; Şekil 4.10a–4.10f
# Ürettiği çıktılar : 10_xai_<model>.png (Şekil 4.10a/b), xai_degisken_paylari.csv, xai_modalite_paylari.csv,
#                     xai_not_sirasi_<model>.csv, 10_vaka_TP/FP/FN/TN.png (Şekil 4.10c–f), vaka_*.txt
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Gizlilik: vaka_*.txt dosyaları stay_id içerir (hasta düzeyi); paylaşmayın. Ham not metni
# yalnızca SAVE_NOTE_TEXT=True ise yazılır (varsayılan False).
# ==============================================================================

# ------------------------------------------------------------------------------
# 9. XAI: INTEGRATED GRADIENTS
# ------------------------------------------------------------------------------
# Referans: eğitim katı ortalaması (metin = 0); bkz. 11_ana_akis.py
def compute_ig(model, Xd, Xs, Xt, LN, base):
    model.eval()
    ig = IntegratedGradients(model)
    b = tuple(torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in base)
    A = {'d': [], 's': [], 't': []}; deltas, base_logits = [], []
    for i in range(0, len(Xd), IG_BATCH):
        inp = tuple(torch.tensor(a[i:i + IG_BATCH], dtype=torch.float32, device=DEVICE) for a in (Xd, Xs, Xt))
        ln = torch.tensor(LN[i:i + IG_BATCH], device=DEVICE)
        bl = tuple(bb.expand_as(x).contiguous() for bb, x in zip(b, inp))
        with torch.no_grad():
            base_logits.append(model(*bl, ln).cpu().numpy().ravel())
        with torch.backends.cudnn.flags(enabled=False):
            (ad, as_, at), dl = ig.attribute(inp, baselines=bl, additional_forward_args=(ln,),
                                             n_steps=IG_STEPS, internal_batch_size=IG_BATCH,
                                             return_convergence_delta=True)
        A['d'].append(ad.detach().cpu().numpy()); A['s'].append(as_.detach().cpu().numpy())
        A['t'].append(at.detach().cpu().numpy()); deltas.append(dl.detach().cpu().numpy())
    logits = predict_logits(model, Xd, Xs, Xt, LN)
    return (np.concatenate(A['d']), np.concatenate(A['s']), np.concatenate(A['t']),
            np.concatenate(deltas), logits, np.concatenate(base_logits))


def deep_variable_attr(A_d, A_s, A_t):
    F = len(DYN_COLS)
    dyn = (A_d[:, :, :F] + A_d[:, :, F:2 * F] + A_d[:, :, 2 * F:]).sum(1)
    return np.concatenate([dyn, A_s, A_t.sum((1, 2))[:, None]], axis=1)


# Şekil 4.10a (GRU) / 4.10b (LSTM)
def plot_deep_xai(name, A_d, A_s, A_t, stat_cols, path):
    F = len(DYN_COLS)
    labels = [DYN_LABELS[c] for c in DYN_COLS]
    val_part = A_d[:, :, :F].sum(1)
    pat_part = (A_d[:, :, F:2 * F] + A_d[:, :, 2 * F:]).sum(1)
    total = val_part + pat_part
    order = np.argsort(-np.abs(total).mean(0))
    imp = pd.DataFrame({'Değişken': np.array(labels)[order],
                        'Değer': np.abs(val_part).mean(0)[order],
                        'Ölçüm örüntüsü (maske+süre)': np.abs(pat_part).mean(0)[order]})
    mod = pd.DataFrame({'Zaman serisi': np.abs(A_d.sum((1, 2))),
                        'Klinik notlar': np.abs(A_t.sum((1, 2))),
                        'Statik': np.abs(A_s.sum(1))})
    mod_share = mod.div(mod.sum(1) + 1e-12, axis=0).mean() * 100
    fig = plt.figure(figsize=(22, 13)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    imp.set_index('Değişken').plot.barh(ax=ax, color=['#4C72B0', '#A1C9F4']); ax.invert_yaxis()
    ax.set_xlabel('Ort. |IG|'); ax.set_title('A) Değer vs ölçüm örüntüsü', fontweight='bold')
    ax = fig.add_subplot(gs[0, 1])
    long = pd.DataFrame(total, columns=labels).melt(var_name='Değişken', value_name='IG')
    sns.boxplot(data=long, x='IG', y='Değişken', order=list(imp['Değişken']), color='#DD8452', fliersize=1, ax=ax)
    ax.axvline(0, color='k', lw=0.8); ax.set_title('B) Yön: hasta başına işaretli IG (+ risk artırır)', fontweight='bold')
    ax = fig.add_subplot(gs[0, 2])
    sns.barplot(x=mod_share.values, y=mod_share.index, color='#55A868', ax=ax)
    ax.set_xlabel('Ortalama pay (%)'); ax.set_title('C) Modalite payı', fontweight='bold')
    ax = fig.add_subplot(gs[1, :2])
    heat = pd.DataFrame(np.abs(A_d[:, :, :F] + A_d[:, :, F:2 * F] + A_d[:, :, 2 * F:]).mean(0).T, index=labels,
                        columns=[f'{h - WINDOW_H}' for h in range(WINDOW_H)]).loc[list(imp['Değişken'])]
    sns.heatmap(heat, cmap='rocket_r', ax=ax, cbar_kws={'label': 'Ort. |IG|'})
    ax.set_xlabel("Landmark'a göre saat"); ax.set_ylabel(''); ax.set_title('D) Zaman × değişken atıf ısı haritası', fontweight='bold')
    ax = fig.add_subplot(gs[1, 2])
    st = pd.DataFrame({'Değişken': [STAT_LABELS[c] for c in stat_cols], 'IG': A_s.mean(0),
                       'abs': np.abs(A_s).mean(0)}).sort_values('abs', ascending=False)
    sns.barplot(data=st, x='IG', y='Değişken', color='#8172B3', ax=ax)
    ax.axvline(0, color='k', lw=0.8); ax.set_title('E) Statik değişkenler (işaretli ort. IG)', fontweight='bold')
    fig.suptitle(f'Integrated Gradients — {name}', fontsize=14, fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()
    return mod_share


def note_position_attr(A_t, LN):
    per_note = np.abs(A_t.sum(2))
    out = np.zeros(MAX_NOTES); cnt = np.zeros(MAX_NOTES)
    for i, k in enumerate(LN):
        for j in range(k):
            pos = k - 1 - j
            out[pos] += per_note[i, j]; cnt[pos] += 1
    return pd.DataFrame({'Not sırası (0 = en yeni)': np.arange(MAX_NOTES), 'Örnek sayısı': cnt.astype(int),
                         'Ort. |IG|': out / np.maximum(cnt, 1)})


# ------------------------------------------------------------------------------
# 10. VAKA ANALİZİ (IG)
# ------------------------------------------------------------------------------
def describe_value(var, i, vals, mask, S_raw, stat_cols, note_lists):
    if var in DYN_COLS:
        j = DYN_COLS.index(var)
        v, m = vals[i, :, j], mask[i, :, j]
        nm = int(m.sum())
        if var == 'urine_output':
            return f'toplam {np.nansum(v):.0f} mL, {nm}/{WINDOW_H} sa kayıt'
        if var == 'fluid_balance':
            return f'landmark anında {v[-1]:+.0f} mL (ICU girişinden beri)'
        if np.all(np.isnan(v)):
            return 'ölçüm yok (medyan atandı)'
        return (f'son {v[~np.isnan(v)][-1]:.1f}, min {np.nanmin(v):.1f}, maks {np.nanmax(v):.1f} {UNITS[var]}; '
                f'{nm}/{WINDOW_H} sa ölçüm')
    if var == 'text':
        return f'{len(note_lists[i])} radyoloji raporu' if note_lists[i] else 'not yok'
    x = S_raw[i, stat_cols.index(var)]
    return f'{x:.0f}' if var == 'age' else ('evet' if x >= 0.5 else 'hayır')


def select_cases(pool, y, p, thr):
    pred = p[pool] >= thr[pool]
    yp = y[pool]
    out = {}
    for name, cond, pick in [('Gerçek pozitif (TP)', (yp == 1) & pred, np.argmax),
                             ('Yanlış pozitif (FP)', (yp == 0) & pred, np.argmax),
                             ('Yanlış negatif (FN)', (yp == 1) & ~pred, np.argmin),
                             ('Gerçek negatif (TN)', (yp == 0) & ~pred, np.argmin)]:
        cand = pool[cond]
        if len(cand):
            out[name] = cand[pick(p[cand])]
    return out


# Şekil 4.10c–4.10f (TP, FP, FN, TN vakaları)
def plot_case(case_name, i, k, model_name, X, samples, vals, mask, S_raw, stat_cols, note_lists, note_text,
              y, p, thr, path_png, path_txt):
    F = len(DYN_COLS)
    A_d, A_s, A_t = X['A_d'][k], X['A_s'][k], X['A_t'][k]
    v_part = A_d[:, :F].sum(0); p_part = (A_d[:, F:2 * F] + A_d[:, 2 * F:]).sum(0)
    vars_ = DYN_COLS + stat_cols + ['text']
    val_attr = np.r_[v_part, A_s, A_t.sum()]
    pat_attr = np.r_[p_part, np.zeros(len(stat_cols) + 1)]
    df = pd.DataFrame({'var': vars_, 'Değer': val_attr, 'Ölçüm örüntüsü': pat_attr})
    df['Toplam'] = df['Değer'] + df['Ölçüm örüntüsü']
    df['Etiket'] = [f'{VAR_LABELS[v]}\n[{describe_value(v, i, vals, mask, S_raw, stat_cols, note_lists)}]' for v in vars_]
    top = df.reindex(df.Toplam.abs().sort_values(ascending=False).index).head(CASE_TOP_K).iloc[::-1]
    fig = plt.figure(figsize=(22, 11)); gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[:, 0])
    yy = np.arange(len(top))
    ax.barh(yy - 0.2, top['Değer'], 0.4, color=np.where(top['Değer'] > 0, '#C44E52', '#4C72B0'), label='Değer')
    ax.barh(yy + 0.2, top['Ölçüm örüntüsü'], 0.4, color='#BBBBBB', label='Ölçüm örüntüsü (maske + süre)')
    ax.set_yticks(yy); ax.set_yticklabels(top['Etiket'], fontsize=8); ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('IG atfı (ham logit; + riski artırır)'); ax.legend(loc='lower right', fontsize=8)
    row = samples.iloc[i]
    ax.set_title(f'{case_name} — {model_name}\nlandmark {row.lm}. sa | gerçek sonuç: '
                 f'{"kötüleşti" if y[i] == 1 else "kötüleşmedi"} | kalibre risk {p[i]:.2f} (eşik {thr[i]:.2f})',
                 fontweight='bold', fontsize=11)
    dyn_top = [v for v in df.reindex(df.Toplam.abs().sort_values(ascending=False).index)['var'] if v in DYN_COLS][:3]
    hours = np.arange(row.lm - WINDOW_H, row.lm)
    for r, var in enumerate(dyn_top):
        a = fig.add_subplot(gs[r, 1]); j = DYN_COLS.index(var)
        a.plot(hours, vals[i, :, j], color='#4C72B0', lw=1.5)
        meas = mask[i, :, j] > 0
        a.scatter(hours[meas], vals[i, meas, j], color='#C44E52', s=14, zorder=3, label='ölçüm')
        a.set_ylabel(f'{DYN_LABELS[var]} ({UNITS[var]})', fontsize=9)
        if r == 0:
            a.set_title('En etkili 3 dinamik değişkenin seyri (gerçek veri)', fontsize=10)
        if r == len(dyn_top) - 1:
            a.set_xlabel('ICU girişinden itibaren saat')
    s_ig = A_d.sum() + A_s.sum() + A_t.sum()
    note = (f'IG ham logit üzerinden: f(x) = {X["logit"][k]:.2f}, f(baseline) = {X["base"][k]:.2f}, '
            f'Σ IG = {s_ig:.2f} (yakınsama hatası {abs(X["delta"][k]):.3f}). Kalibre risk Platt dönüşümüyle elde edilir.')
    fig.text(0.01, 0.005, note, fontsize=8.5, wrap=True)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(path_png, dpi=200); plt.show()
    lines = [f'{case_name} | {model_name}', f'stay_id={row.stay_id} landmark={row.lm}',
             f'Gerçek sonuç={int(y[i])} (vazopressör={int(row.vaso_outcome)}, ölüm={int(row.death_outcome)}) | '
             f'Kod durumu={row.code_status_lm} | Kalibre risk={p[i]:.3f} | Eşik={thr[i]:.3f}', note, '',
             'DEĞİŞKEN KATKILARI (ham logit):',
             df[['var', 'Değer', 'Ölçüm örüntüsü', 'Toplam']].assign(
                 Açıklama=[describe_value(v, i, vals, mask, S_raw, stat_cols, note_lists) for v in vars_])
             .sort_values('Toplam', key=np.abs, ascending=False).to_string(index=False), '',
             f'KLİNİK NOTLAR: {len(note_lists[i])} adet']
    if SAVE_NOTE_TEXT:
        for nid in note_lists[i]:
            lines += [f'--- {nid} ---', clean_text(note_text.get(nid, ''))]
    else:
        lines.append('(Ham not metni PhysioNet veri kullanım sözleşmesi gereği yazılmadı; SAVE_NOTE_TEXT=True ile açılabilir.)')
    with open(path_txt, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
