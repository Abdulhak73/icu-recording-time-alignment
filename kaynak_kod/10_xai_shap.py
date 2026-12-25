# ==============================================================================
# 10_xai_shap.py — Değişken düzeyinde KernelSHAP: iyileşen ve kötüleşen hasta
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.5.2; Şekil 4.11a–4.11d
# Ürettiği çıktılar : shap_iyilesen_vs_kotulesen.png/.csv (Şekil 4.11a), shap_waterfall_iyilesen.png (4.11b),
#                     shap_waterfall_kotulesen.png (4.11c), shap_seyir_grafikleri.png (4.11d)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Not: run_shap_pair, 12_R3_hastalik_seyri.py içinde OOF kaydı için sarmalanır.
# ==============================================================================

# ------------------------------------------------------------------------------
# 11. SHAP: İYİLEŞEN vs KÖTÜLEŞEN HASTA (değişken düzeyinde KernelSHAP)
#   Oyuncular: dinamik değişkenler (SHAP_SPLIT_PATTERN=True ise "değer" ve "ölçüm örüntüsü"
#   ayrı), statik değişkenler ve klinik not dizisi. Yok sayılan oyuncunun girdisi, ilgili katın
#   EĞİTİM kümesinden alınan arka plan hastalarınınkiyle değiştirilir.
#   SHAP değerleri ham logit cinsindendir: E[f(x)] + Σ SHAP = hastanın model logit'i.
# ------------------------------------------------------------------------------
def rebuild_model(model_name, state, Xd, Xs, Xt):
    rnn = model_name.split()[0].lower()
    use_ts, use_stat, text_mode = ABLATIONS[model_name[len(rnn) + 1:]]
    m = MultimodalRNN(rnn, Xd.shape[-1], Xs.shape[-1], Xt.shape[-1], use_ts, use_stat, text_mode).to(DEVICE)
    m.load_state_dict(state); m.eval()
    return m


def pick_shap_cases(y, p, thr):
    ok = ~np.isnan(p)
    tn = np.where(ok & (y == 0) & (p < thr))[0]
    tp = np.where(ok & (y == 1) & (p >= thr))[0]
    if not len(tn):
        tn = np.where(ok & (y == 0))[0]
    if not len(tp):
        tp = np.where(ok & (y == 1))[0]
    if SHAP_CASE_MODE == 'tipik':
        imp = tn[np.argmin(np.abs(p[tn] - np.median(p[tn])))]
        det = tp[np.argmin(np.abs(p[tp] - np.median(p[tp])))]
    else:
        imp, det = tn[np.argmin(p[tn])], tp[np.argmax(p[tp])]
    return int(imp), int(det)


def shap_players(stat_cols):
    if SHAP_SPLIT_PATTERN:
        keys = [('val', c) for c in DYN_COLS] + [('pat', c) for c in DYN_COLS]
    else:
        keys = [('dyn', c) for c in DYN_COLS]
    return keys + [('stat', c) for c in stat_cols] + [('text', 'text')]


def player_name(key):
    kind, v = key
    if kind == 'val':
        return f'{DYN_LABELS[v]} — değer'
    if kind == 'pat':
        return f'{DYN_LABELS[v]} — ölçüm örüntüsü'
    return VAR_LABELS[v]


def short_value(var, i, vals, mask, S_raw, stat_cols, LN):
    if var in DYN_COLS:
        j = DYN_COLS.index(var); v = vals[i, :, j]
        if var == 'urine_output':
            return f'{np.nansum(v):.0f} mL/24 sa'
        if var == 'fluid_balance':
            return f'{v[-1]:+.0f} mL'
        if np.all(np.isnan(v)):
            return 'ölçüm yok'
        last = v[~np.isnan(v)][-1]
        star = '' if mask[i, :, j].sum() else ' (önceki)'
        return f'{last:.1f} {UNITS[var]}{star}'
    if var == 'text':
        return f'{int(LN[i])} rapor'
    x = S_raw[i, stat_cols.index(var)]
    return f'{x:.0f}' if var == 'age' else ('evet' if x >= 0.5 else 'hayır')


def player_value(key, i, vals, mask, S_raw, stat_cols, LN):
    kind, v = key
    if kind == 'pat':
        m = mask[i, :, DYN_COLS.index(v)]
        nm = int(m.sum())
        if not nm:
            return f'0/{WINDOW_H} sa ölçüm'
        since = WINDOW_H - np.where(m > 0)[0][-1]
        return f'{nm}/{WINDOW_H} sa, son ölçüm {since} sa önce'
    return short_value(v, i, vals, mask, S_raw, stat_cols, LN)


def make_group_fn(model, x, bg, n_stat):
    xd, xs, xt, ln = x
    bd, bs, bt, bln = bg
    F, B = len(DYN_COLS), len(bd)
    nd = 2 * F if SHAP_SPLIT_PATTERN else F

    def f(M):
        M = np.asarray(M).astype(bool)
        out = []
        for c in range(0, len(M), SHAP_ROW_CHUNK):
            Mc = M[c:c + SHAP_ROW_CHUNK]; R = len(Mc)
            if SHAP_SPLIT_PATTERN:
                md = np.concatenate([Mc[:, :F], Mc[:, F:2 * F], Mc[:, F:2 * F]], axis=1)
            else:
                md = np.concatenate([Mc[:, :F]] * 3, axis=1)
            d = np.where(md[:, None, None, :], xd[None], bd[None]).reshape(R * B, *bd.shape[1:])
            s = np.where(Mc[:, nd:nd + n_stat][:, None, :], xs[None], bs[None]).reshape(R * B, -1)
            mt = Mc[:, -1]
            t = np.where(mt[:, None, None, None], xt[None], bt[None]).reshape(R * B, *bt.shape[1:])
            l = np.where(mt[:, None], ln[None], bln[None]).reshape(R * B)
            lg = predict_logits(model, np.ascontiguousarray(d, dtype=np.float32),
                                np.ascontiguousarray(s, dtype=np.float32),
                                np.ascontiguousarray(t, dtype=np.float32),
                                np.ascontiguousarray(l, dtype=np.int64))
            out.append(lg.reshape(R, B).mean(1))
        return np.concatenate(out)
    return f


def dyn_shap_totals(sv):
    F = len(DYN_COLS)
    return sv[:F] + (sv[F:2 * F] if SHAP_SPLIT_PATTERN else 0.0)


def plot_shap_comparison(res, model_name, path):
    names = res[0]['names']
    top = np.argsort(-np.max([np.abs(r['sv']) for r in res], axis=0))[:SHAP_TOP_K][::-1]
    lim = 1.1 * max(np.abs(r['sv'][top]).max() for r in res) + 1e-9
    fig, axes = plt.subplots(1, 2, figsize=(24, 0.45 * len(top) + 3))
    for ax, r in zip(axes, res):
        v = r['sv'][top]
        ax.barh(np.arange(len(top)), v, color=np.where(v > 0, '#FF0051', '#008BFB'))
        for k, val in enumerate(v):
            ax.text(val + (0.02 if val >= 0 else -0.02) * lim, k, f'{val:+.2f}', va='center',
                    ha='left' if val >= 0 else 'right', fontsize=8)
        ax.set_yticks(np.arange(len(top)))
        ax.set_yticklabels([f'{names[k]} = {r["data"][k]}' for k in top], fontsize=9)
        ax.axvline(0, color='k', lw=0.8); ax.set_xlim(-lim, lim)
        ax.set_xlabel('SHAP değeri (ham logit; + kötüleşme riskini artırır)')
        ax.set_title(f'{r["case"]} | landmark {r["lm"]}. sa | gerçek: '
                     f'{"kötüleşti" if r["y"] else "kötüleşmedi"}\n'
                     f'kalibre risk {r["risk"]:.2f} (eşik {r["thr"]:.2f}) | '
                     f'E[f(x)] = {r["base"]:.2f} → f(x) = {r["fx"]:.2f}', fontweight='bold', fontsize=10)
    fig.suptitle(f'SHAP karşılaştırması — {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=300, bbox_inches='tight'); plt.show()


def plot_shap_trajectories(res, vals, mask, path):
    F = len(DYN_COLS)
    score = np.max([np.abs(dyn_shap_totals(r['sv'])) for r in res], axis=0)
    top = [DYN_COLS[k] for k in np.argsort(-score)[:4]]
    hours = np.arange(-WINDOW_H, 0)
    colors = {'İyileşen hasta': '#2E8B57', 'Kötüleşen hasta': '#C44E52'}
    fig, axes = plt.subplots(len(top), 1, figsize=(12, 2.6 * len(top)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, var in zip(axes, top):
        j = DYN_COLS.index(var)
        for r in res:
            i = r['i']; m = mask[i, :, j] > 0
            if SHAP_SPLIT_PATTERN:
                lab = f'{r["case"]} (SHAP değer {r["sv"][j]:+.2f}, örüntü {r["sv"][F + j]:+.2f})'
            else:
                lab = f'{r["case"]} (SHAP {r["sv"][j]:+.2f})'
            ax.plot(hours, vals[i, :, j], color=colors[r['case']], lw=1.6, label=lab)
            ax.scatter(hours[m], vals[i, m, j], color=colors[r['case']], s=14, zorder=3)
        ax.set_ylabel(f'{DYN_LABELS[var]}\n({UNITS[var]})', fontsize=9); ax.legend(fontsize=8)
    axes[-1].set_xlabel("Landmark'a göre saat (nokta = gerçek ölçüm; noktasız düz çizgi = ileri taşınan değer)")
    fig.suptitle('SHAP açısından en etkili dinamik değişkenlerin seyri', fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.show()


def run_shap_pair(seq_models, pooled_mean, fold_store, oof, oof_thr, samples, vals, mask, delta,
                  S_raw, emb, note_idx, note_age, LN, y, stat_cols):
    model_name = SHAP_MODEL or max(seq_models, key=lambda m: pooled_mean.loc[m, 'AUROC'])
    p, thr = oof[0][model_name], oof_thr[model_name]
    cases = SHAP_CASE_IDX or pick_shap_cases(y, p, thr)
    keys = shap_players(stat_cols)
    names = [player_name(k) for k in keys]
    G = len(keys)
    print(f'\nSHAP ({model_name}, {G} oyuncu) — iyileşen idx={cases[0]}, kötüleşen idx={cases[1]}')

    res = []
    for cname, i in zip(['İyileşen hasta', 'Kötüleşen hasta'], cases):
        fs = next(f for f in fold_store if np.isin(i, f['te']))
        tr = fs['tr']
        Xd, Xs, Xt = prepare_features(tr, vals, mask, delta, S_raw, emb, note_idx, note_age)
        model = rebuild_model(model_name, fs['states'][model_name], Xd, Xs, Xt)
        rng = np.random.default_rng(SEED)
        bg = np.sort(rng.choice(tr, min(SHAP_BG_N, len(tr)), replace=False))
        f = make_group_fn(model, (Xd[i:i + 1], Xs[i:i + 1], Xt[i:i + 1], LN[i:i + 1]),
                          (Xd[bg], Xs[bg], Xt[bg], LN[bg]), len(stat_cols))
        np.random.seed(SEED)
        expl = shap.KernelExplainer(f, np.zeros((1, G)))
        sv = np.asarray(expl.shap_values(np.ones((1, G)), nsamples=SHAP_NSAMPLES,
                                         l1_reg=False, silent=True)).reshape(-1)
        base = float(np.ravel(expl.expected_value)[0])
        fx = float(f(np.ones((1, G)))[0])
        row = samples.iloc[i]
        print(f'  {cname}: stay_id={row.stay_id} landmark={row.lm} | vazopressör={int(row.vaso_outcome)} '
              f'ölüm={int(row.death_outcome)} | kod durumu={row.code_status_lm}')
        print(f'    E[f]={base:.3f} + ΣSHAP={sv.sum():.3f} = {base + sv.sum():.3f} (model logit {fx:.3f})')
        data = np.array([player_value(k, i, vals, mask, S_raw, stat_cols, LN) for k in keys], dtype=object)
        res.append({'case': cname, 'i': i, 'sv': sv, 'base': base, 'fx': fx, 'data': data, 'names': names,
                    'y': int(y[i]), 'risk': p[i], 'thr': thr[i], 'lm': int(row.lm)})

        exp = shap.Explanation(values=sv, base_values=base, data=data, feature_names=names)
        plt.figure()
        shap.plots.waterfall(exp, max_display=SHAP_TOP_K, show=False)
        fig = plt.gcf()
        fig.suptitle(f'{cname} — {model_name}\nlandmark {row.lm}. sa | gerçek: '
                     f'{"kötüleşti" if y[i] else "kötüleşmedi"} | kalibre risk {p[i]:.2f}',
                     fontweight='bold', fontsize=11, y=1.02)
        tag = 'iyilesen' if y[i] == 0 else 'kotulesen'
        fig.savefig(os.path.join(OUT_DIR, f'shap_waterfall_{tag}.png'), dpi=300, bbox_inches='tight')
        plt.show()
        del model; gc.collect()

    plot_shap_comparison(res, model_name, os.path.join(OUT_DIR, 'shap_iyilesen_vs_kotulesen.png'))
    plot_shap_trajectories(res, vals, mask, os.path.join(OUT_DIR, 'shap_seyir_grafikleri.png'))
    pd.DataFrame({'Oyuncu': names,
                  **{f'{r["case"]} değer': r['data'] for r in res},
                  **{f'{r["case"]} SHAP': r['sv'] for r in res}}).to_csv(
        os.path.join(OUT_DIR, 'shap_iyilesen_vs_kotulesen.csv'), index=False)
    return res
