# ==============================================================================
# 03_kohort.py — Dışlama ölçütleri, kohort akışı ve sonuç etiketi
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.1.1, 3.1.2; Tablo 4.1 (kohort akışı), Tablo 4.2 (sonuç dağılımı)
# Ürettiği çıktılar : kohort_akisi.csv (Tablo 4.1), sonuc_dagilimi.csv (Tablo 4.2) — yazma işlemi 11_ana_akis.py içinde
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# ------------------------------------------------------------------------------
# 3. KOHORT AKIŞI
# ------------------------------------------------------------------------------
# Tablo 4.1 adımları sırasıyla burada uygulanır; etiket (label) burada oluşturulur.
def apply_exclusions(df):
    steps = []

    def rec(name, d):
        row = {'Adım': name}
        row.update({f'{L}. sa': int((d.lm == L).sum()) for L in LANDMARKS})
        row.update({'Toplam örnek': len(d), 'Hasta': int(d.subject_id.nunique())})
        steps.append(row)

    rec('Tüm ICU yatışları × landmark', df)
    if FIRST_STAY_ONLY:
        df = df[df.stay_rank == 1]; rec('Hasta başına ilk ICU yatışı', df)
    df = df[df.age >= MIN_AGE]; rec(f'Yaş >= {MIN_AGE}', df)
    df = df[df.los_h >= df.lm]; rec("Landmark saatinde hâlâ ICU'da", df)
    df = df[df.death_before == 0]; rec('Landmark saatinde hayatta', df)
    if COHORT_DX_SOURCE == 'prior':
        df = df[(df.hx_copd == 1) | (df.hx_hf == 1) | (df.aki_lm == 1)]
        rec('KOAH/KY öyküsü veya ABH (KDIGO, landmark öncesi)', df)
    else:
        df = df[(df.dx_copd == 1) | (df.dx_hf == 1) | (df.dx_aki == 1)]
        rec('KOAH/KY/ABH taburculuk tanısı', df)
    df = df[df.vaso_before == 0]; rec('Landmark öncesi vazopressör almamış', df)
    if INCLUDE_VENT_OUTCOME:
        df = df[df.vent_before == 0]; rec('Landmark öncesi IMV almamış', df)
    if EXCLUDE_LIMITED_CARE:
        df = df[df.limited_care_lm == 0]; rec('Landmark öncesi DNR/DNI/CMO kararı yok', df)

    if OUTCOME_DEF == 'vaso_only':
        df = df[~((df.death_outcome == 1) & (df.vaso_outcome == 0))]
        rec('Vazopressörsüz ölümler dışlandı (sonuç: yalnız vazopressör)', df)
        lab = df.vaso_outcome == 1
    else:
        lab = (df.vaso_outcome == 1) | (df.death_outcome == 1)
    if INCLUDE_VENT_OUTCOME:
        lab = lab | (df.vent_outcome == 1)
    df = df.assign(label=lab.astype(int))
    for L in LANDMARKS[1:]:
        df[f'lm_{L}'] = (df.lm == L).astype(int)
    df = df.sort_values(['stay_id', 'lm']).reset_index(drop=True)

    agg = {'Örnek': ('label', 'size'), 'Pozitif': ('label', 'sum'), 'Prevalans': ('label', 'mean'),
           'Yeni vazopressör': ('vaso_outcome', 'sum'), 'Ölüm': ('death_outcome', 'sum'),
           'DNR/DNI/CMO (landmark öncesi)': ('limited_care_lm', 'sum')}
    if INCLUDE_VENT_OUTCOME:
        agg['Yeni IMV'] = ('vent_outcome', 'sum')
    outcome = df.groupby('lm').agg(**agg)
    tot = {'Örnek': len(df), 'Pozitif': df.label.sum(), 'Prevalans': df.label.mean(),
           'Yeni vazopressör': df.vaso_outcome.sum(), 'Ölüm': df.death_outcome.sum(),
           'DNR/DNI/CMO (landmark öncesi)': df.limited_care_lm.sum()}
    if INCLUDE_VENT_OUTCOME:
        tot['Yeni IMV'] = df.vent_outcome.sum()
    outcome.loc['Toplam'] = pd.Series(tot)
    return df, pd.DataFrame(steps), outcome
