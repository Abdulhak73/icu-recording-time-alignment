# ==============================================================================
# 04_klinik_notlar_clinicalbert.py — Radyoloji raporlarının temizlenmesi, ClinicalBERT gömmeleri, not dizileri
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.2.3; Tablo 4.3 (not kapsamı)
# Ürettiği çıktılar : OUT_DIR/note_embeddings_cache.npz (gömme önbelleği; not kimliği içerir, paylaşmayın),
#                     not_kapsami.csv (Tablo 4.3) — yazma işlemi 11_ana_akis.py içinde
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# ------------------------------------------------------------------------------
# 4. CLINICALBERT GÖMME VE NOT DİZİSİ
# ------------------------------------------------------------------------------
# Bölüm 3.2.3: sonuç sızıntısı yaratabilecek anahtar kelimeler [MASK] ile maskelenir
LEAK_PATTERN = re.compile(
    r'\b(shock|decompensat\w*|cardiac arrest|arrest|intubat\w*|respiratory failure|'
    r'death|expired|died|critical)\b', flags=re.IGNORECASE)


def clean_text(t):
    t = re.sub(r'_{2,}', ' ', str(t))
    t = re.sub(r'\s+', ' ', t).strip()
    return LEAK_PATTERN.sub('[MASK]', t) if MASK_KEYWORDS else t


def embed_texts(texts):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    mdl = AutoModel.from_pretrained(BERT_MODEL_NAME).to(DEVICE).eval()
    dim = mdl.config.hidden_size
    out = np.zeros((len(texts), dim), dtype=np.float32)
    use_amp = DEVICE.type == 'cuda'
    for i in range(0, len(texts), BERT_DOC_BATCH):
        batch = texts[i:i + BERT_DOC_BATCH]
        enc = tok(batch, truncation=True, max_length=BERT_MAX_LEN, stride=BERT_STRIDE,
                  return_overflowing_tokens=True, padding=True, return_tensors='pt')
        mapping = enc.pop('overflow_to_sample_mapping').numpy()
        keep, seen = [], {}
        for j, m in enumerate(mapping):
            if seen.get(m, 0) < BERT_MAX_CHUNKS:
                keep.append(j)
            seen[m] = seen.get(m, 0) + 1
        enc = {k: v[torch.tensor(keep)] for k, v in enc.items()}
        mapping = mapping[keep]
        sums, cnts = np.zeros((len(batch), dim)), np.zeros(len(batch))
        with torch.no_grad():
            for s in range(0, len(keep), BERT_CHUNK_BATCH):
                sub = {k: v[s:s + BERT_CHUNK_BATCH].to(DEVICE) for k, v in enc.items()}
                with torch.autocast(device_type=DEVICE.type, enabled=use_amp):
                    h = mdl(**sub).last_hidden_state.float()
                msk = sub['attention_mask'].unsqueeze(-1).float()
                e = ((h * msk).sum(1) / msk.sum(1).clamp(min=1.0)).cpu().numpy()
                np.add.at(sums, mapping[s:s + BERT_CHUNK_BATCH], e)
                np.add.at(cnts, mapping[s:s + BERT_CHUNK_BATCH], 1)
        out[i:i + len(batch)] = (sums / np.maximum(cnts, 1)[:, None]).astype(np.float32)
        if (i // BERT_DOC_BATCH) % 50 == 0:
            print(f'  ClinicalBERT: {min(i + BERT_DOC_BATCH, len(texts))}/{len(texts)} not')
    del mdl; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# Landmark anında erişilebilir (avail_hr < landmark) en fazla MAX_NOTES rapor, zaman sıralı
def build_note_sequences(notes, samples, embed_fn=embed_texts):
    notes = notes.dropna(subset=['text']).drop_duplicates(subset=['stay_id', 'note_id']).copy()
    uniq = notes.drop_duplicates('note_id')[['note_id', 'text']].reset_index(drop=True)
    cache = os.path.join(OUT_DIR, EMB_CACHE)
    emb = None
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z['note_ids']) == list(uniq.note_id) and bool(z['masked']) == MASK_KEYWORDS:
            emb = z['emb']; print('  ClinicalBERT gömmeleri önbellekten yüklendi.')
    if emb is None:
        print(f'  {len(uniq)} klinik not ClinicalBERT ile gömülüyor...')
        emb = embed_fn([clean_text(t) for t in uniq.text]) if len(uniq) else np.zeros((0, 768), np.float32)
        np.savez_compressed(cache, emb=emb, note_ids=uniq.note_id.values, masked=MASK_KEYWORDS)
    notes['row'] = notes.note_id.map({nid: i for i, nid in enumerate(uniq.note_id)})
    by_stay = {sid: g for sid, g in notes.groupby('stay_id')}
    n = len(samples)
    note_idx = np.full((n, MAX_NOTES), -1, dtype=np.int64)
    note_age = np.zeros((n, MAX_NOTES), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    note_lists = [[] for _ in range(n)]
    span = float(WINDOW_H + NOTE_LOOKBACK_H)
    for i, (sid, L) in enumerate(zip(samples.stay_id.values, samples.lm.values)):
        g = by_stay.get(sid)
        if g is None:
            continue
        g = g[(g.avail_hr < L) & (g.chart_hr >= L - WINDOW_H - NOTE_LOOKBACK_H)]
        if not len(g):
            continue
        g = g.sort_values(['chart_hr', 'avail_hr']).tail(MAX_NOTES)
        k = len(g)
        note_idx[i, :k] = g.row.values
        note_age[i, :k] = np.clip((L - g.chart_hr.values) / span, 0, 1)
        lengths[i] = k
        note_lists[i] = g.note_id.tolist()
    return emb, note_idx, note_age, lengths, note_lists, uniq.set_index('note_id').text


# Tablo 4.3
def note_coverage_table(samples, LN, y):
    lm = samples.lm.values
    specs = [('Tüm örnekler', np.ones(len(y), bool))]
    specs += [(f'Landmark {L}. sa', lm == L) for L in LANDMARKS]
    specs += [('Sonuç pozitif', y == 1), ('Sonuç negatif', y == 0)]
    rows = []
    for name, m in specs:
        ln = LN[m]
        rows.append({'Grup': name, 'n': int(m.sum()),
                     'Notu olan (%)': round(100 * (ln > 0).mean(), 1) if len(ln) else 0.0,
                     'Ort. not sayısı': round(ln.mean(), 2) if len(ln) else 0.0,
                     'Medyan not (notu olanlarda)': float(np.median(ln[ln > 0])) if (ln > 0).any() else 0.0,
                     'Maks. not': int(ln.max()) if len(ln) else 0})
    return pd.DataFrame(rows)
