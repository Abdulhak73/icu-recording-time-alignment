# ==============================================================================
# 06_model_mimarisi.py — Çok modlu GRU/LSTM mimarisi ve eğitim döngüsü
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.3.1 (mimari), Şekil 3.1, Tablo 3.2 (ablasyon), Bölüm 3.4.1 ve Tablo 3.3 (eğitim)
# Ürettiği çıktılar : — (modeller bellekte tutulur)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# ==============================================================================

# ------------------------------------------------------------------------------
# 6. ÇOK MODLU MODEL MİMARİSİ
# ------------------------------------------------------------------------------
class MultimodalRNN(nn.Module):
    """use_ts: zaman serisi kolu | use_stat: statik kol |
    text_mode: 'none' | 'mean' (not gömmelerinin ortalaması) | 'seq' (not dizisi RNN)"""

    def __init__(self, rnn_type, dyn_dim, stat_dim, text_dim, use_ts=True, use_stat=True, text_mode='seq',
                 hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        rnn_cls = {'gru': nn.GRU, 'lstm': nn.LSTM}[rnn_type]
        self.use_ts, self.use_stat, self.text_mode = use_ts, use_stat, text_mode
        fused = 0
        if use_ts:
            self.rnn = rnn_cls(dyn_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
            self.ts_norm = nn.LayerNorm(hidden_dim)
            fused += hidden_dim
        if text_mode == 'seq':
            self.text_rnn = rnn_cls(text_dim, TEXT_HIDDEN_DIM, num_layers=1, batch_first=True)
            self.text_norm = nn.LayerNorm(TEXT_HIDDEN_DIM)
            self.text_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(TEXT_HIDDEN_DIM, 16), nn.ReLU(),
                                           nn.Dropout(dropout))
            fused += 16
        elif text_mode == 'mean':
            self.text_proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(text_dim, 16), nn.ReLU(),
                                           nn.Dropout(dropout))
            fused += 16
        if use_stat:
            self.stat_proj = nn.Sequential(nn.Linear(stat_dim, 8), nn.ReLU())
            fused += 8
        assert fused > 0, 'En az bir girdi kolu etkin olmalı.'
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fused, 1))

    def forward(self, x_dyn, x_stat, x_text, lengths):
        feats = []
        if self.use_ts:
            out, _ = self.rnn(x_dyn)
            feats.append(self.ts_norm(out[:, -1, :]))
        if self.text_mode != 'none':
            lengths = lengths.long()
            has = (lengths > 0).float().unsqueeze(1)
            if self.text_mode == 'seq':
                t_out, _ = self.text_rnn(x_text)
                last = torch.clamp(lengths - 1, min=0)
                h = t_out[torch.arange(len(x_text), device=x_text.device), last]
                t = self.text_proj(self.text_norm(h))
            else:
                steps = torch.arange(x_text.shape[1], device=x_text.device)[None, :]
                m = (steps < lengths[:, None]).float().unsqueeze(-1)
                pooled = (x_text * m).sum(1) / m.sum(1).clamp(min=1.0)
                t = self.text_proj(pooled)
            feats.append(t * has)
        if self.use_stat:
            feats.append(self.stat_proj(x_stat))
        return self.head(torch.cat(feats, dim=1))


def make_loader(d, s, t, ln, y, shuffle):
    ds = TensorDataset(torch.from_numpy(d), torch.from_numpy(s), torch.from_numpy(t),
                       torch.from_numpy(ln), torch.tensor(y, dtype=torch.float32).unsqueeze(1))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


@torch.no_grad()
def predict_logits(model, d, s, t, ln):
    model.eval()
    loader = make_loader(d, s, t, ln, np.zeros(len(d), dtype=np.float32), False)
    return np.concatenate([model(a.to(DEVICE), b.to(DEVICE), c.to(DEVICE), e.to(DEVICE)).cpu().numpy().ravel()
                           for a, b, c, e, _ in loader])


# AdamW + ReduceLROnPlateau; erken durdurma yalnızca iç doğrulama (va) AUPRC değerine göre
def train_rnn(rnn_type, use_ts, use_stat, text_mode, data, tr, va, seed, record_history=False):
    set_seed(seed)
    Xd, Xs, Xt, LN, y = data
    model = MultimodalRNN(rnn_type, Xd.shape[-1], Xs.shape[-1], Xt.shape[-1],
                          use_ts, use_stat, text_mode).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3)
    crit = nn.BCEWithLogitsLoss()
    loader = make_loader(Xd[tr], Xs[tr], Xt[tr], LN[tr], y[tr], True)
    best, best_state, wait = -1.0, None, 0
    history = {'train_loss': [], 'val_loss': [], 'val_auprc': []} if record_history else None
    for ep in range(MAX_EPOCHS):
        model.train()
        ep_loss = 0.0
        for d, s, t, ln, yy in loader:
            opt.zero_grad()
            loss = crit(model(d.to(DEVICE), s.to(DEVICE), t.to(DEVICE), ln.to(DEVICE)), yy.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += loss.item() * len(yy)
        ep_loss /= len(tr)
        va_logits = predict_logits(model, Xd[va], Xs[va], Xt[va], LN[va])
        score = average_precision_score(y[va], va_logits)
        sched.step(score)
        if record_history:
            v_loss = nn.BCEWithLogitsLoss()(torch.tensor(va_logits),
                                            torch.tensor(y[va], dtype=torch.float32)).item()
            history['train_loss'].append(ep_loss)
            history['val_loss'].append(v_loss)
            history['val_auprc'].append(score)
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    if record_history:
        return model, history
    return model
