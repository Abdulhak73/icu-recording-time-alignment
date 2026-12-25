> Bu klasör tez kodudur. Makale analizleri (`scripts/main_analysis.py`) buradaki fonksiyonları yalnızca okuyarak kullanır.
> Makalenin sonuçlarını üretmek için `calistir.py` dosyasını ayrıca çalıştırmanız gerekmez.

# ClinicalBERT ve GRU/LSTM ile sıralı hasta kayıtlarından hastalık seyri tahmini: kaynak kod

Bu klasörde yüksek lisans tezinde kullanılan analiz kodu bulunur. Dosyalar tezdeki bölümlere göre ayrıldı.
Kodun hesaplama mantığına dokunulmadı. Yalnızca okunabilirlik ve paylaşılabilirlik için düzenlendi.

> **Veri bu klasörde yoktur.** Kod MIMIC-IV verisini doğrudan Google BigQuery üzerinden okur.
> Hiçbir hasta düzeyi veri, not metni ya da kimlik bilgisi depoya eklenmemelidir.

---

## 1. MIMIC-IV erişim koşulu

Kodu çalıştırabilmek için şunlar gerekir:

1. **PhysioNet'te "credentialed" (kimliği doğrulanmış) hesap.**
2. **CITI "Data or Specimens Only Research" eğitimi.** Sertifika PhysioNet hesabına yüklenir.
3. **Veri Kullanım Sözleşmesinin (DUA) imzalanması.** Şu iki proje sayfasında ayrı ayrı imzalanır:
   - MIMIC-IV v2.2 (`physionet-data.mimiciv_2_2_hosp`, `physionet-data.mimiciv_2_2_icu`)
   - MIMIC-IV-Note (`physionet-data.mimiciv_note`, radyoloji raporları)
4. **BigQuery erişimi.** Proje sayfasındaki "Request access using Google BigQuery" bağlantısıyla Google hesabınız tanımlanır.
5. **Ücretlendirmesi açık bir Google Cloud projesi.** Sorgu ücreti bu projeye yazılır. Proje kimliğinizi ortam değişkeniyle verin:
   ```python
   import os
   os.environ["GCP_PROJECT_ID"] = "kendi-proje-kimliginiz"
   ```

DUA gereği veriler, not metinleri ve hasta düzeyi çıktılar üçüncü kişilerle ya da çevrimiçi hizmetlerle
(LLM tabanlı araçlar dahil) paylaşılamaz.

Kaynaklar: [MIMIC erişimi](https://mimic.mit.edu/docs/gettingstarted/), [Bulutta MIMIC-IV erişimi](https://mimic.mit.edu/docs/gettingstarted/cloud/request), [PhysioNet SSS](https://www.physionet.org/about/faqs/), [PhysioNet: yapay zekâ araçlarının kullanımı](https://physionet.org/news/post/llm-responsible-use/)

---

## 2. Gerekli kütüphaneler

`requirements.txt` dosyasındadır. Analizler Google Colab'da GPU ile çalıştırıldı. Kaydedilen sürümlerden
bazıları: torch 2.14.1 (CUDA 13.0), numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1.

```bash
pip install -r requirements.txt
```

Colab'da tek satırla da kurulabilir:
`!pip install -q captum google-cloud-bigquery db-dtypes transformers shap xgboost lightgbm`

Bio_ClinicalBERT modeli (`emilyalsentzer/Bio_ClinicalBERT`) ilk çalıştırmada Hugging Face'ten indirilir.

---

## 3. Çalıştırma

```python
# Google Colab (özgün ortam):
from google.colab import drive
drive.mount('/content/drive')          # çıktıların Drive'a yazılması için (isteğe bağlı)
import os
os.environ["GCP_PROJECT_ID"] = "kendi-proje-kimliginiz"
os.chdir('/content/drive/MyDrive/kaynak_kod')   # bu klasörün Drive'daki yeri
%run calistir.py
```

Tezdeki sonuçlar tek hücrelik birleşik sürümle (aynı kodun tek dosyada birleştirilmiş hâli) Colab'da üretilmiştir; bu klasördeki modüller aynı kodu tez bölümlerine göre ayrılmış biçimde içerir. Hesaplama mantığı iki sürümde aynıdır.
```bash
# Yerel / sunucu: önce   gcloud auth application-default login
python calistir.py
```

Hangi aşamaların çalışacağı `calistir.py` dosyasının başındaki bayraklarla seçilir:

| Sıra | Bayrak | Ne yapar | Eğitim? | Önkoşul |
|---|---|---|---|---|
| 1 | `ANA_ANALIZ_CALISTIR` | Ana analiz `main()`: 2×5 kat, 10 derin model + LR, tablolar, grafikler, IG, SHAP. OOF tahminlerini kaydeder | Evet (GPU önerilir) | MIMIC-IV erişimi |
| 2 | `NOT_TESHIS_CALISTIR` | R1.9 not hattı teşhisi | Hafif | MIMIC-IV erişimi |
| 3 | `R1_CALISTIR` | R1 metin modalitesi ek deneyleri | Evet | MIMIC-IV erişimi |
| 4 | `R3_CALISTIR` | R3 hastalık seyri analizleri | Hayır | 1. adımın OOF dosyaları |
| 5 | `R4_R2_CALISTIR` | R4 açıklanabilirlik doğrulaması, R2 referans modeller, R5.4 kalibrasyon | Evet | MIMIC-IV erişimi |
| 6 | `R5_CALISTIR` | R5 karar eşikleri ve alarm yükü | Hayır | 1. adımın OOF dosyaları ve `kat_ici_esikler.npz` (kat içi doğrulama eşikleri) |
| 7 | `GRAFIK_CALISTIR` | R2/R4/R5 grafiklerini kayıtlı CSV'lerden yeniden çizer | Hayır | 5. ve 6. adımın CSV'leri |
| 8 | `R2_EK_CALISTIR` | R2.4 GRU-D, R2.5 SOFA/MEWS | Evet | MIMIC-IV erişimi |
| 9 | `R6_CALISTIR` | R6 denetimi: hasta çakışması, infüzyon ve ABH referans kreatinin sızıntısı (eski/yeni karşılaştırma), kat içi eşik protokolü, bağımsız etiket kontrolü, ortam kaydı | Hayır (BigQuery sorgusu var) | 1. adımın OOF ve eşik dosyaları |

**Neden tek bir `calistir.py`?** Özgün kod tek bir Colab hücresiydi. Bazı bölümler birbirinin
fonksiyonlarını ortak ad alanından kullanır. Örneğin R3 bölümü `bootstrap`, `subgroup_table` ve
`run_shap_pair` fonksiyonlarını sarmalayarak OOF tahminlerini diske kaydeder. `calistir.py`,
numaralı dosyaları sırayla tek bir ortak ad alanına yükler. Bu sayede kod özgün sürümle birebir aynı
çalışır. Dosyalar tek başına ya da farklı sırayla çalıştırılmamalıdır.

Fonksiyonları tek tek denemek için yalnızca tanımları yükleyebilirsiniz:
```python
import runpy
ns = runpy.run_path("calistir.py", run_name="kutuphane")["yukle"](calistir=False)
ns["run_r5"]()
```

Tekrarlanabilirlik: tüm rastgelelik `SEED = 42` ile sabitlenmiştir. GPU üzerindeki cuDNN işlemleri
tam deterministik olmadığı için derin modellerde küçük sayısal farklar görülebilir.

---

## 4. Dosyalar ve tezdeki karşılıkları

| Dosya | Tezdeki bölüm | Tablo / Şekil |
|---|---|---|
| `00_ayarlar.py` | 3.1–3.5 (parametreler); tüm yollar burada | Tablo 3.1, 3.2, 3.3 |
| `01_yardimcilar.py` | — | — |
| `02_veri_cekme_bigquery.py` | 3.1, 3.1.1, 3.1.2, 3.2.1, 3.2.3 (SQL) | — |
| `03_kohort.py` | 3.1.1, 3.1.2 | Tablo 4.1, 4.2 |
| `04_klinik_notlar_clinicalbert.py` | 3.2.3 | Tablo 4.3 |
| `05_zaman_serisi_ozellikler.py` | 3.2.1, 3.2.2, 3.3.3 | — |
| `06_model_mimarisi.py` | 3.3.1, 3.4.1 | Şekil 3.1, Tablo 3.2, 3.3 |
| `07_degerlendirme_istatistik.py` | 3.4.2 (kalibrasyon, **eşik seçimi**), 3.4.3, 3.4.4 | Tablo 4.4, 4.4b, 4.5, 4.6 |
| `08_performans_grafikleri.py` | 4.2–4.4 | Şekil 4.1–4.9b |
| `09_xai_integrated_gradients.py` | 3.5.1, 3.5.3 | Şekil 4.10a–f |
| `10_xai_shap.py` | 3.5.2 | Şekil 4.11a–d |
| `11_ana_akis.py` | 3.4.1, 4.1–4.5 | Tablo 4.1–4.6, 4.9; Şekil 4.1–4.11 |
| `12_R3_hastalik_seyri.py` | 4.9 | Tablo 4.15, 4.16, 4.17; Şekil 4.15, 4.16 |
| `13_R4_R2_R5_aciklanabilirlik_referans.py` | 4.8, 4.10 | Tablo 4.12, 4.13, 4.14, 4.18, 4.19; Şekil 4.13, 4.14, 4.17–4.19 |
| `14_R1_metin_teshis_R5_esik.py` | 4.6 (**karar eşiği, alarm yükü**), 4.7 | Tablo 4.7, 4.8, 4.10, 4.11; Şekil 4.12 |
| `15_R_grafikler.py` | 4.6, 4.8, 4.10 | Şekil 4.12, 4.13, 4.14, 4.17, 4.18, 4.19 |
| `16_R2_ek_GRUD_SOFA_MEWS.py` | 4.8 | Tablo 4.13b |
| `17_R6_denetim.py` | 3.4.1 (**sızıntı kontrolü**), 4.11 | Tezde ayrı tablo yok (denetim raporu) |
| `18_calistirma_akisi.py` | Özgün "ÇALIŞTIRMA" bloğu | — |
| `calistir.py` | Başlatıcı ve bayraklar | — |

## 5. Çıktı → tablo/şekil eşlemesi

Tüm çıktılar `outputs_clinicalbert_rnn/` klasörüne yazılır.

| Çıktı dosyası | Tez |
|---|---|
| `kohort_akisi.csv` | Tablo 4.1 |
| `sonuc_dagilimi.csv` | Tablo 4.2 |
| `not_kapsami.csv` | Tablo 4.3 |
| `kod_durumu_sonuc.csv` | Tablo 4.3b |
| `ozet_havuzlanmis_oof.csv` | Tablo 4.4 |
| `ozet_kat_ortalama.csv`, `kat_sonuclari.csv` | Tablo 4.4b, Tablo 4.9 |
| `karsilastirmalar_bootstrap.csv` | Tablo 4.5 |
| `duyarlilik_analizleri.csv` | Tablo 4.6 |
| `01_roc_pr_kalibrasyon.png` | Şekil 4.1 |
| `02_dca_klinik_fayda.png` | Şekil 4.2 |
| `04_ablasyon_orman_grafigi.png` | Şekil 4.3 |
| `05_ogrenme_egrileri.png` | Şekil 4.4 |
| `03_landmark_performans.png` (`landmark_sonuclari.csv`) | Şekil 4.5 |
| `06_alt_grup_orman_grafigi.png` (`alt_grup_sonuclari.csv`) | Şekil 4.6 |
| `09_karmasiklik_matrisi.png` | Şekil 4.7 |
| `07_landmark_risk_seyri.png` | Şekil 4.8 |
| `08a_bireysel_seyir_kotulesen.png`, `08b_bireysel_seyir_stabil.png` | Şekil 4.9a, 4.9b |
| `10_xai_GRU_…png`, `10_xai_LSTM_…png` (`xai_*.csv`) | Şekil 4.10a, 4.10b |
| `10_vaka_TP/FP/FN/TN.png` | Şekil 4.10c–f |
| `shap_iyilesen_vs_kotulesen.png/.csv` | Şekil 4.11a |
| `shap_waterfall_iyilesen.png`, `shap_waterfall_kotulesen.png` | Şekil 4.11b, 4.11c |
| `shap_seyir_grafikleri.png` | Şekil 4.11d |
| `R5/R5_esik_karsilastirma.csv` | Tablo 4.7 |
| `R5/R5_sonuc_ve_kod_durumu.csv` | Tablo 4.8 |
| `R5/G_R5_alarm_yuku.png` | Şekil 4.12 |
| `R1_ek_deneyler.csv` | Tablo 4.10 |
| `R1_10_yalniz_not_egriler.csv` | Tablo 4.11 |
| `R4_R2_R5/R2_R4_8_ozet.csv`, `R2_havuzlanmis.csv` | Tablo 4.12 |
| `R4_R2_R5/R2_karsilastirmalar.csv`, `G_R2_orman.png` | Tablo 4.13, Şekil 4.13 |
| `R2_EK/R2_EK_ozet.csv`, `R2_EK_havuzlanmis.csv`, `R2_EK_karsilastirmalar.csv` | Tablo 4.13b |
| `R4_R2_R5/R5_4_kalibrasyon_ozet.csv`, `G_R5_4_kalibrasyon.png` | Tablo 4.14, Şekil 4.14 |
| `R3/R3_2_risk_degisimi_ayirt_edicilik.csv` | Tablo 4.15 |
| `R3/R3_6_risk_seyri_GA.png` | Şekil 4.15 |
| `R3/R3_5_bireysel_seyirler.png` | Şekil 4.16 |
| `R3/R3_7_ortusen_pencereler.csv` | Tablo 4.16 |
| `R3/R3_8_klinik_alt_gruplar.csv` | Tablo 4.17 |
| `R4_R2_R5/R4_3_permutasyon_ozet.csv` | Tablo 4.18 |
| `R4_R2_R5/G_R4_1_atif_vs_katki.png` | Şekil 4.17 |
| `R4_R2_R5/R4_4_ig_referanslari_ozet.csv`, `G_R4_4_ig_referanslari.png` | Tablo 4.19, Şekil 4.18 |
| `R4_R2_R5/G_R4_5_kararlilik.png` (`R4_5_*.csv`) | Şekil 4.19 |
| `R6/R6_1_hasta_cakismasi.csv`, `R6/R6_ozet.csv` | Sızıntı denetimi (tezde ayrı tablo yok) |

## 6. Veri sızıntısı önlemleri (kodda nerede?)

- **Hasta-gruplu bölme:** `StratifiedGroupKFold(groups=subject_id)` kullanılır (`11_ana_akis.py`). Çakışma denetimi `17_R6_denetim.py` (R6.1) içindedir; beklenen değer 0'dır.
- **Ön işleme yalnızca eğitim katında öğrenilir:** medyan doldurma, ölçekleme ve PCA (`05_zaman_serisi_ozellikler.py`, `prepare_features`).
- **Erken durdurma, Platt ve eşik yalnızca iç doğrulama kümesinde seçilir** (`06`, `07`, `11`). R5'te (Bölüm 4.6) her hedef duyarlılığın eşiği de her katın kendi iç doğrulama kümesinden seçilir; eşikler `main()` içinde hesaplanıp `kat_ici_esikler.npz` dosyasına yazılır (`11`, `14`, `run_r5`).
- **Zamansal sızıntı:** laboratuvar ve notlar için erişilebilirlik zamanı `storetime` kullanılır. ABH (KDIGO) ölçütünde hem güncel hem referans (48 sa / 7 gün en düşük) kreatinin değerleri landmark öncesinde erişilebilir olmalıdır. İnfüzyon miktarları süreyle orantılı olarak saatlere dağıtılır; landmark sonrasında verilen kısım girdiye girmez (`02`, `SIZINTI_DUZELTMESI`). Denetim: `17` (R6.2, R6.3). Taburcu özetleri dışlanmıştır. Kohort, önceki yatış tanılarıyla oluşturulur (`02`). Not metninde sonucu ele verebilecek anahtar kelimeler maskelenir (`04`).

## 7. Gizlilik

- Kodda hasta kimliği, şifre, erişim anahtarı ya da kişisel dosya yolu yoktur. Kişisel GCP proje kimliği kaldırıldı ve yerine ortam değişkeni kondu.
- **Paylaşılmaması gereken çıktılar** (hasta düzeyi): `oof_tahminleri.npz`, `oof_ornekler.csv`, `note_embeddings_cache.npz`, `vaka_*.txt` (stay_id içerir), `kat_ici_esikler.npz`, `R4_R2_R5/kat_kimlikleri_tekrar1.csv`, `R4_R2_R5/oof_R4_R2.npz`, `R2_EK/oof_R2_EK.npz`.
- `ayarlar.json` dosyası tüm ayarları, `PROJECT_ID` dahil, yazar. Eski çalıştırmalardan kalan `ayarlar.json` dosyalarında kişisel proje kimliği bulunur. Bunları paylaşmadan önce o satırı silin.
- GitHub'a yüklerken `.gitignore` dosyası, `outputs_clinicalbert_rnn/` klasörünün yanlışlıkla eklenmesini engeller.

## 8. Dosya içi işaretler

| İşaret | Anlamı |
|---|---|
| `[DÜZENLEME]` | Hesaplamayı etkilemeyen küçük değişiklik (proje kimliği, Colab dışı kimlik doğrulama, `!pip` satırı) |
| `[TAŞINDI → …]` | Satır başka dosyaya taşındı; özgün yerinde yorum olarak bırakıldı |
| `[KULLANILMIYOR]` | Tanımlı ama kullanılmayan satır ya da parametre. Silinmedi |
| `[TEKRAR]` | Başka yerde de bulunan içe aktarma ya da kod. Silinmedi |
| `[BENZER İŞLEV]` | Başka bir fonksiyonla aynı ya da benzer hesaplama. Sonuçlar korunsun diye ayrı tutuldu |
| `[BAĞIMLILIK]` / `[ÖNEMLİ]` | Dosya sırasına bağlı davranış |
