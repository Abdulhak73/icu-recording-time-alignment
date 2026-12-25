# ==============================================================================
# calistir.py — Tüm analizi başlatan dosya
# ------------------------------------------------------------------------------
# Kullanım:
#   Google Colab (önerilen, özgün ortam):  %run calistir.py
#   Yerel / sunucu:                         python calistir.py
#
# Bu dosya 00–16 numaralı dosyaları sırayla TEK BİR ortak ad alanına yükler, aşağıdaki
# bayrakları bu ad alanına aktarır ve 18_calistirma_akisi.py ile seçili aşamaları çalıştırır.
# Böylece kod, tezde kullanılan tek dosyalık sürümle birebir aynı biçimde çalışır
# (fonksiyonlar birbirini ortak ad alanından bulur; R3 sarmalayıcıları main() içinde etkin olur).
# 17_R6_denetim.py bir betiktir; yalnızca R6_CALISTIR = True ise en sonda çalışır.
# ==============================================================================
import os

# ------------------------------------------------------------------------------
# AŞAMA SEÇİMİ
# [DÜZELTME] Zamansal sızıntı düzeltmesi kohortu (aki_lm) ve
# sıvı dengesi girdisini değiştirdiği için TÜM deneyler yeniden çalıştırılmalıdır. Bu yüzden
# bütün bayraklar True'dur. Sıra 18_calistirma_akisi.py'de sabittir; R6 en son çalışır.
# Önerilen: önce yalnızca ANA_ANALIZ_CALISTIR=True ile main() çalıştırılıp çıktılar yedeklenir,
# sonra diğer aşamalar (main() yeniden çalışmasın diye ANA_ANALIZ_CALISTIR=False yapılarak) çalıştırılır.
# ------------------------------------------------------------------------------
ANA_ANALIZ_CALISTIR = True   # main(): tüm modeller, ana tablolar, XAI; OOF + kat içi R5 eşiklerini kaydeder
NOT_TESHIS_CALISTIR = True   # R1.9 not hattı teşhisi
R1_CALISTIR = True           # R1 ek deneyleri
R3_CALISTIR = True           # R3 hastalık seyri (OOF dosyalarından)
R4_R2_CALISTIR = True        # R4 + R2 + R5.4 (yeni eğitim gerektirir)
R5_CALISTIR = True           # R5 eşik/alarm analizi (main()'in kat içi doğrulama eşiklerinden)
GRAFIK_CALISTIR = True       # R2/R4/R5 grafiklerini kayıtlı dosyalardan yeniden çiz (eğitimsiz)
R2_EK_CALISTIR = True        # R2.4 GRU-D + R2.5 SOFA/MEWS
R6_CALISTIR = True           # R6 denetimi (sızıntı, eşik protokolü, etiket, ortam) — en son

MODUL_SIRASI = [
    '00_ayarlar.py',
    '01_yardimcilar.py',
    '02_veri_cekme_bigquery.py',
    '03_kohort.py',
    '04_klinik_notlar_clinicalbert.py',
    '05_zaman_serisi_ozellikler.py',
    '06_model_mimarisi.py',
    '07_degerlendirme_istatistik.py',
    '08_performans_grafikleri.py',
    '09_xai_integrated_gradients.py',
    '10_xai_shap.py',
    '11_ana_akis.py',
    '12_R3_hastalik_seyri.py',        # main()'den SONRA yüklenmeli (sarmalayıcılar)
    '13_R4_R2_R5_aciklanabilirlik_referans.py',
    '14_R1_metin_teshis_R5_esik.py',
    '15_R_grafikler.py',
    '16_R2_ek_GRUD_SOFA_MEWS.py',
]
AKIS = '18_calistirma_akisi.py'


def _dizin():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:                     # ör. hücreye yapıştırılarak çalıştırıldığında
        return os.getcwd()


def yukle(ns=None, calistir=True):
    """Dosyaları ortak ad alanına yükler. calistir=False ise yalnızca tanımlar yüklenir
    (ör. Colab'da fonksiyonları tek tek denemek için: ns = yukle(calistir=False))."""
    d = _dizin()
    ns = {} if ns is None else ns
    ns.setdefault('__name__', '__main__')
    ns['KAYNAK_KOD_DIZINI'] = d
    for f in MODUL_SIRASI:
        p = os.path.join(d, f)
        exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), ns)
    ns.update({k: v for k, v in globals().items() if k.endswith('_CALISTIR')})
    if calistir:
        p = os.path.join(d, AKIS)
        exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), ns)
    return ns


if __name__ == '__main__':
    yukle()
