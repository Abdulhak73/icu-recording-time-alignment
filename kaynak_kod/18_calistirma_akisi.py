# ==============================================================================
# 18_calistirma_akisi.py — Aşamaların çalıştırılması (özgün "ÇALIŞTIRMA" bloğu)
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : —
# Ürettiği çıktılar : —
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Bayrakları burada değil, calistir.py içinde değiştirin.
# ==============================================================================

# ==============================================================================
# ÇALIŞTIRMA
# ==============================================================================
# Hangi aşamaların çalışacağını buradan seçin. Tamamlanmış aşamalar False bırakılmıştır.
# [TAŞINDI → calistir.py] Bayraklar calistir.py'de ayarlanır ve bu ad alanına aktarılır:
# ANA_ANALIZ_CALISTIR = True  # main(): tüm modellerin eğitimi, ana tablolar, XAI (OOF'u R3 için kaydeder)
# NOT_TESHIS_CALISTIR = False  # R1.9 not hattı teşhisi (tamamlandı)
# R1_CALISTIR = False          # R1 ek deneyleri (tamamlandı)
# R3_CALISTIR = False          # R3 hastalık seyri (tamamlandı; OOF dosyalarından)
# R4_R2_CALISTIR = False       # R4 + R2 + R5.4 (tamamlandı; yeni eğitim gerektirir)
# R5_CALISTIR = True           # R5 eşik/alarm analizi (OOF dosyalarından; R4 sonrası kayıtlı katları kullanır)
# GRAFIK_CALISTIR = True       # Yalnızca grafikleri kayıtlı R4/R2/R5 dosyalarından yeniden çiz (eğitimsiz)

if __name__ == '__main__':
    if ANA_ANALIZ_CALISTIR or (R3_CALISTIR and not (os.path.exists(R3_OOF) and os.path.exists(R3_SAMPLES))):
        main()
    if NOT_TESHIS_CALISTIR:
        run_not_teshis()
    if R1_CALISTIR:
        run_r1()
    if R3_CALISTIR:
        run_r3()
    if R4_R2_CALISTIR:
        run_r4_r2_r5()
    if R5_CALISTIR:
        run_r5()
    if GRAFIK_CALISTIR:
        run_r4_grafikler()
        run_r5_grafik()

    # [EKLENDİ] Ayrı hücrelerde çalıştırılan R2-EK ve R6 blokları (özgün tetikleyiciler yukarıdaki
    # dosyalarda yoruma alındı). Sıra: R2-EK ana koddan sonra, R6 en son (OOF dosyalarını okur).
    if R2_EK_CALISTIR:
        run_r2_ek()
    if R6_CALISTIR:
        _r6 = os.path.join(KAYNAK_KOD_DIZINI, '17_R6_denetim.py')
        exec(compile(open(_r6, encoding='utf-8').read(), _r6, 'exec'), globals())
