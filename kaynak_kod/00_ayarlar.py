# ==============================================================================
# 00_ayarlar.py — Kütüphaneler, ayarlar, sabitler ve tüm dosya yolları
# ------------------------------------------------------------------------------
# Tezdeki karşılığı : Bölüm 3.1–3.5 (yöntem parametreleri), Tablo 3.1 (değişkenler), Tablo 3.2
#                     (ablasyonlar), Tablo 3.3 (hiperparametreler)
# Ürettiği çıktılar : — (yalnızca tanımlar)
# Çalıştırma        : Tek başına çalıştırılmaz. calistir.py tüm dosyaları sırayla
#                     aynı ad alanına yükler (özgün tek dosyalık kodla aynı davranış).
# Not: Ayarları değiştirmek sonuçları değiştirir. Tezdeki sonuçlar bu değerlerle elde edildi.
# ==============================================================================

# ==============================================================================
# CLINICALBERT VE LSTM/GRU MODELLERİ İLE SIRALI HASTA KAYITLARINDAN
# HASTALIK SEYRİ TAHMİNİ — TEZ SÜRÜMÜ
#
# "Hastalık seyri"nin bu çalışmadaki işlevsel tanımı:
#   KOAH / kalp yetmezliği öyküsü veya landmark öncesi ABH (KDIGO) olan yetişkin yoğun
#   bakım hastalarında, ICU girişinin 24., 36. ve 48. saatlerinde (landmark) yapılan
#   tahminle, sonraki 24 saat içinde klinik kötüleşme (dekompansasyon) gelişmesi:
#   YENİ vazopressör başlanması VEYA ölüm (OUTCOME_DEF ile değiştirilebilir).
#   Aynı hasta için ardışık landmark tahminleri birleştirilerek bireysel risk seyri çizilir.
#
# Girdi : landmark öncesi son 24 saat
#   1) Saatlik zaman serisi + ölçüm maskesi + son ölçümden geçen süre -> GRU / LSTM
#   2) Zaman sıralı radyoloji raporları -> Bio_ClinicalBERT gömmesi -> GRU / LSTM
#   3) Statik hasta özellikleri
#
# Modeller (GRU ve LSTM için ayrı ayrı):
#   Yalnız Not(sıralı)    : yalnızca ClinicalBERT not dizisi (metnin tek başına bilgisi)
#   TS                    : yalnız zaman serisi
#   TS+Statik             : + statik özellikler
#   TS+Statik+Not(ort)    : + not gömmelerinin ortalaması
#   TS+Statik+Not(sıralı) : + notların zaman sıralı RNN ile modellenmesi (tam model)
#   Lojistik Regresyon    : 24 saatlik özet istatistiklerle klasik referans
#
# Çıktılar:
#   Tablolar : kohort akışı, sonuç dağılımı, not kapsamı, kat/havuzlanmış sonuçlar,
#              bootstrap karşılaştırmaları (Holm düzeltmeli), landmark sonuçları,
#              alt grup sonuçları (%95 GA), duyarlılık analizleri, kod durumu × sonuç
#   Grafikler: 1) ROC / PR / kalibrasyon
#              2) Karar eğrisi analizi (DCA)
#              3) Landmark'a göre performans
#              4) Ablasyon orman grafiği (ΔAUROC / ΔAUPRC %95 GA)
#              5) Öğrenme eğrileri (tekrar 1, kat 1)
#              6) Alt grup orman grafiği (kümeli bootstrap %95 GA)
#              7) Landmark risk seyri: grup ortalamaları + bireysel eğriler
#              8) Bireysel hasta seyri (kötüleşen ve stabil hasta)
#              9) Karmaşıklık matrisi
#             10) Integrated Gradients (XAI) + vaka analizleri
#             11) SHAP: iyileşen vs kötüleşen hasta (değer ve ölçüm örüntüsü ayrı)
# ==============================================================================

# Colab kurulumu (gerekirse ayrı hücrede çalıştırın):
# [DÜZENLEME] Colab "!pip" satırı Python sözdizimi olmadığından yoruma alındı;
# kütüphaneler requirements.txt dosyasındadır. Colab'da ayrı hücrede çalıştırın:
# !pip install -q captum google-cloud-bigquery db-dtypes transformers shap xgboost lightgbm

import gc
import json
import os
import random
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

# ------------------------------------------------------------------------------
# 1. AYARLAR
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# 1a. YOLLAR VE VERİ KAYNAKLARI  [DÜZENLEME: tüm sabit yollar bu bölümde toplandı]
# ------------------------------------------------------------------------------
# Değerleri özgün koddakiyle aynıdır; yalnızca yerleri değişti. Özgün yerlerinde
# "[TAŞINDI]" notu bırakıldı. OUT_DIR aşağıda (1. AYARLAR) tanımlıdır; buradaki
# yollar ondan türetilir ve OUT_DIR tanımından sonra hesaplanır.
#
# GCP proje kimliği: BigQuery sorgu ücretinin yazılacağı kendi Google Cloud
# projenizdir. Kişisel bilgi olduğundan koddan çıkarıldı; ortam değişkeniyle verin:
#   import os; os.environ["GCP_PROJECT_ID"] = "proje-kimliginiz"
PROJECT_ID = os.environ.get('GCP_PROJECT_ID', 'BURAYA-GCP-PROJE-KIMLIGINIZ')   # [DÜZENLEME] kişisel kimlik kaldırıldı
HOSP = 'physionet-data.mimiciv_2_2_hosp'     # MIMIC-IV v2.2 (PhysioNet BigQuery)
ICU = 'physionet-data.mimiciv_2_2_icu'
NOTE = 'physionet-data.mimiciv_note'

# Bölüm 3.1.2: landmark saatleri, 24 sa gözlem penceresi, 24 sa tahmin ufku
LANDMARKS = [24, 36, 48]
WINDOW_H = 24
HORIZON_H = 24
MAX_LM = max(LANDMARKS)
LAB_LOOKBACK_H = 6
NOTE_LOOKBACK_H = 12

COHORT_DX_SOURCE = 'prior'
# [DÜZELTME] Zamansal sızıntı düzeltmesi (infüzyon miktarlarının saatlere
# orantılı dağıtılması ve ABH referans kreatinin değerlerinin landmark öncesi erişilebilirliği).
# True: düzeltilmiş tanımlar (ana analiz). False: eski tanımlar (yalnızca R6 karşılaştırması).
SIZINTI_DUZELTMESI = True
INCLUDE_VENT_OUTCOME = False
FIRST_STAY_ONLY = True
MIN_AGE = 18

# Sonuç tanımı ve duyarlılık analizi ayarları
# Bölüm 3.1.2 sonuç tanımı; Tablo 4.6 duyarlılık analizleri
OUTCOME_DEF = 'vaso_or_death'     # 'vaso_or_death' (ana analiz) | 'vaso_only' (vazopressörsüz ölümler dışlanır)
EXCLUDE_LIMITED_CARE = False      # True: landmark öncesi son kod durumu DNR/DNI/CMO olanlar kohorttan çıkarılır
CODE_STATUS_ITEMID = 223758       # chartevents 'Code Status'

# Bölüm 3.4.1 ve Tablo 3.3: 2 tekrar × 5 dış kat, hasta-gruplu çapraz doğrulama
N_FOLDS = 5
N_REPEATS = 2
INNER_VAL_FOLDS = 5

# Bölüm 3.2.3: Bio_ClinicalBERT gömmeleri, kat içi PCA(32)
BERT_MODEL_NAME = 'emilyalsentzer/Bio_ClinicalBERT'
BERT_MAX_LEN, BERT_STRIDE, BERT_MAX_CHUNKS = 512, 64, 4
BERT_DOC_BATCH, BERT_CHUNK_BATCH = 16, 32
MASK_KEYWORDS = True
EMB_CACHE = 'note_embeddings_cache.npz'
MAX_NOTES = 12
TEXT_PCA_DIM = 32
SAVE_NOTE_TEXT = False

RNN_TYPES = ['gru', 'lstm']
# Tablo 3.2: ablasyon konfigürasyonları (GRU ve LSTM için ayrı ayrı)
ABLATIONS = {                         # ad: (zaman serisi, statik, metin modu)
    'Yalnız Not(sıralı)': (False, False, 'seq'),
    'TS': (True, False, 'none'),
    'TS+Statik': (True, True, 'none'),
    'TS+Statik+Not(ort)': (True, True, 'mean'),
    'TS+Statik+Not(sıralı)': (True, True, 'seq'),
}
LR_NAME = 'Lojistik Regresyon'
HISTORY_MODEL = f'{RNN_TYPES[0].upper()} TS+Statik+Not(sıralı)'   # öğrenme eğrisi çizilecek model

# Tablo 3.3: temel hiperparametreler
HIDDEN_DIM, TEXT_HIDDEN_DIM, NUM_LAYERS, DROPOUT = 32, 32, 1, 0.3
BATCH_SIZE, MAX_EPOCHS, PATIENCE = 128, 60, 8
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-3
# Bölüm 3.4.2: eşik, iç doğrulama kümesinde %80 hedef duyarlılığa göre seçilir (Şekil 4.7)
TARGET_SENS = 0.80
# [DÜZELTME] Bölüm 4.6 hedef duyarlılıkları. Her hedef için eşik, main() içinde
# her katın KENDİ iç doğrulama kümesinden (Platt sonrası) seçilir ve R5_ESIK_DOSYASI'na yazılır.
R5_HEDEFLER = (0.6, 0.7, 0.8, 0.9)
N_BOOT = 1000
SUBGROUP_BOOT = 500
XAI_PER_FOLD = 200
IG_STEPS, IG_BATCH = 50, 50
CASE_TOP_K = 14
N_TRAJ_LINES = 40
SEED = 42
OUT_DIR = 'outputs_clinicalbert_rnn'
# [TOPLANDI] OUT_DIR'den türetilen alt klasör ve dosya yolları (özgün yerleri: R3, R4, R2-EK, R6 bölümleri)
R3_DIR = os.path.join(OUT_DIR, 'R3')
R3_OOF = os.path.join(OUT_DIR, 'oof_tahminleri.npz')       # ana analiz OOF tahminleri (hasta düzeyi; paylaşmayın)
R3_SAMPLES = os.path.join(OUT_DIR, 'oof_ornekler.csv')     # OOF örnek bilgileri (hasta düzeyi; paylaşmayın)
R4_DIR = os.path.join(OUT_DIR, 'R4_R2_R5')
R2EK_DIR = os.path.join(OUT_DIR, 'R2_EK')
R6_DIR = os.path.join(OUT_DIR, 'R6')
R5_ESIK_DOSYASI = os.path.join(OUT_DIR, 'kat_ici_esikler.npz')   # kat içi doğrulama eşikleri + kat kimlikleri (hasta düzeyi sıra; paylaşmayın)
# EMB_CACHE (ClinicalBERT gömme önbelleği) yukarıda tanımlıdır; OUT_DIR içine yazılır.
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# SHAP ayarları
# Bölüm 3.5.2 (KernelSHAP)
SHAP_MODEL = None            # None: en iyi AUROC'lu tam model; ör. 'LSTM TS+Statik+Not(sıralı)'
SHAP_CASE_IDX = None         # (iyileşen_örnek_idx, kötüleşen_örnek_idx) ile elle seçim
SHAP_CASE_MODE = 'tipik'     # 'tipik': doğru tahminlerin medyanına en yakın | 'net': en emin doğru tahminler
SHAP_SPLIT_PATTERN = True    # True: her dinamik değişken için "değer" ve "ölçüm örüntüsü" ayrı oyuncu
SHAP_BG_N = 100
SHAP_NSAMPLES = 2048
SHAP_ROW_CHUNK = 32
SHAP_TOP_K = 15

# Tablo 3.1: 16 dinamik değişken
DYN_COLS = [
    'heart_rate', 'resp_rate', 'mean_bp', 'spo2', 'temp_celsius', 'lactate',
    'creatinine', 'glucose', 'wbc', 'platelet', 'bicarbonate', 'urine_output',
    'ph', 'pao2', 'gcs', 'fluid_balance'
]
DYN_LABELS = {
    'heart_rate': 'Nabız', 'resp_rate': 'Solunum sayısı', 'mean_bp': 'Ort. kan basıncı',
    'spo2': 'SpO₂', 'temp_celsius': 'Ateş', 'lactate': 'Laktat', 'creatinine': 'Kreatinin',
    'glucose': 'Glukoz', 'wbc': 'Lökosit', 'platelet': 'Trombosit', 'bicarbonate': 'Bikarbonat',
    'urine_output': 'İdrar çıkışı', 'ph': 'Kan gazı pH', 'pao2': 'Kan gazı PaO₂',
    'gcs': 'Glasgow Koma Skalası (GCS)', 'fluid_balance': 'Kümülatif sıvı dengesi'
}
UNITS = {
    'heart_rate': '/dk', 'resp_rate': '/dk', 'mean_bp': 'mmHg', 'spo2': '%',
    'temp_celsius': '°C', 'lactate': 'mmol/L', 'creatinine': 'mg/dL', 'glucose': 'mg/dL',
    'wbc': 'K/µL', 'platelet': 'K/µL', 'bicarbonate': 'mEq/L', 'urine_output': 'mL/sa',
    'ph': 'pH', 'pao2': 'mmHg', 'gcs': 'puan', 'fluid_balance': 'mL'
}
STAT_LABELS = {
    'age': 'Yaş', 'is_male': 'Erkek', 'hx_copd': 'KOAH öyküsü', 'hx_hf': 'KY öyküsü',
    'aki_lm': 'ABH (KDIGO, landmark öncesi)', 'emergency_adm': 'Acil yatış',
    'has_note': 'Klinik not var', 'vent_before': 'Landmark öncesi IMV'
}
STAT_LABELS.update({f'lm_{L}': f'Landmark {L}. sa' for L in LANDMARKS})
VAR_LABELS = {**DYN_LABELS, **STAT_LABELS, 'text': 'Klinik notlar (ClinicalBERT)'}

# MIMIC-IV itemid kodları (Bölüm 3.1.2 ve 3.2.1)
VASOPRESSOR_ITEMIDS = (221906, 221289, 221662, 222315, 221749)
INVASIVE_VENT_ITEMID = 225792
URINE_ITEMIDS = (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567,
                 226557, 226558, 227488, 227489)
GCS_ITEMIDS = (220739, 223900, 223901)
