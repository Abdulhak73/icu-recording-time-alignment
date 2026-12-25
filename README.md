# Recording-time alignment and alarm-threshold transport in ICU landmark prediction

Analysis code for "Recording-time alignment and alarm-threshold transport in landmark prediction of
vasopressor initiation or death in the ICU: development in MIMIC-IV and partial external validation in eICU".
The study predicts a new vasopressor start or in-hospital death within 24 h, at 24, 36 and 48 h after ICU
admission, in MIMIC-IV v2.2, with partial external validation in eICU-CRD v2.0. The study compares input
definitions that differ only in how record time stamps are handled, and measures whether an alarm threshold
chosen in one database keeps its sensitivity in another.

**This repository contains code only.** It holds no patient data, clinical notes, predictions, model weights or
checkpoints. MIMIC-IV and eICU-CRD must be obtained from PhysioNet under your own credentialed access.

Code comments, output file names and table headers are in Turkish; a glossary is given below.

## Contents

| Path | Purpose |
|---|---|
| `notebooks/1_main_analysis.ipynb` | Single-cell Colab notebook: cohort, all main experiments (E1–E4, E6, E7, E7b, E8), early-discharge analysis, additional calculations (EK8) |
| `notebooks/2_first_alarm.ipynb` | "First alarm only" patient-level capture (Table 7); reads files saved by notebook 1 |
| `notebooks/3_eicu_feasibility.ipynb` | eICU cohort, outcome and variable coverage counts, run before any model was applied |
| `notebooks/4_audit_vasopressor_codes.ipynb` | Use of MIMIC-IV vasopressor item codes by period |
| `notebooks/5_audit_vasopressor_impact.ipynb` | Effect of the three added item codes on the thesis-list cohort |
| `notebooks/6_audit_infusion_completeness.ipynb` | Completeness of infusion records by period |
| `scripts/` | The same six programs as plain `.py` files |
| `kaynak_kod/` | Thesis code whose functions the main analysis imports (cohort and time-series SQL, features, GRU/LSTM, calibration). Required |
| `figures/` | Figures 1–6, S1 and S2, drawn from the aggregated CSV files |
| `tests/` | Tests on synthetic data; no database access needed |

## Input definitions

The *hour* of a value is `floor(minutes since ICU admission / 60)`. A row is used at landmark L only if both its
measurement hour and its availability hour are before L (`dinamik_kol` and `sivi_dengesi_satirlari` in `scripts/main_analysis.py`).

| Code | Definition |
|---|---|
| K1 | Whole infusion volume assigned to its start hour |
| K2 | Infusion volume spread over the hours infused (thesis definition, reference) |
| K3 | Strict fluid balance: only infusions that ended and were stored before L; urine in the balance only if stored before L |
| K4 | Fluid balance removed |
| K5 | Vital signs, GCS and urine output only if stored before L, kept in their measurement hour |
| K6 | Radiology reports aligned by acquisition time instead of storage time (deliberately leaky comparator) |
| K7 | K5 + K3 (primary definition) |
| K7s | K7, with stored vital signs, GCS and urine output moved to their storage hour (fluid balance not moved) |

In every definition laboratory values enter by storage time. If a storage time is missing, the measurement time (for
infusions, the end time) is used. Vasopressor item codes: 221906, 221289, 229617, 222315, 221749, 229630, 229632, 221662.

## Data access

1. Obtain credentialed PhysioNet access and sign the data use agreements for MIMIC-IV v2.2, MIMIC-IV-Note v2.2 and eICU-CRD v2.0.
   Notebooks 4 and 6 also query MIMIC-IV v3.1.
2. Request BigQuery access on each PhysioNet project page.
3. Have a Google Cloud project with billing enabled; query costs are charged to it.

## Running

1. Copy this repository to your Google Drive. Keep the folder name `kaynak_kod`.
2. Open `notebooks/1_main_analysis.ipynb` in Colab and choose a GPU runtime.
3. In the first section (`1. ADIM: AYARLAR`) set `KAYNAK_KOD` (path of `kaynak_kod/`), `MAKALE` (output root) and
   `GCP_PROJE_KIMLIGI` (your Google Cloud project). Use a new, empty `CIKTI` folder.
4. Run the cell. The run takes many hours; if it stops, run the cell again and finished queries and trainings are read from checkpoints.
5. Run the other notebooks as needed, with the same `MAKALE`.

Colab may install newer library versions than those used in the paper; see `requirements.txt`. The code stops before
training if the cohort differs clearly from the published one (13,802 samples, 733 events). GPU training is not fully
deterministic, so small numerical differences are expected.

Figures:

```bash
python figures/figures_main.py <CIKTI> <figure folder>               # Figures 1-4
python figures/figures_strata_supplement.py <CIKTI> <figure folder>  # Figures 5, 6, S1, S2
```

The counts in Figure 1 are typed into the script.

Notebook 5 needs a cohort built with the thesis item list: run notebook 1 with `YENI_KODLAR = ()`,
`KOHORT_SAPMASI_KABUL = True`, `CIKTI` ending in `ciktilar_tez_listesi`, and the `CALISTIR_*` flags set to `False`.
The thesis-list results in Supplement S7 come from an earlier analysis version that also counted urine by measurement
time in the strict fluid balance, so this code does not reproduce them exactly.

## Outputs

Each experiment writes aggregated CSV tables to its own folder under `<CIKTI>`, and most also write their settings (seeds, folds,
bootstrap replicates, thresholds) to an `*_ayarlar.json` file.

| Folder | Content | In the paper |
|---|---|---|
| `Kohort` | Cohort flow, item list | Figure 1 |
| `E1` | Leakage audit K1–K7, storage delays | Table 2, Figure 4, Figure S2 |
| `E8` | K2, K5, K7, K7s with five seeds | Table 3 |
| `E4` | Benchmarks and text representations | Table 4 |
| `E2_K7_kati_tam` | Temporal validation | Table 5 |
| `E3` | Value of radiology text by stratum | Figure 5 |
| `E6` | Decision curves, calibration, alarm burden, subgroups | Figures 2 and 6 |
| `E7`, `E7b` | eICU validation; transported threshold | Tables 6 and 7, Figure 3, Figure S1 |
| `EK9_ilk_alarm` | First-alarm rows | Table 7 |
| `Ek_takip`, `EK8` | Early discharge, repeated alarms; missing storage times, clustered intervals | Supplement |

> **Do not share `hasta_duzeyi_PAYLASMAYIN/`** ("patient level, do not share"). The code writes raw query results,
> embeddings, predictions and checkpoints there. The data use agreements forbid sharing them. `.gitignore` excludes this folder.

## Tests

```bash
pip install -r requirements.txt
python tests/test_input_definitions.py   # hour and storage-time rules, checkpoints; under a minute
python tests/test_end_to_end.py          # every experiment on synthetic tables, on CPU; can take tens of minutes
```

Numbers produced by the tests are not scientific results.

## Glossary

| Turkish | English | Turkish | English |
|---|---|---|---|
| kol | input definition (arm) | duyarlılık / özgüllük | sensitivity / specificity |
| tohum | seed | eşik | threshold |
| tekrar / kat | repeat / fold | GA | confidence interval |
| örnek / hasta | sample / patient | küme | set or cluster |
| Lojistik Regresyon | logistic regression | karşılaştırma | comparison |
| Statik | static variables | Not (ort / sıralı) | reports (mean / sequential) |
| sıvı dengesi | fluid balance | kayıt gecikmesi | storage delay |
| ayarlar | settings | taburculuk | discharge |

## License

The code is released under the MIT License (see `LICENSE`). The license does not cover MIMIC-IV, eICU-CRD, the
pretrained language models or the text of the article.
