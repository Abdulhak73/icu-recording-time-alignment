"""Sentetik eICU-CRD tabloları (E7 sınaması). Gerçek veri içermez."""
import numpy as np, pandas as pd


def eicu_tablolari(N=5000, n_hastane=8, seed=0):
    rng = np.random.default_rng(seed)
    pid = rng.integers(0, int(N * 0.8), N)
    risk = rng.random(N)                                   # gizli risk: vazopressör, ölüm ve vitalleri etkiler
    pt = pd.DataFrame({'patientunitstayid': np.arange(1, N + 1), 'uniquepid': [f'00-{p}' for p in pid],
        'hospitalid': rng.integers(1, n_hastane + 1, N),
        'age': np.where(rng.random(N) < .05, '> 89', rng.integers(16, 89, N).astype(str)),
        'gender': rng.choice(['Male', 'Female'], N), 'unitdischargeoffset': rng.integers(1200, 6000, N),
        'hospitaldischargestatus': np.where(rng.random(N) < .05 + .25 * risk ** 3, 'Expired', 'Alive'),
        'hospitaladmitsource': rng.choice(['Emergency Department', 'Floor'], N), 'unitadmitsource': 'Floor',
        'hospitaldischargeyear': rng.choice([2014, 2015], N), 'patienthealthsystemstayid': rng.integers(0, 99999, N),
        'unitvisitnumber': 1})
    pt['hospitaldischargeoffset'] = pt.unitdischargeoffset + rng.integers(-600, 3000, N)
    sid = pt.patientunitstayid.values

    def ev(n, cols, w=None):
        p = None if w is None else w / w.sum()
        d = pd.DataFrame({'patientunitstayid': rng.choice(sid, n, p=p)})
        for k, v in cols.items():
            d[k] = v(n) if callable(v) else v
        return d
    off = lambda n: rng.integers(-600, 4300, n)
    T = {'patient': pt}
    T['pasthistory'] = ev(4 * N // 5, {'pasthistorypath': lambda n: rng.choice(['notes/Past History/Organ Systems/Pulmonary/COPD/COPD  - moderate', 'notes/Past History/Organ Systems/Cardiovascular/Congestive Heart Failure/CHF', 'x/Other'], n), 'pasthistoryenteredoffset': lambda n: rng.integers(0, 600, n)})
    T['diagnosis'] = ev(N, {'icd9code': lambda n: rng.choice(['428.0, I50.9', '491.21, J44.1', None, '584.9, N17.9'], n), 'diagnosisoffset': off})
    lab = ev(25 * N, {'labname': lambda n: rng.choice(['creatinine', 'lactate', 'glucose', 'WBC x 1000', 'pH', 'paO2', 'bicarbonate', 'platelets x 1000'], n), 'labresultoffset': off})
    base = {'creatinine': 1.2, 'lactate': 1.5, 'glucose': 130, 'WBC x 1000': 10, 'pH': 7.38, 'paO2': 90, 'bicarbonate': 24, 'platelets x 1000': 200}
    r = risk[lab.patientunitstayid.values - 1]
    lab['labresult'] = [base[nm] * (1 + 0.3 * rr * (1 if nm != 'pH' else 0.01) + 0.15 * z) for nm, rr, z in zip(lab.labname, r, rng.normal(size=len(lab)))]
    T['lab'] = lab
    # vazopressör: riskli yatışlarda ve infüzyon kaydı olan hastanelerde daha sık
    w = 0.2 + risk ** 2 * 3 * np.isin(pt.hospitalid.values, np.arange(1, n_hastane // 2 + 2))
    T['infusiondrug'] = ev(N // 2, {'drugname': lambda n: rng.choice(['Norepinephrine (mcg/min)', 'Propofol (mcg/kg/min)', 'Vasopressin (units/min)'], n), 'drugrate': lambda n: rng.choice(['5', '0', 'OFF', '2.5'], n), 'infusionoffset': lambda n: rng.integers(-60, 4300, n)}, w)
    T['treatment'] = ev(N, {'treatmentstring': lambda n: rng.choice(['pulmonary|ventilation and oxygenation|mechanical ventilation', 'x'], n), 'treatmentoffset': off})
    T['careplangeneral'] = ev(N, {'cplgroup': lambda n: rng.choice(['Care Limitation', 'Other'], n), 'cplitemvalue': lambda n: rng.choice(['Full therapy', 'Do not resuscitate'], n), 'cplitemoffset': off})
    vp = pd.DataFrame({'patientunitstayid': np.repeat(sid, 30)}); n = len(vp)
    vp['observationoffset'] = rng.integers(0, 2880, n); rr = risk[vp.patientunitstayid.values - 1]
    vp['heartrate'] = 80 + 30 * rr + rng.normal(0, 8, n); vp['respiration'] = np.where(rng.random(n) < .2, np.nan, 18 + 6 * rr)
    vp['systemicmean'] = np.where(rng.random(n) < .8, np.nan, 80 - 15 * rr); vp['sao2'] = 97 - 4 * rr + rng.normal(0, 1, n)
    vp['temperature'] = np.where(rng.random(n) < .9, np.nan, 37 + rr)
    T['vitalperiodic'] = vp
    T['vitalaperiodic'] = ev(10 * N, {'observationoffset': lambda n: rng.integers(0, 2880, n), 'noninvasivemean': lambda n: rng.normal(75, 8, n)})
    nc = ev(15 * N, {'nursingchartoffset': lambda n: rng.integers(0, 2880, n), 'nursingchartcelltypevalname': lambda n: rng.choice(['Temperature (C)', 'Heart Rate', 'GCS Total', 'O2 Saturation', 'Invasive BP Mean', 'Pain Score'], n)})
    nc['nursingchartvalue'] = [('Unable to score' if rng.random() < .05 else str(int(rng.integers(3, 16)))) if v == 'GCS Total' else
                               f'{rng.normal(37, .5):.1f}' if v == 'Temperature (C)' else f'{rng.normal(85, 10):.0f}' for v in nc.nursingchartcelltypevalname]
    nc['nursingchartentryoffset'] = nc.nursingchartoffset + rng.integers(0, 60, len(nc))
    T['nursecharting'] = nc
    io = ev(10 * N, {'intakeoutputoffset': lambda n: rng.integers(0, 2880, n)})
    k = rng.integers(0, 3, len(io))
    io['cellpath'] = np.array(['flowsheet|Flowsheet Cell Labels|I&O|Output (ml)|Urine', 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|Saline', 'flowsheet|Flowsheet Cell Labels|I&O|Output (ml)|Chest Tube'])[k]
    io['celllabel'] = np.array(['Urine', 'Saline', 'Chest Tube'])[k]
    io['cellvaluenumeric'] = rng.gamma(2, 60, len(io)); io['nettotal'] = rng.normal(0, 500, len(io))
    io['intakeoutputentryoffset'] = io.intakeoutputoffset + rng.integers(0, 60, len(io))
    T['intakeoutput'] = io
    return T
