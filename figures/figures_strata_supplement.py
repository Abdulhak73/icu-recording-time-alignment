"""Makale şekilleri: ana analizin toplu CSV dosyalarından çizilir (hasta düzeyi veri okunmaz)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os, sys
# Kullanım: python figures_strata_supplement.py <sonuç klasörü (ciktilar_yayin)> <şekil klasörü>
R=os.path.join(sys.argv[1],''); OUT=os.path.join(sys.argv[2],'')
os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666',
 'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'legend.frameon':False})
C1,C2,C3='#257de0','#f47230','#00b894'; GR='#9c9c9c'; TX='#191919'
L={
'en':dict(lr='Logistic regression',gs='GRU TS+Static',gt='GRU TS+Static+Text (ClinicalBERT)',g='GRU TS',all='Treat all',none='Treat none',
 thr='Threshold probability',nb='Net benefit per 100 samples',pred='Mean predicted risk (decile)',obs='Observed event rate',
 cv='MIMIC-IV cross-validation (2×5, out-of-fold)',tt='MIMIC-IV temporal test (2017–2019)',dca='Decision curve',cal='Calibration',
 eicu='eICU primary subset (115 hospitals)',dau='ΔAUROC vs K2 (95% CI)',dap='ΔAUPRC vs K2 (95% CI)',eq='Equivalence margin ±0.01',
 arms={'K1':'K1 legacy infusion','K3':'K3 strict fluid','K4':'K4 no fluid balance','K5':'K5 vitals by storage time','K6':'K6 reports by acquisition time','K7':'K7 strict (primary)'}),
'tr':dict(lr='Lojistik regresyon',gs='GRU TS+Statik',gt='GRU TS+Statik+Not (ClinicalBERT)',g='GRU TS',all='Herkese müdahale',none='Hiç kimseye',
 thr='Eşik olasılığı',nb='100 örnek başına net fayda',pred='Ortalama tahmin edilen risk (ondalık dilim)',obs='Gözlenen olay oranı',
 cv='MIMIC-IV çapraz doğrulama (2×5, kat dışı)',tt='MIMIC-IV zamansal test (2017–2019)',dca='Karar eğrisi',cal='Kalibrasyon',
 eicu='eICU ana küme (115 hastane)',dau='K2’ye göre ΔAUROC (%95 GA)',dap='K2’ye göre ΔAUPRC (%95 GA)',eq='Eşdeğerlik sınırı ±0,01',
 arms={'K1':'K1 eski infüzyon','K3':'K3 katı sıvı','K4':'K4 sıvı dengesi yok','K5':'K5 vitaller kayıt zamanına göre','K6':'K6 raporlar çekim zamanına göre','K7':'K7 katı (birincil)'}),
}
def dec(ax,lang):
    if lang=='tr':
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
C4='#8e6bd9'
def lab_tr(s,lang): return s
STR={
'en':{'Tüm örnekler':'All samples','Rapor sayısı':'Reports before L','Son raporun yaşı':'Age of latest report','Fizyolojik eksiklik (üçte bir)':'Physiological missingness','Landmark':'Landmark',
 'Risk (TS+Statik tahmini, üçte bir)':'Structured-model risk','KOAH öyküsü':'Prior COPD','KY öyküsü':'Prior heart failure','Landmark öncesi ABH':'AKI before L','TS+Statik belirsizliği (tohumlar arası SS, üçte bir)':'Seed-to-seed uncertainty',
 'Tümü':'All','<12 sa':'< 12 h','12–36 sa':'12–36 h','Eksiklik düşük':'low','Eksiklik orta':'middle','Eksiklik yüksek':'high','24. sa':'24 h','36. sa':'36 h','48. sa':'48 h',
 'Risk düşük':'low','Risk orta':'middle','Risk yüksek':'high','Yok':'no','Var':'yes','Belirsizlik düşük':'low','Belirsizlik orta':'middle','Belirsizlik yüksek':'high','0':'0','1':'1','≥2':'≥ 2'},
'tr':{'Tüm örnekler':'Tüm örnekler','Rapor sayısı':'L öncesi rapor sayısı','Son raporun yaşı':'Son raporun yaşı','Fizyolojik eksiklik (üçte bir)':'Fizyolojik eksiklik','Landmark':'Landmark',
 'Risk (TS+Statik tahmini, üçte bir)':'Yapılandırılmış model riski','KOAH öyküsü':'KOAH öyküsü','KY öyküsü':'Kalp yetmezliği öyküsü','Landmark öncesi ABH':'L öncesi ABH','TS+Statik belirsizliği (tohumlar arası SS, üçte bir)':'Tohumlar arası belirsizlik',
 'Tümü':'Tümü','<12 sa':'< 12 sa','12–36 sa':'12–36 sa','Eksiklik düşük':'düşük','Eksiklik orta':'orta','Eksiklik yüksek':'yüksek','24. sa':'24 sa','36. sa':'36 sa','48. sa':'48 sa',
 'Risk düşük':'düşük','Risk orta':'orta','Risk yüksek':'yüksek','Yok':'yok','Var':'var','Belirsizlik düşük':'düşük','Belirsizlik orta':'orta','Belirsizlik yüksek':'yüksek','0':'0','1':'1','≥2':'≥ 2'}}
T5={'en':dict(a='ΔAUROC, sequential text GRU − GRU TS+Static (95% CI)',p='ΔAUPRC, sequential text GRU − GRU TS+Static (95% CI)',inf='Inferential stratum',des='Descriptive stratum (< 50 events)',eq='Equivalence margin ±0.01',ev='events'),
    'tr':dict(a='ΔAUROC, sıralı metinli GRU − GRU TS+Statik (%95 GA)',p='ΔAUPRC, sıralı metinli GRU − GRU TS+Statik (%95 GA)',inf='Çıkarımsal tabaka',des='Betimleyici tabaka (< 50 olay)',eq='Eşdeğerlik sınırı ±0,01',ev='olay')}
def fmt(v,lang,nd=3):
    s=f'{v:+.{nd}f}'; return s.replace('.',',') if lang=='tr' else s
def fig5(lang):
    d=pd.read_csv(R+'E3/E3_tabakalar.csv'); d=d[~((d['Değişken']=='Son raporun yaşı')&(d['Düzey']=='Rapor yok'))].reset_index(drop=True)
    s=STR[lang]; t=T5[lang]; n=len(d)
    labels=[]; prev=None
    for _,r in d.iterrows():
        g=s[r['Değişken']]; lv=s.get(str(r['Düzey']),str(r['Düzey']))
        pos=f"{r['Pozitif']:,}".replace(',','.') if lang=='tr' else f"{r['Pozitif']:,}"
        labels.append((f"{g}: {lv}" if r['Değişken']!='Tüm örnekler' else g)+f"  ({pos} {t['ev']})")
    f,ax=plt.subplots(1,2,figsize=(11,8.2),sharey=True)
    lims={'AUROC':(-0.06,0.06),'AUPRC':(-0.07,0.05)}
    for a,(met,xl) in zip(ax,[('AUROC',t['a']),('AUPRC',t['p'])]):
        lo,hi=lims[met]; a.axvspan(-0.01,0.01,color='#efefef',zorder=0,label=t['eq']); a.axvline(0,color=GR,lw=1,zorder=1)
        col=f'Δ{met} (sıralı not − TS+Statik)'
        for i,r in d.iterrows():
            y=n-1-i; v,l,u=r[col],r[col+' alt'],r[col+' üst']; inf=bool(r['Çıkarımsal'])
            c=C2 if inf else GR
            a.plot([max(l,lo),min(u,hi)],[y,y],color=c,lw=1.6,zorder=2)
            if u>hi: a.annotate('',xy=(hi,y),xytext=(hi-0.004,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.2))
            if l<lo: a.annotate('',xy=(lo,y),xytext=(lo+0.004,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.2))
            if lo<=v<=hi: a.plot(v,y,marker='o' if inf else 'o',ms=6,color=c if inf else 'white',mec=c if not inf else 'white',mew=1.2 if not inf else 0.8,zorder=3,ls='')
            else: a.text(hi-0.002,y+0.32,fmt(v,lang),fontsize=7,color=TX,ha='right')
            # Holm-significant mark
            hp=r[f'p Holm Δ{met} (sıralı not − TS+Statik)']
            if hp<0.05: a.text(min(u,hi)+0.002,y,f"Holm p = {hp:.3f}".replace('.',',') if lang=='tr' else f"Holm p = {hp:.3f}",fontsize=7,va='center',color=TX)
        a.set_xlim(lo,hi); a.set_xlabel(xl); a.grid(axis='y',visible=False); dec(a,lang)
    from matplotlib.lines import Line2D
    ax[0].set_yticks(range(n)); ax[0].set_yticklabels(labels[::-1],fontsize=8); ax[0].get_yticklabels()[-1].set_fontweight('bold')
    ax[0].set_title('A',loc='left',color=TX); ax[1].set_title('B',loc='left',color=TX)
    h=[Line2D([],[],color=C2,marker='o',mec='white',lw=1.6,label=t['inf']),Line2D([],[],color=GR,marker='o',mfc='white',lw=1.6,label=t['des']),
       matplotlib.patches.Patch(color='#efefef',label=t['eq'])]
    f.legend(handles=h,loc='lower center',ncol=3,fontsize=8.5)
    f.tight_layout(rect=(0,0.04,1,1)); f.savefig(OUT+f'Figure5_{lang}.png',dpi=300); plt.close(f)

T6={'en':dict(x='Target sensitivity',y='False alarms per true alarm',yb='Alarms per 100 samples',lr='Logistic regression',xgb='XGBoost',gs='GRU TS+Static',gt='GRU TS+Static+Text (ClinicalBERT, sequential)'),
    'tr':dict(x='Hedef duyarlılık',y='Doğru alarm başına yanlış alarm',yb='100 örnek başına alarm',lr='Lojistik regresyon',xgb='XGBoost',gs='GRU TS+Statik',gt='GRU TS+Statik+Not (ClinicalBERT, sıralı)')}
def fig6(lang):
    d=pd.read_csv(R+'E6/E6_alarm_yuku_sabit_duyarlilik.csv'); t=T6[lang]; L0=L[lang]
    M=[('Lojistik Regresyon',t['lr'],C1,'o'),('XGBoost',t['xgb'],C4,'^'),('GRU TS+Statik',t['gs'],C2,'s'),('GRU TS+Statik+Not(sıralı)',t['gt'],C3,'D')]
    K=[('Çapraz doğrulama (2×5, kat dışı)',L0['cv']),('Zamansal test 2017–2019 (birincil tasarım)',L0['tt'])]
    f,ax=plt.subplots(2,2,figsize=(10,7.6))
    for j,(k,kt) in enumerate(K):
        s=d[d['Küme']==k]
        for m,ml,c,mk in M:
            r=s[s.Model==m]
            if r.empty: continue
            ax[0,j].plot(r['Hedef duyarlılık']*100,r['Doğru alarm başına yanlış alarm'],color=c,marker=mk,ms=5.5,mec='white',mew=0.8,lw=2,label=ml)
            ax[1,j].plot(r['Hedef duyarlılık']*100,r['Alarm / 100 örnek'],color=c,marker=mk,ms=5.5,mec='white',mew=0.8,lw=2,label=ml)
        ax[0,j].set_title(f"{'AB'[j]}  {kt}",loc='left',fontsize=9.5,color=TX); ax[1,j].set_title(f"{'CD'[j]}  {kt}",loc='left',fontsize=9.5,color=TX)
        ax[0,j].set_ylabel(t['y']); ax[1,j].set_ylabel(t['yb'])
        for a in (ax[0,j],ax[1,j]):
            a.set_xticks([60,70,80,90]); a.set_xticklabels(['%60','%70','%80','%90'] if lang=='tr' else ['60%','70%','80%','90%']); a.set_xlabel(t['x'])
            a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',') if lang=='tr' else f'{v:g}'))
    ax[0,0].set_ylim(3,12.5); ax[0,1].set_ylim(3,12.5); ax[1,0].set_ylim(10,65); ax[1,1].set_ylim(10,65)
    h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=4,fontsize=8.5)
    f.tight_layout(rect=(0,0.045,1,1)); f.savefig(OUT+f'Figure6_{lang}.png',dpi=300); plt.close(f)

TS1={'en':dict(x='Pooled hospital-level AUROC (95% CI, thick) and 95% prediction interval (thin)',sets={'ANA: infusiondrug ≥ %25 hastaneler':'Primary: infusion records ≥ 25%','Duyarlılık: tüm hastaneler':'All hospitals','Duyarlılık: infusiondrug ≥ %10 hastaneler':'Infusion records ≥ 10%'},h='hospitals',lr='Logistic regression',g='GRU TS',gs='GRU TS+Static'),
     'tr':dict(x='Havuzlanmış hastane düzeyi AUROC (%95 GA, kalın) ve %95 öngörü aralığı (ince)',sets={'ANA: infusiondrug ≥ %25 hastaneler':'Ana: infüzyon kaydı ≥ %25','Duyarlılık: tüm hastaneler':'Tüm hastaneler','Duyarlılık: infusiondrug ≥ %10 hastaneler':'İnfüzyon kaydı ≥ %10'},h='hastane',lr='Lojistik regresyon',g='GRU TS',gs='GRU TS+Statik')}
def figS1(lang):
    d=pd.read_csv(R+'E7/E7_hastane_meta_analizi.csv'); t=TS1[lang]
    M=[('Lojistik Regresyon',t['lr'],C1,'o'),('GRU TS',t['g'],C3,'D'),('GRU TS+Statik',t['gs'],C2,'s')]
    f,ax=plt.subplots(figsize=(9,4.8)); ylab=[]; y=0; yt=[]
    for k in t['sets']:
        s=d[d['Küme']==k]
        for m,ml,c,mk in M[::-1]:
            r=s[s.Model==m].iloc[0]
            ax.plot([r['Öngörü aralığı alt'],r['Öngörü aralığı üst']],[y,y],color=c,lw=1,alpha=0.8)
            ax.plot([r['GA alt'],r['GA üst']],[y,y],color=c,lw=3.5,solid_capstyle='butt')
            ax.plot(r['Havuzlanmış AUROC'],y,marker=mk,color=c,ms=7,mec='white',mew=0.8,ls='')
            i2=f"{r['I² (%)']:.0f}"; au=f"{r['Havuzlanmış AUROC']:.3f}"
            if lang=='tr': au=au.replace('.',',')
            ax.text(0.905,y,f"{au}   I² {'%' if lang=='tr' else ''}{i2}{'' if lang=='tr' else '%'}",va='center',fontsize=8,color=TX)
            ylab.append(f"{t['sets'][k]} ({int(r['Hastane sayısı'])} {t['h']}): {ml}"); yt.append(y); y+=1
        y+=0.6
    ax.set_yticks(yt); ax.set_yticklabels(ylab,fontsize=8); ax.set_xlim(0.68,0.97); ax.set_xlabel(t['x']); ax.grid(axis='y',visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f'{v:.2f}'.replace('.',',') if lang=='tr' else f'{v:.2f}'))
    ax.invert_yaxis(); f.tight_layout(); f.savefig(OUT+f'FigureS1_{lang}.png',dpi=300); plt.close(f)

TS2={'en':dict(x='Minutes (symmetric log scale)',src={'Radyoloji raporu: storetime − charttime':'Radiology report: storage − acquisition','Laboratuvar (labevents): storetime − charttime':'Laboratory: storage − collection','GCS (chartevents): storetime − charttime':'GCS: storage − charting','Vital bulgular (chartevents): storetime − charttime':'Vital signs: storage − charting','İdrar çıkışı (outputevents): storetime − charttime':'Urine output: storage − charting','Sıvı girişi (inputevents): storetime − endtime':'Fluid input: storage − end','Sıvı girişi (inputevents): endtime − starttime (süre)':'Fluid input: duration (end − start)'},
   q=['Median','75th percentile','90th percentile','99th percentile'],n='records',ref='1 h / 4 h'),
     'tr':dict(x='Dakika (simetrik logaritmik ölçek)',src={'Radyoloji raporu: storetime − charttime':'Radyoloji raporu: kayıt − çekim','Laboratuvar (labevents): storetime − charttime':'Laboratuvar: kayıt − örnek alma','GCS (chartevents): storetime − charttime':'GCS: kayıt − ölçüm','Vital bulgular (chartevents): storetime − charttime':'Vital bulgular: kayıt − ölçüm','İdrar çıkışı (outputevents): storetime − charttime':'İdrar çıkışı: kayıt − ölçüm','Sıvı girişi (inputevents): storetime − endtime':'Sıvı girişi: kayıt − bitiş','Sıvı girişi (inputevents): endtime − starttime (süre)':'Sıvı girişi: süre (bitiş − başlangıç)'},
   q=['Medyan','75. yüzdelik','90. yüzdelik','99. yüzdelik'],n='kayıt',ref='1 sa / 4 sa')}
def figS2(lang):
    d=pd.read_csv(R+'E1/E1_kayit_gecikmesi_ozeti.csv'); t=TS2[lang]
    order=list(t['src'].keys())
    f,ax=plt.subplots(figsize=(9,4.2))
    for i,k in enumerate(order):
        r=d[d.kaynak==k].iloc[0]; y=i; c=C2 if i==0 else C1
        ax.plot([r.p50,r.p90],[y,y],color=c,lw=4,solid_capstyle='butt',alpha=0.9)
        ax.plot([r.p90,r.p99],[y,y],color=c,lw=1.2)
        ax.plot(r.p50,y,'o',color=c,ms=7,mec='white',mew=0.8); ax.plot(r.p75,y,'|',color='white',ms=9,mew=2)
        ax.plot(r.p99,y,'|',color=c,ms=8,mew=1.5)
        nn=f"{int(r.n):,}"; nn=nn.replace(',','.') if lang=='tr' else nn
        ax.text(2600,y,f"n = {nn}",va='center',fontsize=7.5,color=TX)
    for v in (60,240): ax.axvline(v,color=GR,lw=0.8,ls='--',zorder=0)
    ax.set_xscale('symlog',linthresh=10); ax.set_xlim(-5,8000)
    ax.set_xticks([0,10,30,60,120,240,600,1440]); ax.set_xticklabels(['0','10','30','60','120','240','600','1440'])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([t['src'][k] for k in order],fontsize=8); ax.invert_yaxis()
    ax.set_xlabel(t['x']); ax.grid(axis='y',visible=False)
    from matplotlib.lines import Line2D
    h=[Line2D([],[],marker='o',color=C1,ls='',ms=7,mec='white',label=t['q'][0]),Line2D([],[],color=C1,lw=4,label=f"{t['q'][0]}–{t['q'][2]}"),
       Line2D([],[],color=C1,lw=1.2,label=f"{t['q'][2]}–{t['q'][3]}"),Line2D([],[],color=GR,ls='--',lw=0.8,label=t['ref'])]
    ax.legend(handles=h,loc='lower center',bbox_to_anchor=(0.45,-0.32),ncol=4,fontsize=8)
    f.tight_layout(); f.savefig(OUT+f'FigureS2_{lang}.png',dpi=300); plt.close(f)

for lg in ('en','tr'):
    fig5(lg); fig6(lg); figS1(lg); figS2(lg)
print('ok')
