"""Makale şekilleri: ana analizin toplu CSV dosyalarından çizilir (hasta düzeyi veri okunmaz)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os, sys
# Kullanım: python figures_main.py <sonuç klasörü (ciktilar_yayin)> <şekil klasörü>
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
def dca_panel(ax,d,kume,models,t,lang):
    s=d[d['Küme']==kume]
    for m,lab,c,ls in [('Herkese müdahale',t['all'],GR,'--'),('Hiç kimseye',t['none'],TX,':')]+models:
        r=s[s.Model==m]; ax.plot(r['Eşik olasılığı'],r['Net fayda / 100 hasta örneği'],color=c,ls=ls,lw=2 if ls=='-' else 1.2,label=lab)
    ax.set_ylim(-0.3,max(s[s.Model.isin([m[0] for m in models])]['Net fayda / 100 hasta örneği'])*1.08); ax.set_xlim(0,0.30)
    ax.set_xlabel(t['thr']); ax.set_ylabel(t['nb']); dec(ax,lang)
def cal_panel(ax,d,kume,models,t,lang):
    s=d[d['Küme']==kume]; mx=0
    for i,(m,lab,c,ls) in enumerate(models):
        r=s[s.Model==m]; off=(i-1)*0.0015
        ax.errorbar(r['Ortalama tahmin']+off,r['Gözlenen oran'],yerr=[r['Gözlenen oran']-r['Gözlenen GA alt'],r['Gözlenen GA üst']-r['Gözlenen oran']],
          color=c,marker='o',ms=4.5,lw=1.6,elinewidth=0.9,capsize=0,mec='white',mew=0.8,label=lab)
        mx=max(mx,r['Ortalama tahmin'].max(),r['Gözlenen GA üst'].max())
    mx*=1.05; ax.plot([0,mx],[0,mx],color=GR,lw=1,ls='--',zorder=0); ax.set_xlim(0,mx); ax.set_ylim(0,mx)
    ax.set_xlabel(t['pred']); ax.set_ylabel(t['obs']); dec(ax,lang)

def fig2(lang):
    t=L[lang]; d=pd.read_csv(R+'E6/E6_karar_egrisi.csv'); k=pd.read_csv(R+'E6/E6_kalibrasyon_egrisi.csv')
    M=[('Lojistik Regresyon',t['lr'],C1,'-'),('GRU TS+Statik',t['gs'],C2,'-'),('GRU TS+Statik+Not(sıralı)',t['gt'],C3,'-')]
    f,ax=plt.subplots(2,2,figsize=(10,8))
    for i,(kume,ttl) in enumerate([('Çapraz doğrulama (2×5, kat dışı)',t['cv']),('Zamansal test 2017–2019 (birincil tasarım)',t['tt'])]):
        dca_panel(ax[i,0],d,kume,M,t,lang); cal_panel(ax[i,1],k,kume,M,t,lang)
        ax[i,0].set_title(f"{'AC'[i]}  {t['dca']}: {ttl}",loc='left',fontsize=9.5,color=TX)
        ax[i,1].set_title(f"{'BD'[i]}  {t['cal']}: {ttl}",loc='left',fontsize=9.5,color=TX)
    h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=5,fontsize=8.5)
    f.tight_layout(rect=(0,0.04,1,1)); f.savefig(OUT+f'Figure2_{lang}.png',dpi=300); plt.close(f)

def fig3(lang):
    t=L[lang]; d=pd.read_csv(R+'E7/E7_dca.csv'); k=pd.read_csv(R+'E7/E7_kalibrasyon_egrisi.csv'); kume='ANA: infusiondrug ≥ %25 hastaneler'
    M=[('Lojistik Regresyon',t['lr'],C1,'-'),('GRU TS',t['g'],C3,'-'),('GRU TS+Statik',t['gs'],C2,'-')]
    f,ax=plt.subplots(1,2,figsize=(10,4.4)); dca_panel(ax[0],d,kume,M,t,lang); cal_panel(ax[1],k,kume,M,t,lang)
    ax[0].set_title(f"A  {t['dca']}: {t['eicu']}",loc='left',fontsize=9.5,color=TX); ax[1].set_title(f"B  {t['cal']}: {t['eicu']}",loc='left',fontsize=9.5,color=TX)
    h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=5,fontsize=8.5)
    f.tight_layout(rect=(0,0.07,1,1)); f.savefig(OUT+f'Figure3_{lang}.png',dpi=300); plt.close(f)

def fig4(lang):
    t=L[lang]; d=pd.read_csv(R+'E1/E1_karsilastirmalar.csv'); d=d[d['Karşılaştırma'].str.contains(' − K2_orantili \\| ')]
    d['arm']=d['Karşılaştırma'].str[:2]; d['model']=d['Karşılaştırma'].str.split(' | ',regex=False).str[1]
    arms=['K1','K3','K4','K5','K6','K7']; M=[('Lojistik Regresyon',t['lr'],C1,'o'),('GRU TS+Statik',t['gs'],C2,'s'),('GRU TS+Statik+Not(sıralı)',t['gt'],C3,'D')]
    f,ax=plt.subplots(1,2,figsize=(10,4.6),sharey=True)
    for a,(met,lab) in zip(ax,[('AUROC',t['dau']),('AUPRC',t['dap'])]):
        a.axvspan(-0.01,0.01,color='#efefef',zorder=0,label=t['eq']); a.axvline(0,color=GR,lw=1,zorder=1)
        for j,(m,ml,c,mk) in enumerate(M):
            for i,arm in enumerate(arms):
                r=d[(d.arm==arm)&(d.model==m)].iloc[0]; y=len(arms)-1-i+(1-j)*0.22
                a.plot([r[f'Δ{met} alt'],r[f'Δ{met} üst']],[y,y],color=c,lw=1.6,zorder=2)
                a.plot(r[f'Δ{met}'],y,marker=mk,color=c,ms=6,mec='white',mew=0.8,zorder=3,ls='',label=ml if i==0 else None)
        a.set_xlabel(lab); a.grid(axis='y',visible=False); a.set_xlim(-0.04,0.015); dec(a,lang)
    ax[0].set_yticks(range(len(arms))); ax[0].set_yticklabels([t['arms'][x] for x in arms[::-1]])
    ax[0].get_yticklabels()[0].set_fontweight('bold')
    ax[0].set_title('A',loc='left',color=TX); ax[1].set_title('B',loc='left',color=TX)
    h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=4,fontsize=8.5)
    f.tight_layout(rect=(0,0.07,1,1)); f.savefig(OUT+f'Figure4_{lang}.png',dpi=300); plt.close(f)

def box(ax,x,y,w,h,txt,fc='white',ec='#666666',bold=False,fs=8):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.004,rounding_size=0.008',fc=fc,ec=ec,lw=1))
    ax.text(x,y,txt,ha='center',va='center',fontsize=fs,color=TX,fontweight='bold' if bold else 'normal',linespacing=1.35)
def arr(ax,x0,y0,x1,y1): ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color='#666666',lw=1))
def n(v,lang): s=f'{v:,}'; return s.replace(',','.') if lang=='tr' else s
def fig1(lang):
    T=lang=='en'
    f=plt.figure(figsize=(10,9.2)); ax=f.add_axes([0,0,1,1]); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
    sm=('samples' if T else 'örnek'); pt=('patients' if T else 'hasta'); hs=('hospitals' if T else 'hastane'); ev=('events' if T else 'olay')
    hdr=('Landmarks L = 24, 36, 48 h after ICU admission · input: 24 h of hourly data before L · outcome: new vasopressor or death within 24 h after L' if T else
         'Landmark L = YBÜ kabulünden 24, 36, 48 sa sonra · girdi: L öncesi 24 sa saatlik veri · sonuç: L sonrası 24 sa içinde yeni vazopressör veya ölüm')
    box(ax,0.5,0.965,0.94,0.045,hdr,fc='#efefef',ec='#efefef',fs=8.5)
    ax.text(0.27,0.91,'MIMIC-IV v2.2 '+('(development)' if T else '(geliştirme)'),ha='center',fontsize=10,fontweight='bold',color=C1)
    ax.text(0.73,0.91,'eICU-CRD v2.0 '+('(partial external validation)' if T else '(kısmi dış doğrulama)'),ha='center',fontsize=10,fontweight='bold',color=C2)
    ms=[(f"{'All ICU stays × 3 landmarks' if T else 'Tüm YBÜ yatışları × 3 landmark'}\n{n(219543,lang)} {sm} · {n(73181,lang)} {'stays' if T else 'yatış'} · {n(50920,lang)} {pt}"),
        (f"{'First ICU stay per patient, age ≥ 18' if T else 'Hasta başına ilk YBÜ yatışı, yaş ≥ 18'}\n{n(152760,lang)} {sm} · {n(50920,lang)} {pt}"),
        (f"{'Still in ICU and alive at L' if T else 'L anında hâlâ YBÜ’de ve hayatta'}\n{n(93698,lang)} {sm} · {n(40037,lang)} {pt}"),
        (f"{'Prior COPD/heart failure or AKI (KDIGO) before L' if T else 'Önceki KOAH/kalp yetmezliği veya L öncesi ABH (KDIGO)'}\n{n(27658,lang)} {sm} · {n(12031,lang)} {pt}"),
        (f"{'No vasopressor before L (final cohort)' if T else 'L öncesi vazopressör almamış (nihai kohort)'}\n{n(13802,lang)} {sm} · {n(6292,lang)} {pt} · {n(733,lang)} {ev} ({'5.3%' if T else '%5,3'})")]
    es=[(f"{'First ICU stay × 3 landmarks' if T else 'İlk YBÜ yatışı × 3 landmark'}\n{n(418101,lang)} {sm} · {n(139367,lang)} {pt} · 208 {hs}"),
        (f"{'Age ≥ 18' if T else 'Yaş ≥ 18'}\n{n(416556,lang)} {sm} · {n(138852,lang)} {pt}"),
        (f"{'Still in ICU and alive at L' if T else 'L anında hâlâ YBÜ’de ve hayatta'}\n{n(226348,lang)} {sm} · {n(96455,lang)} {pt}"),
        (f"{'Prior COPD/HF (pasthistory) or AKI (KDIGO) before L' if T else 'KOAH/KY öyküsü (pasthistory) veya L öncesi ABH'}\n{n(84162,lang)} {sm} · {n(35394,lang)} {pt}"),
        (f"{'No vasopressor before L (all hospitals)' if T else 'L öncesi vazopressör almamış (tüm hastaneler)'}\n{n(65414,lang)} {sm} · {n(28177,lang)} {pt} · 204 {hs} · {n(2072,lang)} {ev}")]
    ys=[0.84,0.74,0.64,0.54,0.44]
    for col,items in [(0.27,ms),(0.73,es)]:
        for i,(y,tx) in enumerate(zip(ys,items)):
            box(ax,col,y,0.42,0.065,tx,bold=(i==4)); 
            if i: arr(ax,col,ys[i-1]-0.0325,col,y+0.0325)
    # MIMIC validation
    arr(ax,0.16,0.4075,0.16,0.33); arr(ax,0.38,0.4075,0.38,0.33)
    box(ax,0.16,0.27,0.20,0.12,('Internal validation\npatient-grouped 2×5 CV\n5 seeds · 7 input definitions\n(K1–K7; K7 primary)' if T else
        'İç doğrulama\nhasta-gruplu 2×5 ÇD\n5 tohum · 7 girdi tanımı\n(K1–K7; K7 birincil)'),fc='#eaf2fc',ec=C1)
    box(ax,0.38,0.27,0.20,0.12,(f"Temporal validation\ntrain 2008–2013: {n(9168,lang)} / 447\nvalidation 2014–2016: {n(2576,lang)} / 147\ntest 2017–2019: {n(2058,lang)} / 139" if T else
        f"Zamansal doğrulama\neğitim 2008–2013: {n(9168,lang)} / 447\ndoğrulama 2014–2016: {n(2576,lang)} / 147\ntest 2017–2019: {n(2058,lang)} / 139"),fc='#eaf2fc',ec=C1)
    # eICU subset
    arr(ax,0.73,0.4075,0.73,0.33)
    box(ax,0.73,0.27,0.42,0.12,(f"Primary subset: hospitals in which ≥ 25% of all unit stays\nhad any infusiondrug record\n{n(37181,lang)} {sm} · {n(16331,lang)} {pt} · 115 {hs} · {n(1306,lang)} {ev} (3.5%)\nSensitivity: all hospitals, ≥ 10% hospitals, diagnosis-table cohort" if T else
        f"Ana küme: tüm YBÜ yatışlarının ≥ %25’inde herhangi bir\ninfusiondrug kaydı olan hastaneler\n{n(37181,lang)} {sm} · {n(16331,lang)} {pt} · 115 {hs} · {n(1306,lang)} {ev} (%3,5)\nDuyarlılık: tüm hastaneler, ≥ %10 hastaneler, diagnosis tablosu kohortu"),fc='#fdeee6',ec=C2)
    # transfer arrow
    for x in (0.16,0.38): ax.plot([x,x],[0.205,0.175],color='#666666',lw=1)
    ax.plot([0.16,0.38],[0.175,0.175],color='#666666',lw=1); ax.plot([0.27,0.27],[0.175,0.12],color='#666666',lw=1)
    arr(ax,0.27,0.12,0.515,0.12); arr(ax,0.73,0.205,0.73,0.155)
    box(ax,0.73,0.12,0.42,0.07,('Structured MIMIC-IV models refitted without report variable, then frozen\nno refitting or recalibration in eICU · MIMIC-IV threshold carried over\nhospital-cluster bootstrap · hospital-level meta-analysis' if T else
        'Rapor değişkeni olmadan eğitilmiş yapısal MIMIC-IV modelleri\neICU’da yeniden eğitim/kalibrasyon yok · MIMIC-IV eşiği aynen taşındı\nhastane kümeli bootstrap · hastane düzeyinde meta-analiz'),fc='#efefef',ec='#666666',fs=8)
    ax.text(0.27,0.06,('Text models are not transported: eICU has no clinical notes' if T else 'Metin modelleri taşınmadı: eICU’da klinik not yok'),ha='center',fontsize=7.8,color='#666666',style='italic')
    f.savefig(OUT+f'Figure1_{lang}.png',dpi=300); plt.close(f)
for lang in ['en']:
    fig1(lang); fig2(lang); fig3(lang); fig4(lang)
print('ok')
