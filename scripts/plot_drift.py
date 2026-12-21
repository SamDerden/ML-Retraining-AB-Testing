"""Графики по фактическим пакетам, отдельные от модели."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.common import DATA, OUTPUT

def main():
    folder = OUTPUT.parent / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    ref=pd.read_csv(DATA/"baseline_train.csv")
    control=pd.read_csv(DATA/"control.csv")
    drift=pd.read_csv(DATA/"drift.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.0),layout="constrained")
    colors=["#064a8c","#15a598","#f39049"]
    labels=["Эталон обучения","Контрольный поток","Поток с дрейфом"]
    for i,frame in enumerate([ref,control,drift]):
        axes[0].hist(frame.AGE,bins=np.arange(18,85,5),density=True,histtype="step",
                    color=colors[i],linewidth=2,label=labels[i])
        x=frame.PAY_0.value_counts(normalize=True).reindex(range(-2,9),fill_value=0)
        axes[1].bar(x.index+(i-1)*.25,x.values*100,width=.25,color=colors[i],label=labels[i])
    axes[0].set(xlabel="Возраст, лет",ylabel="Плотность",title="Возраст в трех пакетах")
    axes[1].set(xlabel="Код платежного статуса",ylabel="Доля, %",title="Статус платежа: PAY_0")
    for a in axes:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.20)
        a.legend(frameon=False,fontsize=8)
    fig.savefig(folder/"drift_distributions.png",dpi=180)
    plt.close(fig)
if __name__=="__main__":
    main()
