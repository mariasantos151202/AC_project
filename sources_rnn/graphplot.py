import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sources_rnn.config as config
from sources_rnn.config import *


def plot_histories(kfold:int, model_name:str,ylim_loss=None):
    # Loss and accuracy curves for several experiments. Dashed = train, solid = validation.
    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(13,4)
    )
    fig.suptitle(f"{model_name}_fold_{kfold}")
    max_epochs=0

    for model, h in config.HISTORY_DICT.items():
        name=model.split("_")[0]
        
        ep = np.arange(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["loss"], "--", color="blue", alpha=0.7)
        axes[0].plot(ep, h["val_loss"], "-", color="blue", label=name)
        
        k = int(np.argmin(h["val_loss"]))                       # epoch with the lowest validation loss
        axes[0].plot(k + 1, h["val_loss"][k], "o", color="blue", markersize=7, markeredgecolor="black")
        
        axes[1].plot(ep, h["accuracy"], "--", color="orange", alpha=0.7)
        axes[1].plot(ep, h["val_accuracy"], "-", color="orange", label=name)
    
    axes[0].set_title(f"Loss plot")
    axes[1].set_title(f"Accuracy plot") 

    if max_epochs <= 15:
        x_step=2
    elif max_epochs <= 30:
        x_step = 2
    
    for ax in axes:
        ax.set_xlabel("epoch");
        if max_epochs > 0:
            ax.set_xlim(1, max_epochs) 
        ax.xaxis.set_major_locator(MultipleLocator(x_step))
        ax.yaxis.set_major_locator(MultipleLocator(0.3))
        ax.grid(alpha=0.3)

    #Definição dos tamanhos dos eixos
    if ylim_loss is not None:
        axes[0].set_ylim(*ylim_loss)
    
  
    axes[0].legend(
        [
            Line2D([], [], ls="--", color="gray"), 
            Line2D([], [], ls="-", color="gray"),
            Line2D([], [], ls="", marker="o", color="gray", markeredgecolor="black")
        ],
        ["training", "validation", "min. validation loss"], 
        fontsize=8
    )

    axes[1].legend(
        [
            Line2D([], [], ls="--", color="orange"), 
            Line2D([], [], ls="-", color="orange"),
            Line2D([], [], ls="", marker="o", color="orange", markeredgecolor="black")
        ],
        ["training", "validation"], 
        fontsize=8
    )

    plt.tight_layout()
    plt.savefig(RESULTS_RUN_PATH/f"{model_name}-{kfold}_history.png", dpi=150)


def plot_metrics(path:str|Path|None=None):
    if path is None:
        path=METRICS_CV_PATH
    
    df = pd.read_csv(filepath_or_buffer=path, sep=",")
    metrics=["precision", "f1_score", "recall"]

    models= list(df["model_name"].unique())
    folds=sorted(df["fold"].unique()) #sorted 1-D Array of folds
    
    #Bar width, fold positions in Ox
    w, x = 0.8, np.arange(len(folds))
    bw=w/len(models)
    
    fig, axes=plt.subplots(1,len(metrics), figsize=(13,4), sharey=True)

    for ax, metric in zip(axes, metrics):
        for i, model in enumerate(models):

            sub = df[df["model_name"] == model].set_index("fold").reindex(folds) 
            offset=(i-(len(models)-1)/2)*bw
            bars= ax.bar(
                x+offset,
                sub[metric],
                bw,
                color=f"C{i%10}", alpha=0.8, label=model, edgecolor="black"
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

        ax.set_title(metric)
        ax.set_xlabel("fold")
        ax.set_xticks(x)
        ax.set_xticklabels(folds)
        ax.set_ylim(0,1.00)
        ax.grid(axis="y",alpha=0.15)
        ax.set_axisbelow(True)

    handles,labels=axes[0].get_legend_handles_labels()
    handles.append(Line2D([],[],ls="--",color="gray"))

    fig.legend(
        handles,
        labels,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(labels),
        frameon=True,
    )

    plt.savefig(RESULTS_RUN_PATH/"metrics_per_fold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)