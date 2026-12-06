"""Gráficos que comparam as versões (v1 a v5) e mostram o dataset.

Lê os logs de treino e de avaliação de cada versão (pasta models/, não versionada)
e algumas imagens de dataset/raw/. Não treina nem carrega modelo nenhum.
Roda a partir da raiz do projeto:

    python experimentos/compare_versions.py
"""
from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# ---------- Caminhos ----------
EXP_DIR = Path("experimentos")
DATA_DIR = Path("dataset/raw/EuroSAT")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

VERSOES = {
    "v1\nbaseline":     EXP_DIR / "cnn_v1_baseline",
    "v2\nColorJitter":  EXP_DIR / "cnn_v2_colorjitter",
    "v3\nflips":        EXP_DIR / "cnn_v3_flips",
    "v4\nDropout 0,5":  EXP_DIR / "cnn_v4_dropout/runs/p0.5",
    "v5\n2× filtros":   EXP_DIR / "cnn_v5_filter",
}

label_map = json.loads((DATA_DIR / "label_map.json").read_text())
CLASSES = [nome for nome, _ in sorted(label_map.items(), key=lambda kv: kv[1])]


# ---------- Leitura dos logs ----------
RE_EPOCA = re.compile(
    r"^Época\s+(\d+) \| treino: loss ([\d.]+), acc ([\d.]+)% \| val: loss ([\d.]+), acc ([\d.]+)%"
)
RE_TESTE = re.compile(r"^Teste: loss ([\d.]+), acc ([\d.]+)%")
RE_RECALL = re.compile(r"^(\w+) \| Acurácia: ([\d.]+)%")


def ler_treino(pasta):
    linhas = []
    for linha in (pasta / "models/train_log.txt").read_text(encoding="utf-8").splitlines():
        m = RE_EPOCA.match(linha)
        if m:
            linhas.append([int(m[1])] + [float(x) for x in m.groups()[1:]])
    return pd.DataFrame(linhas, columns=["epoca", "loss_treino", "acc_treino", "loss_val", "acc_val"])


def ler_avaliacao(pasta):
    texto = (pasta / "models/eval_log.txt").read_text(encoding="utf-8").splitlines()
    acc_teste = next(float(RE_TESTE.match(l)[2]) for l in texto if RE_TESTE.match(l))
    recall = {m[1]: float(m[2]) for l in texto if (m := RE_RECALL.match(l))}
    return acc_teste, recall


treinos = {nome: ler_treino(pasta) for nome, pasta in VERSOES.items()}
avaliacoes = {nome: ler_avaliacao(pasta) for nome, pasta in VERSOES.items()}


def salvar(fig, nome):
    fig.savefig(FIG_DIR / nome, dpi=150, bbox_inches="tight")
    print("Salvo:", FIG_DIR / nome)


# ---------- 1. Acurácia no teste por versão ----------
nomes = list(VERSOES)
accs = [avaliacoes[n][0] for n in nomes]
cores = ["#c0504d" if a < accs[max(i - 1, 0)] else "#4f81bd" for i, a in enumerate(accs)]

fig, ax = plt.subplots(figsize=(8, 4.5))
barras = ax.bar(nomes, accs, color=cores, width=0.6)
for barra, acc in zip(barras, accs):
    ax.text(barra.get_x() + barra.get_width() / 2, acc + 0.25, f"{acc:.2f}%".replace(".", ","),
            ha="center", va="bottom", fontsize=10)
ax.set_ylim(80, 96)
ax.set_ylabel("Acurácia no teste (%)")
ax.set_title("Acurácia no teste por versão (cada versão muda uma coisa)")
ax.spines[["top", "right"]].set_visible(False)
ax.text(0.01, 0.98, "vermelho: piorou em relação à versão anterior", transform=ax.transAxes,
        ha="left", va="top", fontsize=8, color="#c0504d")
fig.tight_layout()
salvar(fig, "evolucao_acuracia.png")


# ---------- 2. Curvas de aprendizado ----------
fig, axes = plt.subplots(1, len(nomes), figsize=(18, 4), sharey=True)
for ax, nome in zip(axes, nomes):
    df = treinos[nome]
    melhor = df.loc[df["loss_val"].idxmin()]
    ax.plot(df["epoca"], df["loss_treino"], label="treino", color="#4f81bd")
    ax.plot(df["epoca"], df["loss_val"], label="validação", color="#f79646")
    ax.axvline(melhor["epoca"], color="gray", linestyle="--", linewidth=1)
    ax.set_title(nome.replace("\n", " · "))
    ax.set_xlabel("Época")
    ax.text(melhor["epoca"], 1.35, f" melhor: {int(melhor['epoca'])}", fontsize=8, color="gray")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Loss")
axes[0].set_ylim(0, 1.5)
axes[0].legend()
fig.suptitle("Loss de treino e de validação por época (linha tracejada: modelo salvo)", y=1.02)
fig.tight_layout()
salvar(fig, "curvas_aprendizado.png")


# ---------- 3. Recall por classe em cada versão ----------
recall = np.array([[avaliacoes[n][1][c] for n in nomes] for c in CLASSES])

fig, ax = plt.subplots(figsize=(10, 6.5))
im = ax.imshow(recall, cmap="RdYlGn", vmin=55, vmax=100, aspect="auto")
fig.colorbar(im, ax=ax, label="Recall no teste (%)")
ax.set_xticks(range(len(nomes)), labels=nomes)
ax.set_yticks(range(len(CLASSES)), labels=CLASSES)
for i in range(recall.shape[0]):
    for j in range(recall.shape[1]):
        ax.text(j, i, f"{recall[i, j]:.1f}".replace(".", ","), ha="center", va="center", fontsize=9)
ax.set_title("Recall por classe em cada versão")
fig.tight_layout()
salvar(fig, "recall_por_classe.png")


# ---------- 4. Amostras do dataset ----------
N_POR_CLASSE = 3
treino_csv = pd.read_csv(DATA_DIR / "train.csv", index_col=0)

# uma coluna por classe, para a figura ficar larga e caber bem no README
fig, axes = plt.subplots(N_POR_CLASSE, len(CLASSES), figsize=(len(CLASSES) * 1.3, N_POR_CLASSE * 1.45))
for coluna, classe in enumerate(CLASSES):
    amostra = treino_csv[treino_csv["ClassName"] == classe].sample(N_POR_CLASSE, random_state=42)
    for linha, arquivo in enumerate(amostra["Filename"]):
        ax = axes[linha, coluna]
        ax.imshow(Image.open(DATA_DIR / arquivo).convert("RGB"))
        ax.axis("off")
    titulo = classe.replace("Vegetation", "\nVegetation").replace("Crop", "\nCrop")
    axes[0, coluna].set_title(titulo, fontsize=9)
fig.suptitle("Amostras do treino (64×64 px, RGB do Sentinel-2)")
fig.tight_layout()
salvar(fig, "amostras_dataset.png")
