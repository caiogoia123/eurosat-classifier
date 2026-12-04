from pathlib import Path
import json
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import matplotlib.pyplot as plt
import math

# ---------- Caminhos ----------
DATA_DIR = Path("dataset/raw/EuroSAT")
DATA_MODEL = Path("experimentos/cnn_v5_filter/models/best_model.pt")
FIG_DIR = Path("experimentos/cnn_v5_filter/figures")
label_map = json.loads((DATA_DIR / "label_map.json").read_text())
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Usando:", device)

# ---------- Dataset ----------
class EuroSATDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform):
        self.df = pd.read_csv(csv_path, index_col=0)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.img_dir / row["Filename"]).convert("RGB")
        return self.transform(img), row["Label"]

transform = transforms.ToTensor()
test_ds   = EuroSATDataset(DATA_DIR / "test.csv", DATA_DIR, transform)

print(f"Teste: {len(test_ds)}")


# ---------- DataLoader ----------
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# ---------- Modelo ----------
model = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(128 * 8 * 8, 128), nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 10),
).to(device)
print("Parâmetros:", sum(p.numel() for p in model.parameters()))

print(model.load_state_dict(torch.load(DATA_MODEL)))

# ----- Teste -----

model.eval()
test_loss = 0                                                        
test_correct = 0
loss_fn = nn.CrossEntropyLoss()
all_preds = []
all_labels = []
all_conf = []


with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs)         
        guess = preds.argmax(dim=1)
        all_conf.append(preds.softmax(dim=1).max(dim=1).values)                             
        
        test_loss += loss_fn(preds, labels).item()                   
        test_correct += (guess == labels).sum().item()
        
        all_preds.append(guess)
        all_labels.append(labels)

all_preds = torch.cat(all_preds)
all_labels = torch.cat(all_labels)
all_conf = torch.cat(all_conf)

print(f"Formato das predição : {all_preds.shape} | Formato das Respostas : {all_labels.shape}")

# --------- Matriz Confusao ---------

matriz_confusao =  torch.zeros(10, 10, dtype=torch.int64)
# print(matriz_confusao)
for real, previsto in zip(all_labels,all_preds):
    matriz_confusao[real,previsto] +=1
print("-------- Matriz de Confusão --------")
print(f"{matriz_confusao}")


# --------- Acuracia ---------

total_por_linha = matriz_confusao.sum(dim=1)
print(f"Total por Linhas: {total_por_linha}")
lista_acertos = torch.zeros(10,dtype=torch.int64)
for i in range(0,10,1):
    lista_acertos [i]= matriz_confusao[i,i]
    # print(valor)
print(f"Quantidade de acertos por classe: {lista_acertos}")

idx_label_map = {v: k for k, v in label_map.items()}

acuracia = lista_acertos / total_por_linha
# print(f"Acuracia:{acuracia}")

print("-------- Acurácia --------")
for i in range(0,10,1):
    print(f"{idx_label_map[i]} | Acurácia: {acuracia[i]:.2%}")


# --------- Precisao ---------

total_por_coluna = matriz_confusao.sum(dim=0)
# print(f"Total por Colunas: {total_por_coluna}")
precisao = lista_acertos / total_por_coluna
# print(f"Precisão:{precisao}")

print("-------- Precisão --------")
for i in range(0,10,1):
    print(f"{idx_label_map[i]} | Precisão : {precisao[i]:.2%}")


# --------- Resultado Final ---------

test_loss = test_loss / len(test_loader)
print("-------- Resultado Final --------")
print(f"Teste: loss {test_loss:.3f}, acc {test_correct / len(test_ds):.2%}")

# --------- Plotagem de Gráficos ------

def plotar_matriz(matriz, nomes, titulo, caminho, formato="{:d}"):
    matriz = matriz.cpu().numpy()                      # tensor -> numpy (o matplotlib prefere)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matriz, cmap="Blues")
    fig.colorbar(im, ax=ax)

    # nomes nos eixos
    ax.set_xticks(range(len(nomes)), labels=nomes, rotation=45, ha="right")
    ax.set_yticks(range(len(nomes)), labels=nomes)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(titulo)

    # número dentro de cada célula (texto branco nas células escuras)
    limite = matriz.max() / 2
    for linha in range(matriz.shape[0]):
        for coluna in range(matriz.shape[1]):
            valor = matriz[linha, coluna]
            cor = "white" if valor > limite else "black"
            ax.text(coluna, linha, formato.format(valor),
                    ha="center", va="center", color=cor, fontsize=9)

    fig.tight_layout()
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)   # cria a pasta figures se não existir
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    return fig


nomes = [idx_label_map[i] for i in range(len(idx_label_map))]

plotar_matriz(matriz_confusao, nomes,
              "Matriz de confusão - teste (contagem)",
              FIG_DIR / "matriz_confusao.png")

# --------- Matriz Normalizada ------

total_por_linha_ajustado = total_por_linha.unsqueeze(1)
matriz_norm = matriz_confusao / total_por_linha_ajustado

plotar_matriz(matriz_norm, nomes,
              "Matriz de confusão - teste (normalizada por linha)",
              FIG_DIR / "matriz_confusao_normalizada.png",
              formato="{:.2f}")
# plt.show()

# -------- Galeria de Erros -------

idx_errors = torch.where((all_labels==3) & (all_preds==8))[0]
idx_acertos_highway = torch.where((all_labels==3) & (all_preds==3))[0]
idx_acertos_river = torch.where((all_labels==8) & (all_preds==8))[0]

def comparar_galerias(grupos, dataset, caminho, n=8, confiancas=None):
    fig, axes = plt.subplots(len(grupos), n, figsize=(n * 1.8, len(grupos) * 2.3))
    for linha, (titulo, indices) in enumerate(grupos.items()):
        for coluna in range(n):
            ax = axes[linha, coluna]
            ax.axis("off")
            if coluna < len(indices):
                i = indices[coluna].item()
                img, _ = dataset[i]
                ax.imshow(img.permute(1, 2, 0))
                if confiancas is not None:
                    ax.text(0.5, -0.06, f"{confiancas[i]:.0%}", transform=ax.transAxes,
                            ha="center", va="top", fontsize=8)
        axes[linha, 0].set_title(titulo, loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    return fig


comparar_galerias({
    "Highway certas":           idx_acertos_highway,
    "Highway → River (erros)":  idx_errors,
    "River certos":             idx_acertos_river,
}, test_ds, FIG_DIR / "comparacao_highway_river.png")


# -------- Galeria HerbaceousVegetation x PermanentCrop -------
HERB, PERM = label_map["HerbaceousVegetation"], label_map["PermanentCrop"]

grupos_herb_perm = {
    "Herbaceous certas":                  torch.where((all_labels == HERB) & (all_preds == HERB))[0],
    "Herbaceous → PermanentCrop (erros)": torch.where((all_labels == HERB) & (all_preds == PERM))[0],
    "PermanentCrop → Herbaceous (erros)": torch.where((all_labels == PERM) & (all_preds == HERB))[0],
    "PermanentCrop certas":               torch.where((all_labels == PERM) & (all_preds == PERM))[0],
}

for titulo, idx in grupos_herb_perm.items():
    print(f"{titulo}: {len(idx)} imagens | confiança média {all_conf[idx].mean():.1%}")

n_erros = max(len(grupos_herb_perm["Herbaceous → PermanentCrop (erros)"]),
              len(grupos_herb_perm["PermanentCrop → Herbaceous (erros)"]))

comparar_galerias(grupos_herb_perm, test_ds,
                  FIG_DIR / "comparacao_herbaceous_permanentcrop.png",
                  n=n_erros, confiancas=all_conf)



plt.show()


'''

# ---------- Carregar o melhor modelo ----------
model.load_state_dict(torch.load("models/best_model.pt"))

# ---------- Testar uma imagem ----------
label_map = json.loads((DATA_DIR / "label_map.json").read_text())
idx_to_class = {v: k for k, v in label_map.items()}

img, label = val_ds[0]
with torch.no_grad():
    probs = model(img.unsqueeze(0).to(device)).softmax(dim=1)[0]
idx = probs.argmax().item()
print(f"\nReal: {idx_to_class[label]} | Previsto: {idx_to_class[idx]} ({probs[idx]:.1%})")

'''