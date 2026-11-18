# EuroSAT Classifier

Projeto de estudo de **deep learning**: classificação de imagens de satélite em 10 tipos de uso do solo, usando uma CNN construída do zero em PyTorch.

## Dataset

[EuroSAT (Kaggle)](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset): 27.000 imagens RGB de 64×64 pixels do satélite Sentinel-2, divididas em 10 classes:

AnnualCrop · Forest · HerbaceousVegetation · Highway · Industrial · Pasture · PermanentCrop · Residential · River · SeaLake

| Split | Imagens |
|---|---|
| Treino | 18.900 |
| Validação | 5.400 |
| Teste | 2.700 |

O dataset não está no repositório (cerca de 2 GB). Baixe pelo Kaggle e extraia em `dataset/raw/`.

## Estrutura

```
eurosat-classifier/
├── codigo/CNN/
│   ├── train_cnn.py            # treino com early stopping
│   ├── evaluate_test.py        # avaliação no conjunto de teste
│   ├── inspect_model.py        # passo a passo do modelo, camada por camada
│   └── show_features_model.py  # visualização dos filtros e mapas de ativação
├── dataset/raw/EuroSAT/        # imagens + CSVs (não versionado)
├── models/                     # modelo treinado (não versionado)
├── reports/figures/            # gráficos gerados pela avaliação
└── requirements.txt
```

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Todos os scripts rodam a partir da raiz do projeto:

```bash
python codigo/CNN/train_cnn.py       # treina e salva models/best_model.pt
python codigo/CNN/evaluate_test.py   # avalia no teste e salva as matrizes de confusão
```

## Modelo

CNN simples com 3 blocos convolucionais e 549.290 parâmetros:

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → [64, 8, 8] → Flatten → Linear(128) → Linear(10)
```

- Loss: CrossEntropyLoss
- Otimizador: Adam (lr = 0,001)
- Batch: 64
- Early stopping: paciência de 5 épocas sobre a loss de validação
- Treinado em CPU

## Resultados

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 14) | 86,39% | 0,409 |
| **Teste** | **86,59%** | **0,398** |

### Por classe (teste)

![Matriz de confusão normalizada](reports/figures/matriz_confusao_normalizada.png)

Cada linha é a classe real e soma 1. A diagonal mostra quanto de cada classe o modelo acertou.

| Classe | Recall | Precisão |
|---|---|---|
| AnnualCrop | 85,0% | 90,4% |
| Forest | 94,3% | 94,6% |
| HerbaceousVegetation | 85,0% | 84,2% |
| Highway | **60,0%** | 81,5% |
| Industrial | 94,4% | 89,1% |
| Pasture | 83,5% | 86,1% |
| PermanentCrop | 76,0% | 77,6% |
| Residential | 97,3% | 95,1% |
| River | 91,2% | **70,8%** |
| SeaLake | 94,0% | 94,3% |

- **Recall:** das imagens que eram da classe, quantas o modelo acertou.
- **Precisão:** das vezes que o modelo chutou a classe, quantas estavam certas.

**Principais erros:**
- **Highway → River (18%)**: é o maior erro. Puxa o recall da Highway para 60% e a precisão do River para 71%.
- **PermanentCrop → HerbaceousVegetation (11%)**: plantações e vegetação se confundem entre si.

A matriz em contagem absoluta está em [`reports/figures/matriz_confusao.png`](reports/figures/matriz_confusao.png).

## Próximos passos

- [x] Matriz de confusão e acurácia por classe
- [ ] Galeria de erros (ver as imagens que o modelo errou)
- [ ] Curvas de treino (loss e acurácia por época)
- [ ] Data augmentation e Dropout
- [ ] BatchNorm e scheduler de learning rate
- [ ] Transfer learning (ResNet18)
- [ ] Versão com as 13 bandas espectrais