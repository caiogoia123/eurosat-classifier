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

Cada versão do modelo tem a sua pasta, com código, modelo, figuras e notas. Depois de pronta, uma versão não é mais alterada.

```
eurosat-classifier/
├── dataset/raw/EuroSAT/            # imagens + CSVs (não versionado)
├── experimentos/
│   └── cnn_v1_baseline/
│       ├── train.py                # treino com early stopping
│       ├── evaluate.py             # avaliação no teste
│       ├── inspect_model.py        # passo a passo do modelo, camada por camada
│       ├── show_features.py        # filtros e mapas de ativação
│       ├── models/                 # modelo treinado (não versionado)
│       ├── figures/                # gráficos gerados pela avaliação
│       └── NOTAS.md                # o que mudou, resultados e aprendizados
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
python experimentos/cnn_v1_baseline/train.py      # treina e salva o modelo
python experimentos/cnn_v1_baseline/evaluate.py   # avalia no teste e salva as figuras
```

## Evolução do modelo

| Versão | Mudança | Acurácia (teste) | Recall Highway |
|---|---|---|---|
| [v1](experimentos/cnn_v1_baseline/NOTAS.md) | baseline | 86,59% | 60,0% |

## Modelo (v1)

CNN simples com 3 blocos convolucionais e 549.290 parâmetros:

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → [64, 8, 8] → Flatten → Linear(128) → Linear(10)
```

- Loss: CrossEntropyLoss
- Otimizador: Adam (lr = 0,001)
- Batch: 64
- Early stopping: paciência de 5 épocas sobre a loss de validação
- Treinado em CPU

## Resultados (v1)

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 14) | 86,39% | 0,409 |
| **Teste** | **86,59%** | **0,398** |

### Por classe (teste)

![Matriz de confusão normalizada](experimentos/cnn_v1_baseline/figures/matriz_confusao_normalizada.png)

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

A matriz em contagem absoluta está em [`matriz_confusao.png`](experimentos/cnn_v1_baseline/figures/matriz_confusao.png).

**Por que o modelo erra:** comparando as imagens, as Highways confundidas com River têm fundo de floresta escura, o mesmo contexto dos rios. O modelo olha mais a cor e o fundo do que a forma da faixa.

![Comparação Highway × River](experimentos/cnn_v1_baseline/figures/comparacao_highway_river.png)

## Próximos passos

- [x] Matriz de confusão e acurácia por classe
- [x] Galeria de erros (ver as imagens que o modelo errou)
- [ ] v2: ColorJitter no treino
- [ ] Curvas de treino (loss e acurácia por época)
- [ ] Data augmentation e Dropout
- [ ] BatchNorm e scheduler de learning rate
- [ ] Transfer learning (ResNet18)
- [ ] Versão com as 13 bandas espectrais