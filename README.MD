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

Cada versão do modelo tem a sua pasta, com código, modelo e figuras. Cada versão muda **uma coisa** em relação à anterior.

```
eurosat-classifier/
├── dataset/raw/EuroSAT/              # imagens + CSVs (não versionado)
├── experimentos/
│   ├── cnn_v1_baseline/
│   │   ├── train.py                  # treino com early stopping
│   │   ├── evaluate.py               # avaliação no teste
│   │   ├── inspect_model.py          # passo a passo do modelo, camada por camada
│   │   ├── show_features.py          # filtros e mapas de ativação
│   │   ├── models/                   # modelo treinado (não versionado)
│   │   ├── figures/                  # gráficos gerados pela avaliação
│   │   └── NOTAS.md                  # o que mudou, resultados e aprendizados
│   ├── cnn_v2_colorjitter/           # mesma estrutura (train, evaluate, models, figures, NOTAS)
│   └── cnn_v3_flips/
└── requirements.txt
```

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Todos os scripts rodam a partir da raiz do projeto. Troque `cnn_v3_flips` pela versão desejada:

```bash
python experimentos/cnn_v3_flips/train.py      # treina e salva o melhor modelo
python experimentos/cnn_v3_flips/evaluate.py   # avalia no teste e salva as figuras
```

## Modelo

Todas as versões até agora usam a mesma CNN, com 3 blocos convolucionais e 549.290 parâmetros:

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → [64, 8, 8] → Flatten → Linear(128) → Linear(10)
```

**Protocolo de treino (igual para todas as versões):**
- Loss: CrossEntropyLoss
- Otimizador: Adam (lr = 0,001), batch 64, seed 42
- Até 100 épocas, com early stopping de paciência 20 sobre a loss de validação
- O modelo salvo é o da época com menor loss de validação
- O teste só é usado no fim, para avaliar o modelo escolhido
- Treinado em CPU

## Evolução do modelo

| Versão | Mudança | Melhor época | Val loss | Teste acc | Teste loss | Recall Highway |
|---|---|---|---|---|---|---|
| [v1](experimentos/cnn_v1_baseline/NOTAS.md) | baseline | 14 | 0,410 | 86,41% | 0,412 | 64,0% |
| [v2](experimentos/cnn_v2_colorjitter/NOTAS.md) | ColorJitter no treino | 16 | 0,456 | 84,52% | 0,448 | 65,2% |
| [v3](experimentos/cnn_v3_flips/NOTAS.md) | flips horizontal e vertical no treino | 48 | 0,270 | **91,19%** | **0,283** | **82,8%** |

**O que cada versão ensinou:**
- **v1:** o modelo decora o treino (overfitting). Na época em que parou, tinha 97% de acerto no treino e 85% na validação. Ele também confunde Highway com River olhando o fundo e a cor da imagem, não a forma.
- **v2 (resultado negativo):** variar brilho, contraste e cor atrapalhou. Nessas imagens a cor é uma pista legítima: os tons de verde separam as classes de vegetação. HerbaceousVegetation caiu de 83% para 71%.
- **v3:** girar e espelhar as imagens não muda a classe de uma foto de satélite, mas impede o modelo de decorar. Ele treinou por mais tempo (melhor época 48 contra 14) e ganhou quase 5 pontos.

## Resultados (v3, melhor versão)

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 48) | 91,44% | 0,270 |
| **Teste** | **91,19%** | **0,283** |

### Por classe (teste)

![Matriz de confusão normalizada da v3](experimentos/cnn_v3_flips/figures/matriz_confusao_normalizada.png)

Cada linha é a classe real e soma 1. A diagonal mostra quanto de cada classe o modelo acertou.

| Classe | Recall v1 | Recall v2 | Recall v3 | Precisão v3 |
|---|---|---|---|---|
| AnnualCrop | 84,3% | 88,7% | 94,0% | 88,7% |
| Forest | 98,0% | 99,0% | 98,7% | 92,8% |
| HerbaceousVegetation | 83,0% | 71,3% | 84,0% | 91,3% |
| Highway | 64,0% | 65,2% | **82,8%** | 85,2% |
| Industrial | 93,6% | 93,6% | 90,4% | 97,4% |
| Pasture | 78,5% | 75,0% | 88,5% | 90,8% |
| PermanentCrop | 78,4% | 81,2% | 86,0% | 82,7% |
| Residential | 99,0% | 96,0% | 99,0% | 94,9% |
| River | 88,0% | 72,8% | 86,4% | 87,5% |
| SeaLake | 91,0% | 95,0% | 98,0% | 99,0% |

- **Recall:** das imagens que eram da classe, quantas o modelo acertou.
- **Precisão:** das vezes que o modelo chutou a classe, quantas estavam certas.

**Principais erros que sobraram na v3:**
- **HerbaceousVegetation → PermanentCrop (22 imagens, 7%)** e o caminho inverso (13). Hoje é a maior confusão.
- **Highway ↔ River (13 em cada sentido, 5%)**. Na v1 eram 30 Highways confundidas com River (12%).

A matriz em contagem absoluta está em [`matriz_confusao.png`](experimentos/cnn_v3_flips/figures/matriz_confusao.png).

**Por que o modelo confundia Highway com River (análise da v1):** as Highways confundidas com River têm fundo de floresta escura, o mesmo contexto dos rios. O modelo olhava mais a cor e o fundo do que a forma da faixa.

![Comparação Highway × River na v1](experimentos/cnn_v1_baseline/figures/comparacao_highway_river.png)

## Próximos passos

- [x] Matriz de confusão e acurácia por classe
- [x] Galeria de erros (ver as imagens que o modelo errou)
- [x] v2: ColorJitter no treino
- [x] v3: flips no treino
- [ ] v4: Dropout
- [ ] Curvas de treino (loss e acurácia por época)
- [ ] BatchNorm, weight decay e scheduler de learning rate
- [ ] Transfer learning (ResNet18)
- [ ] Versão com as 13 bandas espectrais
