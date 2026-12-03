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

Cada versão do modelo tem a sua pasta, com código, modelo e figuras. Cada versão muda **uma coisa** em relação à anterior. Quando uma versão testa mais de um valor da mesma ideia, cada valor fica numa pasta dentro de `runs/`.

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
│   ├── cnn_v3_flips/
│   ├── cnn_v4_dropout/
│   │   ├── NOTAS.md
│   │   └── runs/
│   │       ├── p0.2/                 # train, evaluate, models, figures
│   │       └── p0.5/                 # valor escolhido
│   └── cnn_v5_filter/                # mesma estrutura da v1
└── requirements.txt
```

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Todos os scripts rodam a partir da raiz do projeto. Exemplo com a melhor versão:

```bash
python experimentos/cnn_v5_filter/train.py      # treina e salva o melhor modelo
python experimentos/cnn_v5_filter/evaluate.py   # avalia no teste e salva as figuras
```

## Modelo

Todas as versões usam a mesma estrutura de CNN, com 3 blocos convolucionais:

```
[3, 64, 64] → Conv+ReLU+Pool ×3 → Flatten → Linear(128) + ReLU → Dropout (v4 em diante) → Linear(10)
```

| Versões | Filtros por bloco | Saída das convs | Parâmetros |
|---|---|---|---|
| v1 a v4 | 16 / 32 / 64 | [64, 8, 8] | 549.290 |
| v5 | 32 / 64 / 128 | [128, 8, 8] | 1.143.242 |

O Dropout não tem parâmetros.

**Protocolo de treino (igual para todas as versões):**
- Loss: CrossEntropyLoss
- Otimizador: Adam (lr = 0,001), batch 64, seed 42
- Early stopping com paciência de 20 épocas sobre a loss de validação. O teto era de 100 épocas; a rodada final da v4 encostou nele e foi refeita com teto de 200 (o resultado não mudou), e a partir daí o teto ficou em 200
- O modelo salvo é o da época com menor loss de validação
- O teste só é usado no fim, para avaliar o modelo escolhido
- Treinado em CPU

## Evolução do modelo

| Versão | Mudança | Melhor época | Val loss | Teste acc | Teste loss | Recall Highway |
|---|---|---|---|---|---|---|
| [v1](experimentos/cnn_v1_baseline/NOTAS.md) | baseline | 14 | 0,410 | 86,41% | 0,412 | 64,0% |
| [v2](experimentos/cnn_v2_colorjitter/NOTAS.md) | ColorJitter no treino | 16 | 0,456 | 84,52% | 0,448 | 65,2% |
| [v3](experimentos/cnn_v3_flips/NOTAS.md) | flips horizontal e vertical no treino | 48 | 0,270 | 91,19% | 0,283 | 82,8% |
| [v4](experimentos/cnn_v4_dropout/NOTAS.md) | Dropout 0,5 antes da última camada | 95 | 0,214 | 93,89% | 0,208 | **90,4%** |
| [v5](experimentos/cnn_v5_filter/NOTAS.md) | o dobro de filtros (32 / 64 / 128) | 38 | **0,189** | **94,00%** | **0,192** | 88,0% |

**O que cada versão ensinou:**
- **v1:** o modelo decora o treino (overfitting). Na época em que parou, tinha 97% de acerto no treino e 85% na validação. Ele também confunde Highway com River olhando o fundo e a cor da imagem, não a forma.
- **v2 (resultado negativo):** variar brilho, contraste e cor atrapalhou. Nessas imagens a cor é uma pista legítima: os tons de verde separam as classes de vegetação. HerbaceousVegetation caiu de 83% para 71%.
- **v3:** girar e espelhar as imagens não muda a classe de uma foto de satélite, mas impede o modelo de decorar. Ele treinou por mais tempo (melhor época 48 contra 14) e ganhou quase 5 pontos.
- **v4:** desligar neurônios aleatórios no treino atacou o overfitting que sobrava. Testei p = 0,2 e p = 0,5 e escolhi 0,5 pela loss de validação (0,214 contra 0,240). A Highway, pior classe desde a v1, chegou a 90%.
- **v5:** dobrar os filtros baixou a loss de validação (0,214 → 0,189) e o modelo convergiu bem mais rápido (melhor época 38 contra 95). No teste a acurácia quase empatou (+0,1 ponto), e a confusão HerbaceousVegetation ↔ PermanentCrop não mudou: a hipótese de que mais filtros resolveriam essa textura não se confirmou.

## Resultados (v5, melhor versão)

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 38) | 93,80% | 0,189 |
| **Teste** | **94,00%** | **0,192** |

### Por classe (teste)

![Matriz de confusão normalizada da v5](experimentos/cnn_v5_filter/figures/matriz_confusao_normalizada.png)

Cada linha é a classe real e soma 1. A diagonal mostra quanto de cada classe o modelo acertou.

| Classe | Recall v1 | Recall v2 | Recall v3 | Recall v4 | Recall v5 | Precisão v5 |
|---|---|---|---|---|---|---|
| AnnualCrop | 84,3% | 88,7% | 94,0% | 93,7% | 94,3% | 90,4% |
| Forest | 98,0% | 99,0% | 98,7% | 97,3% | 98,7% | 98,7% |
| HerbaceousVegetation | 83,0% | 71,3% | 84,0% | 88,7% | 92,0% | 91,4% |
| Highway | 64,0% | 65,2% | 82,8% | **90,4%** | 88,0% | 93,6% |
| Industrial | 93,6% | 93,6% | 90,4% | 96,0% | 93,2% | 97,5% |
| Pasture | 78,5% | 75,0% | 88,5% | 91,5% | 91,5% | 94,3% |
| PermanentCrop | 78,4% | 81,2% | 86,0% | 91,2% | 88,0% | 86,6% |
| Residential | 99,0% | 96,0% | 99,0% | 99,3% | 99,3% | 99,3% |
| River | 88,0% | 72,8% | 86,4% | 90,0% | 94,8% | 87,8% |
| SeaLake | 91,0% | 95,0% | 98,0% | 98,7% | 97,3% | 99,7% |

- **Recall:** das imagens que eram da classe, quantas o modelo acertou.
- **Precisão:** das vezes que o modelo chutou a classe, quantas estavam certas.

**Principais erros que sobraram na v5:**
- **PermanentCrop → HerbaceousVegetation (17 imagens, 7%)** e o caminho inverso (15). É a maior confusão desde a v3, e não mudou nem com mais regularização (v4) nem com mais filtros (v5).
- **Highway → River (13 imagens, 5%)** e River → Highway (6). Na v1 eram 30 Highways confundidas com River (12%).

A matriz em contagem absoluta está em [`matriz_confusao.png`](experimentos/cnn_v5_filter/figures/matriz_confusao.png).

**Por que o modelo confundia Highway com River (análise da v1):** as Highways confundidas com River têm fundo de floresta escura, o mesmo contexto dos rios. O modelo olhava mais a cor e o fundo do que a forma da faixa.

![Comparação Highway × River na v1](experimentos/cnn_v1_baseline/figures/comparacao_highway_river.png)

## Próximos passos

- [x] Matriz de confusão e acurácia por classe
- [x] Galeria de erros (ver as imagens que o modelo errou)
- [x] v2: ColorJitter no treino
- [x] v3: flips no treino
- [x] v4: Dropout (0,2 e 0,5)
- [x] v5: o dobro de filtros
- [ ] Galeria de erros HerbaceousVegetation × PermanentCrop
- [ ] Curvas de treino (loss e acurácia por época)
- [ ] BatchNorm, weight decay e scheduler de learning rate
- [ ] Transfer learning (ResNet18)
- [ ] Versão com as 13 bandas espectrais
