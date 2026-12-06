# EuroSAT Classifier

Projeto de estudo de **deep learning**: classificação de imagens de satélite em 10 tipos de uso do solo, usando uma CNN construída do zero em PyTorch.

## Dataset

[EuroSAT (Kaggle)](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset): 27.000 imagens RGB de 64×64 pixels do satélite Sentinel-2, divididas em 10 classes:

AnnualCrop · Forest · HerbaceousVegetation · Highway · Industrial · Pasture · PermanentCrop · Residential · River · SeaLake

![Três imagens de treino de cada classe](figures/amostras_dataset.png)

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
│   ├── cnn_v5_filter/                # mesma estrutura da v1
│   └── compare_versions.py           # gráficos que comparam as versões (lê os logs de models/)
├── figures/                          # gráficos do compare_versions.py
└── requirements.txt
```

## Como rodar

Python 3.13 (o `requirements.txt` não instala no 3.11).

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

O `requirements.txt` instala o PyTorch com CUDA (`torch 2.15.0+cu132`), para treinar numa GPU NVIDIA. Ele já traz a linha `--extra-index-url` do índice do PyTorch; sem ela, o `pip` não acha as versões com CUDA. Para rodar só em CPU, troque as duas linhas do PyTorch por `torch==2.15.0` e `torchvision==0.29.2` e tire a linha do índice. Os scripts escolhem a GPU sozinhos quando ela está disponível (`torch.cuda.is_available()`).

Todos os scripts rodam a partir da raiz do projeto, com a `.venv` ativa. Exemplo com a melhor versão:

```bash
python experimentos/cnn_v5_filter/train.py      # treina e salva o melhor modelo
python experimentos/cnn_v5_filter/evaluate.py   # avalia no teste e salva as figuras
python experimentos/compare_versions.py         # gráficos de comparação (precisa dos logs de treino e avaliação de cada versão)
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
- Early stopping com paciência de 20 épocas sobre a loss de validação. O teto era de 100 épocas; na rodada em CPU, a v4 encostou nele e foi refeita com teto de 200 (o resultado não mudou), e a partir daí o teto ficou em 200. Na GPU, nenhuma versão chegou perto do teto
- O modelo salvo é o da época com menor loss de validação
- O teste só é usado no fim, para avaliar o modelo escolhido
- Treinado na GPU (NVIDIA RTX 3050 Ti) desde 04/12/2026. Até 03/12/2026 o treino era em CPU; como a GPU não reproduz os números da CPU, mesmo com a mesma seed, todas as versões foram retreinadas na GPU. Os números da CPU estão no Histórico de cada `NOTAS.md`

## Evolução do modelo

Rodada na GPU, 04/12/2026:

| Versão | Mudança | Melhor época | Val loss | Teste acc | Teste loss | Recall Highway |
|---|---|---|---|---|---|---|
| [v1](experimentos/cnn_v1_baseline/NOTAS.md) | baseline | 15 | 0,439 | 85,81% | 0,428 | 68,4% |
| [v2](experimentos/cnn_v2_colorjitter/NOTAS.md) | ColorJitter no treino | 15 | 0,470 | 84,22% | 0,445 | 64,4% |
| [v3](experimentos/cnn_v3_flips/NOTAS.md) | flips horizontal e vertical no treino | 42 | 0,272 | 91,22% | 0,262 | 80,8% |
| [v4](experimentos/cnn_v4_dropout/NOTAS.md) | Dropout 0,5 antes da última camada | 68 | 0,232 | 93,44% | 0,213 | 86,4% |
| [v5](experimentos/cnn_v5_filter/NOTAS.md) | o dobro de filtros (32 / 64 / 128) | 44 | **0,196** | **93,85%** | **0,186** | **88,8%** |

![Acurácia no teste por versão](figures/evolucao_acuracia.png)

**Curvas de treino:** na v1 e na v2, a loss de validação para de cair por volta da época 15 e volta a subir, enquanto a de treino continua caindo: é o overfitting. A partir da v3 as duas curvas ficam próximas por muito mais épocas. A linha tracejada marca a época do modelo salvo.

![Loss de treino e de validação por época, v1 a v5](figures/curvas_aprendizado.png)

Rodada em CPU, até 03/12/2026, para comparação:

| Versão | Melhor época | Val loss | Teste acc | Teste loss | Recall Highway |
|---|---|---|---|---|---|
| v1 | 14 | 0,410 | 86,41% | 0,412 | 64,0% |
| v2 | 16 | 0,456 | 84,52% | 0,448 | 65,2% |
| v3 | 48 | 0,270 | 91,19% | 0,283 | 82,8% |
| v4 | 95 | 0,214 | 93,89% | 0,208 | 90,4% |
| v5 | 38 | 0,189 | 94,00% | 0,192 | 88,0% |

**O que cada versão ensinou:**

_Os números citados abaixo são da rodada em CPU._

- **v1:** o modelo decora o treino (overfitting). Na época em que parou, tinha 97% de acerto no treino e 85% na validação. Ele também confunde Highway com River olhando o fundo e a cor da imagem, não a forma.
- **v2 (resultado negativo):** variar brilho, contraste e cor atrapalhou. Nessas imagens a cor é uma pista legítima: os tons de verde separam as classes de vegetação. HerbaceousVegetation caiu de 83% para 71%.
- **v3:** girar e espelhar as imagens não muda a classe de uma foto de satélite, mas impede o modelo de decorar. Ele treinou por mais tempo (melhor época 48 contra 14) e ganhou quase 5 pontos.
- **v4:** desligar neurônios aleatórios no treino atacou o overfitting que sobrava. Testei p = 0,2 e p = 0,5 e escolhi 0,5 pela loss de validação (0,214 contra 0,240). A Highway, pior classe desde a v1, chegou a 90%.
- **v5:** dobrar os filtros baixou a loss de validação (0,214 → 0,189) e o modelo convergiu bem mais rápido (melhor época 38 contra 95). No teste a acurácia quase empatou (+0,1 ponto), e a confusão HerbaceousVegetation ↔ PermanentCrop não mudou: a hipótese de que mais filtros resolveriam essa textura não se confirmou.

## Resultados (v5, melhor versão)

Rodada na GPU, 04/12/2026:

| Conjunto | Acurácia | Loss |
|---|---|---|
| Validação (melhor época: 44) | 93,09% | 0,196 |
| **Teste** | **93,85%** | **0,186** |

### Por classe (teste)

![Matriz de confusão normalizada da v5](experimentos/cnn_v5_filter/figures/matriz_confusao_normalizada.png)

Cada linha é a classe real e soma 1. A diagonal mostra quanto de cada classe o modelo acertou.

| Classe | Recall v1 | Recall v2 | Recall v3 | Recall v4 | Recall v5 | Precisão v5 |
|---|---|---|---|---|---|---|
| AnnualCrop | 86,7% | 88,3% | 87,7% | 93,7% | 94,3% | 93,7% |
| Forest | 97,3% | 95,7% | 99,0% | 99,3% | 99,3% | 94,9% |
| HerbaceousVegetation | 75,7% | 60,0% | 84,0% | 94,0% | 91,0% | 88,1% |
| Highway | 68,4% | 64,4% | 80,8% | 86,4% | **88,8%** | 96,1% |
| Industrial | 91,2% | 96,4% | 94,4% | 96,8% | 94,4% | 97,1% |
| Pasture | 83,0% | 83,0% | 92,0% | 90,0% | 91,0% | 90,5% |
| PermanentCrop | 73,6% | 81,6% | 86,0% | 82,4% | 85,6% | 91,1% |
| Residential | 99,3% | 95,7% | 98,7% | 98,3% | 98,3% | 98,0% |
| River | 88,4% | 80,0% | 90,0% | 90,8% | 94,4% | 89,4% |
| SeaLake | 90,0% | 94,3% | 97,7% | 98,7% | 98,3% | 98,7% |

- **Recall:** das imagens que eram da classe, quantas o modelo acertou.
- **Precisão:** das vezes que o modelo chutou a classe, quantas estavam certas.

O mesmo recall em forma de mapa de calor: dá para ver a queda da HerbaceousVegetation na v2 e a Highway subindo de 68% para 89%.

![Recall por classe em cada versão](figures/recall_por_classe.png)

**Principais erros que sobraram na v5:**
- **PermanentCrop → HerbaceousVegetation (21 imagens, 8%)** e o caminho inverso (8). É a maior confusão desde a v3. Somando os dois sentidos: 41 na v3, 36 na v4 e 29 na v5.
- **Highway → River (11 imagens, 4%)** e River → Highway (3). Na v1 eram 33 Highways confundidas com River (13%).

A matriz em contagem absoluta está em [`matriz_confusao.png`](experimentos/cnn_v5_filter/figures/matriz_confusao.png).

**Galeria HerbaceousVegetation × PermanentCrop (v5):** acertos e erros das duas classes, com a confiança do modelo embaixo de cada imagem. A análise não foi feita e fica entre as ideias para continuar.

![Comparação HerbaceousVegetation × PermanentCrop na v5](experimentos/cnn_v5_filter/figures/comparacao_herbaceous_permanentcrop.png)

**Por que o modelo confundia Highway com River (análise da v1):** as Highways confundidas com River têm fundo de floresta escura, o mesmo contexto dos rios. O modelo olhava mais a cor e o fundo do que a forma da faixa. A análise foi feita na rodada em CPU; a figura abaixo foi regerada com o modelo da GPU.

![Comparação Highway × River na v1](experimentos/cnn_v1_baseline/figures/comparacao_highway_river.png)

## Status

Projeto encerrado em 04/12/2026, na v5.

**O que foi feito:**
- Matriz de confusão e acurácia por classe
- Galeria de erros (ver as imagens que o modelo errou)
- v2: ColorJitter no treino
- v3: flips no treino
- v4: Dropout (0,2 e 0,5)
- v5: o dobro de filtros
- Retreino de todas as versões na GPU
- Galeria de erros HerbaceousVegetation × PermanentCrop
- Gráficos de comparação entre versões: acurácia, curvas de treino, recall por classe e amostras do dataset (`experimentos/compare_versions.py`)

## Ideias para continuar

- Analisar a galeria HerbaceousVegetation × PermanentCrop, para separar os erros em imagens ambíguas e imagens com estrutura visível (talhões, fileiras)
- BatchNorm, weight decay e scheduler de learning rate
- Transfer learning (ResNet18) no mesmo dado RGB
- Versão com as 13 bandas espectrais do Sentinel-2. Cuidado: os CSVs da pasta `EuroSATallBands/` dividem treino, validação e teste de outro jeito que os do RGB (só 251 imagens de teste em comum) e incluem imagens `Bombay_*` que não existem no RGB. Para comparar com as outras versões, use a mesma divisão do RGB, trocando `.jpg` por `.tif`.
