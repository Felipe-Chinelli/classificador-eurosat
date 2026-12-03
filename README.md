# Classificação de Imagens de Satélite com CNN (EuroSAT)

Global Solution da disciplina **Aprendizado Profundo com Redes Neurais Convolucionais**.

Uma Rede Neural Convolucional (CNN) construída do zero, sem modelos pré-treinados, que classifica imagens de satélite em quatro categorias de uso e cobertura do solo: **Residential**, **Industrial**, **Forest** e **River**. O melhor modelo está disponível em uma aplicação web.

**Aplicação web:** https://classificador-eurosat-pmxag4ggusxqz2mypuuxps.streamlit.app/

> O app roda no plano gratuito do Streamlit Community Cloud e pode entrar em repouso depois de um tempo sem acesso. Se aparecer um botão para reativar, clique nele e aguarde cerca de um minuto.

## Equipe

- Felipe Rodrigues Ribeiro dos Santos, RM 565274
- Manoela Oliveira Bello, RM 563952

## Resultados

Acurácia de **95,0% no conjunto de teste** (114 de 120 imagens) com o modelo escolhido (Exp 4).

Quatro arquiteturas foram comparadas. A escolha usou apenas a validação, e o teste foi mantido para a avaliação final.

| Exp | Arquitetura | Parâmetros | Treino | Validação | F1 val. | Gap |
|---|---|---|---|---|---|---|
| 1 | 1 conv (16), Dense 32 | 524.900 | 92,7% | 77,5% | 0,769 | 15,2 |
| 2 | 3 conv (32/64/128), Dense 128 | 1.142.468 | 94,8% | 88,3% | 0,882 | 6,5 |
| 3 | Exp 2 + BatchNorm + Dropout | 1.143.364 | 98,0% | 90,8% | 0,909 | 7,2 |
| 4 | Exp 3 + data augmentation, taxa 5e-4 | 1.143.364 | 95,4% | 91,7% | 0,917 | 3,7 |

Gap = acurácia de treino menos a de validação, em pontos percentuais.

Desempenho do Exp 4 no teste:

| Classe | Precisão | Recall | F1 |
|---|---|---|---|
| Residential | 0,938 | 1,000 | 0,968 |
| Industrial | 1,000 | 0,967 | 0,983 |
| Forest | 0,933 | 0,933 | 0,933 |
| River | 0,931 | 0,900 | 0,915 |

Quatro dos seis erros acontecem entre Forest e River. Florestas escuras e uniformes lembram a água, e rios cercados de mata ou de construções reúnem mais de uma classe na mesma imagem.

## Dados

- Base pública [EuroSAT](https://github.com/phelber/EuroSAT) (versão RGB, 27.000 imagens em 10 classes).
- Foram usadas 4 classes, com 200 imagens cada (800 no total), de 64×64 pixels, sorteadas com semente 42.
- Pixels normalizados dividindo por 255.
- Divisão estratificada: 560 imagens para treino, 120 para validação e 120 para teste (70/15/15).

## Arquitetura do modelo final (Exp 4)

```
Entrada 64×64×3
→ [Conv2D 32 → BatchNorm → ReLU → MaxPool → Dropout 0,1]
→ [Conv2D 64 → BatchNorm → ReLU → MaxPool → Dropout 0,1]
→ [Conv2D 128 → BatchNorm → ReLU → MaxPool → Dropout 0,1]
→ Flatten (8.192) → Dense 128 (ReLU) → Dropout 0,4 → Dense 4 (Softmax)
```

- Augmentation durante o treino: flips horizontais e verticais e rotação de até 10% (camadas `RandomFlip` e `RandomRotation`).
- Perda: sparse categorical crossentropy. Otimizador: Adam (taxa 5e-4). Batch de 32.
- EarlyStopping na loss de validação, com restauração dos melhores pesos.

## Estrutura do repositório

| Arquivo | Descrição |
|---|---|
| `streamlit_app.py` | Aplicação web em Streamlit |
| `melhor_cnn_eurosat.keras` | Modelo treinado (Exp 4) |
| `requirements.txt` | Dependências da aplicação |
| `Global_Solution_CNN_EuroSAT_v2.ipynb` | Notebook com preparação dos dados, experimentos, avaliação e aplicação em Gradio |

## Como executar a aplicação localmente

Requer Python de 3.10 a 3.13, versões para as quais o TensorFlow 2.21 tem pacotes.

```bash
git clone https://github.com/felipe-chinelli/classificador-eurosat.git
cd classificador-eurosat
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Abra o endereço mostrado no terminal, envie uma imagem de satélite (JPG ou PNG) e veja a categoria prevista e a probabilidade de cada uma das 4 classes. O app redimensiona a imagem para 64×64 e divide os pixels por 255, o mesmo pré-processamento do treino.

## Como reproduzir os experimentos

1. Abra o notebook no Google Colab e ative a GPU (Ambiente de execução > Alterar tipo de ambiente de execução > T4 GPU).
2. Execute as células em ordem. O notebook baixa a base EuroSAT, treina as 4 arquiteturas, compara os resultados e avalia o melhor modelo no teste.
3. A última parte do notebook sobe a aplicação com Gradio e gera um link temporário. Para iniciá-la novamente em outra sessão, carregue o modelo salvo e execute a célula final.

Os resultados podem variar um pouco entre execuções, mesmo com semente fixa, principalmente em GPU.

## Limitações

- Apenas 800 imagens, resolução de 64×64 e 4 das 10 classes do EuroSAT.
- O conjunto de teste tem 120 imagens, então cada imagem vale cerca de 0,8 ponto percentual.
- A validação oscila bastante nos experimentos com BatchNorm.
- O modelo foi treinado só com imagens do EuroSAT. Imagens de outras regiões, sensores ou resoluções podem ter desempenho diferente.

## Uso de IA generativa

O projeto contou com apoio do Claude (Anthropic) na estrutura do notebook, na função de construção das CNNs, nas hipóteses e análises dos experimentos e no código das aplicações. A equipe executou os experimentos, refez os experimentos 3 e 4 após o BatchNorm não convergir na primeira execução, comparou os resultados e publicou e testou a aplicação.

## Referência

Helber, P., Bischke, B., Dengel, A., Borth, D. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019.
