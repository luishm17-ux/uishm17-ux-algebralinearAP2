# Mossoró está esquentando? Regressão linear por mínimos quadrados com dados do INMET

Projeto da disciplina **Álgebra Linear e Geometria Analítica** (AV2).

**Integrantes:**

| Nome | Matrícula |
|---|---|
| Luís Henrique | 2026203595 |
| Arthur Cauê | 2026203618 |
| Pedro Ramon | 2026203536 |

## O problema e o resultado principal

A pergunta é se a temperatura média anual de Mossoró/RN subiu entre 1970 e 2018 e, se subiu, em que
ritmo. Usamos 39 anos de dados diários de duas estações do INMET em Mossoró: a convencional 82591, que
mediu até 2008, e a automática A318, que mediu a partir de 2007. Montamos o problema como um sistema
sobredeterminado **Xb ≈ y** e o resolvemos por mínimos quadrados, pelas equações normais
**XᵀX b = Xᵀy**. As funções de transposta, produto de matrizes, eliminação de Gauss e inversa foram
escritas por nós.

Comparamos três escolhas de colunas para X. A reta só com o tempo (M1) quase não encontra tendência:
+0,04 °C/década, com R² = 0,01. Isso acontece porque a estação automática marca cerca de 1 °C a menos
que a convencional. Quando o modelo inclui a chuva anual e uma coluna para a troca de estação (M3),
o resultado é um **aquecimento de +0,21 °C por década** (IC 95%: 0,11 a 0,30), com **R² = 0,75**.
Nesse modelo, cada 100 mm a mais de chuva no ano deixa a média 0,12 °C mais baixa. O coeficiente da
troca de estação ficou em −1,07 °C, praticamente igual à diferença medida diretamente nos 434 dias em
que as duas estações funcionaram juntas (−1,05 °C).

## Como executar

Requisitos: **Python 3.10 ou superior** (testado com Python 3.13) e as bibliotecas de
`requirements.txt`: numpy, pandas, matplotlib, scipy, streamlit e pytest.

```bash
# 1. instalar as bibliotecas (uma vez)
pip install -r requirements.txt

# 2. rodar o projeto do início ao fim (gera tudo em resultados/)
python codigo/main.py

# 3. abrir a interface no navegador
streamlit run app.py

# 4. (opcional) rodar os testes que comparam nossa álgebra com o NumPy
python -m pytest testes
```

Execute todos os comandos **a partir da pasta raiz do repositório**. Para usar um critério de
completude mais rígido, rode `python codigo/main.py --min-dias 330`.

## Estrutura

```
algebra-linear-regressao-rn/
├── app.py             # interface Streamlit (fica na raiz para facilitar o deploy)
├── README.md
├── requirements.txt
├── codigo/
│   ├── algebra.py     # transposta, produto, eliminação de Gauss (com registro dos passos), inversa
│   ├── dados.py       # leitura dos dados do INMET e montagem da série anual
│   ├── modelo.py      # mínimos quadrados, R², erros padrão, intervalos, conferência com NumPy
│   ├── graficos.py    # gráficos com a paleta do RN
│   └── main.py        # executa tudo e salva os resultados
├── dados/
│   ├── FONTE.md       # origem e descrição dos dados
│   ├── brutos/        # dados diários das estações 82591 e A318
│   └── processados/   # série anual gerada pelo main.py
├── resultados/
│   ├── figuras/                    # fig1 a fig4 (usadas no artigo)
│   ├── tabelas/                    # coeficientes e métricas de cada modelo
│   ├── passo_a_passo_exemplo.txt   # exemplo de 5 anos resolvido passo a passo
│   ├── equacoes_normais_M3.txt     # XᵀX, Xᵀy e eliminação do modelo M3
│   └── resumo.json
├── testes/
│   └── test_algebra.py
└── .streamlit/config.toml           # tema visual da interface
```

## Interface

A interface (`streamlit run app.py`) tem seis abas:

- **Resumo:** principais números e gráficos;
- **Modelos:** comparação entre M1, M2 e M3;
- **Matrizes:** X, XᵀX, Xᵀy e cada operação da eliminação de Gauss;
- **Passo a passo:** o exemplo de 5 anos, com valores editáveis;
- **Simulador:** previsão para um ano e uma chuva escolhidos;
- **Dados:** a série anual, com download.

Na barra lateral dá para mudar o período analisado e o mínimo de dias exigidos por ano.

### Publicar no Streamlit Community Cloud

Em <https://share.streamlit.io>, clique em "Create app" e preencha:

- **Repository:** `seu-usuario/algebra-linear-regressao-rn`
- **Branch:** `main`
- **Main file path:** `app.py`

O `requirements.txt` e a pasta `.streamlit/` (tema com as cores do RN) já estão na raiz, onde o
Streamlit procura esses arquivos.

## Fonte dos dados

INMET, Banco de Dados Meteorológicos (BDMEP), estações 82591 e A318 de Mossoró/RN. Detalhes em
[`dados/FONTE.md`](dados/FONTE.md).
