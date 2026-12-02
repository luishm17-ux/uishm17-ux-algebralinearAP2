# Fonte dos dados

Os dados são do **Instituto Nacional de Meteorologia (INMET)**, Banco de Dados Meteorológicos (BDMEP),
para as duas estações de Mossoró/RN:

| Estação | Código | Tipo | Período no arquivo | Arquivo |
|---|---|---|---|---|
| Mossoró | 82591 (OMM) | Convencional | 1970 a 2008 | `brutos/mossoro_82591_convencional_diario.csv` |
| Mossoró | A318 | Automática | 2007 a 2023 | `brutos/mossoro_A318_automatica_diario.csv` |

Colunas mantidas (dados diários):

- `data`: dia da medição;
- `temp_media`: temperatura média do dia, em °C (na convencional, média compensada; na automática, média das leituras horárias);
- `temp_max` e `temp_min`: temperaturas máxima e mínima do dia, em °C;
- `chuva_mm`: precipitação total do dia, em mm.

## Como os arquivos foram obtidos

Os arquivos diários foram extraídos do repositório público
[SousaLM/INMETdata](https://github.com/SousaLM/INMETdata) (arquivos `conventional/dados_82591.csv` e
`automatic/dados_A318.csv`, versão de 04/12/2023), que reúne dados do BDMEP/INMET. Dele foram mantidas
só as colunas acima, sem nenhuma outra alteração nos valores.

A identificação das estações foi conferida nos metadados do INMET: 82591 = Mossoró/RN (lat. −5,20;
long. −37,30; 38 m) e A318 = Mossoró/RN (lat. −4,90; long. −37,37; início em 22/05/2007).

Para conferir ou atualizar os dados direto na fonte oficial: <https://bdmep.inmet.gov.br/>.

## Arquivo processado

`processados/mossoro_serie_anual.csv` é gerado por `python codigo/main.py`. Nele, cada linha é um ano
com pelo menos 300 dias medidos de temperatura e de chuva (padrão, ajustável com `--min-dias`).
