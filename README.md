# Fresta

Caderno epistêmico. Você desenha pontos — ou gera uma curva — e um processo *t* de Student heterocedástico devolve, na hora, a posterior da função.

A faixa roxa é o que o modelo não sabe sobre a função: incerteza **epistêmica**, que mais dados apagam. A faixa tracejada é um *y* novo, com o ruído junto. Embaixo, σ_e e σ_a se separam. Dá para abrir um buraco com a borracha e ver a faixa roxa abrir exatamente ali.

![A Fresta com um buraco nos dados. A faixa roxa abre no vazio, e o ruído cresce para a direita.](public/caderno.png)

Isto não é o [EpICL](https://arxiv.org/abs/2612.04473). É o objeto clássico que a cabeça do EpICL emite em um passe para uma tabela inteira — aqui em uma dimensão, ajustado na hora, para a separação ficar visível. Os pesos e o benchmark BeyondArena são do paper de Braun, Jordan, Bach e Holzmüller (2026). O sketchpad deles, com o modelo treinado, está em [huggingface.co/spaces/PotoSacho/epistemic-sketchpad](https://huggingface.co/spaces/PotoSacho/epistemic-sketchpad).

## Como usar

- **O buraco** já abre com um vazio no meio e ruído que cresce com *x*. Arraste na horizontal para apagar outra faixa.
- **Lápis** desenha a média; o pincel espalha ruído em volta.
- **Fora** deixa os dados em [−1, 1] e a vista bem mais larga, para ver a extrapolação.
- **Cheio** mostra a faixa roxa colapsar e o ruído permanecer.
- Os três cartões embaixo leem a posterior: onde rotular o próximo ponto, o intervalo de uma média de consultas vizinhas (junto versus independente) e o risco de Bayes, a variância que mais dados não tiram.

## Rodar

```bash
npm install
npm test
npm run dev
```

O servidor de desenvolvimento sobe em [http://127.0.0.1:3847](http://127.0.0.1:3847). O ajuste roda no navegador. Não há chave, nem servidor de modelo.

## Texto para o LinkedIn

Vi o EpICL esta semana e fui fazer a conta na mão.

O paper do Sacha Braun, com Michael Jordan, Francis Bach e David Holzmüller, aponta um furo nos modelos tabulares de fundação. TabPFN, TabICL e Kumo devolvem a média da posterior. Não devolvem a posterior. Sem ela, o modelo não separa o que mais dados apagariam do ruído do próprio y — e trata cada linha como se não dependesse das outras.

O EpICL devolve essa posterior: um processo t de Student condicionado nos dados, com o corte entre incerteza epistêmica e aleatória.

Eu não retreinei o modelo deles. Os pesos e o resultado no BeyondArena são deles. Escrevi a Fresta, um caderno em uma dimensão, para ver o corte acontecer. Você desenha ou gera uma curva, abre um buraco com a borracha, e a faixa da função abre no vazio. Onde já há pontos, ela fecha e sobra o ruído.

Três leituras que o paper leva a sério, e que dá para ver no caderno:

- o próximo ponto que vale rotular é onde a função ainda se mexe, não onde o y treme;
- a média de leituras vizinhas tem um intervalo mais largo do que a conta de erros independentes, porque a função erra junto;
- o risco de Bayes aparece como a variância que não sai, mesmo com a curva já certa.

Paper: https://arxiv.org/abs/2612.04473
O sketchpad deles, com o KumoS-Epi: https://huggingface.co/spaces/PotoSacho/epistemic-sketchpad

#MachineLearning #Incerteza #BayesianInference #TabularData
