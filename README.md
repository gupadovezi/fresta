# Fresta

Caderno epistêmico. Você desenha pontos — ou gera uma curva — e um processo *t* de Student heterocedástico devolve, na hora, a posterior da função.

A faixa roxa é o que o modelo não sabe sobre a função: incerteza **epistêmica**, que mais dados apagam. A faixa tracejada é um *y* novo, com o ruído junto. Embaixo, σ_e e σ_a se separam. Dá para abrir um buraco com a borracha e ver a faixa roxa abrir exatamente ali.

![A Fresta com um buraco nos dados. A faixa roxa abre no vazio, e o ruído cresce para a direita.](public/caderno.png)

Inspirado no sketchpad do [EpICL](https://arxiv.org/abs/2612.04473), de Braun, Jordan, Bach e Holzmüller (2026). O modelo treinado, os pesos e o BeyondArena são do paper. A Fresta é um caderno em uma dimensão, no mesmo espírito, para desenhar a separação na hora. O sketchpad deles está em [huggingface.co/spaces/PotoSacho/epistemic-sketchpad](https://huggingface.co/spaces/PotoSacho/epistemic-sketchpad).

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

Vi o sketchpad do EpICL e fiz um caderno no mesmo espírito.

O paper de Sacha Braun, com Michael Jordan, Francis Bach e David Holzmüller, apresenta um modelo tabular que devolve a posterior da função. A partir dela dá para separar a incerteza que mais dados apagariam do ruído do próprio y, e ver como previsões em linhas diferentes se movem juntas.

A Fresta é essa ideia em uma dimensão, para desenhar. Você gera uma curva ou rabisca pontos, abre um buraco com a borracha, e a faixa da função abre no vazio. Onde já há pontos, ela fecha e sobra o ruído. O modelo treinado, os pesos e o BeyondArena continuam sendo do paper.

Três leituras do trabalho deles, visíveis no caderno:

- o próximo ponto que vale rotular é onde a função ainda se mexe;
- a média de leituras vizinhas carrega a dependência entre os pontos;
- o risco de Bayes aparece como a variância que permanece com a curva já certa.

App: https://fresta.apps.grok.bot
Paper: https://arxiv.org/abs/2612.04473
O sketchpad deles: https://huggingface.co/spaces/PotoSacho/epistemic-sketchpad
Código e pesos: https://github.com/ElSacho/EpICL

#MachineLearning #Incerteza #BayesianInference #TabularData
