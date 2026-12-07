# Fresta

Caderno epistêmico. Você desenha pontos — ou gera uma curva — e um processo *t* de Student heterocedástico devolve, na hora, a posterior da função.

O caderno está no ar em [fresta.apps.grok.bot](https://fresta.apps.grok.bot).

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

Construí a Fresta, um caderno epistêmico.

Você desenha pontos ou gera uma curva. Um processo t de Student devolve, na hora, a posterior da função. A faixa roxa é o que mais dados apagariam. A faixa tracejada é um y novo, com o ruído. Abre um buraco com a borracha e a faixa da função abre ali.

No desenho dá para ver onde rotular o próximo ponto, o intervalo de uma média de leituras vizinhas e a variância que fica mesmo com a curva já certa.

A Fresta parte do EpICL, de Sacha Braun, Michael Jordan, Francis Bach e David Holzmüller.

App: https://fresta.apps.grok.bot
Código: https://github.com/gupadovezi/fresta
Paper: https://arxiv.org/abs/2612.04473

#MachineLearning #Incerteza #BayesianInference #TabularData
