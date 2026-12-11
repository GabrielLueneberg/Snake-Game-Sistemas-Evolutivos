# Snake Evolutivo — Perceptron treinado por Algoritmo Genético

Um agente aprende sozinho a jogar o **jogo da cobrinha (Snake)**. Ninguém programa as regras de como jogar: o "cérebro" da cobra é uma pequena **rede neural (perceptron)**, e os pesos dessa rede são descobertos por um **Algoritmo Genético** inspirado na **teoria da evolução de Charles Darwin**. A cada geração, as cobras mais aptas se reproduzem, seus filhos herdam (com pequenas mutações) os genes dos pais e, aos poucos, a população aprende a buscar comida e a não morrer.

Na versão final, a cobra **zera o jogo**: preenche as 900 casas do tabuleiro 30 × 30 em **76% das partidas** que nunca viu durante o treino.

Projeto desenvolvido para a disciplina **SSC0713 (ICMC-USP)**, em C++ com a biblioteca gráfica [raylib](https://www.raylib.com/).

---

## Vídeo de apresentação

A apresentação do projeto (cerca de 10 minutos) explica a motivação, a implementação do algoritmo genético e da rede neural, a função de aptidão, os resultados e a comparação com e sem o sensor de buraco. Clique na imagem para assistir no YouTube:

<p align="center">
  <a href="https://youtu.be/Ex_y4Kz6sXA">
    <img src="https://img.youtube.com/vi/Ex_y4Kz6sXA/hqdefault.jpg" alt="Vídeo de apresentação do projeto Snake Evolutivo no YouTube" width="560">
  </a>
</p>

Link direto: [youtu.be/Ex_y4Kz6sXA](https://youtu.be/Ex_y4Kz6sXA)

## Demonstração

### Versão final: preenchimento completo do tabuleiro

<!--
  ALTERNATIVA COM VÍDEO (MP4):
  O GitHub não exibe um .mp4 salvo no repositório. Para usar vídeo, edite este
  README pelo site do GitHub, apague o bloco <img> do GIF abaixo e ARRASTE o
  arquivo .mp4 para o editor. O GitHub gera um link (user-attachments) que
  aparece como um player de vídeo.
-->

Melhor indivíduo da geração 890 (36 sensores, regras originais + todas as regras novas). Partida completa, acelerada: a cobra come as 897 comidas e ocupa o tabuleiro inteiro.

<p align="center">
  <img src="docs/jogo_final.gif" alt="Versão final da cobra preenchendo todo o tabuleiro" width="450">
</p>

### Comparação visual com e sem o sensor de buraco

À esquerda, a versão final: ela enche o tabuleiro **de fora para dentro, em camadas**, e o espaço livre fica sempre num bloco só. À direita, a versão sem o sensor de buraco: o corpo fica cheio de casas vazias isoladas, até que a cobra se prende. A explicação completa está em [Comparação com e sem o sensor de buraco](#comparação-com-e-sem-o-sensor-de-buraco).

<table align="center">
  <tr>
    <th>Versão final (com sensor de buraco)</th>
    <th>Sem sensor de buraco</th>
  </tr>
  <tr>
    <td><img src="docs/jogo_final.gif" alt="Versão final" width="400"></td>
    <td><img src="docs/jogo_sem_sensor_buraco.gif" alt="Versão sem sensor de buraco" width="400"></td>
  </tr>
  <tr>
    <td align="center">zera o jogo (897 comidas)</td>
    <td align="center">fica presa no próprio corpo (~550 comidas)</td>
  </tr>
</table>

### Evolução da população (versão final)

<p align="center">
  <img src="docs/grafico_final.png" alt="Gráfico de evolução do fitness da versão final" width="850">
</p>

---

## Sumário

1. [Fundamentação na teoria de Darwin](#fundamentação-na-teoria-de-darwin)
2. [Visão geral do algoritmo](#visão-geral-do-algoritmo)
3. [Rede neural](#rede-neural)
4. [Função de aptidão (fitness)](#função-de-aptidão-fitness)
5. [Seleção, cruzamento e mutação](#seleção-cruzamento-e-mutação)
6. [Interpretação do gráfico](#interpretação-do-gráfico)
7. [Resultados](#resultados)
8. [Comparação com e sem o sensor de buraco](#comparação-com-e-sem-o-sensor-de-buraco)
9. [Comportamento emergente: seguir o próprio rabo](#comportamento-emergente-seguir-o-próprio-rabo)
10. [Comparação com estratégias de jogadores humanos](#comparação-com-estratégias-de-jogadores-humanos)
11. [Parâmetros](#parâmetros)
12. [Compilação e execução](#compilação-e-execução)
13. [Estrutura do projeto](#estrutura-do-projeto)
14. [Referências](#referências)

---

## Fundamentação na teoria de Darwin

Em *A Origem das Espécies* (1859), Charles Darwin propôs que as espécies se transformam ao longo do tempo pelo mecanismo de **seleção natural**. A ideia pode ser resumida em alguns princípios:

1. **Superprodução e luta pela existência:** nascem mais indivíduos do que o ambiente consegue sustentar, então eles competem por recursos limitados.
2. **Variação:** os indivíduos de uma população não são idênticos; cada um tem características um pouco diferentes. Hoje sabemos que a variação vem de **mutações** aleatórias no material genético e da **recombinação** dos genes dos pais na reprodução sexuada.
3. **Hereditariedade:** as características são transmitidas dos pais para os filhos.
4. **Seleção natural:** os indivíduos com características mais vantajosas naquele ambiente têm mais chance de sobreviver e deixar descendentes. Assim, essas características ficam mais comuns geração após geração.
5. **Tempo:** pequenas mudanças acumuladas ao longo de muitas gerações produzem grandes adaptações.

Um ponto importante é que **a variação é cega**: uma mutação não acontece "porque o organismo precisa dela". As mutações são aleatórias, e é a seleção que filtra as úteis. Isso diferencia a teoria de Darwin da teoria de **Lamarck**, para quem as características **adquiridas durante a vida** (como um músculo que cresce com o uso) seriam passadas aos filhos.

### Correspondência entre os princípios e o código

| Princípio de Darwin | No algoritmo |
|---|---|
| **População** | 500 cobras por geração, cada uma com seu próprio "cérebro". |
| **Genes (genótipo)** | Os pesos da rede neural e a taxa de mutação (σ) de cada indivíduo. |
| **Características (fenótipo)** | O comportamento da cobra no jogo, que resulta dos pesos. |
| **Ambiente** | O tabuleiro, com comida em posições aleatórias; muda a cada geração. |
| **Luta pela existência** | A população tem tamanho fixo: só 500 vagas na próxima geração. |
| **Variação** | Mutação gaussiana aleatória e cruzamento (crossover) entre dois pais. |
| **Hereditariedade** | Os filhos são formados a partir dos genes dos pais. |
| **Seleção natural** | Seleção por torneio: quem tem maior *fitness* tem mais chance de se reproduzir. |
| **Tempo** | Centenas de gerações (a versão final zerou o jogo pela primeira vez na geração 158 e foi treinada até a 890). |

### Restrições adotadas para manter a coerência com a teoria

- **Não há aprendizado durante a vida.** A rede neural não é treinada por gradiente (*backpropagation*) enquanto joga. O que uma cobra "viveu" na partida **não** passa para os filhos, só os genes passam. Ou seja, não há herança lamarckista.
- **A mutação é cega.** O valor sorteado na mutação não depende do fitness nem "sabe" em que direção o indivíduo deveria melhorar.
- **Só a seleção decide** quem se reproduz, com base no desempenho no ambiente.

---

## Visão geral do algoritmo

```mermaid
flowchart TD
    A([Início]) --> B[Cria 500 indivíduos<br/>com pesos aleatórios]
    B --> C[Sorteia 3 fases novas<br/>para esta geração]
    C --> D[Cada indivíduo joga as 3 fases<br/>e recebe um fitness]
    D --> E[Ordena a população<br/>pelo fitness]
    E --> F[Registra estatísticas<br/>no evolucao.csv e no gráfico]
    F --> G{Chegou na<br/>última geração?}
    G -- Sim --> H([Fim: exibe o melhor indivíduo])
    G -- Não --> I[Elitismo: os 2 melhores<br/>passam intactos]
    I --> J[Seleção por torneio<br/>escolhe 2 pais]
    J --> K[Crossover uniforme<br/>gera um filho]
    K --> L[Mutação auto-adaptativa<br/>altera σ e os pesos]
    L --> M{Nova população<br/>completa?}
    M -- Não --> J
    M -- Sim --> C
```

Durante o treino, o programa abre **duas janelas**:

- **Janela do jogo:** mostra o melhor indivíduo da geração mais recente jogando. Quando a partida termina, ela informa o motivo (parede, próprio corpo, fome ou limite de passos) e passa para o melhor da próxima geração.
- **Janela do gráfico:** mostra em tempo real a evolução do fitness, da diversidade genética e da taxa de mutação.

---

---

## Rede neural

### Resumo

| Item | Versão final |
|---|---|
| Tipo | Perceptron de **uma camada** (sem camada oculta), totalmente conectado |
| Entradas | **36** sensores, todos no referencial da cobra |
| Saídas | **3** neurônios: seguir reto, virar à esquerda, virar à direita |
| Ativação das saídas | Linear (soma ponderada + *bias*) |
| Decisão | *Winner-takes-all*: executa a ação cuja saída for maior (`argmax`) |
| Parâmetros | 3 × (36 + 1) = **111 pesos** (genes), mais o σ de mutação |
| Treino | Só por evolução (algoritmo genético). Não há *backpropagation* |

A cada passo do jogo, a rede faz exatamente esta conta:

```
para cada ação o ∈ {reto, esquerda, direita}:
    yₒ = bₒ + Σᵢ wₒ,ᵢ · xᵢ          (i = 0 … 35)

ação escolhida = a de maior yₒ
```

onde `xᵢ` são os 36 sensores, `wₒ,ᵢ` é o peso que liga o sensor `i` à ação `o` e `bₒ` é o *bias* da ação. Como só importa **qual** saída é a maior, não faz diferença aplicar uma função de ativação monotônica (sigmoide, tanh) nas saídas: o resultado do `argmax` seria o mesmo. Por isso as saídas são lineares.

A figura abaixo resume o funcionamento da rede a cada passo do jogo. À esquerda, o que a cobra enxerga: os raios de visão em 8 direções saem da cabeça, e os 36 sensores são agrupados pelo que medem (em verde-escuro, os dois sensores que simulam o próximo passo com busca em largura). No centro, cada uma das 3 saídas soma todas as entradas ponderadas pelos seus pesos, mais o *bias*. À direita, a maior soma decide a ação, sempre relativa à cabeça da cobra.

<p align="center">
  <img src="docs/diagrama_rede_neural.png" alt="Diagrama da rede neural: sensores da cobra, soma ponderada nas 3 saídas e decisão por argmax" width="900">
</p>

O mesmo fluxo, em forma de esquema:

```mermaid
flowchart LR
    subgraph E["36 entradas (sensores)"]
        direction TB
        V["Visão em 8 direções<br/>24 entradas"]
        L["Espaço livre<br/>3 entradas"]
        R["Posição do rabo<br/>2 entradas"]
        T["Tamanho<br/>1 entrada"]
        A["Rabo alcançável?<br/>3 entradas"]
        B["Buraco?<br/>3 entradas"]
    end
    subgraph S["3 saídas (soma ponderada + bias)"]
        direction TB
        S0["y reto"]
        S1["y esquerda"]
        S2["y direita"]
    end
    E -- "111 pesos (genes)" --> S
    S --> M{"maior<br/>vence"}
    M --> AC["ação da cobra"]
```

### Saídas relativas à direção da cobra

A cobra nunca pode voltar para trás (ela bateria no próprio pescoço), então só existem 3 movimentos possíveis: **reto, esquerda e direita**, sempre em relação à direção atual da cabeça. Os sensores seguem a mesma lógica: "frente" é para onde a cobra está indo, e não o norte do tabuleiro.

Isso faz a rede aprender **uma vez só** cada situação. Uma parede à frente é a mesma entrada se a cobra estiver indo para cima ou para a esquerda, e o mesmo peso responde às duas. Com direções absolutas (norte, sul, leste, oeste), a rede teria de aprender a mesma regra quatro vezes, uma para cada orientação.

### Codificação do genoma na rede

O genoma é uma lista de 111 números, lida em ordem pelo `ChooseDirection()`:

```
[ b_reto, w_reto,0 … w_reto,35,   b_esq, w_esq,0 … w_esq,35,   b_dir, w_dir,0 … w_dir,35 ]
   └──────────── 37 genes ─────┘  └──────────── 37 genes ────┘  └──────────── 37 genes ────┘
```

Além dos pesos, cada indivíduo carrega o seu **σ** (intensidade de mutação), que também é herdado e evolui (ver [Mutação gaussiana auto-adaptativa](#mutação-gaussiana-auto-adaptativa)). O σ não entra na conta da rede; ele só controla como os filhos desse indivíduo vão variar.

### Descrição das 36 entradas

Todas as entradas são calculadas em `Game::Sense()`. Na tabela, `L` é o tamanho da cobra e "à frente / à esquerda / à direita" é sempre a casa vizinha da cabeça naquela direção.

| Índices | Sensor | Como é calculado | Faixa |
|---|---|---|---|
| 0, 3, 6, … 21 | **Parede** em 8 direções (frente, frente-direita, direita, trás-direita, trás, trás-esquerda, esquerda, frente-esquerda) | Um "raio" sai da cabeça e anda casa por casa até sair do tabuleiro; a entrada é `1 / distância`. Parede colada na cabeça = 1; longe ≈ 0,03 | 0,03 a 1 |
| 1, 4, 7, … 22 | **Corpo** nas mesmas 8 direções | `1 / distância` até a primeira casa do corpo nesse raio (o rabo não conta, porque ele sai do lugar no próximo passo); 0 se o raio não encontra o corpo | 0 a 1 |
| 2, 5, 8, … 23 | **Comida** nas mesmas 8 direções | 1 se a comida está nesse raio, 0 se não | 0 ou 1 |
| 24, 25, 26 | **Espaço livre** se for reto / esquerda / direita | *Flood fill* (busca em largura) a partir da casa vizinha, contando as casas livres alcançáveis, até um limite `cap = min(900, 2L + 20)`; a entrada é `contagem / cap`. Perto de 0 = beco sem saída | 0 a 1 |
| 27, 28 | **Posição do rabo** | Vetor cabeça → rabo projetado nos eixos da cobra (frente/trás e direita/esquerda), dividido pela distância de Manhattan | −1 a 1 |
| 29 | **Tamanho** | `L / 100` | 0,03 a 9 |
| 30, 31, 32 | **Rabo alcançável?** depois de ir reto / esquerda / direita | Simula o passo (o rabo antigo libera a casa; se a cobra comer, o rabo não anda) e faz uma busca em largura da nova cabeça até o novo rabo. 1 = existe caminho; 0 = não existe | 0 ou 1 |
| 33, 34, 35 | **Buraco?** depois de ir reto / esquerda / direita | Simula o passo e verifica se a nova cabeça **separou** o espaço livre ao redor em mais de um pedaço. Cada pedaço com menos de 20 casas e sem o rabo dentro conta como buraco. A entrada é `min(casas presas, 10) / 10` | 0 a 1 |

As entradas 0 a 29 existem desde a primeira versão do projeto (`SENSORES_AVANCADOS = 1`). As de 30 a 32 foram acrescentadas com `SENSORES_AVANCADOS = 2` e as de 33 a 35 com `SENSORES_AVANCADOS = 3`. Com `SENSORES_AVANCADOS = 0`, a rede usa só 8 entradas simples (perigo imediato e distância ao obstáculo em 3 direções, mais a direção da comida), útil para comparação.

### Papel dos sensores na solução do problema

Um perceptron de uma camada só consegue fazer **somas ponderadas** das entradas. Ele não planeja caminhos, não tem memória e não "imagina" jogadas futuras. Tudo o que exige raciocínio espacial é feito **pelos sensores**, com buscas em largura no tabuleiro:

- o sensor de **espaço livre** pergunta "se eu for por aqui, cabe o meu corpo?";
- o sensor de **rabo alcançável** pergunta "se eu for por aqui, ainda tenho saída?". Enquanto a cabeça consegue chegar até o rabo, a cobra não está presa, porque o rabo vai abrindo espaço conforme ela anda;
- o sensor de **buraco** pergunta "se eu for por aqui, deixo para trás um bolsão de casas que vai ficar isolado?".

A rede só precisa aprender **quanto confiar** em cada pergunta. Isso explica por que o perceptron simples superou a versão com camada oculta (ver [Discussão dos experimentos](#discussão-dos-experimentos)): a parte não linear do problema já está resolvida dentro dos sensores.

O custo é tempo de processamento: a cada passo são feitas até 9 buscas em largura (3 movimentos × 3 sensores de busca). É por isso que a avaliação da população roda em paralelo.

### Pesos aprendidos pela rede final

Como a decisão é o `argmax`, o que importa é a **diferença** entre os pesos de uma mesma entrada nas três saídas. Alguns pesos do melhor indivíduo da geração 890:

| Entrada | Peso → reto | Peso → esquerda | Peso → direita | Leitura |
|---|---:|---:|---:|---|
| *bias* | +2,6 | −1,3 | +4,7 | Sem nenhum estímulo, a cobra prefere virar à **direita** ou seguir reto. Ela tem um "lado preferido" |
| Rabo alcançável indo **reto** | **+20,4** | −11,0 | −14,0 | Se ir reto mantém o caminho até o rabo, a rede empurra fortemente para reto |
| Rabo alcançável indo à **esquerda** | −6,8 | **+12,1** | −9,3 | Mesmo padrão para a esquerda |
| Rabo alcançável indo à **direita** | −3,2 | −17,3 | **+15,7** | Mesmo padrão para a direita |
| Espaço livre à **esquerda** | +4,7 | **+9,4** | −0,8 | Prefere virar para o lado com mais espaço |
| Corpo colado à **frente** | **−15,1** | +7,7 | +1,6 | Corpo logo à frente: não siga reto |
| Parede colada à **frente** | **−8,7** | −4,2 | +5,5 | Parede logo à frente: vire, de preferência à direita |
| Buraco indo **reto** | −3,9 | −10,2 | +7,1 | Um buraco à frente aumenta a vontade de virar à direita |
| Buraco indo à **direita** | +6,7 | +3,6 | −3,1 | Um buraco à direita afasta a cobra da direita |

Os maiores pesos da rede inteira são os do **sensor de rabo alcançável**, em forma de "diagonal": cada ação recebe um grande prêmio quando ela própria mantém o rabo alcançável e uma grande punição quando é outra ação que mantém. Na prática, a rede aprendeu a regra *"só vá aonde você ainda consegue chegar no seu rabo"*.

### Teste de ablação dos sensores

Para medir a importância de cada grupo de sensores, zeramos os pesos desse grupo no melhor indivíduo (sem treinar de novo) e deixamos a rede jogar as mesmas 200 fases do modo `--diagnostico`:

| Rede | Comidas (média) | Zerou o jogo | Casas presas criadas por comida |
|---|---:|---:|---:|
| Rede final, completa | 808 | 151 / 200 | 1,2 |
| Sem os 3 pesos do **sensor de buraco** | 794 | 151 / 200 | 1,9 |
| Sem os 3 pesos do **sensor de rabo alcançável** | 0 | 0 / 200 | 0 |

- Sem o **sensor de rabo**, a cobra não come nada: ela fica girando num quadradinho 2 × 2, literalmente correndo atrás do próprio rabo, até morrer de fome. A preferência embutida no *bias* (virar à direita) só é "freada" por esse sensor.
- Sem o **sensor de buraco**, a cobra vence as mesmas 151 fases, mas cria **cerca de 50% mais casas presas**. Ou seja, depois de treinada, a rede usa o sensor de buraco como um **ajuste fino**; a estratégia principal (encher o tabuleiro em camadas) já está gravada nos outros pesos. A seção [Comparação com e sem o sensor de buraco](#comparação-com-e-sem-o-sensor-de-buraco) discute o que isso significa.

---

## Função de aptidão (fitness)

O **fitness** é a "nota" de cada indivíduo e faz o papel do ambiente na seleção natural. A cobra não conhece essa nota; ela só é calculada depois que a cobra joga. As regras se dividem em **originais**, usadas desde o início do projeto, e **novas**, acrescentadas em duas etapas conforme os experimentos mostravam onde a cobra falhava. A versão final usa todas.

| Regra | Valor | Origem | Introduzida no experimento | `REGRAS_NOVAS` |
|---|---|---|---|---|
| Comeu uma comida | +100 | Original | 1 | `0`, `1`, `2` |
| Passo **em direção** / **para longe** da comida | +1 / −1,5 (× fator*) | Original | 1 | `0`, `1`, `2` |
| Morreu (parede, corpo ou fome) | −20 | Original | 1 | `0`, `1`, `2` |
| Limite de fome (passos sem comer) | 300 | Original | 1 | `0` |
| Limite de fome **proporcional ao tamanho** | 300 + 2 × tamanho | **Nova** (fim de jogo) | 3 | `1`, `2` |
| Prêmio de aproximação **diminui** até sumir aos 150 de tamanho | fator* de 1 a 0 | **Nova** (fim de jogo) | 3 | `1`, `2` |
| **Bônus** por completar o tabuleiro | +10 000 | **Nova** (fim de jogo) | 3 | `1`, `2` |
| **Custo por passo** | −0,1 | **Nova** (versão final) | 5 | `2` |
| **Penalidade por casa isolada** (buraco) | −5 por casa | **Nova** (versão final) | 5 | `2` |

A coluna `REGRAS_NOVAS` indica com qual valor da constante no `main.cpp` cada regra está ativa: `0` = só as originais; `1` = originais + regras de fim de jogo; `2` = originais + todas as regras novas (versão final).

\* O fator começa em 1 e cai até 0 quando a cobra chega a 150 casas de tamanho. No começo, ir em direção à comida é um bom conselho; no fim do jogo, o caminho seguro quase sempre se afasta dela, e a cobra não deve ser punida por isso.

Por que cada regra existe:

- **+1 / −1,5 por se aproximar / afastar:** dá uma "pista" nas primeiras gerações, quando ninguém consegue comer. O −1,5 vale mais que o +1 para não compensar andar em círculos.
- **Fome proporcional ao tamanho:** uma cobra grande precisa de caminhos longos e seguros; com um limite fixo de 300 passos, ela morria de fome por jogar com cuidado.
- **Bônus por zerar:** dá à seleção um motivo para chegar ao fim, e não só para sobreviver.
- **Custo por passo (−0,1):** uma pressão leve contra passear sem rumo. Morrer continua muito pior, porque custa todas as comidas que a cobra ainda comeria.
- **Penalidade por buraco (−5 por casa):** pune o erro **na hora em que ele acontece**, e não centenas de passos depois, quando a cobra finalmente fica presa. Ela combina com o sensor de buraco: o sensor dá a *informação*, e a regra dá o *motivo* para usá-la.

Na versão final, uma partida vencida vale cerca de 897 × 100 + 10 000 ≈ 99 700 pontos, menos ≈ 21 000 do custo de tempo (≈ 210 000 passos) e ≈ 5 000 das casas presas. Por isso o fitness do melhor estaciona perto de **75 000**, mesmo zerando as 3 partidas.

Cada indivíduo joga **3 partidas** em fases diferentes, e seu fitness é a **média** delas. As 3 fases são sorteadas de novo **a cada geração** (o ambiente muda), então sobrevive quem joga bem em qualquer situação, e não quem decorou um caminho. A partida também termina ao atingir **500 000 passos** (limite alto, só para garantir que ela acaba).

O máximo teórico é de **897 comidas** (o tabuleiro tem 30 × 30 = 900 casas e a cobra começa com 3).

Mudar o fitness é mudar o critério de seleção, ou seja, o ambiente. A penalidade por buraco, em particular, é uma escolha do projetista sobre o que é "jogar bem": em vez de deixar só o resultado final (morrer ou zerar) decidir, ela aponta um comportamento considerado ruim. **Os valores de fitness de regras diferentes não são comparáveis entre si**; para comparar experimentos, use o número de comidas.

---

## Seleção, cruzamento e mutação

### Elitismo
Os **2 melhores** indivíduos passam para a próxima geração sem alterações, como um organismo que sobrevive a mais de uma estação reprodutiva. Isso garante que a melhor solução encontrada nunca se perca. Eles também são reavaliados nas fases novas.

### Seleção por torneio
Para escolher cada pai, sorteiam-se **3 indivíduos** ao acaso e o de maior fitness vence. Assim os melhores se reproduzem mais, mas indivíduos medianos ainda têm alguma chance, o que preserva a diversidade.

### Crossover uniforme
Com **70%** de probabilidade, o filho é formado combinando os dois pais: **cada gene vem de um dos pais, com 50% de chance para cada um**. Nos outros 30% dos casos, o filho é uma cópia do primeiro pai (reprodução assexuada), que depois sofre mutação.

### Mutação gaussiana auto-adaptativa
Esta é a parte mais "avançada" do algoritmo, vinda das **Estratégias Evolutivas** (Rechenberg e Schwefel). Na mutação básica, a intensidade é uma constante fixa escolhida pelo programador. Aqui, **cada indivíduo carrega no próprio genoma a sua intensidade de mutação, σ (sigma)**, e ela também evolui:

```
σ'  = σ · exp(τ · N(0,1))        primeiro, a própria taxa de mutação sofre mutação
wᵢ' = wᵢ + σ' · N(0,1)            depois, cada peso é perturbado com essa intensidade
```

onde `N(0,1)` é um número aleatório com distribuição normal e `τ = 1/√(nº de genes)`.

Ninguém diz ao algoritmo qual deve ser o σ. Indivíduos com um σ que gera filhos bons deixam mais descendentes, e assim **o próprio σ é selecionado indiretamente**. No começo, mutações grandes ajudam a **explorar** soluções muito diferentes; perto de uma boa solução, mutações grandes mais estragam do que ajudam, e o σ tende a diminuir para um **ajuste fino**. Esse comportamento aparece no gráfico.

---

## Interpretação do gráfico

O gráfico tem dois painéis, com as **gerações** no eixo horizontal.

**Painel de cima: fitness**
- **Melhor indivíduo (azul):** fitness do campeão de cada geração. Ele mostra o quanto o algoritmo aprendeu.
- **Média da população (laranja):** fitness médio das 500 cobras. Se ela se aproxima da curva azul, a população inteira aprendeu, e não apenas um indivíduo.

**Painel de baixo: variabilidade**
- **Diversidade genética (verde):** desvio padrão médio dos genes na população. Se cai a quase zero, todos os indivíduos ficaram iguais e a evolução tende a travar (**convergência prematura**).
- **Sigma de mutação (roxo):** intensidade de mutação do melhor indivíduo, que mostra a mutação auto-adaptativa em ação.

Padrões típicos:
- **Subida rápida no início:** comportamentos simples e muito vantajosos (ir em direção à comida, evitar paredes) se espalham rapidamente.
- **Melhora lenta e platô:** a evolução passa a fazer ajustes finos até se aproximar do limite do que essa rede e esses sensores conseguem fazer.
- **Oscilações ("serrilhado"):** são esperadas, porque cada geração joga fases diferentes, umas mais fáceis que outras. O que importa é a **tendência** da curva.

Os dados de cada geração também são salvos em `evolucao.csv`:

| Coluna | Significado |
|---|---|
| `geracao` | Número da geração |
| `melhor_fitness` | Fitness do melhor indivíduo |
| `fitness_medio` | Fitness médio da população |
| `comidas_melhor` | Média de comidas do melhor indivíduo nas 3 partidas |
| `sigma_melhor` | Intensidade de mutação (σ) do melhor indivíduo |
| `diversidade` | Diversidade genética da população |

---

---

## Resultados

### Linha do tempo dos experimentos

Todos com população de 500, 3 partidas por indivíduo e tabuleiro 30 × 30.

| # | Experimento | Rede | Sensores | Regras | Gerações | Comidas do melhor (fim) |
|---|---|---|---|---|---|---|
| 1 | `perceptron` | perceptron | 30 | originais | 1–520 | ≈ 294 (platô) |
| 2 | `multicamada_16_ocultos` | 16 ocultos (547 genes) | 30 | originais | 1–150 | ≈ 95 |
| 3 | `perceptron_sensor_rabo_regras_novas` | perceptron | 33 (+ rabo) | originais + fim de jogo | 521–1000, partindo do #1 | ≈ 589 |
| 4 | `perceptron_sensor_rabo_buraco_regras_novas` | perceptron | 36 (+ buraco) | originais + fim de jogo | 1–115, do zero | ≈ 567 (interrompido) |
| 5 | **versão final** | perceptron | **36** | **originais + todas as novas** | 1–890, do zero | **897 (zera)** |

As "comidas do melhor" são a média das 3 partidas da geração; elas oscilam porque as fases mudam a cada geração.

**Por que a versão final foi treinada do zero.** Os experimentos 3 e 4 foram uma fase de exploração: interrompemos um treino, acrescentamos um sensor novo (que entra com peso zero) e continuamos a partir da população já treinada (`--continuar-de`), para testar rapidamente se a ideia funcionava. Depois de encontrar a combinação vencedora (36 sensores + todas as regras novas), treinamos a versão final **do zero**, com sensores e regras fixos desde a geração 1. Assim, tudo o que a cobra aprendeu vem só de variação, herança e seleção, sem intervenções no meio do caminho. Na geração 560 esse treino foi pausado e retomado com a mesma configuração, sem nenhuma mudança.

**A taxa de vitória continuou subindo com o treino.** No diagnóstico, a versão final venceu 26% de 50 fases novas na geração 154, 68% de 200 fases na geração 577 e **76% das mesmas 200 fases** na geração 890, quando o treino foi encerrado porque a população tinha convergido.

### Resumo

| Marco | Resultado |
|---|---|
| Perceptron com 30 sensores, regras originais | estacionou em ≈ 290 comidas (≈ 1/3 do tabuleiro) |
| + sensor de rabo e regras de fim de jogo | subiu para ≈ 590 comidas (≈ 2/3 do tabuleiro) e estacionou de novo |
| + sensor de buraco, custo por passo e penalidade por buraco (do zero) | **primeira vitória nas 3 partidas na geração 158**; da geração 200 em diante, o melhor zera as 3 partidas em 688 de 691 gerações |
| Gerações (de 890) em que o melhor zerou as 3 partidas | **698** |

### Diagnóstico em fases inéditas

O modo `--diagnostico` coloca a rede treinada para jogar fases novas, sempre as mesmas (para comparar redes de forma justa). Resultado em **200 fases**:

| | Versão final (36 sensores, todas as regras novas) | Sem sensor de buraco (33 sensores, sem penalidade por buraco) |
|---|---:|---:|
| Comidas: média | **808** | 513 |
| Comidas: mediana | **897** | 545 |
| Comidas: mínimo / máximo | 143 / 897 | 116 / 616 |
| **Zerou o jogo** | **151 (76%)** | 0 |
| Morreu batendo no corpo | 8 (4%) | 129 (65%) |
| Morreu batendo na parede | 4 (2%) | 44 (22%) |
| Morreu de fome | 37 (18,5%) | 27 (13,5%) |
| Passos por comida | 227 | 124 |
| Casas presas criadas por comida | **1,2** | 11,3 |
| Comida em que aparece o 1º buraco (mediana) | 131 | 29 |

### Fases do aprendizado (versão final)

1. **Aprender o básico (gerações 1–50).** Ir até a comida e não bater na parede. A média da população fica perto de zero nas primeiras ≈ 20 gerações, até que os genes dos poucos indivíduos bons se espalhem.
2. **Aprender a não se prender (gerações 50–160).** O fitness do melhor sobe de ≈ 12 000 para ≈ 63 000, e as comidas vão de ≈ 120 para 897. É aqui que surge o padrão de encher o tabuleiro em camadas.
3. **Consolidar (gerações 160–890).** O melhor já zera; o que melhora agora é a **média da população** (de ≈ 25 000 para ≈ 62 000, estável a partir da geração ~700), ou seja, a estratégia se espalha para a população inteira, e o melhor fica um pouco mais rápido (menos passos, menos casas presas). A queda da média na última geração é só variação das 3 fases sorteadas nela.

### Diversidade e mutação auto-adaptativa

- A **diversidade genética** sobe até ≈ 2,7 por volta da geração 50 e depois cai devagar, até ≈ 0,47 na geração 890. A subida inicial acontece porque a seleção ainda não "segura" muitos pesos (por exemplo, os de sensores raramente ativados), e a mutação os espalha livremente. Depois, a seleção passa a favorecer um mesmo tipo de solução.
- Ela **não vai a zero**: é o equilíbrio entre mutação, que cria variação o tempo todo, e seleção, que remove a que atrapalha. Não houve convergência prematura.
- O **σ** do melhor cai sozinho de 0,5 para ≈ 0,04, sem que ninguém o tenha programado para isso: a mutação auto-adaptativa passou de **exploração** (mutações grandes) para **ajuste fino** (mutações pequenas).

### Discussão dos experimentos

- **O limite de passos criava um teto artificial.** Com um limite de 3 000 passos por partida, o melhor estacionou em ≈ 86 comidas, e a cobra parecia "morrer sem bater em nada": na verdade, a partida acabava por tempo (≈ 35 passos por comida × 86 ≈ 3 000). Hoje o limite é de 500 000 passos, e a tela mostra o motivo do fim de cada partida.
- **Mais neurônios não significaram um resultado melhor.** Com 16 neurônios ocultos (547 genes), o melhor tinha ≈ 95 comidas na geração 128, contra ≈ 170 do perceptron simples na mesma geração (os dois com 30 sensores e as regras originais). A diferença aparece também na diversidade: no perceptron ela atinge o pico por volta da geração 50 e depois cai, enquanto na rede maior ela continua subindo.

<p align="center">
  <img src="docs/comparacao_perceptron_multicamada.png" alt="Comidas do melhor indivíduo e diversidade genética: perceptron x rede com 16 neurônios ocultos, gerações 1 a 150" width="900">
</p>

  Três fatores explicam:
  - o σ se adapta mais devagar com mais genes (τ = 1/√547 ≈ 0,04, contra 1/√93 ≈ 0,10), então as mutações continuam grandes e estragam os filhos de bons pais. A diversidade chegou a **subir** até 3,6;
  - o crossover peso a peso mistura neurônios ocultos que aprenderam funções diferentes nos dois pais (o problema das "convenções concorrentes");
  - os sensores de busca já entregam ao perceptron a informação mais difícil, então a camada oculta acrescenta pouco.
- **Sensores bem escolhidos valeram mais que uma rede maior.** Cada salto de desempenho (290 → 590 → 897 comidas) veio de um sensor novo combinado com uma regra de fitness nova, e não de mais neurônios ou mais gerações.

---

## Comparação com e sem o sensor de buraco

Esta é a comparação mais importante do projeto. As duas cobras abaixo têm o **mesmo tipo de rede** (perceptron de uma camada), o mesmo algoritmo genético e o mesmo tabuleiro. A diferença está nos sensores e nas regras:

| | Sem sensor de buraco | Versão final |
|---|---|---|
| Sensores | 33 (visão, espaço livre, rabo, tamanho, rabo alcançável) | 36 (os 33 + **buraco**) |
| Regras | originais + fim de jogo (fome proporcional, bônus por completar) | originais + todas as novas (fim de jogo + custo por passo + **penalidade por buraco**) |
| Treino | 1 000 gerações (exploração: sensor do rabo acrescentado a uma população já treinada, na geração 520) | 890 gerações, **do zero** |

<p align="center">
  <img src="docs/comparacao_buracos.png" alt="Tabuleiro das duas versões em três momentos da partida" width="900">
</p>

### Falhas da versão sem o sensor de buraco

A cobra sem o sensor joga de forma **gulosa**: ela vai até a comida pelo caminho mais curto que pareça seguro naquele instante. Cada curva fechada perto do próprio corpo pode deixar para trás uma casa (ou um pequeno grupo de casas) cercada por corpo e parede. No tabuleiro de baixo, essas casas aparecem como pontos pretos no meio do verde.

Enquanto a cobra é pequena, isso não importa: o corpo anda, o rabo passa e o buraco se abre de novo. Mas, a partir de ≈ 300 comidas, a cobra é tão grande que o espaço livre fica **fragmentado** em muitos pedaços pequenos. Ela entra num deles para pegar a comida e não consegue mais sair. No diagnóstico de 200 fases:

- ela cria **11,3 casas presas por comida**, contra **1,2** da versão final;
- o primeiro buraco aparece já na **comida 29** (mediana), contra a **comida 131** na versão final;
- **87%** das partidas terminam com a cobra batendo no próprio corpo ou na parede, em média com ≈ 510 comidas. Ela **nunca** zerou.

O sensor de rabo alcançável sozinho não resolve isso. Ele garante que *existe* uma saída agora, mas não avisa que a cobra está **desperdiçando espaço** que vai fazer falta mais tarde.

### Estratégia da versão final

A cobra final enche o tabuleiro **de fora para dentro, em camadas**: ela percorre as bordas, depois uma faixa mais para dentro, e assim por diante, com o corpo encostado no próprio corpo. O espaço livre fica sempre **num bloco retangular só**, no meio do tabuleiro (tabuleiro de cima). Quando a comida aparece dentro desse bloco, ela entra, come e continua o padrão sem cortar o espaço em dois.

O preço é a velocidade: ela gasta **227 passos por comida** (124 na versão sem sensor), e ≈ 333 passos por comida na segunda metade do jogo. Esse "passeio" longo é o que a deixa segura.

### Origem da melhora: sensor e penalidade

Duas coisas mudaram juntas entre as duas versões: o **sensor** de buraco (a informação) e a **penalidade** por buraco no fitness (o motivo para usar a informação). Os dados ajudam a separar o efeito de cada uma:

- **Desligando o sensor na rede já treinada** (pesos zerados, ver [Teste de ablação](#teste-de-ablação-dos-sensores)), a cobra continua zerando as mesmas 151 de 200 fases (76%), mas cria **cerca de 50% mais casas presas**. O sensor ainda é usado, mas a estratégia de camadas já está gravada nos outros pesos.
- **Com o sensor, mas sem a penalidade** (experimento #4, regras originais + fim de jogo), a população evoluiu **mais rápido** no começo: 567 comidas na geração 115, contra 525 da versão final na mesma geração. O sensor, portanto, acelera a descoberta de bons comportamentos.

A interpretação mais coerente com esses dados é que o sensor e a penalidade **trabalham juntos durante a evolução**: o sensor dá à rede um sinal direto de que um movimento é ruim, e a penalidade faz a seleção premiar quem presta atenção a esse sinal. Com o tempo, a população encontrou uma estratégia (encher em camadas) que quase não cria buracos, e o sensor passou a ser só um ajuste fino. Para separar de forma rigorosa os dois efeitos, seria preciso treinar do zero as duas variações que faltam (sensor sem penalidade até o fim, e penalidade sem sensor), de preferência com várias sementes (`GA_SEED`).

---

## Comportamento emergente: seguir o próprio rabo

Assistindo ao GIF da versão final, percebemos que a cobra **persegue o próprio rabo**: a cabeça anda colada ao corpo, ocupando as casas que o rabo acabou de deixar, e essa parece ser a forma mais eficiente que ela encontrou de vencer o jogo. Para confirmar essa observação com números, medimos isso no diagnóstico, contando os passos em que a cabeça entra numa casa que o rabo liberou **há no máximo 20 passos**:

| | Versão final | Sem sensor de buraco |
|---|---:|---:|
| Passos "atrás do rabo" (partida inteira) | **36%** | 0,2% |
| Passos "atrás do rabo" (cobra com mais de 450 casas) | **48%** | 0,4% |

Na segunda metade do jogo, **quase metade dos passos** da cobra final é seguindo o próprio rabo. A cobra sem o sensor praticamente nunca faz isso.

O GIF abaixo mostra esse comportamento em velocidade reduzida (um passo por quadro). É a versão final em uma das fases de teste, com a cobra já com 520 casas: a cabeça (azul) avança pelo corredor preto que o próprio rabo vai liberando, sem ir atrás da comida.

<p align="center">
  <img src="docs/seguindo_rabo.gif" alt="Versão final, com 520 casas, seguindo o próprio rabo em velocidade reduzida" width="400">
</p>

### Justificativa da estratégia

Ninguém programou esse comportamento: ele surgiu porque é a forma mais segura de não se prender.

1. **O rabo é a única casa que sempre volta a ficar livre.** Se a cabeça vai para onde o rabo acabou de sair, sempre existe uma casa livre à frente, no ritmo exato em que a cobra anda. É por isso que o sensor de rabo alcançável tem os maiores pesos da rede.
2. **Seguir o rabo não fragmenta o espaço.** A cabeça anda ao lado do próprio corpo, sem deixar casas soltas entre eles. Isso zera os buracos e, de quebra, minimiza o custo da penalidade por buraco.
3. **É uma aproximação de um ciclo hamiltoniano.** Um ciclo hamiltoniano é um caminho fechado que passa por todas as casas do tabuleiro exatamente uma vez. Quem percorre um ciclo desses nunca bate em si mesmo e, cedo ou tarde, come todas as comidas. Num tabuleiro 30 × 30 (lado par) esse ciclo existe, e seguir o rabo de forma organizada, em camadas, é a versão "aprendida" dele.
4. **O lado preferido ajuda.** O *bias* da rede favorece virar à direita, então a cobra tende a girar sempre no mesmo sentido, como uma espiral, o que mantém as camadas organizadas.

O teste de ablação mostra o outro lado da moeda: **sem o sensor de rabo**, essa preferência por girar vira um defeito, e a cobra fica presa num quadradinho 2 × 2 correndo atrás do rabo para sempre, sem comer, até morrer de fome. O sensor é o que transforma "girar atrás do rabo" em "girar atrás do rabo **cobrindo o tabuleiro**".

### Custo da estratégia

Seguir o rabo é seguro, mas lento: a comida pode estar do outro lado do tabuleiro, e a cobra só chega até ela quando o "circuito" passa por lá. Isso explica as **37 mortes por fome** (18,5%) no diagnóstico: a cobra fica dando voltas seguras e não chega à comida antes do limite de `300 + 2 × tamanho` passos. Algumas ideias para reduzir isso:

- aumentar o limite de fome no fim do jogo (com 850 casas ocupadas, chegar a uma comida isolada pode exigir quase uma volta inteira no tabuleiro);
- um sensor de "distância até a comida ao longo do caminho livre" (busca em largura), em vez da linha reta;
- atalhos seguros, como fazem os programas que seguem ciclos hamiltonianos: sair do circuito para pegar a comida só quando der para voltar a ele sem cortar o espaço.

---

## Comparação com estratégias de jogadores humanos

A estratégia que a evolução encontrou é muito parecida com a dos melhores jogadores humanos.

- **Zerar é encontrar um ciclo hamiltoniano.** Um estudo da Universidade de Glasgow (O'Hagan, 2026) mostra que, num tabuleiro M × N, basta dar voltas num ciclo que passa por todas as casas para chegar à pontuação máxima, desde que não se erre. Esse ciclo existe quando um dos lados é par, o que é o caso do 30 × 30. Quando os dois lados são ímpares, o jogador deixa uma casa de fora e só a ocupa no último movimento. O guia de *speedrun* do modo *Wall* do Google Snake também diz que completar o tabuleiro exige percorrer um circuito hamiltoniano.
- ***Coiling* (enrolar).** Na comunidade de *speedrun* do Google Snake, enrolar o corpo para ocupar de propósito o máximo de espaço possível é a técnica básica de qualquer tentativa de pontuação alta. A partir de certo tamanho, os jogadores passam a encher fileira por fileira, casa por casa.
- **Deixar um único espaço livre, no meio.** O recordista Yarmiplay descreve uma estratégia de "baixo risco" para o fim do jogo: alternar trechos verticais e horizontais, dividindo o tabuleiro em quatro partes com faixas de 5 a 9 casas, e deixar o espaço livre no **centro**, onde pegar uma comida é relativamente seguro. Ele evita enrolar em faixas de 2 ou 3 casas, que considera arriscadas. É praticamente o que a cobra final faz: bordas primeiro, bloco livre no meio.
- **Seguir o próprio rabo.** Para comer todas as 252 maçãs do Google Snake, as últimas comidas aparecem justamente nos poucos buracos que sobram, e o jogador precisa seguir o próprio rabo por bastante tempo para alcançá-las. O recorde dessa categoria é do sueco M4xD, com 9 min 51 s.
- **Paciência no fim do jogo.** Os guias recomendam comer o mais rápido possível no começo e, quando a cobra fica longa, priorizar sobreviver em vez de ser rápido, nunca se fechando num bolsão sem saída. É a mesma lógica da redução do prêmio de aproximação conforme a cobra cresce (regras novas).

Os programas que jogam Snake de forma perfeita seguem a mesma ideia: calculam um ciclo hamiltoniano e o percorrem, e as versões mais rápidas pegam **atalhos** até a comida só quando o atalho não quebra o ciclo. A diferença do nosso projeto é que **ninguém ensinou nenhuma dessas estratégias à cobra**: só demos sensores e um critério de seleção, e a evolução chegou sozinha a algo parecido com o que os humanos e os algoritmos clássicos descobriram.

---

## Parâmetros

Todos ficam no topo do `main.cpp`. Os valores abaixo são os da versão final.

| Parâmetro | Valor | Descrição |
|---|---|---|
| `SENSORES_AVANCADOS` | `3` | `3` = 36 sensores (rabo + buraco), `2` = 33 (com o do rabo), `1` = 30, `0` = 8 simples |
| `REGRAS_NOVAS` | `2` | `2` = originais + todas as regras novas (versão final), `1` = originais + regras de fim de jogo, `0` = só as originais |
| `NEURONIOS_OCULTOS` | `0` | `0` = perceptron de uma camada; `> 0` = adiciona camada oculta (`tanh`) |
| `POP_SIZE` | `500` | Indivíduos por geração |
| `NUM_GENERATIONS` | `900` | Número máximo de gerações (a versão final foi encerrada na 890, após convergir) |
| `GAMES_PER_EVAL` | `3` | Partidas por indivíduo em cada geração |
| `ELITE` | `2` | Melhores que passam intactos |
| `TOURNAMENT_K` | `3` | Tamanho do torneio |
| `CROSSOVER_RATE` | `0.7` | Probabilidade de cruzamento |
| `SIGMA_INIT` | `0.5` | Intensidade de mutação inicial (σ) |
| `SIGMA_MIN` / `SIGMA_MAX` | `0.01` / `2.0` | Limites do σ |
| `STARVE_LIMIT` | `300` | Passos sem comer até morrer de fome |
| `STARVE_POR_TAMANHO` | `2` | Regra nova (fim de jogo): + passos de fome por casa de corpo |
| `SHAPING_ATE_TAMANHO` | `150` | Regra nova (fim de jogo): tamanho em que o prêmio de aproximação some |
| `BONUS_ZERAR` | `10000` | Regra nova (fim de jogo): bônus por preencher o tabuleiro |
| `CUSTO_POR_PASSO` | `0.1` | Regra nova (versão final): custo de cada passo |
| `PENALIDADE_BURACO` | `5` | Regra nova (versão final): pontos perdidos por casa deixada presa |
| `HOLE_MAX_SIZE` | `20` | Bolsão livre menor que isso, isolado e sem o rabo, conta como buraco |
| `MAX_STEPS` | `500000` | Limite de passos por partida |
| `CELL_COUNT` | `30` | Tamanho do tabuleiro (30 × 30) |
| `GA_SEED` | `2026` | Semente aleatória (troque para repetir o experimento com outra sorte) |
| `NUM_THREADS` | `18` | Núcleos usados na avaliação; `0` = automático (todos menos 1) |

---

## Compilação e execução

### Requisitos (Windows)

1. **[MSYS2](https://www.msys2.org/)** instalado em `C:\msys64`.
2. No terminal **MSYS2 UCRT64**, instale o compilador, o CMake e a raylib:
   ```bash
   pacman -Syu
   pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-make mingw-w64-ucrt-x86_64-raylib mingw-w64-ucrt-x86_64-gdb
   ```
3. Adicione `C:\msys64\ucrt64\bin` à variável de ambiente **Path** do Windows.
4. **VS Code** com as extensões **C/C++** e **CMake Tools**.

### Compilar

1. Abra a pasta do projeto no VS Code.
2. `Ctrl+Shift+P` → **CMake: Select Configure Preset** → escolha o preset `GCC ... (ucrt64)`.
3. **F7** (ou **CMake: Build**).

### Executar

**Pelo VS Code:** `Shift+F5` (**CMake: Run Without Debugging**). As duas janelas (jogo e gráfico) abrem automaticamente.

**Pelo terminal**, na pasta do executável:
```powershell
cd ".\out\build\GCC 16.2.0 x86_64-w64-mingw32 (ucrt64)"

.\main.exe                 # treino + janela do jogo + janela do gráfico
.\main.exe --sem-janela    # treino mais rápido, só no terminal
.\main.exe --grafico       # só a janela do gráfico (lê o evolucao.csv existente)
.\main.exe --jogar         # usa a rede JÁ TREINADA para jogar fases novas, sem treinar
.\main.exe --sem-janela --continuar   # continua o último treino em vez de começar do zero
.\main.exe --exportar      # gera o PNG e o GIF a partir do que já foi salvo
.\main.exe --diagnostico   # a rede treinada joga 50 fases novas e resume o desempenho
```

**Controles:**
- Janela do jogo: **↑ / ↓** mudam a velocidade da exibição.
- Modo `--jogar`: **R** inicia uma nova partida.
- Janela do gráfico: **S** salva o gráfico em alta resolução (`grafico_fitness.png`, 2400 × 1500). O PNG também é salvo automaticamente no fim do treino.

### Avaliação em paralelo

A avaliação da população é a parte mais pesada do treino: são 500 indivíduos × 3 partidas por geração. Como cada indivíduo joga de forma independente, o programa distribui os indivíduos entre os núcleos do processador, e vários jogam ao mesmo tempo. A constante `NUM_THREADS` define quantos núcleos usar (`18` no código atual; `0` = automático, todos os processadores lógicos menos um).

O resultado é **idêntico** ao da avaliação um por um, e o mesmo com qualquer número de threads: a paralelização só muda *quando* cada indivíduo é avaliado, não *como*. Por isso, treinos antigos podem ser continuados normalmente com `--continuar`.

### Arquivos gerados

Cada configuração da rede tem **sua própria pasta**, dentro da pasta do `main.exe`. Assim, testes com redes diferentes nunca se sobrescrevem:

```
out/build/<preset>/resultados/
├── perceptron/                 # NEURONIOS_OCULTOS = 0
├── multicamada_16_ocultos/     # NEURONIOS_OCULTOS = 16
└── perceptron_sensores_simples/   # SENSORES_AVANCADOS = 0
```

A pasta usada é escolhida automaticamente a partir das constantes do `main.cpp` e aparece no terminal ao iniciar o programa. O subtítulo do gráfico também indica a configuração. Em cada pasta ficam:

| Arquivo | Conteúdo |
|---|---|
| `evolucao.csv` | Estatísticas de cada geração |
| `melhor_individuo.txt` | Pesos do melhor indivíduo: a **rede treinada** |
| `populacao.txt` | População inteira da última geração (usada pelo `--continuar`) |
| `grafico_fitness.png` | Gráfico da evolução (2400 × 1500) |
| `melhor_jogando.gif` | Animação de uma partida do melhor da última geração |

### Continuação de um treino

Se a curva ainda estiver subindo no fim do treino (sem convergir), não é preciso recomeçar do zero. A cada geração, o programa salva a **população inteira** em `populacao.txt`, junto com o estado do sorteio aleatório. Para treinar mais:

1. Aumente `NUM_GENERATIONS` no `main.cpp` (por exemplo, de `200` para `400`) e compile.
2. Rode com `--continuar` (com ou sem janela):
   ```powershell
   .\main.exe --sem-janela --continuar
   ```

O treino segue da última geração salva, e o gráfico mantém o histórico desde a geração 1. O resultado é **idêntico** ao de um treino que tivesse rodado todas as gerações de uma vez. Isso também protege contra interrupções: se o programa for fechado no meio, basta rodar de novo com `--continuar`. Só não é possível continuar se `SENSORES_AVANCADOS`, `NEURONIOS_OCULTOS` ou `POP_SIZE` tiverem mudado.

### Regras novas e experimentos derivados

Com `REGRAS_NOVAS = 1`, o treino usa, além das regras originais, as regras novas pensadas para o fim do jogo, quando a cobra é grande e o desafio deixa de ser achar comida e passa a ser não se prender:

- **Fome proporcional ao tamanho:** o limite passa a ser `300 + 2 × tamanho` passos sem comer. Cobras grandes, que precisam de caminhos seguros e longos, não morrem mais de fome por jogar com cuidado.
- **Prêmio de aproximação que diminui:** o +1/−1,5 por se aproximar/afastar da comida vai diminuindo conforme a cobra cresce e some aos 150 de tamanho. No fim do jogo, o caminho seguro muitas vezes se afasta da comida e não deve ser punido.
- **Bônus por zerar o jogo:** +10 000 ao preencher o tabuleiro.

Com `REGRAS_NOVAS = 2` (padrão, versão final), valem as regras acima e mais duas regras novas, criadas depois de observar a cobra treinada gastando ~124 passos por comida e deixando "buracos" (casas livres isoladas) pelo caminho:

- **Custo de tempo:** cada passo custa 0,1 ponto. Com 124 passos por comida, isso tira ~12 dos 100 pontos de cada comida; com 50 passos, só 5. É uma pressão leve por eficiência, que não compensa arriscar a vida, porque morrer custa todas as comidas que a cobra ainda comeria.
- **Penalidade por buraco:** cada casa livre que um movimento deixa presa tira 5 pontos **na hora do erro**, e não só centenas de passos depois, quando a cobra morre. Ela combina com os sensores de buraco: o sensor dá a *informação*, e a regra dá o *motivo* para usá-la.

Mudar o fitness é mudar o critério de seleção, ou seja, o ambiente. A penalidade por buraco, em particular, é uma escolha do projetista sobre o que é "jogar bem": em vez de deixar só o resultado final (morrer ou zerar) decidir, ela aponta um comportamento considerado ruim. Cada valor de `REGRAS_NOVAS` grava numa pasta própria (`..._regras_novas` para `1` e `..._regras_v2` para `2`, nomes gerados pelo código), o que permite comparar os experimentos.

Para testar as melhorias **sem jogar fora** a população já evoluída, use `--continuar-de`:

```powershell
.\main.exe --sem-janela --continuar-de perceptron
```

O novo experimento começa da população salva em `resultados\perceptron\`, mas grava em **outra pasta** (por exemplo, `resultados\perceptron_sensor_rabo_regras_novas\`), sem alterar a original. Se a configuração nova tiver o sensor do rabo e a antiga não, os pesos dos 3 sensores novos começam em **zero**: as cobras jogam exatamente como antes, e a evolução aprende a usar o sensor só se ele ajudar, como uma característica nova que surge neutra e passa a ser selecionada. O gráfico do novo experimento mostra o histórico completo, com uma **linha tracejada** na geração em que as regras mudaram. Depois, para treinar mais esse experimento, use `--continuar` normalmente.

### Diagnóstico

```powershell
.\main.exe --diagnostico          # 50 fases novas no 30x30
.\main.exe --diagnostico 200      # 200 fases
```

A rede treinada joga fases que nunca viu, em paralelo, sem treinar nada. O resumo mostra a média, a mediana, o mínimo e o máximo de comidas, a média de passos por comida (quanto a cobra "passeia") e **como as partidas terminaram** (vitória, corpo, parede, fome ou limite de passos), com a média de comidas de cada caso. As fases são sempre as mesmas, então dá para comparar redes diferentes de forma justa.

### Interrupção de um treino

O treino pode ser interrompido a qualquer momento: **Ctrl+C** no terminal ou fechando a janela do jogo. Como tudo é salvo a cada geração, só se perde a geração que estava em andamento. Depois de interromper:

- `.\main.exe --exportar` gera o gráfico (`grafico_fitness.png`) e a animação (`melhor_jogando.gif`), que normalmente só são criados no fim do treino;
- `.\main.exe --jogar` já funciona com a rede da última geração salva;
- `.\main.exe --sem-janela --continuar` retoma o treino de onde parou.

### Uso da rede treinada

O resultado do treino é apenas uma lista de números: os pesos do perceptron. Eles são salvos em `melhor_individuo.txt` a cada geração. O modo `--jogar` carrega esse arquivo e usa a rede **sem treinar de novo**, em fases sorteadas que a cobra nunca viu durante o treino. Assim dá para medir se ela realmente aprendeu a jogar (generalização). A tela mostra o recorde e a média de comidas das partidas.

- **R:** nova partida · **↑ / ↓:** velocidade
- Para usar outra rede salva: `.\main.exe --jogar caminho\do\arquivo.txt`
- A rede só funciona com a mesma configuração (`SENSORES_AVANCADOS` e `NEURONIOS_OCULTOS`) com que foi treinada; se não combinar, o programa avisa.
- Como a semente do algoritmo (`GA_SEED`) é fixa, rodar o treino de novo com o mesmo código gera **exatamente o mesmo resultado**. Para outro experimento, troque a semente.

---


---

## Estrutura do projeto

```
├── main.cpp            # jogo, sensores, rede neural, algoritmo genético e gráficos
├── CMakeLists.txt      # receita de compilação (CMake)
├── CMakePresets.json   # configuração do compilador (MSYS2 / ucrt64)
├── README.md
└── docs/                              # imagens usadas neste README
    ├── jogo_final.gif                 # versão final zerando o jogo
    ├── seguindo_rabo.gif              # trecho em velocidade reduzida: a cobra seguindo o rabo
    ├── diagrama_rede_neural.png       # diagrama do funcionamento da rede neural
    ├── grafico_final.png              # evolução da versão final
    ├── jogo_sem_sensor_buraco.gif     # versão sem sensor de buraco
    ├── grafico_sem_sensor_buraco.png  # evolução da versão sem sensor de buraco
    ├── comparacao_perceptron_multicamada.png  # perceptron x 16 neurônios ocultos
    ├── comparacao_buracos.png         # as duas versões lado a lado
    ├── jogo.gif                       # primeira versão (30 sensores, regras originais)
    └── grafico_fitness.png            # primeira versão (30 sensores, regras originais)
```

No código, as principais partes são:

| Parte | Responsabilidade |
|---|---|
| `class Game` | Regras do Snake e motivo do fim da partida |
| `Game::Sense()` | Calcula as 36 entradas da rede |
| `Game::ReachableArea()` | Sensor de espaço livre (busca em largura) |
| `Game::TailReachableAfter()` | Sensor "consigo alcançar meu rabo?" |
| `Game::HoleCellsAfter()` | Sensor de buraco (e base da penalidade por buraco) |
| `ChooseDirection()` | O perceptron: transforma sensores em uma ação |
| `PlayGame()` | Joga uma partida e calcula o fitness |
| `class GeneticAlgorithm` | População, avaliação paralela, torneio, crossover, mutação e estatísticas |
| `RunTraining()` | Janela do jogo e laço principal do treino |
| `RunChartWindow()` | Janela do gráfico e exportação do PNG |
| `RunHeadless()` | Treino sem janela; no fim, gera o PNG e o GIF |
| `RunPlay()` | Modo `--jogar`: usa a rede treinada sem treinar |
| `RunDiagnostic()` | Modo `--diagnostico`: joga N fases novas e resume |
| `SaveBest()` / `LoadBest()` | Salvam e carregam os pesos da rede |
| `SaveCheckpoint()` / `LoadCheckpointFrom()` | Salvam e carregam a população inteira (`--continuar`, `--continuar-de`) |
| `GifWriter` | Grava o GIF animado direto em arquivo |

---

## Referências

- DARWIN, C. *On the Origin of Species by Means of Natural Selection*. London: John Murray, 1859.
- HOLLAND, J. H. *Adaptation in Natural and Artificial Systems*. University of Michigan Press, 1975.
- RECHENBERG, I. *Evolutionsstrategie: Optimierung technischer Systeme nach Prinzipien der biologischen Evolution*. Frommann-Holzboog, 1973.
- SCHWEFEL, H.-P. *Numerical Optimization of Computer Models*. Wiley, 1981.
- ROSENBLATT, F. The Perceptron: a probabilistic model for information storage and organization in the brain. *Psychological Review*, v. 65, n. 6, 1958.
- O'HAGAN, J. Player Experience and the Mathematics of Snake. *IEEE CTSoc International Conference on Gaming, Entertainment, and Media (GEM)*, 2026. Disponível em: <https://eprints.gla.ac.uk/395865/>.
- YARMIPLAY. *Getting All Apples while playing on Fast (AKA Rabbit)*. Speedrun.com. <https://www.speedrun.com/snake_game/guide/xqd3w>.
- IMSCHNIPPI. *Wall Mode Guide to 100 Apples!* Speedrun.com. <https://www.speedrun.com/snake_game/guides/ajvy7>.
- *In-depth Wall Mode Guide*. Speedrun.com. <https://www.speedrun.com/snake_game/guide/sndqn>.
- *What is the Snake game world record?* Dot Esports. <https://dotesports.com/general/news/what-is-the-snake-game-world-record>.
- TAPSELL, J. *Nokia 6110 Part 3 – Algorithms* (ciclo hamiltoniano com atalhos). <https://johnflux.com/2015/05/02/nokia-6110-part-3-algorithms/>.
- [raylib](https://www.raylib.com/): biblioteca gráfica usada no projeto.

---

## Autores

- Gabriel Lueneberg - 14746439
- Guilherme Magalhães Viana - 14614394
