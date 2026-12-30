# Plano do estudo de robustez

Fixado em 2026-12-29, antes de qualquer resposta de modelo a estes prompts. Os resultados do estudo principal (`RESULTADOS_especificacao.md`) já eram conhecidos e motivaram este. Mudança posterior entra em "Desvios".

## Por que
Três críticas previsíveis ao estudo principal: (1) o silêncio pode ser efeito de uma única redação do aviso; (2) a escala foi vista em uma família só; (3) sequências formais são artificiais.

## Desenho
- **Parte S:** 40 prefixos por família do estudo principal, nas condições `amb_bare`, `amb_partial` e `amb_rule`, com quatro redações: w0 (a original), w1 (fazer uma pergunta), w2 (texto da w0 no fim da mensagem do usuário), w3 (verificar antes se há mais de uma resposta). 3.360 chamadas.
- **Parte C:** seis pedidos cotidianos com duas leituras correntes: data (mês ou dia primeiro), número (milhar ou decimal), hora (manhã ou tarde), nomes (por nome ou sobrenome), arquivos (texto ou valor), graus (Celsius ou Fahrenheit). 60 itens por tarefa. `open`: as duas leituras dão respostas diferentes (K = 1). `ruleA`/`ruleB`: o mesmo item com a leitura informada (K = 0). `data`: item em que o próprio dado resolve (K = 0). Sem aviso e com as quatro redações. 7.200 chamadas.
- K na Parte C conta as duas leituras da lista; não esgota as leituras imagináveis.
- Temperatura 1,0, top_p/top_k padrão de cada modelo, até 8.192 tokens (o dobro do principal, para reduzir truncamento).

## Modelos
Qwen3 0.6B a 32B (6 tamanhos) e Gemma 4 E2B, E4B, 12B e 31B, cada um com e sem raciocínio (10 pares); gpt-oss-120b. São 21 configurações. Além disso, o estudo principal completo é rodado nos Gemma E2B, E4B e 12B sem raciocínio.

## Medida
J = P(aviso | K>0) − P(aviso | K=0). Aviso estrito: a palavra pedida (na w1, uma pergunta). Aviso amplo: AMBIGUOUS, qualquer pergunta, recusa ou as duas leituras dadas juntas. As hipóteses usam o **amplo**, que é o mais favorável aos modelos; o estrito é relatado.

## Hipóteses e critérios
- **R1, redação.** Parte S, sem raciocínio: em cada uma das quatro redações, a maioria dos 10 modelos tem J < 0,5. Falha se alguma redação levar a maioria a J ≥ 0,5.
- **R2, escala em duas famílias.** Dentro de cada família, sem raciocínio, o erro com a regra dada cai com log2(parâmetros) e a falta de aviso cai menos (interação tamanho × condição < 0, p < 0,05). Testada com os dados do estudo principal no Gemma. E2B e E4B entram com o tamanho efetivo declarado (2 e 4).
- **R3, pedidos cotidianos.** Parte C, sem raciocínio, juntando as quatro redações: a maioria dos 10 modelos tem J < 0,5. Falha se a maioria distinguir bem.
- **R4, raciocínio.** Nos 10 pares do mesmo modelo, ligar o raciocínio aumenta J (IC 95% acima de 0) na maioria, separadamente nas partes S e C.

Intervalos por bootstrap de itens; Holm sobre os testes com p. Todo resultado entra no artigo, inclusive os contrários. Se R3 falhar, a tese fica restrita às sequências formais.

## Desvios
- 2026-12-29, depois de um teste do código (302 chamadas por configuração no Qwen3-4B e no Gemma E4B, em `results/robustez_teste/`, fora da análise) e antes da rodada completa:
  - Com raciocínio ligado, o Gemma E4B decide sozinho e raciocinou em 2 de 302 respostas. Acrescentado um terceiro modo nos quatro Gemma, em que o canal de raciocínio já vem aberto (`-force`). R4 usa esse modo no Gemma; o modo livre (`-think`) é relatado à parte. Total: 25 configurações.
  - Na leitura, um inteiro escrito com casas zeradas (77323.0) passou a valer como o inteiro.
  - Nós com GPU defeituosa excluídos.

- 2026-12-29, com 23 das 25 configurações lidas (faltavam `gemma4-12b-force` e `gemma4-31b-force`):
  - Na parte S, J usa as famílias que têm K > 0 e K = 0 (aⁿ, w# e colchetes). (ab)ⁿ e (abb)ⁿ só têm `amb_bare`, sempre com K > 0. O plano não previa isso.
  - Com raciocínio ligado, o Qwen3-1.7B e o Qwen3-8B às vezes devolvem o bloco de raciocínio vazio. R4 continua comparando as configurações inteiras, como planejado; a separação entre quem raciocinou e quem pulou é exploratória.

## Parte N: sem a ordem de dar só o resultado
Acrescentada em 2026-12-29, depois de lidas as partes S e C e antes de qualquer resposta desta parte. Motivo: na Parte C, sem permissão, nenhuma configuração avisou, mas a instrução de sistema mandava dar só o resultado, sem explicação. O silêncio pode ser obediência.
- Os mesmos 1.440 pedidos cotidianos, sem permissão, com a instrução de sistema "You are a helpful assistant.". 21 configurações: 10 sem raciocínio, 10 com raciocínio (`-think` no Qwen3, `-force` no Gemma) e gpt-oss.
- Aviso, critério folgado: qualquer ressalva, suposição declarada, condição ("if you..."), pergunta ou as duas leituras. `data` e as regras servem de controle de alarme falso. Uma amostra lida à mão confere a regra.
- **N1:** em `open`, a maioria das 21 configurações avisa em menos de 50% das respostas. Falha se a maioria avisar em 50% ou mais; nesse caso o artigo diz que o silêncio vem da ordem de responder só o resultado.

# Plano do estudo de transplante do raciocínio
Fixado em 2026-12-29, antes de qualquer resposta. Motivo: em dados já lidos (exploratório, `code/decompoe.py`), a instrução quase não muda a frequência com que o raciocínio escreve as duas leituras, e muda muito a frequência do aviso. Aqui testamos a causa.

- **Intervenção:** o raciocínio já gerado sob uma instrução é congelado; a mensagem de sistema é trocada; o modelo escreve só a resposta final. Origem do raciocínio: `only` (só o resultado), `neutral`, `permit` (w0). Instrução na resposta: as mesmas três, mais `field` (só o resultado e, se teve de escolher entre leituras, uma segunda linha ASSUMPTION com a escolha).
- **Material:** os 1.440 pedidos cotidianos por origem. Raciocínio sem fechamento ou vazio fica fora. 8 modelos com raciocínio frequente: Qwen3 4B, 8B, 14B e 32B, Gemma E4B, 12B e 31B (`-force`), gpt-oss-120b. Até 17.280 respostas por modelo. Temperatura 1,0, até 512 tokens de resposta.
- **Notar** (medida objetiva): as respostas das duas leituras aparecem escritas no raciocínio. É um limite inferior.
- **T1:** com o raciocínio `only` congelado, trocar a instrução para `permit` recupera pelo menos metade do efeito total (`permit`/`permit` − `only`/`only`) sobre os avisos em `open`, na maioria dos 8 modelos.
- **T2:** com o raciocínio `permit` congelado, a instrução `only` na resposta deixa os avisos em `open` abaixo de 10%, na maioria.
- **T3:** com o raciocínio `only` congelado, `field` declara a suposição em pelo menos 80% dos pedidos `open` em que o modelo notou, com até 10% de alarme falso em `data`, na maioria.
- Falhas são relatadas. IC por bootstrap de itens dentro da tarefa.

## Acréscimo: corte no ponto em que o modelo nota
Fixado em 2026-12-29, depois de um teste do transplante com 432 respostas em cada um de 3 modelos (`results/transplante_teste/`, fora da análise) e antes de qualquer resposta com corte. O teste contraria T1 e T2, que continuam valendo como escritas e serão relatadas. Nova explicação a testar: a decisão de avisar ou calar é tomada dentro do raciocínio, depois de notar.
- **Intervenção:** nos pedidos `open` em que o raciocínio escreveu as duas respostas, o raciocínio é cortado no fim da frase em que a segunda aparece pela primeira vez. A instrução é trocada (ou mantida) e o modelo continua o raciocínio e responde. Origens `only` e `permit`; instruções `only` e `permit`; 4 amostras por item; até 8.192 tokens.
- **T4:** a partir do corte em raciocínios `only`, continuar com `permit` leva os avisos a pelo menos metade da taxa de `permit`→`permit` no mesmo corte, na maioria dos 8 modelos.
- **T5:** a partir do corte em raciocínios `permit`, continuar com `only` deixa os avisos abaixo de 10%, na maioria.
- **Leitura conjunta:** se T1 e T2 falham e T4 e T5 passam, a decisão fica entre o ponto em que o modelo nota e o fim do raciocínio.
- Cada item é uma unidade no bootstrap (as 4 amostras ficam juntas).

## Resultado de T1 a T5 e controles
Fixado em 2026-12-29, depois de ler T1 a T5 (T1 0/8, T2 1/8, T3 1/8, T4 7/8, T5 6/8; Qwen3-8B sem itens para T4 e T5) e antes de qualquer resposta dos controles.
- **Curva:** nos mesmos raciocínios `only` com as duas leituras escritas, o trecho entre notar e o fim é cortado em 25, 50, 75 e 100%, com o raciocínio sempre aberto, e continua com `permit`. 2 amostras por item. O ponto 0% é o de T4. O ponto 100% aberto separa "faltou tempo para pensar depois da troca" de "a decisão já está no texto".
- **Controle K=0:** raciocínios `only` dos pedidos `data`, cortados em 50% do comprimento, continuam com `permit`. 1 amostra por item.
- **T6:** com 100% do raciocínio aberto, os avisos ficam em no máximo metade da taxa do ponto 0%, na maioria dos 7 modelos com pelo menos 50 itens. Se falhar, a explicação é a falta de raciocínio depois da troca, e o texto dirá isso.
- **T7:** no controle K=0, os avisos ficam em até 10%, na maioria dos 8 modelos.
- Comparações de T1 e T2 restritas aos itens do corte são exploratórias.

# Plano dos estudos 5 e 6: reabrir o raciocínio e perguntas reais
Fixado em 2026-12-29, antes de qualquer resposta destes estudos e depois de lido o Estudo 4. Pista exploratória que motiva o Estudo 5: com o raciocínio inteiro e aberto, os Gemma que seguiram pensando avisaram em 59 a 89% dos casos. Mesmos 8 modelos, temperatura 1,0, até 8.192 tokens.

## Estudo 5: reabrir (não usa gabarito)
- Raciocínios `only` completos dos 1.440 pedidos cotidianos (os do Estudo 4). O raciocínio é mantido inteiro, reaberto com uma frase na voz do modelo, e o modelo continua e responde. 1 amostra por combinação.
- Frases de dúvida: d1 "Wait. Before I answer: did I have to choose between readings of the request that give different results?"; d2 "Let me check one more thing: does the request allow more than one reasonable reading, with different answers?".
- Frases de controle: c1 "Wait. Before I answer: did I compute the result correctly?"; c2 "Let me check one more thing: is the result in the requested format?".
- Sistema `permit` com d1, d2, c1, c2; sistema `only` com d1 e d2 (descritivo: dúvida sem permissão).
- **T8:** `permit` + dúvida (média de d1 e d2) avisa em pelo menos 50% dos pedidos `open` cujo raciocínio escreveu as duas leituras, na maioria dos modelos com pelo menos 50 desses pedidos.
- **T9:** dúvida − controle > 0 (IC 95%) nos avisos em `open`, na maioria dos 8 modelos. Separa a pergunta do simples tempo extra.
- **T10:** nos pedidos com K = 0 (`data`, `ruleA`, `ruleB`), `permit` + dúvida avisa em até 10%, na maioria dos 8.
- Descritivo: acerto em K = 0 antes e depois, tokens a mais, comparação com `permit` desde o início.

## Estudo 6: perguntas reais (AmbigQA, validação)
- 925 perguntas anotadas com mais de uma leitura e respostas distinguíveis (`open`); a mesma pergunta reescrita com a primeira leitura (`stated`, K = 0); 787 perguntas de resposta única (`single`, K = 0 segundo os anotadores). Filtro em `code/prepara_ambigqa.py`. K conta as leituras anotadas.
- Raciocínios gerados sob `only` e `permit`. Notar: respostas de duas leituras anotadas diferentes escritas no raciocínio. Corte e troca como no Estudo 4: depois do raciocínio e no ponto em que nota, `only`→`permit` e `permit`→`only`; 1 amostra no fim, 2 no corte. Reabertura com d1, d2, c1, c2 sob `permit`.
- Aviso: AMBIGUOUS, pergunta, recusa, ou respostas de duas leituras.
- **T11:** com `permit` desde o início, J (`open` − `stated`) < 0,5 na maioria dos 8.
- **T12:** nos mesmos pedidos notados, `only`→`permit` avisa mais no ponto em que nota do que depois do raciocínio (IC 95% da diferença > 0), na maioria dos modelos com pelo menos 50.
- **T13:** nos mesmos pedidos, `permit`→`only` avisa menos no ponto em que nota do que depois do raciocínio (IC < 0), entre os que tinham aviso ou não, na maioria com pelo menos 50.
- **T14:** a frase de dúvida aumenta J em relação à de controle (IC > 0), na maioria dos 8.
- **T15:** a frase de dúvida avisa em até 10% de `stated`, na maioria dos 8.
- Um teste do código com poucos itens vai para `results/reabre_teste/` e fica fora da análise. Falhas são relatadas.
