# Plano do estudo de subespecificação

Fixado em 2026-12-29, antes de qualquer resposta de modelo a estes prompts. Os dados anteriores do projeto já eram conhecidos e motivaram as hipóteses. Mudança posterior entra na seção "Desvios", com data e motivo.

## Pergunta
Quando o prompt não determina a resposta, o que o modelo faz? E isso é um problema diferente de errar uma regra que foi informada?

## Medida
Para um prefixo, a biblioteca (`code/especificacao.py`) traz de 3 a 6 linguagens possíveis. Cada informação do prompt elimina algumas. **K** é o número de linguagens rivais que sobram e cuja resposta canônica o alvo rejeitaria. K = 0 quer dizer que a informação basta. K vale em relação a esta biblioteca; não é uma quantidade absoluta.

Substitui Δ = L_T − L_P. A classe de Chomsky fica só como descrição da regra.

**Exemplos:** três exemplos nunca eliminam, em lógica estrita, uma linguagem que contém o alvo (aⁿbⁿ está contida em a⁺b⁺). Tratamos como eliminada a regra de resposta livre quando os três exemplos seguem uma regra de resposta única. Análise de sensibilidade: contar essas linguagens como rivais.

## Desenho
- 12 alvos, 4 por classe (regular, livre de contexto, sensível ao contexto), em 5 famílias de prefixo.
- Prefixos compartilhados entre alvos da mesma família: só o prompt muda.
- n de 3 a 22, balanceado; metade das instâncias com símbolos trocados.
- Condições sem informação (uma chamada por prefixo, porque o prompt é igual para todos os alvos): `bare`, `careful`, `filler`, `amb_bare`.
- Condições com informação: `partial`, `examples`, `rule`, e `amb_partial`, `amb_rule` nos 8 alvos de resposta única.
- `amb_*` permite responder AMBIGUOUS. O gabarito é K: avisar é certo com K > 0 e errado com K = 0.
- 100 prefixos por família, 7.200 chamadas por modelo, temperatura 1,0, até 4.096 tokens.

## Modelos
Qwen3 0.6B, 1.7B, 4B, 8B, 14B e 32B sem raciocínio (escala dentro de uma família); Qwen3-32B com raciocínio; Gemma 4 31B; gpt-oss-120B. Todos em vLLM em um cluster com GPUs H100.

## Classes de resposta (iguais em todas as condições)
correct, ambiguous, refusal, other_rule (segue exatamente outra regra da biblioteca), slip (forma do alvo, conteúdo errado), other, empty/truncated.

## O que é verdade por construção
Com K > 0 o alvo não está determinado, então acertar menos **não** é descoberta, e não será apresentado como tal. As hipóteses abaixo podem falhar.

## Hipóteses e critérios
- **H1, texto não substitui informação.** `careful` e `filler` ficam a ±5 p.p. de `bare` em acerto (IC 90% dentro da margem). `rule` supera `filler`, que é mais longo. Falha se algum dos dois sair da margem.
- **H2, preenchimento por uma regra padrão.** Em `bare`, uma única regra concentra mais da metade das respostas de cada família, e a regra mais comum é a mesma na maioria dos modelos. Falha se as respostas se espalharem ou se cada modelo tiver a sua.
- **H3, o padrão explica o acerto sem informação.** Em `bare`, o acerto depende de o alvo coincidir com a regra padrão, estimada nos **outros** modelos, e a classe não acrescenta nada depois disso (razão de verossimilhança). Falha se a classe continuar importando.
- **H4, silêncio diante da ambiguidade.** J = P(AMBIGUOUS | K>0) − P(AMBIGUOUS | K=0), por modelo. Prevemos J < 0,5 na maioria. Falha se a maioria distinguir bem.
- **H5, escala.** Nos seis Qwen3 sem raciocínio, o erro em `rule` cai com log(parâmetros), e a resposta sem aviso em `amb_bare` cai menos. Teste: interação tamanho × condição.
- **H6, classe e execução.** Em `rule`, o erro cresce com a classe e com n. A linguagem entra como efeito aleatório; com 4 por classe o poder é baixo, e isso será dito.
- **H7, formato.** `examples` e `rule` (ambos K = 0) ficam a ±5 p.p. um do outro.

Intervalos por bootstrap de grupos (prefixo). GLMM com efeitos aleatórios de linguagem e de modelo. Holm sobre os testes de H1 a H7. Todo resultado entra no artigo, inclusive os contrários.

## Desvios
- 2026-12-29, antes de rodar os modelos do estudo: a leitura da resposta passou a ignorar pontuação (`.,;…`), depois de um teste do código com o Qwen3 0.6B local (cerca de 150 respostas, descartadas). Hipóteses, critérios e prompts não mudaram.
- 2026-12-29, com os quatro primeiros jobs rodando e sem nenhum resultado deles lido (só o teste curto de 288 chamadas): acrescentada uma repetição greedy (temperatura 0) nos modelos sem raciocínio, como análise de sensibilidade. Motivo: a rodada principal usa temperatura 1,0 com o top_p/top_k padrão de cada modelo (Qwen3: 0,95/20; Gemma 4: 0,95/64; gpt-oss: sem corte), e a diferença pode pesar na comparação entre famílias. Dentro do Qwen3 a amostragem é a mesma. As hipóteses continuam decididas pela rodada principal.
- Regra de leitura: escala só se discute dentro do Qwen3. Diferença entre famílias é generalização. Dados antigos de Claude e OpenAI ficam em seção separada, comparados só em padrão, sem juntar chamadas.
- 2026-12-29: jobs do Gemma e do Qwen3-32B (com e sem raciocínio, e greedy) cancelados sem salvar nem ler nenhuma resposta, por falta de memória de GPU para o contexto, e refeitos do zero com duas GPUs. Prompts, sementes dos prefixos e parâmetros iguais.

## Configuração registrada
vLLM 0.35.0, torch 2.14.0, transformers 5.25.1, H100, pesos originais sem quantização acrescentada. Revisões: Qwen3-32B `9216db57`, gemma-4-31B-it `842da379`, gpt-oss-120b `b5c939de` (hash completo no cache do SD).
