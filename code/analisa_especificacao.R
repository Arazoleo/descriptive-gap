# H6: em `rule` (K = 0), o erro cresce com a classe e com n? Uso: Rscript analisa_especificacao.R <pasta analise>
library(lme4); d <- read.csv(file.path(commandArgs(TRUE)[1], "longo.csv")); d <- d[d$cond == "rule", ]
d$err <- 1 - d$ok; d$c <- c(R = 0, CF = 1, CS = 2)[d$cls]; d$nz <- (d$n - 12.5) / 5
ct <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
m1 <- glmer(err ~ c + nz + novel + (1 | target) + (1 | model) + (1 | model:target), d, binomial, control = ct)
m0 <- update(m1, . ~ . - c); mn <- update(m1, . ~ . - nz)
print(summary(m1)$coefficients); print(anova(m0, m1)); print(anova(mn, m1))
