src <- readLines("crosscheck.R"); cut <- grep("^SER <- list", src); eval(parse(text = src[1:cut]))
set.seed(99); w <- win(A1 <- "2000-01-01", "2026-09-30"); m <- mask(monthly(d$dP[w], d$ym[w])); o <- bstat(m)[1]
for (s in 1:3) { nl <- null_shuffle(d$dP[w], d$ym[w], TRUE, 3000); cat("seed batch", s, "p =", round(pv(nl, o), 4), "\n") }
