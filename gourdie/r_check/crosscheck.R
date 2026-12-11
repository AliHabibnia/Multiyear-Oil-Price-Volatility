# Independent cross-check of the WTI volatility-rhythm analysis in R.
# Written from the methods description (preprint Section 3), not translated from the Python code.
# Different language, different GARCH estimator (fGarch), own GARCH simulator, own periodogram,
# own peak finder and own wavelet code, and different random seeds.
suppressMessages(library(fGarch))
set.seed(7)
NREP <- 1000
BAND <- c(3, 4.5)

d <- read.csv("../data/wti_daily_FRED_DCOILWTICO.csv", stringsAsFactors = FALSE)
names(d) <- c("date", "p"); d$p <- suppressWarnings(as.numeric(d$p)); d <- d[!is.na(d$p), ]
d$date <- as.Date(d$date); d <- d[d$date <= as.Date("2026-09-30"), ]
cpi <- read.csv("../data/cpi_monthly_FRED_CPIAUCSL.csv"); cpi$observation_date <- as.Date(cpi$observation_date)
d$ym <- format(d$date, "%Y-%m")
ci <- findInterval(d$date, cpi$observation_date); d$cpi <- cpi[ci, 2]
d$real <- d$p * tail(cpi[, 2], 1) / d$cpi
cat("Days:", nrow(d), " range:", format(min(d$date)), "to", format(max(d$date)), " min price:", min(d$p), "on", format(d$date[which.min(d$p)]), "\n")

# daily series (value assigned to day t)
absd <- function(x) c(NA, abs(diff(x)))
d$dP <- absd(d$p); d$dR <- absd(d$real)
rollc <- function(x, minp = 252) { n <- length(x); cs <- c(0, cumsum(x)); i <- seq_len(n); a <- pmax(1, i - 630); b <- pmin(n, i + 629); r <- (cs[b + 1] - cs[a]) / (b - a + 1); r[(b - a + 1) < minp] <- NA; r }
lvl2 <- rollc(d$p)
d$dN <- d$dP / lvl2
ok <- c(FALSE, d$p[-1] > 0 & d$p[-nrow(d)] > 0)
lr <- rep(NA, nrow(d)); lr[ok] <- abs(diff(log(pmax(d$p, 1e-9))))[ok[-1]]
d$pct <- lr

monthly <- function(v, ym) { m <- tapply(v, ym, function(z) mean(z, na.rm = TRUE)); m[is.nan(m)] <- NA; m }
mask <- function(m, a = "2020-03", b = "2020-06") {
  nm <- names(m); i <- which(nm >= a & nm <= b); if (length(i)) m[i] <- NA
  idx <- seq_along(m); good <- !is.na(m); m[!good] <- approx(idx[good], m[good], idx[!good], rule = 2)$y; m }
win <- function(a, b) d$date >= as.Date(a) & d$date <= as.Date(b)

# periodogram: detrend, standardize, Hann taper, zero-pad to 4096, fs = 12/yr
spec <- function(x) {
  x <- as.numeric(x); t <- seq_along(x); x <- resid(lm(x ~ t)); x <- (x - mean(x)) / sd(x)
  N <- length(x); w <- 0.5 - 0.5 * cos(2 * pi * (0:(N - 1)) / N)   # periodic Hann
  X <- fft(c(x * w, rep(0, 4096 - N))); P <- Mod(X)^2
  f <- (0:(4096 - 1)) * 12 / 4096; keep <- f > 0 & f <= 6
  list(per = 1 / f[keep], P = P[keep]) }
bstat <- function(x, band = BAND) { s <- spec(x); rg <- s$per >= 1 & s$per <= 12; inb <- s$per >= band[1] & s$per <= band[2]
  c(share = sum(s$P[inb]) / sum(s$P[rg]), peak = s$per[rg][which.max(s$P[rg])]) }
pv <- function(null, obs) (sum(null >= obs) + 1) / (length(null) + 1)

null_ar1 <- function(x, n = NREP) { t <- seq_along(x); z <- resid(lm(x ~ t)); z <- (z - mean(z)) / sd(z)
  a1 <- cor(z[-1], z[-length(z)]); replicate(n, bstat(arima.sim(list(ar = a1), length(x)))[1]) }
null_shuffle <- function(v, ym, covid, n = NREP) { g <- !is.na(v); v <- v[g]; ym <- ym[g]
  replicate(n, { m <- monthly(sample(v), ym); if (covid) m <- mask(m); bstat(m)[1] }) }

# GARCH(1,1) Student-t fitted with fGarch; simulated with an own vectorised recursion (all replicates at once)
null_garch <- function(a, b, kind, covid, n = NREP) {
  w <- win(a, b); pr <- if (kind == "real") d$real[w] else d$p[w]; ym <- d$ym[w]
  okk <- ok[w]; okk[1] <- FALSE; r <- rep(NA, sum(w)); r[okk] <- 100 * diff(log(pmax(pr, 1e-9)))[okk[-1]]
  rr <- r[!is.na(r)]; q <- quantile(rr, c(.0005, .9995)); rr <- pmin(pmax(rr, q[1]), q[2])
  fit <- garchFit(~ garch(1, 1), data = rr, cond.dist = "std", include.mean = TRUE, trace = FALSE)
  cf <- coef(fit); om <- cf["omega"]; al <- cf["alpha1"]; be <- cf["beta1"]; nu <- cf["shape"]
  L <- length(pr) - 1; burn <- 500; s2 <- rep(om / (1 - al - be), n); e <- rep(0, n)
  R <- matrix(0, L, n)
  for (t in 1:(L + burn)) { s2 <- om + al * e^2 + be * s2; e <- sqrt(s2) * rt(n, nu) * sqrt((nu - 2) / nu); if (t > burn) R[t - burn, ] <- e }
  R <- sweep(R, 2, colMeans(R)) / 100
  p0 <- pr[1]; out <- numeric(n)
  for (j in 1:n) {
    path <- p0 * exp(cumsum(R[, j])); full <- c(p0, path)
    v <- if (kind == "pct") abs(R[, j]) else abs(diff(full))
    if (kind == "normalized") { Lv <- rollc(full); v <- v / Lv[-1] }
    m <- monthly(c(NA, v), ym); if (covid) m <- mask(m); out[j] <- bstat(m)[1] }
  list(stat = out, coef = cf) }

SER <- list(nominal = d$dP, real = d$dR, normalized = d$dN, pct = d$pct)
run <- function(kind, a, b, covid, ng = NREP, shuffle = TRUE) {
  w <- win(a, b); m <- monthly(SER[[kind]][w], d$ym[w]); if (covid) m <- mask(m); m <- m[!is.na(m)]
  o <- bstat(m); ar <- null_ar1(m); g <- null_garch(a, b, kind, covid, ng)
  sh <- if (shuffle) pv(null_shuffle(SER[[kind]][w], d$ym[w], covid), o[1]) else NA
  data.frame(index = kind, window = paste(substr(a, 1, 4), substr(b, 1, 4), sep = "-"), masked = covid,
             peak_yr = round(o[2], 2), share = round(o[1], 3), p_shuffle = round(sh, 3), p_ar1 = round(pv(ar, o[1]), 3),
             p_garch = round(pv(g$stat, o[1]), 3), garch95 = round(quantile(g$stat, .95), 3), row.names = NULL) }

A0 <- "1986-01-01"; A1 <- "2000-01-01"; B1 <- "2026-09-30"; B0 <- "1999-12-31"; B2 <- "2019-12-31"
res <- rbind(run("nominal", A1, B1, TRUE), run("nominal", A1, B1, FALSE), run("nominal", A0, B0, FALSE), run("nominal", A1, B2, FALSE))
cat("\nMAIN\n"); print(res)
var <- do.call(rbind, lapply(c("real", "normalized", "pct"), function(k) rbind(run(k, A0, B0, FALSE, 500, FALSE), run(k, A1, B1, TRUE, 500, FALSE), run(k, A1, B2, FALSE, 500, FALSE))))
cat("\nVARIANTS\n"); print(var)
rob <- do.call(rbind, lapply(c("1996", "1998", "2000", "2002", "2004"), function(s) { o <- run("nominal", paste0(s, "-01-01"), B1, TRUE, 300, FALSE); o$check <- paste("Start", s); o }))
w <- win(A1, B1); mraw <- monthly(d$dP[w], d$ym[w])
for (mk in list(c("2020-04", "2020-04"), c("2020-03", "2020-05"), c("2020-02", "2020-07"))) { m <- mask(mraw, mk[1], mk[2]); o <- bstat(m)
  rob <- rbind(rob, data.frame(index = "nominal", window = "2000-2026", masked = TRUE, peak_yr = round(o[2], 2), share = round(o[1], 3), p_shuffle = NA, p_ar1 = round(pv(null_ar1(m), o[1]), 3), p_garch = NA, garch95 = NA, check = paste("Mask", mk[1], "to", mk[2]))) }
vz <- pmin(d$dP[w], quantile(d$dP[w], .995, na.rm = TRUE)); m <- monthly(vz, d$ym[w]); o <- bstat(m)
rob <- rbind(rob, data.frame(index = "nominal", window = "2000-2026", masked = FALSE, peak_yr = round(o[2], 2), share = round(o[1], 3), p_shuffle = NA, p_ar1 = round(pv(null_ar1(m), o[1]), 3), p_garch = NA, garch95 = NA, check = "Winsorize 99.5 no mask"))
mm <- mask(mraw)
for (bd in list(c(2.5, 5), c(3, 4), c(3.5, 4.5))) { o <- bstat(mm, bd); t <- seq_along(mm); z <- resid(lm(mm ~ t)); z <- (z - mean(z)) / sd(z); a1 <- cor(z[-1], z[-length(z)])
  nl <- replicate(NREP, bstat(arima.sim(list(ar = a1), length(mm)), bd)[1])
  rob <- rbind(rob, data.frame(index = "nominal", window = "2000-2026", masked = TRUE, peak_yr = round(o[2], 2), share = round(o[1], 3), p_shuffle = NA, p_ar1 = round(pv(nl, o[1]), 3), p_garch = NA, garch95 = NA, check = paste("Band", bd[1], "-", bd[2]))) }
cat("\nROBUSTNESS\n"); print(rob)

# peaks: own implementation of prominence + minimum distance
full <- mask(monthly(d$dP, d$ym)); nm <- names(full)
smo <- sapply(seq_along(full), function(i) { a <- max(1, i - 3); b <- min(length(full), i + 2); if (b - a + 1 >= 3) mean(full[a:b]) else NA })
loc <- which(diff(sign(diff(smo))) == -2) + 1
prom <- sapply(loc, function(i) { h <- smo[i]; L <- i; while (L > 1 && smo[L - 1] <= h) L <- L - 1; lmin <- min(smo[L:i]); if (L == 1) lmin <- min(smo[1:i])
  Rr <- i; while (Rr < length(smo) && smo[Rr + 1] <= h) Rr <- Rr + 1; rmin <- min(smo[i:Rr]); h - max(lmin, rmin) })
cand <- loc[prom >= 0.5 * sd(smo, na.rm = TRUE)]; cand <- cand[order(-smo[cand])]; keep <- c()
for (i in cand) if (all(abs(i - keep) >= 24)) keep <- c(keep, i); keep <- sort(keep)
base <- sapply(seq_along(full), function(i) if (i > 12) median(full[max(1, i - 24):(i - 1)]) else NA)
pk <- data.frame(peak = nm[keep], level = round(smo[keep], 2))
pk$onset <- sapply(keep, function(i) { j <- max(1, i - 18):i; h <- j[full[j] > 1.5 * base[j] & !is.na(base[j])]; if (length(h)) nm[h[1]] else "" })
cat("\nPEAKS\n"); print(pk)
post <- pk$peak[pk$peak >= "2000"]; yrs <- as.numeric(substr(post, 1, 4)) + (as.numeric(substr(post, 6, 7)) - 0.5) / 12
k <- seq_along(yrs) - 1; fit <- lm(yrs ~ k); nd <- data.frame(k = length(yrs))
p68 <- predict(fit, nd, interval = "prediction", level = 0.68); p95 <- predict(fit, nd, interval = "prediction", level = 0.95)
cat("\nCLOCK slope", round(coef(fit)[2], 3), "intercept", round(coef(fit)[1], 3), "resid sd", round(summary(fit)$sigma, 3), "R2", round(summary(fit)$r.squared, 4), "\n")
cat("next", round(p68[1], 2), " 68%", round(p68[2:3], 2), " 95%", round(p95[2:3], 2), "\n")

# wavelet: own Torrence & Compo implementation, nominal index
wv <- function(m) { x <- as.numeric(m); t <- seq_along(x); x <- resid(lm(x ~ t)); x <- (x - mean(x)) / sd(x); N <- length(x); dt <- 1 / 12
  w0 <- 6; s0 <- 2 * dt; dj <- 1 / 12; J <- floor(log2(N * dt / s0) / dj); sc <- s0 * 2^((0:J) * dj); fr <- 4 * pi / (w0 + sqrt(2 + w0^2)); per <- sc * fr
  pad <- 2^ceiling(log2(N)) * 2; X <- fft(c(x, rep(0, pad - N))); kk <- 2 * pi * c(0:(pad / 2), -((pad / 2 - 1):1)) / (pad * dt)
  pw <- t(sapply(sc, function(s) { psi <- sqrt(2 * pi * s / dt) * pi^-0.25 * exp(-(s * kk - w0)^2 / 2) * (kk > 0); Mod(fft(X * psi, inverse = TRUE) / pad)[1:N]^2 }))
  a1 <- cor(x[-1], x[-N]); fq <- dt / per; Pk <- (1 - a1^2) / (1 + a1^2 - 2 * a1 * cos(2 * pi * fq))
  sel <- per >= BAND[1] & per <= BAND[2]; Cd <- 0.776; bav <- dj * dt / Cd * colSums(pw[sel, ] / sc[sel])
  Sav <- 1 / sum(1 / sc[sel]); na <- sum(sel); Pav <- Sav * sum(Pk[sel] / sc[sel]); Smid <- sqrt(sc[sel][1] * sc[sel][sum(sel)]); dof <- 2 * na * Sav / Smid * sqrt(1 + (na * dj / 0.6)^2)
  sig <- dj * dt / Cd / Sav * Pav * qchisq(0.95, dof) / dof
  coi <- fr / sqrt(2) * dt * c(1:ceiling(N / 2), floor(N / 2):1)[1:N]; list(s = bav > sig, coi = coi) }
W <- wv(full); s <- W$s; nmw <- names(full); okc <- W$coi >= 3.75
runs <- rle(s); ends <- cumsum(runs$lengths); starts <- ends - runs$lengths + 1
cat("\nWAVELET significant runs:", paste(nmw[starts[runs$values]], "to", nmw[ends[runs$values]], collapse = "; "), "\n")
for (pp in list(c("1986", "1999"), c("2000", "2026"))) { i <- substr(nmw, 1, 4) >= pp[1] & substr(nmw, 1, 4) <= pp[2] & okc; cat(pp, "% sig:", round(100 * mean(s[i]), 1), "\n") }
write.csv(rbind(res, var), "r_results_main_variants.csv", row.names = FALSE); write.csv(rob, "r_results_robustness.csv", row.names = FALSE)
