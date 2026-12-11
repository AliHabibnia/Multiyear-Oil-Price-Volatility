"""Gourdie v1.0 wavelet function, preserved from the source used by Habibnia. See GOURDIE_LICENSE.txt. Loaded by the extension using its original namespace."""
def wavelet(m):
    x = detrend(m.values); x = (x - x.mean()) / x.std(); N = len(x); dt = 1 / 12
    w0 = 6; s0 = 2 * dt; dj = 1 / 12; J = int(np.log2(N * dt / s0) / dj)
    scales = s0 * 2 ** (np.arange(J + 1) * dj); fourier = 4 * np.pi / (w0 + np.sqrt(2 + w0**2)); periods = scales * fourier
    pad = int(2 ** np.ceil(np.log2(N))) * 2; X = np.fft.fft(np.r_[x, np.zeros(pad - N)]); kk = 2 * np.pi * np.fft.fftfreq(pad, dt)
    W = np.array([np.fft.ifft(X * np.sqrt(2 * np.pi * s / dt) * np.pi**-0.25 * np.exp(-(s * kk - w0) ** 2 / 2) * (kk > 0))[:N] for s in scales])
    power = np.abs(W) ** 2; a1 = np.corrcoef(x[:-1], x[1:])[0, 1]; freq = dt / periods
    Pk = (1 - a1**2) / (1 + a1**2 - 2 * a1 * np.cos(2 * np.pi * freq)); sig95 = (Pk * chi2.ppf(0.95, 2) / 2)[:, None]
    coi = fourier / np.sqrt(2) * dt * np.r_[np.arange(1, (N + 1) // 2 + 1), np.arange(N // 2, 0, -1)][:N]
    sel = (periods >= BAND[0]) & (periods <= BAND[1]); Cd = 0.776
    bavg = dj * dt / Cd * np.sum(power[sel] / scales[sel, None], axis=0)
    Savg = 1 / np.sum(1 / scales[sel]); na = sel.sum(); Pavg = Savg * np.sum(Pk[sel] / scales[sel])
    Smid = np.sqrt(scales[sel][0] * scales[sel][-1])  # geometric midpoint of the band scales (Torrence and Compo eq. 28)
    dof = 2 * na * Savg / Smid * np.sqrt(1 + (na * dj / 0.6) ** 2); sigb = dj * dt / Cd / Savg * Pavg * chi2.ppf(0.95, dof) / dof
    return dict(power=power, periods=periods, sig95=sig95, coi=coi, bavg=bavg, sigb=sigb, a1=a1)
