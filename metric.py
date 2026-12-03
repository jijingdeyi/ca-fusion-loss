import numpy as np
from numpy.typing import NDArray
from scipy.signal import convolve2d
from Qabf import get_Qabf
import math
import torch
from pytorch_msssim import ssim


def EN_function(image_array):
    histogram, _bins = np.histogram(image_array, bins=256, range=(0, 255))
    histogram = histogram / float(np.sum(histogram))
    return -np.sum(histogram * np.log2(histogram + 1e-7))


def SD_function(image_array):
    m, n = image_array.shape
    u = np.mean(image_array)
    SD = np.sqrt(np.sum(np.sum((image_array - u) ** 2)) / (m * n))
    return SD


def fspecial_gaussian(shape: tuple[int, int], sigma: float) -> NDArray[np.float64]:
    m, n = [(ss - 1) // 2 for ss in shape]
    y, x = np.ogrid[-m:m+1, -n:n+1]
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    denom = 2.0 * float(sigma) * float(sigma)
    h = np.exp(-(x * x + y * y) / denom)
    h[h < np.finfo(h.dtype).eps * h.max()] = 0.0
    h /= h.sum()
    return h


def vifp_mscale(ref, dist):
    sigma_nsq = 2
    num = 0
    den = 0
    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        win = fspecial_gaussian((N, N), N / 5)

        if scale > 1:
            ref = convolve2d(ref, win, mode="valid")
            dist = convolve2d(dist, win, mode="valid")
            ref = ref[::2, ::2]
            dist = dist[::2, ::2]

        mu1 = convolve2d(ref, win, mode="valid")
        mu2 = convolve2d(dist, win, mode="valid")
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = convolve2d(ref * ref, win, mode="valid") - mu1_sq
        sigma2_sq = convolve2d(dist * dist, win, mode="valid") - mu2_sq
        sigma12 = convolve2d(ref * dist, win, mode="valid") - mu1_mu2
        sigma1_sq[sigma1_sq < 0] = 0
        sigma2_sq[sigma2_sq < 0] = 0

        g = sigma12 / (sigma1_sq + 1e-10)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < 1e-10] = 0
        sv_sq[sigma1_sq < 1e-10] = sigma2_sq[sigma1_sq < 1e-10]
        sigma1_sq[sigma1_sq < 1e-10] = 0

        g[sigma2_sq < 1e-10] = 0
        sv_sq[sigma2_sq < 1e-10] = 0

        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0
        sv_sq[sv_sq <= 1e-10] = 1e-10

        num += np.sum(np.log10(1 + g**2 * sigma1_sq / (sv_sq + sigma_nsq)))
        den += np.sum(np.log10(1 + sigma1_sq / sigma_nsq))
    vifp = num / den
    return vifp


def VIF_function(A, B, F):
    VIF = vifp_mscale(A, F) + vifp_mscale(B, F)
    return VIF


def _safe_corr(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()

    # Guard a near-zero variance.
    x_var = np.sum(xm * xm)
    y_var = np.sum(ym * ym)
    denom = np.sqrt(max(x_var, 0.0) * max(y_var, 0.0)) + eps

    r = float(np.sum(xm * ym) / denom)
    # Clip a correlation that drifted slightly outside [-1, 1].
    return float(np.clip(r, -1.0, 1.0))

def CC_function(A, B, F) -> float:
    rAF = _safe_corr(A, F)
    rBF = _safe_corr(B, F)
    # Average the two correlations as a Python float.
    return float(0.5 * (rAF + rBF))

def SCD_function(A, B, F) -> float:
    # r = corr2(F - B, A) + corr2(F - A, B)
    r1 = _safe_corr(np.asarray(F, np.float64) - np.asarray(B, np.float64), A)
    r2 = _safe_corr(np.asarray(F, np.float64) - np.asarray(A, np.float64), B)
    return float(r1 + r2)


def Qabf_function(A, B, F):
    return get_Qabf(A, B, F)


def Hab(im1, im2, gray_level, use_nats=True):
    """Mutual information of two images. use_nats selects natural log, otherwise log2."""
    im1 = np.clip(np.asarray(im1, dtype=np.int32), 0, gray_level - 1)
    im2 = np.clip(np.asarray(im2, dtype=np.int32), 0, gray_level - 1)
    log_fn = np.log if use_nats else lambda p: math.log2(p)
    N = gray_level
    idx = im1.ravel() * N + im2.ravel()
    h = np.bincount(idx, minlength=N * N).reshape(N, N).astype(np.float64)
    h = h / np.sum(h)
    im1_marg = np.sum(h, axis=0)
    im2_marg = np.sum(h, axis=1)
    H_x = 0.0
    H_y = 0.0
    for i in range(N):
        if im1_marg[i] != 0:
            H_x = H_x + im1_marg[i] * log_fn(im1_marg[i])
    for i in range(N):
        if im2_marg[i] != 0:
            H_y = H_y + im2_marg[i] * log_fn(im2_marg[i])
    H_xy = 0.0
    for i in range(N):
        for j in range(N):
            if h[i, j] != 0:
                H_xy = H_xy + h[i, j] * log_fn(h[i, j])
    MI = H_xy - H_x - H_y
    return float(MI)


def MI_function(A, B, F, gray_level=256, use_nats=True):
    """Fusion MI: MI(A, F) + MI(B, F). use_nats selects the natural logarithm."""
    MIA = Hab(A, F, gray_level, use_nats=use_nats)
    MIB = Hab(B, F, gray_level, use_nats=use_nats)
    return MIA + MIB


def AG_function(image):
    width = image.shape[1]
    width = width - 1
    height = image.shape[0]
    height = height - 1
    tmp = 0.0
    [grady, gradx] = np.gradient(image)
    s = np.sqrt((np.square(gradx) + np.square(grady)) / 2)
    AG = np.sum(np.sum(s)) / (width * height)
    return AG


def SSIM_function(A, B, F):
    """Mean of SSIM(F, A) and SSIM(F, B). Images are H x W arrays in 0..255."""
    A_t = torch.tensor(A, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    B_t = torch.tensor(B, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    F_t = torch.tensor(F, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    ssim_A = ssim(A_t, F_t, data_range=255.0)
    ssim_B = ssim(B_t, F_t, data_range=255.0)
    return ((ssim_A + ssim_B) / 2).item()
