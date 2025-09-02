import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import lightkurve as lk
import pygyre as pg
from collections import defaultdict

# Debug-/Autoreload-Effekte abschalten, nur wenn IPython verfügbar ist
try:
    get_ipython().run_line_magic('autoreload', '0')
    get_ipython().run_line_magic('xmode', 'Plain')
except NameError:
    pass


# =========================
# STAR CONFIGS (füge weitere Stars analog hinzu)
# =========================
CONFIGS = {
    #Peakwanderung bei 2 niederfrequenten peaks erkennbar
    "KIC 8006161": {
        "kic_id": "KIC 8006161",
        "quarters": (2, 5, 6, 7, 9, 10, 11, 14),
        "fmin": 2950.0,
        "fmax": 4060.0,
        "filter_width": 0.81,
        "fit_ranges": [
            (2990, 2997),
            (3137, 3147),
            (3287, 3295),
            (3437.5, 3444.5),
            (3586.5, 3595),
            (3734.5, 3746),
            (3880, 3900),
            (4033, 4050),
        ],
        # Margins (µHz)
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 2.0,
        # Geometry / line widths
        "incl_deg": 47.90,
        "incl_err_upper": 42.10,
        "incl_err_lower": 46.90,
        "gamma_ratio": 1.2,
        # lX (blending) setup
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        # rotational splitting
        "fit_delta_f": True,
        "delta_f_start_global": 0.5003,
        "delta_f_mode": "global",   # "gyre"  oder "global"
        # Shift polynomial
        "shift_nu_ref": 3525.0,
        "shift_coeffs": [2.339706e+01, -1.558227e+01, -2.812758e+01, 4.099729e+02],
        # GYRE summary path
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC8006161_summary_AMP.h5",
    },

    #Peakwanderung erkennbar, allerdings l=6 bei manchen der peaks gar nicht erkennbar
    "KIC 5184732": {
        "kic_id": "KIC 5184732",
        "quarters": (2, 7, 8, 9, 10, 11, 14, 15),
        "fmin": 1750.0,
        "fmax": 2450.0,
        "filter_width": 0.81,
        "fit_ranges": [
            (1794, 1805),
            (1890, 1900),
            (1985, 1997),
            (2082, 2093),
            (2178, 2189),
            (2274, 2285),
            (2370, 2380)
        ],
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 4.0,
        "incl_deg": 56.19,
        "incl_err_upper": 33.81,
        "incl_err_lower": 51.19,
        "gamma_ratio": 1.2,
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        "fit_delta_f": False,
        "delta_f_start_global": 0.62,
        "delta_f_mode": "gyre",   # "gyre"  oder "global"
        "shift_nu_ref": 1925.0,
        "shift_coeffs": [1.540873e+01, -1.268502e+01, -9.276104e+00, -7.147085e+01],
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC5184732_summary.h5",
    },

    #schöne ergebnisse für höherfrequenige peaks
    "KIC 3656476": {
        "kic_id": "KIC 3656476",
        "quarters": (1,5,8,11,15),
        "fmin": 1600,
        "fmax": 2200.0,
        "filter_width": 0.81,
        "fit_ranges": [
            (1662, 1672),
            (1757, 1763),
            (1851, 1857),
            (1945, 1950),
            (2038.5, 2043.5),
            (2130, 2138)
        ],
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 4.0,
        "incl_deg": 48.54,
        "incl_err_upper": 41.46,
        "incl_err_lower": 38.54,
        "gamma_ratio": 1.2,
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        "fit_delta_f": False,
        "delta_f_start_global": 0.3559,
        "delta_f_mode": "gyre",   # "gyre"  oder "global"
        "shift_nu_ref": 1935.0,
        "shift_coeffs": [1.891741e+01, -1.780218e+01, -3.325885e+01, 2.917747e+02],
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC3656476_summary.h5",
    },

    #l=6 liegt überall zu weit links von den l=1 peaks => nicht brauchbar
    "KIC 7680114": {
        "kic_id": "KIC 7680114",
        "quarters": (2,5,9,11,14,15),
        "fmin": 1400,
        "fmax": 1900.0,
        "filter_width": 0.81,
        "fit_ranges": [
            (1427, 1435),
            (1512, 1519),
            (1597, 1606),
            (1683, 1691),
            (1767, 1776),
            (1853, 1861.5)
        ],
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 4.0,
        "incl_deg": 47.10,
        "incl_err_upper": 42.90,
        "incl_err_lower": 42.10,
        "gamma_ratio": 1.2,
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        "fit_delta_f": False,
        "delta_f_start_global": 0.4605,
        "delta_f_mode": "gyre",   # "gyre"  oder "global"
        "shift_nu_ref": 1715,
        "shift_coeffs": [-3.576243e+01, -6.801277e+01, -3.347910e+01, 1.494769e+01],
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC7680114_summary.h5",
    },

    # l=6 peaks gut erkennbar
    "KIC 6603624": {
        "kic_id": "KIC 6603624",
        "quarters": (1,5,6,7,8,9,10,11,15),
        "fmin": 1900,
        "fmax": 2670.0,
        "filter_width": 0.81,
        "fit_ranges": [
            (1973.5, 1983),
            (2083, 2092.5),
            (2193, 2203),
            (2305, 2313),
            (2415, 2423),
            (2526, 2533),
            (2635, 2646)
        ],
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 3.0,
        "incl_deg": 50.16,
        "incl_err_upper": 39.84,
        "incl_err_lower": 45.16,
        "gamma_ratio": 1.2,
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        "fit_delta_f": False,
        "delta_f_start_global": 0.3281,
        "delta_f_mode": "gyre",   # "gyre"  oder "global"
        "shift_nu_ref": 2385,
        "shift_coeffs": [-3.696100e+00, -3.864888e+01, -3.050959e+01, 1.784969e+02],
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC6603624_summary_detailed.h5",
    },
}

# ======= Wähle den aktiven Stern hier =======
ACTIVE = "KIC 8006161"
CFG = CONFIGS[ACTIVE]

# =========================
# PLOT-SCHALTER
# =========================
PLOT_DATA = True
PLOT_SYMM_TOTAL = True
PLOT_SYMM_LX = True
PLOT_SYMM_L1_COMPONENTS = True
PLOT_ASYM_TOTAL = True
PLOT_ASYM_LX = True
PLOT_ASYM_L1_COMPONENTS = True
PLOT_START_MARKERS = True

# ====== ASYM-MODELL-OPTIONEN ======
# So nah wie möglich am Paper: B^2 im Zähler, KEIN konstanter Offset.
ASYM_USE_CONST_BACKGROUND = False   # auf True setzen, wenn du einen konstanten C-Term mitfitten willst

# Farben/Stile
COLOR_DATA = 'black'
COLOR_SYMM_TOTAL = 'blue'
COLOR_SYMM_LX = 'red'
COLOR_SYMM_L1 = 'darkgreen'
COLOR_ASYM_TOTAL = 'C3'
COLOR_ASYM_LX = 'C5'
COLOR_ASYM_L1 = 'C4'
LINE_ASYM = (0, (5, 2))  # gestrichelt für asym


# ---------------- HILFSFUNKTIONEN ----------------
def l1_amplitude_visibility(i_deg):
    i_deg = float(np.clip(i_deg, 0.0, 90.0))
    i_rad = np.radians(i_deg)
    vis_m1 = 0.5 * np.sin(i_rad)**2
    vis_0  = np.cos(i_rad)**2
    return np.array([vis_m1, vis_0, vis_m1]) / (vis_0 + 2 * vis_m1)

def compute_l1_amplitude_bounds(i_deg, err_lower, err_upper, A_total, scale_lower=0.9, scale_upper=1.1):
    i_low  = max(0.0, i_deg - max(0.0, err_lower))
    i_high = min(90.0, i_deg + max(0.0, err_upper))
    vis_low  = l1_amplitude_visibility(i_low)
    vis_high = l1_amplitude_visibility(i_high)
    A0_min = A_total * min(vis_low[1], vis_high[1]) * scale_lower
    A0_max = A_total * max(vis_low[1], vis_high[1]) * scale_upper
    As_min = A_total * min(vis_low[0], vis_high[0]) * scale_lower
    As_max = A_total * max(vis_low[0], vis_high[0]) * scale_upper
    return (A0_min, A0_max), (As_min, As_max)

def lorentzian(f, A, f0, Gamma):
    return A / (1.0 + (2 * (f - f0) / Gamma)**2)

def choose_delta_f(f_plus, f_minus, delta_f_global, mode="gyre"):
    """
    mode="gyre":  nutze GYRE (m=±1) wenn vorhanden, sonst fallback auf global
    mode="global": ignoriere GYRE und nutze immer delta_f_global
    """
    mode = (mode or "gyre").lower()
    if mode == "global":
        return float(delta_f_global)
    # "gyre" (Default): wie bisher, aber sauber gekapselt
    if np.isfinite(f_plus) and np.isfinite(f_minus):
        return abs(0.5 * (f_plus - f_minus))
    return float(delta_f_global)

# ---------- ASYM-PROFILE ----------
# Nigam & Kosovichev (1998) exakt: (A(1+αx)^2 + α^2)/(1+x^2) [+ C]
def asym_profile_nk98(f, H, f0, Gamma, alpha, C=0.0):
    x = 2.0 * (f/(2*np.pi) - f0/(2*np.pi)) / (Gamma/(2*np.pi))
    return (H * (1.0 + alpha * x)**2 + alpha**2) / (1.0 + x**2) + C

def combined_model(f, A0, As, f0_l1, delta_f, Gamma_l1,
                   A6, f0_lx, Gamma_lx):
    l1 = (A0 * lorentzian(f, 1, f0_l1, Gamma_l1) +
          As * lorentzian(f, 1, f0_l1 - delta_f, Gamma_l1) +
          As * lorentzian(f, 1, f0_l1 + delta_f, Gamma_l1))
    lx = lorentzian(f, A6, f0_lx, Gamma_lx)
    return l1 + lx

def make_combined_model_fixed(delta_f_fixed):
    def model(f, A0, As, f0_l1, Gamma_l1, A6, f0_lx, Gamma_lx):
        l1 = (A0 * lorentzian(f, 1, f0_l1, Gamma_l1) +
              As * lorentzian(f, 1, f0_l1 - delta_f_fixed, Gamma_l1) +
              As * lorentzian(f, 1, f0_l1 + delta_f_fixed, Gamma_l1))
        lx = lorentzian(f, A6, f0_lx, Gamma_lx)
        return l1 + lx
    return model

# --- Reparametrisierung: (A_tot, i) -> (A0, As) über Sichtbarkeiten ---
def amps_from_Atot_i(A_tot, i_deg):
    vis = l1_amplitude_visibility(i_deg)  # -> [vis_m1, vis_0, vis_m1], sum=1
    A0 = A_tot * vis[1]
    As = A_tot * vis[0]  # je Seitenkomponente
    return A0, As

# l=1 asymmetrisch (m=-1,0,+1) mit (A_tot, i) als Param.
# Optionaler C-Term NUR im m=0-Zweig (kompatibel zu deinem bisherigen Verhalten).
def l1_asym_total(f, A_tot, i_deg, f0_l1, delta_f, Gamma_l1, alpha, *C_param):
    C_l1 = (C_param[0] if (len(C_param) == 1) else 0.0)
    A0, As = amps_from_Atot_i(A_tot, i_deg)
    p_m_1 = asym_profile_nk98(f, As, f0_l1 - delta_f, Gamma_l1, alpha, 0.0)
    p_m0  = asym_profile_nk98(f, A0, f0_l1,             Gamma_l1, alpha, C_l1)
    p_m1  = asym_profile_nk98(f, As, f0_l1 + delta_f,   Gamma_l1, alpha, 0.0)
    return p_m_1 + p_m0 + p_m1

# l=1 (reparam) + l=6 asymmetrisch (eigener alpha_lx). Optionale C-Terme:
#   - 1 C => C_l1 (nur m=0 bei l=1), C_lx=0
#   - 2 C => (C_l1, C_lx)
def l1_lx_asym_total(f,
                     A_tot, i_deg, f0_l1, delta_f, Gamma_l1, alpha_l1,
                     A6, f0_lx, Gamma_lx, alpha_lx,
                     *C_params):
    if len(C_params) == 2:
        C_l1, C_lx = C_params
    elif len(C_params) == 1:
        C_l1, C_lx = C_params[0], 0.0
    else:
        C_l1 = 0.0
        C_lx = 0.0

    A0, As = amps_from_Atot_i(A_tot, i_deg)
    p_m_1 = asym_profile_nk98(f, As, f0_l1 - delta_f, Gamma_l1, alpha_l1, 0.0)
    p_m0  = asym_profile_nk98(f, A0, f0_l1,             Gamma_l1, alpha_l1, C_l1)
    p_m1  = asym_profile_nk98(f, As, f0_l1 + delta_f,   Gamma_l1, alpha_l1, 0.0)
    p_lx  = asym_profile_nk98(f, A6, f0_lx, Gamma_lx, alpha_lx, C_lx)
    return p_m_1 + p_m0 + p_m1 + p_lx

def draw_vertical_glow(ax, x0, half_width, color, center_alpha=0.45, edge_alpha=0.10, steps=80, power=1.5, zorder=0):
    if half_width <= 0 or steps <= 0:
        return
    for side in (-1, 1):
        for i in range(steps):
            inner = (i) / steps * half_width
            outer = (i + 1) / steps * half_width
            t = (1.0 - inner / half_width)
            alpha = edge_alpha + (center_alpha - edge_alpha) * (t ** power)
            ax.axvspan(x0 + side * outer, x0 + side * inner,
                       color=color, alpha=alpha, lw=0, zorder=zorder)

# --- Shift für aktiven Stern ---
def shift_delta(nu):
    nu_ref = CFG["shift_nu_ref"]
    c0, c1, c2, c3 = CFG["shift_coeffs"]
    x = (nu - nu_ref) / nu_ref
    return (c0 + c1*x + c2*x**2 + c3*x**3)

def apply_shift(nu):
    return nu + shift_delta(nu)

# ---------------- THEORIE inkl. n_p einlesen & sortieren ----------------
def build_freq_and_n_dict(table):
    has_m  = ('m'   in table.colnames)
    has_np = ('n_p' in table.colnames)
    d = defaultdict(lambda: defaultdict(list))  # d[l][m] -> list of (n_p, f)
    for r in table:
        l = int(r['l'])
        m = int(r['m']) if has_m else 0
        f = float(r['freq'].real)
        if has_np and np.isfinite(r['n_p'].real):
            np_ord = float(r['n_p'].real)
        else:
            np_ord = np.nan
        d[l][m].append((np_ord, f))
    freqs_by_lm = {}
    n_by_lm = {}
    for l, m_map in d.items():
        freqs_by_lm[l] = {}
        n_by_lm[l] = {}
        for m, pairs in m_map.items():
            if any(np.isfinite(p[0]) for p in pairs):
                pairs_sorted = sorted(pairs, key=lambda t: (np.inf if not np.isfinite(t[0]) else t[0], t[1]))
            else:
                pairs_sorted = sorted(pairs, key=lambda t: t[1])
            freqs_by_lm[l][m] = np.array([f for (_, f) in pairs_sorted], dtype=float)
            n_by_lm[l][m]     = np.array([np_ord for (np_ord, _) in pairs_sorted], dtype=float)
    return freqs_by_lm, n_by_lm

# =======================
# VORBEREITUNG
# =======================
fit_ranges = CFG["fit_ranges"]
FREQ_MARGIN_L1 = CFG["freq_margin_l1"]
FREQ_MARGIN_LX = CFG["freq_margin_lx"]

# GYRE-Output lesen
s = pg.read_output(CFG["gyre_summary_path"])
freq_by_lm_raw, n_by_lm_raw = build_freq_and_n_dict(s)

# Welche l,m sind da?
for l in sorted(freq_by_lm_raw):
    ms = sorted(freq_by_lm_raw[l])
    counts = [len(freq_by_lm_raw[l][m]) for m in ms]
    print(f"l={l}: m -> {ms}, counts -> {counts}")

included_l = [0, 1, 2, 3]
if CFG["include_lx"]:
    included_l.append(CFG["lx_degree"])

# Verschobene Theorie-Frequenzen (und die zugehörigen n_p) innerhalb des Beobachtungsfensters
fmin, fmax = CFG["fmin"], CFG["fmax"]
freq_by_lm_shifted = {}
n_by_lm_shifted = {}
for l, m_map in freq_by_lm_raw.items():
    if l not in included_l:
        continue
    freq_by_lm_shifted[l] = {}
    n_by_lm_shifted[l] = {}
    for m, freqs in m_map.items():
        shifted = apply_shift(freqs)
        n_vals  = n_by_lm_raw[l][m]
        mask = (shifted >= fmin) & (shifted <= fmax)
        freq_by_lm_shifted[l][m] = shifted[mask]
        n_by_lm_shifted[l][m]     = n_vals[mask]

# Helper: Startewerte und n_p pro Fenster
def pick_starts_and_n_for_windows(shifted_array, shifted_n, windows, name, tol, soft=False):
    starts = []
    nvals  = []
    for (lo, hi) in windows:
        mid = 0.5*(lo+hi)
        in_win = (shifted_array >= lo) & (shifted_array <= hi)
        cand_f = shifted_array[in_win]
        cand_n = shifted_n[in_win]
        if cand_f.size == 0:
            in_pad = (shifted_array >= lo - tol) & (shifted_array <= hi + tol)
            cand_f = shifted_array[in_pad]
            cand_n = shifted_n[in_pad]
        if cand_f.size == 0:
            if soft:
                starts.append(np.nan)
                nvals.append(np.nan)
                continue
            else:
                raise ValueError(f"Keine Startfrequenz für {name} im Fenster [{lo},{hi}] µHz gefunden.")
        idx = np.argmin(np.abs(cand_f - mid))
        starts.append(cand_f[idx])
        nvals.append(cand_n[idx] if np.isfinite(cand_n[idx]) else np.nan)
    return np.array(starts, float), np.array(nvals, float)

# Prüfen l=1 m=-1,0,+1
missing = []
for m_need in (-1,0,1):
    if 1 not in freq_by_lm_shifted or m_need not in freq_by_lm_shifted[1] or freq_by_lm_shifted[1][m_need].size == 0:
        missing.append(m_need)
if missing:
    raise ValueError(f"Für l=1 fehlen m={missing} Frequenzen im Analysefenster.")

# lX vorhanden?
lx_deg = CFG["lx_degree"]
lx_available = CFG["include_lx"] and (lx_deg in freq_by_lm_shifted) and (0 in freq_by_lm_shifted[lx_deg]) and (freq_by_lm_shifted[lx_deg][0].size > 0)
if not lx_available:
    print(f"⚠️ Hinweis: l={lx_deg} nicht verwertbar → es wird l=1-only gefittet.")

# Startfrequenzen UND n_p ermitteln
start_freqs_l1_m0,    n_values_l1 = pick_starts_and_n_for_windows(freq_by_lm_shifted[1][0],  n_by_lm_shifted[1][0],  fit_ranges, "l=1, m=0",  tol=FREQ_MARGIN_L1, soft=False)
start_freqs_l1_mplus, _            = pick_starts_and_n_for_windows(freq_by_lm_shifted[1][1],  n_by_lm_shifted[1][1],  fit_ranges, "l=1, m=+1", tol=FREQ_MARGIN_L1, soft=False)
start_freqs_l1_mmin,  _            = pick_starts_and_n_for_windows(freq_by_lm_shifted[1][-1], n_by_lm_shifted[1][-1], fit_ranges, "l=1, m=-1", tol=FREQ_MARGIN_L1, soft=False)

if lx_available:
    start_freqs_lx, n_values_lx = pick_starts_and_n_for_windows(
        freq_by_lm_shifted[lx_deg][0], n_by_lm_shifted[lx_deg][0],
        fit_ranges, f"l={lx_deg}, m=0", tol=FREQ_MARGIN_LX, soft=True
    )
else:
    start_freqs_lx = np.full(len(fit_ranges), np.nan)
    n_values_lx    = np.full(len(fit_ranges), np.nan)

# Fallback für lX Start
if lx_available:
    lx_all_f = freq_by_lm_shifted[lx_deg][0]
    lx_all_n = n_by_lm_shifted[lx_deg][0]
    win_mids = np.array([0.5*(lo+hi) for (lo,hi) in fit_ranges], float)
    if lx_all_f.size > 0:
        for k in range(len(start_freqs_lx)):
            if not np.isfinite(start_freqs_lx[k]):
                idx = np.argmin(np.abs(lx_all_f - win_mids[k]))
                start_freqs_lx[k] = lx_all_f[idx]
                n_values_lx[k]    = lx_all_n[idx] if np.isfinite(lx_all_n[idx]) else np.nan

print(f"Anzahl Fenster: {len(fit_ranges)}, l=1 Starts m(-/0/+): "
      f"{len(start_freqs_l1_mmin)}/{len(start_freqs_l1_m0)}/{len(start_freqs_l1_mplus)}, "
      f"l{lx_deg} Starts: {len(start_freqs_lx)}")

# =======================
# DATEN LADEN (Kepler)
# =======================
from astroquery.exceptions import RemoteServiceError
import glob, os, re

print("Lade Lichtkurve...")
try:
    search_result = lk.search_lightcurve(
        CFG["kic_id"],
        cadence="short",
        author="Kepler",
        quarter=CFG["quarters"]
    )
    lc = search_result.download_all().stitch().remove_outliers().flatten().normalize().remove_nans()
    print("Lichtkurve von MAST geladen")
except RemoteServiceError as e:
    print("⚠️ MAST/ASTROQUERY-Fehler erkannt:", e)
    print("→ Weiche auf lokale FITS-Dateien aus (Fallback).")
    fallback_dir = r"C:\Users\vince\.lightkurve\cache\mastDownload\Kepler"
    kic_num = re.sub(r"\D", "", str(CFG["kic_id"]))
    kplr_prefix = "kplr" + str(kic_num).zfill(9)
    files = sorted(glob.glob(os.path.join(fallback_dir, "**", "*slc.fits*"), recursive=True))
    files = [f for f in files if kplr_prefix in f]
    if not files:
        raise RuntimeError(
            "Kein Fallback möglich: Keine passenden Short-Cadence-FITS im Lightkurve-Cache gefunden.\n"
            f"Gesuchter Ordner: {fallback_dir}\n"
            f"Gesuchtes Präfix: {kplr_prefix} (KIC {kic_num})\n"
            "Lege dort die SLC-Dateien ab oder lade sie später erneut."
        )
    print(f"👉 Lade {len(files)} lokale Short-Cadence-FITS aus Cache (KIC {kic_num}).")
    lcs = []
    for f in files:
        try:
            lcs.append(lk.read(f))
        except Exception:
            pass
    if not lcs:
        raise RuntimeError("Lokale Short-Cadence-FITS gefunden, aber konnten nicht gelesen werden.")
    lc = lk.LightCurveCollection(lcs).stitch().remove_outliers().flatten().normalize().remove_nans()

pc = lc.to_periodogram(
    normalization="psd",
    minimum_frequency=CFG["fmin"],
    maximum_frequency=CFG["fmax"],
    oversample_factor=7
)
smoothed = pc.flatten().smooth(method="boxkernel", filter_width=CFG["filter_width"])
frequency = smoothed.frequency.value
power = smoothed.power - 1

# =======================
# FIT & PLOT
# =======================
FIT_DELTA_F = CFG["fit_delta_f"]
delta_f_start_global = CFG["delta_f_start_global"]

INCLINATION = CFG["incl_deg"]
INCL_ERR_LOWER = CFG["incl_err_lower"]
INCL_ERR_UPPER = CFG["incl_err_upper"]
GAMMA_RATIO = CFG["gamma_ratio"]

A_lx_start = CFG["A_lx_start"]
A_lx_upper = CFG["A_lx_upper"]
GAMMA_LX_START = CFG["gamma_lx_start"]
GAMMA_LX_LIMITS = CFG["gamma_lx_limits"]

# --- Hilfsfunktion: l=1-Beschriftungen + i-Text ----
def annotate_l1_labels(ax,
                       centers,                  # dict: {'m-1': f_c, 'm0': f_c, 'm+1': f_c}
                       comp_funcs,               # dict: {'m-1': callable, 'm0': callable, 'm+1': callable}
                       n_val,
                       label_color='black',
                       dy=(0.25, 0.15, 0.05),    # vertikale Offsets für (n, l, m)
                       incl_texts=None,          # (i_sym_text, i_asym_text) oder None
                       incl_offset=(-0.40, -0.55), # vertikale Offsets für i_sym / i_asym relativ zur m0-Höhe
                       fontsize_main=12,
                       fontsize_incl=14):
    """
    Platziert die Texte über den *jeweiligen Komponenten*-Kurven.
    centers:     zentrale Frequenzen pro m
    comp_funcs:  Funktionen, die y(f) der jeweiligen Komponente liefern
    """
    order = [("m-1", "m=-1"), ("m0", "m=0"), ("m+1", "m=+1")]
    dy1, dy2, dy3 = dy

    for key, m_label in order:
        f_c = centers[key]
        y_c = float(comp_funcs[key](np.array([f_c]))[0])
        # n, l=1, m
        #ax.text(f_c, y_c + dy1, f"n={int(n_val) if np.isfinite(n_val) else '—'}",
        #        ha='center', fontsize=fontsize_main, color=label_color)
        #ax.text(f_c, y_c + dy2, "l=1", ha='center', fontsize=fontsize_main, color=label_color)
        ax.text(f_c, y_c + dy3, m_label, ha='center', fontsize=fontsize_main, color=label_color)

    # Inklinationstexte (immer auf feste Höhe)
    if incl_texts is not None:
        f0 = centers["m0"]
        i_sym_text, i_asym_text = incl_texts
        fixed_y = -0.2  # <<< HIER feste Position einstellen
        ax.text(f0, fixed_y,        i_sym_text,  ha='center', fontsize=fontsize_incl, color='purple')
        ax.text(f0, fixed_y - 0.15, i_asym_text, ha='center', fontsize=fontsize_incl, color='purple')



print("🔧 Starte Fitting-Prozess...\n")
plt.figure(figsize=(12, 6))
ax = plt.gca()

if PLOT_DATA:
    ax.plot(frequency, power, alpha=0.6, color=COLOR_DATA, label='Data')
    
# =======================
# AIC/BIC: Sammler
# =======================
compare_rows = []  # pro Fenster: Metriken für sym vs. asym
AIC_tot = {"sym": 0.0, "asym": 0.0}
BIC_tot = {"sym": 0.0, "asym": 0.0}
K_tot   = {"sym": 0,   "asym": 0}
N_tot   = 0            # Gesamt-N nur über Fenster, in denen BEIDE Fits vorhanden sind


for i, (fit_range, f0_l1_start, f_l1_plus_start, f_l1_min_start, f0_lx_start, n1, n6) in enumerate(
    zip(fit_ranges, start_freqs_l1_m0, start_freqs_l1_mplus, start_freqs_l1_mmin, start_freqs_lx, n_values_l1, n_values_lx)
):
    fit_min, fit_max = fit_range
    use_lx_here = (lx_available and np.isfinite(f0_lx_start) and (fit_min <= f0_lx_start <= fit_max))
    mask = (frequency >= fit_min) & (frequency <= fit_max)
    freq_cut = frequency[mask]
    power_cut = power[mask]

    if freq_cut.size < 3:
        print(f"⚠️ Zu wenige Punkte im Fenster {fit_range}, überspringe.")
        continue

    # pro Fenster definieren, damit Labels/AIC sicher sind
    i_sym_deg = np.nan
    popt_asym = None

    DELTA_F_MODE = CFG.get("delta_f_mode", "gyre")
    delta_f_start = choose_delta_f(
        f_l1_plus_start, f_l1_min_start, delta_f_start_global, mode=DELTA_F_MODE
    )

    max_power = np.max(power_cut) if np.max(power_cut) > 0 else 1e-6
    A_total = max_power
    vis_l1 = l1_amplitude_visibility(INCLINATION)

    # FWHM → Gamma-Schätzung
    half_max = 0.5 * max_power
    above_half = power_cut > half_max
    fwhm = (freq_cut[above_half][-1] - freq_cut[above_half][0]) if np.any(above_half) else 1.0
    Gamma_l1_start = fwhm / GAMMA_RATIO
    Gamma_l1_min = max(0.05, Gamma_l1_start * 0.5)
    Gamma_l1_max = Gamma_l1_start * 1.5

    # Startamplituden
    A0_start = (A_total * vis_l1[1]) / GAMMA_RATIO
    As_start = (A_total * vis_l1[0]) / GAMMA_RATIO

    # ---------------------------------------------
    # (1) SYMMETRISCHER FIT (dein bisheriger)
    # ---------------------------------------------
    popt_sym = None
    for retry in range(5):
        factor_lower = 1.0 - 0.05 * retry
        factor_upper = 1.0 + 0.05 * retry
        a0_bounds, as_bounds = compute_l1_amplitude_bounds(
            INCLINATION, INCL_ERR_LOWER, INCL_ERR_UPPER, A_total,
            scale_lower=factor_lower / GAMMA_RATIO,
            scale_upper=factor_upper / GAMMA_RATIO
        )

        if FIT_DELTA_F:
            if use_lx_here:
                p0 = [A0_start, As_start, f0_l1_start, delta_f_start, Gamma_l1_start,
                      A_lx_start * max_power, f0_lx_start, GAMMA_LX_START]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, 0.15, Gamma_l1_min,
                                0.0, f0_lx_start - FREQ_MARGIN_LX, GAMMA_LX_LIMITS[0]]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, 2.0,  Gamma_l1_max,
                                A_lx_upper * max_power, f0_lx_start + FREQ_MARGIN_LX, GAMMA_LX_LIMITS[1]]
                model_sym = combined_model
            else:
                def model_sym(f, A0, As, f0_l1, delta_f, Gamma_l1):
                    return (A0 * lorentzian(f, 1, f0_l1, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 - delta_f, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 + delta_f, Gamma_l1))
                p0 = [A0_start, As_start, f0_l1_start, delta_f_start, Gamma_l1_start]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, 0.15, Gamma_l1_min]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, 2.0,  Gamma_l1_max]
        else:
            if use_lx_here:
                model_sym = make_combined_model_fixed(delta_f_start)
                p0 = [A0_start, As_start, f0_l1_start, Gamma_l1_start,
                      A_lx_start * max_power, f0_lx_start, GAMMA_LX_START]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, Gamma_l1_min,
                                0.0, f0_lx_start - FREQ_MARGIN_LX, GAMMA_LX_LIMITS[0]]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, Gamma_l1_max,
                                A_lx_upper * max_power, f0_lx_start + FREQ_MARGIN_LX, GAMMA_LX_LIMITS[1]]
            else:
                def model_sym(f, A0, As, f0_l1, Gamma_l1):
                    return (A0 * lorentzian(f, 1, f0_l1, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 - delta_f_start, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 + delta_f_start, Gamma_l1))
                p0 = [A0_start, As_start, f0_l1_start, Gamma_l1_start]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, Gamma_l1_min]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, Gamma_l1_max]

        try:
            popt_sym, _ = curve_fit(model_sym, freq_cut, power_cut, p0=p0, bounds=(bounds_lower, bounds_upper), maxfev=50000)
            break
        except RuntimeError:
            print(f"❌ Sym-Fit fehlgeschlagen im Fenster {fit_range} (Versuch {retry+1})")

    # ---------------------------------------------
    # (2) ASYMMETRISCHER FIT – NK98 (reparam mit A_tot & i)
    # ---------------------------------------------
    popt_asym = None
    alpha_start = 0.0
    alpha_min, alpha_max = -1.0, 1.0
    
    # Startwerte für reparam:
    A_tot_start = (A0_start + 2.0 * As_start)  # Summe über alle drei l=1-Komponenten
    i0   = INCLINATION
    i_lo = max(0.0, INCLINATION - max(0.0, INCL_ERR_LOWER))
    i_hi = min(90.0, INCLINATION + max(0.0, INCL_ERR_UPPER))
    
    if use_lx_here:
        # ---- l=1(reparam) + l=6 asymmetrisch ----
        if ASYM_USE_CONST_BACKGROUND:
            # [A_tot, i_deg, f0_l1, df, G_l1, alpha_l1,  A6, f0_lx, G_lx, alpha_lx,  C_l1, C_lx]
            p0_asym = [
                A_tot_start, i0, f0_l1_start, delta_f_start, Gamma_l1_start, alpha_start,
                A_lx_start * max_power, f0_lx_start, GAMMA_LX_START, alpha_start,
                0.0, 0.0
            ]
            lower_asym = [
                0.0, i_lo, f0_l1_start - FREQ_MARGIN_L1, 0.05,  Gamma_l1_min, alpha_min,
                0.0, f0_lx_start - FREQ_MARGIN_LX, GAMMA_LX_LIMITS[0], alpha_min,
                -0.2 * max_power, -0.2 * max_power
            ]
            upper_asym = [
                A_total*2, i_hi, f0_l1_start + FREQ_MARGIN_L1, 2.5,  Gamma_l1_max, alpha_max,
                A_lx_upper * max_power, f0_lx_start + FREQ_MARGIN_LX, GAMMA_LX_LIMITS[1], alpha_max,
                0.5 * max_power, 0.5 * max_power
            ]
            try:
                popt_asym, _ = curve_fit(
                    l1_lx_asym_total, freq_cut, power_cut,
                    p0=p0_asym, bounds=(lower_asym, upper_asym), maxfev=90000
                )
            except RuntimeError:
                print(f"❌ Asym-Fit (NK98 l=1+l=6, reparam) fehlgeschlagen im Fenster {fit_range}")
        else:
            # Kein konstanter Offset
            # [A_tot, i_deg, f0_l1, df, G_l1, alpha_l1,  A6, f0_lx, G_lx, alpha_lx]
            p0_asym = [
                A_tot_start, i0, f0_l1_start, delta_f_start, Gamma_l1_start, alpha_start,
                A_lx_start * max_power, f0_lx_start, GAMMA_LX_START, alpha_start
            ]
            lower_asym = [
                0.0, i_lo, f0_l1_start - FREQ_MARGIN_L1, 0.05,  Gamma_l1_min, alpha_min,
                0.0, f0_lx_start - FREQ_MARGIN_LX, GAMMA_LX_LIMITS[0], alpha_min
            ]
            upper_asym = [
                A_total*2, i_hi, f0_l1_start + FREQ_MARGIN_L1, 2.5,  Gamma_l1_max, alpha_max,
                A_lx_upper * max_power, f0_lx_start + FREQ_MARGIN_LX, GAMMA_LX_LIMITS[1], alpha_max
            ]
            try:
                popt_asym, _ = curve_fit(
                    l1_lx_asym_total, freq_cut, power_cut,
                    p0=p0_asym, bounds=(lower_asym, upper_asym), maxfev=90000
                )
            except RuntimeError:
                print(f"❌ Asym-Fit (NK98 l=1+l=6, reparam) fehlgeschlagen im Fenster {fit_range}")
    
    else:
        # ---- nur l=1 asymmetrisch ----
        if ASYM_USE_CONST_BACKGROUND:
            # [A_tot, i_deg, f0_l1, df, G_l1, alpha_l1, C_l1]
            C0 = 0.0
            C_min = -0.2 * max_power
            C_max =  0.5 * max_power
            p0_asym = [A_tot_start, i0, f0_l1_start, delta_f_start, Gamma_l1_start, alpha_start, C0]
            lower_asym = [0.0, i_lo, f0_l1_start - FREQ_MARGIN_L1, 0.05,  Gamma_l1_min, alpha_min, C_min]
            upper_asym = [A_total*2, i_hi, f0_l1_start + FREQ_MARGIN_L1, 2.5,  Gamma_l1_max, alpha_max, C_max]
        else:
            # ohne C
            p0_asym = [A_tot_start, i0, f0_l1_start, delta_f_start, Gamma_l1_start, alpha_start]
            lower_asym = [0.0, i_lo, f0_l1_start - FREQ_MARGIN_L1, 0.05,  Gamma_l1_min, alpha_min]
            upper_asym = [A_total*2, i_hi, f0_l1_start + FREQ_MARGIN_L1, 2.5,  Gamma_l1_max, alpha_max]
    
        try:
            popt_asym, _ = curve_fit(
                l1_asym_total, freq_cut, power_cut,
                p0=p0_asym, bounds=(lower_asym, upper_asym), maxfev=70000
            )
        except RuntimeError:
            print(f"❌ Asym-Fit (NK98 l=1, reparam) fehlgeschlagen im Fenster {fit_range}")
    
    
    # ---------------------------------------------
    # PLOTTEN
    # ---------------------------------------------
    # SYMM – Gesamt + Komponenten
    if popt_sym is not None and PLOT_SYMM_TOTAL:
        if FIT_DELTA_F and use_lx_here and len(popt_sym) == 8:
            sym_total = combined_model(freq_cut, *popt_sym)
            ax.plot(freq_cut, sym_total, linewidth=2.2, color=COLOR_SYMM_TOTAL,
                    alpha=0.9, label='Sym total' if i == 0 else None)
            if PLOT_SYMM_LX:
                A_lx, f0_lx, Gamma_lx = popt_sym[5], popt_sym[6], popt_sym[7]
                lx_comp = lorentzian(freq_cut, A_lx, f0_lx, Gamma_lx)
                ax.plot(freq_cut, lx_comp, '--', color=COLOR_SYMM_LX, alpha=0.9,
                        label='l=6 (sym)' if i == 0 else None)
            if PLOT_SYMM_L1_COMPONENTS:
                A0, As, f0_fit_l1, delta_f_here, Gamma_l1 = popt_sym[:5]
                for shift, A, m_label in zip([-1, 0, 1], [As, A0, As], ["m=-1", "m=0", "m=+1"]):
                    f_shifted = f0_fit_l1 + shift * delta_f_here
                    profile = lorentzian(freq_cut, A, f_shifted, Gamma_l1)
                    ax.plot(freq_cut, profile, '--', linewidth=1.3, color=COLOR_SYMM_L1,
                            label='l=1 comp (sym)' if (i == 0 and shift == -1) else None)
        else:
            if FIT_DELTA_F:
                A0, As, f0_fit_l1, delta_f_here, Gamma_l1 = popt_sym[:5]
                off = 5
            else:
                if use_lx_here and len(popt_sym) == 7:
                    A0, As, f0_fit_l1, Gamma_l1 = popt_sym[:4]
                    delta_f_here = delta_f_start
                    off = 4
                else:
                    A0, As, f0_fit_l1, Gamma_l1 = popt_sym
                    delta_f_here = delta_f_start
                    off = 4
            l1_comp = (A0 * lorentzian(freq_cut, 1, f0_fit_l1, Gamma_l1) +
                       As * lorentzian(freq_cut, 1, f0_fit_l1 - delta_f_here, Gamma_l1) +
                       As * lorentzian(freq_cut, 1, f0_fit_l1 + delta_f_here, Gamma_l1))
            lx_comp = 0.0
            if use_lx_here and (len(popt_sym) >= off + 3):
                A_lx, f0_lx, Gamma_lx = popt_sym[off], popt_sym[off+1], popt_sym[off+2]
                lx_comp = lorentzian(freq_cut, A_lx, f0_lx, Gamma_lx)
                if PLOT_SYMM_LX:
                    ax.plot(freq_cut, lx_comp, '--', color=COLOR_SYMM_LX, alpha=0.9,
                            label='l=6 (sym)' if i == 0 else None)
            sym_total = l1_comp + (lx_comp if PLOT_SYMM_LX else 0.0)
            ax.plot(freq_cut, sym_total, linewidth=2.2, color=COLOR_SYMM_TOTAL,
                    alpha=0.9, label='Sym total' if i == 0 else None)

            if PLOT_SYMM_L1_COMPONENTS:
                for shift, A, m_label in zip([-1, 0, 1], [As, A0, As], ["m=-1", "m=0", "m=+1"]):
                    f_shifted = f0_fit_l1 + shift * delta_f_here
                    profile = lorentzian(freq_cut, A, f_shifted, Gamma_l1)
                    ax.plot(freq_cut, profile, '--', linewidth=1.3, color=COLOR_SYMM_L1,
                            label='l=1 comp (sym)' if (i == 0 and shift == -1) else None)

        # i_sym
        try:
            amp_ratio_sym = A0 / As if (popt_sym is not None and As > 0) else np.nan
            i_sym_deg = np.degrees(np.arctan(np.sqrt(2.0 / amp_ratio_sym))) if amp_ratio_sym > 0 else np.nan
        except Exception:
            i_sym_deg = np.nan
    
    #-----------------------------------
    # ASYM – Gesamt + Komponenten (reparam)
    if popt_asym is not None and PLOT_ASYM_TOTAL:
        if use_lx_here:
            asym_total = l1_lx_asym_total(freq_cut, *popt_asym)
            ax.plot(freq_cut, asym_total, linewidth=2.2, color=COLOR_ASYM_TOTAL,
                    alpha=0.9, linestyle=LINE_ASYM, label='Asym total (l=1+l=6)' if i == 0 else None)
    
            # Komponenten zeichnen
            if ASYM_USE_CONST_BACKGROUND:
                A_tot_fit, i_fit, f0a, dfa, Ga, al1, A6a, f0lx, Glx, al6, Cl1, Clx = popt_asym
            else:
                A_tot_fit, i_fit, f0a, dfa, Ga, al1, A6a, f0lx, Glx, al6 = popt_asym
                Cl1 = 0.0
                Clx = 0.0
    
            A0a, Asa = amps_from_Atot_i(A_tot_fit, i_fit)
    
            if PLOT_ASYM_L1_COMPONENTS:
                p_m_1 = asym_profile_nk98(freq_cut, Asa, f0a - dfa, Ga, al1, 0.0)
                p_m0  = asym_profile_nk98(freq_cut, A0a, f0a,       Ga, al1, Cl1)
                p_m1  = asym_profile_nk98(freq_cut, Asa, f0a + dfa, Ga, al1, 0.0)
                ax.plot(freq_cut, p_m_1, '--', linewidth=1.3, color=COLOR_ASYM_L1,
                        label='l=1 comp (asym)' if i == 0 else None)
                ax.plot(freq_cut, p_m0,  '--', linewidth=1.3, color=COLOR_ASYM_L1)
                ax.plot(freq_cut, p_m1,  '--', linewidth=1.3, color=COLOR_ASYM_L1)
    
            if PLOT_ASYM_LX:
                p_lx = asym_profile_nk98(freq_cut, A6a, f0lx, Glx, al6, Clx)
                ax.plot(freq_cut, p_lx, '--', linewidth=1.3, color=COLOR_ASYM_LX,
                        label='l=6 (asym)' if i == 0 else None)
    
            i_asym_deg = float(i_fit)
    
        else:
            # nur l=1
            asym_total = l1_asym_total(freq_cut, *popt_asym)
            ax.plot(freq_cut, asym_total, linewidth=2.2, color=COLOR_ASYM_TOTAL,
                    alpha=0.9, linestyle=LINE_ASYM, label='Asym total (l=1, NK98)' if i == 0 else None)
    
            if ASYM_USE_CONST_BACKGROUND:
                A_tot_fit, i_fit, f0a, dfa, Ga, alpa, Ca = popt_asym
            else:
                A_tot_fit, i_fit, f0a, dfa, Ga, alpa = popt_asym
                Ca = 0.0
            A0a, Asa = amps_from_Atot_i(A_tot_fit, i_fit)
    
            if PLOT_ASYM_L1_COMPONENTS:
                p_m_1 = asym_profile_nk98(freq_cut, Asa, f0a - dfa, Ga, alpa, 0.0)
                p_m0  = asym_profile_nk98(freq_cut, A0a, f0a,       Ga, alpa, Ca)
                p_m1  = asym_profile_nk98(freq_cut, Asa, f0a + dfa, Ga, alpa, 0.0)
                ax.plot(freq_cut, p_m_1, '--', linewidth=1.3, color=COLOR_ASYM_L1,
                        label='l=1 comp (asym)' if i == 0 else None)
                ax.plot(freq_cut, p_m0,  '--', linewidth=1.3, color=COLOR_ASYM_L1)
                ax.plot(freq_cut, p_m1,  '--', linewidth=1.3, color=COLOR_ASYM_L1)
    
            i_asym_deg = float(i_fit)
    else:
        i_asym_deg = np.nan


   
    # =======================
    # AIC/BIC: Vergleich in diesem Fenster (nur wenn beide Fits vorhanden)
    # =======================
    yhat_sym = None
    k_sym = None
    if popt_sym is not None:
        # Prognose für symmetrisches Modell wie im Plot (unabhängig von der Pfadverzweigung oben)
        if FIT_DELTA_F and use_lx_here and len(popt_sym) == 8:
            # [A0, As, f0, df, G, A_lx, f0_lx, G_lx]
            yhat_sym = combined_model(freq_cut, *popt_sym)
            k_sym = 8
        else:
            # l=1-only oder Δf fix
            if FIT_DELTA_F:
                A0, As, f0c, dfc, Gc = popt_sym[:5]
                yhat_sym = (A0 * lorentzian(freq_cut, 1, f0c, Gc) +
                            As * lorentzian(freq_cut, 1, f0c - dfc, Gc) +
                            As * lorentzian(freq_cut, 1, f0c + dfc, Gc))
                k_sym = 5
            else:
                if use_lx_here and len(popt_sym) == 7:
                    A0, As, f0c, Gc = popt_sym[:4]
                    dfc = delta_f_start
                    A_lx, f0_lx, G_lx = popt_sym[4], popt_sym[5], popt_sym[6]
                    yhat_sym = (A0 * lorentzian(freq_cut, 1, f0c, Gc) +
                                As * lorentzian(freq_cut, 1, f0c - dfc, Gc) +
                                As * lorentzian(freq_cut, 1, f0c + dfc, Gc) +
                                lorentzian(freq_cut, A_lx, f0_lx, G_lx))
                    k_sym = 7
                else:
                    A0, As, f0c, Gc = popt_sym
                    dfc = delta_f_start
                    yhat_sym = (A0 * lorentzian(freq_cut, 1, f0c, Gc) +
                                As * lorentzian(freq_cut, 1, f0c - dfc, Gc) +
                                As * lorentzian(freq_cut, 1, f0c + dfc, Gc))
                    k_sym = 4

    yhat_asym = None
    k_asym = None
    if popt_asym is not None:
        if use_lx_here:
            yhat_asym = l1_lx_asym_total(freq_cut, *popt_asym)
        else:
            yhat_asym = l1_asym_total(freq_cut, *popt_asym)
        # k_asym = Anzahl freier Parameter = Länge des Fit-Parametervektors
        k_asym = len(popt_asym)

    # Nur vergleichen, wenn BEIDE Fits vorhanden sind
    if (yhat_sym is not None) and (yhat_asym is not None):
        n = len(freq_cut)
        # Numerisch stabiler RSS
        eps = 1e-12
        rss_sym  = float(np.sum((power_cut - yhat_sym )**2)) + eps
        rss_asym = float(np.sum((power_cut - yhat_asym)**2)) + eps

        # AIC/BIC (Gaussian-Fehler, sigma^2 = RSS/n)
        AIC_sym  = n * np.log(rss_sym / n)  + 2 * k_sym
        AIC_asym = n * np.log(rss_asym / n) + 2 * k_asym
        BIC_sym  = n * np.log(rss_sym / n)  + k_sym * np.log(n)
        BIC_asym = n * np.log(rss_asym / n) + k_asym * np.log(n)
        
        #Delta zwischen asymetrisch und symetrisch berechnen -> negativ = asym besser, positiv = sym besser
        dAIC = AIC_asym - AIC_sym
        dBIC = BIC_asym - BIC_sym        

        best_aic = "sym"  if AIC_sym  < AIC_asym else "asym"
        best_bic = "sym"  if BIC_sym  < BIC_asym else "asym"

        compare_rows.append({
            "window": f"[{fit_min:.1f},{fit_max:.1f}]",
            "n": n,
            "AIC_sym": AIC_sym, "AIC_asym": AIC_asym,
            "BIC_sym": BIC_sym, "BIC_asym": BIC_asym,
            "ΔAIC": dAIC, "ΔBIC": dBIC,
            "k_sym": k_sym, "k_asym": k_asym,
            "best_aic": best_aic, "best_bic": best_bic
        })

        # Summen nur über Fenster, in denen beide Modelle vorliegen
        AIC_tot["sym"]  += AIC_sym
        AIC_tot["asym"] += AIC_asym
        BIC_tot["sym"]  += BIC_sym
        BIC_tot["asym"] += BIC_asym
        K_tot["sym"]    += k_sym
        K_tot["asym"]   += k_asym
        N_tot           += n


    # ---------------------------
    # Startlinien & Marker
    # ---------------------------
    if PLOT_START_MARKERS:
        for f_line in [f_l1_min_start, f0_l1_start, f_l1_plus_start]:
            ax.axvline(f_line, color=COLOR_SYMM_L1, linestyle=':', linewidth=1.3, alpha=0.8)
        if lx_available and np.isfinite(f0_lx_start):
            draw_vertical_glow(ax, f0_lx_start, FREQ_MARGIN_LX,
                               color=COLOR_SYMM_LX, center_alpha=0.25, edge_alpha=0.05, steps=80, power=1.5, zorder=0)
            ax.axvline(f0_lx_start, color=COLOR_SYMM_LX, linestyle=':', linewidth=1.4, alpha=0.85, zorder=2)

    # ---------------------------
    # Beschriftungen + Inklinationstexte
    # ---------------------------
    # ---------------------------
    # Beschriftungen + Inklinationstexte (asym reparam)
    # ---------------------------
    if popt_asym is not None:
        if use_lx_here:
            if ASYM_USE_CONST_BACKGROUND:
                A_tot_fit, i_fit, f0a, dfa, Ga, al1, A6a, f0lx, Glx, al6, Cl1, Clx = popt_asym
            else:
                A_tot_fit, i_fit, f0a, dfa, Ga, al1, A6a, f0lx, Glx, al6 = popt_asym
                Cl1 = 0.0
        else:
            if ASYM_USE_CONST_BACKGROUND:
                A_tot_fit, i_fit, f0a, dfa, Ga, alpa, Ca = popt_asym
                Cl1 = Ca
            else:
                A_tot_fit, i_fit, f0a, dfa, Ga, alpa = popt_asym
                Cl1 = 0.0
            al1 = alpa  # einheitlicher Name
    
        A0a, Asa = amps_from_Atot_i(A_tot_fit, i_fit)
        comp_funcs = {
            "m-1": lambda f: asym_profile_nk98(f, Asa, f0a - dfa, Ga, al1, 0.0),
            "m0":  lambda f: asym_profile_nk98(f, A0a, f0a,       Ga, al1, Cl1),
            "m+1": lambda f: asym_profile_nk98(f, Asa, f0a + dfa, Ga, al1, 0.0),
        }
        centers = {"m-1": f0a - dfa, "m0": f0a, "m+1": f0a + dfa}
    
        i_sym_txt  = fr"$i_\mathrm{{sym}} \approx {i_sym_deg:.1f}^\circ$"  if np.isfinite(i_sym_deg)  else r"$i_\mathrm{sym} \approx —$"
        i_asym_txt = fr"$i_\mathrm{{asym}} \approx {float(i_fit):.1f}^\circ$"  # i kommt direkt aus dem Fit
    
        annotate_l1_labels(ax,
                           centers=centers,
                           comp_funcs=comp_funcs,
                           n_val=n1,
                           label_color='black',
                           dy=(0.25, 0.15, 0.05),
                           incl_texts=(i_sym_txt, i_asym_txt),
                           incl_offset=(-0.40, -0.55),
                           fontsize_main=12,
                           fontsize_incl=14)
    
    elif popt_sym is not None:
        # Parameter für l=1-Teile aus dem symmetrischen Fit
        if FIT_DELTA_F:
            A0, As, f0c, dfc, Gc = popt_sym[:5]
        else:
            if use_lx_here and len(popt_sym) == 7:
                A0, As, f0c, Gc = popt_sym[:4]
            else:
                A0, As, f0c, Gc = popt_sym
            dfc = delta_f_start  # Δf ist in diesem Zweig fix
    
        comp_funcs = {
            "m-1": lambda f: lorentzian(f, As, f0c - dfc, Gc),
            "m0":  lambda f: lorentzian(f, A0, f0c,       Gc),
            "m+1": lambda f: lorentzian(f, As, f0c + dfc, Gc),
        }
        centers = {"m-1": f0c - dfc, "m0": f0c, "m+1": f0c + dfc}
    
        i_sym_txt  = f"i_sym  ≈ {i_sym_deg:.1f}°"  if np.isfinite(i_sym_deg)  else "i_sym  ≈ —"
        i_asym_txt = "i_asym ≈ —"
    
        annotate_l1_labels(
            ax,
            centers=centers,
            comp_funcs=comp_funcs,
            n_val=n1,
            label_color='black',
            dy=(0.25, 0.15, 0.05),
            incl_texts=(i_sym_txt, i_asym_txt),
            incl_offset=(-0.40, -0.55),
            fontsize_main=12,
            fontsize_incl=14
        )


print("✅ Alle Fits abgeschlossen.")
# =======================
# AIC/BIC: Ausgabe
# =======================
if compare_rows:
    print("\n=== AIC/BIC pro Fenster (nur Fenster mit beiden Fits) ===")
    header = f"{'Window [µHz]':<18} {'n':>5} | {'AIC_sym':>10} {'AIC_asym':>10} {'ΔAIC':>8} | {'BIC_sym':>10} {'BIC_asym':>10} {'ΔBIC':>8} | {'best(AIC)':>9} {'best(BIC)':>9}"
    print(header)
    print("-" * len(header))
    for r in compare_rows:
        print(f"{r['window']:<18} {r['n']:>5d} | "
              f"{r['AIC_sym']:>10.2f} {r['AIC_asym']:>10.2f} {r['ΔAIC']:>8.2f} | "
              f"{r['BIC_sym']:>10.2f} {r['BIC_asym']:>10.2f} {r['ΔBIC']:>8.2f} | "
              f"{r['best_aic']:>9} {r['best_bic']:>9}")

    # Gesamtvergleich (Summe der AIC/BIC über gemeinsame Fenster)
    best_total_aic = "sym"  if AIC_tot["sym"]  < AIC_tot["asym"] else "asym"
    best_total_bic = "sym"  if BIC_tot["sym"]  < BIC_tot["asym"] else "asym"

    print("\n=== AIC/BIC GESAMT (Summe über gemeinsame Fenster) ===")
    print(f"N_total = {N_tot} | K_total(sym) = {K_tot['sym']}, K_total(asym) = {K_tot['asym']}")
    print(f"AIC_total:  sym = {AIC_tot['sym']:.2f}   asym = {AIC_tot['asym']:.2f}   → best: {best_total_aic}")
    print(f"BIC_total:  sym = {BIC_tot['sym']:.2f}   asym = {BIC_tot['asym']:.2f}   → best: {best_total_bic}")
else:
    print("\n⚠️ AIC/BIC: Kein Vergleich möglich (in keinem Fenster lagen beide Fits vor).")

ax.set_xlabel('Frequency [µHz]', fontsize=25)
ax.set_ylabel('Power Spectral Density - 1 [ppm²/µHz]', fontsize=25)
ax.grid(True)
ax.tick_params(axis='both', which='major', labelsize=20)  # Hauptticks größer
ax.tick_params(axis='both', which='minor', labelsize=16)  # optionale Nebenticks
#ax.legend(loc='upper right', fontsize=10, ncol=2)
plt.tight_layout()
plt.show()
