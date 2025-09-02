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
    # läuft nicht in IPython → ignorieren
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
        "incl_deg": 49.19,
        "incl_err_upper": 40.81,
        "incl_err_lower": 44.19,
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
        "delta_f_start_global": 0.4738,
        # Shift polynomial  (delta(nu) = c0 + c1 x + c2 x^2 + c3 x^3, x=(nu-nu_ref)/nu_ref)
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
        # Margins: du hast nur einen Wert genannt → für l=1 und lX gleich setzen
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 4.0,
        "incl_deg": 56.19,
        "incl_err_upper": 33.81,
        "incl_err_lower": 51.19,  # > 90 clampen wir unten (siehe Funktion)
        "gamma_ratio": 1.2,
        # lX (wenn vorhanden)
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        # rotational splitting
        "fit_delta_f": False,
        "delta_f_start_global": 0.62,
        # Shift polynomial  (delta(nu) = c0 + c1 x + c2 x^2 + c3 x^3, x=(nu-nu_ref)/nu_ref)
        "shift_nu_ref": 1925.0,
        "shift_coeffs": [1.540873e+01, -1.268502e+01, -9.276104e+00, -7.147085e+01],
        # GYRE summary path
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
        # Margins: du hast nur einen Wert genannt → für l=1 und lX gleich setzen
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 4.0,
        "incl_deg": 48.54,
        "incl_err_upper": 41.46,
        "incl_err_lower": 38.54,  # > 90 clampen wir unten (siehe Funktion)
        "gamma_ratio": 1.2,
        # lX (wenn vorhanden)
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        # rotational splitting
        "fit_delta_f": False,
        "delta_f_start_global": 0.3559,
        # Shift polynomial  (delta(nu) = c0 + c1 x + c2 x^2 + c3 x^3, x=(nu-nu_ref)/nu_ref)
        "shift_nu_ref": 1935.0,
        "shift_coeffs": [1.891741e+01, -1.780218e+01, -3.325885e+01, 2.917747e+02],
        # GYRE summary path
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
        # Margins: du hast nur einen Wert genannt → für l=1 und lX gleich setzen
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 4.0,
        "incl_deg": 47.10,
        "incl_err_upper": 42.90,
        "incl_err_lower": 42.10,  # > 90 clampen wir unten (siehe Funktion)
        "gamma_ratio": 1.2,
        # lX (wenn vorhanden)
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        # rotational splitting
        "fit_delta_f": False,
        "delta_f_start_global": 0.4605,
        # Shift polynomial  (delta(nu) = c0 + c1 x + c2 x^2 + c3 x^3, x=(nu-nu_ref)/nu_ref)
        "shift_nu_ref": 1715,
        "shift_coeffs": [-3.576243e+01, -6.801277e+01, -3.347910e+01, 1.494769e+01],
        # GYRE summary path
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC7680114_summary.h5",
    },
    
    # l=6 peaks gut erkennbar, allerdings bleiben diese zu sehr an der selben stelle,
    # könnte eine andere ursache für asymmetrieder peaks haben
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
        # Margins: du hast nur einen Wert genannt → für l=1 und lX gleich setzen
        "freq_margin_l1": 1.0,
        "freq_margin_lx": 3.0,
        "incl_deg": 50.16,
        "incl_err_upper": 39.84,
        "incl_err_lower": 45.16,  # > 90 clampen wir unten (siehe Funktion)
        "gamma_ratio": 1.2,
        # lX (wenn vorhanden)
        "include_lx": True,
        "lx_degree": 6,
        "gamma_lx_start": 1.5,
        "gamma_lx_limits": (0.8, 4.0),
        "A_lx_start": 0.06,
        "A_lx_upper": 0.2,
        # rotational splitting
        "fit_delta_f": False,
        "delta_f_start_global": 0.3281,
        # Shift polynomial  (delta(nu) = c0 + c1 x + c2 x^2 + c3 x^3, x=(nu-nu_ref)/nu_ref)
        "shift_nu_ref": 2385,
        "shift_coeffs": [-3.696100e+00, -3.864888e+01, -3.050959e+01, 1.784969e+02],
        # GYRE summary path 
        "gyre_summary_path": r"C:/Users/vince/OneDrive/Desktop/Studium/Master/Masterarbeit/Data/KIC6603624_summary_detailed.h5",
    },
}

# ======= Wähle den aktiven Stern hier =======
# 8006161 5184732 3656476 7680114 6603624
ACTIVE = "KIC 6603624"
CFG = CONFIGS[ACTIVE]

# ---------------- HILFSFUNKTIONEN ----------------
def l1_amplitude_visibility(i_deg):
    i_deg = float(np.clip(i_deg, 0.0, 90.0))
    i_rad = np.radians(i_deg)
    vis_m1 = 0.5 * np.sin(i_rad)**2
    vis_0  = np.cos(i_rad)**2
    return np.array([vis_m1, vis_0, vis_m1]) / (vis_0 + 2 * vis_m1)

def compute_l1_amplitude_bounds(i_deg, err_lower, err_upper, A_total, scale_lower=0.9, scale_upper=1.1):
    # clamp inclinations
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
    """
    Liefert zwei geschachtelte Dicts gleicher Struktur:
      freqs_by_lm[l][m] -> np.array(freqs)
      n_by_lm[l][m]     -> np.array(n_p, dtype=float, np.nan wenn nicht vorhanden)
    Sortierung erfolgt primär nach n_p (falls vorhanden), sonst nach Frequenz.
    """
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

# Helper: Startewerte und n_p pro Fenster aus verschobenen Frequenzen ziehen
def pick_starts_and_n_for_windows(shifted_array, shifted_n, windows, name, tol, soft=False):
    """Gibt zwei Arrays zurück: starts_f, n_vals.
       soft=False: wirft, falls kein Kandidat im (gepadeten) Fenster.
       soft=True : gibt (np.nan, np.nan) für Fenster ohne Treffer zurück.
    """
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
    # Sanfte Variante: liefert np.nan für Fenster ohne lX-Treffer
    start_freqs_lx, n_values_lx = pick_starts_and_n_for_windows(
        freq_by_lm_shifted[lx_deg][0], n_by_lm_shifted[lx_deg][0],
        fit_ranges, f"l={lx_deg}, m=0", tol=FREQ_MARGIN_LX, soft=True
    )
else:
    start_freqs_lx = np.full(len(fit_ranges), np.nan)
    n_values_lx    = np.full(len(fit_ranges), np.nan)

# Fallback: ensure an lX start for every window (use nearest global lX freq) UND n übernehmen
if lx_available:
    lx_all_f = freq_by_lm_shifted[lx_deg][0]  # all shifted lX (m=0) freqs within [fmin,fmax]
    lx_all_n = n_by_lm_shifted[lx_deg][0]
    win_mids = np.array([0.5*(lo+hi) for (lo,hi) in fit_ranges], float)
    if lx_all_f.size > 0:
        for k in range(len(start_freqs_lx)):
            if not np.isfinite(start_freqs_lx[k]):  # no candidate near this window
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
    # Online-Versuch (MAST)
    search_result = lk.search_lightcurve(
        CFG["kic_id"],
        cadence="short",
        author="Kepler",
        quarter=CFG["quarters"]
    )
    # Optional: direkt in deinen Cache speichern, wenn MAST wieder geht:
    # lc = search_result.download_all(download_dir=r"C:\Users\vince\.lightkurve\cache\mastDownload\Kepler")
    lc = search_result.download_all().stitch().remove_outliers().flatten().normalize().remove_nans()
    print("Lichtkurve von MAST geladen")

except RemoteServiceError as e:
    print("⚠️ MAST/ASTROQUERY-Fehler erkannt:", e)
    print("→ Weiche auf lokale FITS-Dateien aus (Fallback).")

    # Dein echter Lightkurve-Cache:
    fallback_dir = r"C:\Users\vince\.lightkurve\cache\mastDownload\Kepler"

    # KIC-Nummer normalisieren (→ 'kplr00XXXXXXXXX' Präfix)
    kic_num = re.sub(r"\D", "", str(CFG["kic_id"]))  # z.B. "KIC 5184732" → "5184732"
    kplr_prefix = "kplr" + str(kic_num).zfill(9)     # → "kplr005184732"

    # Nur Short-Cadence-Dateien für diesen KIC suchen
    files = sorted(glob.glob(os.path.join(fallback_dir, "**", "*slc.fits*"), recursive=True))
    files = [f for f in files if kplr_prefix in f]

    if not files:
        raise RuntimeError(
            "Kein Fallback möglich: Keine passenden Short-Cadence-FITS im Lightkurve-Cache gefunden.\n"
            f"Gesuchter Ordner: {fallback_dir}\n"
            f"Gesuchtes Präfix: {kplr_prefix} (KIC {kic_num})\n"
            "Lege dort die SLC-Dateien ab oder lade sie später erneut, wenn MAST wieder funktioniert."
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

print("🔧 Starte Fitting-Prozess...\n")
plt.figure(figsize=(12, 6))
ax = plt.gca()
plt.plot(frequency, power, alpha=0.6, color='black', label='Data')

for i, (fit_range, f0_l1_start, f_l1_plus_start, f_l1_min_start, f0_lx_start, n1, n6) in enumerate(
    zip(fit_ranges, start_freqs_l1_m0, start_freqs_l1_mplus, start_freqs_l1_mmin, start_freqs_lx, n_values_l1, n_values_lx)
):
    fit_min, fit_max = fit_range
    # Pro Fenster entscheiden, ob lX hier gefittet werden darf (Start muss im Fenster liegen)
    use_lx_here = (lx_available and np.isfinite(f0_lx_start) and (fit_min <= f0_lx_start <= fit_max))
    mask = (frequency >= fit_min) & (frequency <= fit_max)
    freq_cut = frequency[mask]
    power_cut = power[mask]

    if freq_cut.size < 3:
        print(f"⚠️ Zu wenige Punkte im Fenster {fit_range}, überspringe.")
        continue

    # Δf Start aus m=±1
    if np.isfinite(f_l1_plus_start) and np.isfinite(f_l1_min_start):
        delta_f_start = float(0.5 * abs(f_l1_plus_start - f_l1_min_start))
    else:
        delta_f_start = float(delta_f_start_global)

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

    # Mehrfachversuch mit gelockerten Bounds
    max_retries = 5
    popt = None
    used_factor_lower = 1.0
    used_factor_upper = 1.0

    for retry in range(max_retries):
        factor_lower = 1.0 - 0.05 * retry
        factor_upper = 1.0 + 0.05 * retry
        a0_bounds, as_bounds = compute_l1_amplitude_bounds(
            INCLINATION, INCL_ERR_LOWER, INCL_ERR_UPPER, A_total,
            scale_lower=factor_lower / GAMMA_RATIO,
            scale_upper=factor_upper / GAMMA_RATIO
        )

        if FIT_DELTA_F:
            # lX-Teil freischalten nur wenn verfügbar
            if use_lx_here:
                p0 = [A0_start, As_start, f0_l1_start, delta_f_start, Gamma_l1_start,
                      A_lx_start * max_power, f0_lx_start, GAMMA_LX_START]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, 0.15, Gamma_l1_min,
                                0.0, f0_lx_start - FREQ_MARGIN_LX, GAMMA_LX_LIMITS[0]]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, 2.0,  Gamma_l1_max,
                                A_lx_upper * max_power, f0_lx_start + FREQ_MARGIN_LX, GAMMA_LX_LIMITS[1]]
                model = combined_model
            else:
                # l=1 only → setze A_lx=0 fix, entferne lx-Parameter
                def model(f, A0, As, f0_l1, delta_f, Gamma_l1):
                    return (A0 * lorentzian(f, 1, f0_l1, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 - delta_f, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 + delta_f, Gamma_l1))
                p0 = [A0_start, As_start, f0_l1_start, delta_f_start, Gamma_l1_start]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, 0.15, Gamma_l1_min]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, 2.0,  Gamma_l1_max]

            try:
                popt, _ = curve_fit(model, freq_cut, power_cut, p0=p0, bounds=(bounds_lower, bounds_upper), maxfev=50000)
                used_factor_lower, used_factor_upper = factor_lower, factor_upper
                chosen_model = ("l1+lx" if (lx_available and len(p0) == 8) else "l1-only")
                break
            except RuntimeError:
                print(f"❌ Fit (Δf frei) fehlgeschlagen im Fenster {fit_range} (Versuch {retry+1})")

        else:
            # Δf fix
            if use_lx_here:
                model_fixed = make_combined_model_fixed(delta_f_start)
                p0 = [A0_start, As_start, f0_l1_start, Gamma_l1_start,
                      A_lx_start * max_power, f0_lx_start, GAMMA_LX_START]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, Gamma_l1_min,
                                0.0, f0_lx_start - FREQ_MARGIN_LX, GAMMA_LX_LIMITS[0]]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, Gamma_l1_max,
                                A_lx_upper * max_power, f0_lx_start + FREQ_MARGIN_LX, GAMMA_LX_LIMITS[1]]
                model = model_fixed
            else:
                def model(f, A0, As, f0_l1, Gamma_l1):
                    return (A0 * lorentzian(f, 1, f0_l1, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 - delta_f_start, Gamma_l1) +
                            As * lorentzian(f, 1, f0_l1 + delta_f_start, Gamma_l1))
                p0 = [A0_start, As_start, f0_l1_start, Gamma_l1_start]
                bounds_lower = [a0_bounds[0], as_bounds[0], f0_l1_start - FREQ_MARGIN_L1, Gamma_l1_min]
                bounds_upper = [a0_bounds[1], as_bounds[1], f0_l1_start + FREQ_MARGIN_L1, Gamma_l1_max]
            try:
                popt, _ = curve_fit(model, freq_cut, power_cut, p0=p0, bounds=(bounds_lower, bounds_upper), maxfev=50000)
                used_factor_lower, used_factor_upper = factor_lower, factor_upper
                chosen_model = ("l1+lx (Δf fix)" if (lx_available and len(p0) == 7) else "l1-only (Δf fix)")
                break
            except RuntimeError:
                print(f"❌ Fit (Δf fix) fehlgeschlagen im Fenster {fit_range} (Versuch {retry+1})")

    if popt is None:
        continue

    # Plot Fit
    if FIT_DELTA_F and use_lx_here and len(popt) == 8:
        fitted_total = combined_model(freq_cut, *popt)
    else:
        # Build components explicitly to avoid parser quirks with long ternaries
        if FIT_DELTA_F:
            A0, As, f0_l1, delta_f_here, Gamma_l1 = popt[:5]
            offset = 5
        else:
            if use_lx_here and len(popt) == 7:
                A0, As, f0_l1, Gamma_l1 = popt[:4]
                delta_f_here = delta_f_start
                offset = 4
            else:
                A0, As, f0_l1, Gamma_l1 = popt
                delta_f_here = delta_f_start
                offset = 4
        l1_comp = (A0 * lorentzian(freq_cut, 1, f0_l1, Gamma_l1) +
                   As * lorentzian(freq_cut, 1, f0_l1 - delta_f_here, Gamma_l1) +
                   As * lorentzian(freq_cut, 1, f0_l1 + delta_f_here, Gamma_l1))
        if use_lx_here and (len(popt) >= offset + 3):
            A_lx, f0_lx, Gamma_lx = popt[offset], popt[offset+1], popt[offset+2]
            lx_comp = lorentzian(freq_cut, A_lx, f0_lx, Gamma_lx)
        else:
            lx_comp = 0.0
        fitted_total = l1_comp + lx_comp

    if i == 0:
        plt.plot(freq_cut, fitted_total, linewidth=2.5, color='blue', alpha=0.8, label='Fit')
    else:
        plt.plot(freq_cut, fitted_total, linewidth=2.5, color='blue', alpha=0.8)

    # l=1-Komponenten aus popt extrahieren
    if FIT_DELTA_F:
        if use_lx_here and len(popt) == 8:
            A0, As, f0_fit_l1, delta_f, Gamma_l1 = popt[:5]
            A_lx, f0_lx, Gamma_lx = popt[5], popt[6], popt[7]
        elif len(popt) == 5:  # l1-only
            A0, As, f0_fit_l1, delta_f, Gamma_l1 = popt
            A_lx, f0_lx, Gamma_lx = 0.0, np.nan, np.nan
        else:
            raise RuntimeError("Unerwartete popt-Länge (Δf frei).")
    else:
        if lx_available and len(popt) == 7:
            A0, As, f0_fit_l1, Gamma_l1 = popt[:4]
            delta_f = delta_f_start
            A_lx, f0_lx, Gamma_lx = popt[4], popt[5], popt[6]
        elif len(popt) == 4:
            A0, As, f0_fit_l1, Gamma_l1 = popt
            delta_f = delta_f_start
            A_lx, f0_lx, Gamma_lx = 0.0, np.nan, np.nan
        else:
            raise RuntimeError("Unerwartete popt-Länge (Δf fix).")

    amp_ratio = A0 / As if As > 0 else np.nan

    # Startlinien für l=1
    for f_line in [f_l1_min_start, f0_l1_start, f_l1_plus_start]:
        plt.axvline(f_line, color='darkgreen', linestyle=':', linewidth=1.5, alpha=0.8)

    # lX start markers (glow & center) — draw ALWAYS if available (even if outside this fit window)
    if lx_available and np.isfinite(f0_lx_start):
        draw_vertical_glow(plt.gca(), f0_lx_start, FREQ_MARGIN_LX,
                           color='red', center_alpha=0.25, edge_alpha=0.05, steps=80, power=1.5, zorder=0)
        plt.axvline(f0_lx_start, color='red', linestyle=':', linewidth=1.6, alpha=0.8, zorder=2)

    # lX fitted component (only if we actually fitted lX in this window)
    if use_lx_here and 'A_lx' in locals():
        vals = np.array([A_lx, f0_lx, Gamma_lx], float)
        if np.isfinite(vals).all():
            plt.plot(freq_cut, lorentzian(freq_cut, A_lx, f0_lx, Gamma_lx), '--', color='red', alpha=0.8)

    # Einzelkomponenten l=1
    for shift, A, m_label in zip([-1, 0, 1], [As, A0, As], ["m=-1", "m=0", "m=1"]):
        f_shifted = f0_fit_l1 + shift * delta_f
        profile = lorentzian(freq_cut, A, f_shifted, Gamma_l1)
        plt.plot(freq_cut, profile, '--', linewidth=1.5, color='darkgreen')
        # ← n1 kommt jetzt aus GYRE (n_values_l1), nicht mehr aus einer Range
        plt.text(f_shifted, A + 0.19, f"n={int(n1) if np.isfinite(n1) else '—'}", ha='center', fontsize=12)
        plt.text(f_shifted, A + 0.12, "l=1", ha='center', fontsize=12)
        plt.text(f_shifted, A + 0.05, m_label, ha='center', fontsize=12)

        # Neigung aus A0/As:  A0/As = 2 cot^2(i) → i = arctan( sqrt(2 / (A0/As)) )
        if shift == 0 and amp_ratio > 0:
            try:
                i_fit_rad = np.arctan(np.sqrt(2.0 / amp_ratio))
                i_fit_deg = np.degrees(i_fit_rad)
                plt.text(f_shifted, -0.2, f"i ≈ {i_fit_deg:.1f}°", ha='center', fontsize=20, color='purple')
            except Exception:
                pass

print("✅ Alle Fits abgeschlossen.")
ax.set_xlabel('Frequency [µHz]', fontsize=25)
ax.set_ylabel('Power Spectral Density - 1 [ppm²/µHz]', fontsize=25)
ax.grid(True)
ax.tick_params(axis='both', which='major', labelsize=20)  # Hauptticks größer
ax.tick_params(axis='both', which='minor', labelsize=16)  # optionale Nebenticks
plt.tight_layout()
plt.show()

