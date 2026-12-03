"""Parity metrics for checking Vulkan kernels against the torch renderer.

Pure numpy (no scipy: the shared ws-2 venv does not carry it). See
CONTRACT.md "Parity tooling" and AOVS.md for the names being compared.

    compare(name, ref, got, mask=None, tol=None) -> dict
    report(rows) -> str                       (also printed)
    frame_gate(ref_u8, got_u8) -> dict         final-frame acceptance gate
    label_components(mask, connectivity=8)     connected components
"""
import math

import numpy as np

# Final-frame gate thresholds (CONTRACT.md).
GATE_PSNR_MIN = 45.0          # dB, uint8 peak 255
GATE_FRAC_MAX = 0.005         # <= 0.5% pixels with any channel |d| > 4
GATE_D_FRAC = 4               # /255
GATE_D_REGION = 16            # /255
GATE_REGION_MAX = 64          # no connected region > 64 px with |d| > 16


def _as_array(x):
    if hasattr(x, "detach"):                       # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _default_tol(dtype):
    if np.issubdtype(dtype, np.integer) or dtype == np.bool_:
        return 1.0                                 # one code value
    if dtype == np.float16:
        return 1e-2
    return 1e-3


def _psnr(mse, peak):
    if peak is None:
        return None
    if mse == 0:
        return math.inf
    return 10.0 * math.log10(peak * peak / mse)


def _expand_mask(mask, shape):
    """Broadcast a per-pixel mask (e.g. (B,H,W)) over trailing channels."""
    m = _as_array(mask).astype(bool)
    while m.ndim < len(shape):
        m = m[..., None]
    return np.broadcast_to(m, shape)


def compare(name, ref, got, mask=None, tol=None):
    """Per-element comparison of `got` against `ref`.

    Returns a dict: name, shape, dtype, n (elements compared), max_abs,
    p999_abs, mean_abs, frac_over_tol, tol, psnr, nan_mismatch, error.
    psnr uses peak 255 for uint8, peak 1 for float data whose reference lies
    in [0, 1], else None. `mask` selects the elements compared (broadcast
    over trailing dims). A shape mismatch is reported in `error` with the
    metrics left as None rather than raising, so one bad AOV does not stop a
    whole report.
    """
    r, g = _as_array(ref), _as_array(got)
    row = {"name": name, "shape": tuple(r.shape), "dtype": str(r.dtype),
           "n": 0, "max_abs": None, "p999_abs": None, "mean_abs": None,
           "frac_over_tol": None, "tol": None, "psnr": None,
           "nan_mismatch": 0, "error": None}
    if r.shape != g.shape:
        row["error"] = f"shape {r.shape} vs {g.shape}"
        return row
    t = _default_tol(r.dtype) if tol is None else float(tol)
    row["tol"] = t
    rf, gf = r.astype(np.float64), g.astype(np.float64)
    if mask is not None:
        m = _expand_mask(mask, r.shape)
        rf, gf = rf[m], gf[m]
    else:
        rf, gf = rf.ravel(), gf.ravel()
    rn, gn = np.isnan(rf), np.isnan(gf)
    row["nan_mismatch"] = int((rn != gn).sum())
    ok = ~(rn | gn)
    rf, gf = rf[ok], gf[ok]
    row["n"] = int(rf.size)
    if rf.size == 0:
        return row
    d = np.abs(gf - rf)
    # inf - inf is nan: equal infinities count as 0, unequal as inf
    both_inf = np.isinf(rf) & np.isinf(gf)
    d = np.where(both_inf, np.where(rf == gf, 0.0, np.inf), d)
    row["max_abs"] = float(d.max())
    row["p999_abs"] = float(np.quantile(d, 0.999))
    row["mean_abs"] = float(d.mean())
    row["frac_over_tol"] = float((d > t).mean())
    if r.dtype == np.uint8:
        peak = 255.0
    elif np.issubdtype(r.dtype, np.floating) and rf.min() >= 0.0 \
            and rf.max() <= 1.0:
        peak = 1.0
    else:
        peak = None
    row["psnr"] = _psnr(float((d * d).mean()), peak)
    return row


def _fmt(v, w):
    if v is None:
        s = "-"
    elif isinstance(v, float):
        if math.isinf(v):
            s = "inf"
        elif v == 0 or 1e-3 <= abs(v) < 1e5:
            s = f"{v:.4f}"
        else:
            s = f"{v:.3e}"
    else:
        s = str(v)
    return s.rjust(w)


def report(rows, file=None):
    """Print (and return) a fixed-width table of compare() rows."""
    cols = (("name", 22), ("max_abs", 11), ("p999_abs", 11),
            ("mean_abs", 11), ("frac_over_tol", 15), ("psnr", 10),
            ("nan_mismatch", 14))
    lines = ["".join(c.rjust(w) if i else c.ljust(w)
                     for i, (c, w) in enumerate(cols))]
    for r in rows:
        if r.get("error"):
            lines.append(r["name"].ljust(22) + "  ERROR " + r["error"])
            continue
        lines.append("".join(
            (str(r[c]).ljust(w) if i == 0 else _fmt(r[c], w))
            for i, (c, w) in enumerate(cols)))
    out = "\n".join(lines)
    print(out, file=file, flush=True)
    return out


def label_components(mask, connectivity=8):
    """Connected-component labels of a 2-D bool mask, numpy only.

    Returns int64 labels, -1 off the mask; each component's label is the
    flat index of its smallest-index pixel. Min-label propagation with
    pointer jumping: labels always point at a pixel of the SAME component,
    and at the fixpoint adjacent mask pixels agree, so every component is
    one label.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError("label_components wants a 2-D mask")
    h, w = m.shape
    big = np.iinfo(np.int64).max
    lab = np.where(m, np.arange(h * w, dtype=np.int64).reshape(h, w), big)
    if connectivity == 4:
        offs = ((0, 1), (1, 0))
    elif connectivity == 8:
        offs = ((0, 1), (1, 0), (1, 1), (1, -1))
    else:
        raise ValueError("connectivity must be 4 or 8")
    while True:
        new = lab.copy()
        for dy, dx in offs:
            # pair (y, x) with (y+dy, x+dx); both directions
            ys0, ys1 = slice(0, h - dy), slice(dy, h)
            if dx >= 0:
                xs0, xs1 = slice(0, w - dx), slice(dx, w)
            else:
                xs0, xs1 = slice(-dx, w), slice(0, w + dx)
            a, b = lab[ys0, xs0], lab[ys1, xs1]
            both = m[ys0, xs0] & m[ys1, xs1]
            mn = np.where(both, np.minimum(a, b), big)
            np.minimum(new[ys0, xs0], mn, out=new[ys0, xs0])
            np.minimum(new[ys1, xs1], mn, out=new[ys1, xs1])
        flat = new.ravel()
        on = flat != big
        # pointer jumping: label -> label of the pixel it names
        while True:
            jumped = flat.copy()
            jumped[on] = flat[flat[on]]
            if np.array_equal(jumped, flat):
                break
            flat = jumped
        new = flat.reshape(h, w)
        if np.array_equal(new, lab):
            break
        lab = new
    return np.where(m, lab, -1)


def largest_component(mask, connectivity=8):
    """Size in pixels of the largest connected component (0 if empty)."""
    lab = label_components(mask, connectivity)
    v = lab[lab >= 0]
    if v.size == 0:
        return 0
    return int(np.bincount(np.unique(v, return_inverse=True)[1]).max())


def frame_gate(ref, got, psnr_min=GATE_PSNR_MIN, frac_max=GATE_FRAC_MAX,
               d_frac=GATE_D_FRAC, d_region=GATE_D_REGION,
               region_max=GATE_REGION_MAX, connectivity=8):
    """Final-frame acceptance on uint8 images (H,W,C) or (B,H,W,C).

    PASS iff PSNR >= psnr_min dB, the fraction of PIXELS with any channel
    |d| > d_frac is <= frac_max, and no connected region (per frame,
    8-connected by default) of pixels with any channel |d| > d_region is
    larger than region_max pixels. Returns the measured values and `pass`.
    """
    r, g = _as_array(ref), _as_array(got)
    if r.shape != g.shape:
        return {"pass": False, "error": f"shape {r.shape} vs {g.shape}"}
    if r.ndim == 3:
        r, g = r[None], g[None]
    if r.ndim != 4:
        raise ValueError("frame_gate wants (H,W,C) or (B,H,W,C)")
    d = np.abs(r.astype(np.int16) - g.astype(np.int16))
    mse = float((d.astype(np.float64) ** 2).mean())
    psnr = _psnr(mse, 255.0)
    dpx = d.max(-1)
    frac = float((dpx > d_frac).mean())
    region = max(largest_component(dpx[i] > d_region, connectivity)
                 for i in range(dpx.shape[0]))
    ok = (psnr >= psnr_min) and (frac <= frac_max) and (region <= region_max)
    return {"pass": bool(ok), "psnr": psnr, "frac_over_4": frac,
            "max_region_over_16": int(region), "max_abs": int(d.max()),
            "thresholds": {"psnr_min": psnr_min, "frac_max": frac_max,
                           "region_max": region_max}}
