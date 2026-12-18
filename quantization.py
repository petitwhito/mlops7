"""Quantification scalaire affine 8 bits (extrait corrigé du notebook).

Schéma : 256 codes ``uint8`` (0..255) répartis uniformément sur
``[min_range, max_range]`` :

    scale = (max_range - min_range) / 255
    code  = clip(round((value - min_range) / scale), 0, 255)
    value ≈ min_range + code * scale

Les valeurs hors plage saturent sur les bornes (elles ne « wrappent »
pas). Pour toute valeur dans la plage, l'erreur de reconstruction est
au plus ``scale / 2`` (à l'arrondi float32 près).
"""

import numpy as np

_BITS = 8
_QMAX = 2**_BITS - 1  # 255


def _scale(min_range, max_range):
    min_range = float(min_range)
    max_range = float(max_range)
    if not (np.isfinite(min_range) and np.isfinite(max_range)):
        raise ValueError("min_range and max_range must be finite")
    if max_range <= min_range:
        raise ValueError("max_range must be greater than min_range")
    return min_range, (max_range - min_range) / _QMAX


def quantize(float_value, min_range, max_range):
    """Quantize values onto uint8 codes for the range [min_range, max_range].

    Values outside the range saturate to code 0 or 255. Returns a
    ``numpy.uint8`` array (0-d for a scalar input).
    """
    min_range, scale = _scale(min_range, max_range)
    values = np.asarray(float_value, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("float_value must contain only finite values")
    codes = np.rint((values - min_range) / scale)
    return np.clip(codes, 0, _QMAX).astype(np.uint8)


def to_float(uint_values, min_range, max_range):
    """Reconstruct float32 values from uint8 codes (inverse of quantize)."""
    min_range, scale = _scale(min_range, max_range)
    codes = np.asarray(uint_values)
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("uint_values must contain integer codes")
    if codes.size and (codes.min() < 0 or codes.max() > _QMAX):
        raise ValueError("uint_values codes must lie in [0, 255]")
    return (min_range + codes.astype(np.float64) * scale).astype(np.float32)


# Explicit alias: the notebook's name is kept above for drop-in use.
dequantize = to_float


def quantization_error_stats(values, min_range, max_range):
    """Return (mean, std) of the absolute reconstruction error."""
    values = np.asarray(values, dtype=np.float64)
    reconstructed = to_float(quantize(values, min_range, max_range),
                             min_range, max_range)
    errors = np.abs(values - reconstructed)
    return float(errors.mean()), float(errors.std())
