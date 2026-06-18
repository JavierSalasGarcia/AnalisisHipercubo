"""
Comparación A/B reproducible de dos hipercubos (p. ej. ENLACES_POR_IMAGEN=1 vs
=2), para decidir objetivamente si vale la pena recalcular toda la serie.

Combina dos familias de métricas:
  · QC InSAR clásico  (de cada cubo): nº épocas, rango de fechas, % de píxeles
    válidos, dispersión de velocidad p5–p95 (proxy de ruido), velocidad mediana.
  · Validación direccional contra el inventario de grietas (módulo validacion):
    contraste de anisotropía A grietas↔control, error angular de orientación,
    IAFD, fracción de grietas clasificadas 'transitorio'.

Uso típico (tras procesar ENLACES=2 y reconstruir el cubo nuevo):
    python -m flujo.direccional.comparar_cubos \
        --a hipercubo/comparacion_enlaces1/cubo_subsidencia.h5 \
        --b hipercubo/cubo_subsidencia.h5

Python puro: numpy + h5py + el módulo de validación. Sin dependencias externas.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import h5py
import numpy as np

from .. import configuracion as cfg
from .analisis_direccional import abrir_cubo
from .validacion import validar


def qc_cubo(ruta: Path | str) -> dict:
    """Control de calidad InSAR de un cubo (independiente de las grietas)."""
    with abrir_cubo(ruta) as hf:
        fechas = [f.decode() for f in hf["fechas"][:]]
        mascara = hf["mascara"][:].astype(bool)
        vel = hf["velocidad"][:]
        v = vel[mascara & np.isfinite(vel)]
        ny, nx = mascara.shape
        p5, p50, p95 = (np.percentile(v, [5, 50, 95]).tolist()
                        if v.size else [float("nan")] * 3)
    return {
        "n_epocas": len(fechas),
        "fecha_ini": fechas[0] if fechas else "—",
        "fecha_fin": fechas[-1] if fechas else "—",
        "pct_validos": 100.0 * mascara.mean(),
        "vel_p5": p5, "vel_p50": p50, "vel_p95": p95,
        "vel_disp_p5_p95": p95 - p5,
    }


def comparar(a: Path, b: Path, kml: Path, n_control: int, k: int,
             dist_control_m: float) -> dict:
    qa, qb = qc_cubo(a), qc_cubo(b)
    # mismo kml, mismas semillas → control reproducible para ambos
    va = validar(kml, n_control, k, dist_control_m, cubo=a)["resumen"]
    vb = validar(kml, n_control, k, dist_control_m, cubo=b)["resumen"]
    return {"a": {"qc": qa, "val": va, "ruta": str(a)},
            "b": {"qc": qb, "val": vb, "ruta": str(b)}}


def _fila(nombre: str, va, vb, fmt="{:.3f}", mejor: str | None = None) -> str:
    def f(v):
        try:
            return fmt.format(v) if v is not None and math.isfinite(v) else "—"
        except (ValueError, TypeError):
            return "—"
    marca = ""
    if mejor and all(isinstance(x, (int, float)) and math.isfinite(x)
                     for x in (va, vb)):
        if mejor == "mayor":
            marca = "  B↑" if vb > va else ("  A↑" if va > vb else "  =")
        elif mejor == "menor":
            marca = "  B↑" if vb < va else ("  A↑" if va < vb else "  =")
    return f"{nombre:<34}{f(va):>14}{f(vb):>14}{marca}"


def _imprimir(rep: dict) -> None:
    a, b = rep["a"], rep["b"]
    qa, qb, va, vb = a["qc"], b["qc"], a["val"], b["val"]
    print("=" * 78)
    print("COMPARACIÓN A/B DE HIPERCUBOS")
    print(f"  A (referencia): {a['ruta']}")
    print(f"  B (candidato) : {b['ruta']}")
    print("=" * 78)
    print(f"{'Métrica':<34}{'A':>14}{'B':>14}   mejor")
    print("-" * 78)
    print("· QC InSAR")
    print(_fila("  épocas", qa["n_epocas"], qb["n_epocas"], "{:.0f}", "mayor"))
    print(f"{'  rango fechas':<34}"
          f"{qa['fecha_ini']+'→'+qa['fecha_fin']:>14}"
          f"{qb['fecha_ini']+'→'+qb['fecha_fin']:>14}")
    print(_fila("  % píxeles válidos", qa["pct_validos"], qb["pct_validos"],
                "{:.1f}", "mayor"))
    print(_fila("  vel. dispersión p5–p95 (ruido)", qa["vel_disp_p5_p95"],
                qb["vel_disp_p5_p95"], "{:.1f}", "menor"))
    print(_fila("  vel. mediana mm/año", qa["vel_p50"], qb["vel_p50"], "{:.2f}"))
    print("· Validación direccional vs grietas")
    print(_fila("  grietas con píxel válido", va["n_grietas_validas"],
                vb["n_grietas_validas"], "{:.0f}", "mayor"))
    print(_fila("  A grietas (mediana)", va["A_grietas"], vb["A_grietas"],
                "{:.3f}"))
    print(_fila("  A control (mediana)", va["A_control"], vb["A_control"],
                "{:.3f}"))
    contraste_a = (va["A_grietas"] - va["A_control"]
                   if all(math.isfinite(x) for x in
                          (va["A_grietas"], va["A_control"])) else float("nan"))
    contraste_b = (vb["A_grietas"] - vb["A_control"]
                   if all(math.isfinite(x) for x in
                          (vb["A_grietas"], vb["A_control"])) else float("nan"))
    print(_fila("  contraste A (grietas−control)", contraste_a, contraste_b,
                "{:+.3f}", "mayor"))
    print(_fila("  error angular fractura (°)", va["dif_angular_mediana"],
                vb["dif_angular_mediana"], "{:.1f}", "menor"))
    print(_fila("  fracción 'transitorio'", va["frac_transitorio_grietas"],
                vb["frac_transitorio_grietas"], "{:.2f}"))
    print("-" * 78)

    # veredicto orientativo
    señales = []
    if math.isfinite(contraste_a) and math.isfinite(contraste_b):
        señales.append(contraste_b > contraste_a + 0.02)
    if all(math.isfinite(x) for x in
           (va["dif_angular_mediana"], vb["dif_angular_mediana"])):
        señales.append(vb["dif_angular_mediana"] < va["dif_angular_mediana"] - 2)
    if math.isfinite(qa["vel_disp_p5_p95"]) and math.isfinite(qb["vel_disp_p5_p95"]):
        señales.append(qb["vel_disp_p5_p95"] < qa["vel_disp_p5_p95"] * 0.95)
    n_mejora = sum(bool(x) for x in señales)
    print(f"Señales de mejora en B: {n_mejora}/{len(señales)}.")
    if n_mejora >= 2:
        print("→ Diferencia apreciable: justifica recalcular a ENLACES=2 la "
              "serie completa.")
    elif n_mejora == 1:
        print("→ Mejora marginal: la palanca probablemente sea EXTENDER la "
              "serie (pares pendientes), no densificarla.")
    else:
        print("→ Sin mejora clara: no compensa el coste de ENLACES=2 en este "
              "tramo; prioriza procesar los pares pendientes.")
    print("=" * 78)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=Path,
                   default=cfg.SALIDA_DIR / "comparacion_enlaces1"
                   / "cubo_subsidencia.h5",
                   help="cubo de referencia (ENLACES=1)")
    p.add_argument("--b", type=Path, default=cfg.CUBO_H5,
                   help="cubo candidato (ENLACES=2)")
    p.add_argument("--kml", type=Path,
                   default=cfg.BASE_DIR / "web" / "toluca_pozos_grietasv2.kml")
    p.add_argument("--n-control", type=int, default=200)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--dist-control-m", type=float, default=500.0)
    args = p.parse_args()
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    rep = comparar(args.a, args.b, args.kml, args.n_control, args.k,
                   args.dist_control_m)
    _imprimir(rep)


if __name__ == "__main__":
    main()
