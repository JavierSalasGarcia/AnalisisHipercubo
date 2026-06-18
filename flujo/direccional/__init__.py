"""
Análisis direccional de fracturamiento y estado de subsidencia.

Módulo independiente que opera EXCLUSIVAMENTE sobre el hipercubo
`cubo_subsidencia.h5` (no necesita el stack de pares ni SNAP). Implementa la
"ruta recomendada A + B + E" del TODO.md:

  A — Gradiente y curvatura direccional escalar (§4.1–4.2).
  B — Tensor de curvatura (Hessiano) + índice de anisotropía y dirección de
      fractura (§4.3).
  E — Series temporales: ajuste de consolidación de Terzaghi, índice de
      estacionariedad S, test de Mann–Kendall y pendiente de Sen (§5), para
      clasificar el punto como transitorio o estacionario.

Todo en Python puro: numpy + h5py + stdlib (sin scipy, sin GDAL, sin MintPy).
"""

from .analisis_direccional import (  # noqa: F401
    DIRS,
    analizar_punto,
    abrir_cubo,
    extraer_ventana,
    gradiente_direccional,
    curvatura_direccional,
    hessiano_local,
    serie_metricas,
    ajuste_terzaghi,
    indice_estacionariedad,
    mann_kendall,
    sen_slope,
    clasificar_estado,
    iafd,
)
