"""
Mapa de SUSCEPTIBILIDAD de agrietamiento (sin calibrar) sobre todo el cubo.

Materializa el "Mapa de IAFD" del TODO §6 de forma VECTORIZADA (numpy sobre la
malla completa, no punto a punto): donde la subsidencia es espacialmente
**diferencial / curva** hay tracción horizontal → propensión a fisura; donde es
uniforme (curvatura ≈ 0) no. Es la hipótesis del proyecto, respaldada por la
literatura (USGS, Xi'an, San Joaquin).

Índice por píxel:
    S(p) = |C*(p)|  ·  f_actividad(p)
  - |C*|         = mayor curvatura (en magnitud) del campo base, vía el Hessiano
                   local por diferencias finitas (proxy de la subsidencia
                   diferencial / tracción).
  - f_actividad  = peso por actividad (por defecto |velocidad|): pondera más las
                   zonas que se mueven, menos las quietas.
El resultado se normaliza a [0, 1] (recorte al percentil 98 para que valores
extremos no aplasten la escala). Es una **susceptibilidad relativa**, NO una
probabilidad calibrada: independiente del inventario de grietas, de modo que
superponerlo al KML es una validación honesta (no circular).

Salida GeoTIFF (float32, EPSG:4326) para abrir en QGIS y superponer a
`web/toluca_pozos_grietasv2.kml`.

Uso:
    python -m flujo.direccional.mapa_susceptibilidad
    python -m flujo.direccional.mapa_susceptibilidad --paso 2 --suavizar-campo 5
    python -m flujo.direccional.mapa_susceptibilidad --base acumulado --validar

Python puro: numpy + h5py + el exportador GeoTIFF existente.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from .. import configuracion as cfg, consulta

_M_LAT = 111_132.0
_M_LON = 111_320.0


def _media_movil_temporal(d: np.ndarray, n: int) -> np.ndarray:
    """
    Suavizado TEMPORAL: media móvil de ventana `n` épocas a lo largo del eje 0
    (tiempo), por píxel, ignorando NaN. NO toca la resolución espacial — solo
    promedia cada píxel consigo mismo en fechas vecinas, atenuando el ruido
    atmosférico (aleatorio en el tiempo) y conservando la señal persistente.
    """
    if n < 3:
        return d
    r = n // 2
    valido = np.isfinite(d).astype(np.float64)
    base = np.where(np.isfinite(d), d, 0.0)
    suma = np.zeros_like(base)
    cuenta = np.zeros_like(base)
    for s in range(-r, r + 1):
        suma += np.roll(base, s, axis=0)
        cuenta += np.roll(valido, s, axis=0)
    return np.divide(suma, cuenta, out=np.full_like(d, np.nan), where=cuenta > 0)


def _velocidad_suavizada_temporal(hf, suavizar_tiempo: int,
                                  bloque: int = 256) -> np.ndarray:
    """
    Campo de velocidad LOS [mm/año] recalculado por píxel sobre toda la serie,
    con suavizado TEMPORAL opcional previo. Vectorizado y por bloques de filas
    (no carga el cubo entero en RAM). Preserva la resolución espacial: cada
    píxel mantiene su valor propio, solo se le quita ruido en el tiempo.
    """
    nt, ny, nx = hf["desplazamiento"].shape
    dias = hf["dias"][:].astype(np.float64)
    t = (dias - dias.mean()).reshape(-1, 1, 1)
    vel = np.full((ny, nx), np.nan, dtype=np.float32)
    for f0 in range(0, ny, bloque):
        f1 = min(f0 + bloque, ny)
        d = hf["desplazamiento"][:, f0:f1, :].astype(np.float64) * 1000.0  # mm
        d = _media_movil_temporal(d, suavizar_tiempo)
        fin = np.isfinite(d)
        tt = np.where(fin, t, 0.0)
        dd = np.where(fin, d, 0.0)
        n = fin.sum(0)
        St, Sd = tt.sum(0), dd.sum(0)
        Stt, Std = (tt * tt).sum(0), (tt * dd).sum(0)
        denom = n * Stt - St * St
        pend = np.divide(n * Std - St * Sd, denom,
                         out=np.full(d.shape[1:], np.nan), where=denom > 1e-9)
        vel[f0:f1, :] = (pend * 365.25).astype(np.float32)   # mm/día → mm/año
    return vel


def _suavizar_campo(F: np.ndarray, tam: int) -> np.ndarray:
    """Suavizado ESPACIAL de media tam×tam ignorando NaN. ATENÚA la resolución
    espacial (emborrona discontinuidades), así que se usa lo mínimo posible —
    solo para estabilizar las diferencias finitas del Hessiano. El grueso del
    ruido se quita en el dominio temporal (ver _velocidad_suavizada_temporal)."""
    if tam < 3:
        return F
    r = tam // 2
    valido = np.isfinite(F).astype(np.float32)
    base = np.where(np.isfinite(F), F, 0.0).astype(np.float32)
    suma = np.zeros_like(base)
    cuenta = np.zeros_like(base)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            suma += np.roll(np.roll(base, dy, 0), dx, 1)
            cuenta += np.roll(np.roll(valido, dy, 0), dx, 1)
    out = np.divide(suma, cuenta, out=np.full_like(base, np.nan), where=cuenta > 0)
    out[~np.isfinite(F)] = np.nan
    return out


def calcular_susceptibilidad(
    hf,
    base: str = "velocidad",
    peso_actividad: bool = True,
    suavizar_campo: int = 3,
    rellenar: int = 8,
    suavizar_tiempo: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Devuelve (susceptibilidad [0,1], lats, lons).

    base: 'velocidad' (mm/año, promedio temporal robusto — recomendado) o
          'acumulado' (desplazamiento de la última época, mm — muy ruidoso).
    suavizar_tiempo: ventana de suavizado TEMPORAL por píxel (épocas). Reduce el
          ruido atmosférico SIN degradar la resolución espacial. Solo aplica a
          base='velocidad'. 0 = usar la velocidad del cubo tal cual.
    suavizar_campo: suavizado ESPACIAL antes del Hessiano (px). Degrada la
          resolución; se usa el mínimo (3) solo para estabilizar las derivadas.
    """
    lats, lons = hf["lat"][:], hf["lon"][:]
    mascara = hf["mascara"][:].astype(bool)
    vel = hf["velocidad"][:].astype(np.float64)

    if base == "acumulado":
        F = hf["desplazamiento"][-1].astype(np.float64) * 1000.0   # mm
    elif suavizar_tiempo >= 3:
        # Suavizado TEMPORAL: velocidad recalculada quitando ruido en el tiempo,
        # preservando la resolución espacial (la vía correcta para no perder el
        # detalle puntual de las discontinuidades).
        F = _velocidad_suavizada_temporal(hf, suavizar_tiempo).astype(np.float64)
    else:
        F = vel.copy()                                             # mm/año
    F[~mascara] = np.nan

    # Rellenar huecos pequeños y un suavizado espacial MÍNIMO antes del Hessiano
    # (las diferencias finitas de 2º orden necesitan algo de regularización;
    # el grueso del ruido ya se quitó en el dominio temporal).
    if rellenar > 0:
        F = consulta._rellenar_huecos(F.astype(np.float32), rellenar).astype(np.float64)
    F = _suavizar_campo(F, suavizar_campo)

    # Paso de malla en metros (dx depende de la latitud; varía <0.1% en el AOI).
    dlat = float(abs(lats[1] - lats[0])); dy_m = dlat * _M_LAT
    dlon = float(abs(lons[1] - lons[0]))
    latm = float((lats.min() + lats.max()) / 2.0)
    dx_m = dlon * _M_LON * math.cos(math.radians(latm))

    # Hessiano por diferencias finitas (en metros). El signo de los ejes no
    # importa para la magnitud de la curvatura.
    Fx = np.gradient(F, dx_m, axis=1)
    Fy = np.gradient(F, dy_m, axis=0)
    Fxx = np.gradient(Fx, dx_m, axis=1)
    Fyy = np.gradient(Fy, dy_m, axis=0)
    Fxy = np.gradient(Fx, dy_m, axis=0)

    # Eigenvalores del Hessiano 2×2 (forma cerrada, vectorizada).
    tr = (Fxx + Fyy) / 2.0
    disc = np.sqrt(((Fxx - Fyy) / 2.0) ** 2 + Fxy ** 2)
    lam1 = tr + disc
    lam2 = tr - disc
    c_star = np.maximum(np.abs(lam1), np.abs(lam2))      # |curvatura| dominante

    susc = c_star
    if peso_actividad:
        act = np.abs(vel)
        p98a = np.nanpercentile(act[mascara], 98) if mascara.any() else 1.0
        act_n = np.clip(act / (p98a + 1e-12), 0.0, 1.0)
        susc = susc * act_n

    susc[~mascara] = np.nan
    # Normalizar a [0,1] por el percentil 98 (robusto a valores extremos).
    fin = np.isfinite(susc)
    if fin.any():
        p98 = np.nanpercentile(susc[fin], 98)
        susc = np.clip(susc / (p98 + 1e-12), 0.0, 1.0)
    susc[~mascara] = np.nan
    return susc.astype(np.float32), lats, lons


def exportar(hf, formato: str = "tif", paso: int = 1, rellenar_salida: int = 0,
             suavizar_salida: int = 0, base: str = "velocidad",
             peso_actividad: bool = True, suavizar_campo: int = 3,
             suavizar_tiempo: int = 5) -> Path:
    """Calcula y exporta el mapa (reusa el exportador de consulta.py)."""
    susc, lats, lons = calcular_susceptibilidad(
        hf, base, peso_actividad, suavizar_campo,
        suavizar_tiempo=suavizar_tiempo)
    base_nombre = cfg.EXPORT_DIR / f"susceptibilidad_agrietamiento_{base}"
    return consulta._escribir_capa(
        susc, lats, lons, base_nombre, "SUSCEPT", formato, paso,
        umbral=0.0, rellenar=rellenar_salida, suavizar=suavizar_salida)


def validar_contra_grietas(hf, susc: np.ndarray, lats: np.ndarray,
                           lons: np.ndarray, n_control: int = 300) -> dict:
    """
    Validación honesta (no circular): compara la susceptibilidad MEDIA sobre las
    grietas del inventario contra puntos de control alejados.
    """
    from .validacion import leer_kml
    from .analisis_direccional import indice_pixel
    grietas, _ = leer_kml(cfg.BASE_DIR / "web" / "toluca_pozos_grietasv2.kml")
    rng = np.random.default_rng(0)

    def en(lat, lon):
        try:
            iy, ix = indice_pixel(hf, lat, lon)
            v = susc[iy, ix]
            return float(v) if np.isfinite(v) else None
        except Exception:
            return None

    s_gr = [en(*reversed(g["centro"])) for g in grietas]   # centro=(lon,lat)
    s_gr = [v for v in s_gr if v is not None]
    centros = np.array([g["centro"] for g in grietas])
    s_ct = []
    intentos = 0
    while len(s_ct) < n_control and intentos < n_control * 40:
        intentos += 1
        lat = float(rng.uniform(lats.min(), lats.max()))
        lon = float(rng.uniform(lons.min(), lons.max()))
        dx = (centros[:, 0] - lon) * _M_LON * math.cos(math.radians(lat))
        dy = (centros[:, 1] - lat) * _M_LAT
        if float(np.min(np.hypot(dx, dy))) < 500.0:
            continue
        v = en(lat, lon)
        if v is not None:
            s_ct.append(v)
    return {
        "n_grietas": len(s_gr), "n_control": len(s_ct),
        "susc_media_grietas": float(np.mean(s_gr)) if s_gr else float("nan"),
        "susc_media_control": float(np.mean(s_ct)) if s_ct else float("nan"),
        "susc_mediana_grietas": float(np.median(s_gr)) if s_gr else float("nan"),
        "susc_mediana_control": float(np.median(s_ct)) if s_ct else float("nan"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", choices=["velocidad", "acumulado"], default="velocidad")
    p.add_argument("--formato", choices=["tif", "asc", "shp", "csv"], default="tif")
    p.add_argument("--paso", type=int, default=1)
    p.add_argument("--suavizar-tiempo", type=int, default=5,
                   help="suavizado TEMPORAL por píxel (épocas); NO degrada la "
                        "resolución espacial. Solo con --base velocidad")
    p.add_argument("--suavizar-campo", type=int, default=3,
                   help="suavizado ESPACIAL antes del Hessiano (px, impar); "
                        "degrada la resolución, usar el mínimo")
    p.add_argument("--rellenar-salida", type=int, default=0)
    p.add_argument("--suavizar-salida", type=int, default=0)
    p.add_argument("--sin-actividad", action="store_true",
                   help="solo curvatura, sin pesar por velocidad")
    p.add_argument("--validar", action="store_true",
                   help="comparar susceptibilidad grietas vs control (no circular)")
    args = p.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    from .analisis_direccional import abrir_cubo
    with abrir_cubo() as hf:
        if args.validar:
            susc, lats, lons = calcular_susceptibilidad(
                hf, args.base, not args.sin_actividad, args.suavizar_campo,
                suavizar_tiempo=args.suavizar_tiempo)
            r = validar_contra_grietas(hf, susc, lats, lons)
            print("VALIDACIÓN susceptibilidad (no calibrada) vs inventario:")
            print(f"  grietas (n={r['n_grietas']}):  media={r['susc_media_grietas']:.3f}"
                  f"  mediana={r['susc_mediana_grietas']:.3f}")
            print(f"  control (n={r['n_control']}):  media={r['susc_media_control']:.3f}"
                  f"  mediana={r['susc_mediana_control']:.3f}")
            ratio = (r['susc_media_grietas'] / r['susc_media_control']
                     if r['susc_media_control'] else float('nan'))
            print(f"  razón grietas/control = {ratio:.2f}x  "
                  f"({'discrimina' if ratio > 1.1 else 'no discrimina'})")
        salida = exportar(hf, args.formato, args.paso, args.rellenar_salida,
                          args.suavizar_salida, args.base,
                          not args.sin_actividad, args.suavizar_campo,
                          args.suavizar_tiempo)
        print(f"Mapa de susceptibilidad: {salida} "
              f"({salida.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
