"""
Validación del análisis direccional contra el inventario de grietas
`web/toluca_pozos_grietasv2.kml`.

Idea (ruta A+B+E, §10 del TODO): si la metodología capta el fracturamiento,
sobre las grietas conocidas (LineStrings del KML) deberían cumplirse:

  1. Mayor ANISOTROPÍA `A` e `IAFD` que en puntos de control alejados de grietas.
  2. La ORIENTACIÓN de fractura estimada por el Hessiano (`azimut_fractura`)
     debería alinearse con el azimut real de la grieta (diferencia angular
     pequeña, módulo 180°).

Uso:
    python -m flujo.direccional.validacion
    python -m flujo.direccional.validacion --kml web/toluca_pozos_grietasv2.kml \
           --n-control 200 --k 2 --csv

Python puro: xml.etree + numpy + el cubo. Sin GDAL ni librerías KML externas.
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .. import configuracion as cfg
from .analisis_direccional import abrir_cubo, analizar_punto, indice_pixel

_M_LAT = 111_132.0
_M_LON = 111_320.0


# ---------------------------------------------------------------------------
# Parseo del KML
# ---------------------------------------------------------------------------

def _texto_coords(nodo) -> list[tuple[float, float]]:
    pts = []
    for tripleta in nodo.text.split():
        partes = tripleta.split(",")
        if len(partes) >= 2:
            pts.append((float(partes[0]), float(partes[1])))  # (lon, lat)
    return pts


def leer_kml(ruta: Path) -> tuple[list[dict], list[tuple[float, float]]]:
    """Devuelve (grietas, pozos).

    grietas: lista de dicts {coords:[(lon,lat)...], centro:(lon,lat),
             azimut: float} a partir de los LineString.
    pozos:   lista de (lon, lat) a partir de los Point.
    """
    txt = Path(ruta).read_text(encoding="utf-8", errors="replace")
    raiz = ET.fromstring(txt)
    # tolerar (o no) el namespace KML
    def local(tag): return tag.rsplit("}", 1)[-1]

    grietas, pozos = [], []
    for elem in raiz.iter():
        if local(elem.tag) == "LineString":
            coords = next((_texto_coords(c) for c in elem
                           if local(c.tag) == "coordinates"), [])
            if len(coords) >= 2:
                grietas.append(_describir_grieta(coords))
        elif local(elem.tag) == "Point":
            coords = next((_texto_coords(c) for c in elem
                           if local(c.tag) == "coordinates"), [])
            if coords:
                pozos.append(coords[0])
    return grietas, pozos


def _describir_grieta(coords: list[tuple[float, float]]) -> dict:
    arr = np.array(coords, dtype=np.float64)        # (n, 2) lon, lat
    lon0, lat0 = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    # a metros locales (Este, Norte) para el azimut por PCA
    x = (arr[:, 0] - lon0) * _M_LON * math.cos(math.radians(lat0))
    y = (arr[:, 1] - lat0) * _M_LAT
    cov = np.cov(np.vstack([x, y]))
    w, V = np.linalg.eigh(cov)
    vx, vy = V[:, 1]                                  # eje principal (Este, Norte)
    azimut = math.degrees(math.atan2(vx, vy)) % 180.0
    longitud = float(np.hypot(np.ptp(x), np.ptp(y)))
    return {"coords": coords, "centro": (lon0, lat0),
            "azimut": azimut, "longitud_m": longitud}


# ---------------------------------------------------------------------------
# Métrica angular
# ---------------------------------------------------------------------------

def dif_angular(a: float, b: float) -> float:
    """Diferencia entre dos orientaciones (módulo 180°), en [0, 90]."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------

def _mediana(vals: list[float]) -> float:
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def validar(kml: Path, n_control: int = 200, k: int = 2,
            dist_control_m: float = 500.0, semilla: int = 0,
            cubo: Path | str | None = None) -> dict:
    grietas, pozos = leer_kml(kml)
    rng = np.random.default_rng(semilla)

    with abrir_cubo(cubo) as hf:
        lats, lons = hf["lat"][:], hf["lon"][:]
        mascara = hf["mascara"][:]

        # --- puntos sobre grietas (centroide de cada LineString) ---
        res_g = []
        for g in grietas:
            lon, lat = g["centro"]
            if not (lats.min() <= lat <= lats.max()
                    and lons.min() <= lon <= lons.max()):
                continue
            try:
                r = analizar_punto(hf, lat, lon, k)
            except Exception:
                continue
            if not r["pixel"]["valido"]:
                continue
            af = r["hessiano"]["azimut_fractura"]
            res_g.append({
                "lon": lon, "lat": lat, "azimut_grieta": g["azimut"],
                "azimut_fractura": af,
                "dif_angular": dif_angular(af, g["azimut"]) if af is not None
                else None,
                "anisotropia": r["hessiano"]["anisotropia"],
                "iafd": r["iafd"], "estado": r["temporal"]["estado"],
            })

        # --- puntos de control alejados de toda grieta ---
        centros = np.array([g["centro"] for g in grietas], dtype=np.float64) \
            if grietas else np.empty((0, 2))
        res_c = []
        intentos = 0
        while len(res_c) < n_control and intentos < n_control * 40:
            intentos += 1
            lat = float(rng.uniform(lats.min(), lats.max()))
            lon = float(rng.uniform(lons.min(), lons.max()))
            if centros.size:
                dx = (centros[:, 0] - lon) * _M_LON * math.cos(math.radians(lat))
                dy = (centros[:, 1] - lat) * _M_LAT
                if float(np.min(np.hypot(dx, dy))) < dist_control_m:
                    continue
            iy, ix = indice_pixel(hf, lat, lon)
            if not mascara[iy, ix]:
                continue
            try:
                r = analizar_punto(hf, lat, lon, k)
            except Exception:
                continue
            res_c.append({"lon": lon, "lat": lat,
                          "anisotropia": r["hessiano"]["anisotropia"],
                          "iafd": r["iafd"], "estado": r["temporal"]["estado"]})

    resumen = {
        "n_grietas_kml": len(grietas),
        "n_pozos_kml": len(pozos),
        "n_grietas_validas": len(res_g),
        "n_control": len(res_c),
        "A_grietas": _mediana([x["anisotropia"] for x in res_g]),
        "A_control": _mediana([x["anisotropia"] for x in res_c]),
        "IAFD_grietas": _mediana([x["iafd"] for x in res_g]),
        "IAFD_control": _mediana([x["iafd"] for x in res_c]),
        "dif_angular_mediana": _mediana([x["dif_angular"] for x in res_g]),
        "frac_transitorio_grietas": (
            sum(x["estado"] == "transitorio" for x in res_g) / len(res_g)
            if res_g else float("nan")),
    }
    return {"resumen": resumen, "grietas": res_g, "control": res_c}


def _imprimir(rep: dict) -> None:
    s = rep["resumen"]
    print("=" * 64)
    print("VALIDACIÓN DIRECCIONAL CONTRA INVENTARIO DE GRIETAS")
    print("=" * 64)
    print(f"Grietas en KML (LineString)   : {s['n_grietas_kml']}")
    print(f"Pozos en KML (Point)          : {s['n_pozos_kml']}")
    print(f"Grietas con píxel válido      : {s['n_grietas_validas']}")
    print(f"Puntos de control             : {s['n_control']}")
    print("-" * 64)
    print(f"Anisotropía A  (mediana)  grietas={s['A_grietas']:.3f}  "
          f"control={s['A_control']:.3f}")
    print(f"IAFD           (mediana)  grietas={s['IAFD_grietas']:.3e}  "
          f"control={s['IAFD_control']:.3e}")
    print(f"Dif. angular fractura↔grieta (mediana): "
          f"{s['dif_angular_mediana']:.1f}°  (0=perfecto, 45=azar)")
    print(f"Fracción de grietas 'transitorio'     : "
          f"{s['frac_transitorio_grietas']:.2f}")
    print("-" * 64)
    # veredicto orientativo
    mejor_A = (math.isfinite(s["A_grietas"]) and math.isfinite(s["A_control"])
               and s["A_grietas"] > s["A_control"])
    align = (math.isfinite(s["dif_angular_mediana"])
             and s["dif_angular_mediana"] < 45.0)
    print(f"¿A mayor sobre grietas?       : {'SÍ' if mejor_A else 'no'}")
    print(f"¿Orientación mejor que azar?  : "
          f"{'SÍ' if align else 'no'} (mediana < 45°)")
    print("=" * 64)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kml", type=Path,
                   default=cfg.BASE_DIR / "web" / "toluca_pozos_grietasv2.kml")
    p.add_argument("--cubo", type=Path, default=None,
                   help="ruta a un cubo_subsidencia.h5 alternativo "
                        "(por defecto el configurado)")
    p.add_argument("--n-control", type=int, default=200)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--dist-control-m", type=float, default=500.0)
    p.add_argument("--csv", action="store_true",
                   help="volcar el detalle a hipercubo/exportaciones/")
    args = p.parse_args()
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    rep = validar(args.kml, args.n_control, args.k, args.dist_control_m,
                  cubo=args.cubo)
    _imprimir(rep)

    if args.csv:
        cfg.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        dst = cfg.EXPORT_DIR / "validacion_direccional_grietas.csv"
        with open(dst, "w", encoding="utf-8") as f:
            f.write("tipo,lon,lat,anisotropia,iafd,estado,"
                    "azimut_grieta,azimut_fractura,dif_angular\n")
            for x in rep["grietas"]:
                f.write(f"grieta,{x['lon']:.6f},{x['lat']:.6f},"
                        f"{x['anisotropia']},{x['iafd']},{x['estado']},"
                        f"{x['azimut_grieta']:.1f},{x['azimut_fractura']},"
                        f"{x['dif_angular']}\n")
            for x in rep["control"]:
                f.write(f"control,{x['lon']:.6f},{x['lat']:.6f},"
                        f"{x['anisotropia']},{x['iafd']},{x['estado']},,,\n")
        print(f"\nDetalle CSV: {dst}")


if __name__ == "__main__":
    main()
