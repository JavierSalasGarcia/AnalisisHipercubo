"""
Aplicación local de consulta del hipercubo de subsidencia.

Modos de uso (desde D:/Toluca):

  # Información general del cubo
  python -m flujo.consulta info

  # Histórico de subsidencia del píxel más cercano a una coordenada
  python -m flujo.consulta serie --lat 19.2926 --lon -99.6569
  python -m flujo.consulta serie --lat 19.2926 --lon -99.6569 --csv serie.csv

  # Mapa de subsidencia acumulada entre dos fechas (shapefile / ASCII grid / CSV)
  python -m flujo.consulta mapa --fecha1 2017-02-18 --fecha2 2019-02-13 \
         --formato shp --paso 5 --umbral 5

  # Servidor web local (interfaz gráfica en el navegador)
  python -m flujo.consulta web

Todo se resuelve con numpy + h5py + stdlib: sin GDAL, sin geopandas.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import h5py
import numpy as np

from . import configuracion as cfg, geotiff_min, shapefile_min
from .direccional import web as direccional_web


# ---------------------------------------------------------------------------
# Acceso al cubo
# ---------------------------------------------------------------------------

def _abrir() -> h5py.File:
    if not cfg.CUBO_H5.exists():
        sys.exit(f"No existe {cfg.CUBO_H5}. "
                 "Construirlo con: python -m flujo.orquestador --invertir")
    return h5py.File(cfg.CUBO_H5, "r")


def _abrir_lectura() -> h5py.File:
    """Abre el cubo en lectura para una petición web (lanza excepción legible
    en vez de salir). El servidor NO retiene el archivo entre peticiones, de
    modo que se puede reconstruir el cubo (--invertir) con la web abierta."""
    if not cfg.CUBO_H5.exists():
        raise FileNotFoundError(
            "El cubo aún no existe; constrúyelo con: "
            "python -m flujo.orquestador --invertir")
    try:
        return h5py.File(cfg.CUBO_H5, "r")
    except OSError:
        raise RuntimeError(
            "El cubo se está reconstruyendo; reintenta en unos segundos.")


def _fechas(hf: h5py.File) -> list[str]:
    return [f.decode() for f in hf["fechas"][:]]


def _indice_pixel(hf: h5py.File, lat: float, lon: float) -> tuple[int, int]:
    lats, lons = hf["lat"][:], hf["lon"][:]
    if not (lats.min() <= lat <= lats.max() and lons.min() <= lon <= lons.max()):
        raise ValueError(
            f"Coordenada ({lat:.4f}, {lon:.4f}) fuera del área de estudio "
            f"[{lats.min():.3f}–{lats.max():.3f} N, {lons.min():.3f}–{lons.max():.3f} E]"
        )
    return int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons - lon)))


def _indice_fecha(fechas: list[str], texto: str) -> int:
    """Época más cercana a una fecha 'YYYY-MM-DD' o 'YYYYMMDD'."""
    objetivo = datetime.strptime(texto.replace("-", ""), "%Y%m%d")
    dias = [abs((datetime.strptime(f, "%Y%m%d") - objetivo).days) for f in fechas]
    return int(np.argmin(dias))


def serie_pixel(hf: h5py.File, lat: float, lon: float) -> dict:
    iy, ix = _indice_pixel(hf, lat, lon)
    valores_m = hf["desplazamiento"][:, iy, ix]
    return {
        "lat_pixel": float(hf["lat"][iy]),
        "lon_pixel": float(hf["lon"][ix]),
        "valido": bool(hf["mascara"][iy, ix]),
        "velocidad_mm_anio": float(np.nan_to_num(hf["velocidad"][iy, ix])),
        "fechas": _fechas(hf),
        "mm": [None if not np.isfinite(v) else round(float(v) * 1000.0, 2)
               for v in valores_m],
    }


# ---------------------------------------------------------------------------
# Exportación de mapas
# ---------------------------------------------------------------------------

def _rellenar_huecos(arr: np.ndarray, iteraciones: int) -> np.ndarray:
    """
    Rellena los NaN con el promedio de los vecinos válidos, iterativamente.
    Cada iteración expande el dato ~1 píxel; limitar las iteraciones evita
    extrapolar lejos de las observaciones (no inventa datos a gran distancia).
    """
    a = arr.astype(np.float32).copy()
    for _ in range(int(iteraciones)):
        hueco = ~np.isfinite(a)
        if not hueco.any():
            break
        valido = np.isfinite(a).astype(np.float32)
        base = np.where(np.isfinite(a), a, 0.0).astype(np.float32)
        suma = np.zeros_like(a)
        cuenta = np.zeros_like(a)
        for eje, despl in ((0, 1), (0, -1), (1, 1), (1, -1)):
            suma += np.roll(base, despl, axis=eje)
            cuenta += np.roll(valido, despl, axis=eje)
        promedio = np.divide(suma, cuenta, out=np.full_like(a, np.nan),
                             where=cuenta > 0)
        a = np.where(hueco & (cuenta > 0), promedio, a)
    return a


def _suavizar_mediana(arr: np.ndarray, tam: int) -> np.ndarray:
    """
    Filtro de mediana de ventana `tam`×`tam` (tam impar), ignorando NaN.
    Reduce el moteado sal-y-pimienta preservando bordes mejor que un promedio.

    ADVERTENCIA: suaviza el dato — los valores resultantes ya no son la
    medición de un solo píxel sino la mediana de su vecindad, por lo que se
    pierde resolución espacial y se atenúan deformaciones pequeñas o muy
    localizadas. Úsalo para visualización, no para medir un punto concreto
    (para eso usa la consulta de serie del píxel).
    """
    if tam < 3:
        return arr
    r = tam // 2
    capas = [np.roll(np.roll(arr, dy, 0), dx, 1)
             for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    import warnings
    with warnings.catch_warnings():           # ventanas todo-NaN → NaN (normal)
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(capas), axis=0).astype(np.float32)


def _escribir_capa(
    valores: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    base: Path,
    campo: str,
    formato: str,
    paso: int,
    umbral: float,
    rellenar: int,
    suavizar: int = 0,
) -> Path:
    """
    Escribe una capa 2D georreferenciada (`valores`, fila 0 = norte) en el
    formato pedido. Núcleo común a los mapas de diferencia y de velocidad.
    `campo` es el nombre del atributo en shp/csv (p. ej. HUND_MM, VEL_MMA).
    """
    if paso > 1:
        valores = valores[::paso, ::paso]
        lats, lons = lats[::paso], lons[::paso]
    if rellenar > 0:
        valores = _rellenar_huecos(valores, rellenar)
    if suavizar and suavizar >= 3:
        valores = _suavizar_mediana(valores, suavizar)

    cfg.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    paso_lat = float(abs(lats[0] - lats[1])) if lats.size > 1 else cfg.PASO_GRADOS
    paso_lon = float(abs(lons[1] - lons[0])) if lons.size > 1 else cfg.PASO_GRADOS

    if formato == "tif":
        return geotiff_min.escribir_geotiff(
            base, valores.astype(np.float32),
            lon_oeste_centro=float(lons[0]), lat_norte_centro=float(lats[0]),
            paso_lon=paso_lon, paso_lat=paso_lat,
        )

    if formato == "asc":
        salida = base.with_suffix(".asc")
        with open(salida, "w", encoding="ascii") as f:
            f.write(f"ncols {lons.size}\nnrows {lats.size}\n")
            f.write(f"xllcorner {lons[0] - paso_lon / 2:.8f}\n")
            f.write(f"yllcorner {lats[-1] - paso_lat / 2:.8f}\n")
            f.write(f"cellsize {paso_lon:.10f}\nNODATA_value -9999\n")
            np.savetxt(f, np.nan_to_num(valores, nan=-9999.0), fmt="%.2f")
        base.with_suffix(".prj").write_text(shapefile_min._WGS84_PRJ, "ascii")
        return salida

    # shp / csv: lista de puntos válidos sobre el umbral
    sel = np.isfinite(valores) & (np.abs(valores) >= umbral)
    fil, col = np.nonzero(sel)
    if fil.size == 0:
        raise ValueError("Ningún píxel cumple el umbral solicitado")
    if fil.size > 4_000_000:
        raise ValueError(
            f"{fil.size:,} puntos es excesivo; aumente --paso o --umbral")
    p_lons, p_lats, p_val = lons[col], lats[fil], valores[fil, col]

    if formato == "csv":
        salida = base.with_suffix(".csv")
        with open(salida, "w", encoding="utf-8") as f:
            f.write(f"lon,lat,{campo.lower()}\n")
            np.savetxt(f, np.column_stack([p_lons, p_lats, p_val]),
                       fmt="%.6f,%.6f,%.2f")
        return salida

    if formato == "shp":
        shapefile_min.escribir_puntos(base, p_lons, p_lats, {campo: p_val})
        salida = base.with_suffix(".zip")
        with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
            for ext in (".shp", ".shx", ".dbf", ".prj"):
                z.write(base.with_suffix(ext), base.with_suffix(ext).name)
                base.with_suffix(ext).unlink()
        return salida

    raise ValueError(f"Formato no soportado: {formato}")


def exportar_mapa(
    hf: h5py.File,
    fecha1: str,
    fecha2: str,
    formato: str = "tif",
    paso: int = 2,
    umbral_mm: float = 0.0,
    rellenar: int = 0,
    suavizar: int = 0,
) -> Path:
    """
    Subsidencia ACUMULADA entre dos fechas → archivo en EXPORT_DIR.
    formato: tif (GeoTIFF) | asc (ASCII grid) | shp (puntos) | csv
    """
    fechas = _fechas(hf)
    t1, t2 = _indice_fecha(fechas, fecha1), _indice_fecha(fechas, fecha2)
    if t1 == t2:
        raise ValueError("Las dos fechas resuelven a la misma época del cubo")
    if t1 > t2:
        t1, t2 = t2, t1

    diff_mm = (hf["desplazamiento"][t2] - hf["desplazamiento"][t1]) * 1000.0
    diff_mm[~hf["mascara"][:].astype(bool)] = np.nan
    base = cfg.EXPORT_DIR / f"subsidencia_{fechas[t1]}_{fechas[t2]}"
    return _escribir_capa(diff_mm, hf["lat"][:], hf["lon"][:], base, "HUND_MM",
                          formato, paso, umbral_mm, rellenar, suavizar)


def exportar_velocidad(
    hf: h5py.File,
    formato: str = "tif",
    paso: int = 2,
    umbral_mm: float = 0.0,
    rellenar: int = 0,
    suavizar: int = 0,
) -> Path:
    """
    Mapa de VELOCIDAD media LOS [mm/año] → archivo en EXPORT_DIR.

    Es la pendiente de la recta ajustada por mínimos cuadrados a toda la serie
    temporal de cada píxel (banda `velocidad` del cubo). Al usar TODAS las
    fechas, promedia el ruido atmosférico de cada época y resulta mucho más
    estable que la diferencia entre dos fechas sueltas. Asume deformación
    aproximadamente lineal en el tiempo.
    """
    vel = hf["velocidad"][:].astype(np.float32)
    vel[~hf["mascara"][:].astype(bool)] = np.nan
    fechas = _fechas(hf)
    base = cfg.EXPORT_DIR / f"velocidad_{fechas[0]}_{fechas[-1]}"
    return _escribir_capa(vel, hf["lat"][:], hf["lon"][:], base, "VEL_MMA",
                          formato, paso, umbral_mm, rellenar, suavizar)


# ---------------------------------------------------------------------------
# Estado del procesamiento (para el panel de progreso de la web)
# ---------------------------------------------------------------------------

def _resumen_huecos() -> dict:
    """
    Analiza las fechas del catálogo y detecta huecos en la serie temporal.
    Devuelve el primer hueco, el fin de la cadena densa (12 días) desde el
    inicio, y el primer hueco que rompe la red SBAS (> PAR_MAX_DIAS).
    """
    import sqlite3
    from datetime import datetime
    if not cfg.DB_PATH.exists():
        return {"fechas": 0, "huecos": []}
    try:
        con = sqlite3.connect(f"file:{cfg.DB_PATH}?mode=ro", uri=True, timeout=2.0)
        fechas = [r[0] for r in con.execute(
            "SELECT fecha FROM imagenes ORDER BY fecha")]
        con.close()
    except sqlite3.Error:
        return {"fechas": 0, "huecos": []}
    if len(fechas) < 2:
        return {"fechas": len(fechas), "huecos": []}

    d = [datetime.strptime(f, "%Y%m%d") for f in fechas]
    huecos = []
    primer_ruptura = None
    fin_densa = fechas[0]
    densa_rota = False
    for i in range(len(d) - 1):
        dias = (d[i + 1] - d[i]).days
        if dias > 12:
            huecos.append({"desde": fechas[i], "hasta": fechas[i + 1],
                           "dias": dias, "faltan": max(dias // 12 - 1, 1)})
            if not densa_rota:
                fin_densa = fechas[i]
                densa_rota = True
            if dias > cfg.PAR_MAX_DIAS and primer_ruptura is None:
                primer_ruptura = {"desde": fechas[i], "hasta": fechas[i + 1],
                                  "dias": dias}
        elif not densa_rota:
            fin_densa = fechas[i + 1]

    idx_ruptura = (fechas.index(primer_ruptura["desde"]) + 1
                   if primer_ruptura else len(fechas))
    return {
        "fechas": len(fechas),
        "rango": [fechas[0], fechas[-1]],
        "total_huecos": len(huecos),
        "primer_hueco": huecos[0] if huecos else None,
        "fin_cadena_densa": fin_densa,
        "n_cadena_densa": fechas.index(fin_densa) + 1,
        "primer_corte_red": primer_ruptura,
        "n_serie_conexa": idx_ruptura,
        "corte_red_fecha": primer_ruptura["desde"] if primer_ruptura else fechas[-1],
        "huecos": huecos[:30],
    }


def _estado_procesamiento() -> dict:
    """Lee catalogo.db (solo lectura) y las últimas líneas del log, para
    mostrar el avance del procesamiento en el navegador sin interferir con
    el proceso de PowerShell que está escribiendo."""
    import sqlite3
    resumen: dict[str, int] = {}
    n_img = 0
    if cfg.DB_PATH.exists():
        try:
            con = sqlite3.connect(f"file:{cfg.DB_PATH}?mode=ro", uri=True,
                                  timeout=2.0)
            resumen = dict(con.execute(
                "SELECT estado, COUNT(*) FROM pares GROUP BY estado"))
            n_img = con.execute("SELECT COUNT(*) FROM imagenes").fetchone()[0]
            con.close()
        except sqlite3.Error:
            pass
    lineas: list[str] = []
    if cfg.LOG_PATH.exists():
        try:
            with open(cfg.LOG_PATH, encoding="utf-8", errors="replace") as f:
                lineas = [l.rstrip() for l in f.readlines()[-12:]]
        except OSError:
            pass
    return {
        "imagenes": n_img,
        "pendiente": resumen.get("PENDIENTE", 0),
        "procesado": resumen.get("PROCESADO", 0),
        "ingerido": resumen.get("INGERIDO", 0),
        "error": resumen.get("ERROR", 0),
        "log": lineas,
    }


# ---------------------------------------------------------------------------
# Servidor web local (stdlib)
# ---------------------------------------------------------------------------

_HTML = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<title>Subsidencia – Valle de Toluca</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f4f6f8;color:#222}
 .tarjeta{background:#fff;border-radius:8px;padding:18px 22px;margin-bottom:20px;
          box-shadow:0 1px 4px rgba(0,0,0,.12);max-width:920px}
 h1{font-size:1.4em} h2{font-size:1.1em;margin-top:0}
 input,select,button{padding:6px 10px;margin:4px;font-size:.95em}
 button{background:#1565c0;color:#fff;border:0;border-radius:4px;cursor:pointer}
 button:hover{background:#0d47a1}
 svg{background:#fafafa;border:1px solid #ddd;width:100%;height:300px}
 .nota{color:#666;font-size:.85em} .err{color:#b71c1c}
 table{border-collapse:collapse}td,th{padding:2px 10px;border-bottom:1px solid #eee}
</style></head><body>
<h1>Consulta de subsidencia – Valle de Toluca</h1>
<div class="tarjeta" id="info">Cargando información del cubo…</div>

<div class="tarjeta">
 <h2>Progreso del procesamiento <span class="nota">(se actualiza solo)</span></h2>
 <div id="barra" style="background:#e0e0e0;border-radius:5px;height:22px;overflow:hidden">
   <div id="barraInt" style="background:#2e7d32;height:100%;width:0%;
        color:#fff;text-align:center;line-height:22px;font-size:.85em">0%</div></div>
 <div id="estadoTxt" class="nota" style="margin-top:6px">…</div>
 <details style="margin-top:6px"><summary class="nota">Ver últimas líneas del registro</summary>
   <pre id="logTxt" style="background:#1e1e1e;color:#d4d4d4;padding:8px;
        border-radius:4px;font-size:.78em;overflow:auto;max-height:180px"></pre></details>
 <div class="nota" style="margin-top:6px">El procesamiento se lanza desde
   PowerShell (ver tutorial); este panel solo lo monitorea.</div>
</div>

<div class="tarjeta">
 <h2>Huecos de la serie temporal <span class="nota">(imágenes faltantes)</span></h2>
 <div id="huecosTxt" class="nota">Analizando…</div>
 <details style="margin-top:6px"><summary class="nota">Ver lista de huecos</summary>
   <div id="huecosLista" class="nota" style="max-height:160px;overflow:auto"></div></details>
</div>

<div class="tarjeta">
 <h2>Histórico de un punto</h2>
 Lat <input id="lat" size="9" value="19.2926"> Lon <input id="lon" size="9" value="-99.6569">
 <button onclick="consultarSerie()">Consultar</button>
 <span id="serieMsg" class="nota"></span>
 <svg id="grafica" viewBox="0 0 900 300" preserveAspectRatio="none"></svg>
 <div id="resumenSerie" class="nota"></div>
</div>

<div class="tarjeta">
 <h2>Mapa de subsidencia</h2>
 Variable <select id="variable" onchange="toggleFechas()">
   <option value="diferencia">Acumulada entre dos fechas</option>
   <option value="velocidad">Velocidad media mm/año (toda la serie, menos ruido)</option></select>
 <span id="fechas">Desde <input id="f1" type="date"> Hasta <input id="f2" type="date"></span>
 Formato <select id="formato">
   <option value="tif">GeoTIFF ráster (recomendado, interpolable)</option>
   <option value="asc">ESRI ASCII grid (.asc)</option>
   <option value="shp">Shapefile (puntos, .zip)</option>
   <option value="csv">CSV</option></select>
 Submuestreo <input id="paso" size="3" value="2"> px
 Umbral <input id="umbral" size="4" value="0"> mm
 Rellenar huecos <input id="rellenar" size="3" value="0"> iter
 Suavizar <input id="suavizar" size="3" value="0"> px
 <button onclick="exportar()">Exportar</button>
 <div id="mapaMsg" class="nota">El ráster (GeoTIFF/ASCII) da una superficie
   continua para interpolar en QGIS; el shapefile da puntos. "Rellenar huecos"
   tapa los agujeros sin coherencia (10 ≈ 100 m alrededor del dato).
   <b>"Suavizar" N</b> aplica un filtro de mediana N×N que reduce el moteado,
   pero <b>atenúa el dato</b>: pierde resolución y borra señales pequeñas
   (usa 0 para el dato original; 3–5 para una imagen de presentación).</div>
</div>

<script>
let META=null;
fetch('/api/info').then(r=>r.json()).then(m=>{META=m;
 document.getElementById('info').innerHTML =
  `<b>Épocas:</b> ${m.n_fechas} (${m.fecha_ini} → ${m.fecha_fin}) &nbsp;
   <b>Rejilla:</b> ${m.ny}×${m.nx} px (~${m.paso_m} m) &nbsp;
   <b>Área:</b> ${m.lat_min}–${m.lat_max} N, ${m.lon_min}–${m.lon_max} E`;
 document.getElementById('f1').value=fmt(m.fecha_ini);
 document.getElementById('f2').value=fmt(m.fecha_fin);});
const fmt=f=>f.slice(0,4)+'-'+f.slice(4,6)+'-'+f.slice(6,8);

function actualizarEstado(){
 fetch('/api/estado').then(r=>r.json()).then(s=>{
  const tot=s.pendiente+s.procesado+s.ingerido+s.error;
  const pct=tot? Math.round(100*s.ingerido/tot):0;
  const b=document.getElementById('barraInt');
  b.style.width=pct+'%'; b.textContent=pct+'%';
  document.getElementById('estadoTxt').innerHTML=
   `${s.imagenes} imágenes · <b>${s.ingerido}</b> procesados · `+
   `${s.pendiente} pendientes`+(s.error?` · <span class="err">${s.error} con error</span>`:'')+
   (s.procesado?` · ${s.procesado} a medias`:'');
  document.getElementById('logTxt').textContent=(s.log||[]).join('\\n');
 }).catch(()=>{});
}
actualizarEstado(); setInterval(actualizarEstado, 5000);

function actualizarHuecos(){
 fetch('/api/huecos').then(r=>r.json()).then(h=>{
  if(!h.fechas){document.getElementById('huecosTxt').textContent='Sin catálogo aún.';return;}
  const corte = h.primer_corte_red;
  document.getElementById('huecosTxt').innerHTML =
   `Serie: ${h.fechas} imágenes (${fmt(h.rango[0])} → ${fmt(h.rango[1])}), `+
   `<b>${h.total_huecos} huecos</b>.<br>`+
   `▸ Cadena densa de 12 días (sin saltos): hasta <b>${fmt(h.fin_cadena_densa)}</b> `+
   `(${h.n_cadena_densa} imágenes).<br>`+
   `▸ <b>Serie SBAS conexa procesable AHORA: hasta ${fmt(h.corte_red_fecha)}</b> `+
   `(${h.n_serie_conexa} imágenes, ${h.n_serie_conexa-1} pares)`+
   (corte? `, por un corte de ${corte.dias} días después.` :
           ` (toda la serie es conexa).`);
  document.getElementById('huecosLista').innerHTML = (h.huecos||[]).map(g=>
   `${fmt(g.desde)} → ${fmt(g.hasta)}: ${g.dias} días (faltan ~${g.faltan})`
   + (g.dias>90?' <span class="err">⟵ rompe la red</span>':'')).join('<br>');
 }).catch(()=>{});
}
actualizarHuecos(); setInterval(actualizarHuecos, 30000);

function consultarSerie(){
 const lat=+document.getElementById('lat').value, lon=+document.getElementById('lon').value;
 document.getElementById('serieMsg').textContent='Consultando…';
 fetch(`/api/serie?lat=${lat}&lon=${lon}`).then(r=>r.json()).then(d=>{
  if(d.error){document.getElementById('serieMsg').innerHTML=`<span class="err">${d.error}</span>`;return;}
  document.getElementById('serieMsg').textContent='';
  dibujar(d);
  document.getElementById('resumenSerie').innerHTML =
   `Píxel: ${d.lat_pixel.toFixed(5)}, ${d.lon_pixel.toFixed(5)} ·
    ${d.valido?'válido':'<span class="err">poca coherencia (dato dudoso)</span>'} ·
    velocidad media: <b>${d.velocidad_mm_anio.toFixed(1)} mm/año</b> ·
    <a href="/api/serie?lat=${d.lat_pixel}&lon=${d.lon_pixel}&csv=1">descargar CSV</a>`;});
}
function dibujar(d){
 const svg=document.getElementById('grafica'); svg.innerHTML='';
 const xs=d.fechas.map(f=>Date.parse(fmt(f))), ys=d.mm;
 const fin=ys.filter(v=>v!==null); if(!fin.length)return;
 const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...fin,0),y1=Math.max(...fin,0);
 const X=t=>40+(t-x0)/(x1-x0)*840, Y=v=>15+(y1-v)/(y1-y0||1)*260;
 let p='';
 xs.forEach((t,i)=>{if(ys[i]!==null)p+=(p?' L':'M')+X(t).toFixed(1)+' '+Y(ys[i]).toFixed(1);});
 svg.innerHTML=`<line x1="40" y1="${Y(0)}" x2="880" y2="${Y(0)}" stroke="#bbb"/>
  <path d="${p}" fill="none" stroke="#1565c0" stroke-width="1.5"/>
  <text x="6" y="${Y(y1)+10}" font-size="11">${y1.toFixed(0)}mm</text>
  <text x="6" y="${Y(y0)}" font-size="11">${y0.toFixed(0)}mm</text>
  <text x="40" y="295" font-size="11">${fmt(d.fechas[0])}</text>
  <text x="800" y="295" font-size="11">${fmt(d.fechas[d.fechas.length-1])}</text>`;
}
function toggleFechas(){
 document.getElementById('fechas').style.display =
  document.getElementById('variable').value==='velocidad' ? 'none' : 'inline';
}
function exportar(){
 const esVel=document.getElementById('variable').value==='velocidad';
 const q=new URLSearchParams({formato:document.getElementById('formato').value,
  paso:document.getElementById('paso').value, umbral:document.getElementById('umbral').value,
  rellenar:document.getElementById('rellenar').value,
  suavizar:document.getElementById('suavizar').value});
 if(!esVel){ q.set('f1',document.getElementById('f1').value);
             q.set('f2',document.getElementById('f2').value); }
 document.getElementById('mapaMsg').textContent='Generando archivo… (puede tardar)';
 fetch((esVel?'/api/velocidad?':'/api/mapa?')+q).then(r=>r.json()).then(d=>{
  document.getElementById('mapaMsg').innerHTML = d.error
   ? `<span class="err">${d.error}</span>`
   : `Listo: <a href="/descargas/${d.archivo}">${d.archivo}</a> (${d.mb} MB)`;});
}
</script></body></html>"""

# Insertar la tarjeta y el JavaScript del análisis direccional (subpaquete
# independiente): la tarjeta antes del <script> principal y el JS antes de
# cerrarlo. Así consulta.py no contiene lógica direccional propia.
_HTML = _HTML.replace(
    "<script>\nlet META=null;",
    direccional_web.CARD_HTML + "\n<script>\nlet META=null;")
_HTML = _HTML.replace(
    "}\n</script></body></html>",
    "}\n" + direccional_web.SCRIPT_JS + "\n</script></body></html>")


class _Manejador(BaseHTTPRequestHandler):
    # El cubo se abre por petición (no se retiene), para permitir reconstruirlo
    # con --invertir mientras la web sigue abierta.

    def log_message(self, *a):  # silenciar log por petición
        pass

    def _json(self, datos: dict, codigo: int = 200) -> None:
        cuerpo = json.dumps(datos).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self) -> None:  # noqa: N802
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path == "/":
                cuerpo = _HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(cuerpo)))
                self.end_headers()
                self.wfile.write(cuerpo)

            elif url.path == "/api/info":
                with _abrir_lectura() as hf:
                    fechas = _fechas(hf)
                    lats, lons = hf["lat"][:], hf["lon"][:]
                self._json({
                    "n_fechas": len(fechas),
                    "fecha_ini": fechas[0], "fecha_fin": fechas[-1],
                    "ny": int(lats.size), "nx": int(lons.size),
                    "paso_m": round(cfg.PASO_GRADOS * 111_320),
                    "lat_min": round(float(lats.min()), 4),
                    "lat_max": round(float(lats.max()), 4),
                    "lon_min": round(float(lons.min()), 4),
                    "lon_max": round(float(lons.max()), 4),
                })

            elif url.path == "/api/serie":
                with _abrir_lectura() as hf:
                    datos = serie_pixel(hf, float(q["lat"]), float(q["lon"]))
                if q.get("csv"):
                    lineas = ["fecha,subsidencia_mm"] + [
                        f"{f},{'' if v is None else v}"
                        for f, v in zip(datos["fechas"], datos["mm"])]
                    cuerpo = "\n".join(lineas).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv")
                    self.send_header("Content-Disposition",
                                     'attachment; filename="serie.csv"')
                    self.send_header("Content-Length", str(len(cuerpo)))
                    self.end_headers()
                    self.wfile.write(cuerpo)
                else:
                    self._json(datos)

            elif url.path == "/api/mapa":
                with _abrir_lectura() as hf:
                    salida = exportar_mapa(
                        hf, q["f1"], q["f2"], q.get("formato", "tif"),
                        int(q.get("paso", 2)), float(q.get("umbral", 0)),
                        int(q.get("rellenar", 0)), int(q.get("suavizar", 0)),
                    )
                self._json({"archivo": salida.name,
                            "mb": round(salida.stat().st_size / 1024**2, 1)})

            elif url.path == "/api/velocidad":
                with _abrir_lectura() as hf:
                    salida = exportar_velocidad(
                        hf, q.get("formato", "tif"),
                        int(q.get("paso", 2)), float(q.get("umbral", 0)),
                        int(q.get("rellenar", 0)), int(q.get("suavizar", 0)),
                    )
                self._json({"archivo": salida.name,
                            "mb": round(salida.stat().st_size / 1024**2, 1)})

            elif url.path == "/api/direccional":
                self._json(direccional_web.endpoint_direccional(q))

            elif url.path == "/api/estado":
                self._json(_estado_procesamiento())

            elif url.path == "/api/huecos":
                self._json(_resumen_huecos())

            elif url.path.startswith("/descargas/"):
                archivo = cfg.EXPORT_DIR / Path(url.path).name
                if not archivo.exists():
                    self._json({"error": "archivo no encontrado"}, 404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="{archivo.name}"')
                self.send_header("Content-Length", str(archivo.stat().st_size))
                self.end_headers()
                with open(archivo, "rb") as f:
                    while bloque := f.read(1 << 20):
                        self.wfile.write(bloque)
            else:
                self._json({"error": "ruta desconocida"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)}, 400)


def servidor_web(puerto: int) -> None:
    # El cubo NO se mantiene abierto: cada petición lo abre y cierra, de modo
    # que se puede reconstruir (--invertir) sin cerrar la web. El panel de
    # progreso y huecos funciona aunque el cubo aún no exista.
    if cfg.CUBO_H5.exists():
        try:
            _abrir().close()
        except OSError:
            pass
    else:
        print("Aviso: el cubo aún no existe; el panel de progreso/huecos "
              "funcionará, y las consultas del cubo cuando lo construyas.")
    srv = ThreadingHTTPServer(("127.0.0.1", puerto), _Manejador)
    print(f"Servidor de consulta en  http://127.0.0.1:{puerto}/  (Ctrl+C para salir)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Consulta del hipercubo de subsidencia")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="información general del cubo")

    ps = sub.add_parser("serie", help="histórico de subsidencia de un punto")
    ps.add_argument("--lat", type=float, required=True)
    ps.add_argument("--lon", type=float, required=True)
    ps.add_argument("--csv", type=Path, help="guardar la serie en CSV")

    pm = sub.add_parser("mapa", help="subsidencia acumulada entre dos fechas")
    pm.add_argument("--fecha1", required=True, help="YYYY-MM-DD")
    pm.add_argument("--fecha2", required=True, help="YYYY-MM-DD")
    pm.add_argument("--formato", choices=["tif", "asc", "shp", "csv"],
                    default="tif",
                    help="tif=GeoTIFF ráster (recomendado), asc, shp, csv")
    pm.add_argument("--paso", type=int, default=2,
                    help="submuestreo espacial en píxeles (1 = todos, ~10 m)")
    pm.add_argument("--rellenar", type=int, default=0,
                    help="iteraciones de relleno de huecos (ráster continuo); "
                         "p.ej. 10 ≈ rellena ~100 m alrededor del dato")
    pm.add_argument("--umbral", type=float, default=0.0,
                    help="exportar solo |subsidencia| >= umbral [mm] (shp/csv)")
    pm.add_argument("--suavizar", type=int, default=0,
                    help="filtro de mediana N×N (impar, 0=off; ATENÚA el dato)")

    pv = sub.add_parser("velocidad",
                        help="mapa de velocidad media [mm/año] (toda la serie)")
    pv.add_argument("--formato", choices=["tif", "asc", "shp", "csv"],
                    default="tif")
    pv.add_argument("--paso", type=int, default=2,
                    help="submuestreo espacial en píxeles (1 = todos)")
    pv.add_argument("--rellenar", type=int, default=0,
                    help="iteraciones de relleno de huecos (ráster continuo)")
    pv.add_argument("--umbral", type=float, default=0.0,
                    help="exportar solo |velocidad| >= umbral [mm/año] (shp/csv)")
    pv.add_argument("--suavizar", type=int, default=0,
                    help="filtro de mediana N×N (impar, 0=off; ATENÚA el dato)")

    pw = sub.add_parser("web", help="servidor web local de consulta")
    pw.add_argument("--puerto", type=int, default=cfg.WEB_PUERTO)

    args = p.parse_args()

    # Consolas Windows con cp1252: no fallar por caracteres no representables
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    if args.cmd == "web":
        servidor_web(args.puerto)
        return

    with _abrir() as hf:
        if args.cmd == "info":
            fechas = _fechas(hf)
            print(f"Cubo      : {cfg.CUBO_H5}")
            print(f"Épocas    : {len(fechas)} ({fechas[0]} → {fechas[-1]})")
            print(f"Rejilla   : {hf['lat'].size} × {hf['lon'].size} px "
                  f"(~{cfg.PASO_GRADOS * 111320:.0f} m)")
            print(f"Pares     : {hf.attrs.get('pares', '?')}")
            print(f"Generado  : {hf.attrs.get('generado', '?')}")

        elif args.cmd == "serie":
            d = serie_pixel(hf, args.lat, args.lon)
            print(f"Píxel: {d['lat_pixel']:.5f} N, {d['lon_pixel']:.5f} E "
                  f"({'válido' if d['valido'] else 'POCA COHERENCIA'})")
            print(f"Velocidad media: {d['velocidad_mm_anio']:+.1f} mm/año\n")
            print(f"{'Fecha':<10} {'Subsidencia [mm]':>17}")
            for f, v in zip(d["fechas"], d["mm"]):
                print(f"{f:<10} {('—' if v is None else f'{v:+.2f}'):>17}")
            if args.csv:
                with open(args.csv, "w", encoding="utf-8") as f:
                    f.write("fecha,subsidencia_mm\n")
                    for fe, v in zip(d["fechas"], d["mm"]):
                        f.write(f"{fe},{'' if v is None else v}\n")
                print(f"\nCSV guardado en {args.csv}")

        elif args.cmd == "mapa":
            salida = exportar_mapa(hf, args.fecha1, args.fecha2,
                                   args.formato, args.paso, args.umbral,
                                   args.rellenar, args.suavizar)
            print(f"Mapa exportado: {salida} "
                  f"({salida.stat().st_size / 1024**2:.1f} MB)")

        elif args.cmd == "velocidad":
            salida = exportar_velocidad(hf, args.formato, args.paso,
                                        args.umbral, args.rellenar, args.suavizar)
            print(f"Mapa de velocidad exportado: {salida} "
                  f"({salida.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
