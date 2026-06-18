# AnalisisHipercubo

Procesamiento **posterior del hipercubo** de subsidencia InSAR (salida del repo
**SubsidenciaSentinel**) para identificar zonas propensas a
**fracturas / grietas / subsidencia diferencial**.

Hipótesis (respaldada por la literatura: USGS, Xi'an, San Joaquin): las fisuras no
las causa la *magnitud* de la subsidencia sino la **subsidencia diferencial** —
gradiente y **curvatura** del campo de desplazamiento (tracción horizontal ∝
primera derivada del vertical). Este repo materializa ese análisis sobre el cubo.

---

## Entrada

`cubo_subsidencia.h5` generado por SubsidenciaSentinel, con:
`/desplazamiento (t,y,x)` [m LOS], `/velocidad (y,x)` [mm/año], `/coh_media`,
`/mascara`, `/fechas`, `/dias`, `/lat`, `/lon`.

La ruta del cubo se toma de `flujo/configuracion.py` (`CUBO_H5`). Ajústala a tu
máquina. Para la validación contra un inventario de grietas, necesitas tu propio
archivo KML de grietas/pozos (no incluido; es dato).

## Requisitos
`pip install -r requirements.txt` (Python 3.10+). Sin dependencias externas
(SNAP/SNAPHU no se usan aquí; esto trabaja sobre el cubo ya construido).

---

## Uso

### Consulta y exportación
```bash
python -m flujo.consulta web            # visor web local (mapa + serie por píxel)
python -m flujo.consulta --help         # exportar mapas (GeoTIFF/ASC/SHP/CSV), consultar puntos
```

### Mapa de susceptibilidad de agrietamiento
```bash
python -m flujo.direccional.mapa_susceptibilidad \
       --base velocidad --suavizar-tiempo 5 --validar
```
Calcula, por píxel, `|curvatura dominante| · actividad` (Hessiano del campo de
velocidad/acumulado) → susceptibilidad relativa [0,1], y la exporta a GeoTIFF para
QGIS. Con `--validar` compara la susceptibilidad media sobre las grietas del
inventario vs. puntos de control alejados (validación **no circular**); la razón
> 1 indica poder discriminante.

Opciones: `--base velocidad|acumulado`, `--suavizar-tiempo N` (denoise temporal,
no degrada resolución espacial), `--suavizar-campo N` (espacial, mínimo),
`--sin-actividad` (solo curvatura), `--formato tif|asc|shp|csv`, `--paso N`.

### Validación direccional puntual
```bash
python -m flujo.direccional.validacion       # rosa direccional, anisotropía, IAFD vs inventario
```

### Comparar dos cubos
```bash
python -m flujo.direccional.comparar_cubos cuboA.h5 cuboB.h5
```

### Corrección temporal de cycle-slips (parche, sin reprocesar)
```bash
python -m flujo.correccion_slips             # mide cuánto limpiaría el cubo actual
```
Útil como diagnóstico/puente cuando la red SBAS no tiene redundancia (la corrección
de fondo está en la inversión robusta de SubsidenciaSentinel).

---

## Referencia de módulos

| Módulo | Rol |
|---|---|
| `flujo/direccional/analisis_direccional.py` | Motor: ventana por píxel, gradiente `G_θ`, curvatura `C_θ`, Hessiano, anisotropía, dirección de fractura. |
| `flujo/direccional/mapa_susceptibilidad.py` | Mapa de susceptibilidad (IAFD) sobre todo el cubo + validación. |
| `flujo/direccional/validacion.py` | Validación puntual contra inventario de grietas (KML). |
| `flujo/direccional/comparar_cubos.py` | Compara métricas entre dos cubos. |
| `flujo/direccional/web.py` | Plantilla del panel web direccional. |
| `flujo/consulta.py` | Servidor de consulta local + exportadores de capas (GeoTIFF/SHP/ASC/CSV). |
| `flujo/correccion_slips.py` | Corrección temporal 1-D de cycle-slips sobre el cubo. |
| `flujo/{geotiff_min,shapefile_min}.py` | Escritura mínima de GeoTIFF/Shapefile (sin GDAL). |

## Fundamento (resumen)
- **Espacial:** gradiente ∇u y **Hessiano** ∇²u; la anisotropía `A=(λ1−λ2)/(|λ1|+|λ2|)`
  da la orientación de la discontinuidad; la fractura se alinea ⊥ a la máxima extensión.
- **Temporal:** consolidación de Terzaghi (`G*(t)≈G∞(1−e^{−t/τ})`), test de
  **Mann-Kendall** + pendiente de Sen → transitorio vs estacionario; separación
  secular (irreversible) / estacional (elástica).
- **Limitación:** un solo track mide LOS (~vertical); la tracción horizontal es un
  proxy. Para el tensor 2-D real se requieren órbitas ascendente + descendente.

## Adaptar a otra zona
1. Ajusta `flujo/configuracion.py` → `CUBO_H5` (ruta de tu cubo) y, si exportas,
   `EXPORT_DIR`/rejilla.
2. Sustituye el inventario de grietas (KML) por el de tu zona y apunta a él en las
   llamadas de validación.
3. Revisa los umbrales (`COH_MASCARA`, percentiles de normalización) según el ruido
   de tu cubo.
