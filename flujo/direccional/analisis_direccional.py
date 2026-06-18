"""
Núcleo del análisis direccional (ruta A + B + E del TODO.md).

Convenciones del cubo (verificadas):
  - Eje `lat` DESCENDENTE: fila 0 = Norte (19.583), fila −1 = Sur (19.050).
    ⇒ "Norte" = fila decreciente; "Sur" = fila creciente.
  - Eje `lon` ASCENDENTE: col 0 = Oeste (−99.900), col −1 = Este (−99.317).
    ⇒ "Este" = columna creciente.
  - `desplazamiento` (nt, ny, nx) float32 en METROS LOS; NaN = píxel inválido.
    Negativo = hundimiento (se aleja del satélite, órbita descendente 41).
  - Paso 1e-4°: el espaciado en metros es ANISÓTROPO (dy≈11.1 m por fila;
    dx≈10.5 m por columna, depende de cos(lat)). Por eso todas las derivadas se
    calculan en METROS, no en píxeles.

Unidades de trabajo internas: desplazamiento en MILÍMETROS (se convierte una vez
al extraer la ventana). Gradiente en mm/m; curvatura en mm/m².

Azimut: convención GEOGRÁFICA (0° = Norte, 90° = Este, sentido horario).
Las orientaciones de fractura se reportan módulo 180° (una recta no tiene
sentido, solo dirección).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import h5py
import numpy as np

from .. import configuracion as cfg

# (nombre, azimut geográfico [0=N, horario], drow, dcol)
# drow/dcol son pasos en (fila, columna). Norte = fila decreciente (drow=-1).
DIRS: list[tuple[str, int, int, int]] = [
    ("N", 0, -1, 0),
    ("NE", 45, -1, 1),
    ("E", 90, 0, 1),
    ("SE", 135, 1, 1),
    ("S", 180, 1, 0),
    ("SW", 225, 1, -1),
    ("W", 270, 0, -1),
    ("NW", 315, -1, -1),
]

_M_POR_GRADO_LAT = 111_132.0   # metros por grado de latitud (esferoide medio)
_M_POR_GRADO_LON = 111_320.0   # metros por grado de longitud en el ecuador
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Acceso al cubo y geometría
# ---------------------------------------------------------------------------

def abrir_cubo(ruta: Path | str | None = None) -> h5py.File:
    """Abre el hipercubo en solo lectura (no lo retiene entre peticiones web)."""
    p = Path(ruta) if ruta is not None else cfg.CUBO_H5
    if not Path(p).exists() or Path(p).stat().st_size == 0:
        raise FileNotFoundError(
            f"No existe (o está vacío) {p}. Constrúyelo con: "
            "python -m flujo.orquestador --invertir")
    return h5py.File(p, "r")


def indice_pixel(hf: h5py.File, lat: float, lon: float) -> tuple[int, int]:
    """Índice (fila, columna) del píxel más cercano. Réplica autónoma de la
    lógica de consulta.py para no depender de ese módulo."""
    lats, lons = hf["lat"][:], hf["lon"][:]
    if not (lats.min() <= lat <= lats.max() and lons.min() <= lon <= lons.max()):
        raise ValueError(
            f"Coordenada ({lat:.4f}, {lon:.4f}) fuera del área de estudio "
            f"[{lats.min():.3f}–{lats.max():.3f} N, "
            f"{lons.min():.3f}–{lons.max():.3f} E]")
    return int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons - lon)))


@dataclass
class Geometria:
    """Geometría local de la ventana (2k+1)×(2k+1) centrada en (iy, ix)."""
    iy: int
    ix: int
    k: int
    lat: float
    lon: float
    dy_m: float                  # metros por paso de fila (Norte-Sur)
    dx_m: float                  # metros por paso de columna (Este-Oeste)
    x: np.ndarray = field(repr=False)   # offset Este  [m] (2k+1, 2k+1)
    y: np.ndarray = field(repr=False)   # offset Norte [m] (2k+1, 2k+1)
    fechas: list[str] = field(default_factory=list, repr=False)
    dias: np.ndarray = field(default=None, repr=False)


def _geometria(hf: h5py.File, iy: int, ix: int, k: int) -> Geometria:
    lats, lons = hf["lat"][:], hf["lon"][:]
    lat0 = float(lats[iy])
    dlat = float(abs(lats[1] - lats[0]))
    dlon = float(abs(lons[1] - lons[0]))
    dy_m = dlat * _M_POR_GRADO_LAT
    dx_m = dlon * _M_POR_GRADO_LON * math.cos(math.radians(lat0))
    # malla de offsets: fila +1 = Sur ⇒ Norte(y) = -drow; col +1 = Este(x)
    rr, cc = np.mgrid[-k:k + 1, -k:k + 1]
    x = (cc * dx_m).astype(np.float64)
    y = (-rr * dy_m).astype(np.float64)
    fechas = [f.decode() for f in hf["fechas"][:]]
    dias = hf["dias"][:].astype(np.float64)
    return Geometria(iy, ix, k, lat0, float(lons[ix]), dy_m, dx_m, x, y,
                     fechas, dias)


def extraer_ventana(hf: h5py.File, iy: int, ix: int, k: int = 2
                    ) -> tuple[np.ndarray, Geometria]:
    """
    Extrae la ventana (nt, 2k+1, 2k+1) alrededor de (iy, ix) en MILÍMETROS.
    Una sola lectura del HDF5. Si la ventana toca el borde del cubo, las
    celdas fuera de rango se rellenan con NaN (la geometría queda centrada).
    """
    nt, ny, nx = hf["desplazamiento"].shape
    lado = 2 * k + 1
    buf = np.full((nt, lado, lado), np.nan, dtype=np.float32)
    y0, y1 = iy - k, iy + k + 1
    x0, x1 = ix - k, ix + k + 1
    sy0, sy1 = max(0, y0), min(ny, y1)
    sx0, sx1 = max(0, x0), min(nx, x1)
    if sy1 > sy0 and sx1 > sx0:
        bloque = hf["desplazamiento"][:, sy0:sy1, sx0:sx1]
        buf[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = bloque
    buf *= np.float32(1000.0)    # m → mm
    return buf, _geometria(hf, iy, ix, k)


# ---------------------------------------------------------------------------
# A — Gradiente y curvatura direccional (por época)
# ---------------------------------------------------------------------------

def _perfil(plano: np.ndarray, k: int, drow: int, dcol: int,
            dy_m: float, dx_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (s, u): distancias firmadas [m] y valores [mm] a lo largo de la
    dirección (drow, dcol), j = -k..k, descartando NaN."""
    paso = math.hypot(drow * dy_m, dcol * dx_m)
    js = np.arange(-k, k + 1)
    s = js * paso
    u = np.array([plano[k + j * drow, k + j * dcol] for j in js],
                 dtype=np.float64)
    fin = np.isfinite(u)
    return s[fin], u[fin]


def gradiente_direccional(plano: np.ndarray, geom: Geometria) -> dict[str, float]:
    """G_θ [mm/m] por dirección: pendiente por mínimos cuadrados de los 2k+1
    píxeles alineados (robusto al ruido). NaN si no hay puntos suficientes."""
    out: dict[str, float] = {}
    for nombre, _az, dr, dc in DIRS:
        s, u = _perfil(plano, geom.k, dr, dc, geom.dy_m, geom.dx_m)
        if s.size >= 2 and np.ptp(s) > 0:
            # pendiente LS = cov(s,u)/var(s)
            out[nombre] = float(np.polyfit(s, u, 1)[0])
        else:
            out[nombre] = float("nan")
    return out


def curvatura_direccional(plano: np.ndarray, geom: Geometria) -> dict[str, float]:
    """C_θ [mm/m²] por dirección: 2·(coef. cuadrático) del ajuste parabólico a
    lo largo de θ. C_θ > 0 = convexo hacia arriba ⇒ extensión (candidata a
    fisura). NaN si no hay puntos suficientes."""
    out: dict[str, float] = {}
    for nombre, _az, dr, dc in DIRS:
        s, u = _perfil(plano, geom.k, dr, dc, geom.dy_m, geom.dx_m)
        if s.size >= 3 and np.ptp(s) > 0:
            out[nombre] = float(2.0 * np.polyfit(s, u, 2)[0])
        else:
            out[nombre] = float("nan")
    return out


# ---------------------------------------------------------------------------
# B — Hessiano local, anisotropía y dirección de fractura
# ---------------------------------------------------------------------------

@dataclass
class Hessiano:
    valido: bool
    gradiente: tuple[float, float]    # (∂u/∂E, ∂u/∂N) [mm/m]
    grad_mag: float                   # |∇u| [mm/m]
    H: tuple[float, float, float]     # (u_xx, u_yy, u_xy) [mm/m²]
    lambda1: float                    # eigenvalor mayor (algebraico)
    lambda2: float                    # eigenvalor menor
    anisotropia: float                # A = (λ1−λ2)/(|λ1|+|λ2|+ε) ∈ [0,1]
    azimut_extension: float           # azimut de máxima curvatura (extensión)
    azimut_fractura: float            # ⟂ a la extensión (orientación de grieta)


def _azimut_de_vector(vx_este: float, vy_norte: float) -> float:
    """Azimut geográfico (0=N, horario) de un vector (Este, Norte), módulo 180."""
    az = math.degrees(math.atan2(vx_este, vy_norte)) % 180.0
    return az


def hessiano_local(plano: np.ndarray, geom: Geometria) -> Hessiano:
    """
    Ajuste cuadrático local por mínimos cuadrados sobre la ventana:
        u ≈ a + b·x + c·y + d·x² + e·y² + f·xy   (x=Este, y=Norte en metros)
    ⇒ ∇u = (b, c);  H = [[2d, f],[f, 2e]].
    Eigen-descomposición de H (2×2 simétrico) → eigenvalores y dirección.
    """
    x = geom.x.ravel()
    y = geom.y.ravel()
    u = plano.ravel().astype(np.float64)
    fin = np.isfinite(u)
    if fin.sum() < 6:
        return Hessiano(False, (float("nan"),) * 2, float("nan"),
                        (float("nan"),) * 3, float("nan"), float("nan"),
                        float("nan"), float("nan"), float("nan"))
    x, y, u = x[fin], y[fin], u[fin]
    M = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
    coef, *_ = np.linalg.lstsq(M, u, rcond=None)
    a, b, c, d, e, f = coef
    H = np.array([[2.0 * d, f], [f, 2.0 * e]], dtype=np.float64)
    w, V = np.linalg.eigh(H)             # w ascendente
    lam2, lam1 = float(w[0]), float(w[1])
    v1 = V[:, 1]                          # eigenvector del eigenvalor mayor
    A = (lam1 - lam2) / (abs(lam1) + abs(lam2) + _EPS)
    az_ext = _azimut_de_vector(float(v1[0]), float(v1[1]))
    az_frac = (az_ext + 90.0) % 180.0
    grad_mag = float(math.hypot(b, c))
    return Hessiano(True, (float(b), float(c)), grad_mag,
                    (float(2.0 * d), float(2.0 * e), float(f)),
                    lam1, lam2, float(A), az_ext, az_frac)


# ---------------------------------------------------------------------------
# E — Series temporales
# ---------------------------------------------------------------------------

def serie_metricas(ventana: np.ndarray, geom: Geometria) -> dict:
    """
    Calcula las métricas espaciales en CADA época del cubo.
    Devuelve arrays (nt,): |∇u|(t), curvatura dominante c_dom(t)=λ1(t),
    anisotropía A(t), y la lista de azimuts de fractura por época.
    """
    nt = ventana.shape[0]
    grad = np.full(nt, np.nan)
    c_dom = np.full(nt, np.nan)
    aniso = np.full(nt, np.nan)
    az_frac = np.full(nt, np.nan)
    for t in range(nt):
        h = hessiano_local(ventana[t], geom)
        if h.valido:
            grad[t] = h.grad_mag
            c_dom[t] = h.lambda1
            aniso[t] = h.anisotropia
            az_frac[t] = h.azimut_fractura
    return {"grad": grad, "c_dom": c_dom, "aniso": aniso, "az_frac": az_frac}


@dataclass
class Terzaghi:
    valido: bool
    G_inf: float       # asíntota de consolidación
    g0: float          # valor inicial ajustado
    tau_dias: float    # tiempo característico
    fase_pct: float    # % de consolidación alcanzado a la última época [0..1]
    rmse: float
    r2: float
    curva: list[float] = field(default_factory=list, repr=False)  # g_ajustada(t)


def ajuste_terzaghi(dias: np.ndarray, g: np.ndarray, n_tau: int = 60) -> Terzaghi:
    """
    Ajuste de consolidación g(t) ≈ α + β·e^(−t/τ)  (⇒ G_inf=α, g0=α+β).
    No lineal solo en τ: se barre τ en escala log y para cada τ se resuelve la
    parte lineal (α, β) por mínimos cuadrados; se elige el τ de menor SSE.
    Python puro (numpy), sin scipy.
    """
    t = np.asarray(dias, dtype=np.float64)
    y = np.asarray(g, dtype=np.float64)
    fin = np.isfinite(t) & np.isfinite(y)
    t, y = t[fin] - (t[fin].min() if fin.any() else 0.0), y[fin]
    if t.size < 4 or np.ptp(t) <= 0:
        return Terzaghi(False, *( [float("nan")] * 6 ))
    span = float(np.ptp(t))
    taus = np.logspace(math.log10(span / 20.0 + 1.0),
                       math.log10(span * 5.0 + 1.0), n_tau)
    mejor = None
    for tau in taus:
        base = np.column_stack([np.ones_like(t), np.exp(-t / tau)])
        coef, *_ = np.linalg.lstsq(base, y, rcond=None)
        sse = float(np.sum((base @ coef - y) ** 2))
        if mejor is None or sse < mejor[0]:
            mejor = (sse, tau, coef)
    sse, tau, (alpha, beta) = mejor
    g_aj = alpha + beta * np.exp(-t / tau)
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / sst if sst > _EPS else float("nan")
    rmse = math.sqrt(sse / t.size)
    fase = float(1.0 - math.exp(-t.max() / tau))
    return Terzaghi(True, float(alpha), float(alpha + beta), float(tau),
                    fase, float(rmse), float(r2), [float(v) for v in g_aj])


def _pendiente_ls(t: np.ndarray, y: np.ndarray) -> float:
    fin = np.isfinite(t) & np.isfinite(y)
    if fin.sum() < 2 or np.ptp(t[fin]) <= 0:
        return float("nan")
    return float(np.polyfit(t[fin], y[fin], 1)[0])


def indice_estacionariedad(dias: np.ndarray, g: np.ndarray,
                           frac_ventana: float = 0.34) -> float:
    """
    S = 1 − |v_reciente| / |v_máx_histórica|  ∈ [0, 1].
    v = pendiente local de g(t) sobre ventanas deslizantes. S→1 estacionario;
    S→0 transitorio plenamente activo.
    """
    t = np.asarray(dias, dtype=np.float64)
    y = np.asarray(g, dtype=np.float64)
    fin = np.isfinite(t) & np.isfinite(y)
    t, y = t[fin], y[fin]
    n = t.size
    if n < 4:
        return float("nan")
    L = max(3, int(round(n * frac_ventana)))
    pendientes = [abs(_pendiente_ls(t[i:i + L], y[i:i + L]))
                  for i in range(0, n - L + 1)]
    pendientes = [p for p in pendientes if math.isfinite(p)]
    if not pendientes:
        return float("nan")
    v_max = max(pendientes)
    v_rec = abs(_pendiente_ls(t[-L:], y[-L:]))
    if v_max <= _EPS:
        return 1.0
    return float(max(0.0, min(1.0, 1.0 - v_rec / v_max)))


@dataclass
class MannKendall:
    valido: bool
    S: float
    Z: float
    p: float
    tendencia: str     # "creciente" | "decreciente" | "sin tendencia"


def mann_kendall(g: np.ndarray, alpha: float = 0.05) -> MannKendall:
    """
    Test de Mann–Kendall (no paramétrico) sobre g(t), robusto a huecos y
    muestreo irregular. p-valor por aproximación normal con corrección de
    continuidad; CDF normal vía math.erfc (stdlib, sin scipy).
    """
    y = np.asarray(g, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = y.size
    if n < 4:
        return MannKendall(False, float("nan"), float("nan"), float("nan"),
                           "indeterminado")
    S = 0
    for i in range(n - 1):
        S += int(np.sum(np.sign(y[i + 1:] - y[i])))
    # varianza con corrección de empates
    _, conteos = np.unique(y, return_counts=True)
    ties = float(np.sum(conteos * (conteos - 1) * (2 * conteos + 5)))
    var = (n * (n - 1) * (2 * n + 5) - ties) / 18.0
    if var <= 0:
        return MannKendall(True, float(S), 0.0, 1.0, "sin tendencia")
    if S > 0:
        Z = (S - 1) / math.sqrt(var)
    elif S < 0:
        Z = (S + 1) / math.sqrt(var)
    else:
        Z = 0.0
    p = math.erfc(abs(Z) / math.sqrt(2.0))   # dos colas
    if p < alpha:
        tend = "creciente" if S > 0 else "decreciente"
    else:
        tend = "sin tendencia"
    return MannKendall(True, float(S), float(Z), float(p), tend)


def sen_slope(dias: np.ndarray, g: np.ndarray) -> float:
    """Estimador de pendiente de Sen: mediana de las pendientes por pares."""
    t = np.asarray(dias, dtype=np.float64)
    y = np.asarray(g, dtype=np.float64)
    fin = np.isfinite(t) & np.isfinite(y)
    t, y = t[fin], y[fin]
    n = t.size
    if n < 2:
        return float("nan")
    pend = []
    for i in range(n - 1):
        dt = t[i + 1:] - t[i]
        ok = dt != 0
        pend.extend(((y[i + 1:] - y[i])[ok] / dt[ok]).tolist())
    return float(np.median(pend)) if pend else float("nan")


def clasificar_estado(dias: np.ndarray, g: np.ndarray) -> dict:
    """
    Clasifica el punto como 'transitorio' / 'estacionario' / 'indeterminado'
    combinando: tendencia de Mann–Kendall, índice de estacionariedad S y la
    fase de consolidación de Terzaghi.
    """
    terz = ajuste_terzaghi(dias, g)
    S = indice_estacionariedad(dias, g)
    mk = mann_kendall(g)
    sen = sen_slope(dias, g)

    if not mk.valido or not math.isfinite(S):
        estado = "indeterminado"
    else:
        hay_tendencia = mk.tendencia != "sin tendencia"
        maduro = (terz.valido and terz.fase_pct >= 0.9) or (S >= 0.7)
        if hay_tendencia and not maduro:
            estado = "transitorio"
        elif not hay_tendencia or maduro:
            estado = "estacionario"
        else:
            estado = "transitorio"
    return {
        "estado": estado,
        "S": S,
        "sen_mm_m_por_dia": sen,
        "mann_kendall": asdict(mk),
        "terzaghi": asdict(terz),
    }


# ---------------------------------------------------------------------------
# Métrica integrada e interfaz de alto nivel
# ---------------------------------------------------------------------------

def iafd(anisotropia: float, c_dom: float, peso_estado: float) -> float:
    """Índice de Actividad de Fractura Direccional = A · |C*| · f(estado)."""
    if not (math.isfinite(anisotropia) and math.isfinite(c_dom)
            and math.isfinite(peso_estado)):
        return float("nan")
    return float(abs(anisotropia) * abs(c_dom) * peso_estado)


def _num(v):
    """Convierte a float JSON-serializable (NaN/inf → None)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _dict_num(d: dict) -> dict:
    return {k: _num(v) for k, v in d.items()}


def analizar_punto(cubo, lat: float, lon: float, k: int = 2) -> dict:
    """
    Punto de entrada único (para el endpoint web y la validación).

    `cubo` puede ser un h5py.File abierto o una ruta. Devuelve un dict
    JSON-serializable con: píxel, rosa direccional (G_θ y C_θ de la última
    época = acumulado), Hessiano (A, azimut de fractura), serie temporal
    g(t)=|∇u|, ajuste de Terzaghi, Mann–Kendall, Sen, índice S, estado e IAFD.
    """
    cerrar = False
    if not isinstance(cubo, h5py.File):
        cubo = abrir_cubo(cubo)
        cerrar = True
    try:
        iy, ix = indice_pixel(cubo, lat, lon)
        ventana, geom = extraer_ventana(cubo, iy, ix, k)
        valido_px = bool(cubo["mascara"][iy, ix])
        vel = float(np.nan_to_num(cubo["velocidad"][iy, ix]))

        # Espacial: última época = desplazamiento acumulado (más informativo)
        plano_fin = ventana[-1]
        rosa_g = gradiente_direccional(plano_fin, geom)
        rosa_c = curvatura_direccional(plano_fin, geom)
        hess = hessiano_local(plano_fin, geom)

        # Temporal: G*(t) = |∇u|(t)
        met = serie_metricas(ventana, geom)
        g_t = met["grad"]
        clasif = clasificar_estado(geom.dias, g_t)

        # IAFD: anisotropía y curvatura dominante de la última época,
        # ponderadas por la actividad temporal (1 − fase de consolidación).
        fase = clasif["terzaghi"].get("fase_pct")
        peso = (1.0 - fase) if (fase is not None and math.isfinite(fase)) else 1.0
        idx = iafd(hess.anisotropia, hess.lambda1, peso)

        return {
            "consulta": {"lat": lat, "lon": lon, "k": k},
            "pixel": {
                "fila": iy, "col": ix,
                "lat": _num(geom.lat), "lon": _num(geom.lon),
                "valido": valido_px,
                "velocidad_mm_anio": _num(vel),
                "dy_m": _num(geom.dy_m), "dx_m": _num(geom.dx_m),
            },
            "rosa": {
                "direcciones": [d[0] for d in DIRS],
                "azimut": [d[1] for d in DIRS],
                "gradiente_mm_m": _dict_num(rosa_g),
                "curvatura_mm_m2": _dict_num(rosa_c),
            },
            "hessiano": {
                "valido": hess.valido,
                "anisotropia": _num(hess.anisotropia),
                "lambda1": _num(hess.lambda1), "lambda2": _num(hess.lambda2),
                "grad_mag_mm_m": _num(hess.grad_mag),
                "azimut_extension": _num(hess.azimut_extension),
                "azimut_fractura": _num(hess.azimut_fractura),
            },
            "serie": {
                "fechas": geom.fechas,
                "dias": [int(d) for d in geom.dias],
                "g_grad_mm_m": [_num(v) for v in g_t],
                "anisotropia": [_num(v) for v in met["aniso"]],
            },
            "temporal": {
                "estado": clasif["estado"],
                "S": _num(clasif["S"]),
                "sen_mm_m_por_dia": _num(clasif["sen_mm_m_por_dia"]),
                "mann_kendall": {
                    "valido": bool(clasif["mann_kendall"].get("valido")),
                    "S": _num(clasif["mann_kendall"].get("S")),
                    "Z": _num(clasif["mann_kendall"].get("Z")),
                    "p": _num(clasif["mann_kendall"].get("p")),
                    "tendencia": clasif["mann_kendall"].get("tendencia"),
                },
                "terzaghi": {
                    "valido": clasif["terzaghi"].get("valido", False),
                    "G_inf": _num(clasif["terzaghi"].get("G_inf")),
                    "g0": _num(clasif["terzaghi"].get("g0")),
                    "tau_dias": _num(clasif["terzaghi"].get("tau_dias")),
                    "fase_pct": _num(clasif["terzaghi"].get("fase_pct")),
                    "rmse": _num(clasif["terzaghi"].get("rmse")),
                    "r2": _num(clasif["terzaghi"].get("r2")),
                    "curva": [_num(v) for v in
                              clasif["terzaghi"].get("curva", [])],
                },
            },
            "iafd": _num(idx),
        }
    finally:
        if cerrar:
            cubo.close()
