"""
Corrección TEMPORAL de errores de desenrollado de fase (cycle slips) sobre el
hipercubo ya invertido, SIN reprocesar pares.

Contexto (ver TODO.md §11-bis): la red SBAS actual es una **cadena pura**
(195 pares = 196 épocas − 1, 0 lazos independientes). Sin redundancia NO hay
fase de cierre ni ganancia con inversión robusta L1 (sistema exactamente
determinado). El único remedio sin reprocesar es temporal/1-D:

  En una cadena, el desplazamiento acumulado u(t) de cada píxel debe seguir una
  tendencia suave (la consolidación real). Un cycle slip aparece como una
  desviación ≈ entero × (λ/2) respecto a esa tendencia. Se ajusta una tendencia
  ROBUSTA (polinomio con rechazo iterativo de atípicos > 1 ciclo) y se "resnappea"
  cada época al entero de ciclos más cercano a la tendencia:

      u_corr(t) = u(t) − round( (u(t) − tendencia(t)) / (λ/2) ) · (λ/2)

λ (Sentinel-1, banda C) = c / 5.405 GHz = 55.466 mm  →  λ/2 = 27.73 mm/ciclo.

Es un PARCHE (más débil que la fase de cierre): corrige slips que se separan de
una tendencia suave, pero no inventa redundancia. El arreglo de fondo sigue
siendo ENLACES_POR_IMAGEN ≥ 2.

Uso:
    python -m flujo.correccion_slips            # evalúa cuánto limpia (no escribe)
"""

from __future__ import annotations

import numpy as np
import h5py

from . import configuracion as cfg

LAMBDA_MM = 299_792_458.0 / 5.405e9 * 1000.0   # 55.466 mm
CICLO_MM = LAMBDA_MM / 2.0                      # 27.73 mm/ciclo en LOS


def corregir_serie(u_mm: np.ndarray, t_anos: np.ndarray, grado: int = 3,
                   iters: int = 5, ciclo: float = CICLO_MM
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Corrige cycle slips de UNA serie temporal (mm). Devuelve
    (u_corregida, tendencia_robusta, n_ciclos_corregidos_por_epoca).
    """
    fin = np.isfinite(u_mm)
    if fin.sum() < grado + 2:
        return u_mm.copy(), np.full_like(u_mm, np.nan), np.zeros_like(u_mm)
    # Tendencia robusta: polinomio con rechazo iterativo de atípicos > 1 ciclo.
    keep = fin.copy()
    for _ in range(iters):
        c = np.polyfit(t_anos[keep], u_mm[keep], grado)
        trend = np.polyval(c, t_anos)
        resid = u_mm - trend
        nuevo = fin & (np.abs(resid) < ciclo)
        if nuevo.sum() < grado + 2:
            break
        if np.array_equal(nuevo, keep):
            break
        keep = nuevo
    n = np.where(fin, np.round((u_mm - trend) / ciclo), 0.0)
    u_corr = u_mm - n * ciclo
    return u_corr, trend, n


def _rms_residuo(u_mm, t_anos, grado=3):
    """RMS del residuo a una tendencia polinómica robusta (mm)."""
    fin = np.isfinite(u_mm)
    if fin.sum() < grado + 2:
        return np.nan
    keep = fin.copy()
    for _ in range(5):
        c = np.polyfit(t_anos[keep], u_mm[keep], grado)
        tr = np.polyval(c, t_anos)
        nuevo = fin & (np.abs(u_mm - tr) < CICLO_MM)
        if nuevo.sum() < grado + 2 or np.array_equal(nuevo, keep):
            break
        keep = nuevo
    c = np.polyfit(t_anos[fin], u_mm[fin], grado)   # RMS sobre TODOS los puntos
    return float(np.sqrt(np.nanmean((u_mm[fin] - np.polyval(c, t_anos[fin])) ** 2)))


def evaluar(n_parches: int = 6, lado: int = 48, semilla: int = 0) -> None:
    """Mide cuánto limpia la corrección en el cuenco + parches aleatorios."""
    rng = np.random.default_rng(semilla)
    with h5py.File(cfg.CUBO_H5, "r") as hf:
        dias = hf["dias"][:].astype(float)
        t = (dias - dias[0]) / 365.25
        vel = hf["velocidad"][:]; msk = hf["mascara"][:].astype(bool)
        coh = hf["coh_media"][:]; D = hf["desplazamiento"]
        ny, nx = vel.shape
        valid = msk & np.isfinite(vel)

        # localizar el cuenco (interior, alta coherencia)
        B = 64; mb = int(0.06 * min(ny, nx))
        vb = np.where(valid, vel, np.nan)
        ny2, nx2 = (ny // B) * B, (nx // B) * B
        vm = np.nanmean(vb[:ny2, :nx2].reshape(ny2//B, B, nx2//B, B), axis=(1, 3))
        cm = np.nanmean(np.where(valid, coh, np.nan)[:ny2, :nx2].reshape(ny2//B, B, nx2//B, B), axis=(1, 3))
        gy, gx = np.mgrid[0:ny2//B, 0:nx2//B]
        ok = (gy*B > mb) & (gy*B < ny-mb) & (gx*B > mb) & (gx*B < nx-mb) & (cm > 0.5)
        vmm = np.where(ok, vm, np.nan)
        byi, bxi = np.unravel_index(np.nanargmin(vmm), vmm.shape)
        cy, cx = byi*B + B//2, bxi*B + B//2

        def stats_parche(y0, x0, lado):
            y1, x1 = min(ny, y0+lado), min(nx, x0+lado)
            d = D[:, y0:y1, x0:x1].astype(np.float64) * 1000.0
            vv = valid[y0:y1, x0:x1]
            rb, ra, ncorr, npx = [], [], 0, 0
            for i in range(d.shape[1]):
                for j in range(d.shape[2]):
                    if not vv[i, j]:
                        continue
                    u = d[:, i, j]
                    r0 = _rms_residuo(u, t)
                    uc, tr, n = corregir_serie(u, t)
                    r1 = _rms_residuo(uc, t)
                    if np.isfinite(r0) and np.isfinite(r1):
                        rb.append(r0); ra.append(r1)
                        ncorr += int((n != 0).sum()); npx += 1
            return np.array(rb), np.array(ra), ncorr, npx

        print(f"CICLO (lambda/2) = {CICLO_MM:.2f} mm")
        print(f"cuenco en fila {cy}, col {cx}\n")

        # --- pixel del cuenco (el mas subsidente del parche) ---
        y0, x0 = cy-24, cx-24
        d = D[:, y0:y0+48, x0:x0+48].astype(np.float64)*1000.0
        sub = np.where(valid[y0:y0+48, x0:x0+48], d[-1], np.nan)
        j = np.nanargmin(sub); py, px = np.unravel_index(j, sub.shape)
        u = d[:, py, px]
        uc, tr, n = corregir_serie(u, t)
        print("PIXEL DEL CUENCO:")
        print(f"  RMS residuo a tendencia:  antes {_rms_residuo(u,t):6.1f} mm  ->  despues {_rms_residuo(uc,t):6.1f} mm")
        print(f"  epocas corregidas: {int((n!=0).sum())} de {np.isfinite(u).sum()}  "
              f"(ciclos: min {int(np.nanmin(n))}, max {int(np.nanmax(n))})")
        print(f"  acumulado final:  antes {np.nanmean(u[-3:]):.0f} mm  ->  despues {np.nanmean(uc[-3:]):.0f} mm")

        # --- agregado: cuenco-parche + parches aleatorios ---
        rb, ra, nc, npx = stats_parche(cy-lado//2, cx-lado//2, lado)
        for _ in range(n_parches):
            yy = int(rng.integers(mb, ny-mb-lado)); xx = int(rng.integers(mb, nx-mb-lado))
            if not valid[yy:yy+lado, xx:xx+lado].any():
                continue
            b, a, c2, p2 = stats_parche(yy, xx, lado)
            rb = np.concatenate([rb, b]); ra = np.concatenate([ra, a]); nc += c2; npx += p2
    print(f"\nAGREGADO sobre {npx:,} pixeles (cuenco + {n_parches} parches aleatorios):")
    print(f"  RMS residuo mediano:  antes {np.median(rb):6.1f} mm  ->  despues {np.median(ra):6.1f} mm "
          f"({100*(1-np.median(ra)/np.median(rb)):.0f}% menos)")
    mejora = rb - ra
    print(f"  pixeles que mejoran: {100*np.mean(mejora>0.5):.0f}%   "
          f"sin cambio (<0.5mm): {100*np.mean(np.abs(mejora)<=0.5):.0f}%   "
          f"empeoran: {100*np.mean(mejora<-0.5):.0f}%")
    print(f"  epocas corregidas: {nc/max(npx,1):.1f} por pixel en promedio")


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    evaluar()
