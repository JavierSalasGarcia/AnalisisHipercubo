"""
Enganche web del análisis direccional para la app de consulta (consulta.py).

Mantiene aquí (en el subpaquete independiente) todo lo específico del análisis
direccional: la lógica del endpoint, la tarjeta HTML y el JavaScript que dibuja
la rosa polar y la serie temporal con su estado. `consulta.py` solo inserta
estos fragmentos y enruta `/api/direccional` a `endpoint_direccional`.
"""

from __future__ import annotations


def endpoint_direccional(q: dict) -> dict:
    """Resuelve /api/direccional?lat=&lon=&k= → dict JSON-serializable.

    Las excepciones se propagan; el manejador de consulta.py las convierte en
    una respuesta de error legible (igual que el resto de endpoints)."""
    from .analisis_direccional import analizar_punto
    lat = float(q["lat"])
    lon = float(q["lon"])
    k = int(q.get("k", 2))
    if not (1 <= k <= 6):
        raise ValueError("k debe estar entre 1 y 6 (3–13 píxeles por brazo)")
    return analizar_punto(None, lat, lon, k)


# Tarjeta HTML que consulta.py inserta en la página.
CARD_HTML = """
<div class="tarjeta">
 <h2>Análisis direccional de fracturamiento <span class="nota">(rosa + estado temporal)</span></h2>
 Lat <input id="dlat" size="9" value="19.2926"> Lon <input id="dlon" size="9" value="-99.6569">
 Brazo k <input id="dk" size="2" value="2"> px
 <button onclick="consultarDireccional()">Analizar</button>
 <span id="dirMsg" class="nota"></span>
 <div style="display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;margin-top:8px">
   <div style="flex:0 0 320px">
     <div class="nota">Rosa direccional |∇u| (azul) · eje de fractura del Hessiano (rojo)</div>
     <svg id="rosa" viewBox="0 0 320 320" style="width:320px;height:320px"></svg>
   </div>
   <div style="flex:1 1 380px;min-width:380px">
     <div class="nota">Serie G*(t)=|∇u| (azul) con ajuste de consolidación (verde punteado)</div>
     <svg id="dirSerie" viewBox="0 0 560 260" preserveAspectRatio="none"
          style="height:260px"></svg>
   </div>
 </div>
 <div id="dirResumen" class="nota" style="margin-top:6px"></div>
</div>
"""


# JavaScript que consulta.py inserta antes de </script>.
SCRIPT_JS = r"""
function consultarDireccional(){
 const lat=+document.getElementById('dlat').value,
       lon=+document.getElementById('dlon').value,
       k=+document.getElementById('dk').value;
 document.getElementById('dirMsg').textContent='Analizando…';
 fetch(`/api/direccional?lat=${lat}&lon=${lon}&k=${k}`).then(r=>r.json()).then(d=>{
  if(d.error){document.getElementById('dirMsg').innerHTML=
     `<span class="err">${d.error}</span>`;return;}
  document.getElementById('dirMsg').textContent='';
  dibujarRosa(d); dibujarSerieEstado(d); resumenDireccional(d);
 }).catch(e=>{document.getElementById('dirMsg').innerHTML=
     `<span class="err">${e}</span>`;});
}

function dibujarRosa(d){
 const svg=document.getElementById('rosa'); const cx=160,cy=160,R=120;
 const dirs=d.rosa.direcciones, az=d.rosa.azimut, g=d.rosa.gradiente_mm_m;
 const vals=dirs.map(n=>Math.abs(g[n]??0));
 const vmax=Math.max(...vals,1e-9);
 const P=(a,r)=>[cx+r*Math.sin(a*Math.PI/180), cy-r*Math.cos(a*Math.PI/180)];
 let s='';
 // anillos y ejes guía
 for(const f of [0.25,0.5,0.75,1]) s+=`<circle cx="${cx}" cy="${cy}" r="${R*f}"
    fill="none" stroke="#e0e0e0"/>`;
 for(let a=0;a<360;a+=45){const [x,y]=P(a,R);
   s+=`<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#eee"/>`;}
 // polígono de |∇u|
 let pts=dirs.map((n,i)=>{const [x,y]=P(az[i], R*vals[i]/vmax);
   return x.toFixed(1)+','+y.toFixed(1);}).join(' ');
 s+=`<polygon points="${pts}" fill="rgba(21,101,192,.25)"
      stroke="#1565c0" stroke-width="1.5"/>`;
 dirs.forEach((n,i)=>{const [x,y]=P(az[i], R*vals[i]/vmax);
   s+=`<circle cx="${x}" cy="${y}" r="2.5" fill="#1565c0"/>`;});
 // eje de fractura (Hessiano)
 const af=d.hessiano.azimut_fractura;
 if(af!==null){const [x1,y1]=P(af,R), [x2,y2]=P(af+180,R);
   s+=`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#c62828"
        stroke-width="2" stroke-dasharray="5 3"/>`;}
 // etiquetas cardinales
 const lab={N:[cx,18],E:[cx+R+14,cy+4],S:[cx,cy+R+22],W:[cx-R-16,cy+4]};
 for(const c in lab) s+=`<text x="${lab[c][0]}" y="${lab[c][1]}" font-size="12"
    text-anchor="middle" fill="#555">${c}</text>`;
 svg.innerHTML=s;
}

function dibujarSerieEstado(d){
 const svg=document.getElementById('dirSerie'); svg.innerHTML='';
 const xs=d.serie.dias, ys=d.serie.g_grad_mm_m,
       curva=(d.temporal.terzaghi&&d.temporal.terzaghi.curva)||[];
 const fin=ys.filter(v=>v!==null); if(!fin.length){svg.innerHTML=
   '<text x="20" y="30" font-size="12">Sin serie válida en este punto</text>';return;}
 const x0=Math.min(...xs),x1=Math.max(...xs);
 const todos=fin.concat(curva.filter(v=>v!==null));
 const y0=Math.min(...todos),y1=Math.max(...todos);
 const X=t=>50+(t-x0)/((x1-x0)||1)*490, Y=v=>15+(y1-v)/((y1-y0)||1)*210;
 const est=d.temporal.estado;
 const col=est==='transitorio'?'#c62828':est==='estacionario'?'#2e7d32':'#888';
 let p='';
 xs.forEach((t,i)=>{if(ys[i]!==null)p+=(p?' L':'M')+X(t).toFixed(1)+' '+Y(ys[i]).toFixed(1);});
 // banda de fondo según estado
 svg.innerHTML+=`<rect x="50" y="15" width="490" height="210" fill="${col}"
   opacity="0.06"/>`;
 // curva de Terzaghi
 if(curva.length===xs.length){let pc='';
   xs.forEach((t,i)=>{if(curva[i]!==null)pc+=(pc?' L':'M')+X(t).toFixed(1)+' '+Y(curva[i]).toFixed(1);});
   svg.innerHTML+=`<path d="${pc}" fill="none" stroke="#2e7d32"
     stroke-width="1.5" stroke-dasharray="4 3"/>`;}
 svg.innerHTML+=`<path d="${p}" fill="none" stroke="#1565c0" stroke-width="1.5"/>`;
 xs.forEach((t,i)=>{if(ys[i]!==null)svg.innerHTML+=
   `<circle cx="${X(t).toFixed(1)}" cy="${Y(ys[i]).toFixed(1)}" r="2" fill="#1565c0"/>`;});
 svg.innerHTML+=`<text x="6" y="${Y(y1)+4}" font-size="10">${y1.toFixed(3)}</text>
   <text x="6" y="${Y(y0)}" font-size="10">${y0.toFixed(3)}</text>
   <text x="50" y="245" font-size="10">${d.serie.fechas[0]}</text>
   <text x="470" y="245" font-size="10">${d.serie.fechas[d.serie.fechas.length-1]}</text>
   <text x="295" y="245" font-size="10" text-anchor="middle">mm/m</text>`;
}

function resumenDireccional(d){
 const t=d.temporal, h=d.hessiano, mk=t.mann_kendall, tz=t.terzaghi;
 const est=t.estado;
 const col=est==='transitorio'?'#c62828':est==='estacionario'?'#2e7d32':'#888';
 const fmtp=v=>v===null?'—':v.toFixed(3);
 document.getElementById('dirResumen').innerHTML=
  `<b style="color:${col}">Estado: ${est.toUpperCase()}</b> · `+
  `Anisotropía A=<b>${fmtp(h.anisotropia)}</b> · `+
  `Azimut de fractura ≈ <b>${h.azimut_fractura===null?'—':h.azimut_fractura.toFixed(0)+'°'}</b> · `+
  `IAFD=${d.iafd===null?'—':d.iafd.toExponential(2)}<br>`+
  `Índice de estacionariedad S=<b>${fmtp(t.S)}</b> · `+
  `Mann–Kendall: ${mk.tendencia||'—'} (p=${fmtp(mk.p)}) · `+
  `Sen=${fmtp(t.sen_mm_m_por_dia)} mm/m·día · `+
  `Consolidación: fase ${tz.fase_pct===null?'—':(100*tz.fase_pct).toFixed(0)+'%'} `+
  `(τ=${tz.tau_dias===null?'—':tz.tau_dias.toFixed(0)+' d'}, R²=${fmtp(tz.r2)})<br>`+
  `<span class="nota">Píxel ${d.pixel.lat.toFixed(5)}, ${d.pixel.lon.toFixed(5)} `+
  `(${d.pixel.valido?'válido':'poca coherencia'}); velocidad ${d.pixel.velocidad_mm_anio===null?'—':d.pixel.velocidad_mm_anio.toFixed(1)} mm/año. `+
  `La rosa muestra la magnitud del gradiente acumulado en 8 direcciones; el eje `+
  `rojo es la orientación de fractura estimada (⟂ a la máxima extensión).</span>`;
}
"""
