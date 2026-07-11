/* ═══════════════════════════════════════════════════════════════════════
   GRAVEDAD — simulador de mecánica orbital newtoniana (sitio 15/25)
   Vanilla JS, cero dependencias externas.

   ARQUITECTURA:
   1) NÚCLEO DE FÍSICA — funciones puras (sin DOM), exportadas para pruebas
      en Node vía module.exports. Esto permite testear el MISMO código que
      se envía al navegador (no una réplica).
   2) APLICACIÓN — todo el código de lienzo/DOM, envuelto en un guard
      `typeof window !== 'undefined'` para que importar el archivo en Node
      no dispare nada del navegador.
   ═══════════════════════════════════════════════════════════════════════ */

/* ───────────────────────────────────────────────────────────────────────
   1) NÚCLEO DE FÍSICA — N cuerpos, gravedad newtoniana con softening de
   Plummer e integrador de Velocity Verlet (simpléctico: conserva energía
   a largo plazo, a diferencia del Euler explícito que espiralea).
   ─────────────────────────────────────────────────────────────────────── */

/**
 * Calcula la aceleración gravitacional de cada cuerpo y la escribe en ax, ay.
 * Ley: a_i = Σ_{j≠i} G·m_j·(r_j − r_i) / (|r_j − r_i|² + ε²)^{3/2}
 * El softening ε² evita la singularidad (fuerza infinita) cuando r→0.
 * @param {Array} bodies  cuerpos con {x, y, m} (mutados: se les pone ax, ay)
 * @param {number} G      constante gravitacional de la simulación
 * @param {number} soft2  ε² (softening al cuadrado)
 */
function computeAccelerations(bodies, G, soft2) {
  const n = bodies.length;
  for (let i = 0; i < n; i++) { bodies[i].ax = 0; bodies[i].ay = 0; }
  // Par simétrico: cada par (i,j) se evalúa una vez y se aplica a ambos
  // (3ª ley de Newton) — mitad de trabajo y momento exactamente conservado.
  for (let i = 0; i < n; i++) {
    const bi = bodies[i];
    for (let j = i + 1; j < n; j++) {
      const bj = bodies[j];
      const dx = bj.x - bi.x;
      const dy = bj.y - bi.y;
      const r2 = dx * dx + dy * dy + soft2;
      const inv = 1 / Math.sqrt(r2);
      const inv3 = inv * inv * inv;          // 1 / (r² + ε²)^{3/2}
      const g = G * inv3;
      bi.ax += g * bj.m * dx;
      bi.ay += g * bj.m * dy;
      bj.ax -= g * bi.m * dx;
      bj.ay -= g * bi.m * dy;
    }
  }
}

/**
 * Un paso de Velocity Verlet (integrador simpléctico de 2º orden):
 *   x(t+dt) = x + v·dt + ½·a(t)·dt²
 *   v(t+dt) = v + ½·(a(t) + a(t+dt))·dt
 * Requiere dos evaluaciones de aceleración por paso, pero conserva la
 * energía sin deriva secular — por eso una órbita circular no se deshace.
 */
function stepVerlet(bodies, dt, G, soft2) {
  const n = bodies.length;
  computeAccelerations(bodies, G, soft2);          // a(t)
  const half_dt2 = 0.5 * dt * dt;
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    b.x += b.vx * dt + b.ax * half_dt2;
    b.y += b.vy * dt + b.ay * half_dt2;
    b.axOld = b.ax;                                  // guardar a(t)
    b.ayOld = b.ay;
  }
  computeAccelerations(bodies, G, soft2);          // a(t+dt)
  const half_dt = 0.5 * dt;
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    b.vx += (b.axOld + b.ax) * half_dt;
    b.vy += (b.ayOld + b.ay) * half_dt;
  }
}

/**
 * Energía mecánica total del sistema = cinética + potencial.
 * Potencial de Plummer consistente con la fuerza: U = −G·m_i·m_j / √(r² + ε²).
 * En un sistema aislado debe conservarse: la mostramos en el HUD como
 * prueba de que la física es real.
 */
function totalEnergy(bodies, G, soft2) {
  const n = bodies.length;
  let ke = 0, pe = 0;
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    ke += 0.5 * b.m * (b.vx * b.vx + b.vy * b.vy);
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = bodies[j].x - bodies[i].x;
      const dy = bodies[j].y - bodies[i].y;
      const r = Math.sqrt(dx * dx + dy * dy + soft2);
      pe -= G * bodies[i].m * bodies[j].m / r;
    }
  }
  return ke + pe;
}

/** Momento lineal total (para diagnósticos y para anular deriva en presets). */
function totalMomentum(bodies) {
  let px = 0, py = 0, m = 0;
  for (const b of bodies) { px += b.m * b.vx; py += b.m * b.vy; m += b.m; }
  return { px, py, m };
}

// Exportar el núcleo para pruebas en Node. En el navegador `module` no existe,
// así que este bloque simplemente se ignora.
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { computeAccelerations, stepVerlet, totalEnergy, totalMomentum };
}

/* ───────────────────────────────────────────────────────────────────────
   2) APLICACIÓN — lienzo, render e interacción. Solo corre en el navegador.
   ─────────────────────────────────────────────────────────────────────── */
if (typeof window !== 'undefined') { (function () {
  'use strict';

  // ── Constantes de la simulación ──────────────────────────────────────
  const G = 1;                    // constante gravitacional (unidades del sim)
  const SOFT = 6;                 // ε (softening) en unidades de mundo
  const SOFT2 = SOFT * SOFT;
  const DT = 0.18;                // paso de tiempo fijo (estable con Verlet)
  const BASE_SUBSTEPS = 2;        // sub-pasos por frame a velocidad 1×
  const TRAIL_MAX = 90;           // longitud máxima de estela
  const MERGE_FACTOR = 0.62;      // fusión cuando la distancia < factor·(r1+r2)
  const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ── Estado ───────────────────────────────────────────────────────────
  const canvas = document.getElementById('cosmos');
  const ctx = canvas.getContext('2d');
  let W = 0, H = 0, DPR = 1;

  let bodies = [];
  const cam = { x: 0, y: 0, scale: 1 };   // x,y = punto de mundo en el centro
  let simTime = 0;                          // tiempo transcurrido de simulación
  let paused = false;
  let speedIdx = 0;                         // índice en SPEEDS
  const SPEEDS = [1, 2, 4];
  let panMode = false;                      // true = arrastrar mueve la cámara
  let started = false;                      // ¿ya entró desde el gate?
  let flashes = [];                         // fogonazos de fusión
  let cachedEnergy = 0;

  // ── Ajuste de tamaño / DPR ───────────────────────────────────────────
  function resize() {
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    W = window.innerWidth;
    H = window.innerHeight;
    canvas.width = Math.floor(W * DPR);
    canvas.height = Math.floor(H * DPR);
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);  // trabajamos en píxeles CSS
    buildStars();
  }

  // ── Campo de estrellas procedural con parallax ───────────────────────
  let starLayers = [];
  function buildStars() {
    const area = W * H;
    starLayers = [
      { p: 0.15, list: makeStars(Math.round(area / 5200), 0.5, 1.1, 0.5) },
      { p: 0.35, list: makeStars(Math.round(area / 8000), 0.7, 1.6, 0.75) },
      { p: 0.6,  list: makeStars(Math.round(area / 16000), 1.0, 2.2, 1.0) },
    ];
  }
  function makeStars(count, rMin, rMax, bright) {
    const arr = [];
    for (let i = 0; i < count; i++) {
      arr.push({
        bx: Math.random(),                 // 0..1 en pantalla (se envuelve)
        by: Math.random(),
        r: rMin + Math.random() * (rMax - rMin),
        b: bright * (0.35 + Math.random() * 0.65),
        ph: Math.random() * Math.PI * 2,   // fase de titileo
        warm: Math.random() < 0.15,        // algunas cálidas
      });
    }
    return arr;
  }

  // ── Transformaciones mundo ↔ pantalla ────────────────────────────────
  function worldToScreenX(wx) { return (wx - cam.x) * cam.scale + W / 2; }
  function worldToScreenY(wy) { return (wy - cam.y) * cam.scale + H / 2; }
  function screenToWorldX(sx) { return (sx - W / 2) / cam.scale + cam.x; }
  function screenToWorldY(sy) { return (sy - H / 2) / cam.scale + cam.y; }

  // ── Radio y color de un cuerpo según su masa ─────────────────────────
  // Radio ∝ m^{1/3}: la "densidad" se mantiene, útil para las fusiones.
  function radiusOf(m) { return Math.max(1.6, 1.9 * Math.cbrt(m)); }

  // Devuelve una paleta según la masa: enana roja → estrella → agujero negro.
  function classOf(m) {
    if (m >= 9000) return 'black';          // agujero negro
    if (m >= 1400) return 'blue';           // gigante azul-blanca
    if (m >= 300)  return 'star';           // estrella cálida con glow
    if (m >= 40)   return 'planet';         // planeta
    return 'dwarf';                         // enana / roca pequeña
  }
  const PALETTE = {
    dwarf:  { core: '#ff9d6b', mid: '#c8542f', glow: 'rgba(255,120,70,0.5)' },
    planet: { core: '#8fd0ff', mid: '#3a78c8', glow: 'rgba(90,150,255,0.5)' },
    star:   { core: '#fff3cf', mid: '#ffcf6a', glow: 'rgba(255,190,90,0.8)' },
    blue:   { core: '#ffffff', mid: '#a7d4ff', glow: 'rgba(150,200,255,0.9)' },
    black:  { core: '#05060d', mid: '#1a1030', glow: 'rgba(190,140,255,0.85)' },
  };

  // ── Creación / gestión de cuerpos ────────────────────────────────────
  let nextId = 1;
  function makeBody(x, y, vx, vy, m) {
    return { id: nextId++, x, y, vx, vy, m, ax: 0, ay: 0, trail: [] };
  }
  function addBody(b) { bodies.push(b); return b; }
  function clearAll() { bodies = []; flashes = []; simTime = 0; }

  // ── Colisiones: fusión conservando momento ───────────────────────────
  function handleCollisions() {
    for (let i = 0; i < bodies.length; i++) {
      for (let j = i + 1; j < bodies.length; j++) {
        const a = bodies[i], b = bodies[j];
        const dx = b.x - a.x, dy = b.y - a.y;
        const d = Math.hypot(dx, dy);
        const touch = (radiusOf(a.m) + radiusOf(b.m)) * MERGE_FACTOR;
        if (d < touch) {
          const M = a.m + b.m;
          // Conservación de momento: v = (m_a·v_a + m_b·v_b) / M
          const nx = (a.m * a.x + b.m * b.x) / M;
          const ny = (a.m * a.y + b.m * b.y) / M;
          const nvx = (a.m * a.vx + b.m * b.vx) / M;
          const nvy = (a.m * a.vy + b.m * b.vy) / M;
          const merged = makeBody(nx, ny, nvx, nvy, M);
          // conservar la estela del más masivo para continuidad visual
          merged.trail = (a.m >= b.m ? a.trail : b.trail).slice(-TRAIL_MAX);
          bodies.splice(j, 1);
          bodies.splice(i, 1);
          bodies.push(merged);
          flashes.push({ x: nx, y: ny, r: radiusOf(M), life: 1, max: 1 });
          return handleCollisions();       // reiniciar tras mutar el arreglo
        }
      }
    }
  }

  // ── Paso de simulación ───────────────────────────────────────────────
  function update() {
    if (paused || bodies.length === 0) return;
    const subs = BASE_SUBSTEPS * SPEEDS[speedIdx];
    for (let s = 0; s < subs; s++) {
      stepVerlet(bodies, DT, G, SOFT2);
      handleCollisions();
      simTime += DT;
    }
    // registrar estelas (una muestra por frame, no por sub-paso)
    for (const b of bodies) {
      b.trail.push(b.x, b.y);
      if (b.trail.length > TRAIL_MAX * 2) b.trail.splice(0, b.trail.length - TRAIL_MAX * 2);
    }
    // decaer fogonazos
    for (const f of flashes) f.life -= 0.045;
    flashes = flashes.filter(f => f.life > 0);
    cachedEnergy = totalEnergy(bodies, G, SOFT2);
  }

  // ── Render ───────────────────────────────────────────────────────────
  function drawStars(t) {
    for (const layer of starLayers) {
      // desplazamiento de parallax según cuánto se ha movido la cámara
      const ox = (((-cam.x * cam.scale * layer.p) % W) + W) % W;
      const oy = (((-cam.y * cam.scale * layer.p) % H) + H) % H;
      for (const s of layer.list) {
        let x = (s.bx * W + ox) % W;
        let y = (s.by * H + oy) % H;
        if (x < 0) x += W; if (y < 0) y += H;
        const tw = REDUCED ? 1 : 0.7 + 0.3 * Math.sin(t * 0.0016 + s.ph);
        ctx.globalAlpha = Math.min(1, s.b * tw);
        ctx.fillStyle = s.warm ? 'rgba(255,230,176,1)' : 'rgba(226,236,255,1)';
        ctx.beginPath();
        ctx.arc(x, y, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }

  function drawTrail(b) {
    const t = b.trail;
    if (t.length < 4) return;
    const cls = classOf(b.m);
    const col = PALETTE[cls].mid;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    // dibujar por segmentos con alpha creciente hacia la cabeza
    const seg = t.length / 2;
    for (let k = 1; k < seg; k++) {
      const a = (k / seg);
      ctx.globalAlpha = a * a * 0.5;
      ctx.strokeStyle = col;
      ctx.lineWidth = Math.max(0.5, a * 1.8);
      ctx.beginPath();
      ctx.moveTo(worldToScreenX(t[(k - 1) * 2]), worldToScreenY(t[(k - 1) * 2 + 1]));
      ctx.lineTo(worldToScreenX(t[k * 2]), worldToScreenY(t[k * 2 + 1]));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function drawBody(b) {
    const sx = worldToScreenX(b.x), sy = worldToScreenY(b.y);
    const r = Math.max(1.2, radiusOf(b.m) * cam.scale);
    const cls = classOf(b.m);
    const pal = PALETTE[cls];

    // margen para no dibujar fuera de pantalla
    const glowR = r * (cls === 'star' || cls === 'blue' || cls === 'black' ? 6 : 3.4);
    if (sx < -glowR || sx > W + glowR || sy < -glowR || sy > H + glowR) return;

    // halo radial
    const glow = ctx.createRadialGradient(sx, sy, r * 0.4, sx, sy, glowR);
    glow.addColorStop(0, pal.glow);
    glow.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(sx, sy, glowR, 0, Math.PI * 2); ctx.fill();

    if (cls === 'black') {
      // agujero negro: disco de acreción brillante + núcleo negro
      const ring = ctx.createRadialGradient(sx, sy, r * 0.9, sx, sy, r * 2.2);
      ring.addColorStop(0, 'rgba(0,0,0,0)');
      ring.addColorStop(0.55, 'rgba(255,180,120,0.9)');
      ring.addColorStop(0.75, 'rgba(190,140,255,0.8)');
      ring.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = ring;
      ctx.beginPath(); ctx.arc(sx, sy, r * 2.2, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#02030a';
      ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();
      return;
    }

    // disco con gradiente núcleo→borde
    const disc = ctx.createRadialGradient(sx - r * 0.3, sy - r * 0.3, r * 0.1, sx, sy, r);
    disc.addColorStop(0, pal.core);
    disc.addColorStop(1, pal.mid);
    ctx.fillStyle = disc;
    ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();
  }

  function drawFlashes() {
    for (const f of flashes) {
      const sx = worldToScreenX(f.x), sy = worldToScreenY(f.y);
      const rr = (f.r + (1 - f.life) * 30) * cam.scale;
      const g = ctx.createRadialGradient(sx, sy, 0, sx, sy, Math.max(2, rr));
      g.addColorStop(0, `rgba(255,255,255,${0.9 * f.life})`);
      g.addColorStop(0.4, `rgba(255,210,140,${0.6 * f.life})`);
      g.addColorStop(1, 'rgba(255,120,60,0)');
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(sx, sy, Math.max(2, rr), 0, Math.PI * 2); ctx.fill();
    }
  }

  // Disco de carga (mientras se mantiene presionado) y flecha de lanzamiento
  function drawDraft() {
    if (!drag.active) return;
    const sx = worldToScreenX(drag.wx), sy = worldToScreenY(drag.wy);
    const r = Math.max(2, radiusOf(drag.mass) * cam.scale);
    // disco fantasma
    ctx.globalAlpha = 0.85;
    const disc = ctx.createRadialGradient(sx, sy, r * 0.2, sx, sy, r);
    disc.addColorStop(0, '#ffffff');
    disc.addColorStop(1, PALETTE[classOf(drag.mass)].mid);
    ctx.fillStyle = disc;
    ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1;
    // flecha de velocidad (apunta a dónde saldrá disparado)
    if (drag.aiming) {
      const ex = drag.cx, ey = drag.cy;
      ctx.strokeStyle = 'rgba(111,224,255,0.9)';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.setLineDash([]);
      // punta
      const ang = Math.atan2(ey - sy, ex - sx);
      ctx.fillStyle = 'rgba(111,224,255,0.95)';
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 10 * Math.cos(ang - 0.4), ey - 10 * Math.sin(ang - 0.4));
      ctx.lineTo(ex - 10 * Math.cos(ang + 0.4), ey - 10 * Math.sin(ang + 0.4));
      ctx.closePath(); ctx.fill();
    }
  }

  function render(t) {
    ctx.clearRect(0, 0, W, H);
    // fondo con leve degradado
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, '#06070f');
    bg.addColorStop(1, '#03040a');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);
    drawStars(t);
    for (const b of bodies) drawTrail(b);
    drawFlashes();
    for (const b of bodies) drawBody(b);
    drawDraft();
  }

  // ── HUD ──────────────────────────────────────────────────────────────
  const el = {
    n: document.getElementById('statN'),
    mass: document.getElementById('statMass'),
    energy: document.getElementById('statEnergy'),
    time: document.getElementById('statTime'),
  };
  function fmt(v) {
    const a = Math.abs(v);
    if (a >= 1e6) return (v / 1e6).toFixed(2) + 'M';
    if (a >= 1e3) return (v / 1e3).toFixed(2) + 'k';
    if (a >= 10) return v.toFixed(0);
    return v.toFixed(2);
  }
  function updateHud() {
    el.n.textContent = bodies.length;
    let m = 0; for (const b of bodies) m += b.m;
    el.mass.textContent = fmt(m);
    el.energy.textContent = bodies.length ? fmt(cachedEnergy) : '0';
    el.time.textContent = fmt(simTime);
  }

  // ── Bucle principal ──────────────────────────────────────────────────
  let hudTick = 0;
  function frame(t) {
    update();
    render(t);
    if (++hudTick % 4 === 0) updateHud();     // HUD a ~15fps, suficiente
    requestAnimationFrame(frame);
  }

  /* ═══════ INTERACCIÓN ═══════ */

  // Estado del arrastre para crear cuerpos
  const drag = {
    active: false, aiming: false,
    wx: 0, wy: 0,          // origen en mundo (dónde nace el cuerpo)
    sx: 0, sy: 0,          // origen en pantalla
    cx: 0, cy: 0,          // cursor actual en pantalla
    mass: 8, startT: 0, pointerId: null,
  };
  // Estado del paneo / pinch
  const pan = { active: false, lastX: 0, lastY: 0, pointerId: null };
  const pointers = new Map();       // para gesto de pinch (2 dedos)
  let pinchDist = 0;

  const AIM_THRESHOLD = 6;          // px para pasar de cargar a apuntar
  const MASS_GROWTH = 34;           // masa que crece por segundo mantenido
  const MASS_MIN = 6, MASS_MAX = 2200;
  const LAUNCH_K = 0.9;             // px de arrastre → velocidad de mundo

  function pointerDown(e) {
    if (!started) return;
    canvas.setPointerCapture && canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    // dos dedos → pinch (zoom+pan táctil)
    if (pointers.size === 2) {
      drag.active = false; pan.active = false;
      const pts = [...pointers.values()];
      pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      return;
    }

    if (panMode) {
      pan.active = true; pan.pointerId = e.pointerId;
      pan.lastX = e.clientX; pan.lastY = e.clientY;
      return;
    }
    // crear cuerpo: empieza la carga de masa
    drag.active = true; drag.aiming = false; drag.pointerId = e.pointerId;
    drag.sx = e.clientX; drag.sy = e.clientY;
    drag.cx = e.clientX; drag.cy = e.clientY;
    drag.wx = screenToWorldX(e.clientX);
    drag.wy = screenToWorldY(e.clientY);
    drag.mass = MASS_MIN;
    drag.startT = performance.now();
    hideHint();
  }

  function pointerMove(e) {
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    // pinch con dos dedos
    if (pointers.size === 2) {
      const pts = [...pointers.values()];
      const nd = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      const cx = (pts[0].x + pts[1].x) / 2, cy = (pts[0].y + pts[1].y) / 2;
      if (pinchDist > 0) zoomAt(cx, cy, nd / pinchDist);
      pinchDist = nd;
      return;
    }

    if (pan.active && e.pointerId === pan.pointerId) {
      cam.x -= (e.clientX - pan.lastX) / cam.scale;
      cam.y -= (e.clientY - pan.lastY) / cam.scale;
      pan.lastX = e.clientX; pan.lastY = e.clientY;
      return;
    }

    if (drag.active && e.pointerId === drag.pointerId) {
      drag.cx = e.clientX; drag.cy = e.clientY;
      const moved = Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy);
      if (!drag.aiming && moved > AIM_THRESHOLD) drag.aiming = true;
    }
  }

  function pointerUp(e) {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinchDist = 0;

    if (pan.active && e.pointerId === pan.pointerId) { pan.active = false; return; }

    if (drag.active && e.pointerId === drag.pointerId) {
      // velocidad = vector de arrastre (dónde apunta la flecha) × K, en mundo
      let vx = 0, vy = 0;
      if (drag.aiming) {
        vx = (drag.cx - drag.sx) / cam.scale * LAUNCH_K * 0.06;
        vy = (drag.cy - drag.sy) / cam.scale * LAUNCH_K * 0.06;
      }
      addBody(makeBody(drag.wx, drag.wy, vx, vy, drag.mass));
      drag.active = false; drag.aiming = false;
    }
  }

  // Crecer la masa mientras se mantiene presionado sin apuntar todavía
  function growMass() {
    if (drag.active && !drag.aiming) {
      const held = (performance.now() - drag.startT) / 1000;
      drag.mass = Math.min(MASS_MAX, MASS_MIN + held * held * MASS_GROWTH * 12);
    }
    requestAnimationFrame(growMass);
  }

  // Zoom centrado en un punto de pantalla
  function zoomAt(sx, sy, factor) {
    const wx = screenToWorldX(sx), wy = screenToWorldY(sy);
    cam.scale = Math.max(0.05, Math.min(12, cam.scale * factor));
    // recolocar la cámara para que (wx,wy) siga bajo el cursor
    cam.x = wx - (sx - W / 2) / cam.scale;
    cam.y = wy - (sy - H / 2) / cam.scale;
  }

  function onWheel(e) {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    zoomAt(e.clientX, e.clientY, factor);
  }

  // ── Pista que se desvanece ───────────────────────────────────────────
  const hintEl = document.getElementById('hint');
  let hintHidden = false;
  function hideHint() {
    if (hintHidden) return;
    hintHidden = true;
    hintEl.classList.add('gone');
    setTimeout(() => { hintEl.hidden = true; }, 700);
  }

  /* ═══════ PRESETS — sistemas listos para sembrar ═══════ */

  // Órbita circular: v = √(G·M / r) alrededor de una masa central M.
  function circularSpeed(M, r) { return Math.sqrt(G * M / r); }

  // Anula el momento total dando al primer cuerpo (el más masivo) la
  // velocidad que cancela la suma — así el baricentro no deriva.
  function zeroDrift(list) {
    let px = 0, py = 0;
    for (const b of list) { px += b.m * b.vx; py += b.m * b.vy; }
    // repartir la corrección en el cuerpo más masivo
    let heavy = list[0];
    for (const b of list) if (b.m > heavy.m) heavy = b;
    heavy.vx -= px / heavy.m;
    heavy.vy -= py / heavy.m;
  }

  function preset(name) {
    clearAll();
    if (name === 'solar') {
      const M = 2600;
      const sun = makeBody(0, 0, 0, 0, M);
      const list = [sun];
      const radii = [90, 150, 220, 300, 390];
      const masses = [10, 26, 34, 18, 12];
      for (let i = 0; i < radii.length; i++) {
        const r = radii[i];
        const v = circularSpeed(M, r);          // órbita circular estable
        const ang = Math.random() * Math.PI * 2;
        const px = Math.cos(ang) * r, py = Math.sin(ang) * r;
        // velocidad perpendicular al radio (sentido antihorario)
        const b = makeBody(px, py, -Math.sin(ang) * v, Math.cos(ang) * v, masses[i]);
        list.push(b);
      }
      zeroDrift(list);
      for (const b of list) addBody(b);
      setCam(0, 0, 1.0);
    }
    else if (name === 'binaria') {
      // dos soles orbitando su baricentro común
      const m1 = 1500, m2 = 1500, d = 240;
      const Mt = m1 + m2;
      const omega = Math.sqrt(G * Mt / (d * d * d));
      const r1 = d * m2 / Mt, r2 = d * m1 / Mt;
      const a = makeBody(-r1, 0, 0, -omega * r1, m1);
      const b = makeBody(r2, 0, 0, omega * r2, m2);
      // un par de planetitas lejanos alrededor del conjunto
      const list = [a, b];
      for (let i = 0; i < 2; i++) {
        const r = 360 + i * 90;
        const v = circularSpeed(Mt, r) * 0.98;
        const ang = i * Math.PI;
        list.push(makeBody(Math.cos(ang) * r, Math.sin(ang) * r,
          -Math.sin(ang) * v, Math.cos(ang) * v, 8));
      }
      zeroDrift(list);
      for (const x of list) addBody(x);
      setCam(0, 0, 1.0);
    }
    else if (name === 'caos') {
      // Problema pitagórico de los 3 cuerpos (Burrau): masas 3-4-5 en reposo
      // en los vértices de un triángulo rectángulo 3-4-5. Célebremente caótico.
      const s = 60;
      addBody(makeBody(1 * s, 3 * s, 0, 0, 300 * 3));
      addBody(makeBody(-2 * s, -1 * s, 0, 0, 300 * 4));
      addBody(makeBody(1 * s, -1 * s, 0, 0, 300 * 5));
      setCam(0, 0, 1.1);
    }
    else if (name === 'cinturon') {
      const M = 3000;
      const sun = makeBody(0, 0, 0, 0, M);
      const list = [sun];
      const N = 90;
      for (let i = 0; i < N; i++) {
        const r = 200 + Math.random() * 170;
        const v = circularSpeed(M, r);
        const ang = Math.random() * Math.PI * 2;
        list.push(makeBody(Math.cos(ang) * r, Math.sin(ang) * r,
          -Math.sin(ang) * v, Math.cos(ang) * v, 0.6 + Math.random() * 1.5));
      }
      zeroDrift(list);
      for (const x of list) addBody(x);
      setCam(0, 0, 0.9);
    }
    if (REDUCED) paused = true;        // respeto: no auto-animar si se pidió calma
    updatePauseBtn();
  }

  function setCam(x, y, scale) { cam.x = x; cam.y = y; cam.scale = scale; }

  /* ═══════ CABLEADO DE BOTONES ═══════ */
  const btnPause = document.getElementById('btnPause');
  const btnSpeed = document.getElementById('btnSpeed');
  const btnPan = document.getElementById('btnPan');
  function updatePauseBtn() { btnPause.textContent = paused ? '▶' : '❚❚'; }

  btnPause.addEventListener('click', () => { paused = !paused; updatePauseBtn(); });
  btnSpeed.addEventListener('click', () => {
    speedIdx = (speedIdx + 1) % SPEEDS.length;
    btnSpeed.textContent = SPEEDS[speedIdx] + '×';
  });
  document.getElementById('btnZoomIn').addEventListener('click', () => zoomAt(W / 2, H / 2, 1.25));
  document.getElementById('btnZoomOut').addEventListener('click', () => zoomAt(W / 2, H / 2, 1 / 1.25));
  document.getElementById('btnCenter').addEventListener('click', () => { cam.x = 0; cam.y = 0; });
  document.getElementById('btnClear').addEventListener('click', () => { clearAll(); updateHud(); });
  btnPan.addEventListener('click', () => {
    panMode = !panMode;
    btnPan.classList.toggle('active', panMode);
    canvas.classList.toggle('panning', panMode);
  });
  document.querySelectorAll('.pbtn').forEach(b => {
    b.addEventListener('click', () => { preset(b.dataset.preset); hideHint(); });
  });

  // Atajos de teclado
  window.addEventListener('keydown', (e) => {
    if (!started) return;
    if (e.code === 'Space') { e.preventDefault(); paused = !paused; updatePauseBtn(); }
    else if (e.key === '+' || e.key === '=') zoomAt(W / 2, H / 2, 1.25);
    else if (e.key === '-') zoomAt(W / 2, H / 2, 1 / 1.25);
    else if (e.key === 'c' || e.key === 'C') { clearAll(); updateHud(); }
  });

  /* ═══════ GATE ═══════ */
  const gate = document.getElementById('gate');
  const hud = document.getElementById('hud');
  function entrar() {
    if (started) return;
    gate.classList.add('hidden');
    hud.hidden = false;
    started = true;
    // Sembrar un Sistema Solar de bienvenida (pausado si se pidió calma)
    preset('solar');
  }
  document.getElementById('startBtn').addEventListener('click', entrar);
  gate.addEventListener('click', entrar);
  // El cosmos se revela solo: nada de pantalla muerta con solo un título.
  setTimeout(entrar, 2800);

  // Sistema decorativo orbitando de fondo en el gate (aunque no se haya entrado)
  // Se logra sembrando un mini-sistema y dejándolo correr; el gate translúcido
  // lo deja ver. Si REDUCED, lo dejamos estático (una sola pose).
  function seedGateBackground() {
    clearAll();
    const M = 1600;
    const sun = makeBody(0, 0, 0, 0, M);
    const list = [sun];
    const radii = [110, 180, 260];
    const masses = [14, 22, 10];
    for (let i = 0; i < radii.length; i++) {
      const r = radii[i], v = circularSpeed(M, r);
      const ang = i * 2.1;
      list.push(makeBody(Math.cos(ang) * r, Math.sin(ang) * r,
        -Math.sin(ang) * v, Math.cos(ang) * v, masses[i]));
    }
    zeroDrift(list);
    for (const b of list) addBody(b);
    setCam(0, 0, 0.85);
    if (REDUCED) paused = true;   // pose estática
  }

  /* ═══════ ARRANQUE ═══════ */
  window.addEventListener('resize', resize);
  canvas.addEventListener('pointerdown', pointerDown);
  canvas.addEventListener('pointermove', pointerMove);
  canvas.addEventListener('pointerup', pointerUp);
  canvas.addEventListener('pointercancel', pointerUp);
  canvas.addEventListener('wheel', onWheel, { passive: false });

  resize();
  seedGateBackground();
  updatePauseBtn();
  requestAnimationFrame(frame);
  requestAnimationFrame(growMass);

})(); }
