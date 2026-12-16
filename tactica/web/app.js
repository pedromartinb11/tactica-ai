/* TácticaAI — interfaz web (sin dependencias). */
"use strict";

const PHASE = {
  salida: "Salida de balón", construccion: "Construcción", ultimo_tercio: "Último tercio",
  transicion_ofensiva: "Transición ofensiva", abp_ofensiva: "ABP ofensiva",
  bloque_alto: "Bloque alto / presión", bloque_medio: "Bloque medio", bloque_bajo: "Bloque bajo",
  transicion_defensiva: "Transición defensiva", abp_defensiva: "ABP defensiva",
};
const OFF = ["salida", "construccion", "ultimo_tercio", "transicion_ofensiva", "abp_ofensiva"];
const DEF = ["bloque_alto", "bloque_medio", "bloque_bajo", "transicion_defensiva", "abp_defensiva"];
const OUTCOME = {
  gol: "Gol", tiro: "Tiro", perdida: "Pérdida", fuera: "Fuera", progresa: "Progresa", continua: "Continúa",
  gol_concedido: "Gol en contra", tiro_concedido: "Tiro en contra", recupera: "Recupera", falta: "Falta",
  sin_recuperar: "Sin recuperar",
};
const GOOD = new Set(["gol", "tiro", "progresa", "recupera"]);
const BAD = new Set(["perdida", "gol_concedido", "tiro_concedido"]);
const EV = {
  pass: "Pase", shot: "Tiro", goal: "Gol", loss: "Pérdida", recovery: "Recuperación", foul: "Falta",
  set_piece: "Balón parado", dribble: "Regate", carry: "Conducción", ball_out: "Balón fuera",
  card: "Tarjeta", save: "Parada", note: "Nota",
};
const SP = { corner: "Córner", free_kick: "Tiro libre", throw_in: "Saque de banda", goal_kick: "Saque de puerta",
  kick_off: "Saque de centro", penalty: "Penalti" };

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const mmss = t => { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = Math.floor(t % 60); return `${m}:${String(s).padStart(2, "0")}`; };
const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;

function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) { return null; } }

const App = {
  token: store("tactica_token"), user: null, match: null, result: null, tab: "resumen", poll: null,
  landmarks: null, calib: { t: 0, points: [], sel: null },

  async api(path, opts = {}) {
    const headers = opts.headers || {};
    if (this.token) headers["X-Tactica-Token"] = this.token;
    if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
    const r = await fetch(path, { ...opts, headers });
    if (r.status === 401 && this.token && !path.startsWith("/api/auth/")) { this.logout(); throw new Error("Sesión caducada: vuelve a entrar"); }
    if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) {} throw new Error(typeof m === "string" ? m : JSON.stringify(m)); }
    return opts.raw ? r : r.json();
  },
  toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(this._tt); this._tt = setTimeout(() => t.classList.remove("show"), 2800); },
  async diag() {
    clearInterval(this.poll);
    const d = await this.api("/api/diag");
    $("#view").innerHTML = `<h1>Diagnóstico</h1><p class="sub">Copia esta página entera y pásasela a Claude si algo falla.</p>
      <div class="card"><pre id="diagtxt" style="white-space:pre-wrap;font-size:12px;margin:0">${esc(JSON.stringify(d, null, 2))}</pre></div>
      <div class="row"><button class="primary" onclick="navigator.clipboard.writeText($('#diagtxt').textContent).then(()=>App.toast('Copiado'))">Copiar</button><button onclick="App.go('matches')">← Partidos</button></div>`;
  },
  logout() { this.token = null; store("tactica_token", null); this.go("auth"); },

  async init() {
    if (!this.token) return this.go("auth");
    try { this.user = await this.api("/api/me"); } catch (e) { return; }
    $("#who").innerHTML = `${esc(this.user.club)} · ${esc(this.user.email)} <button class="small" onclick="App.diag()">Diagnóstico</button> <button class="small" onclick="App.logout()">Salir</button>`;
    const h = location.hash.match(/#m(\d+)/);
    if (h) this.openMatch(+h[1]); else this.go("matches");
  },

  go(view) {
    clearInterval(this.poll);
    if (view === "auth") return this.renderAuth();
    if (view === "matches") { location.hash = ""; return this.renderMatches(); }
  },

  /* ---------------- autenticación ---------------- */
  renderAuth() {
    $("#who").innerHTML = "";
    $("#view").innerHTML = `<div class="auth card">
      <h1>Bienvenido</h1><p class="sub">Análisis táctico automático de partidos a partir de vídeo.</p>
      <div class="tabs"><button class="on" id="tl">Entrar</button><button id="tr">Crear cuenta de club</button></div>
      <form id="af">
        <div id="regf" hidden><label>Club</label><input name="club" placeholder="AD Alcorcón Juvenil"><label>Tu nombre</label><input name="name"></div>
        <label>Email</label><input name="email" type="email" required>
        <label>Contraseña</label><input name="password" type="password" required minlength="8">
        <div class="row" style="margin-top:16px"><button class="primary" type="submit" id="ab">Entrar</button></div>
      </form></div>`;
    let reg = false;
    const sw = r => { reg = r; $("#regf").hidden = !r; $("#tl").classList.toggle("on", !r); $("#tr").classList.toggle("on", r); $("#ab").textContent = r ? "Crear cuenta" : "Entrar"; };
    $("#tl").onclick = () => sw(false); $("#tr").onclick = () => sw(true);
    $("#af").onsubmit = async ev => {
      ev.preventDefault();
      const f = Object.fromEntries(new FormData(ev.target));
      try {
        const r = await this.api(reg ? "/api/auth/register" : "/api/auth/login", { method: "POST", json: f });
        this.token = r.token; store("tactica_token", r.token); this.init();
      } catch (e) { this.toast(e.message); }
    };
  },

  /* ---------------- lista de partidos ---------------- */
  async renderMatches() {
    const ms = await this.api("/api/matches");
    const st = s => ({ done: '<span class="badge ok">Analizado</span>', error: '<span class="badge err">Error</span>',
      processing: '<span class="badge warn">Analizando</span>', queued: '<span class="badge warn">En cola</span>',
      uploaded: '<span class="badge">Pendiente de calibrar</span>', live: '<span class="badge err">● En directo</span>',
      stopping: '<span class="badge warn">Parando directo</span>' }[s] || s);
    $("#view").innerHTML = `<h1>Partidos</h1><p class="sub">Sube un partido, calibra el campo y la IA hará el resto.</p>
      <div class="grid g-side">
        <div class="card list">${ms.length ? ms.map(m => `<div class="item" style="cursor:pointer" onclick="App.openMatch(${m.id})">
            <div><b>${esc(m.title)}</b><div class="tiny muted">${esc(m.match_date || "")} · ${mmss(m.duration)} · ${esc(m.message || "")}</div>
            ${m.status === "processing" ? `<div class="bar" style="margin-top:6px;width:240px"><i style="width:${m.progress * 100}%"></i></div>` : ""}</div>
            <div>${st(m.status)}</div></div>`).join("") : '<p class="muted">Todavía no hay partidos. Sube uno o crea la demo.</p>'}</div>
        <div class="card"><h2>Subir partido</h2>
          <form id="up">
            <label>Título</label><input name="title" required placeholder="Alcorcón B vs Rayo — J12">
            <label>Fecha</label><input name="match_date" type="date">
            <label>Tipo de cámara</label>
            <select name="camera_mode"><option value="fixed">Fija que ve todo el campo (Veo, Pixellot, torre)</option>
              <option value="moving">Sigue el juego desde la grada (gira / zoom)</option></select>
            <div class="grid g2"><div><label>Largo del campo (m)</label><input name="pitch_length" type="number" value="105" step="0.5"></div>
              <div><label>Ancho (m)</label><input name="pitch_width" type="number" value="68" step="0.5"></div></div>
            <label>Vídeo (MP4, MOV, MKV…)</label><input name="file" type="file" accept="video/*" required>
            <div class="bar" style="margin:12px 0" hidden id="upb"><i style="width:0"></i></div>
            <div class="row"><button class="primary" type="submit">Subir</button><button type="button" onclick="App.demo()">Crear partido demo</button></div>
          </form>
          <div id="imp"></div>
          <h2 style="margin-top:22px">Partido en directo</h2>
          <p class="tiny muted">Pega el enlace de la emisión: YouTube en directo, RTMP o HLS (.m3u8). La app analiza mientras se juega y actualiza las estadísticas cada 30 segundos. Necesita GPU.</p>
          <form id="livef"><input name="title" placeholder="Título (p. ej. J6 · Alcorcón B vs …)" required>
            <input name="url" placeholder="https://www.youtube.com/watch?v=…  o  rtmp://…" required style="margin-top:8px">
            <div class="grid g2"><div><label>Largo (m)</label><input name="pitch_length" type="number" value="105"></div><div><label>Ancho (m)</label><input name="pitch_width" type="number" value="68"></div></div>
            <button class="primary" style="margin-top:10px">● Empezar directo</button></form></div></div>`;
    this.api("/api/imports").then(im => {
      if (!im.enabled) return;
      $("#imp").innerHTML = `<h2 style="margin-top:22px">Importar desde la carpeta de vídeos</h2>
        <p class="tiny muted">Para vídeos grandes: cópialos a <code>${esc(im.dir)}</code> (p. ej. en Google Drive) y aparecerán aquí. Usa título, cámara y medidas del formulario de arriba.</p>
        ${im.files.length ? im.files.map(f => `<div class="row" style="justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--line)"><span>${esc(f.name)} <span class="tiny muted">${f.size_mb} MB</span></span><button class="small" data-f="${esc(f.name)}">Importar</button></div>`).join("") : '<p class="muted tiny">La carpeta está vacía.</p>'}`;
      $("#imp").querySelectorAll("[data-f]").forEach(b => b.onclick = async () => {
        const f = Object.fromEntries(new FormData($("#up"))); delete f.file;
        b.disabled = true; b.textContent = "Importando…";
        try { const m = await this.api("/api/matches/import", { method: "POST", json: { ...f, title: f.title || b.dataset.f, filename: b.dataset.f, pitch_length: +f.pitch_length, pitch_width: +f.pitch_width } }); this.openMatch(m.id, "calibrar"); }
        catch (e) { this.toast(e.message); b.disabled = false; b.textContent = "Importar"; }
      });
    });
    $("#up").onsubmit = ev => { ev.preventDefault(); this.upload(new FormData(ev.target)); };
    $("#livef").onsubmit = async ev => {
      ev.preventDefault();
      const f = Object.fromEntries(new FormData(ev.target));
      try { const m = await this.api("/api/matches/live", { method: "POST", json: { ...f, pitch_length: +f.pitch_length, pitch_width: +f.pitch_width } }); this.openMatch(m.id); }
      catch (e) { this.toast(e.message); }
    };
    if (ms.some(m => ["processing", "queued", "live", "stopping"].includes(m.status))) this.poll = setInterval(() => this.renderMatches(), 5000);
  },

  upload(fd) {
    const xhr = new XMLHttpRequest();
    const bar = $("#upb"); bar.hidden = false;
    xhr.upload.onprogress = e => { if (e.lengthComputable) bar.firstElementChild.style.width = (100 * e.loaded / e.total) + "%"; };
    xhr.onload = () => {
      if (xhr.status >= 300) { let m = "Error al subir"; try { m = JSON.parse(xhr.responseText).detail; } catch (e) {} return this.toast(m); }
      const m = JSON.parse(xhr.responseText); this.openMatch(m.id, "calibrar");
    };
    xhr.onerror = () => this.toast("Error de red al subir");
    xhr.open("POST", "/api/matches"); xhr.setRequestHeader("X-Tactica-Token", this.token); xhr.send(fd);
  },
  async demo() { const m = await this.api("/api/matches/demo", { method: "POST" }); this.openMatch(m.id); },

  /* ---------------- partido ---------------- */
  async openMatch(id, tab) {
    clearInterval(this.poll);
    location.hash = "m" + id;
    this.match = await this.api(`/api/matches/${id}`);
    this.result = null;
    const m = this.match;
    const isLive = ["live", "stopping"].includes(m.status);
    if (m.status === "done" || isLive) {
      try { this.result = await this.api(`/api/matches/${id}/result`); } catch (e) { this.result = null; }
    }
    if (this.result) this.tab = tab || (["resumen", "fases", "mapas", "debilidades", "eventos", "vista2d"].includes(this.tab) ? this.tab : "resumen");
    else this.tab = (m.status === "uploaded" || m.status === "error") ? "calibrar" : "estado";
    this.renderMatch();
    if (isLive) this.poll = setInterval(async () => {
      if (["eventos", "calibrar"].includes(this.tab)) return;  // no interrumpir mientras se edita
      const n = await this.api(`/api/matches/${id}`);
      if (n.status !== "live") { clearInterval(this.poll); return this.openMatch(id, this.tab); }
      try { this.result = await this.api(`/api/matches/${id}/result`); this.match = n; this.renderMatch(); } catch (e) {}
    }, 30000);
  },

  renderMatch() {
    const m = this.match, r = this.result;
    const tabs = r ? [["resumen", "Resumen"], ["informe", "Informe por equipo"], ["fases", "Fases y clips"], ["mapas", "Mapas del campo"], ["debilidades", "Debilidades"],
      ["eventos", "Eventos"], ["vista2d", "Vista 2D"]] : [];
    if (m.has_video && m.status !== "processing" && m.status !== "queued") tabs.push(["calibrar", r ? "Recalibrar" : "Calibrar y analizar"]);
    if (!r && ["processing", "queued", "live"].includes(m.status)) tabs.unshift(["estado", "Estado"]);
    $("#view").innerHTML = `<div class="row" style="justify-content:space-between"><div><h1>${esc(m.title)}</h1>
        <p class="sub">${esc(m.match_date || "")} ${m.duration ? "· " + mmss(m.duration) : ""} · ${esc(m.message || "")}</p></div>
        <div class="row">${m.status === "live" ? `<span class="badge err">● EN DIRECTO</span><button class="danger" onclick="App.stopLive()">Parar directo</button>` : ""}<button onclick="App.go('matches')">← Partidos</button><button class="danger" onclick="App.del()">Borrar</button></div></div>
      <div class="tabs">${tabs.map(([k, l]) => `<button class="${this.tab === k ? "on" : ""}" onclick="App.setTab('${k}')">${l}</button>`).join("")}</div>
      <div id="tabv"></div>`;
    this.renderTab();
  },
  setTab(t) { this.tab = t; this.renderMatch(); },
  async stopLive() { if (!confirm("¿Parar el directo? Se guarda todo lo analizado.")) return; await this.api(`/api/matches/${this.match.id}/stop`, { method: "POST" }); this.toast("Parando…"); },
  async del() { if (!confirm("¿Borrar el partido y todos sus datos?")) return; await this.api(`/api/matches/${this.match.id}`, { method: "DELETE" }); this.go("matches"); },

  renderTab() {
    const fn = { estado: "tabEstado", calibrar: "tabCalibrar", resumen: "tabResumen", fases: "tabFases", mapas: "tabMapas",
      informe: "tabInforme", debilidades: "tabDebilidades", eventos: "tabEventos", vista2d: "tab2D" }[this.tab];
    this[fn]($("#tabv"));
  },

  tabEstado(el) {
    const m = this.match;
    el.innerHTML = `<div class="card"><h2>${m.status === "queued" ? "En cola" : "Analizando el partido"}</h2>
      <div class="bar" style="height:12px"><i style="width:${(m.progress || 0) * 100}%"></i></div>
      <p class="muted">${esc(m.message)}</p><div id="stale"></div><p class="tiny muted">Puedes cerrar esta página, pero <b>deja abierta la pestaña de Colab</b>: el análisis corre allí. Se guarda cada 5 minutos de vídeo, así que si se corta se reanuda donde se quedó.</p></div>`;
    const staleMsg = n => n.status === "processing" && n.stale_s > 300
      ? `<div class="warn">⚠ No avanza desde hace ${Math.round(n.stale_s / 60)} min. Lo más probable es que Colab se haya desconectado. Abre el cuaderno y ejecuta otra vez las celdas 2, 3 y 4: el análisis se reanuda solo desde el último bloque guardado.</div>` : "";
    $("#stale").innerHTML = staleMsg(m);
    this.poll = setInterval(async () => {
      const n = await this.api(`/api/matches/${m.id}`);
      if (!["processing", "queued"].includes(n.status) && !(n.status === "live" && !this.result)) { clearInterval(this.poll); this.openMatch(m.id); }
      else if (n.status === "live") { try { await this.api(`/api/matches/${m.id}/result`); clearInterval(this.poll); this.openMatch(m.id); } catch (e) {} }
      else { this.match = n; el.querySelector(".bar i").style.width = (n.progress * 100) + "%"; el.querySelector("p.muted").textContent = n.message; $("#stale").innerHTML = staleMsg(n); }
    }, 3000);
  },

  /* ---------------- calibración ---------------- */
  async tabCalibrar(el) {
    const m = this.match, cfg = m.config;
    const L = cfg.pitch.length, W = cfg.pitch.width;
    this.landmarks = await this.api(`/api/landmarks?length=${L}&width=${W}`);
    this.lineNames = this.lineNames || await this.api("/api/calib_lines");
    this.plines = pitchLines(L, W);
    // estado de calibración propio de cada partido: varios fotogramas clave, cada uno con sus puntos y su mapeo
    if (this.calib.mid !== m.id) {
      const kfs = ((m.calibration && (m.calibration.keyframes || (m.calibration.image_points ? [m.calibration] : []))) || [])
        .map(k => ({ t: k.t, error: k.error_m, H: k.H || null, manual: !!k.manual,
          points: k.items || (k.landmarks || []).map((lm, i) => ({ landmark: lm, img: k.image_points[i] })) }));
      this.calib = { mid: m.id, t: kfs.length ? kfs[0].t : Math.min(600, Math.floor((m.duration || 60) / 2)), kfs, sel: null,
        lines: null, camera: m.calibration && m.calibration.camera, adjust: false };
    }
    const c = this.calib;
    c.t = Math.min(c.t, Math.max(0, Math.floor((m.duration || 60) - 1)));
    el.innerHTML = `<div class="grid g-calib">
      <div><div class="card">
        <div class="row"><h2 style="margin:0">1. Calibra el campo</h2><span class="grow"></span><span id="ckfs" class="chips"></span></div>
        <div class="row" style="margin-top:8px"><input type="range" id="ct" min="0" max="${Math.floor((m.duration || 60) - 1)}" value="${c.t}" class="grow" style="width:auto">
          <button class="small" id="cm5">−5 s</button><button class="small" id="cp5">+5 s</button><b id="ctl">${mmss(c.t)}</b></div>
        <div id="cbox" class="calibwrap">
          <div class="ctools">
            <button class="small ${c.adjust ? "on" : ""}" id="cadj" title="Arrastra las líneas o los puntos del mapeo para que encajen">✋ Ajustar a mano</button>
            <button class="small" id="cprop" title="Calcula el mapeo de este momento a partir de los fotogramas ya calibrados">🎯 Proponer mapeo</button>
            <button class="small" id="crl" title="Girar a la izquierda">⟲</button><button class="small" id="crr" title="Girar a la derecha">⟳</button>
            <button class="small" id="ctu" title="Más perspectiva (fondo más pequeño)">◢ Persp. +</button><button class="small" id="ctd" title="Menos perspectiva">◣ Persp. −</button>
            <button class="small" id="cuh" title="Deshacer el último ajuste">↶</button>
            <button class="small" id="cfs" title="Pantalla completa">⛶</button>
            <span id="cstat" class="tiny"></span>
          </div>
          <div class="calib"><img id="cimg" alt="fotograma"><canvas id="ccv"></canvas></div>
        </div>
        <p class="tiny muted" id="chelp"></p>
      </div>
      <div class="grid g2" style="margin-top:12px">
        <div class="card"><h2>2. Lanza el análisis</h2>
          <label>Tipo de cámara</label><select id="ccam"><option value="fixed">Fija (ve todo el campo)</option><option value="moving">Gira desde la grada / sigue el juego</option></select>
          <div class="grid g2"><div><label>Largo (m)</label><input id="cL" type="number" value="${L}"></div><div><label>Ancho (m)</label><input id="cW" type="number" value="${W}"></div></div>
          <div class="grid g2"><div><label>Desde (min, opcional)</label><input id="cs" type="number" min="0" step="0.5"></div><div><label>Hasta (min)</label><input id="ce" type="number" min="0" step="0.5"></div></div>
          <button class="primary" id="cgo" style="margin-top:10px">Analizar partido</button></div>
        <div class="card" id="cauto"></div></div></div>
      <div class="sidecol">
        <div class="card"><h3>Plano</h3><div id="cpitch"></div>
          <div id="cplist" class="tiny" style="margin-top:8px"></div>
          <div class="row" style="margin-top:10px"><button class="primary" id="csave">Guardar este fotograma</button><button class="small" id="cundo">Deshacer punto</button><button class="small" id="cclr">Vaciar</button></div>
          <div id="cres" class="tiny"></div></div>
        <div class="card" id="ccamcard"></div></div></div>`;
    $("#ccam").value = cfg.vision.camera_mode;
    const img = $("#cimg"), cv = $("#ccv");
    this.api("/api/pitchmodel").then(pm => {
      $("#cauto").innerHTML = pm.available
        ? `<h3>Detección automática (referencia)</h3><p class="tiny" id="cautos">—</p><button class="small" id="cauton">Probar en este fotograma</button>
           <p class="tiny muted">En cámaras bajas puede equivocarse. Si las líneas no encajan, usa el ajuste a mano.</p>`
        : `<h3>Detección automática</h3><p class="tiny muted">No activada: calibra a mano 1–3 fotogramas y la app propone el resto.</p>`;
      if ($("#cauton")) $("#cauton").onclick = async () => {
        $("#cautos").textContent = "Buscando…";
        try {
          const r = await this.api(`/api/matches/${m.id}/autocalib?t=${c.t}`);
          if (r.ok) { c.lines = r.lines; $("#cautos").innerHTML = `Reconoce <b>${r.points}</b> puntos (líneas verdes). Compruébalo a ojo.`; }
          else $("#cautos").textContent = "⚠ " + r.message;
          this.drawCalib();
        } catch (e) { $("#cautos").textContent = e.message; }
      };
    });
    const cur = () => c.kfs.find(k => Math.abs(k.t - c.t) < 0.5);
    const pts = () => (cur() ? cur().points : (c.tmp && c.tmp.t === c.t ? c.tmp.points : []));
    const setPts = p => { if (cur()) { cur().points = p; cur().dirty = true; } else c.tmp = { t: c.t, points: p }; };
    this._calibPts = pts;
    const stat = (t) => { $("#cstat").innerHTML = t || ""; };
    const help = () => {
      $("#chelp").innerHTML = c.adjust
        ? "<b>Ajuste a mano:</b> arrastra un <b>punto</b> (círculo) o cualquier <b>línea</b> hasta su sitio en el césped; lo que sueltas queda fijado (amarillo) y lo demás se adapta. Arrastra fuera de las líneas para <b>mover todo</b>; rueda del ratón = <b>acercar/alejar</b>. ⟲ ⟳ giran y «Persp.» cambia la inclinación. Cuando encaje: «Guardar este fotograma»."
        : "Toca un punto o una línea en el plano de la derecha y luego haz clic en ese sitio de la imagen (verás una lupa). Mínimo 4 puntos, o pulsa «✋ Ajustar a mano» y arrastra las líneas verdes. Con 1–3 fotogramas guardados, la app <b>propone sola</b> el mapeo de cualquier otro momento.";
    };
    const drawCam = () => {
      const k = c.camera;
      $("#ccamcard").innerHTML = `<h3>📷 Cámara</h3>` + (!k ? `<p class="tiny muted">Al guardar un fotograma, la app calcula desde dónde graba la cámara (distancia y altura). Con eso entiende la perspectiva al girar.</p>`
        : `<p>A <b>${k.dist_touchline_m} m</b> de la ${esc(k.side)}, a <b>${k.height_m} m</b> de altura, frente al metro <b>${k.along_m}</b> del campo.</p>` +
          (k.plausible === false ? `<div class="warn">Esa posición no es realista: algún fotograma está mal. Revísalos con «✋ Ajustar a mano».</div>`
            : k.consistent === false ? `<div class="warn">Los fotogramas no cuadran del todo entre sí (desvío en px: ${(k.px_error_per_kf || []).join(", ")}). Revisa el que más se desvía.</div>`
            : `<p class="tiny muted">Si esto se parece a la realidad, la perspectiva está bien entendida y se aplica a todo el partido.</p>`));
    };
    const drawKfs = () => {
      $("#ckfs").innerHTML = c.kfs.length ? c.kfs.map(k => `<button class="small ${Math.abs(k.t - c.t) < 0.5 ? "on" : ""}" data-t="${k.t}">${mmss(k.t)}${k.manual ? " ✋" : ""}${k.error != null ? " · " + k.error + " m" : ""}</button><button class="small danger" data-del="${k.t}" title="Quitar">✕</button>`).join("")
        : '<span class="tiny muted">Aún no hay fotogramas guardados.</span>';
      $("#ckfs").querySelectorAll("[data-t]").forEach(b => b.onclick = () => { c.t = +b.dataset.t; $("#ct").value = c.t; $("#ctl").textContent = mmss(c.t); load(); });
      $("#ckfs").querySelectorAll("[data-del]").forEach(b => b.onclick = async () => {
        await this.api(`/api/matches/${m.id}/calibration/delete`, { method: "POST", json: { t: +b.dataset.del } });
        c.kfs = c.kfs.filter(k => Math.abs(k.t - +b.dataset.del) > 0.5); c.lines = null; c.G = null;
        const mm = await this.api(`/api/matches/${m.id}`); c.camera = mm.calibration && mm.calibration.camera; drawCam();
        drawKfs(); this.drawCalibSide(); this.drawCalib();
      });
    };
    this._drawKfs = drawKfs;
    const propose = async (auto) => {
      if (!c.kfs.some(k => k.H)) { if (!auto) this.toast("Guarda primero un fotograma calibrado"); return; }
      const t0 = c.t; stat("⏳ Calculando la perspectiva de este momento…");
      try {
        const r = await this.api(`/api/matches/${m.id}/propose?t=${t0}`);
        if (c.t !== t0) return;
        this.setH(r.H, "propuesta"); c.dirtyH = true;
        stat(`🎯 Mapeo propuesto (${esc(r.how)}). Si encaja, «Guardar»; si no, «✋ Ajustar a mano».`);
      } catch (e) { if (c.t === t0) stat("⚠ " + esc(e.message)); }
    };
    const load = () => {
      c.lines = null; c.sel = null; c.pins = []; c.undo = []; c.dirtyH = false;
      const k = cur(); c.G = k && k.H ? inv3(k.H) : null; c.Hsrc = k && k.H ? "guardado" : null;
      img.src = `/api/matches/${m.id}/frame?t=${c.t}&tt=${this.token}`; drawKfs(); this.drawCalibSide(); $("#cres").textContent = ""; stat("");
      if (!k && c.kfs.some(x => x.H)) propose(true);
    };
    img.onerror = () => { $("#cres").textContent = "⚠ No se pudo leer ese fotograma. Prueba otro momento."; };
    img.onload = () => this.drawCalib();
    $("#ct").oninput = e => { c.t = +e.target.value; $("#ctl").textContent = mmss(c.t); };
    $("#ct").onchange = load;
    $("#cm5").onclick = () => { c.t = Math.max(0, c.t - 5); $("#ct").value = c.t; $("#ctl").textContent = mmss(c.t); load(); };
    $("#cp5").onclick = () => { c.t = Math.min(+$("#ct").max, c.t + 5); $("#ct").value = c.t; $("#ctl").textContent = mmss(c.t); load(); };
    $("#cprop").onclick = () => propose(false);
    $("#cadj").onclick = () => {
      if (!c.G) return this.toast("Primero hace falta un mapeo: marca 4 puntos y guarda, o pulsa «🎯 Proponer mapeo»");
      c.adjust = !c.adjust; $("#cadj").classList.toggle("on", c.adjust); c.sel = null; help(); this.drawCalibSide(); this.drawCalib();
    };
    const imgTf = (T) => { if (!c.G) return; c.undo.push({ G: c.G, pins: c.pins.map(p => ({ ...p })) }); c.G = mul3(T, c.G);
      c.pins.forEach(p => { p.img = apply(T, p.img); }); c.dirtyH = true; c.Hsrc = "ajustado"; this.drawCalib(); };
    const ctr = () => [img.naturalWidth / 2, img.naturalHeight / 2];
    const about = (M, [x, y]) => mul3([[1, 0, x], [0, 1, y], [0, 0, 1]], mul3(M, [[1, 0, -x], [0, 1, -y], [0, 0, 1]]));
    const rot = a => [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]];
    $("#crl").onclick = () => imgTf(about(rot(-0.6 * Math.PI / 180), ctr()));
    $("#crr").onclick = () => imgTf(about(rot(0.6 * Math.PI / 180), ctr()));
    const tilt = k => { const [x, y] = ctr(); const T = about([[1, 0, 0], [0, 1, 0], [0, k, 1]], [x, y]);
      // conserva la escala en el centro de la imagen
      return T; };
    $("#ctu").onclick = () => imgTf(tilt(-4e-5));
    $("#ctd").onclick = () => imgTf(tilt(4e-5));
    $("#cuh").onclick = () => { const u = c.undo.pop(); if (!u) return; c.G = u.G; c.pins = u.pins; c.dirtyH = true; this.drawCalib(); };
    $("#cfs").onclick = () => { const b = $("#cbox"); if (document.fullscreenElement) document.exitFullscreen(); else if (b.requestFullscreen) b.requestFullscreen(); };
    document.onfullscreenchange = () => setTimeout(() => this.drawCalib(), 60);
    window.onresize = () => this.drawCalib();

    // ---- ratón sobre la imagen: clic para marcar, arrastre para ajustar, lupa ----
    const toImg = e => { const r = img.getBoundingClientRect(); return [(e.clientX - r.left) * img.naturalWidth / r.width, (e.clientY - r.top) * img.naturalHeight / r.height]; };
    let drag = null;
    cv.onmousedown = e => {
      if (!c.adjust || !c.G) return;
      e.preventDefault();
      const p = toImg(e), hit = this.calibHit(p);
      c.undo.push({ G: c.G, pins: c.pins.map(q => ({ ...q })) });
      drag = hit ? { kind: "pt", hit, G0: c.G } : { kind: "pan", from: p, G0: c.G, pins0: c.pins.map(q => ({ ...q })) };
    };
    window.onmousemove = e => {
      if (!$("#ccv")) return;
      const r = img.getBoundingClientRect();
      const inside = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
      const p = toImg(e);
      if (drag) {
        if (drag.kind === "pan") {
          const T = [[1, 0, p[0] - drag.from[0]], [0, 1, p[1] - drag.from[1]], [0, 0, 1]];
          c.G = mul3(T, drag.G0); c.pins = drag.pins0.map(q => ({ ...q, img: apply(T, q.img) }));
        } else {
          c.G = this.calibSolve(drag.G0, drag.hit, p);
        }
        c.dirtyH = true; c.Hsrc = "ajustado"; this.drawCalib(); return;
      }
      c.mouse = inside ? p : null;
      cv.style.cursor = c.adjust ? (inside && this.calibHit(p) ? "grab" : "move") : "default";
      this.drawCalib();
    };
    window.onmouseup = e => {
      if (!drag) return;
      if (drag.kind === "pt") {
        const p = toImg(e), h = drag.hit;
        c.pins = c.pins.filter(q => !(q.pitch[0] === h.pitch[0] && q.pitch[1] === h.pitch[1])).concat([{ ...h, img: p }]);
      }
      drag = null; this.drawCalib();
    };
    cv.onwheel = e => {
      if (!c.adjust || !c.G) return;
      e.preventDefault();
      const f = e.deltaY < 0 ? 1.015 : 1 / 1.015;
      imgTf(about([[f, 0, 0], [0, f, 0], [0, 0, 1]], toImg(e)));
    };
    cv.onclick = e => {
      if (c.adjust) return;
      if (!c.sel) return this.toast("Primero elige un punto o una línea en el plano (o pulsa «✋ Ajustar a mano»)");
      const xy = toImg(e).map(Math.round);
      if (c.sel.startsWith("line:")) {  // línea: se pueden hacer varios clics seguidos
        setPts(pts().concat([{ line: c.sel.slice(5), img: xy }]));
      } else {
        setPts(pts().filter(p => p.landmark !== c.sel).concat([{ landmark: c.sel, img: xy }]));
        c.sel = null;
      }
      c.lines = null; c.dirtyH = false; this.drawCalibSide(); this.drawCalib();
    };
    $("#cundo").onclick = () => { setPts(pts().slice(0, -1)); c.lines = null; this.drawCalibSide(); this.drawCalib(); };
    $("#cclr").onclick = () => { setPts([]); c.pins = []; c.lines = null; this.drawCalibSide(); this.drawCalib(); };
    $("#csave").onclick = async () => {
      // puntos fijados al arrastrar → también cuentan como puntos/líneas marcados
      const extra = (c.pins || []).filter(p => p.landmark || p.line).map(p => p.landmark ? { landmark: p.landmark, img: p.img.map(Math.round) } : { line: p.line, img: p.img.map(Math.round) });
      const base = pts().filter(p => !(p.landmark && extra.some(x => x.landmark === p.landmark)));
      const all = base.concat(extra);
      const useH = c.dirtyH && c.G;
      if (!useH && all.filter(p => p.landmark).length < 4) return this.toast("Marca al menos 4 puntos, o ajusta el mapeo a mano arrastrando las líneas");
      $("#csave").disabled = true;
      try {
        const body = { t: c.t, points: all };
        if (useH) body.H = inv3(c.G);
        const r = await this.api(`/api/matches/${m.id}/calibration`, { method: "POST", json: body });
        c.kfs = c.kfs.filter(k => Math.abs(k.t - c.t) > 0.5).concat([{ t: c.t, points: all, error: r.error_m, H: r.H, manual: !!useH }]).sort((a, b) => a.t - b.t);
        c.tmp = null; c.lines = null; c.G = inv3(r.H); c.pins = []; c.dirtyH = false; c.Hsrc = "guardado";
        c.camera = r.camera; drawCam(); this.drawCalib(); drawKfs(); this.drawCalibSide(); stat("");
        $("#cres").innerHTML = `<p>✅ Guardado${r.error_m != null ? `. Error medio con tus puntos: <b>${r.error_m} m</b>` : ""} · <span class="badge ${r.quality === "buena" || r.quality === "ajustada a mano" ? "ok" : r.quality === "mala" ? "err" : "warn"}">${r.quality}</span></p>` +
          (r.warning ? `<div class="warn">⚠ ${esc(r.warning)}</div>` : "") +
          (r.dims_suggestion ? `<div class="warn">📏 Por las líneas, el campo parece medir <b>${r.dims_suggestion.L} × ${r.dims_suggestion.W} m</b> (ahora: ${L} × ${W}). <button class="small" id="cdims">Usar estas medidas</button></div>` : "") +
          `<p class="muted">Ahora mueve la barra a un momento en que la cámara mire a otra zona: la app propondrá el mapeo y solo tendrás que retocarlo.</p>`;
        if (r.dims_suggestion) $("#cdims").onclick = async () => {
          await this.api(`/api/matches/${m.id}/pitchdims`, { method: "POST", json: r.dims_suggestion });
          this.toast("Medidas actualizadas y fotogramas recalculados");
          this.calib.mid = null; this.match = await this.api(`/api/matches/${m.id}`); this.openMatch(m.id, "calibrar");
        };
      } catch (e) { this.toast(e.message); }
      $("#csave").disabled = false;
    };
    $("#cgo").onclick = async () => {
      const mins = v => v === "" ? null : +v * 60;
      if (c.kfs.some(k => k.dirty)) return this.toast("Tienes cambios sin guardar en algún fotograma");
      try {
        await this.api(`/api/matches/${m.id}/start`, { method: "POST", json: { camera_mode: $("#ccam").value,
          pitch_length: +$("#cL").value, pitch_width: +$("#cW").value, start: mins($("#cs").value), end: mins($("#ce").value) } });
        this.toast("Análisis en cola"); this.openMatch(m.id);
      } catch (e) { this.toast(e.message); }
    };
    this._calibHelp = help; help(); drawCam(); load();
  },
  setH(H, src) { const c = this.calib; c.undo = c.undo || []; if (c.G) c.undo.push({ G: c.G, pins: (c.pins || []).map(p => ({ ...p })) }); c.G = inv3(H); c.Hsrc = src; this.drawCalib(); },
  /* elementos arrastrables del mapeo: puntos conocidos visibles y cualquier punto de una línea */
  calibHit(p) {
    const c = this.calib, img = $("#cimg"); if (!c.G || !img) return null;
    const k = img.clientWidth / img.naturalWidth, tol = 11 / k;
    let best = null, bd = tol;
    for (const [name, xy] of Object.entries(this.landmarks)) {
      const q = projPt(c.G, xy); if (!q) continue;
      const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; best = { landmark: name, pitch: xy }; }
    }
    if (best) return best;
    bd = tol * 0.8;
    for (const ln of this.plines) for (const xy of ln.dense) {
      const q = projPt(c.G, xy); if (!q) continue;
      const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; best = { line: ln.name, pitch: xy }; }
    }
    return best;
  },
  /* nuevo mapeo: el punto arrastrado va al ratón, los fijados se quedan y el resto se mueve lo mínimo */
  calibSolve(G0, hit, p) {
    const c = this.calib, img = $("#cimg"), Wd = img.naturalWidth, Hd = img.naturalHeight;
    const L = this.match.config.pitch.length, W = this.match.config.pitch.width;
    const corr = [];
    for (let x = 0; x <= L + 0.01; x += L / 10) for (let y = 0; y <= W + 0.01; y += W / 6) {
      const q = projPt(G0, [x, y]); if (q && q[0] > -0.2 * Wd && q[0] < 1.2 * Wd && q[1] > -0.2 * Hd && q[1] < 1.2 * Hd) corr.push([[x, y], q, 0.6]);
    }
    for (const pin of c.pins || []) if (!(pin.pitch[0] === hit.pitch[0] && pin.pitch[1] === hit.pitch[1])) corr.push([pin.pitch, pin.img, 25]);
    corr.push([hit.pitch, p, 60]);
    return dltWeighted(corr, Wd, Hd) || G0;
  },
  lmLabel(k) {
    const side = k.startsWith("left_") ? " (izq.)" : k.startsWith("right_") ? " (der.)" : "";
    const b = k.replace(/^(left|right)_/, "");
    const T = { corner_top_left: "Córner sup. izq.", corner_top_right: "Córner sup. der.", corner_bottom_left: "Córner inf. izq.",
      corner_bottom_right: "Córner inf. der.", halfway_top: "Medio campo · banda sup.", halfway_bottom: "Medio campo · banda inf.",
      center_spot: "Punto central", circle_top: "Círculo central · arriba", circle_bottom: "Círculo central · abajo",
      circle_left: "Círculo central · izq.", circle_right: "Círculo central · der.", circle_top_left: "Círculo central · arriba-izq.",
      circle_top_right: "Círculo central · arriba-der.", circle_bottom_left: "Círculo central · abajo-izq.", circle_bottom_right: "Círculo central · abajo-der.",
      box_top_line: "Área grande · fondo arriba", box_bottom_line: "Área grande · fondo abajo", box_top_corner: "Área grande · esquina arriba",
      box_bottom_corner: "Área grande · esquina abajo", six_top_line: "Área pequeña · fondo arriba", six_bottom_line: "Área pequeña · fondo abajo",
      six_top_corner: "Área pequeña · esquina arriba", six_bottom_corner: "Área pequeña · esquina abajo", penalty_spot: "Punto de penalti",
      arc_top: "Media luna · corte arriba", arc_bottom: "Media luna · corte abajo", arc_apex: "Media luna · punto central",
      post_top: "Palo de arriba (base)", post_bottom: "Palo de abajo (base)" };
    return (T[b] || T[k] || k) + side;
  },
  drawCalibSide() {
    const L = this.match.config.pitch.length, W = this.match.config.pitch.width, c = this.calib;
    const pts = this._calibPts ? this._calibPts() : [];
    const done = new Set(pts.filter(p => p.landmark).map(p => p.landmark));
    const usedLines = {};
    pts.filter(p => p.line).forEach(p => usedLines[p.line] = (usedLines[p.line] || 0) + 1);
    const lines = this.plines.filter(l => l.name).map(l => {
      const k = l.name, on = c.sel === "line:" + k, used = usedLines[k];
      const d = "M" + l.pts.map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join(" L");
      return `<path d="${d}" fill="none" stroke="${on ? "#c6f24e" : used ? "#4fd18b" : "transparent"}" stroke-width="${on || used ? 0.9 : 2.6}" style="cursor:pointer;pointer-events:stroke" data-l="${k}"><title>${this.lineNames[k] || k}</title></path>`;
    }).join("");
    const dots = Object.entries(this.landmarks).map(([k, [x, y]]) =>
      `<circle cx="${x}" cy="${y}" r="${c.sel === k ? 2.2 : 1.4}" fill="${c.sel === k ? "#c6f24e" : done.has(k) ? "#4fd18b" : "#fff"}" stroke="#000" stroke-width=".3" style="cursor:pointer" data-k="${k}"><title>${this.lmLabel(k)}</title></circle>`).join("");
    $("#cpitch").innerHTML = pitchSVG(L, W, lines + dots);
    const pick = v => { c.sel = v; if (c.adjust) { c.adjust = false; $("#cadj").classList.remove("on"); if (this._calibHelp) this._calibHelp(); } this.drawCalibSide(); this.drawCalib(); };
    $("#cpitch").querySelectorAll("[data-k]").forEach(n => n.onclick = () => pick(n.dataset.k));
    $("#cpitch").querySelectorAll("[data-l]").forEach(n => n.onclick = () => pick("line:" + n.dataset.l));
    const selTxt = !c.sel ? "<p class='muted'>Toca un punto blanco o una línea del plano (pasa el ratón para ver el nombre).</p>"
      : c.sel.startsWith("line:") ? `<p>Haz 2–4 clics en la imagen sobre <b>${this.lineNames[c.sel.slice(5)]}</b> (en cualquier parte de la línea). Cuando acabes, elige otra cosa.</p>`
      : `<p>Ahora haz clic en <b>${this.lmLabel(c.sel)}</b> en la imagen.</p>`;
    const nl = Object.values(usedLines).reduce((a, b) => a + b, 0);
    $("#cplist").innerHTML = selTxt + `${mmss(c.t)}: ${done.size} puntos · ${nl} clics en líneas ` +
      [...done].map(k => `<span class="badge">${this.lmLabel(k)}</span>`).join(" ") + " " +
      Object.entries(usedLines).map(([k, n]) => `<span class="badge ok">${this.lineNames[k]} ×${n}</span>`).join(" ");
  },
  drawCalib() {
    const img = $("#cimg"), cv = $("#ccv"); if (!img || !img.naturalWidth) return;
    const c = this.calib;
    cv.width = img.clientWidth; cv.height = img.clientHeight;
    const k = img.clientWidth / img.naturalWidth, g = cv.getContext("2d");
    g.clearRect(0, 0, cv.width, cv.height);
    const strokePoly = pl => { g.beginPath(); pl.forEach(([x, y], i) => i ? g.lineTo(x * k, y * k) : g.moveTo(x * k, y * k)); g.stroke(); };
    if (c.G) {
      g.strokeStyle = c.Hsrc === "propuesta" ? "rgba(90,200,255,.95)" : "rgba(80,255,140,.95)"; g.lineWidth = c.adjust ? 2.2 : 2;
      for (const ln of this.plines) for (const seg of projPolyline(c.G, ln.dense)) strokePoly(seg);
      if (c.adjust) {
        for (const [name, xy] of Object.entries(this.landmarks)) {
          const q = projPt(c.G, xy); if (!q || q[0] < 0 || q[1] < 0 || q[0] > img.naturalWidth || q[1] > img.naturalHeight) continue;
          g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.beginPath(); g.arc(q[0] * k, q[1] * k, 6, 0, 7); g.stroke();
        }
        for (const pin of c.pins || []) { g.fillStyle = "#ffd84a"; g.beginPath(); g.arc(pin.img[0] * k, pin.img[1] * k, 6, 0, 7); g.fill(); }
      }
    } else if (c.lines) {
      g.strokeStyle = "rgba(80,255,140,.9)"; g.lineWidth = 2;
      for (const ln of c.lines) strokePoly(ln);
    }
    g.font = "12px sans-serif";
    for (const p of (this._calibPts ? this._calibPts() : [])) {
      g.fillStyle = "#c6f24e"; g.beginPath(); g.arc(p.img[0] * k, p.img[1] * k, 4.5, 0, 7); g.fill();
      if (!c.adjust) { g.fillStyle = "#fff"; g.fillText(p.landmark ? this.lmLabel(p.landmark) : "· " + (this.lineNames[p.line] || p.line), p.img[0] * k + 7, p.img[1] * k - 6); }
    }
    // lupa para marcar con precisión
    if (c.mouse && c.sel && !c.adjust) {
      const [x, y] = c.mouse, R = 70, Z = 3, cx = x * k, cy = y * k;
      const ox = cx + R + 18 > cv.width ? cx - R - 18 : cx + R + 18, oy = cy - R - 18 < 0 ? cy + R + 18 : cy - R - 18;
      g.save(); g.beginPath(); g.arc(ox, oy, R, 0, 7); g.clip();
      const sw = 2 * R / (Z * k);
      g.drawImage(img, x - sw / 2, y - sw / 2, sw, sw, ox - R, oy - R, 2 * R, 2 * R);
      g.restore();
      g.strokeStyle = "#c6f24e"; g.lineWidth = 2; g.beginPath(); g.arc(ox, oy, R, 0, 7); g.stroke();
      g.fillStyle = "#ff3d6e"; g.beginPath(); g.arc(ox, oy, 2.5, 0, 7); g.fill();
    }
  },

  /* ---------------- utilidades de resultado ---------------- */
  teamName(k) { return this.result.teams[k].name; },
  teamColor(k) { return rgb(this.result.teams[k].color); },
  clipOf(id) {
    const r = this.result;
    const s = r.segments.find(x => x.id === id); if (s) return { start: s.clip[0], end: s.clip[1], label: `${PHASE[s.phase]} · ${this.teamName(s.team)} · ${mmss(s.start)}` };
    const e = r.events.find(x => x.id === id); if (e) return { start: e.clip[0], end: e.clip[1], label: `${EV[e.type] || e.type} · ${this.teamName(e.team)} · ${mmss(e.t)}` };
    return null;
  },
  videoHTML() {
    if (!this.result.has_video) return `<div class="card muted">Este partido no tiene vídeo (demo). Usa la Vista 2D para ver las jugadas.</div>`;
    return `<video id="vid" class="video" controls preload="metadata" src="${this.match.video_url}?tt=${this.token}"></video>`;
  },
  play(start, end) {
    const v = $("#vid");
    if (!v) { this.tab = "vista2d"; this._t2d = start; return this.renderMatch(); }
    v.currentTime = start; v.play();
    v.ontimeupdate = () => { if (end && v.currentTime >= end) { v.pause(); v.ontimeupdate = null; } };
    v.scrollIntoView({ behavior: "smooth", block: "center" });
  },
  download(start, end, name) { window.open(`/api/matches/${this.match.id}/clip?start=${start}&end=${end}&name=${encodeURIComponent(name)}&tt=${this.token}`); },
  async reel(clips, title) {
    if (!clips.length) return this.toast("No hay clips");
    this.toast(`Generando compilación de ${clips.length} clips…`);
    try {
      const r = await this.api(`/api/matches/${this.match.id}/reel`, { method: "POST", raw: true, json: { title, clips: clips.slice(0, 60).map(c => [c.start, c.end, c.label]) } });
      const b = await r.blob(); const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = title + ".mp4"; a.click();
    } catch (e) { this.toast(e.message); }
  },

  /* ---------------- resumen ---------------- */
  tabResumen(el) {
    const r = this.result, s0 = r.stats[0], s1 = r.stats[1];
    const rows = [
      ["Posesión %", s0.possession_pct, s1.possession_pct], ["Pases", s0.passes, s1.passes], ["Precisión de pase %", s0.pass_accuracy, s1.pass_accuracy],
      ["Pases progresivos", s0.progressive_passes, s1.progressive_passes], ["Pases al último tercio", s0.passes_into_final_third, s1.passes_into_final_third],
      ["Conducciones progresivas", s0.progressive_carries, s1.progressive_carries], ["Tiros", s0.shots, s1.shots], ["Tiros a puerta", s0.shots_on_target, s1.shots_on_target],
      ["xG (aprox.)", s0.xg, s1.xg], ["Posibles goles", s0.possible_goals + s0.goals_manual, s1.possible_goals + s1.goals_manual],
      ["Regates (exitosos)", `${s0.dribbles} (${s0.dribbles_won})`, `${s1.dribbles} (${s1.dribbles_won})`],
      ["Pérdidas", s0.losses, s1.losses], ["…en su primer tercio", s0.losses_by_third[0], s1.losses_by_third[0]],
      ["Recuperaciones", s0.recoveries, s1.recoveries], ["…en último tercio", s0.recoveries_by_third[2], s1.recoveries_by_third[2]],
      ["Faltas (inferidas)", s0.fouls, s1.fouls], ["Córners", s0.corners, s1.corners], ["PPDA (menos = más presión)", s0.ppda ?? "–", s1.ppda ?? "–"],
    ];
    const num = v => typeof v === "number" ? v : parseFloat(v) || 0;
    el.innerHTML = `${r.warnings.map(w => `<div class="warn">⚠ ${esc(w)}</div>`).join("")}
      <div class="grid g-side"><div class="card">
        <div class="teamhead"><div class="row"><span class="sw" style="background:${this.teamColor(0)}"></span><input id="n0" value="${esc(this.teamName(0))}" style="width:180px"></div>
          <div class="row"><input id="n1" value="${esc(this.teamName(1))}" style="width:180px;text-align:right"><span class="sw" style="background:${this.teamColor(1)}"></span></div></div>
        <div class="row tiny muted" style="justify-content:space-between;margin-bottom:6px"><label class="row" style="margin:0"><input type="radio" name="mine" value="0" style="width:auto" ${r.my_team === 0 ? "checked" : ""}> Mi equipo</label>
          <button class="small" id="savet">Guardar nombres</button>
          <label class="row" style="margin:0">Mi equipo <input type="radio" name="mine" value="1" style="width:auto" ${r.my_team === 1 ? "checked" : ""}></label></div>
        ${rows.map(([l, a, b]) => { const A = num(a), B = num(b), t = A + B || 1; return `<div class="stat"><div class="l">${a ?? "–"}</div><div class="mid">${l}<div class="split"><i style="flex:${A / t};background:${this.teamColor(0)}"></i><i style="flex:${B / t};background:${this.teamColor(1)}"></i></div></div><div class="r">${b ?? "–"}</div></div>`; }).join("")}
      </div><div>
        <div class="card"><h3>Posesión por minuto</h3>${possessionChart(r.possession_per_minute, this.teamColor(0), this.teamColor(1))}</div>
        <div class="card"><h3>Tiempo en cada fase</h3>${[0, 1].map(k => phaseBars(r.phases[k], this.teamName(k), this.teamColor(k))).join("")}</div>
        <div class="card"><h3>Fiabilidad del análisis</h3>
          <div class="tiny">Balón localizado: <b>${Math.round(100 * (r.quality.ball_known_rate || 0))} %</b> · Posesión asignada: <b>${Math.round(100 * (r.quality.possession_known_rate || 0))} %</b><br>
          Jugadores por fotograma: <b>${r.quality.avg_players_tracked}</b> · Calibración: <b>${esc(r.quality.calibration_quality)}</b></div>
          <p class="tiny muted">Pases, pérdidas y regates se detectan automáticamente; las faltas se infieren de los tiros libres y los goles de los saques de centro. Corrige lo que haga falta en «Eventos»: todo se recalcula.</p></div>
      </div></div>`;
    $("#savet").onclick = async () => {
      const mine = el.querySelector("input[name=mine]:checked");
      await this.api(`/api/matches/${this.match.id}/teams`, { method: "PUT", json: { names: [$("#n0").value, $("#n1").value], my_team: mine ? +mine.value : null } });
      this.toast("Guardado"); this.openMatch(this.match.id, "resumen");
    };
  },

  /* ---------------- fases y clips ---------------- */
  tabFases(el) {
    const r = this.result;
    const f = this._ff || (this._ff = { team: r.my_team ?? 0, phase: "", outcome: "" });
    el.innerHTML = `<div class="grid g-side"><div>${this.videoHTML()}<div class="card" id="fsum" style="margin-top:16px"></div></div>
      <div class="card"><div class="grid g3">
        <select id="ft">${[0, 1].map(k => `<option value="${k}">${esc(this.teamName(k))}</option>`).join("")}</select>
        <select id="fp"><option value="">Todas las fases</option><optgroup label="Ofensivas">${OFF.map(p => `<option value="${p}">${PHASE[p]}</option>`).join("")}</optgroup>
          <optgroup label="Defensivas">${DEF.map(p => `<option value="${p}">${PHASE[p]}</option>`).join("")}</optgroup></select>
        <select id="fo"><option value="">Cualquier final</option>${Object.entries(OUTCOME).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></div>
        <div class="row" style="margin:10px 0;justify-content:space-between"><span id="fcount" class="tiny muted"></span><button class="small" id="freel">⬇ Compilación</button></div>
        <div class="segs" id="flist"></div></div></div>`;
    $("#ft").value = f.team; $("#fp").value = f.phase; $("#fo").value = f.outcome;
    const draw = () => {
      f.team = +$("#ft").value; f.phase = $("#fp").value; f.outcome = $("#fo").value;
      const segs = r.segments.filter(s => s.team === f.team && (!f.phase || s.phase === f.phase) && (!f.outcome || s.outcome === f.outcome));
      $("#fcount").textContent = `${segs.length} jugadas`;
      $("#flist").innerHTML = segs.map(s => `<div class="seg" data-id="${s.id}"><span class="c" style="background:${OFF.includes(s.phase) ? "var(--accent)" : "#7aa7ff"}"></span>
        <div><div>${PHASE[s.phase]} <span class="badge ${GOOD.has(s.outcome) ? "ok" : BAD.has(s.outcome) ? "err" : ""}">${OUTCOME[s.outcome] || s.outcome}</span></div>
        <div class="t">${mmss(s.start)} · ${(s.end - s.start).toFixed(0)} s</div></div>
        <div class="row"><button class="small" data-dl="${s.id}">⬇</button></div></div>`).join("") || '<p class="muted">Sin jugadas con estos filtros.</p>';
      $("#flist").querySelectorAll(".seg").forEach(n => n.onclick = e => {
        const c = this.clipOf(n.dataset.id);
        if (e.target.dataset.dl) return this.download(c.start, c.end, c.label);
        $("#flist").querySelectorAll(".seg").forEach(x => x.classList.remove("on")); n.classList.add("on");
        this.play(c.start, c.end);
      });
      $("#freel").onclick = () => this.reel(segs.map(s => this.clipOf(s.id)), `${this.teamName(f.team)} ${f.phase ? PHASE[f.phase] : "jugadas"}`);
      const ps = r.phases[f.team] || {};
      $("#fsum").innerHTML = `<h3>${esc(this.teamName(f.team))}: cómo acaban sus fases</h3><table><tr><th>Fase</th><th>Tiempo</th><th>Jugadas</th><th>Finales</th><th>Altura bloque</th><th>Anchura</th></tr>
        ${[...OFF, ...DEF].filter(p => ps[p]).map(p => { const d = ps[p]; return `<tr><td>${PHASE[p]}</td><td>${mmss(d.seconds)}</td><td>${d.segments}</td>
          <td class="tiny">${Object.entries(d.outcomes).map(([k, v]) => `${OUTCOME[k] || k}: ${v}`).join(" · ")}</td><td>${d.block_height ?? "–"} m</td><td>${d.width ?? "–"} m</td></tr>`; }).join("")}</table>`;
    };
    ["#ft", "#fp", "#fo"].forEach(s => $(s).onchange = draw);
    draw();
  },

  /* ---------------- mapas ---------------- */
  tabMapas(el) {
    const r = this.result, L = r.meta.pitch.length, W = r.meta.pitch.width;
    const f = this._fm || (this._fm = { team: r.my_team ?? 0, type: "loss", mode: "puntos" });
    el.innerHTML = `<div class="card"><div class="row">
        <select id="mt" style="width:auto">${[0, 1].map(k => `<option value="${k}">${esc(this.teamName(k))}</option>`).join("")}</select>
        <div class="chips" id="mty">${[["loss", "Pérdidas"], ["recovery", "Recuperaciones"], ["shot", "Tiros"], ["pass", "Pases"], ["heat", "Mapa de calor"], ["ballheat", "Dónde tiene el balón"]]
          .map(([k, l]) => `<button class="small ${f.type === k ? "on" : ""}" data-k="${k}">${l}</button>`).join("")}</div>
        <div class="chips" id="mmo">${["puntos", "zonas"].map(k => `<button class="small ${f.mode === k ? "on" : ""}" data-k="${k}">${k === "puntos" ? "Puntos" : "Zonas"}</button>`).join("")}</div></div>
        <p class="tiny muted">El equipo seleccionado ataca siempre hacia la derecha →. Haz clic en un punto para ver la jugada.</p>
        <div class="grid g-side"><div id="mpitch"></div><div>${this.videoHTML()}<div id="mtop" style="margin-top:12px"></div></div></div></div>`;
    $("#mt").value = f.team;
    const draw = () => {
      const k = f.team, out = [];
      if (f.type === "heat" || f.type === "ballheat") {
        const h = r.heatmaps[k][f.type === "heat" ? "players" : "ball"], R = h.length, C = h[0].length;
        h.forEach((row, i) => row.forEach((v, j) => { if (v > 0.02) out.push(`<rect x="${j * L / C}" y="${i * W / R}" width="${L / C + .05}" height="${W / R + .05}" fill="rgb(255,${Math.round(220 - 200 * v)},40)" opacity="${0.15 + 0.7 * v}"/>`); }));
        $("#mtop").innerHTML = "";
      } else if (f.mode === "zonas") {
        const g = r.zones[k][f.type], rows = g.length, cols = g[0].length, mx = Math.max(1, ...g.flat());
        const ys = laneEdges(W, rows);
        g.forEach((row, i) => row.forEach((v, j) => {
          const x = j * L / cols, y = ys[i], w = L / cols, hh = ys[i + 1] - ys[i];
          out.push(`<rect x="${x}" y="${y}" width="${w}" height="${hh}" fill="${f.type === "recovery" ? "#4fd18b" : "#ff5d5d"}" opacity="${0.08 + 0.6 * v / mx}" stroke="#ffffff22" stroke-width=".2"/>
            ${v ? `<text x="${x + w / 2}" y="${y + hh / 2 + 1.3}" font-size="3.6" text-anchor="middle" fill="#fff" font-weight="700">${v}</text>` : ""}`);
        }));
        const flat = g.flatMap((row, i) => row.map((v, j) => [v, r.zones.names[i][j]])).sort((a, b) => b[0] - a[0]).slice(0, 5);
        $("#mtop").innerHTML = `<h3>Zonas con más ${{ loss: "pérdidas", recovery: "recuperaciones", shot: "tiros", pass: "pases" }[f.type]}</h3>` + flat.filter(x => x[0]).map(([v, n]) => `<div class="stat" style="grid-template-columns:1fr 40px"><span>${n}</span><b>${v}</b></div>`).join("");
      } else {
        const ev = r.events.filter(e => e.team === k && e.type === f.type);
        const col = { loss: "#ff5d5d", recovery: "#4fd18b", shot: "#ffd23f", pass: "#c6f24e" }[f.type];
        for (const e of ev) {
          if (e.end_nx !== undefined && f.type === "pass") out.push(`<line x1="${e.nx}" y1="${e.ny}" x2="${e.end_nx}" y2="${e.end_ny}" stroke="${e.outcome === "fallado" ? "#ff5d5d" : col}" stroke-width=".35" opacity=".7" marker-end="url(#ar)"/>`);
          const r_ = f.type === "shot" ? 0.7 + 3 * (e.xg || 0.05) : 1.1;
          out.push(`<circle cx="${e.nx}" cy="${e.ny}" r="${r_}" fill="${f.type === "shot" && !e.on_target ? "none" : col}" stroke="${col}" stroke-width=".4" style="cursor:pointer" data-id="${e.id}"><title>${EV[e.type]} ${mmss(e.t)}${e.subtype ? " · " + e.subtype : ""}</title></circle>`);
        }
        $("#mtop").innerHTML = `<p class="tiny muted">${ev.length} eventos</p>`;
      }
      $("#mpitch").innerHTML = pitchSVG(L, W, out.join(""), true);
      $("#mpitch").querySelectorAll("[data-id]").forEach(n => n.onclick = () => { const c = this.clipOf(n.dataset.id); this.play(c.start, c.end); });
    };
    $("#mt").onchange = e => { f.team = +e.target.value; draw(); };
    el.querySelectorAll("#mty button").forEach(b => b.onclick = () => { f.type = b.dataset.k; el.querySelectorAll("#mty button").forEach(x => x.classList.toggle("on", x === b)); draw(); });
    el.querySelectorAll("#mmo button").forEach(b => b.onclick = () => { f.mode = b.dataset.k; el.querySelectorAll("#mmo button").forEach(x => x.classList.toggle("on", x === b)); draw(); });
    draw();
  },

  /* ---------------- debilidades ---------------- */
  tabInforme(el) {
    const r = this.result, rep = r.report;
    if (!rep) { el.innerHTML = '<p class="muted">Vuelve a abrir el partido para generar el informe.</p>'; return; }
    const order = r.my_team === 1 ? [1, 0] : [0, 1];
    const SEC = [["ataque", "⚽ Con balón"], ["defensa", "🛡 Sin balón"], ["transiciones", "⚡ Transiciones"], ["abp", "🚩 Balón parado"]];
    const items = [];
    const bullet = (b, cls) => { const i = items.push(b) - 1;
      return `<li class="${cls}">${esc(b.text)}${b.clips.length ? ` <button class="small" data-rp="${i}">▶ ${b.clips.length}</button>` : ""}</li>`; };
    el.innerHTML = `${rep.caveats.map(c => `<div class="warn">⚠ ${esc(c)}</div>`).join("")}
      <div class="grid g-side"><div>
      <div class="card"><h3>Comparativa</h3><table><tr><th></th>${order.map(k => `<th><span class="sw" style="background:${this.teamColor(k)}"></span>${esc(this.teamName(k))}</th>`).join("")}</tr>
        ${rep.teams[0].kpis.map((row, i) => `<tr><td class="muted">${esc(row[0])}</td>${order.map(k => `<td><b>${esc(String(rep.teams[k].kpis[i][1]))}</b></td>`).join("")}</tr>`).join("")}</table></div>
      ${order.map(k => { const t = rep.teams[k];
        return `<div class="card rep"><h2><span class="sw" style="background:${this.teamColor(k)}"></span>${esc(this.teamName(k))}${r.my_team === k ? " (mi equipo)" : r.my_team != null ? " (rival)" : ""}
          <span class="badge ok">${t.n_good} bien</span> <span class="badge err">${t.n_bad} a mejorar</span></h2>
          ${SEC.map(([key, label]) => { const s = t.sections[key];
            if (!s.facts.length && !s.good.length && !s.bad.length) return "";
            return `<h3>${label}</h3>${s.facts.map(f => `<p class="tiny muted" style="margin:3px 0">${esc(f)}</p>`).join("")}
              <ul>${s.good.map(b => bullet(b, "g")).join("")}${s.bad.map(b => bullet(b, "b")).join("")}</ul>`; }).join("")}</div>`; }).join("")}
      </div><div style="position:sticky;top:70px;align-self:start">${this.videoHTML()}
        <p class="tiny muted">Cada conclusión sale de los datos del partido con umbrales fijos y lleva sus jugadas (▶). Revísalas antes de llevarlas al vestuario.</p>
        <button class="small" onclick="window.print()">🖨 Imprimir / PDF</button></div></div>`;
    el.querySelectorAll("[data-rp]").forEach(b => b.onclick = async () => {
      const clips = items[+b.dataset.rp].clips.map(id => this.clipOf(id)).filter(Boolean);
      for (const c of clips) { this.play(c.start, c.end); await new Promise(res => setTimeout(res, (c.end - c.start) * 1000 + 400)); if (this.tab !== "informe") break; }
    });
  },
  tabDebilidades(el) {
    const r = this.result;
    const order = r.my_team === 1 ? [1, 0] : [0, 1];
    el.innerHTML = `<div class="grid g-side"><div>${order.map(k => {
        const ins = r.insights.filter(i => i.team === k);
        return `<h2><span class="sw" style="background:${this.teamColor(k)}"></span>${esc(this.teamName(k))}${r.my_team === k ? " (mi equipo)" : r.my_team != null ? " (rival)" : ""}</h2>` +
          (ins.length ? ins.map((i, n) => `<div class="card ins ${i.kind} ${i.severity}"><div class="row" style="justify-content:space-between">
            <b>${esc(i.title)}</b><span class="badge ${i.kind === "fortaleza" ? "ok" : i.severity === "alta" ? "err" : "warn"}">${i.kind} · ${i.severity}</span></div>
            <p>${esc(i.detail)}</p>${i.clips.length ? `<div class="row"><button class="small" data-play="${k}-${n}">▶ Ver jugadas (${i.clips.length})</button><button class="small" data-reel="${k}-${n}">⬇ Compilación</button></div>` : ""}</div>`).join("")
            : '<p class="muted">Sin patrones claros con los datos de este partido.</p>');
      }).join("")}</div><div style="position:sticky;top:70px;align-self:start">${this.videoHTML()}<p class="tiny muted">Las conclusiones salen de reglas con umbrales: revisa siempre las jugadas antes de llevarlas al vestuario.</p></div></div>`;
    const get = key => { const [k, n] = key.split("-").map(Number); return r.insights.filter(i => i.team === k)[n]; };
    el.querySelectorAll("[data-play]").forEach(b => b.onclick = async () => {
      const clips = get(b.dataset.play).clips.map(id => this.clipOf(id)).filter(Boolean);
      for (const c of clips) { this.play(c.start, c.end); await new Promise(res => setTimeout(res, (c.end - c.start) * 1000 + 400)); if (this.tab !== "debilidades") break; }
    });
    el.querySelectorAll("[data-reel]").forEach(b => b.onclick = () => { const i = get(b.dataset.reel); this.reel(i.clips.map(id => this.clipOf(id)).filter(Boolean), i.title); });
  },

  /* ---------------- eventos (corrección manual) ---------------- */
  tabEventos(el) {
    const r = this.result;
    const f = this._fe || (this._fe = { team: "", type: "" });
    el.innerHTML = `<div class="grid g-side"><div class="card"><div class="row" style="margin-bottom:10px">
        <select id="et" style="width:auto"><option value="">Ambos equipos</option>${[0, 1].map(k => `<option value="${k}">${esc(this.teamName(k))}</option>`).join("")}</select>
        <select id="ety" style="width:auto"><option value="">Todos los tipos</option>${Object.entries(EV).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select>
        <span class="grow"></span><button class="small" id="ereset">Restaurar automáticos</button></div>
        <div style="max-height:620px;overflow:auto"><table id="etab"></table></div></div>
      <div><div style="position:sticky;top:70px">${this.videoHTML()}
        <div class="card" style="margin-top:12px"><h3>Añadir evento</h3>
          <div class="grid g3"><select id="nty">${Object.entries(EV).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select>
            <select id="nte">${[0, 1].map(k => `<option value="${k}">${esc(this.teamName(k))}</option>`).join("")}</select>
            <input id="ntt" placeholder="mm:ss" title="Vacío = momento actual del vídeo"></div>
          <input id="nno" placeholder="Nota (opcional)" style="margin-top:8px">
          <button class="primary" id="nadd" style="margin-top:10px">Añadir</button>
          <p class="tiny muted">Úsalo para goles, tarjetas, faltas que no se infieren o para corregir errores. Las estadísticas y debilidades se recalculan al momento.</p></div></div></div></div>`;
    $("#et").value = f.team; $("#ety").value = f.type;
    const draw = () => {
      f.team = $("#et").value; f.type = $("#ety").value;
      const ev = r.events.filter(e => (f.team === "" || e.team === +f.team) && (!f.type || e.type === f.type));
      $("#etab").innerHTML = `<tr><th>Min</th><th>Tipo</th><th>Equipo</th><th>Detalle</th><th></th></tr>` + ev.slice(0, 800).map(e => `<tr data-id="${e.id}">
        <td><a href="#" data-seek="${e.t}">${mmss(e.t)}</a></td>
        <td><select data-f="type">${Object.entries(EV).map(([k, v]) => `<option value="${k}" ${k === e.type ? "selected" : ""}>${v}</option>`).join("")}</select></td>
        <td><select data-f="team">${[0, 1].map(k => `<option value="${k}" ${k === e.team ? "selected" : ""}>${esc(this.teamName(k))}</option>`).join("")}</select></td>
        <td class="tiny">${esc([SP[e.subtype] || e.subtype, e.outcome, e.on_target ? "a puerta" : "", e.xg ? "xG " + e.xg : "", e.possible_goal ? "¿gol?" : "", e.auto === false ? "manual" : "", e.note].filter(Boolean).join(" · "))}</td>
        <td><button class="small danger" data-del="1">✕</button></td></tr>`).join("") + (ev.length > 800 ? `<tr><td colspan="5" class="muted">Mostrando 800 de ${ev.length}: filtra para ver más.</td></tr>` : "");
      $("#etab").querySelectorAll("[data-seek]").forEach(a => a.onclick = e => { e.preventDefault(); this.play(Math.max(0, +a.dataset.seek - 4)); });
      $("#etab").querySelectorAll("tr[data-id]").forEach(tr => {
        const id = tr.dataset.id, ev0 = r.events.find(x => x.id === id);
        tr.querySelectorAll("select").forEach(s => s.onchange = async () => {
          const body = { type: ev0.type, team: ev0.team, t: ev0.t, [s.dataset.f]: s.dataset.f === "team" ? +s.value : s.value };
          await this.api(`/api/matches/${this.match.id}/events/${id}`, { method: "PUT", json: body }); this.refresh();
        });
        tr.querySelector("[data-del]").onclick = async () => { await this.api(`/api/matches/${this.match.id}/events/${id}`, { method: "DELETE" }); this.refresh(); };
      });
    };
    $("#et").onchange = draw; $("#ety").onchange = draw;
    $("#ereset").onclick = async () => { if (!confirm("¿Descartar todas las correcciones manuales?")) return; await this.api(`/api/matches/${this.match.id}/events/reset`, { method: "POST" }); this.refresh(); };
    $("#nadd").onclick = async () => {
      let t = $("#ntt").value.trim();
      t = t ? t.split(":").reduce((a, b) => a * 60 + +b, 0) : ($("#vid") ? $("#vid").currentTime : 0);
      await this.api(`/api/matches/${this.match.id}/events`, { method: "POST", json: { type: $("#nty").value, team: +$("#nte").value, t, note: $("#nno").value || null } });
      this.toast("Evento añadido"); this.refresh();
    };
    draw();
  },
  async refresh() { const t = $("#vid") ? $("#vid").currentTime : null; this.result = await this.api(`/api/matches/${this.match.id}/result`); this.renderMatch(); if (t && $("#vid")) $("#vid").currentTime = t; },

  /* ---------------- vista 2D ---------------- */
  tab2D(el) {
    const r = this.result, L = r.meta.pitch.length, W = r.meta.pitch.width;
    el.innerHTML = `<div class="grid ${r.has_video ? "g2" : ""}"><div>${r.has_video ? this.videoHTML() : ""}</div>
      <div class="card" style="${r.has_video ? "" : "max-width:900px"}"><div class="row"><button id="p2" class="small">▶</button><input type="range" id="s2" min="0" max="${Math.ceil(r.meta.duration || 0)}" step="0.1" class="grow" style="width:auto"><span id="l2" class="tiny"></span></div>
      <div id="d2" style="margin-top:10px"></div>
      <div class="legend"><span><span class="sw" style="background:${this.teamColor(0)}"></span>${esc(this.teamName(0))}</span><span><span class="sw" style="background:${this.teamColor(1)}"></span>${esc(this.teamName(1))}</span><span><span class="sw" style="background:#fff;border-radius:50%"></span>Balón</span></div>
      <p class="tiny muted">Vista de cámara (sin normalizar). Sirve para comprobar que el tracking y la calibración son correctos.</p></div></div>`;
    let frames = [], win = [-1, -1], playing = false, t = this._t2d || 0;
    const v = $("#vid");
    const load = async tt => { if (tt >= win[0] && tt <= win[1] - 2) return; win = [Math.max(0, tt - 5), tt + 55]; frames = await this.api(`/api/matches/${this.match.id}/tracking?t0=${win[0]}&t1=${win[1]}`); };
    const draw = async tt => {
      await load(tt);
      let best = null, bd = 1e9; for (const f of frames) { const d = Math.abs(f.t - tt); if (d < bd) { bd = d; best = f; } }
      const items = [];
      const seg = r.segments.filter(s => s.start <= tt && s.end >= tt).map(s => `${esc(this.teamName(s.team))}: ${PHASE[s.phase]}`).join(" · ");
      if (best && bd < 1) {
        for (const [id, team, x, y] of best.p) items.push(`<circle cx="${x}" cy="${y}" r="1.3" fill="${team >= 0 ? this.teamColor(team) : "#999"}" stroke="#000" stroke-width=".25"><title>${id}</title></circle>`);
        if (best.b) items.push(`<circle cx="${best.b[0]}" cy="${best.b[1]}" r=".8" fill="#fff" stroke="#000" stroke-width=".2"/>`);
      }
      $("#d2").innerHTML = pitchSVG(L, W, items.join(""));
      $("#l2").textContent = `${mmss(tt)} ${seg ? "· " + seg : ""}`;
      $("#s2").value = tt;
    };
    if (v) { v.addEventListener("timeupdate", () => draw(v.currentTime)); if (this._t2d) v.currentTime = this._t2d; }
    $("#s2").oninput = e => { t = +e.target.value; if (v) v.currentTime = t; draw(t); };
    $("#p2").onclick = () => {
      if (v) { v.paused ? v.play() : v.pause(); return; }
      playing = !playing; $("#p2").textContent = playing ? "❚❚" : "▶";
      const step = async () => { if (!playing || this.tab !== "vista2d") return; t += 0.2; await draw(t); setTimeout(step, 200); };
      step();
    };
    this._t2d = 0; draw(t);
  },
};

/* ---------------- dibujo ---------------- */
function laneEdges(W, rows) {
  if (rows === 5) { const c = W / 2; return [0, c - 20.16, c - 9.16, c + 9.16, c + 20.16, W]; }
  return Array.from({ length: rows + 1 }, (_, i) => i * W / rows);
}
function pitchSVG(L, W, inner = "", arrow = false) {
  const c = W / 2, s = "stroke:#dfeee3;stroke-width:.3;fill:none;opacity:.8";
  const box = x0 => { const sg = x0 === 0 ? 1 : -1;
    return `<rect x="${Math.min(x0, x0 + sg * 16.5)}" y="${c - 20.16}" width="16.5" height="40.32" style="${s}"/>
      <rect x="${Math.min(x0, x0 + sg * 5.5)}" y="${c - 9.16}" width="5.5" height="18.32" style="${s}"/>
      <circle cx="${x0 + sg * 11}" cy="${c}" r=".3" fill="#dfeee3"/>
      <path d="M ${x0 + sg * 16.5} ${c - 7.31} A 9.15 9.15 0 0 ${sg > 0 ? 1 : 0} ${x0 + sg * 16.5} ${c + 7.31}" style="${s}"/>
      <rect x="${x0 === 0 ? -1.5 : L}" y="${c - 3.66}" width="1.5" height="7.32" style="${s}"/>`; };
  const stripes = Array.from({ length: 10 }, (_, i) => i % 2 ? `<rect x="${i * L / 10}" y="0" width="${L / 10}" height="${W}" fill="#ffffff" opacity=".025"/>` : "").join("");
  return `<svg class="pitch" viewBox="-3 -3 ${L + 6} ${W + 6}" xmlns="http://www.w3.org/2000/svg">
    <defs><marker id="ar" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0 L6,3 L0,6z" fill="#c6f24e"/></marker></defs>
    ${stripes}<rect x="0" y="0" width="${L}" height="${W}" style="${s}"/><line x1="${L / 2}" y1="0" x2="${L / 2}" y2="${W}" style="${s}"/>
    <circle cx="${L / 2}" cy="${c}" r="9.15" style="${s}"/><circle cx="${L / 2}" cy="${c}" r=".3" fill="#dfeee3"/>${box(0)}${box(L)}
    ${arrow ? `<text x="${L - 2}" y="${W + 2.4}" font-size="2.4" fill="#dfeee3" text-anchor="end" opacity=".7">ataque →</text>` : ""}
    ${inner}</svg>`;
}
function possessionChart(series, ca, cb) {
  const pts = series.filter(p => p[1] !== null);
  if (pts.length < 2) return '<p class="muted">Sin datos suficientes.</p>';
  const W = 400, H = 120, x0 = pts[0][0], x1 = pts[pts.length - 1][0] || 1;
  const X = m => (m - x0) / Math.max(1, x1 - x0) * W, Y = v => H - v / 100 * H;
  const line = pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  return `<svg viewBox="0 -4 ${W} ${H + 22}" style="width:100%"><rect x="0" y="0" width="${W}" height="${H / 2}" fill="${ca}" opacity=".08"/><rect x="0" y="${H / 2}" width="${W}" height="${H / 2}" fill="${cb}" opacity=".08"/>
    <line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="#93a39a" stroke-dasharray="3 3" stroke-width=".7"/>
    <path d="${line}" fill="none" stroke="#e8efe9" stroke-width="1.6"/>
    <text x="0" y="${H + 14}" font-size="10" fill="#93a39a">min ${x0}</text><text x="${W}" y="${H + 14}" font-size="10" fill="#93a39a" text-anchor="end">min ${x1}</text>
    <text x="4" y="10" font-size="10" fill="#93a39a">100 %</text></svg><div class="tiny muted">Línea arriba = domina el primer equipo.</div>`;
}
function phaseBars(ph, name, color) {
  const all = [...OFF, ...DEF].filter(p => ph && ph[p]);
  const tot = all.reduce((a, p) => a + ph[p].seconds, 0) || 1;
  return `<div style="margin-bottom:12px"><div class="tiny"><span class="sw" style="background:${color}"></span>${esc(name)}</div>
    ${all.map(p => `<div class="row tiny" style="margin:3px 0"><span style="width:150px">${PHASE[p]}</span><div class="bar grow"><i style="width:${100 * ph[p].seconds / tot}%;background:${OFF.includes(p) ? "var(--accent)" : "#7aa7ff"}"></i></div><span style="width:44px;text-align:right">${mmss(ph[p].seconds)}</span></div>`).join("")}</div>`;
}

window.App = App;
App.init();

/* ---------- geometría del mapeo (homografías 3×3) ---------- */
function mul3(a, b) { const r = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) r[i][j] += a[i][k] * b[k][j]; return r; }
function inv3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}
function apply(M, [x, y]) { const w = M[2][0] * x + M[2][1] * y + M[2][2]; return [(M[0][0] * x + M[0][1] * y + M[0][2]) / w, (M[1][0] * x + M[1][1] * y + M[1][2]) / w]; }
/* campo→imagen; null si el punto queda detrás de la cámara */
function projPt(G, [x, y]) {
  const w = G[2][0] * x + G[2][1] * y + G[2][2];
  const sgn = Math.sign(G[2][0] * 52 + G[2][1] * 34 + G[2][2]) || 1;
  if (w * sgn <= 1e-9) return null;
  return [(G[0][0] * x + G[0][1] * y + G[0][2]) / w, (G[1][0] * x + G[1][1] * y + G[1][2]) / w];
}
function projPolyline(G, pts) {
  const out = []; let seg = [];
  for (const p of pts) { const q = projPt(G, p); if (q && Math.abs(q[0]) < 1e5 && Math.abs(q[1]) < 1e5) seg.push(q); else { if (seg.length > 1) out.push(seg); seg = []; } }
  if (seg.length > 1) out.push(seg);
  return out;
}
/* homografía campo→imagen por mínimos cuadrados ponderados (DLT normalizado) */
function dltWeighted(corr, Wd, Hd) {
  const sp = 1 / 50, si = 2 / Math.max(Wd, Hd);
  const A = Array.from({ length: 8 }, () => new Array(9).fill(0));
  const add = (row, rhs, w) => { for (let i = 0; i < 8; i++) { if (!row[i]) continue; for (let j = 0; j < 8; j++) A[i][j] += w * row[i] * row[j]; A[i][8] += w * row[i] * rhs; } };
  for (const [[X0, Y0], [u0, v0], w] of corr) {
    const X = X0 * sp, Y = Y0 * sp, u = (u0 - Wd / 2) * si, v = (v0 - Hd / 2) * si;
    add([X, Y, 1, 0, 0, 0, -u * X, -u * Y], u, w);
    add([0, 0, 0, X, Y, 1, -v * X, -v * Y], v, w);
  }
  for (let i = 0; i < 8; i++) A[i][i] += 1e-9;
  for (let i = 0; i < 8; i++) {  // Gauss con pivote parcial
    let p = i; for (let r = i + 1; r < 8; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    [A[i], A[p]] = [A[p], A[i]]; if (Math.abs(A[i][i]) < 1e-14) return null;
    for (let r = 0; r < 8; r++) if (r !== i) { const f = A[r][i] / A[i][i]; for (let j = i; j < 9; j++) A[r][j] -= f * A[i][j]; }
  }
  const h = A.map((r, i) => r[8] / r[i]);
  const Gn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  const Ti = [[1 / si, 0, Wd / 2], [0, 1 / si, Hd / 2], [0, 0, 1]], Tp = [[sp, 0, 0], [0, sp, 0], [0, 0, 1]];
  const G = mul3(Ti, mul3(Gn, Tp));
  return G.flat().every(Number.isFinite) ? G : null;
}
/* líneas del campo (metros) con su nombre para el plano y el mapeo */
function pitchLines(L, W) {
  const cy = W / 2, pa = 20.16, ga = 9.16, R = 9.15, ps = 11, ad = Math.acos(5.5 / R);
  const seg = (name, a, b) => ({ name, pts: [a, b] });
  const arc = (name, cx, c0, a0, a1, n = 40) => ({ name, pts: Array.from({ length: n + 1 }, (_, i) => { const a = a0 + (a1 - a0) * i / n; return [cx + R * Math.cos(a), c0 + R * Math.sin(a)]; }) });
  const ls = [
    seg("touch_top", [0, 0], [L, 0]), seg("touch_bottom", [0, W], [L, W]), seg("halfway", [L / 2, 0], [L / 2, W]),
    seg("goal_left", [0, 0], [0, W]), seg("goal_right", [L, 0], [L, W]),
    seg("box_left_front", [16.5, cy - pa], [16.5, cy + pa]), seg("box_right_front", [L - 16.5, cy - pa], [L - 16.5, cy + pa]),
    seg("box_left_top", [0, cy - pa], [16.5, cy - pa]), seg("box_left_bottom", [0, cy + pa], [16.5, cy + pa]),
    seg("box_right_top", [L - 16.5, cy - pa], [L, cy - pa]), seg("box_right_bottom", [L - 16.5, cy + pa], [L, cy + pa]),
    seg("six_left_front", [5.5, cy - ga], [5.5, cy + ga]), seg("six_right_front", [L - 5.5, cy - ga], [L - 5.5, cy + ga]),
    seg(null, [0, cy - ga], [5.5, cy - ga]), seg(null, [0, cy + ga], [5.5, cy + ga]),
    seg(null, [L - 5.5, cy - ga], [L, cy - ga]), seg(null, [L - 5.5, cy + ga], [L, cy + ga]),
    arc("circle", L / 2, cy, 0, 2 * Math.PI, 72),
    arc("arc_left", ps, cy, -ad, ad, 24), arc("arc_right", L - ps, cy, Math.PI - ad, Math.PI + ad, 24),
  ];
  for (const l of ls) {  // densificar para recortar bien lo que queda detrás de la cámara
    const d = [];
    for (let i = 0; i < l.pts.length - 1; i++) { const [a, b] = [l.pts[i], l.pts[i + 1]]; const n = l.pts.length > 2 ? 1 : 30; for (let j = 0; j < n; j++) d.push([a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n]); }
    d.push(l.pts[l.pts.length - 1]); l.dense = d;
  }
  return ls;
}
