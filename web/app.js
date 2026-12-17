/* PaXini tactile dashboard — single-screen instrument UI, Canvas 2D only. */
(function () {
  'use strict';

  const Z_UNITS = 10;                       // server sends 0.1 N integers
  const MODULE_COLORS = ['#4cc7ff', '#ffb84d', '#7ee08f', '#ff7ab0'];
  const WINDOWS = [3, 5, 10, 20, 30];

  const S = {
    meta: null,
    modules: [],
    scaleN: 6, autoScale: true,
    threshold: 0.3, muThresh: 0.6,
    showDots: true, showArrows: true, hold: true, smooth: false,
    colorMode: 'fz', chartMetric: 'fz', seriesSec: 10,
    hist: [],
    last: null, frozen: false, frozenAt: null, dirty: true,
    dtS: 0.011, lastSampleT: 0,
    clientFps: 0, clientCount: 0, clientT0: performance.now(),
    fpsSpark: [], lastMsgAt: 0,
    recActive: false, recFrames: 0, lastRec: null,
    replaying: false, layoutDirty: true,
    hover: null, padTip: null,
    showTrail: true, soundOn: false, audio: null,
    fScale: 2, mScale: 20,
  };

  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ ramps
  const RAMP = [
    [0.0, [8, 14, 26]], [0.14, [16, 40, 107]], [0.34, [27, 110, 243]],
    [0.52, [34, 193, 224]], [0.68, [126, 224, 143]], [0.82, [247, 216, 74]],
    [0.92, [255, 138, 61]], [1.0, [255, 59, 48]],
  ];
  const DIV_STOPS = [
    [-1.0, [40, 92, 235]], [-0.5, [24, 52, 122]], [0.0, [9, 13, 21]],
    [0.5, [150, 92, 34]], [1.0, [255, 92, 52]],
  ];
  const LUT = new Uint8Array(256 * 3);
  const DIV_LUT = new Uint8Array(256 * 3);
  (function buildLuts() {
    const fill = (lut, stops, map) => {
      for (let i = 0; i < 256; i++) {
        const t = map(i / 255);
        let k = 0;
        while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
        const [t0, c0] = stops[k], [t1, c1] = stops[k + 1];
        const f = Math.min(1, Math.max(0, (t - t0) / (t1 - t0 || 1)));
        lut[i * 3] = Math.round(c0[0] + (c1[0] - c0[0]) * f);
        lut[i * 3 + 1] = Math.round(c0[1] + (c1[1] - c0[1]) * f);
        lut[i * 3 + 2] = Math.round(c0[2] + (c1[2] - c0[2]) * f);
      }
    };
    fill(LUT, RAMP, (u) => u);
    fill(DIV_LUT, DIV_STOPS, (u) => u * 2 - 1);
  })();

  // ------------------------------------------------------------ pad geometry
  function hull2d(pts) {
    const p = pts.map((q) => [q[0], q[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lower = [];
    for (const q of p) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
      lower.push(q);
    }
    const upper = [];
    for (let i = p.length - 1; i >= 0; i--) {
      const q = p[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
      upper.push(q);
    }
    lower.pop(); upper.pop();
    return lower.concat(upper);
  }

  function signedDistToHull(hull, x, y) {
    let inside = true, best = Infinity;
    const n = hull.length;
    for (let i = 0; i < n; i++) {
      const x1 = hull[i][0], y1 = hull[i][1];
      const x2 = hull[(i + 1) % n][0], y2 = hull[(i + 1) % n][1];
      const ex = x2 - x1, ey = y2 - y1;
      const len2 = ex * ex + ey * ey || 1e-9;
      if (ex * (y - y1) - ey * (x - x1) < 0) inside = false;
      let t = ((x - x1) * ex + (y - y1) * ey) / len2;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const d = Math.hypot(x - (x1 + t * ex), y - (y1 + t * ey));
      if (d < best) best = d;
    }
    return inside ? best : -best;
  }

  function normalize3(x, y, z) {
    const n = Math.hypot(x, y, z) || 1;
    return [x / n, y / n, z / n];
  }

  /** Build the dome rendering model of one fingertip module. */
  function buildPadModel(xyz) {
    const N = xyz.length;
    let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity;
    let minz = Infinity, maxz = -Infinity;
    for (const p of xyz) {
      if (p[0] < minx) minx = p[0];
      if (p[0] > maxx) maxx = p[0];
      if (p[1] < miny) miny = p[1];
      if (p[1] > maxy) maxy = p[1];
      if (p[2] < minz) minz = p[2];
      if (p[2] > maxz) maxz = p[2];
    }
    const hull = hull2d(xyz);

    const nn = [];
    for (let i = 0; i < N; i++) {
      let best = Infinity;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const dx = xyz[i][0] - xyz[j][0], dy = xyz[i][1] - xyz[j][1];
        const d2 = dx * dx + dy * dy;
        if (d2 < best) best = d2;
      }
      nn.push(Math.sqrt(best));
    }
    nn.sort((a, b) => a - b);
    const spacing = nn[Math.floor(N / 2)] || 1;

    const K = 6;
    const sigma = spacing * 1.75;
    const inv2s2 = 1 / (2 * sigma * sigma);
    const edge = spacing * 1.25;
    const margin = edge + spacing * 2.0;
    const x0 = minx - margin, x1 = maxx + margin;
    const y0 = miny - margin, y1 = maxy + margin;
    const spanX = x1 - x0, spanY = y1 - y0;

    const GW = 64;
    const GH = Math.max(24, Math.round(GW * (spanY / spanX)));
    const cells = GW * GH;
    const idx = [], wgt = [];
    for (let k = 0; k < K; k++) {
      idx.push(new Int32Array(cells));
      wgt.push(new Float32Array(cells));
    }
    const cov = new Float32Array(cells);
    const height = new Float32Array(cells);

    for (let gy = 0; gy < GH; gy++) {
      const my = y1 - (gy + 0.5) / GH * spanY;
      for (let gx = 0; gx < GW; gx++) {
        const mx = x0 + (gx + 0.5) / GW * spanX;
        const c = gy * GW + gx;
        const bestI = new Array(K).fill(-1);
        const bestD = new Array(K).fill(-1);   // stores weights
        let sumAll = 0;
        for (let p = 0; p < N; p++) {
          const dx = xyz[p][0] - mx, dy = xyz[p][1] - my;
          const d2 = dx * dx + dy * dy;
          const w = Math.exp(-d2 * inv2s2);
          sumAll += w;
          if (w > bestD[K - 1]) {
            let k = K - 1;
            while (k > 0 && w > bestD[k - 1]) {
              bestD[k] = bestD[k - 1]; bestI[k] = bestI[k - 1]; k--;
            }
            bestD[k] = w; bestI[k] = p;
          }
        }
        const norm = sumAll > 1e-12 ? sumAll : 1;
        let h = 0, kept = 0;
        for (let k = 0; k < K; k++) {
          const w = bestI[k] >= 0 ? bestD[k] / norm : 0;
          idx[k][c] = bestI[k] >= 0 ? bestI[k] : 0;
          wgt[k][c] = w;
          h += w * xyz[idx[k][c]][2];
          kept += w;
        }
        if (kept > 1e-9) {
          for (let k = 0; k < K; k++) wgt[k][c] /= kept;
          h /= kept;
        }
        height[c] = h;

        const sd = signedDistToHull(hull, mx, my);
        if (sd >= 0) cov[c] = 1;
        else if (sd <= -edge) cov[c] = 0;
        else {
          const t = 1 + sd / edge;
          cov[c] = t * t * (3 - 2 * t);
        }
      }
    }

    // smooth the height field, then derive shading from the dome normal
    for (let pass = 0; pass < 4; pass++) {
      const src = height.slice();
      for (let gy = 0; gy < GH; gy++) {
        for (let gx = 0; gx < GW; gx++) {
          const c = gy * GW + gx;
          const xm = Math.max(0, gx - 1), xp = Math.min(GW - 1, gx + 1);
          const ym = Math.max(0, gy - 1), yp = Math.min(GH - 1, gy + 1);
          height[c] = (
            src[ym * GW + xm] + 2 * src[ym * GW + gx] + src[ym * GW + xp] +
            2 * src[gy * GW + xm] + 4 * src[c] + 2 * src[gy * GW + xp] +
            src[yp * GW + xm] + 2 * src[yp * GW + gx] + src[yp * GW + xp]
          ) / 16;
        }
      }
    }
    const shade = new Float32Array(cells);
    const spec = new Float32Array(cells);
    const dxmm = spanX / GW, dymm = spanY / GH;
    const L = normalize3(-0.42, 0.50, 0.76);
    const Hv = normalize3(L[0], L[1], L[2] + 1.0);
    for (let gy = 0; gy < GH; gy++) {
      for (let gx = 0; gx < GW; gx++) {
        const c = gy * GW + gx;
        const hl = height[gy * GW + Math.max(0, gx - 1)];
        const hr = height[gy * GW + Math.min(GW - 1, gx + 1)];
        const hu = height[Math.max(0, gy - 1) * GW + gx];
        const hd = height[Math.min(GH - 1, gy + 1) * GW + gx];
        const dzdx = (hr - hl) / (2 * dxmm);
        const dzdy = (hu - hd) / (2 * dymm);
        let nx = -dzdx, ny = -dzdy, nz = 1;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        const lam = Math.max(0, nx * L[0] + ny * L[1] + nz * L[2]);
        const sp = Math.max(0, nx * Hv[0] + ny * Hv[1] + nz * Hv[2]);
        shade[c] = (0.50 + 0.78 * lam) * (0.86 + 0.14 * cov[c]);
        spec[c] = Math.pow(sp, 34) * 0.18 * cov[c];
      }
    }

    const off = document.createElement('canvas');
    off.width = GW; off.height = GH;
    const offCtx = off.getContext('2d');
    const img = offCtx.createImageData(GW, GH);
    return {
      x0, x1, y0, y1, spanX, spanY, GW, GH, idx, wgt, cov, shade, spec, K,
      hold: new Float32Array(cells),
      minx, maxx, miny, maxy, minz, maxz, spacing, edge, hull,
      off, offCtx, img,
    };
  }

  function capPath(ctx, x, y, w, h) {
    const rTop = Math.min(w / 2, h * 0.46);
    const rBot = Math.min(w * 0.30, h * 0.22);
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(x, y, w, h, [rTop, rTop, rBot, rBot]);
    } else {
      ctx.moveTo(x + rTop, y);
      ctx.arcTo(x + w, y, x + w, y + h, rTop);
      ctx.arcTo(x + w, y + h, x, y + h, rBot);
      ctx.arcTo(x, y + h, x, y, rBot);
      ctx.arcTo(x, y, x + w, y, rTop);
      ctx.closePath();
    }
  }

  function drawCap(ctx, x, y, w, h) {
    ctx.save();
    ctx.filter = 'blur(10px)';
    ctx.fillStyle = 'rgba(0,0,0,.55)';
    capPath(ctx, x + w * 0.06, y + 10, w * 0.94, h * 0.97);
    ctx.fill();
    ctx.restore();

    capPath(ctx, x, y, w, h);
    const g = ctx.createLinearGradient(x, y, x + w * 0.85, y + h);
    g.addColorStop(0.0, '#232a35');
    g.addColorStop(0.28, '#161c25');
    g.addColorStop(0.62, '#0d1218');
    g.addColorStop(1.0, '#05070b');
    ctx.fillStyle = g;
    ctx.fill();

    ctx.save();
    ctx.clip();
    const rim = ctx.createLinearGradient(x, y, x + w * 0.5, y + h * 0.45);
    rim.addColorStop(0, 'rgba(150,200,255,.16)');
    rim.addColorStop(0.5, 'rgba(150,200,255,.02)');
    rim.addColorStop(1, 'rgba(150,200,255,0)');
    ctx.fillStyle = rim;
    ctx.fillRect(x, y, w, h * 0.55);
    ctx.globalAlpha = 0.012;
    for (let i = 0; i < 26; i++) {
      const yy = y + (i + 0.5) * h / 26;
      ctx.strokeStyle = i % 2 ? '#ffffff' : '#000000';
      ctx.beginPath();
      ctx.moveTo(x, yy); ctx.lineTo(x + w, yy);
      ctx.stroke();
    }
    ctx.restore();
  }

  // --------------------------------------------------------------- canvases
  function observeCanvas(canvas) {
    const update = () => {
      canvas._cssW = Math.max(1, Math.round(canvas.clientWidth));
      canvas._cssH = Math.max(1, Math.round(canvas.clientHeight));
      S.dirty = true;
    };
    if (window.ResizeObserver) new ResizeObserver(update).observe(canvas);
    update();
  }

  function fitCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (!canvas._cssW || !canvas._cssH || S.layoutDirty) {
      canvas._cssW = Math.max(1, Math.round(canvas.clientWidth));
      canvas._cssH = Math.max(1, Math.round(canvas.clientHeight));
    }
    const w = canvas._cssW, h = canvas._cssH;
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W; canvas.height = H;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h, ctx, dpr };
  }

  // ------------------------------------------------------------------- DOM
  function buildModuleCards() {
    const wrap = $('maps');
    wrap.innerHTML = '';
    S.modules = S.meta.modules.map((cfg, i) => {
      const color = MODULE_COLORS[i % MODULE_COLORS.length];
      const xyz = cfg.xyz || (cfg.xy || []).map((p) => [p[0], p[1], 0]);
      const dims = cfg.dims || { w: 0, h: 0, dome: 0 };
      const card = document.createElement('div');
      card.className = 'map-card';
      card.innerHTML =
        `<div class="map-head">` +
          `<span class="dot" style="background:${color}"></span>` +
          `<span class="name">${cfg.label}</span>` +
          `<span class="geo" title="点位表来源">${cfg.geometry}</span>` +
          `<span class="peak"><b id="pk-${i}">0.00</b> N 峰值</span>` +
        `</div>` +
        `<canvas class="map-canvas" id="map-${i}"></canvas>` +
        `<div class="map-foot">` +
          `<span>Σ <b id="sum-${i}">0.0</b></span>` +
          `<span>|f|max <b id="fmag-${i}">0.00</b></span>` +
          `<span>接触 <b id="area-${i}">0</b> <b id="areap-${i}">0%</b></span>` +
          `<span>质心 <b id="cen-${i}">–</b></span>` +
          `<span>峰值 <b id="pix-${i}">–</b></span>` +
          `<span>噪声 <b id="noise-${i}">–</b></span>` +
        `</div>`;
      wrap.appendChild(card);
      const canvas = card.querySelector('canvas');
      const model = buildPadModel(xyz);
      observeCanvas(canvas);
      const m = {
        i, cfg, color, canvas, ctx: canvas.getContext('2d'), grid: model,
        z: new Float32Array(cfg.points), zx: new Float32Array(cfg.points),
        zy: new Float32Array(cfg.points), mag: new Float32Array(cfg.points),
        raw: new Float32Array(cfg.points), xyz, dims,
        peak: 0, peakIdx: -1, sum: 0, mean: 0, area: 0, centroid: null,
        contacts: [], cop: null, copTrail: [], copLastT: 0, slip: null, health: null,
        wrench: null, res: [0, 0, 0], fmag: 0, lastMax: 0,
        hist: [], view: null, pin: null, hoverTaxel: null,
      };
      canvas.addEventListener('mousemove', (ev) => onMapMove(m, ev));
      canvas.addEventListener('mouseleave', () => { m.hoverTaxel = null; hidePadTip(); });
      canvas.addEventListener('click', (ev) => onMapClick(m, ev));
      return m;
    });
    buildFtCards();
    buildContactCards();
    buildLinkTable();
  }

  function buildFtCards() {
    const list = $('resList');
    list.innerHTML = '';
    S.modules.forEach((m, i) => {
      const el = document.createElement('div');
      el.className = 'ft-card';
      const rows = (names, unit, base) => names.map((ax, k) =>
        `<div class="ft-row"><span class="axis">${ax}</span>` +
        `<span class="track"><i id="res-${i}-${base + k}"></i></span>` +
        `<span class="num" id="resn-${i}-${base + k}">0</span></div>`).join('');
      el.innerHTML =
        `<div class="ft-head"><span class="dot" style="background:${m.color}"></span>` +
        `<span>${m.cfg.label}</span>` +
        `<span class="ft-raw" id="ftraw-${i}" title="板载 resultant：板子自己算的 3 轴合力（int16 原始值，未标定）；` +
        `上面 F 由 85 个测点的三轴力逐点相加、M = Σ r×f 积分得到">板载 raw –</span></div>` +
        `<div class="ft-group">力 F (N)</div>` + rows(['Fx', 'Fy', 'Fz'], 'N', 0) +
        `<div class="ft-group">力矩 M (N·mm)</div>` + rows(['Mx', 'My', 'Mz'], 'N·mm', 3);
      list.appendChild(el);
    });
  }

  function buildContactCards() {
    const list = $('contactList');
    list.innerHTML = '';
    S.modules.forEach((m, i) => {
      const el = document.createElement('div');
      el.className = 'contact-card';
      el.innerHTML =
        `<div class="cc-head"><span class="dot" style="background:${m.color}"></span>` +
        `<span>${m.cfg.label}</span><span class="cc-slip" id="slipTxt-${i}">滑移比 –</span></div>` +
        `<div class="slipbar" title="|Fxy| / Fz；白线为摩擦系数 μ">` +
          `<i id="slipBar-${i}"></i><span class="mu-mark" id="muMark-${i}"></span></div>` +
        `<div class="kv">` +
          `<span class="k">COP 摆动半径 95%</span><span class="v" id="copR-${i}">–</span>` +
          `<span class="k">COP 路径长度</span><span class="v" id="copPath-${i}">–</span>` +
        `</div>` +
        `<div class="cc-contacts" id="cc-${i}"></div>`;
      list.appendChild(el);
      const mark = $('muMark-' + i);
      if (mark) mark.style.left = (S.muThresh / 1.5 * 100).toFixed(1) + '%';
    });
  }

  function buildLinkTable() {
    const rows = [
      ['lk-dev', '设备'], ['lk-port', '串口'], ['lk-sn', '序列号'],
      ['lk-layout', '布局'], ['lk-fps', '硬件帧率'], ['lk-drop', '丢帧'],
      ['lk-bit', '码率'], ['lk-ev', 'SSE 客户端'], ['lk-age', '数据年龄'],
      ['lk-up', '运行时长'], ['lk-noise', '噪声底'], ['lk-active', '活跃点/饱和点'],
    ];
    $('linkTable').innerHTML = rows
      .map(([id, k]) => `<div class="row"><span class="k">${k}</span><span class="v" id="${id}">–</span></div>`)
      .join('');
    const m = S.meta;
    $('lk-dev').textContent = (m.usb && m.usb.description) || m.port;
    $('lk-port').textContent = `${m.port.replace('/dev/', '')} · ${m.baud}`;
    $('lk-sn').textContent = (m.usb && m.usb.serial) || '–';
    $('lk-layout').textContent = `${m.layout.join('/')} 点 · ${m.payload_bytes} B/帧`;
  }

  // ------------------------------------------------------------- pad render
  function renderHeat(m) {
    const { w, h, ctx } = fitCanvas(m.canvas);
    const g = m.grid;
    const pad = 6;
    const aspect = g.spanX / g.spanY;
    let tw = w - pad * 2, th = tw / aspect;
    if (th > h - pad * 2) { th = h - pad * 2; tw = th * aspect; }
    const px = (w - tw) / 2, py = (h - th) / 2;
    const sx = tw / g.spanX, sy = th / g.spanY;
    const X = (mm) => px + (mm - g.x0) * sx;
    const Y = (mm) => py + (g.y1 - mm) * sy;
    m.view = { px, py, tw, th, sx, sy };

    const bg = ctx.createRadialGradient(w * 0.42, h * 0.34, 8, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
    bg.addColorStop(0, '#0b111b');
    bg.addColorStop(1, '#04060a');
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // silicone fingertip cap
    const capPad = g.edge * 1.55 + g.spacing * 1.2;
    const cx0 = g.minx - capPad, cx1 = g.maxx + capPad;
    const cy0 = g.miny - capPad * 1.02, cy1 = g.maxy + capPad * 1.45;
    drawCap(ctx, X(cx0), Y(cy1), X(cx1) - X(cx0), Y(cy0) - Y(cy1));

    if (S.soundOn) drawNoteZones(m, ctx, X, Y);

    // pressure field with dome shading
    const d = g.img.data;
    const full = Math.max(S.scaleN * Z_UNITS, 1e-6);
    const inv = 1 / full;
    const IDX = g.idx, WGT = g.wgt, K = g.K;
    const cov = g.cov, shade = g.shade, spec = g.spec, hold = g.hold;
    const decay = S.hold ? Math.exp(-S.dtS / 0.28) : 0;
    const mode = S.colorMode;
    const field = mode === 'fx' ? m.zx : mode === 'fy' ? m.zy : mode === 'mag' ? m.mag : m.z;
    const signed = mode === 'fx' || mode === 'fy';
    const table = signed ? DIV_LUT : LUT;
    const cells = g.GW * g.GH;
    for (let c = 0; c < cells; c++) {
      const o = c * 4;
      const cv = cov[c];
      if (cv <= 0.004) { d[o + 3] = 0; hold[c] = 0; continue; }
      let v = 0;
      for (let k = 0; k < K; k++) v += WGT[k][c] * field[IDX[k][c]];
      // display deadband: 1 LSB (0.1 N) — resting jitter is 1-2 LSB on this
      // hardware and must not look like contact
      if (signed) { if (Math.abs(v) <= 1) v = 0; else v -= Math.sign(v); }
      else v = Math.max(0, v - 1);
      if (S.hold) {
        if (signed) {
          const hh = hold[c] * decay;
          if (Math.abs(v) < Math.abs(hh)) v = hh;
          hold[c] = v;
        } else {
          const hh = hold[c] * decay;
          if (v < hh) v = hh;
          hold[c] = v;
        }
      }
      let t = v * inv;
      if (t > 1) t = 1;
      if (t < (signed ? -1 : 0)) t = signed ? -1 : 0;
      const li = (signed ? (((t + 1) * 0.5 * 255) | 0) : ((t * 255) | 0)) * 3;
      const sh = shade[c], gl = spec[c] * 200;
      let r = table[li] * sh + gl, gg = table[li + 1] * sh + gl, b = table[li + 2] * sh + gl;
      d[o] = r > 255 ? 255 : r;
      d[o + 1] = gg > 255 ? 255 : gg;
      d[o + 2] = b > 255 ? 255 : b;
      d[o + 3] = cv * 255;
    }
    g.offCtx.putImageData(g.img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'medium';
    ctx.drawImage(g.off, 0, 0, g.GW, g.GH, px, py, tw, th);

    // in-plane shear arrows
    if (S.showArrows) {
      const arrowUnits = 0.30 * Z_UNITS;
      const fullU = Math.max(S.scaleN * Z_UNITS, 1e-6);
      const maxLen = Math.max(7, Math.min(g.spacing * sx * 2.4, 22));
      ctx.save();
      ctx.lineCap = 'round';
      for (let k = 0; k < m.xyz.length; k++) {
        const fx = m.zx[k], fy = m.zy[k];
        const mag = Math.hypot(fx, fy);
        if (mag < arrowUnits || m.z[k] < S.threshold * Z_UNITS) continue;
        const len = Math.min(mag / fullU * 2.2, 1.35) * maxLen;
        const ang = Math.atan2(fy, fx);
        const dx = Math.cos(ang) * len, dy = -Math.sin(ang) * len;
        const x0 = X(m.xyz[k][0]), y0 = Y(m.xyz[k][1]);
        const x1 = x0 + dx, y1 = y0 + dy;
        const hs = Math.min(3.6, Math.max(2.2, len * 0.38));
        const a1 = ang + 0.62, a2 = ang - 0.62;
        const hx1 = x1 - Math.cos(a1) * hs, hy1 = y1 + Math.sin(a1) * hs;
        const hx2 = x1 - Math.cos(a2) * hs, hy2 = y1 + Math.sin(a2) * hs;
        ctx.strokeStyle = 'rgba(0,0,0,.55)';
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
        ctx.moveTo(x1, y1); ctx.lineTo(hx1, hy1);
        ctx.moveTo(x1, y1); ctx.lineTo(hx2, hy2);
        ctx.stroke();
        ctx.strokeStyle = 'rgba(255,255,255,.9)';
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
        ctx.moveTo(x1, y1); ctx.lineTo(hx1, hy1);
        ctx.moveTo(x1, y1); ctx.lineTo(hx2, hy2);
        ctx.stroke();
      }
      ctx.restore();
    }

    // taxel dots
    if (S.showDots) {
      ctx.fillStyle = 'rgba(200,225,255,.20)';
      for (let k = 0; k < m.xyz.length; k++) {
        ctx.beginPath();
        ctx.arc(X(m.xyz[k][0]), Y(m.xyz[k][1]), 1.25, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // COP sway / writing trail: 20 s, fading with age ("write" on the pad)
    if (S.showTrail && m.copTrail.length > 1) {
      ctx.save();
      ctx.lineWidth = 1.35;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      const trail = m.copTrail;
      const ageNow = performance.now();
      const CH = 16;
      const step = trail.length > 600 ? 2 : 1;
      for (let a = 0; a < trail.length - 1; a += CH) {
        const b = Math.min(trail.length - 1, a + CH);
        const age = (ageNow - trail[a][2]) / 1000;       // seconds
        const alpha = Math.max(0.12, 0.85 - age / 26);   // fades over ~20 s
        ctx.strokeStyle = `rgba(126,224,143,${alpha.toFixed(3)})`;
        ctx.beginPath();
        for (let k = a; k <= b; k += step) {
          const p = trail[k];
          const x2 = X(p[0]), y2 = Y(p[1]);
          if (k === a) ctx.moveTo(x2, y2); else ctx.lineTo(x2, y2);
        }
        ctx.stroke();
      }
      const lastP = trail[trail.length - 1];
      ctx.fillStyle = 'rgba(126,224,143,.95)';
      ctx.beginPath();
      ctx.arc(X(lastP[0]), Y(lastP[1]), 2.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // contact blobs
    if (m.contacts.length) {
      ctx.save();
      ctx.font = '9.5px ui-monospace, monospace';
      ctx.textBaseline = 'bottom';
      for (const c of m.contacts) {
        const bx = X(c.cx), by = Y(c.cy);
        const rr = Math.max(6, Math.min(26, Math.sqrt(Math.max(c.n, 1)) * 2.6 + 4));
        ctx.strokeStyle = 'rgba(255,214,102,.85)';
        ctx.setLineDash([3, 2.5]);
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(bx, by, rr, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(255,214,102,.95)';
        ctx.textAlign = 'center';
        ctx.fillText(`C${c.id} ${c.fz.toFixed(1)}N`, bx, by - rr - 2);
      }
      ctx.restore();
    }

    // pinned / hovered taxel
    const markTaxel = (idx, color, label) => {
      const tx = X(m.xyz[idx][0]), ty = Y(m.xyz[idx][1]);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(tx, ty, 4.4, 0, Math.PI * 2);
      ctx.stroke();
      if (label) {
        ctx.fillStyle = color;
        ctx.font = '9.5px ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(label, tx + 7, ty + 3);
      }
      ctx.restore();
    };
    if (m.hoverTaxel !== null && m.hoverTaxel !== m.pin) markTaxel(m.hoverTaxel, 'rgba(255,255,255,.7)', null);
    if (m.pin !== null) markTaxel(m.pin, '#ffffff', `#${m.pin}`);

    // peak marker + centroid
    if (m.peakIdx >= 0 && m.peak > 0.05) {
      const x = X(m.xyz[m.peakIdx][0]), y = Y(m.xyz[m.peakIdx][1]);
      ctx.strokeStyle = 'rgba(255,255,255,.9)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(x, y, 6.2, 0, Math.PI * 2);
      ctx.moveTo(x - 9.5, y); ctx.lineTo(x - 6.2, y);
      ctx.moveTo(x + 6.2, y); ctx.lineTo(x + 9.5, y);
      ctx.moveTo(x, y - 9.5); ctx.lineTo(x, y - 6.2);
      ctx.moveTo(x, y + 6.2); ctx.lineTo(x, y + 9.5);
      ctx.stroke();
    }
    if (m.centroid && m.area > 0) {
      const x = X(m.centroid[0]), y = Y(m.centroid[1]);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.moveTo(x - 6.5, y); ctx.lineTo(x + 6.5, y);
      ctx.moveTo(x, y - 6.5); ctx.lineTo(x, y + 6.5);
      ctx.stroke();
    }

    // corner captions
    ctx.fillStyle = 'rgba(255,255,255,.28)';
    ctx.font = '9.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(`${m.cfg.points} pts`, px + 2, py + th - 2);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    if (m.dims && m.dims.w) ctx.fillText(`${m.dims.w} × ${m.dims.h} × ${m.dims.dome} mm`, px + tw - 2, py + 2);
  }

  // --------------------------------------------------------------- chart
  function renderChart() {
    const canvas = $('chart');
    const { w, h, ctx } = fitCanvas(canvas);
    const L = 40, R = 10, T = 8, B = 20;
    const pw = Math.max(10, w - L - R), ph = Math.max(10, h - T - B);
    ctx.clearRect(0, 0, w, h);

    const now = S.frozen && S.frozenAt ? S.frozenAt : performance.now();
    const win = S.seriesSec * 1000;
    const yMax = Math.max(S.scaleN, 0.5);
    const ticks = yMax <= 2 ? 5 : 4;

    ctx.strokeStyle = 'rgba(255,255,255,.055)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i <= ticks; i++) {
      const y = Math.round(T + ph * i / ticks) + 0.5;
      ctx.moveTo(L, y); ctx.lineTo(L + pw, y);
    }
    for (let i = 0; i <= 5; i++) {
      const x = Math.round(L + pw * i / 5) + 0.5;
      ctx.moveTo(x, T); ctx.lineTo(x, T + ph);
    }
    ctx.stroke();

    ctx.fillStyle = '#64758c';
    ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const yDigits = yMax < 2 ? 2 : 1;
    for (let i = 0; i <= ticks; i++) {
      ctx.fillText((yMax * (1 - i / ticks)).toFixed(yDigits), L - 6, T + ph * i / ticks);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= 5; i++) {
      ctx.fillText((S.seriesSec * (1 - i / 5)).toFixed(S.seriesSec <= 5 ? 1 : 0) + 's', L + pw * i / 5, T + ph + 5);
    }

    const t0 = now - win;
    const hist = S.hist;
    const n = S.modules.length;
    const key = S.chartMetric === 'mag' ? 'mg' : 'mx';
    let i0 = 0;
    while (i0 < hist.length && hist[i0].t < t0) i0++;
    const stride = Math.max(1, Math.ceil((hist.length - i0) / 280));

    for (let i = 0; i < n; i++) {
      const color = S.modules[i].color;
      ctx.beginPath();
      let started = false, firstX = 0, lastX = 0;
      for (let k = i0; k < hist.length; k += stride) {
        const p = hist[k];
        const x = L + pw - (now - p.t) / win * pw;
        const v = (p[key] || p.mx || [])[i] || 0;
        const y = T + ph * (1 - Math.min(v / yMax, 1));
        if (!started) { ctx.moveTo(x, y); started = true; firstX = x; } else { ctx.lineTo(x, y); }
        lastX = x;
      }
      if (!started) continue;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.lineTo(lastX, T + ph);
      ctx.lineTo(firstX, T + ph);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, T, 0, T + ph);
      grad.addColorStop(0, hexA(color, 0.20));
      grad.addColorStop(1, hexA(color, 0.0));
      ctx.fillStyle = grad;
      ctx.fill();
    }

    // pinned taxel traces
    for (let i = 0; i < n; i++) {
      const m = S.modules[i];
      if (m.pin === null) continue;
      ctx.beginPath();
      let started = false;
      ctx.setLineDash([4, 3]);
      for (let k = i0; k < hist.length; k += stride) {
        const p = hist[k];
        const arr = S.chartMetric === 'mag' ? p.pm : p.pf;
        const v = arr && arr[i];
        if (v === undefined || v === null) continue;
        const x = L + pw - (now - p.t) / win * pw;
        const y = T + ph * (1 - Math.min(v / yMax, 1));
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      if (started) {
        ctx.strokeStyle = hexA(m.color, 0.85);
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    // legend
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let lx = L + 6;
    ctx.font = '10.5px ui-monospace, monospace';
    for (let i = 0; i < n; i++) {
      const m = S.modules[i];
      const cur = S.chartMetric === 'mag' ? (m.fmag || 0) : (m.lastMax || 0);
      let label = `${m.cfg.label} ${cur.toFixed(2)} N`;
      if (m.pin !== null) label += ` · #${m.pin}`;
      ctx.fillStyle = m.color;
      ctx.fillRect(lx, T + 7, 9, 3);
      ctx.fillStyle = '#9fb0c6';
      ctx.fillText(label, lx + 13, T + 8.5);
      lx += ctx.measureText(label).width + 26;
    }

    if (S.hover && S.hover.x >= L && S.hover.x <= L + pw) {
      ctx.strokeStyle = 'rgba(255,255,255,.28)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(S.hover.x, T);
      ctx.lineTo(S.hover.x, T + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function hexA(hex, a) {
    const v = parseInt(hex.slice(1), 16);
    return `rgba(${(v >> 16) & 255},${(v >> 8) & 255},${v & 255},${a})`;
  }

  function drawSpark() {
    const canvas = $('fpsSpark');
    if (!canvas) return;
    const { w, h, ctx } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const data = S.fpsSpark;
    if (data.length < 2) return;
    let lo = Math.min(...data), hi = Math.max(...data);
    if (hi - lo < 4) { lo -= 2; hi += 2; }
    ctx.strokeStyle = 'rgba(55,211,155,.85)';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    data.forEach((v, k) => {
      const x = (k / (data.length - 1)) * (w - 2) + 1;
      const y = h - 2 - ((v - lo) / (hi - lo)) * (h - 4);
      if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // ------------------------------------------------------------- interactions
  function taxelAt(m, ev) {
    if (!m.view) return null;
    const rect = m.canvas.getBoundingClientRect();
    const px = ev.clientX - rect.left, py = ev.clientY - rect.top;
    const g = m.grid, v = m.view;
    const mmx = g.x0 + (px - v.px) / v.sx;
    const mmy = g.y1 - (py - v.py) / v.sy;
    let best = -1, bestD = g.spacing * 1.4;
    for (let k = 0; k < m.xyz.length; k++) {
      const d = Math.hypot(m.xyz[k][0] - mmx, m.xyz[k][1] - mmy);
      if (d < bestD) { bestD = d; best = k; }
    }
    return best >= 0 ? best : null;
  }

  function onMapMove(m, ev) {
    const idx = taxelAt(m, ev);
    m.hoverTaxel = idx;
    if (idx === null) { hidePadTip(); return; }
    const p = m.xyz[idx];
    const fz = (m.z[idx] / Z_UNITS), fx = (m.zx[idx] / Z_UNITS), fy = (m.zy[idx] / Z_UNITS);
    const tip = $('padTip') || (() => {
      const el = document.createElement('div');
      el.className = 'padtip'; el.id = 'padTip';
      document.body.appendChild(el);
      return el;
    })();
    tip.innerHTML =
      `<b>${m.cfg.label} · 测点 #${idx}</b><br>` +
      `x ${p[0].toFixed(1)}, y ${p[1].toFixed(1)}, z ${p[2].toFixed(1)} mm<br>` +
      `Fz <b>${fz.toFixed(2)}</b> N · Fx ${fx.toFixed(2)} · Fy ${fy.toFixed(2)} N<br>` +
      `|f| <b>${(m.mag[idx] / Z_UNITS).toFixed(2)}</b> N` +
      (m.pin === idx ? ' · <b>已锁定</b>' : ' · 点击锁定曲线');
    tip.style.left = Math.min(window.innerWidth - 230, ev.clientX + 14) + 'px';
    tip.style.top = Math.min(window.innerHeight - 90, ev.clientY + 12) + 'px';
    tip.classList.add('on');
  }

  function hidePadTip() {
    const tip = $('padTip');
    if (tip) tip.classList.remove('on');
  }

  function onMapClick(m, ev) {
    const idx = taxelAt(m, ev);
    if (idx === null) { m.pin = null; return; }
    m.pin = (m.pin === idx) ? null : idx;
    S.dirty = true;
  }

  function onChartMove(ev) {
    const canvas = $('chart');
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    S.hover = { x };
    const tt = $('tooltip');
    const L = 40, R = 10, pw = rect.width - L - R;
    const now = S.frozen && S.frozenAt ? S.frozenAt : performance.now();
    const win = S.seriesSec * 1000;
    const frac = 1 - (x - L) / pw;
    if (frac < 0 || frac > 1 || !S.hist.length) { tt.classList.remove('on'); return; }
    const targetT = now - frac * win;
    let best = null, bestD = Infinity;
    for (let k = S.hist.length - 1; k >= 0; k--) {
      const d = Math.abs(S.hist[k].t - targetT);
      if (d < bestD) { bestD = d; best = S.hist[k]; }
      if (S.hist[k].t < targetT - 1500) break;
    }
    if (!best) { tt.classList.remove('on'); return; }
    const ago = Math.max(0, (now - best.t) / 1000);
    const key = S.chartMetric === 'mag' ? 'mg' : 'mx';
    tt.innerHTML =
      `<div class="tt-t">${ago.toFixed(2)} s 前</div>` +
      S.modules.map((m, i) => {
        const v = ((best[key] || best.mx || [])[i] || 0).toFixed(2);
        const pinArr = S.chartMetric === 'mag' ? best.pm : best.pf;
        const pv = pinArr && pinArr[i] !== null && pinArr[i] !== undefined
          ? ` <span style="color:#64758c">#${m.pin}: ${pinArr[i].toFixed(2)}</span>` : '';
        return `<div class="tt-row"><span><i style="background:${m.color}"></i>${m.cfg.label}</span>` +
               `<span>${v} N${pv}</span></div>`;
      }).join('');
    tt.classList.add('on');
    const ttW = tt.offsetWidth || 150;
    tt.style.left = Math.min(rect.width - ttW - 6, Math.max(6, x + 12)) + 'px';
    tt.style.top = Math.max(6, ev.clientY - rect.top - 30) + 'px';
  }

  function setColorMode(mode) {
    S.colorMode = mode;
    document.querySelectorAll('#modeCtl button').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
    S.modules.forEach((m) => m.grid.hold.fill(0));
    updateColorbar();
    S.dirty = true;
  }

  function setWindow(sec) {
    S.seriesSec = sec;
    document.querySelectorAll('#winCtl button').forEach((b) => b.classList.toggle('on', +b.dataset.win === sec));
    S.dirty = true;
  }

  function updateColorbar() {
    const mode = S.colorMode;
    const signed = mode === 'fx' || mode === 'fy';
    const ramp = $('ramp');
    if (ramp) {
      if (signed) {
        ramp.style.background = 'linear-gradient(90deg,#285ceb 0%,#090d15 50%,#ff5c34 100%)';
      } else {
        const stops = RAMP.map(([t, c]) => `rgb(${c[0]},${c[1]},${c[2]}) ${(t * 100).toFixed(0)}%`);
        ramp.style.background = `linear-gradient(90deg, ${stops.join(',')})`;
      }
    }
    const lbl = $('scaleLabel');
    if (lbl) lbl.textContent = (signed ? '±' : '') + S.scaleN.toFixed(1) + ' N';
    const minLbl = $('scaleMin');
    if (minLbl) minLbl.textContent = signed ? '−' : '0';
    const hint = $('mapHintMode');
    if (hint) hint.textContent = { fz: 'Fz（法向力）', mag: '|f|（三轴合力模）', fx: 'Fx（切向，蓝负红正）', fy: 'Fy（切向，蓝负红正）' }[mode];
  }

  // ------------------------------------------------------------------ data
  function median3(a, b, c) {
    return a < b ? (b < c ? b : (a < c ? c : a)) : (a < c ? a : (b < c ? c : b));
  }

  function applySample(d) {
    if (!S.modules.length || S.frozen) return;
    const now = performance.now();
    const dtS = S.lastSampleT ? Math.min(0.5, (now - S.lastSampleT) / 1000) : 0.011;
    S.lastSampleT = now;
    S.dtS = dtS;
    S.last = d;
    S.lastMsgAt = now;
    S.dirty = true;

    S.clientCount++;
    const dt = (now - S.clientT0) / 1000;
    if (dt >= 0.5) {
      S.clientFps = S.clientCount / dt;
      S.clientCount = 0;
      S.clientT0 = now;
      $('cfps').textContent = S.clientFps.toFixed(1);
      S.fpsSpark.push(d.fps);
      if (S.fpsSpark.length > 140) S.fpsSpark.shift();
      drawSpark();
      $('hfps').textContent = (d.fps || 0).toFixed(1);
      $('frames').textContent = d.frame;
      $('dropped').textContent = d.drop || 0;
    }

    const pf = [], pm = [];
    for (let i = 0; i < S.modules.length; i++) {
      const m = S.modules[i];
      const mod = d.modules && d.modules[i];
      if (!mod) { pf.push(null); pm.push(null); continue; }
      const z = mod.z, zx = mod.x || null, zy = mod.y || null;

      if (S.smooth) {
        m.hist.push(z);
        if (m.hist.length > 3) m.hist.shift();
        if (m.hist.length === 3) {
          const [a, b, cc] = m.hist;
          for (let k = 0; k < z.length; k++) m.z[k] = median3(a[k], b[k], cc[k]);
        } else {
          for (let k = 0; k < z.length; k++) m.z[k] = z[k];
        }
      } else {
        m.hist.length = 0;
        for (let k = 0; k < z.length; k++) m.z[k] = z[k];
      }

      let peak = 0, peakIdx = -1, sum = 0, area = 0, wxs = 0, wys = 0, wsum = 0, magMax = 0;
      const thrUnits = S.threshold * Z_UNITS;
      const xy = m.xyz;
      for (let k = 0; k < z.length; k++) {
        const v = m.z[k];
        const fx = zx ? zx[k] : 0, fy = zy ? zy[k] : 0;
        const mag = Math.sqrt(v * v + fx * fx + fy * fy);
        m.zx[k] = fx; m.zy[k] = fy; m.mag[k] = mag;
        if (mag > magMax) magMax = mag;
        sum += v;
        if (v > peak) { peak = v; peakIdx = k; }
        if (v >= thrUnits) {
          area++; wxs += xy[k][0] * v; wys += xy[k][1] * v; wsum += v;
        }
      }
      m.peak = peak / Z_UNITS;
      m.peakIdx = peakIdx;
      m.sum = sum / Z_UNITS;
      m.mean = z.length ? m.sum / z.length : 0;
      m.area = area;
      m.centroid = wsum > 0 ? [wxs / wsum, wys / wsum] : null;
      m.fmag = magMax / Z_UNITS;
      m.lastMax = m.peak;
      m.wrench = mod.w || null;
      m.res = mod.res || [0, 0, 0];
      m.contacts = mod.contacts || [];
      m.cop = mod.cop || null;
      m.slip = mod.slip || null;
      m.health = mod.health || null;

      // COP sway trail: only while the pad is actually loaded, drop it if
      // the contact disappears (otherwise noise makes the trail look like junk)
      if (m.cop && m.sum >= Math.max(0.5, S.threshold * 1.5)) {
        m.copTrail.push([m.cop[0], m.cop[1], now]);
        m.copLastT = now;
        if (m.copTrail.length > 1400) m.copTrail.shift();
        while (m.copTrail.length && now - m.copTrail[0][2] > 20000) m.copTrail.shift();
      } else if (m.copTrail.length && now - m.copLastT > 2500) {
        m.copTrail.length = 0;
      }

      if (m.pin !== null) {
        pf.push(m.z[m.pin] / Z_UNITS);
        pm.push(m.mag[m.pin] / Z_UNITS);
      } else {
        pf.push(null);
        pm.push(null);
      }
    }

    S.hist.push({
      t: now,
      mx: d.modules.map((mm) => mm.max),
      mg: d.modules.map((mm) => mm.fmag || 0),
      pf, pm,
    });
    if (S.hist.length > 6000) S.hist.splice(0, 1500);

    if (S.autoScale) {
      let peak = 0;
      for (const m of S.modules) peak = Math.max(peak, m.peak);
      const target = niceCeil(Math.max(1.0, Math.min(30, peak * 1.35)));
      S.scaleN = S.scaleN + (target - S.scaleN) * (target > S.scaleN ? 0.5 : 0.03);
      if (S.scaleN < 1.0) S.scaleN = 1.0;
      $('scaleVal').textContent = S.scaleN.toFixed(1) + ' N';
      updateColorbar();
    }
  }

  function niceCeil(v) {
    const steps = [0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30];
    for (const st of steps) if (v <= st) return st;
    return 30;
  }

  // ------------------------------------------------------------- dom update
  function updateDom() {
    S.modules.forEach((m, i) => {
      setTxt('pk-' + i, m.peak.toFixed(2));
      setTxt('sum-' + i, m.sum.toFixed(1));
      setTxt('fmag-' + i, m.fmag.toFixed(2));
      setTxt('area-' + i, String(m.area));
      setTxt('areap-' + i, (100 * m.area / m.cfg.points).toFixed(0) + '%');
      setTxt('cen-' + i, m.centroid ? `${m.centroid[0].toFixed(1)}, ${m.centroid[1].toFixed(1)} mm` : '–');
      setTxt('pix-' + i, m.peakIdx >= 0 && m.peak > 0.05 ? '#' + m.peakIdx : '–');
      setTxt('noise-' + i, m.health ? (m.health.noise * 1000).toFixed(0) + ' mN' : '–');

      const w = m.wrench || [0, 0, 0, 0, 0, 0];
      for (let k = 0; k < 6; k++) {
        const bar = $('res-' + i + '-' + k), num = $('resn-' + i + '-' + k);
        if (!bar || !num) continue;
        const v = w[k] || 0;
        const span = k < 3 ? Math.max(S.fScale, 0.01) : Math.max(S.mScale, 0.01);
        const pct = Math.min(50, Math.abs(v) / span * 50);
        bar.style.width = pct.toFixed(2) + '%';
        bar.style.left = v >= 0 ? '50%' : (50 - pct).toFixed(2) + '%';
        bar.style.background = k < 3
          ? (v >= 0 ? MODULE_COLORS[i % MODULE_COLORS.length] : '#ff7a7a')
          : (v >= 0 ? '#b48cff' : '#ff9f6b');
        num.textContent = k < 3 ? v.toFixed(2) : v.toFixed(1);
      }
      const rawEl = $('ftraw-' + i);
      if (rawEl && m.res) rawEl.textContent = '板载 raw ' + m.res.map(String).join(',');

      // contact / slip / COP (throttled to ~5 Hz)
      const nowMs = performance.now();
      if (!updateDom._cT || nowMs - updateDom._cT > 200) {
        const slip = m.slip || { ratio: 0, valid: false };
        const ratio = slip.valid === false || (slip.normal || 0) < 0.5 ? 0 : (slip.ratio || 0);
        const bar = $('slipBar-' + i), txt = $('slipTxt-' + i);
        if (bar) bar.style.width = Math.min(100, ratio / 1.5 * 100).toFixed(1) + '%';
        const risk = ratio >= S.muThresh && (slip.normal || 0) >= 0.5;
        if (txt) {
          txt.textContent = `滑移比 ${ratio.toFixed(2)}${risk ? ' ⚠ 接近滑移' : ''}`;
          txt.style.color = risk ? '#ff8f8f' : (ratio > S.muThresh * 0.75 ? '#ffc46b' : 'var(--text-2)');
        }
        const tr = m.copTrail;
        let radius = null, path = null;
        if (tr.length > 8) {
          const xs = tr.map((p) => p[0]), ys = tr.map((p) => p[1]);
          const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
          const my = ys.reduce((a, b) => a + b, 0) / ys.length;
          const vx = xs.reduce((a, b) => a + (b - mx) ** 2, 0) / xs.length;
          const vy = ys.reduce((a, b) => a + (b - my) ** 2, 0) / ys.length;
          radius = 2 * Math.sqrt((vx + vy) / 2);
          let len = 0;
          for (let k = 1; k < tr.length; k++) len += Math.hypot(tr[k][0] - tr[k - 1][0], tr[k][1] - tr[k - 1][1]);
          const dur = Math.max((tr[tr.length - 1][2] - tr[0][2]) / 1000, 0.1);
          path = len / dur;
        }
        setTxt('copR-' + i, radius !== null ? radius.toFixed(2) + ' mm' : '–');
        setTxt('copPath-' + i, path !== null ? path.toFixed(1) + ' mm/s' : '–');
        const cc = $('cc-' + i);
        if (cc) {
          if (!m.contacts.length) {
            cc.innerHTML = `<span class="cc-empty">无接触（阈值 ${S.threshold.toFixed(2)} N）</span>`;
          } else {
            cc.innerHTML = m.contacts.slice(0, 3).map((c) =>
              `<div class="cc-chip${risk ? ' risk' : ''}"><b>C${c.id}</b> ` +
              `<span>${c.n}点</span><span>峰 ${c.peak.toFixed(2)}N</span>` +
              `<span>Σ${c.fz.toFixed(2)}N</span><span>${c.area_mm2}mm²</span>` +
              (c.speed ? `<span>${c.speed.toFixed(0)}mm/s</span>` : '') +
              `<span>(${c.cx.toFixed(0)},${c.cy.toFixed(0)})</span></div>`
            ).join('');
          }
        }
      }
    });
    if (!updateDom._cT || performance.now() - updateDom._cT > 200) updateDom._cT = performance.now();

    // auto range for the wrench bars
    let fPeak = 0.5, mPeak = 2;
    for (const m of S.modules) {
      const w = m.wrench || [];
      for (let k = 0; k < 3; k++) fPeak = Math.max(fPeak, Math.abs(w[k] || 0));
      for (let k = 3; k < 6; k++) mPeak = Math.max(mPeak, Math.abs(w[k] || 0));
    }
    S.fScale += (Math.max(0.5, fPeak * 1.25) - S.fScale) * (fPeak * 1.25 > S.fScale ? 0.4 : 0.03);
    S.mScale += (Math.max(2.0, mPeak * 1.25) - S.mScale) * (mPeak * 1.25 > S.mScale ? 0.4 : 0.03);

    // heatmap hint
    const peakAll = S.modules.reduce((a, m) => Math.max(a, m.peak), 0);
    const touching = S.modules.filter((m) => m.area > 0).length;
    const hintEl = $('mapHint');
    if (hintEl) {
      let txt = touching > 0
        ? `${touching}/${S.modules.length} 模块受力 · 峰值 ${peakAll.toFixed(2)} N`
        : '静止 · 无接触（基线已扣除）';
      if (S.soundOn) {
        const notes = [];
        S.modules.forEach((m) => {
          for (const c of (m.contacts || [])) notes.push(noteName(zoneOf(m, c.cy)));
        });
        txt += notes.length ? ` · ♪ ${notes.slice(0, 4).join(' ')}` : ' · ♪ 无音符';
      }
      hintEl.textContent = txt;
    }

    // link table
    const age = S.lastMsgAt ? performance.now() - S.lastMsgAt : Infinity;
    setLink('lk-age', isFinite(age) ? `${age.toFixed(0)} ms` : '–', age < 200 ? 'good' : age < 800 ? '' : 'bad');
    if (S.meta) {
      const up = Math.round((Date.now() - S.meta.server_started * 1000) / 1000);
      setLink('lk-up', up + ' s');
    }
    if (S.last) {
      setLink('lk-fps', (S.last.fps || 0).toFixed(1) + ' Hz');
      setLink('lk-drop', String(S.last.drop || 0), (S.last.drop || 0) > 0 ? 'bad' : 'good');
    }
    setLink('lk-bit', ((S.meta ? S.meta.payload_bytes : 522) * 8 * (S.last ? S.last.fps : 0) / 1000).toFixed(0) + ' kb/s');
    setLink('lk-ev', String((S.last && S.last.clients) || '1'));
    const noises = S.modules.map((m) => m.health ? (m.health.noise * 1000).toFixed(0) : '–');
    const act = S.modules.map((m) => m.health ? `${m.health.active}/${m.health.sat}` : '–');
    setLink('lk-noise', noises.join(' / ') + ' mN');
    setLink('lk-active', act.join(' / '));
  }

  function setTxt(id, text) {
    const el = $(id);
    if (el && el.textContent !== text) el.textContent = text;
  }

  function setLink(id, text, cls) {
    const el = $(id);
    if (!el) return;
    if (el.textContent !== text) el.textContent = text;
    const c = 'v' + (cls ? ' ' + cls : '');
    if (el.className !== c) el.className = c;
  }

  // ------------------------------------------------------- sonification
  // The pad is played like an instrument: press position along the finger
  // picks a note of a pentatonic scale (8 zones), contact force sets the
  // loudness, contact x sets the stereo pan, and shear near the friction limit
  // adds a "grind" noise — you literally hear the onset of slip.
  const ZONES = 8;
  const PENTA = [0, 2, 4, 7, 9];                 // C major pentatonic semitones
  const NOTE_NAMES = ['C', 'D', 'E', 'G', 'A'];
  function zoneOf(m, cy) {
    const g = m.grid;
    const t = (cy - g.miny) / Math.max(g.maxy - g.miny, 1e-6);
    return Math.max(0, Math.min(ZONES - 1, Math.floor(t * ZONES)));
  }
  function noteName(zi) {
    return NOTE_NAMES[zi % 5] + (4 + Math.floor(zi / 5));
  }
  function noteFreq(zi, module) {
    const oct = Math.floor(zi / 5), deg = zi % 5;
    const semi = oct * 12 + PENTA[deg] + (module ? 0 : 0);
    return 261.63 * Math.pow(2, semi / 12);
  }

  function makeNoiseBuffer(ac) {
    const len = ac.sampleRate * 1.2;
    const buf = ac.createBuffer(1, len, ac.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    return buf;
  }

  function ensureAudio() {
    if (S.audio) return S.audio;
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    const ac = new Ctx();

    const master = ac.createGain();
    master.gain.value = 0.18;
    master.connect(ac.destination);

    // gentle space: one feedback delay (keeps it musical without a reverb IR)
    const delay = ac.createDelay(0.6);
    delay.delayTime.value = 0.21;
    const fb = ac.createGain(); fb.gain.value = 0.26;
    const wet = ac.createGain(); wet.gain.value = 0.20;
    master.connect(delay); delay.connect(fb); fb.connect(delay);
    delay.connect(wet); wet.connect(ac.destination);

    // 8 simultaneous voices (one per contact, polyphonic)
    const voices = [];
    for (let i = 0; i < 8; i++) {
      const g = ac.createGain(); g.gain.value = 0;
      const filt = ac.createBiquadFilter();
      filt.type = 'lowpass'; filt.frequency.value = 900; filt.Q.value = 1.2;
      const pan = ac.createStereoPanner ? ac.createStereoPanner() : null;
      if (pan) { pan.pan.value = 0; filt.connect(g); g.connect(pan); pan.connect(master); }
      else { filt.connect(g); g.connect(master); }
      const o1 = ac.createOscillator(); o1.type = 'sawtooth';
      const o2 = ac.createOscillator(); o2.type = 'triangle';
      const g2 = ac.createGain(); g2.gain.value = 0.5;     // 2nd partial a bit quieter
      o1.connect(filt); o2.connect(g2); g2.connect(filt);
      o1.start(); o2.start();
      voices.push({ o1, o2, filt, g, pan, note: -1, key: null, t0: 0 });
    }

    // slip "grind": band-passed noise, silent until the friction limit is near
    const noise = ac.createBufferSource();
    noise.buffer = makeNoiseBuffer(ac);
    noise.loop = true;
    const nfilt = ac.createBiquadFilter();
    nfilt.type = 'bandpass'; nfilt.frequency.value = 1900; nfilt.Q.value = 0.9;
    const ng = ac.createGain(); ng.gain.value = 0;
    noise.connect(nfilt); nfilt.connect(ng); ng.connect(master);
    noise.start();

    S.audio = { ac, master, voices, noiseGain: ng };
    return S.audio;
  }

  function updateAudio() {
    if (!S.soundOn || !S.audio) return;
    const ac = S.audio.ac;
    if (ac.state === 'suspended') { ac.resume(); return; }
    const t = ac.currentTime;
    // hard safety: no live frames (USB gone, frozen) -> silence, never a drone
    const fresh = !S.frozen && S.lastMsgAt && (performance.now() - S.lastMsgAt < 400);
    if (!fresh) {
      for (const v of S.audio.voices) {
        if (v.key !== null || v.g.gain.value > 0.001) {
          v.key = null; v.note = -1;
          v.g.gain.setTargetAtTime(0, t, 0.04);
          v.filt.frequency.setTargetAtTime(300, t, 0.06);
        }
      }
      S.audio.noiseGain.gain.setTargetAtTime(0, t, 0.04);
      return;
    }
    const full = Math.max(S.scaleN, 0.3);
    const seen = new Set();

    // one voice per active contact (falls back to the module when the server
    // reports no blobs, e.g. right at contact onset)
    const wants = [];
    S.modules.forEach((m, mi) => {
      const list = (m.contacts && m.contacts.length)
        ? m.contacts
        : (m.sum >= 0.3 ? [{ id: 0, cx: m.centroid ? m.centroid[0] : 0,
                             cy: m.centroid ? m.centroid[1] : 0, fz: m.sum }] : []);
      for (const c of list) {
        const zi = zoneOf(m, c.cy);
        wants.push({
          key: `${mi}:${c.id !== undefined ? c.id : 0}`,
          module: mi, zone: zi, fz: c.fz,
          pan: (c.cx - (m.grid.minx + m.grid.maxx) / 2) / Math.max((m.grid.maxx - m.grid.minx) / 2, 1e-6),
        });
      }
    });

    // assign: keep the same voice for the same contact id, take a free one otherwise
    const used = new Set();
    for (const w of wants) {
      let v = S.audio.voices.find((vv) => vv.key === w.key && !used.has(vv));
      if (!v) v = S.audio.voices.find((vv) => !used.has(vv) && (!vv.key || vv.g.gain.value < 0.02));
      if (!v) v = S.audio.voices.find((vv) => !used.has(vv));
      if (!v) break;
      used.add(v);
      const changed = v.key !== w.key;
      v.key = w.key;
      const f = noteFreq(w.zone, w.module);
      const level = Math.min(1, Math.pow(w.fz / (full * 1.6), 0.65));
      // attack transient: opens the filter and overshoots the gain briefly
      const attack = changed ? 1.5 : 1.0;
      v.o1.frequency.setTargetAtTime(f, t, 0.03);
      v.o2.frequency.setTargetAtTime(f * 2.002, t, 0.03);
      v.filt.frequency.setTargetAtTime(500 + 3200 * level, t, 0.04);
      v.g.gain.setTargetAtTime(Math.min(0.9, level * 0.75 * attack), t, changed ? 0.012 : 0.04);
      if (v.pan) v.pan.pan.setTargetAtTime(Math.max(-1, Math.min(1, w.pan * 0.65 + (w.module ? 0.12 : -0.12))), t, 0.04);
      v.note = w.zone;
    }
    // release the voices that are no longer fed
    for (const v of S.audio.voices) {
      if (used.has(v)) continue;
      if (v.key !== null) {
        v.key = null; v.note = -1;
        v.g.gain.setTargetAtTime(0, t, 0.09);
        v.filt.frequency.setTargetAtTime(400, t, 0.10);
      }
    }

    // slip grind: loudness grows as |Fxy|/Fz approaches and passes mu
    let excess = 0;
    for (const m of S.modules) {
      const r = (m.slip && m.slip.ratio) || 0;
      if ((m.slip && m.slip.normal) > 0.2) excess = Math.max(excess, r - S.muThresh * 0.75);
    }
    S.audio.noiseGain.gain.setTargetAtTime(Math.max(0, Math.min(0.35, excess * 0.5)), t, 0.05);
  }

  /** Note zones drawn on the pad while sonification is on. */
  function drawNoteZones(m, ctx, X, Y) {
    const g = m.grid;
    const lo = g.miny, hi = g.maxy;
    ctx.save();
    ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let z = 1; z < ZONES; z++) {
      const yy = Y(lo + (hi - lo) * z / ZONES);
      ctx.strokeStyle = 'rgba(255,255,255,.10)';
      ctx.setLineDash([2, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      const x0 = X(g.minx) - 6, x1 = X(g.maxx) + 6;
      ctx.moveTo(x0, yy); ctx.lineTo(x1, yy);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    for (let z = 0; z < ZONES; z++) {
      const yy = Y(lo + (hi - lo) * (z + 0.5) / ZONES);
      ctx.fillStyle = 'rgba(255,255,255,.34)';
      ctx.fillText(noteName(z), X(g.maxx) + 10, yy);
    }
    ctx.restore();
  }

  function renderFrame() {
    if (!S.modules.length) return;
    for (const m of S.modules) renderHeat(m);
    renderChart();
    updateDom();
    updateAudio();
  }

  // ------------------------------------------------------------- recording
  async function toggleRecord() {
    const btn = $('btnRecord');
    if (!S.recActive) {
      const j = await (await fetch('/record/start')).json();
      if (j.ok) {
        S.recActive = true;
        btn.classList.add('on');
        btn.textContent = '■ 停止';
        $('dlLink').hidden = true;
        $('csvLink').hidden = true;
      }
    } else {
      const j = await (await fetch('/record/stop')).json();
      S.recActive = false;
      btn.classList.remove('on');
      btn.textContent = '● 记录';
      showSaved(j);
    }
  }

  function showSaved(j) {
    if (!j || !j.ok) { showBanner('未记录到数据'); return; }
    S.lastRec = j;
    const a = $('dlLink');
    a.href = '/record/download?f=' + encodeURIComponent(j.file);
    a.textContent = `npz ${j.size_kb} KB`;
    a.hidden = false;
    const c = $('csvLink');
    c.href = '/record/csv?f=' + encodeURIComponent(j.file);
    c.hidden = false;
    refreshReplayList();
    showBanner(`已保存 ${j.file} · ${j.frames} 帧 · ${j.duration_s}s · ${j.size_kb} KB`);
  }

  async function pollRecord() {
    if (!S.recActive) return;
    try {
      const j = await (await fetch('/record/status')).json();
      if (j.active) {
        S.recFrames = j.frames;
        $('btnRecord').textContent = `■ 停止 (${j.frames})`;
      } else if (j.last) {
        S.recActive = false;
        $('btnRecord').classList.remove('on');
        $('btnRecord').textContent = '● 记录';
        showSaved({ ok: true, ...j.last });
      }
    } catch (e) { /* ignore */ }
  }

  async function refreshReplayList() {
    try {
      const j = await (await fetch('/replay/list')).json();
      const sel = $('replaySel');
      const cur = sel.value;
      sel.innerHTML = '<option value="">回放…</option>' +
        (j.files || []).map((f) =>
          `<option value="${f.file}">${f.file.replace(/^paxini_|\\.npz$/g, '')} · ${f.frames}帧</option>`
        ).join('');
      if (cur) sel.value = cur;
    } catch (e) { /* ignore */ }
  }

  function showBanner(text) {
    const b = $('banner');
    b.textContent = text;
    b.classList.add('on');
    clearTimeout(showBanner._t);
    showBanner._t = setTimeout(() => b.classList.remove('on'), 6000);
  }

  // -------------------------------------------------------------------- SSE
  function connect() {
    const es = new EventSource('/events');
    es.onopen = () => setStatus(true);
    es.onmessage = (ev) => {
      let d;
      try { d = JSON.parse(ev.data); } catch (e) { return; }
      if (d.error) { showBanner('⚠ ' + d.error); setStatus(false, d.error); return; }
      if (d.recording) { showSaved({ ok: true, ...d.recording }); return; }
      setStatus(true, d.rep ? '回放' : '实时');
      applySample(d);
    };
    es.onerror = () => {
      setStatus(false, '连接中断');
      es.close();
      setTimeout(connect, 1000);
    };
  }

  function setStatus(ok, text) {
    $('statusPill').classList.toggle('down', !ok);
    $('statusText').textContent = ok ? (text || '实时') : (text ? '异常' : '离线');
  }

  // ------------------------------------------------------------------- boot
  async function boot() {
    const meta = await (await fetch('/meta')).json();
    S.meta = meta;
    $('deviceLine').textContent =
      `${meta.port} · ${meta.baud} · ${meta.layout.length} 模块 × ${meta.layout.join('/')} 点 · ${meta.payload_bytes} B/帧`;
    buildModuleCards();
    observeCanvas($('chart'));
    observeCanvas($('fpsSpark'));

    // chart backfill
    try {
      const hj = await (await fetch('/history')).json();
      const nowPerf = performance.now();
      let peak = 0;
      for (const s of hj.samples) {
        S.hist.push({ t: nowPerf - (hj.now - s.t), mx: s.mx, mg: s.mg || s.mx, pf: [], pm: [] });
        for (const v of s.mx) if (v > peak) peak = v;
      }
      if (peak > 0 && S.autoScale) S.scaleN = niceCeil(Math.max(1.0, Math.min(30, peak * 1.35)));
      $('scaleVal').textContent = S.scaleN.toFixed(1) + ' N';
    } catch (e) { /* ignore */ }

    // ---- controls
    $('btnZero').onclick = async () => {
      await fetch('/rezero');
      showBanner('已把当前静止状态记为 0（逐点基线扣除）');
    };
    $('btnFreeze').onclick = () => toggleFreeze();
    $('btnRecord').onclick = toggleRecord;
    setInterval(pollRecord, 800);

    document.querySelectorAll('#modeCtl button').forEach((b) => {
      b.onclick = () => setColorMode(b.dataset.mode);
    });
    document.querySelectorAll('#metricCtl button').forEach((b) => {
      b.onclick = () => {
        S.chartMetric = b.dataset.metric;
        document.querySelectorAll('#metricCtl button').forEach((x) => x.classList.toggle('on', x === b));
        S.dirty = true;
      };
    });
    document.querySelectorAll('#winCtl button').forEach((b) => {
      b.onclick = () => setWindow(+b.dataset.win);
    });

    $('autoScale').onchange = (e) => {
      S.autoScale = e.target.checked;
      $('scaleRange').disabled = S.autoScale;
      if (!S.autoScale) S.scaleN = parseFloat($('scaleRange').value);
      updateColorbar(); S.dirty = true;
    };
    $('scaleRange').oninput = (e) => {
      if (!S.autoScale) {
        S.scaleN = parseFloat(e.target.value);
        $('scaleVal').textContent = S.scaleN.toFixed(1) + ' N';
        updateColorbar(); S.dirty = true;
      }
    };
    $('thrRange').oninput = (e) => {
      S.threshold = parseFloat(e.target.value);
      $('thrVal').textContent = S.threshold.toFixed(2) + ' N';
      S.dirty = true;
    };
    $('muRange').oninput = (e) => {
      S.muThresh = parseFloat(e.target.value);
      $('muVal').textContent = S.muThresh.toFixed(2);
      S.modules.forEach((_, i) => {
        const mark = $('muMark-' + i);
        if (mark) mark.style.left = (S.muThresh / 1.5 * 100).toFixed(1) + '%';
      });
    };
    $('showArrows').onchange = (e) => { S.showArrows = e.target.checked; S.dirty = true; };
    $('showDots').onchange = (e) => { S.showDots = e.target.checked; S.dirty = true; };
    $('peakHold').onchange = (e) => {
      S.hold = e.target.checked;
      S.modules.forEach((m) => m.grid.hold.fill(0));
      S.dirty = true;
    };
    $('showTrail').onchange = (e) => { S.showTrail = e.target.checked; S.dirty = true; };
    $('soundOn').onchange = (e) => {
      S.soundOn = e.target.checked;
      if (S.soundOn) {
        const a = ensureAudio();
        if (a && a.ac.state === 'suspended') a.ac.resume();
      } else if (S.audio) {
        S.audio.voices.forEach((v) => v.g.gain.setTargetAtTime(0, S.audio.ac.currentTime, 0.05));
      }
    };
    $('smooth').onchange = (e) => {
      S.smooth = e.target.checked;
      S.modules.forEach((m) => { m.hist.length = 0; });
      S.dirty = true;
    };
    $('btnReplay').onclick = async () => {
      const btn = $('btnReplay');
      if (!S.replaying) {
        const f = $('replaySel').value;
        if (!f) { showBanner('先在下拉框里选一个录制文件'); return; }
        const j = await (await fetch('/replay/start?f=' + encodeURIComponent(f) + '&speed=1')).json();
        if (j.ok) {
          S.replaying = true; btn.classList.add('on'); btn.textContent = '■';
          showBanner(`回放中：${j.file}（${j.frames} 帧，循环）`);
        } else showBanner('回放失败：' + (j.reason || ''));
      } else {
        await fetch('/replay/stop');
        S.replaying = false; btn.classList.remove('on'); btn.textContent = '▶';
        showBanner('回放已停止，恢复实时');
      }
    };
    refreshReplayList();

    // chart interaction
    const chart = $('chart');
    chart.addEventListener('mousemove', onChartMove);
    chart.addEventListener('mouseleave', () => {
      S.hover = null;
      $('tooltip').classList.remove('on');
    });
    chart.addEventListener('wheel', (e) => {
      e.preventDefault();
      const i = WINDOWS.indexOf(S.seriesSec);
      const next = Math.min(WINDOWS.length - 1, Math.max(0, i + (e.deltaY > 0 ? 1 : -1)));
      setWindow(WINDOWS[next]);
    }, { passive: false });

    // keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (e.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === 'z') $('btnZero').click();
      else if (k === 'f') toggleFreeze();
      else if (k === 'r') toggleRecord();
      else if (k === '1') setColorMode('fz');
      else if (k === '2') setColorMode('mag');
      else if (k === '3') setColorMode('fx');
      else if (k === '4') setColorMode('fy');
      else if (k === 'a') { $('showArrows').checked = !$('showArrows').checked; $('showArrows').onchange({ target: $('showArrows') }); }
      else if (k === 'd') { $('showDots').checked = !$('showDots').checked; $('showDots').onchange({ target: $('showDots') }); }
      else if (k === '[') { const i = WINDOWS.indexOf(S.seriesSec); setWindow(WINDOWS[Math.max(0, i - 1)]); }
      else if (k === ']') { const i = WINDOWS.indexOf(S.seriesSec); setWindow(WINDOWS[Math.min(WINDOWS.length - 1, i + 1)]); }
    });

    window.addEventListener('resize', () => { S.layoutDirty = true; S.dirty = true; });

    updateColorbar();
    connect();

    setInterval(updateAudio, 100);

    let lastRender = 0;
    function loop(ts) {
      if (!S.frozen && S.dirty && ts - lastRender >= 30) {
        S.dirty = false;
        lastRender = ts;
        renderFrame();
      }
      requestAnimationFrame(loop);
    }
    renderFrame();
    requestAnimationFrame(loop);

    setInterval(() => {
      const age = S.lastMsgAt ? performance.now() - S.lastMsgAt : Infinity;
      setLink('lk-age', isFinite(age) ? `${age.toFixed(0)} ms` : '–', age < 200 ? 'good' : age < 800 ? '' : 'bad');
      const stale = !isFinite(age) || age > 1200;
      document.body.classList.toggle('stale', stale);
      if (isFinite(age) && age > 1500) setStatus(false, '超时');
    }, 500);
  }

  function toggleFreeze() {
    S.frozen = !S.frozen;
    $('btnFreeze').classList.toggle('on', S.frozen);
    $('btnFreeze').textContent = S.frozen ? '继续' : '冻结';
    if (S.frozen) {
      S.frozenAt = performance.now();
      showBanner('画面已冻结（数据仍在后台接收）');
    } else {
      S.frozenAt = null;
      S.dirty = true;
      showBanner('已恢复实时');
    }
  }

  window.__paxini = S;   // read-only debug handle
  boot().catch((e) => showBanner('初始化失败: ' + e.message));
})();
