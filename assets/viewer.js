// Minimal equirectangular panorama viewer (no dependencies) + table-of-contents highlighting.
(function () {
  const el = document.getElementById('viewer');
  if (el) initViewer(el);

  function initViewer(root) {
    const canvas = root.querySelector('canvas');
    const ctx = canvas.getContext('2d');
    const img = new Image();
    let src = null, SW = 0, SH = 0;
    let yaw = 0.35, pitch = 0, fov = 95 * Math.PI / 180;
    let W = 0, H = 0, out = null, rays = null, pending = false;

    img.onload = () => {
      // Cap the sampled texture size to keep memory and per-frame cost low.
      SW = Math.min(img.naturalWidth, 2048); SH = Math.round(SW / 2);
      const c = document.createElement('canvas'); c.width = SW; c.height = SH;
      const cx = c.getContext('2d'); cx.drawImage(img, 0, 0, SW, SH);
      try { src = cx.getImageData(0, 0, SW, SH).data; }
      catch (e) {
        // Opened from disk (file://): the browser blocks reading the pixels, so show the flat panorama instead.
        const flat = document.createElement('img');
        flat.src = img.src; flat.alt = root.getAttribute('aria-label') || '';
        root.replaceWith(flat);
        return;
      }
      resize();
    };
    img.src = root.dataset.src;

    function resize() {
      const r = root.getBoundingClientRect();
      const scale = Math.min(window.devicePixelRatio || 1, 1.5);
      W = Math.max(64, Math.round(r.width * scale * 0.75));
      H = Math.max(32, Math.round(r.height * scale * 0.75));
      canvas.width = W; canvas.height = H;
      out = ctx.createImageData(W, H);
      buildRays();
      draw();
    }

    function buildRays() {
      // Camera-space ray directions for the current fov (x right, y up, z forward).
      rays = new Float32Array(W * H * 3);
      const f = (W / 2) / Math.tan(fov / 2);
      let k = 0;
      for (let j = 0; j < H; j++) {
        for (let i = 0; i < W; i++) {
          const x = i - W / 2 + 0.5, y = -(j - H / 2 + 0.5), z = f;
          const n = 1 / Math.hypot(x, y, z);
          rays[k++] = x * n; rays[k++] = y * n; rays[k++] = z * n;
        }
      }
    }

    function draw() {
      pending = false;
      if (!src || !rays) return;
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      const d = out.data, TWO_PI = 2 * Math.PI;
      for (let p = 0, k = 0, o = 0; p < W * H; p++, k += 3, o += 4) {
        const x = rays[k], y = rays[k + 1], z = rays[k + 2];
        // pitch about x, then yaw about y
        const y1 = y * cp + z * sp, z1 = -y * sp + z * cp;
        const x2 = x * cy + z1 * sy, z2 = -x * sy + z1 * cy;
        const lon = Math.atan2(x2, z2), lat = Math.asin(y1 < -1 ? -1 : y1 > 1 ? 1 : y1);
        let u = ((lon / TWO_PI + 0.5) * SW) | 0, v = ((0.5 - lat / Math.PI) * SH) | 0;
        if (u >= SW) u -= SW; if (u < 0) u += SW; if (v >= SH) v = SH - 1; if (v < 0) v = 0;
        const s = (v * SW + u) * 4;
        d[o] = src[s]; d[o + 1] = src[s + 1]; d[o + 2] = src[s + 2]; d[o + 3] = 255;
      }
      ctx.putImageData(out, 0, 0);
    }
    function request() { if (!pending) { pending = true; requestAnimationFrame(draw); } }
    function clampPitch() { pitch = Math.max(-1.45, Math.min(1.45, pitch)); }
    function setFov(v) { fov = Math.max(50, Math.min(120, v)) * Math.PI / 180; buildRays(); request(); }

    let drag = null;
    root.addEventListener('pointerdown', e => {
      if (e.target.closest('button')) return;
      drag = { x: e.clientX, y: e.clientY, yaw, pitch };
      root.setPointerCapture(e.pointerId); root.classList.add('dragging', 'used');
    });
    root.addEventListener('pointermove', e => {
      if (!drag) return;
      const k = fov / root.clientWidth;
      yaw = drag.yaw - (e.clientX - drag.x) * k;
      pitch = drag.pitch + (e.clientY - drag.y) * k;
      clampPitch(); request();
    });
    const end = () => { drag = null; root.classList.remove('dragging'); };
    root.addEventListener('pointerup', end);
    root.addEventListener('pointercancel', end);
    root.querySelectorAll('[data-zoom]').forEach(button => {
      button.addEventListener('click', () => setFov(fov * 180 / Math.PI + Number(button.dataset.zoom)));
    });
    root.addEventListener('keydown', e => {
      if (e.target !== root) return;
      const step = 0.08, map = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
      if (map[e.key]) { yaw += map[e.key][0]; pitch += map[e.key][1]; clampPitch(); request(); e.preventDefault(); root.classList.add('used'); }
      else if (e.key === '+' || e.key === '=') setFov(fov * 180 / Math.PI - 5);
      else if (e.key === '-') setFov(fov * 180 / Math.PI + 5);
    });
    let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() => src && resize(), 150); });
  }

  // Highlight the current section in the table of contents.
  const links = Array.from(document.querySelectorAll('.toc a'));
  const byId = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(en => {
        if (en.isIntersecting) {
          links.forEach(a => a.classList.remove('active'));
          const a = byId.get(en.target.id); if (a) a.classList.add('active');
        }
      });
    }, { rootMargin: '-20% 0px -70% 0px' });
    document.querySelectorAll('main section[id], main details[id], main h3[id]').forEach(s => io.observe(s));
  }
})();
