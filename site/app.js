// The website's pictures. Data: data/*.json, made by site/tools/ from one real run. No libraries.
{
const $ = id => document.getElementById(id);
const C = 340;                                               // speed of sound, m/s
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const css = name => {                                        // a colour variable, resolved for the current theme
  const probe = document.createElement('i');
  probe.style.color = `var(${name})`;
  document.body.append(probe);
  const c = getComputedStyle(probe).color;
  probe.remove();
  return c;
};
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const onTheme = f => {
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', f);
  new MutationObserver(f).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
};
const fitCanvas = cv => {                                    // the canvas at the screen's own resolution
  const r = cv.getBoundingClientRect(), k = devicePixelRatio || 1;
  const w = Math.round(r.width * k), h = Math.round(r.height * k);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const g = cv.getContext('2d');
  g.setTransform(k, 0, 0, k, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  return [g, r.width, r.height];
};
const load = async f => {
  const r = await fetch(`data/${f}`);
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return r.json();
};

// ---- the hour: labels and minutes
$('notes').innerHTML = [[1408, 'A third plane', 'at 23:28, faint'], [2155.7, 'Plane 1', 'at 35:56'],
  [3078.6, 'Plane 2', 'at 51:19']]
  .map(([t, a, b]) => `<div class="note" style="left:${t / 36}%"><b>${a}</b>${b}</div>`).join('');
$('ticks').innerHTML = [0, 10, 20, 30, 40, 50, 60].map(m => `<span style="left:${m / .6}%">${m} min</span>`).join('');

{ const box = $('ticks').closest('.scroll'); box.scrollLeft = box.scrollWidth * .6 - 34; }     // on a phone: planes 1 and 2

// ---- test runs, one box for each recording
const runs = (id, groups) => {
  $(id).innerHTML = `<div class="boxes" aria-hidden="true">${groups.map(([n, kind]) => `<i class="${kind}"></i>`.repeat(n)).join('')}</div><p class="key">${
    groups.map(([n, kind, text]) => `<span><i class="${kind}" aria-hidden="true"></i>${n} ${text}</span>`).join('')}</p>`;
};
runs('given', [[5, 'on', 'located, all right'], [6, 'half', 'ambiguous'], [9, '', 'no answer']]);
runs('blind', [[1, 'on', 'located, right'], [1, 'off', 'located, wrong'], [4, 'half', 'ambiguous, none right'], [4, '', 'no answer']]);

// ---- copy buttons
for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($(b.dataset.copy).textContent); b.textContent = 'Copied'; }
  catch { getSelection().selectAllChildren($(b.dataset.copy)); b.textContent = 'Selected'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1800);
});

// ---- the US map: what each step leaves
const usMap = (us, day) => {
  $('usline').innerHTML = `<path d="${us.outline}" stroke-width="1.4" opacity=".9"/><path d="${us.states}" stroke-width=".7" opacity=".35"/>`;
  const kept = day.pairs.filter(p => p[2]), last = day.top.filter(t => t.final).sort((a, b) => a.km - b.km);
  const steps = [
    [day.aircraft, 'aircraft seen over the US that day'],
    [day.pairs.length, 'spots where two of them fit both curves'],
    [kept.length, 'left without spots where a plane passed but none is heard'],
    [day.top.length, 'best matches with both curves worked out in full'],
    [last.length, last.length > 1 ? 'also have a third plane at the right moment. One is right'
      : 'also has a third plane at the right moment'],
  ];
  $('steps').innerHTML = steps.map(([n, t], i) =>
    `<li><button type="button" id="step${i}"><b>${n.toLocaleString('en-US')}</b><span>${t}</span></button></li>`).join('');
  let at = 0, from = 0, mix = 1, timer = 0;
  const shown = (p, s) => s === 1 || (s === 2 && p[2]) ? 1 : s > 2 ? .13 * p[2] : 0;
  const draw = () => {
    const [g, w] = fitCanvas($('dots')), k = w / 975, small = w < 500;
    for (const p of day.pairs) {
      const a = shown(p, from) * (1 - mix) + shown(p, at) * mix;
      if (a < .02) continue;
      g.globalAlpha = a * .85;
      g.fillStyle = '#fff';
      g.beginPath();
      g.arc(p[0] * k, p[1] * k, Math.max(1.3, 2.1 * k), 0, 7);
      g.fill();
    }
    const hot = css('--pink');
    const ring = (t, r, fill) => {
      g.beginPath();
      g.arc(t.x * k, t.y * k, r, 0, 7);
      g.strokeStyle = g.fillStyle = hot;
      g.lineWidth = 2;
      if (fill) g.fill(); else g.stroke();
    };
    g.globalAlpha = at > 2 ? mix : 1 - mix;
    if (Math.max(at, from) > 2) for (const t of day.top) if (at === 3 || !t.final) {
      g.globalAlpha = at === 3 ? mix : from >= 3 ? 1 - mix : 0;
      ring(t, small ? 3.5 : 5, true);
    }
    if (at === 4) { g.globalAlpha = mix; for (const t of last) ring(t, small ? 3.5 : 5, true); ring(last[0], small ? 10 : 13); }
  };
  const show = i => {
    if (i !== at) { from = at; at = i; mix = 0; }
    steps.forEach((_, j) => $(`step${j}`).toggleAttribute('aria-current', j === i));
    $('tracks').style.opacity = i ? .16 : .95;
    const f = $('found');
    f.hidden = i !== 4;
    f.style.left = `${last[0].x / 9.75 + 1}%`;
    f.style.top = `${last[0].y / 6.1 + 2}%`;
    const t0 = performance.now(), step = now => {
      mix = calm.matches ? 1 : Math.min(1, (now - t0) / 600);
      draw();
      if (mix < 1 && at === i) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  const stop = () => { clearTimeout(timer); timer = 0; $('play').textContent = 'Play the search'; };
  const play = i => {
    show(i);
    timer = i < 4 ? setTimeout(() => play(i + 1), 2600) : 0;
    $('play').textContent = timer ? 'Stop' : 'Play the search';
  };
  steps.forEach((_, i) => $(`step${i}`).addEventListener('click', () => { stop(); show(i); }));
  $('play').addEventListener('click', () => timer ? stop() : play(0));
  new ResizeObserver(draw).observe($('us'));
  if (calm.matches) show(4); else play(0);
};

// ---- find the microphone
const lab = d => {
  const [x0, y0, x1, y1] = d.box, planes = d.planes;
  const pin = {x: -14000, y: 9000};
  let heat = 'none', grids = null;

  for (const p of planes) {                                  // the flight every 2 s
    p.path = [];
    for (let i = 0, t = p.track[0][0]; t < p.track.at(-1)[0]; t += 2) {
      while (p.track[i + 1][0] < t) i++;
      const a = p.track[i], b = p.track[i + 1], u = (t - a[0]) / (b[0] - a[0]);
      p.path.push([t, a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), a[3] + u * (b[3] - a[3])]);
    }
  }
  // What a microphone at (x, y) hears: for each moment the sound left the plane, when it arrives and how its pitch is
  // shifted. The plane's own pitch isn't known, so it is the one that suits the measured dots best (a median).
  const listen = (p, x, y) => {
    const t = [], g = [];
    let r0 = 0;
    p.path.forEach(([s, a, b, h], i) => {
      const r = Math.hypot(a - x, b - y, h - 5);
      if (i) { t.push(s - 1 + (r + r0) / 2 / C); g.push(1 / (1 + (r - r0) / 2 / C)); }
      r0 = r;
    });
    let i = 0;
    const at = p.heard.map(([s]) => {
      while (i < t.length - 2 && t[i + 1] < s) i++;
      return g[i] + (g[i + 1] - g[i]) * Math.min(1, Math.max(0, (s - t[i]) / (t[i + 1] - t[i])));
    });
    const middle = v => v.sort((a, b) => a - b)[v.length >> 1];
    const f0 = middle(p.heard.map(([, f], j) => f / at[j]));
    return {t, g, f0, miss: middle(p.heard.map(([, f], j) => Math.abs(f - f0 * at[j])))};
  };

  const cv = $('map'), GX = 96, GY = 69;
  const layer = document.createElement('canvas');
  layer.width = GX; layer.height = GY;
  const paintHeat = () => {
    grids ||= planes.map(p => Float32Array.from({length: GX * GY}, (_, i) =>
      listen(p, x0 + (i % GX + .5) / GX * (x1 - x0), y1 - (Math.floor(i / GX) + .5) / GY * (y1 - y0)).miss));
    const [r, g, b] = css('--mag').match(/[\d.]+/g).map(Number), g2 = layer.getContext('2d'), im = g2.createImageData(GX, GY);
    for (let i = 0; i < GX * GY; i++) {
      const m = heat === 'both' ? Math.hypot(grids[0][i], grids[1][i]) : grids[+heat][i];
      im.data.set([r, g, b, 235 * Math.exp(-((m / 2.6) ** 2))], i * 4);
    }
    g2.putImageData(im, 0, 0);
  };
  const map = () => {
    const [g, w, h] = fitCanvas(cv), X = x => (x - x0) / (x1 - x0) * w, Y = y => (y1 - y) / (y1 - y0) * h, small = w < 500;
    const sea = css('--sea'), ink = css('--ink'), mag = css('--mag'), plot = css('--plot'), land = css('--land');
    g.fillStyle = sea;
    g.fillRect(0, 0, w, h);
    g.fillStyle = land;
    g.beginPath();
    for (const ring of d.land) { ring.forEach(([x, y], i) => i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))); g.closePath(); }
    g.fill();
    g.strokeStyle = plot; g.lineWidth = .8; g.globalAlpha = .6; g.stroke(); g.globalAlpha = 1;
    if (heat !== 'none') { g.imageSmoothingEnabled = true; g.drawImage(layer, 0, 0, w, h); }
    g.font = `${small ? 11 : 13}px B612, Verdana, sans-serif`;
    g.fillStyle = ink; g.globalAlpha = .75;
    g.textAlign = 'center';
    g.fillText('Connecticut', X(-9500), Y(18200)); if (w > 300) g.fillText('Long Island Sound', X(small ? 14900 : 16500), Y(small ? 11400 : 9000)); g.fillText('Long Island', X(-3000), Y(-15500));
    g.globalAlpha = 1;
    planes.forEach((p, n) => {
      g.strokeStyle = plot; g.lineWidth = 2;
      g.beginPath();
      p.path.forEach(([, x, y], i) => i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)));
      g.stroke();
      let best = 1;
      p.path.forEach(([, x, y], i) => { if (i < p.path.length - 1 && Math.hypot(x - pin.x, y - pin.y) < Math.hypot(p.path[best][1] - pin.x, p.path[best][2] - pin.y)) best = i || 1; });
      const [, x, y] = p.path[best], [, u, v] = p.path[best + 1] || p.path[best - 1];
      g.strokeStyle = mag; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(X(pin.x), Y(pin.y)); g.lineTo(X(x), Y(y)); g.stroke();
      g.save();                                              // the plane where it is closest to the pin
      g.translate(X(x), Y(y));
      g.rotate(Math.atan2(u - x, v - y));
      g.fillStyle = plot; g.strokeStyle = land; g.lineWidth = 1;
      g.beginPath();
      for (const [a, b] of [[0, -13], [2.4, -8], [2.4, -4], [14, 0], [14, 3], [2.2, 2], [1.6, 8], [6, 11], [6, 13], [0, 12], [-6, 13], [-6, 11], [-1.6, 8], [-2.2, 2], [-14, 3], [-14, 0], [-2.4, -4], [-2.4, -8]]) g.lineTo(a, b);
      g.closePath(); g.fill(); g.stroke();
      g.restore();
      const [, a, b] = p.path[Math.round(p.path.length * [.05, .2][n])];
      g.font = '700 14px B612, Verdana, sans-serif'; g.fillStyle = ink; g.textAlign = small && !n ? 'right' : 'left';
      g.fillText(`Plane ${n + 1}`, small && !n ? Math.max(58, X(a)) : X(a) + 14, Y(b) + (n ? 4 : small ? -12 : 14));
    });
    const px = X(pin.x), py = Y(pin.y);                      // the microphone
    g.fillStyle = mag; g.strokeStyle = land; g.lineWidth = 2;
    g.beginPath(); g.moveTo(px, py); g.bezierCurveTo(px - 5, py - 11, px - 12, py - 16, px - 12, py - 24);
    g.arc(px, py - 24, 12, Math.PI, 0); g.bezierCurveTo(px + 12, py - 16, px + 5, py - 11, px, py); g.fill(); g.stroke();
    g.fillStyle = land; g.beginPath(); g.arc(px, py - 24, 4.5, 0, 7); g.fill();
    const km = w / (x1 - x0) * 10000;                        // scale
    g.fillStyle = ink; g.fillRect(14, h - 16, km, 3); g.font = '13px B612, Verdana, sans-serif'; g.textAlign = 'left'; g.fillText('10 km', 14, h - 22);
  };

  const F0 = 70, F1 = 200;
  const chart = (p, n, now) => {
    const svg = $(`c${n}`), w = svg.clientWidth, h = svg.clientHeight, L = 34, B = 20;
    const t0 = p.heard[0][0] - 8, t1 = p.heard.at(-1)[0] + 8;
    const X = t => L + (t - t0) / (t1 - t0) * (w - L - 4), Y = f => 6 + (F1 - f) / (F1 - F0) * (h - B - 8);
    p.scale = {X, t0, t1, L, w, h};
    const line = now.t.map((t, i) => [t, now.g[i] * now.f0]).filter(([t, f]) => t >= t0 && t <= t1 && f > F0 && f < F1);
    const mins = [...Array(5)].map((_, i) => (Math.ceil(t0 / 60) + i) * 60).filter(t => t < t1 - 6);
    svg.innerHTML = [80, 120, 160, 200].map(f => `<path d="M${L} ${Y(f)}H${w}" stroke="var(--line)"/><text x="${L - 6}" y="${Y(f) + 4.5}" text-anchor="end">${f}</text>`).join('')
      + mins.map(t => `<text x="${X(t)}" y="${h - 3}" text-anchor="middle">${clock(t)}</text>`).join('')
      + p.heard.map(([t, f]) => `<circle cx="${X(t).toFixed(1)}" cy="${Y(f).toFixed(1)}" r="2.2" fill="var(--plot)"/>`).join('')
      + `<path d="M${line.map(([t, f]) => `${X(t).toFixed(1)} ${Y(f).toFixed(1)}`).join('L')}" fill="none" stroke="var(--mag)" stroke-width="2.5"/>`
      + (n ? '' : `<text x="${w - 2}" y="${Y(186)}" text-anchor="end">Hz · dots: recording, line: this spot</text>`)
      + `<g id="tip${n}"></g>`;
  };
  const update = () => {
    const now = planes.map(p => listen(p, pin.x, pin.y));
    map();
    planes.forEach((p, n) => {
      p.now = now[n];
      chart(p, n, now[n]);
      $(`miss${n}`).textContent = `off by ${now[n].miss.toFixed(1)} Hz`;
    });
    const [a, b] = now.map(v => v.miss < 1), away = Math.hypot(pin.x, pin.y);
    $('verdict').textContent = a && b ? `Both fit. You are ${away < 100 ? 'less than 100\u00a0m' : `${(away / 1000).toFixed(1)}\u00a0km`} from the real microphone.`
      : a ? 'Plane 1 fits here, plane 2 does not.' : b ? 'Plane 2 fits here, plane 1 does not.' : 'Neither plane fits here.';
  };
  let queued = false;
  const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; update(); }); } };
  const move = (x, y) => { pin.x = Math.min(x1, Math.max(x0, x)); pin.y = Math.min(y1, Math.max(y0, y)); later(); };
  let held = [0, 0], dragging = false;                       // held: from the pin's tip to the finger that holds it
  const point = e => {
    const r = cv.getBoundingClientRect();
    move(x0 + (e.clientX - held[0] - r.left) / r.width * (x1 - x0), y1 - (e.clientY - held[1] - r.top) / r.height * (y1 - y0));
  };
  const reach = e => {
    const r = cv.getBoundingClientRect();
    return [e.clientX - r.left - (pin.x - x0) / (x1 - x0) * r.width, e.clientY - r.top - (y1 - pin.y) / (y1 - y0) * r.height];
  };
  const onPin = e => { const [x, y] = reach(e); return Math.hypot(x, y + 16) < 40; };
  // A finger on the pin drags it. Anywhere else a tap moves the pin, and a swipe scrolls the page.
  cv.addEventListener('touchstart', e => { if (e.touches.length === 1 && onPin(e.touches[0])) e.preventDefault(); }, {passive: false});
  cv.addEventListener('pointerdown', e => {
    const finger = e.pointerType === 'touch';
    if (finger && !onPin(e)) return;
    held = finger ? reach(e) : [0, 0];
    dragging = true;
    cv.setPointerCapture(e.pointerId);
    point(e);
  });
  cv.addEventListener('click', e => { if (e.pointerType === 'touch') { held = [0, 0]; point(e); } });
  cv.addEventListener('pointermove', e => { if (dragging) point(e); });
  for (const end of ['pointerup', 'pointercancel']) cv.addEventListener(end, () => { dragging = false; });
  cv.addEventListener('keydown', e => {
    const to = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key];
    if (!to) return;
    e.preventDefault();
    const m = e.shiftKey ? 2000 : 200;
    move(pin.x + to[0] * m, pin.y + to[1] * m);
  });
  const why = {none: '', 0: 'Plane 1 alone leaves a strip of possible places.', 1: 'Plane 2 alone leaves two places, one on each side of its path.',
    both: 'Only one place fits both.'};
  $('heat').addEventListener('change', e => {
    heat = e.target.value;
    $('why').textContent = why[heat];
    if (heat !== 'none') paintHeat();
    later();
  });
  $('answer').addEventListener('click', () => {
    const from = {...pin}, t0 = performance.now(), step = now => {
      const u = calm.matches ? 1 : Math.min(1, (now - t0) / 900), k = 1 - (1 - u) ** 3;
      move(from.x * (1 - k), from.y * (1 - k));
      if (u < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
  planes.forEach((p, n) => {                                 // reading a chart: the time, the dot and the line
    const svg = $(`c${n}`);
    svg.addEventListener('pointermove', e => {
      const {X, t0, t1, L, w, h} = p.scale, t = t0 + (e.clientX - svg.getBoundingClientRect().left - L) / (w - L - 4) * (t1 - t0);
      const dot = p.heard.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a);
      const i = Math.max(1, p.now.t.findIndex(v => v > dot[0])), x = X(dot[0]), right = x > w / 2;
      $(`tip${n}`).innerHTML = `<path d="M${x} 6V${h - 20}" stroke="var(--soft)"/><text x="${x + (right ? -7 : 7)}" y="${right ? 44 : h - 34}" text-anchor="${right ? 'end' : 'start'}" style="fill:var(--ink)">${clock(dot[0])}: heard ${dot[1].toFixed(0)}, line ${(p.now.g[i] * p.now.f0).toFixed(0)} Hz</text>`;
    });
    svg.addEventListener('pointerleave', () => { $(`tip${n}`).innerHTML = ''; });
  });

  let audio, playing;
  const iphone = navigator.maxTouchPoints > 0 && /iPhone|iPad|iPod|Macintosh/.test(navigator.userAgent);
  planes.forEach((p, n) => $(`hear${n}`).addEventListener('click', () => {
    if (navigator.audioSession) navigator.audioSession.type = 'playback';     // media, so an iPhone on silent plays it too
    $('mute').hidden = !iphone;                              // older ones still stay silent
    audio ||= new (window.AudioContext || window.webkitAudioContext)();
    audio.resume();
    playing?.stop();
    const {t, g, f0} = p.now, a = p.heard[0][0], b = p.heard.at(-1)[0], secs = (b - a) / 25, N = 200;
    const f = Float32Array.from({length: N}, (_, i) => {
      const s = a + (b - a) * i / (N - 1), j = Math.max(1, t.findIndex(v => v > s));
      return 2 * f0 * g[j];
    });
    const osc = audio.createOscillator(), low = audio.createBiquadFilter(), vol = audio.createGain(), at = audio.currentTime + .05;
    osc.type = 'sawtooth';
    low.frequency.value = 1100;
    osc.frequency.setValueCurveAtTime(f, at, secs);
    vol.gain.setValueCurveAtTime(Float32Array.from({length: N}, (_, i) => .02 + .16 * Math.sin(Math.PI * i / (N - 1)) ** 2), at, secs);
    vol.gain.setValueAtTime(0, at + secs + .01);
    osc.connect(low).connect(vol).connect(audio.destination);
    osc.start(at);
    osc.stop(at + secs + .05);
    osc.onended = () => { if (playing === osc) audio.suspend(); };     // gives the phone's sound back to other apps
    playing = osc;
  }));
  new ResizeObserver(later).observe($('land'));
  onTheme(() => { if (heat !== 'none') paintHeat(); later(); });
  document.fonts?.ready.then(later);
};

load('local.json').then(lab).catch(e => { $('verdict').textContent = `The map could not load (${e.message}). Reload to try again.`; });
Promise.all([load('us.json'), load('day.json')]).then(([us, day]) => usMap(us, day))
  .catch(e => { $('uscap').textContent = `The US map could not load (${e.message}). Reload to try again.`; });
}
