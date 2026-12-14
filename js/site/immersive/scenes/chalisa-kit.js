/*
 * Shared pieces for the set pieces of "Hanuman Chalisa" (chalisa-portrait.js,
 * chalisa-lanka.js, chalisa-praise.js, chalisa-sun.js, chalisa-refuge.js,
 * chalisa-glory.js, chalisa-home.js): canvas textures, and
 * a stage that adds figures of light and comets to the world and keeps them
 * in step with the camera.
 */
import { THREE, softSprite } from '../kit.js';
import { lightFigure } from '../figures.js';

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

// ── Textures drawn on a canvas ──────────────────────────────────────────
export function canvasTex(size, draw) {
  var c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d'), size);
  var t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
// A bright ring that thins at its edges.
export function ringTex() {
  return canvasTex(128, function (x, s) {
    var g = x.createRadialGradient(64, 64, 0, 64, 64, 64);
    g.addColorStop(0, 'rgba(255,220,150,0)'); g.addColorStop(0.72, 'rgba(255,220,150,0)');
    g.addColorStop(0.86, 'rgba(255,236,190,1)'); g.addColorStop(1, 'rgba(255,200,120,0)');
    x.fillStyle = g; x.fillRect(0, 0, s, s);
  });
}
// A four-pointed glint.
export function starTex() {
  return canvasTex(128, function (x) {
    x.translate(64, 64);
    var g = x.createRadialGradient(0, 0, 0, 0, 0, 26);
    g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(1, 'rgba(255,230,170,0)');
    x.fillStyle = g; x.beginPath(); x.arc(0, 0, 26, 0, Math.PI * 2); x.fill();
    for (var k = 0; k < 4; k++) {
      x.rotate(Math.PI / 2);
      var l = x.createLinearGradient(0, 0, 62, 0);
      l.addColorStop(0, 'rgba(255,250,230,1)'); l.addColorStop(1, 'rgba(255,220,150,0)');
      x.fillStyle = l; x.beginPath(); x.moveTo(0, -4); x.lineTo(62, 0); x.lineTo(0, 4); x.fill();
    }
  });
}
// Rays fanning out from a bright centre.
export function raysTex() {
  return canvasTex(256, function (x) {
    x.translate(128, 128);
    for (var k = 0; k < 28; k++) {
      x.rotate(Math.PI * 2 / 28);
      var w = k % 2 ? 0.045 : 0.075, l = x.createLinearGradient(0, 0, 128, 0);
      l.addColorStop(0, 'rgba(255,230,170,0.9)'); l.addColorStop(1, 'rgba(255,170,80,0)');
      x.fillStyle = l; x.beginPath(); x.moveTo(0, 0); x.lineTo(128, -128 * w); x.lineTo(128, 128 * w); x.fill();
    }
  });
}

// A letter of the alphabet in gold, glowing.
export function glyphTex(ch) {
  var t = canvasTex(128, function () {});
  function draw() {
    var x = t.image.getContext('2d');
    x.clearRect(0, 0, 128, 128);
    x.font = '600 ' + (ch.length > 1 ? 58 : 76) + 'px "Noto Serif Devanagari", "Kohinoor Devanagari", "Mangal", serif';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.shadowColor = 'rgba(255,170,60,1)'; x.shadowBlur = 16;
    x.fillStyle = '#ffe6a8';
    x.fillText(ch, 64, 70);
    x.fillText(ch, 64, 70);
    t.needsUpdate = true;
  }
  draw();
  if (document.fonts && document.fonts.load) document.fonts.load('600 76px "Noto Serif Devanagari"', ch).then(draw, function () {});
  return t;
}

// A word in gold on a wide canvas, redrawn once the Devanagari font loads.
export function wordTex(word, W, Hh, px) {
  var c = document.createElement('canvas');
  c.width = W; c.height = Hh;
  var t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  function draw() {
    var x = c.getContext('2d');
    x.clearRect(0, 0, W, Hh);
    x.font = '600 ' + px + 'px "Noto Serif Devanagari", "Kohinoor Devanagari", "Mangal", serif';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.shadowColor = 'rgba(255,170,60,1)'; x.shadowBlur = px * 0.22;
    x.fillStyle = '#ffe6a8';
    x.fillText(word, W / 2, Hh * 0.56);
    x.fillText(word, W / 2, Hh * 0.56);
    t.needsUpdate = true;
  }
  draw();
  if (document.fonts && document.fonts.load) document.fonts.load('600 ' + px + 'px "Noto Serif Devanagari"', word).then(draw, function () {});
  return t;
}
export function additive(o) {
  return Object.assign({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }, o);
}
// Turn obj about y so its +z faces pos.
export function facing(obj, pos) { obj.rotation.y = Math.atan2(pos.x - obj.position.x, pos.z - obj.position.z); }

// ── A stage ─────────────────────────────────────────────────────────────
// fig(parts, o, parent, order): a figure of light (../figures.js), added
// hidden; comet(color, n, size): see below; update(time, camera, H) keeps
// every figure's point size true to the screen.
export function stage(world, r) {
  var figs = [], dotTex = softSprite('rgba(255,255,255,1)', 'rgba(255,255,255,0)');
  function fig(parts, o, parent, order) {
    var lf = lightFigure(parts, Object.assign({ rng: r }, o));
    (parent || world).add(lf.group);
    lf.group.traverse(function (m) { m.renderOrder = order || 11; });
    lf.set(0);
    figs.push(lf);
    return lf;
  }
  // A comet: a bright head with a fading tail along a curve from a to b,
  // the same size on screen near or far (size in pixels).
  function comet(color, n, size) {
    var pos = new Float32Array(n * 3), col = new Float32Array(n * 4), geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 4));
    var pts = new THREE.Points(geo, new THREE.PointsMaterial(additive({ size: size * Math.min(window.devicePixelRatio || 1, 2), sizeAttenuation: false,
                                                                         map: dotTex, vertexColors: true })));
    pts.frustumCulled = false;
    pts.renderOrder = 12;
    world.add(pts);
    var c = new THREE.Color(color), q = new THREE.Vector3();
    return function (a, ctl, b, t, alpha, tail) {
      pts.visible = alpha > 0.001 && t > 0.001 && t < 1 + tail;
      if (!pts.visible) return;
      for (var k = 0; k < n; k++) {
        // Eased out: it leaves the far end fast and slows as it nears, so it
        // moves evenly on screen however deep the path runs.
        var s = t - k / n * tail, ok = s >= 0 && s <= 1 ? 1 : 0, sc = 1 - Math.pow(1 - clamp(s, 0, 1), 3), w = 1 - k / n;
        q.copy(a).multiplyScalar((1 - sc) * (1 - sc)).addScaledVector(ctl, 2 * sc * (1 - sc)).addScaledVector(b, sc * sc);
        pos[k * 3] = q.x; pos[k * 3 + 1] = q.y; pos[k * 3 + 2] = q.z;
        col[k * 4] = c.r * 1.5; col[k * 4 + 1] = c.g * 1.5; col[k * 4 + 2] = c.b * 1.5; col[k * 4 + 3] = ok * w * w * alpha;
      }
      geo.attributes.position.needsUpdate = true;
      geo.attributes.color.needsUpdate = true;
    };
  }
  return {
    fig: fig, comet: comet, dotTex: dotTex, figs: figs,
    update: function (time, camera, H) { figs.forEach(function (lf) { lf.update(time, camera, H); }); }
  };
}
