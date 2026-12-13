/*
 * "Hanuman Chalisa", chaupais 2 to 8 (panels 3 to 9): a portrait of Hanuman
 * standing in light at the cliff edge as the night ends. Each line stages
 * what it says, and the camera moves round him from shot to shot.
 *
 * 2  राम दूत: Ram in the sky over the sea sends a spark of light into his
 *    chest. अंजनि-पुत्र पवनसुत: his mother Anjani in the sky, the infant
 *    Hanuman in her arms; ribbons of wind round him.
 * 3  बजरंगी: lightning runs over his body. कुमति निवार सुमति के संगी: dark
 *    thoughts drift in; a pulse from him turns them to gold sparks that stay.
 * 4  कंचन बरन: a band of shine climbs him and he turns deep gold.
 *    कानन कुंडल कुंचित केसा: earrings and curls form (a close-up).
 * 5  हाथ बज्र औ ध्वजा: the mace flashes and a saffron banner forms in his
 *    left hand. काँधे मूँज जनेऊ: the sacred thread draws itself across him.
 * 6  संकर सुवन: Shiva's trident, damaru and crescent in the sky send a
 *    stream of light into him. केसरीनंदन: his father Kesari beside him.
 *    जग बंदन: rays from him, and lamps lit across the land and the sea.
 * 7  बिद्यावान: a ring of letters round his head. राम काज करिबे को आतुर:
 *    he turns to the sea and a golden path runs out to Lanka.
 * 8  प्रभु चरित्र सुनिबे को रसिया: the story circles him: the bow, the
 *    padukas, the golden deer, the ring, the bridge, the crown.
 *    राम लखन सीता मन बसिया: a window opens in his chest, and in it Ram,
 *    Lakshman and Sita.
 *
 * chalisa.js owns Hanuman himself (his rig, body and right arm); this adds
 * everything else here and drives it from its own tracks.
 */
import { THREE, softSprite, merge } from '../kit.js';
import { lightFigure, ram, anjani, kesari, sita, lakshman, shivaEmblem, hanumanBody, hanumanArm, hanumanAdorn,
         BANNER_WAVE, JANEU, RAM_HAND, samplePoints } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);

// ── Shots: where the camera stands, and where it looks so the subject sits
// beside the verse (desktop) or above it (phone) ─────────────────────────
// C: { HANU, FACE, LANKA, height, aim(pos, subject, nx, ny, tall) }
export function shots(C) {
  var H = C.HANU, f = new THREE.Vector3(Math.sin(C.FACE), 0, Math.cos(C.FACE)), L = new THREE.Vector3(Math.cos(C.FACE), 0, -Math.sin(C.FACE));
  var toL = C.LANKA.clone().sub(H).setY(0).normalize(), side = new THREE.Vector3(-toL.z, 0, toL.x);
  // a metres in front of him, b to his left, c up from his feet.
  function at(a, b, c) { return H.clone().addScaledVector(f, a).addScaledVector(L, b).addScaledVector(UP, c); }
  // d metres behind him as he faces Lanka, s to the right of that line.
  function back(d, s, c) { return H.clone().addScaledVector(toL, -d).addScaledVector(side, s).addScaledVector(UP, c); }
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    [pos, tallPos].forEach(function (p) { p.y = Math.max(p.y, C.height(p.x, p.z) + 0.7); });
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  // The shrine's flag stands six metres to his right, so he keeps to the left
  // of every frame (the verse to the right) and the flag stays out of it.
  return {
    sky3: shot(at(11, 1.5, 1.6), at(0, 0, 2.2), -0.42, -0.32, at(15, 0.5, 1.9), at(0, 0, 2.15), 0.36),
    mid4: shot(at(7, -2, 1.4), at(0, 0, 2.2), -0.47, -0.05, at(10, -2, 1.5), at(0, 0, 2.15), 0.28),
    face5: shot(at(3.4, -1.7, 3.3), at(0, 0, 3.4), -0.5, 0.16, at(7.2, -1.0, 3.0), at(0, 0, 3.4), 0.18),
    mid6: shot(at(7, -1, 2.6), at(0, 0.6, 3.0), -0.42, -0.02, at(9.5, 0.3, 2.4), at(0, 0.6, 3.1), 0.25),
    sky7: shot(at(12, -0.5, 1.7), at(0, -0.85, 2.2), -0.52, -0.32, at(15, -0.5, 1.9), at(0, -1.0, 2.15), 0.37),
    world7: shot(at(60, -35, 30), at(0, 0, 2), -0.47, -0.05, at(70, -20, 26), at(0, 0, 2), 0.38),
    face8: shot(at(7.6, 1.4, 3.0), at(0, 0, 3.3), -0.6, 0.06, at(8, 0.5, 3.0), at(0, 0, 3.4), 0.2),
    sea8: shot(back(9, 1.2, 5), H.clone().addScaledVector(UP, 2.2), -0.5, -0.32, back(15.4, 0.6, 7.5), H.clone().addScaledVector(UP, 1.7), 0.39),
    story9: shot(at(8.2, 0.5, 2.4), at(0, 0, 2.4), -0.6, 0, at(9, 0, 2.2), at(0, 0, 2.4), 0.27),
    heart9: shot(at(3.9, -0.8, 2.7), at(0, 0, 2.6), -0.64, 0, at(6.3, 0, 2.8), at(0, 0, 2.6), 0.25)
  };
}

// ── Tracks: [unit, value], read with monotone cubic interpolation ───────
// S(p)/E(p) are the start/end of panel p; chaupai n is panel n + 1.
export function tracks(S, E, END) {
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  // The shots, each fading in as the one before fades out; the last hands
  // back to the flight path.
  var seq = [['sky3', S(3) - 0.15, S(3) + 0.4], ['mid4', S(4) - 0.2, S(4) + 0.35], ['face5', S(5) - 0.2, S(5) + 0.35],
             ['mid6', S(6) - 0.2, S(6) + 0.35], ['sky7', S(7) - 0.2, S(7) + 0.35], ['world7', S(7) + 0.85, S(7) + 1.25],
             ['face8', S(8) - 0.1, S(8) + 0.4], ['sea8', S(8) + 0.8, S(8) + 1.2], ['story9', S(9) - 0.1, S(9) + 0.4],
             ['heart9', S(9) + 0.75, S(9) + 1.1], ['', S(10) - 0.05, S(10) + 0.7]];
  var o = {};
  for (var i = 0; i < seq.length - 1; i++) o['shot_' + seq[i][0]] = bump(seq[i][1], seq[i][2], seq[i + 1][1], seq[i + 1][2]);
  var a = S(3);
  o.skyRam = bump(a + 0.1, a + 0.55, a + 0.95, a + 1.25);
  o.message = up(a + 0.45, a + 0.85);
  o.strength = bump(a + 0.78, a + 0.88, a + 0.9, a + 1.25);
  o.anjani = bump(a + 0.95, a + 1.35, S(4) - 0.05, S(4) + 0.35);
  o.windR = bump(a + 0.9, a + 1.3, S(4) - 0.1, S(4) + 0.3);
  a = S(4);
  o.bolt = bump(a + 0.12, a + 0.25, a + 0.7, a + 0.85);
  o.kumati = up(a + 0.5, a + 0.95);
  o.pulse = up(a + 0.95, a + 1.3);
  o.sumati = bump(a + 0.95, a + 1.1, E(5), S(6) + 0.35);
  a = S(5);
  o.glint = up(a + 0.15, a + 0.8);
  o.gold = up(a + 0.15, a + 0.7);
  o.adorn = up(a + 0.8, a + 1.25);
  a = S(6);
  o.vajra = bump(a + 0.1, a + 0.25, a + 0.35, a + 0.6);
  o.banner = bump(a + 0.2, a + 0.7, S(7) - 0.1, S(7) + 0.35);
  o.thread = up(a + 0.8, a + 1.3);
  a = S(7);
  o.shiva = bump(a + 0.05, a + 0.45, a + 0.95, a + 1.25);
  o.shivaBeam = up(a + 0.35, a + 0.7);
  o.kesari = bump(a + 0.45, a + 0.85, a + 1.05, a + 1.35);
  o.rays = bump(a + 0.85, a + 1.15, E(7) - 0.15, S(8) + 0.15);
  o.lamps2 = bump(a + 0.9, E(7) - 0.05, E(9), S(10) + 1.2);
  a = S(8);
  o.glyphs = bump(a + 0.1, a + 0.5, a + 0.85, a + 1.2);
  o.turn = bump(a + 0.8, a + 1.15, E(8) - 0.05, S(9) + 0.4);
  o.path = bump(a + 0.95, a + 1.5, E(9), S(10) + 0.8);
  a = S(9);
  o.story = bump(a + 0.1, a + 0.5, a + 0.8, a + 1.15);
  o.heart = bump(a + 0.8, a + 1.2, E(9) + 0.1, S(10) + 0.55);
  return o;
}

// ── Textures drawn on a canvas ──────────────────────────────────────────
function canvasTex(size, draw) {
  var c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d'), size);
  var t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
// A bright ring that thins at its edges.
function ringTex() {
  return canvasTex(128, function (x, s) {
    var g = x.createRadialGradient(64, 64, 0, 64, 64, 64);
    g.addColorStop(0, 'rgba(255,220,150,0)'); g.addColorStop(0.72, 'rgba(255,220,150,0)');
    g.addColorStop(0.86, 'rgba(255,236,190,1)'); g.addColorStop(1, 'rgba(255,200,120,0)');
    x.fillStyle = g; x.fillRect(0, 0, s, s);
  });
}
// A four-pointed glint.
function starTex() {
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
function raysTex() {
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
function glyphTex(ch) {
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
// The story in pictures, drawn in gold line: bow, padukas, deer, ring,
// bridge, crown.
function iconTex(kind) {
  return canvasTex(128, function (x) {
    x.strokeStyle = '#ffe2a0'; x.fillStyle = '#ffd88a'; x.lineWidth = 6; x.lineCap = 'round'; x.lineJoin = 'round';
    x.shadowColor = 'rgba(255,160,50,1)'; x.shadowBlur = 12;
    x.beginPath();
    if (kind === 'bow') {
      x.moveTo(44, 14); x.quadraticCurveTo(104, 64, 44, 114); x.stroke();
      x.lineWidth = 2.5; x.beginPath(); x.moveTo(44, 14); x.lineTo(44, 114); x.stroke();
      x.lineWidth = 4; x.beginPath(); x.moveTo(20, 64); x.lineTo(112, 64); x.stroke();
      x.beginPath(); x.moveTo(112, 64); x.lineTo(100, 56); x.lineTo(100, 72); x.closePath(); x.fill();
    } else if (kind === 'padukas') {
      [44, 84].forEach(function (cx) {
        x.beginPath(); x.ellipse(cx, 70, 15, 38, 0, 0, Math.PI * 2); x.stroke();
        x.beginPath(); x.arc(cx, 46, 6, 0, Math.PI * 2); x.fill();
      });
    } else if (kind === 'deer') {
      x.ellipse(60, 72, 30, 14, 0, 0, Math.PI * 2); x.fill();
      x.beginPath(); x.moveTo(80, 66); x.lineTo(92, 40); x.lineWidth = 9; x.stroke();
      x.beginPath(); x.ellipse(98, 36, 11, 7, -0.3, 0, Math.PI * 2); x.fill();
      x.lineWidth = 4; x.beginPath();
      x.moveTo(94, 30); x.lineTo(86, 14); x.moveTo(89, 21); x.lineTo(80, 18);
      x.moveTo(100, 29); x.lineTo(106, 12); x.moveTo(103, 20); x.lineTo(112, 16);
      [38, 48, 72, 82].forEach(function (lx) { x.moveTo(lx, 80); x.lineTo(lx + (lx < 60 ? -3 : 3), 112); });
      x.moveTo(31, 66); x.lineTo(24, 58);
      x.stroke();
      x.fillStyle = 'rgba(120,60,10,0.9)';
      [[52, 68], [64, 76], [70, 64]].forEach(function (d) { x.beginPath(); x.arc(d[0], d[1], 3, 0, Math.PI * 2); x.fill(); });
    } else if (kind === 'ring') {
      x.lineWidth = 9; x.arc(64, 74, 28, 0, Math.PI * 2); x.stroke();
      x.beginPath(); x.moveTo(64, 28); x.lineTo(76, 40); x.lineTo(64, 52); x.lineTo(52, 40); x.closePath(); x.fill();
    } else if (kind === 'bridge') {
      for (var k = 0; k < 8; k++) {
        var t = k / 7, bx = 14 + t * 100, by = 86 - Math.sin(t * Math.PI) * 30;
        x.beginPath(); x.ellipse(bx, by, 8, 6, 0, 0, Math.PI * 2); x.fill();
      }
      x.lineWidth = 3; x.beginPath();
      [100, 110].forEach(function (wy) { x.moveTo(8, wy); x.bezierCurveTo(40, wy - 8, 60, wy + 8, 120, wy - 2); });
      x.stroke();
    } else {
      x.moveTo(30, 98); x.lineTo(30, 62); x.lineTo(44, 78); x.lineTo(54, 46); x.lineTo(64, 72); x.lineTo(74, 46);
      x.lineTo(84, 78); x.lineTo(98, 62); x.lineTo(98, 98); x.closePath(); x.fill();
      x.beginPath(); x.arc(64, 36, 8, 0, Math.PI * 2); x.fill();
      x.fillStyle = 'rgba(200,40,40,0.95)'; x.beginPath(); x.arc(64, 86, 6, 0, Math.PI * 2); x.fill();
    }
  });
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, rig, shared, hip, r, small, density, flameTex, HANU, SCALE, FACE,
//      LANKA, height, edgeZ, SHOTS }
export function build(B) {
  var world = B.world, rig = B.rig, r = B.r, small = B.small, HANU = B.HANU, SC = B.SCALE, SHOTS = B.SHOTS;
  var f = new THREE.Vector3(Math.sin(B.FACE), 0, Math.cos(B.FACE)), Lft = new THREE.Vector3(Math.cos(B.FACE), 0, -Math.sin(B.FACE));
  var CHEST = HANU.clone().addScaledVector(UP, 1.45 * SC), HEAD = HANU.clone().addScaledVector(UP, 1.9 * SC);
  var dotTex = softSprite('rgba(255,255,255,1)', 'rgba(255,255,255,0)');
  var figs = [];
  function fig(parts, o, parent, order) {
    var lf = lightFigure(parts, Object.assign({ rng: r }, o));
    (parent || world).add(lf.group);
    lf.group.traverse(function (m) { m.renderOrder = order || 11; });
    lf.set(0);
    figs.push(lf);
    return lf;
  }
  function facing(obj, pos) { obj.rotation.y = Math.atan2(pos.x - obj.position.x, pos.z - obj.position.z); }
  function additive(o) {
    return Object.assign({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }, o);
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

  // ── 2: Ram in the sky, the message; Anjani with her child; the wind ────
  var VISION = HANU.clone().addScaledVector(f, -60).addScaledVector(Lft, -16).addScaledVector(UP, 10);
  var skyRam = fig(ram(), { count: small ? 3500 : 7000, size: 0.2, whirl: 2.2 });
  var skyAnjani = fig(anjani(), { count: small ? 3500 : 7000, size: 0.2, whirl: 2.2 });
  var ramHand = new THREE.Vector3(), msgCtl = new THREE.Vector3();
  var message = comet('#bcd6ff', 50, 11);
  // Ribbons of wind spiralling round him, streaks running along them.
  var windT = { value: 0 }, windA = { value: 0 }, wind = new THREE.Group();
  for (var k = 0; k < 7; k++) {
    var pts = [], ph = k / 7 * Math.PI * 2, turns = 1.1 + (k % 3) * 0.2;
    for (var j = 0; j <= 40; j++) {
      var t = j / 40, an = ph + t * Math.PI * 2 * turns, rad = 0.62 + 0.22 * Math.sin(t * Math.PI) + (k % 2) * 0.08;
      pts.push(new THREE.Vector3(Math.cos(an) * rad, 0.15 + t * 2.5, Math.sin(an) * rad));
    }
    var rib = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 90, 0.012, 5, false), new THREE.ShaderMaterial(additive({
      uniforms: { uTime: windT, uAmt: windA, uPh: { value: k * 0.37 } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform float uTime, uAmt, uPh; varying vec2 vUv;\n' +
        'void main(){ float s = fract(vUv.x * 2.2 - uTime * 0.45 + uPh); float a = pow(s, 5.0) * smoothstep(0.0, 0.12, vUv.x) * smoothstep(1.0, 0.8, vUv.x) * uAmt;\n' +
        ' gl_FragColor = vec4(vec3(0.85, 0.93, 1.0) * 1.5, a); }'
    })));
    rib.renderOrder = 12;
    wind.add(rib);
  }
  rig.add(wind);

  // ── 3: lightning over his body; dark thoughts turned to gold ──────────
  var surf = samplePoints(merge(hanumanBody().concat(hanumanArm('mace'), hanumanArm('hip'))), 700, r).pos;
  // Each bolt a jagged line, drawn thin and as a dense strand of glowing beads.
  var NB = 10, SEG = 9, BEAD = 7, boltPos = new Float32Array(NB * SEG * 6), boltGeo = new THREE.BufferGeometry();
  var beadPos = new Float32Array(NB * SEG * BEAD * 3), beadGeo = new THREE.BufferGeometry();
  boltGeo.setAttribute('position', new THREE.BufferAttribute(boltPos, 3));
  beadGeo.setAttribute('position', new THREE.BufferAttribute(beadPos, 3));
  var boltLines = new THREE.LineSegments(boltGeo, new THREE.LineBasicMaterial(additive({ color: '#eef4ff' })));
  var boltDots = new THREE.Points(beadGeo, new THREE.PointsMaterial(additive({ color: '#a8c8ff', size: 0.07, map: dotTex })));
  [boltLines, boltDots].forEach(function (m) { m.frustumCulled = false; m.renderOrder = 12; rig.add(m); });
  var boltFlash = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: dotTex, color: '#9ec0ff', opacity: 0 })));
  boltFlash.position.set(0, 1.4, 0.1);
  boltFlash.scale.setScalar(3.6);
  boltFlash.renderOrder = 10;
  rig.add(boltFlash);
  var pa = new THREE.Vector3(), pb = new THREE.Vector3(), pc = new THREE.Vector3(), lastZap = -1;
  function zap() {
    for (var b = 0; b < NB; b++) {
      var i0 = Math.floor(Math.random() * 700), j0 = i0;
      pa.fromArray(surf, i0 * 3);
      for (var tries = 0; tries < 30; tries++) {
        j0 = Math.floor(Math.random() * 700);
        pb.fromArray(surf, j0 * 3);
        var d = pa.distanceTo(pb);
        if (d > 0.25 && d < 0.8) break;
      }
      var prev = pa.clone();
      for (var s = 1; s <= SEG; s++) {
        pc.copy(pa).lerp(pb, s / SEG);
        if (s < SEG) pc.add(new THREE.Vector3(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).multiplyScalar(0.11));
        var o = (b * SEG + s - 1) * 6;
        boltPos[o] = prev.x; boltPos[o + 1] = prev.y; boltPos[o + 2] = prev.z;
        boltPos[o + 3] = pc.x; boltPos[o + 4] = pc.y; boltPos[o + 5] = pc.z;
        for (var e = 0; e < BEAD; e++) {
          var w = e / BEAD, ob = ((b * SEG + s - 1) * BEAD + e) * 3;
          beadPos[ob] = prev.x + (pc.x - prev.x) * w; beadPos[ob + 1] = prev.y + (pc.y - prev.y) * w; beadPos[ob + 2] = prev.z + (pc.z - prev.z) * w;
        }
        prev.copy(pc);
      }
    }
    boltGeo.attributes.position.needsUpdate = true;
    beadGeo.attributes.position.needsUpdate = true;
  }
  // Dark thoughts: smoke drifting in; the pulse turns each to a gold spark
  // that stays and circles him.
  var NK = small ? 50 : 90, kInfo = [], kPos = new Float32Array(NK * 3), kCol = new Float32Array(NK * 4), gPos = new Float32Array(NK * 3), gCol = new Float32Array(NK * 4);
  for (k = 0; k < NK; k++) {
    var dv = new THREE.Vector3(r() - 0.5, (r() - 0.5) * 0.7, r() - 0.5).normalize();
    kInfo.push({ d: dv, far: 6 + r() * 4, near: 1.4 + r() * 1.3, seed: r(), ph: r() * 6.28 });
  }
  function pointsOf(pos, col, mat) {
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 4));
    var p = new THREE.Points(g, mat);
    p.frustumCulled = false;
    world.add(p);
    return p;
  }
  var smokeTex = softSprite('rgba(255,255,255,0.95)', 'rgba(255,255,255,0)');
  var darkPts = pointsOf(kPos, kCol, new THREE.PointsMaterial({ size: 0.95, map: smokeTex, vertexColors: true, transparent: true, depthWrite: false }));
  var goldPts = pointsOf(gPos, gCol, new THREE.PointsMaterial(additive({ size: 0.16, map: dotTex, vertexColors: true })));
  darkPts.renderOrder = 10; goldPts.renderOrder = 12;
  var pulseRing = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: ringTex(), color: '#ffd8a0', opacity: 0 })));
  pulseRing.position.copy(CHEST);
  pulseRing.renderOrder = 12;
  world.add(pulseRing);

  // ── 4: earrings and curls ─────────────────────────────────────────────
  var adorn = fig(hanumanAdorn(), { density: B.density * 2.5, size: 0.02, whirl: 0.35, center: [0, 1.9, 0], shared: B.shared }, rig);

  // ── 5: the mace flashes; the banner; the sacred thread ────────────────
  var glintTex = starTex();
  var maceGlint = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: glintTex, color: '#fff2d0', opacity: 0 })));
  maceGlint.position.set(-0.29, 2.2, -0.27);
  maceGlint.renderOrder = 12;
  rig.add(maceGlint);
  var banner = fig(hanumanArm('banner'), { density: B.density * 1.8, size: 0.03, whirl: 0.6, center: [0.8, 2.1, 0.1], bend: BANNER_WAVE, shared: B.shared }, rig);
  var janeuCurve = new THREE.CatmullRomCurve3(JANEU.map(function (p) { return new THREE.Vector3().fromArray(p); }));
  var threadU = { uDraw: { value: 0 } };
  var thread = new THREE.Mesh(new THREE.TubeGeometry(janeuCurve, 60, 0.011, 6, false), new THREE.ShaderMaterial(additive({
    uniforms: threadU,
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uDraw; varying vec2 vUv;\n' +
      'void main(){ if (vUv.x > uDraw) discard; float tip = exp(-(uDraw - vUv.x) * 30.0);\n' +
      ' gl_FragColor = vec4(vec3(1.0, 0.9, 0.62) * (1.3 + tip * 2.0), 0.85); }'
  })));
  thread.renderOrder = 12;
  thread.visible = false;
  rig.add(thread);
  var threadTip = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: glintTex, color: '#fff0c0', opacity: 0 })));
  threadTip.scale.setScalar(0.35);
  threadTip.renderOrder = 12;
  rig.add(threadTip);

  // ── 6: Shiva's emblem; Kesari; rays; lamps across the land and sea ────
  var EMBLEM = HANU.clone().addScaledVector(f, -55).addScaledVector(Lft, -6).addScaledVector(UP, 11);
  var shiva = fig(shivaEmblem(), { count: small ? 2500 : 5000, size: 0.15, whirl: 1.5 });
  var shivaFrom = new THREE.Vector3(), shivaCtl = new THREE.Vector3();
  // On a phone the visions hang smaller and lower, just above him and the
  // verse; place() moves them when the frame turns between tall and wide.
  var VISION_T = HANU.clone().addScaledVector(f, -45).addScaledVector(Lft, -7.3).addScaledVector(UP, 8.5);
  var EMBLEM_T = HANU.clone().addScaledVector(f, -45).addScaledVector(Lft, -2.5).addScaledVector(UP, 8.5);
  var placedTall = null, winScale = 1;
  function place(tall) {
    if (tall === placedTall) return;
    placedTall = tall;
    [skyRam, skyAnjani].forEach(function (v) {
      v.group.position.copy(tall ? VISION_T : VISION);
      v.group.scale.setScalar(tall ? 7 : 12);
      facing(v.group, tall ? SHOTS.sky3.tallPos : SHOTS.sky3.pos);
      v.group.updateMatrixWorld(true);
    });
    skyRam.group.localToWorld(ramHand.fromArray(RAM_HAND));
    msgCtl.copy(ramHand).lerp(CHEST, 0.5).addScaledVector(UP, tall ? 4 : 8);
    shiva.group.position.copy(tall ? EMBLEM_T : EMBLEM);
    shiva.group.scale.setScalar(tall ? 4 : 9);
    facing(shiva.group, tall ? SHOTS.sky7.tallPos : SHOTS.sky7.pos);
    shiva.group.updateMatrixWorld(true);
    shiva.group.localToWorld(shivaFrom.set(0, 2.3, 0));
    shivaCtl.copy(shivaFrom).lerp(HEAD, 0.5).addScaledVector(UP, tall ? 3 : 6);
    // A phone sees all of him, so the window in his chest opens wider.
    winScale = tall ? 1.45 : 1;
    win.scale.setScalar(winScale);
  }
  var shivaBeam = comet('#dfe8ff', 60, 12);
  var KES = HANU.clone().addScaledVector(Lft, -2.0).addScaledVector(f, 0.3);
  KES.y = B.height(KES.x, KES.z) - 0.1;
  var kes = fig(kesari(), { density: B.density, size: 0.03, whirl: 1.1, halo: B.flameTex, haloColor: '#ff8030' });
  kes.group.position.copy(KES);
  kes.group.scale.setScalar(SC * 1.08);
  facing(kes.group, SHOTS.sky7.pos);
  var rays = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: raysTex(), color: '#ffd090', opacity: 0 })));
  rays.position.copy(CHEST).addScaledVector(f, -0.6);
  rays.scale.setScalar(16);
  rays.renderOrder = 10;
  world.add(rays);
  // Lamps on the land and floating on the sea, lit in a wave outwards from
  // him: scattered over what the wide shot sees, thicker near it.
  var NL = small ? 600 : 1200, lPos = [], lT = [], lS = [], W7 = SHOTS.world7;
  var wDir = Math.atan2(W7.look.x - W7.pos.x, W7.look.z - W7.pos.z);
  for (k = 0; lPos.length < NL * 3 && k < NL * 8; k++) {
    var la = wDir + (r() - 0.5) * 1.5, ld = 12 + Math.pow(r(), 1.7) * 900;
    var lx = W7.pos.x + Math.sin(la) * ld, lz = W7.pos.z + Math.cos(la) * ld, sea = lz - B.edgeZ(lx) < -14;
    if (!sea && lz - B.edgeZ(lx) < 1.5) continue;
    if (Math.hypot(lx - B.SHRINE.x, lz - B.SHRINE.z) < 9) continue;
    var dd = Math.hypot(lx - HANU.x, lz - HANU.z);
    if (dd < 5) continue;
    lPos.push(lx, sea ? 0.45 : B.height(lx, lz) + 0.35, lz);
    lT.push(clamp(dd / 700, 0, 1) * 0.9 + r() * 0.08);
    lS.push(r());
  }
  var lampGeo = new THREE.BufferGeometry();
  lampGeo.setAttribute('position', new THREE.Float32BufferAttribute(lPos, 3));
  lampGeo.setAttribute('aT', new THREE.Float32BufferAttribute(lT, 1));
  lampGeo.setAttribute('aS', new THREE.Float32BufferAttribute(lS, 1));
  var lampU = { uWave: { value: 0 }, uTime: { value: 0 }, uScale: { value: 800 }, uAmt: { value: 0 } };
  var lamps = new THREE.Points(lampGeo, new THREE.ShaderMaterial(additive({
    uniforms: lampU,
    vertexShader: 'uniform float uWave, uTime, uScale, uAmt; attribute float aT, aS; varying float vA;\n' +
      'void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' float on = smoothstep(aT, aT + 0.04, uWave);\n' +
      ' vA = on * uAmt * (0.7 + 0.3 * sin(uTime * (5.0 + aS * 4.0) + aS * 40.0));\n' +
      ' gl_PointSize = clamp(1.3 * uScale / -mv.z, 2.6, 13.0) * (1.0 + 0.8 * (1.0 - on) * on * 4.0); }',
    fragmentShader: 'varying float vA; void main(){ vec2 p = gl_PointCoord - 0.5; float a = exp(-dot(p, p) * 14.0) * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(vec3(1.0, 0.52, 0.16) * 1.5, a);\n #include <colorspace_fragment>\n }'
  })));
  lamps.frustumCulled = false;
  lamps.visible = false;
  world.add(lamps);

  // ── 7: a ring of letters; the golden path to Lanka ────────────────────
  var glyphs = ['ॐ', 'अ', 'इ', 'उ', 'ऋ', 'क', 'ग', 'ज्ञ', 'श्री', 'स', 'म', 'द'].map(function (ch) {
    var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: glyphTex(ch), opacity: 0 })));
    s.scale.setScalar(0.3);
    s.renderOrder = 12;
    rig.add(s);
    return s;
  });
  var toL = B.LANKA.clone().sub(HANU).setY(0).normalize(), PATHLEN = 2300;
  var pathU = { uReveal: { value: 0 }, uTime: { value: 0 }, uAmt: { value: 0 } };
  var pathGeo = new THREE.PlaneGeometry(14, PATHLEN, 1, 1).translate(0, PATHLEN / 2, 0).rotateX(-Math.PI / 2);
  var seaPath = new THREE.Mesh(pathGeo, new THREE.ShaderMaterial(additive({
    uniforms: pathU,
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uReveal, uTime, uAmt; varying vec2 vUv;\n' +
      'float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\n' +
      'void main(){ float along = vUv.y, side = abs(vUv.x - 0.5) * 2.0;\n' +
      ' vec2 cell = floor(vec2(vUv.x * 18.0, along * 2600.0 - uTime * 3.0));\n' +
      ' float tw = h(cell); float sp = step(0.82, tw) * (0.5 + 0.5 * sin(uTime * 6.0 + tw * 60.0));\n' +
      ' float a = ((1.0 - side * side) * 0.32 + sp * 1.4) * (1.0 - side) * smoothstep(uReveal, uReveal - 0.015, along)\n' +
      '   * smoothstep(0.0, 0.004, along) * (1.0 - smoothstep(0.7, 1.0, along) * 0.6) * uAmt;\n' +
      ' gl_FragColor = vec4(vec3(1.0, 0.78, 0.4) * 1.4, a); }'
  })));
  seaPath.position.copy(HANU).addScaledVector(toL, 16).setY(0.5);
  seaPath.rotation.y = Math.atan2(-toL.x, -toL.z);
  seaPath.visible = false;
  seaPath.frustumCulled = false;
  world.add(seaPath);
  var FACE_SEA = Math.atan2(toL.x, toL.z);
  while (FACE_SEA < B.FACE) FACE_SEA += Math.PI * 2;

  // ── 8: the story circles him; Ram, Lakshman and Sita in his heart ─────
  var icons = ['bow', 'padukas', 'deer', 'ring', 'bridge', 'crown'].map(function (kind) {
    var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: iconTex(kind), opacity: 0 })));
    s.scale.setScalar(0.36);
    s.renderOrder = 12;
    rig.add(s);
    return s;
  });
  var WIN_R = 0.2, win = new THREE.Group();
  win.position.set(0, 1.43, 0.24);
  win.renderOrder = 13;   // a group's order is its children's: over the thread
  rig.add(win);
  var winU = { uOpen: { value: 0 } };
  var winDisc = new THREE.Mesh(new THREE.CircleGeometry(WIN_R, 48), new THREE.ShaderMaterial({
    uniforms: winU, transparent: true, depthWrite: false, depthTest: false,
    vertexShader: 'varying vec2 vP; void main(){ vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uOpen; varying vec2 vP;\n' +
      'void main(){ float d = length(vP) / ' + WIN_R.toFixed(2) + '; if (d > uOpen) discard;\n' +
      ' vec3 c = mix(vec3(0.02, 0.04, 0.12), vec3(0.1, 0.18, 0.4), 1.0 - d / max(uOpen, 0.01));\n' +
      ' float rim = smoothstep(uOpen - 0.14, uOpen - 0.03, d);\n' +
      ' c = mix(c, vec3(1.0, 0.82, 0.45) * 1.5, rim);\n' +
      ' gl_FragColor = vec4(c, 0.96);\n #include <colorspace_fragment>\n }'
  }));
  winDisc.renderOrder = 13;
  win.add(winDisc);
  var winGlow = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: dotTex, color: '#ffd8a0', opacity: 0 })));
  winGlow.scale.setScalar(0.9);
  winGlow.renderOrder = 12;
  win.add(winGlow);
  var heartShared = { uTint: { value: new THREE.Color(1, 1, 1) }, uGlint: { value: -10 }, uClip: { value: new THREE.Vector4() } };
  var trio = [[lakshman(), -0.115, 0.088], [ram(), 0, 0.098], [sita(), 0.115, 0.088]].map(function (d) {
    var lf = fig(d[0], { count: small ? 900 : 1600, size: 0.0042, whirl: 0.5, shared: heartShared }, win, 14);
    lf.group.position.set(d[1], -0.125, 0.01);
    lf.group.scale.setScalar(d[2]);
    return lf;
  });

  var winC = new THREE.Vector3(), gold = new THREE.Color(1.22, 1.02, 0.66), white = new THREE.Color(2.1, 2.3, 2.8), base = new THREE.Color(1, 1, 1);

  return function frame(u, time, dt, tr, camera, H, hf, halpha) {
    var on = hf > 0.001;
    place(camera.aspect < 1);
    // His colour: gold from chaupai 4 on; white-blue in the lightning.
    var bolt = clamp(tr.bolt(u), 0, 1), flash = bolt * (Math.random() < 0.3 ? 1 : 0.25);
    B.shared.uTint.value.copy(base).lerp(gold, clamp(tr.gold(u), 0, 1)).lerp(white, flash * 0.7);
    var gl = clamp(tr.glint(u), 0, 1);
    B.shared.uGlint.value = gl > 0.001 && gl < 0.999 ? lerp(-0.3, 2.7, gl) : -10;

    // His turn to the sea, leaning out towards it.
    var turn = clamp(tr.turn(u), 0, 1), te = turn * turn * (3 - 2 * turn);
    rig.rotation.y = lerp(B.FACE, FACE_SEA, te);
    rig.rotation.x = 0.1 * te;

    // 2: Ram, the message, Anjani, the wind.
    skyRam.set(clamp(tr.skyRam(u), 0, 1), 0.55);
    skyAnjani.set(clamp(tr.anjani(u), 0, 1), 0.55);
    var m = clamp(tr.message(u), 0, 1);
    message(ramHand, msgCtl, CHEST, m * 1.25, m > 0 && m < 1 ? 1 : 0, 0.25);
    var st = clamp(tr.strength(u), 0, 1);
    B.hanuLight.intensity += 140 * st;
    if (B.hanu.halo) B.hanu.halo.scale.setScalar(4.2 + st * 2.5);
    var wa = clamp(tr.windR(u), 0, 1);
    wind.visible = wa > 0.001;
    windT.value = time;
    windA.value = wa;
    wind.rotation.y = time * 0.5;

    // 3: lightning; dark thoughts and the pulse.
    boltLines.visible = boltDots.visible = bolt > 0.001;
    if (bolt > 0.001 && time - lastZap > 0.07) { zap(); lastZap = time; }
    boltLines.material.opacity = bolt * (0.6 + 0.4 * Math.random());
    boltDots.material.opacity = bolt * (0.75 + 0.25 * Math.random());
    boltFlash.visible = bolt > 0.001;
    boltFlash.material.opacity = flash * 0.55;
    var ka = clamp(tr.kumati(u), 0, 1), pu = clamp(tr.pulse(u), 0, 1), su = clamp(tr.sumati(u), 0, 1), pr = pu * 3.8;
    darkPts.visible = goldPts.visible = ka > 0.001 && (su > 0.001 || pu < 1);
    if (darkPts.visible) {
      for (k = 0; k < NK; k++) {
        var ki = kInfo[k], kk = smooth(ki.seed * 0.35, ki.seed * 0.35 + 0.65, ka), rad = lerp(ki.far, ki.near, kk);
        var cv = smooth(rad - 0.5, rad, pr), th = ki.ph * 0.1 + time * 0.25 * (0.6 + ki.seed) * cv, c = Math.cos(th), s = Math.sin(th);
        var dx = ki.d.x * c - ki.d.z * s, dz = ki.d.x * s + ki.d.z * c, bob = Math.sin(time * 0.9 + ki.ph) * 0.15;
        var px = CHEST.x + dx * rad, py = CHEST.y + ki.d.y * rad + bob, pz = CHEST.z + dz * rad, q = k * 3, q4 = k * 4;
        kPos[q] = gPos[q] = px; kPos[q + 1] = gPos[q + 1] = py; kPos[q + 2] = gPos[q + 2] = pz;
        kCol[q4] = 0.006; kCol[q4 + 1] = 0.002; kCol[q4 + 2] = 0.01; kCol[q4 + 3] = smooth(0, 0.25, kk) * (1 - cv) * 0.92;
        gCol[q4] = 1.6; gCol[q4 + 1] = 1.15; gCol[q4 + 2] = 0.45; gCol[q4 + 3] = cv * su * (0.65 + 0.35 * Math.sin(time * 4 + ki.ph));
      }
      darkPts.geometry.attributes.position.needsUpdate = darkPts.geometry.attributes.color.needsUpdate = true;
      goldPts.geometry.attributes.position.needsUpdate = goldPts.geometry.attributes.color.needsUpdate = true;
    }
    pulseRing.visible = pu > 0.001 && pu < 0.999;
    pulseRing.scale.setScalar(0.5 + pu * 9);
    pulseRing.material.opacity = Math.sin(Math.PI * pu) * 0.6;

    // 4: earrings and curls.
    adorn.set(Math.min(hf, clamp(tr.adorn(u), 0, 1)), halpha);

    // 5: the mace's flash, the banner, the thread.
    var vj = clamp(tr.vajra(u), 0, 1);
    maceGlint.visible = vj > 0.001;
    maceGlint.material.opacity = vj;
    maceGlint.scale.setScalar(0.5 + vj * 0.7);
    maceGlint.material.rotation = time * 0.8;
    var bn = clamp(tr.banner(u), 0, 1);
    B.hip.set(Math.min(hf, 1 - bn), halpha);
    banner.set(Math.min(hf, bn), halpha);
    var th2 = clamp(tr.thread(u), 0, 1) * (on ? 1 : 0);
    thread.visible = th2 > 0.001 && halpha > 0.05;
    threadU.uDraw.value = th2;
    thread.material.opacity = halpha;
    threadTip.visible = th2 > 0.001 && th2 < 0.999;
    if (threadTip.visible) { janeuCurve.getPointAt(th2, threadTip.position); threadTip.material.opacity = 1; }

    // 6: Shiva, Kesari, rays, lamps.
    shiva.set(clamp(tr.shiva(u), 0, 1), 0.7);
    var sb = clamp(tr.shivaBeam(u), 0, 1);
    shivaBeam(shivaFrom, shivaCtl, HEAD, sb * 1.3, sb > 0 && sb < 1 ? 1 : 0, 0.3);
    kes.set(clamp(tr.kesari(u), 0, 1), 1);
    var ry = clamp(tr.rays(u), 0, 1);
    rays.visible = ry > 0.001;
    rays.material.opacity = ry * 0.75;
    rays.material.rotation = time * 0.04;
    var lw = clamp(tr.lamps2(u), 0, 1);
    lamps.visible = lw > 0.001;
    lampU.uWave.value = smooth(0, 0.55, lw) * 1.02;
    lampU.uAmt.value = smooth(0, 0.05, lw);
    lampU.uTime.value = time;
    lampU.uScale.value = H / (2 * Math.tan(camera.fov * Math.PI / 360));

    // 7: letters round his head; the path to Lanka.
    var gy = clamp(tr.glyphs(u), 0, 1), fly = clamp(turn * 1.4, 0, 1);
    glyphs.forEach(function (g, i) {
      g.visible = gy > 0.001;
      if (!g.visible) return;
      var a = i / glyphs.length * Math.PI * 2 + time * 0.35, R = 0.5 * (1 + fly * 2.5);
      g.position.set(Math.cos(a) * R, 1.98 + Math.sin(a) * R * 0.25 + fly * 0.9, Math.sin(a) * R * 0.97);
      g.material.opacity = gy * (0.55 + 0.45 * smooth(-0.3, 0.3, Math.sin(a)));
    });
    var pa2 = clamp(tr.path(u), 0, 1);
    seaPath.visible = pa2 > 0.001;
    pathU.uReveal.value = smooth(0, 0.6, pa2) * 1.02;
    pathU.uAmt.value = smooth(0, 0.08, pa2);
    pathU.uTime.value = time;

    // 8: the story; the window in his heart.
    var sy = clamp(tr.story(u), 0, 1);
    icons.forEach(function (s, i) {
      s.visible = sy > 0.001;
      if (!s.visible) return;
      var a = i / icons.length * Math.PI * 2 + time * 0.22, sn = Math.sin(a);
      s.position.set(Math.cos(a) * 0.75, 1.72 + Math.sin(time * 0.8 + i * 1.7) * 0.12, 0.1 + sn * 0.7);
      s.material.opacity = sy * (0.45 + 0.55 * smooth(-0.4, 0.4, sn));
    });
    var hw = clamp(tr.heart(u), 0, 1), op = smooth(0, 0.6, hw);
    win.visible = hw > 0.001 && on;
    winU.uOpen.value = op;
    winGlow.material.opacity = op * 0.5;
    win.updateMatrixWorld(true);
    win.localToWorld(winC.set(0, 0, 0));
    heartShared.uClip.value.set(winC.x, winC.y, winC.z, WIN_R * SC * winScale * Math.max(op, 0.001) * 0.94);
    trio.forEach(function (lf, i) { lf.set(smooth(0.3 + i * 0.08, 0.85 + i * 0.05, hw), halpha); });

    figs.forEach(function (lf) { lf.update(time, camera, H); });
  };
}
