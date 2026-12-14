/*
 * "Hanuman Chalisa", chaupais 21 to 26 (panels 22 to 27): Hanuman the
 * guardian and refuge, as one devotee knows him, sitting in a small boat with
 * a lamp at its bow on the sea before Lanka, in the morning.
 *
 * 21 राम दुआरे तुम रखवारे: a gateway of gold rises out of the sea; Hanuman
 *    stands guard before its shut doors. होत न आज्ञा बिनु पैसारे: dark shapes
 *    that try to slip in break on the doorway; the devotee's boat comes to
 *    its steps, Hanuman turns aside, the doors open on Ram and the devotee's
 *    light goes in to him.
 * 22 सब सुख लहै तुम्हारी सरना: a storm: rain, lightning, the boat tossed.
 *    तुम रच्छक काहू को डर ना: Hanuman rises huge out of the sea behind it and
 *    a dome of gold closes over the boat (and us); under it the rain stops,
 *    the sea stills and lotuses open on the water.
 * 23 आपन तेज सम्हारो आपै: his splendour blazes out until it fills the sky,
 *    and he draws it back into one star at his heart. तीनों लोक हाँक तें काँपै:
 *    he roars; rings of light race over the sea and across the sky, the sea
 *    heaves and the world shakes (chalisa.js's `roar` and `calm`).
 * 24 भूत पिसाच निकट नहिं आवै: dark spirits with ember eyes close in round the
 *    boat as its lamp gutters. महाबीर जब नाम सुनावै: the devotee speaks the
 *    name; it shines over him in gold and the spirits are flung away.
 * 25 नासै रोग हरै सब पीरा: thorns of pain hang round the devotee, grey with
 *    sickness. जपत निरंतर हनुमत बीरा: a mala of 108 beads of light turns round
 *    him without ceasing; round by round the thorns burst into sparks and he
 *    warms back to gold.
 * 26 संकट तें हनुमान छुड़ावै: dark chains wind round the boat and drag it low.
 *    मन क्रम बचन ध्यान जो लावै: three threads of light rise from him (from his
 *    head, his lips and his joined palms: mind, word and deed); Hanuman comes
 *    down to them, the chains burst, and the boat sails free into the morning
 *    with Hanuman before it.
 *
 * chalisa.js keeps the sky and the sea: `calm` heaves the sea for the storm
 * and the roar, `roar` shakes the camera, and the darkening here (`gloom`)
 * dims the sky as the eclipse does. In pre(), before it places the camera,
 * the last shot moves with the boat as it sails.
 */
import { THREE, softSprite, rainField, waveHeight } from '../kit.js';
import { additive, stage, canvasTex, starTex, ringTex, raysTex } from './chalisa-kit.js';
import { bhakt, BHAKT_AT, hanuman, hanumanLeap, ram, lotus, sharedUniforms } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);
var BOAT_AT = new THREE.Vector3(40, 0, -1520);   // where the boat stops, at the gate's steps
var GATE_D = 13;                                  // the gate, this far on towards the sun
var GIANT_D = 48, GIANT_X = -13, GIANT_SC = 11;    // Hanuman in the sea, beyond the boat
var TURN = 0.45;                                  // the stage faces this far left of the sun, Lanka out of sight
var GUARD_SC = 2.3, RAM_SC = 2.6;
var SAIL = 90;                                    // how far the boat sails at the end (m)
var NAME = 'महाबीर';

// ── Where things stand ──────────────────────────────────────────────────
// A frame at the boat: F out along the sea a little left of the sun (Lanka
// well off to the right), R to its right.
function sites(C) {
  var az = C.SUN_AZ - TURN, F = new THREE.Vector3(Math.sin(az), 0, -Math.cos(az)), R = new THREE.Vector3(-F.z, 0, F.x);
  function L(x, y, z) { return BOAT_AT.clone().addScaledVector(R, x).addScaledVector(UP, y).addScaledVector(F, z); }
  return { F: F, R: R, L: L, GATE: L(0, 0, GATE_D), GIANT: L(GIANT_X, 0, GIANT_D) };
}

// ── Shots ───────────────────────────────────────────────────────────────
export function shots(C) {
  var P = sites(C), L = P.L;
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  var gate = L(0, 8, GATE_D), giant = L(GIANT_X, 13, GIANT_D);
  return {
    door22: shot(L(-5, 4.2, -22), gate, 0.32, 0.05, L(-1, 4.5, -30), gate, 0.33),
    storm23: shot(L(4, 2.8, -17), L(-5, 5, 20), -0.58, -0.05, L(1, 3.2, -19), L(-4, 7, 20), 0.33),
    giant24: shot(L(-16, 2.0, 4), giant, 0.35, 0.12, L(-10, 2.5, -2), giant, 0.3),
    wisps25: shot(L(5.5, 3.2, -8.5), L(0, 1.2, 0), -0.38, -0.05, L(2, 3.6, -10), L(0, 1.4, 0), 0.38),
    mala26: shot(L(-3.5, 2.0, -5.5), L(0, 1.0, 0), 0.36, 0, L(-1, 2.3, -6.5), L(0, 1.1, 0), 0.36),
    free27: shot(L(6, 4.5, -10), L(0, 2.4, 1), -0.5, 0.05, L(2.5, 5, -13), L(0, 2.8, 1), 0.35)
  };
}

// ── Tracks ──────────────────────────────────────────────────────────────
export function tracks(S, E, END) {
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  var a = S(22), b = S(23), c = S(24), d = S(25), e = S(26), f = S(27), g = S(28), o = {};
  // The shots; the first takes over from the flight path, the last hands
  // back to it.
  var seq = [['door22', a - 0.1, a + 0.35], ['storm23', b - 0.15, b + 0.3], ['giant24', c - 0.15, c + 0.3], ['wisps25', d - 0.15, d + 0.3],
             ['mala26', e - 0.15, e + 0.3], ['free27', f - 0.15, f + 0.3], ['', g - 0.1, g + 0.35]];
  for (var i = 0; i < seq.length - 1; i++) o['shot_' + seq[i][0]] = bump(seq[i][1], seq[i][2], seq[i + 1][1], seq[i + 1][2]);
  o.boat = bump(a - 0.35, a - 0.1, g + 0.3, g + 0.6);         // shown at all
  // 21: the gate, its guard, the leave to enter.
  o.gate = bump(a - 0.1, a + 0.35, b - 0.1, b + 0.3);
  o.guard = bump(a + 0.1, a + 0.45, b - 0.1, b + 0.2);
  o.intrude = up(a + 0.15, a + 0.65);
  o.boatIn = up(a, a + 0.7);
  o.leave = up(a + 0.68, a + 0.82);
  o.doors = up(a + 0.75, a + 1.05);
  o.ramIn = bump(a + 0.8, a + 1.1, b - 0.1, b + 0.2);
  o.soul = up(a + 0.95, a + 1.4);
  // 22: the storm, the refuge. (gloom also darkens 24 and 26.)
  o.gloom = [[0, 0], [b - 0.1, 0], [b + 0.25, 1], [b + 0.8, 0.75], [c - 0.05, 0.1], [c + 0.3, 0], [d - 0.05, 0], [d + 0.3, 0.85],
             [d + 0.7, 0.9], [d + 1.05, 0], [f - 0.1, 0], [f + 0.25, 0.35], [f + 0.8, 0.35], [f + 1.05, 0], [END, 0]];
  o.downpour = bump(b - 0.05, b + 0.25, b + 0.55, b + 0.75);
  o.storm = bump(b - 0.1, b + 0.3, c - 0.1, c + 0.25);
  o.giant = bump(b + 0.3, b + 0.65, d - 0.15, d + 0.2);
  o.dome = bump(b + 0.5, b + 0.8, c - 0.1, c + 0.25);
  o.bliss = bump(b + 0.85, b + 1.2, c - 0.05, c + 0.25);
  // 23: the splendour drawn in; the roar is chalisa.js's.
  o.tej = bump(c + 0.02, c + 0.3, c + 0.38, c + 0.62);
  o.held = bump(c + 0.42, c + 0.62, d - 0.1, d + 0.2);
  // 24: the spirits, the name.
  o.gather = up(d - 0.05, d + 0.55);
  o.spirits = bump(d - 0.05, d + 0.25, d + 0.95, d + 1.2);
  o.banish = up(d + 0.68, d + 1.1);
  o.name = bump(d + 0.6, d + 0.75, d + 1.2, d + 1.45);
  o.nameReveal = up(d + 0.6, d + 0.82);
  // 25: pain, the mala, the cure.
  o.sick = bump(e - 0.05, e + 0.3, e + 0.7, e + 1.2);
  o.thorns = bump(e - 0.05, e + 0.25, e + 1.25, e + 1.45);
  o.mala = bump(e, e + 0.35, f - 0.1, f + 0.2);
  o.cure = up(e + 0.45, e + 1.2);
  // 26: the chains; mind, word and deed; freedom.
  o.chains = up(f - 0.05, f + 0.35);
  o.snap = up(f + 0.78, f + 1.0);
  o.mind = up(f + 0.2, f + 0.42);
  o.word = up(f + 0.3, f + 0.52);
  o.deed = up(f + 0.4, f + 0.62);
  o.vows = bump(f + 0.15, f + 0.3, f + 0.85, f + 1.05);
  o.saviorDown = up(f + 0.2, f + 0.65);
  o.savior = bump(f + 0.15, f + 0.4, g + 0.2, g + 0.5);
  o.sail = up(f + 0.9, g + 0.45);
  return o;
}

// ── Textures ────────────────────────────────────────────────────────────
// A word in gold on a wide canvas, redrawn once the Devanagari font loads.
function wordTex(word, W, Hh, px) {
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
// A thorn of pain: a dark spiky burr with a sickly rim.
function thornTex() {
  return canvasTex(128, function (x) {
    x.translate(64, 64);
    x.shadowColor = 'rgba(150,120,190,0.9)'; x.shadowBlur = 10;
    var g = x.createRadialGradient(0, 0, 4, 0, 0, 56);
    g.addColorStop(0, '#2a1e34'); g.addColorStop(0.6, '#5a4a70'); g.addColorStop(1, '#8a7aa8');
    x.fillStyle = g;
    x.beginPath();
    for (var k = 0; k < 22; k++) {
      var a = k / 22 * Math.PI * 2, rr = k % 2 ? 18 : 52 + (k % 4) * 3;
      x.lineTo(Math.cos(a) * rr, Math.sin(a) * rr);
    }
    x.closePath(); x.fill();
  });
}
// A fork of lightning, top to bottom.
function boltTex() {
  return canvasTex(256, function (x) {
    x.strokeStyle = '#eef4ff'; x.lineCap = 'round'; x.lineJoin = 'round';
    x.shadowColor = 'rgba(170,200,255,1)'; x.shadowBlur = 14;
    function fork(px, py, w, n, spread) {
      x.lineWidth = w;
      x.beginPath(); x.moveTo(px, py);
      for (var k = 0; k < n; k++) {
        px += (Math.random() - 0.5) * spread; py += 240 / 12;
        x.lineTo(px, py);
        if (w > 2 && Math.random() < 0.18) { x.stroke(); fork(px, py, w * 0.45, 4, spread); x.lineWidth = w; x.beginPath(); x.moveTo(px, py); }
      }
      x.stroke();
    }
    fork(128, 4, 5, 12, 40);
  });
}

// ── The gate ────────────────────────────────────────────────────────────
// A torana of gold on a stone plinth with steps down to the water, its
// doors shut; local +z faces the boat. Returns the group and its doors.
function gateGroup() {
  var g = new THREE.Group();
  var gold = new THREE.MeshLambertMaterial({ color: '#f0c060', emissive: '#a87420' });
  var dark = new THREE.MeshLambertMaterial({ color: '#d8a048', emissive: '#7a4e14' });
  var stone = new THREE.MeshLambertMaterial({ color: '#d0b088', emissive: '#4a3418' });
  function box(w, h, d, x, y, z, m) { var b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.position.set(x, y, z); g.add(b); return b; }
  box(24, 2.4, 12, 0, 0.4, -3, stone);
  [1.2, 0.8, 0.4].forEach(function (top, k) { box(14 - k * 0.0, 0.6, 1.2, 0, top - 0.3, 3.6 + k * 1.2, stone); });
  [-4.6, 4.6].forEach(function (x) {
    box(1.5, 12, 1.5, x, 7.6, 0, gold);
    box(2.0, 0.6, 2.0, x, 13.9, 0, gold);
    var cap = new THREE.Mesh(new THREE.SphereGeometry(0.75, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2), gold);
    cap.position.set(x, 15.8, 0);
    g.add(cap);
  });
  box(11.8, 1.6, 1.8, 0, 15.0, 0, gold);
  var arch = new THREE.Mesh(new THREE.TorusGeometry(3.85, 0.35, 8, 28, Math.PI), gold);
  arch.position.set(0, 11.2, 0.3);
  g.add(arch);
  var tymp = new THREE.Mesh(new THREE.CircleGeometry(3.85, 28, 0, Math.PI), dark);
  tymp.position.set(0, 11.2, 0.1);
  g.add(tymp);
  var dome = new THREE.Mesh(new THREE.SphereGeometry(2.4, 24, 10, 0, Math.PI * 2, 0, Math.PI / 2), gold);
  dome.position.set(0, 15.8, 0);
  g.add(dome);
  var kalash = new THREE.Mesh(new THREE.LatheGeometry([[0, 0], [0.5, 0.1], [0.7, 0.6], [0.35, 1.1], [0.5, 1.3], [0.1, 1.6], [0, 2.2]]
    .map(function (p) { return new THREE.Vector2(p[0], p[1]); }), 16), gold);
  kalash.position.set(0, 18.1, 0);
  g.add(kalash);
  // The doors, hinged at the jambs, opening away from us.
  var doors = [-1, 1].map(function (s) {
    var pivot = new THREE.Group();
    pivot.position.set(3.85 * s, 1.6, 0);
    var leaf = new THREE.Mesh(new THREE.BoxGeometry(3.85, 9.6, 0.3), dark);
    leaf.position.set(-1.925 * s, 4.8, 0);
    pivot.add(leaf);
    [2.2, 4.8, 7.4].forEach(function (y) {
      var band = new THREE.Mesh(new THREE.BoxGeometry(3.6, 0.22, 0.4), gold);
      band.position.set(-1.925 * s, y, 0);
      pivot.add(band);
    });
    g.add(pivot);
    return pivot;
  });
  return { group: g, doors: doors };
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, r, small, density, flameTex, SUN_AZ, SHOTS, SWELL, sky }
export function build(B) {
  var world = B.world, r = B.r, small = B.small, D = B.density, SHOTS = B.SHOTS;
  var P = sites(B), F = P.F, R = P.R, L = P.L;
  var cast = stage(world, r), fig = cast.fig, comet = cast.comet;
  var tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3(), tmp3 = new THREE.Vector3(), k;
  var YAW_F = Math.atan2(F.x, F.z), YAW_BACK = Math.atan2(-F.x, -F.z);
  function v(a) { return new THREE.Vector3().fromArray(a); }
  function sprite(map, color, scale, order, parent, normal) {
    var m = normal ? new THREE.SpriteMaterial({ map: map, color: color, transparent: true, depthWrite: false, opacity: 0 })
                   : new THREE.SpriteMaterial(additive({ map: map, color: color, opacity: 0 }));
    var s = new THREE.Sprite(m);
    s.scale.setScalar(scale);
    s.renderOrder = order || 12;
    s.visible = false;
    (parent || world).add(s);
    return s;
  }
  function show(s, a) { s.visible = a > 0.002; s.material.opacity = a; }
  var warm = softSprite('rgba(255,225,160,1)', 'rgba(255,140,40,0)'), smoke = softSprite('rgba(255,255,255,0.95)', 'rgba(255,255,255,0)');
  var glint = starTex(), rings = ringTex(), rays = raysTex();

  // ── The boat and the devotee ───────────────────────────────────────────
  var boat = new THREE.Group();
  var wood = new THREE.MeshLambertMaterial({ color: '#6a4426', emissive: '#1a0e06', side: THREE.DoubleSide });
  var hull = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 10, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2), wood);
  hull.scale.set(0.8, 0.5, 1.9);
  hull.position.y = 0.3;
  boat.add(hull);
  var rim = new THREE.Mesh(new THREE.TorusGeometry(1, 0.05, 6, 40).rotateX(Math.PI / 2), new THREE.MeshLambertMaterial({ color: '#9a6a3a', emissive: '#2a1808' }));
  rim.scale.set(0.8, 1, 1.9);
  rim.position.y = 0.3;
  boat.add(rim);
  var bhaktU = sharedUniforms();
  var devotee = fig(bhakt(), { count: small ? 2500 : 5000, size: 0.02, whirl: 0.6, shared: bhaktU }, boat);
  devotee.group.position.set(0, -0.05, -0.2);
  var lamp = sprite(B.flameTex, '#ffd27a', 0.5, 13, boat), lampGlow = sprite(warm, '#ffb050', 1.8, 12, boat);
  lamp.position.set(0, 0.55, 1.55);
  lampGlow.position.copy(lamp.position);
  boat.visible = false;
  world.add(boat);
  var boatPos = new THREE.Vector3(), BOAT_FROM = L(-3, 0, -12);
  function devoteeAt(key, out) { return devotee.group.localToWorld(out.copy(v(BHAKT_AT[key]))); }

  // ── 21: the gate, its guard, Ram within ───────────────────────────────
  var G = gateGroup(), gate = G.group;
  gate.position.copy(P.GATE);
  gate.rotation.y = YAW_BACK;
  gate.visible = false;
  world.add(gate);
  // Within: a deep blue sanctum, so Ram's light shows against it, and an
  // aureole behind his head.
  var sanctum = new THREE.Mesh(new THREE.PlaneGeometry(7.8, 9.8), new THREE.MeshBasicMaterial({ color: '#141238', fog: false }));
  sanctum.position.set(0, 6.4, -7);
  gate.add(sanctum);
  var inner = sprite(warm, '#ffd890', 5.5, 10, gate), halo = sprite(warm, '#ffc060', 26, 9, gate);
  inner.position.set(0, 1.6 + 2.05 * RAM_SC, -5.6);
  halo.position.set(0, 9, -3);
  var guard = fig(hanuman(), { density: D, size: 0.03, whirl: 1.2, halo: B.flameTex, haloColor: '#ffb050' }, gate);
  guard.group.position.set(5.8, 1.6, 2.4);
  guard.group.scale.setScalar(GUARD_SC);
  var ramFig = fig(ram(), { density: D, size: 0.03, whirl: 1.2, halo: B.flameTex, haloColor: '#a8c8ff' }, gate);
  ramFig.group.position.set(0, 1.6, -4.5);
  ramFig.group.scale.setScalar(RAM_SC);
  var RAM_HEART = new THREE.Vector3(0, 1.6 + 1.45 * RAM_SC, -4.5 + 0.2 * RAM_SC);
  // The doorway turns away whatever comes without leave: ripples where the
  // dark shapes strike it.
  var HITS = [[-1.6, 7.2, 0.35], [1.8, 4.2, 0.6], [-0.4, 3.0, 0.85]];
  var barrierU = { uA: { value: 0 }, uHit: { value: HITS.map(function () { return new THREE.Vector3(0, 0, -1); }) } };
  var barrier = new THREE.Mesh(new THREE.PlaneGeometry(7.7, 9.6).translate(0, 6.4, 0), new THREE.ShaderMaterial(additive({
    uniforms: barrierU,
    vertexShader: 'varying vec2 vP; void main(){ vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uA; uniform vec3 uHit[3]; varying vec2 vP;\n' +
      'void main(){ float a = 0.0;\n' +
      ' for (int i = 0; i < 3; i++) { vec3 h = uHit[i]; if (h.z <= 0.0 || h.z >= 1.0) continue;\n' +
      '  float d = length(vP - h.xy), rr = h.z * 6.0, f = 1.0 - h.z;\n' +
      '  a += exp(-pow((d - rr) * 2.5, 2.0)) * f + exp(-d * d * 1.5) * f * 0.7; }\n' +
      ' a *= uA; if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.85, 0.5) * 1.5, a);\n #include <colorspace_fragment>\n }'
  })));
  barrier.position.z = 0.5;
  barrier.renderOrder = 12;
  gate.add(barrier);
  var FROM = [[-16, 9, 9], [15, 13, 7], [-6, 17, 11]].map(function (p) { return new THREE.Vector3(p[0], p[1], p[2]); });
  var intruders = HITS.map(function () { return sprite(smoke, '#140a18', 3.2, 13, gate, true); });
  var soulTrail = comet('#ffe8b0', 60, 8), soul = sprite(glint, '#fff2c8', 2.6, 14);

  // ── 22: the storm and the refuge ──────────────────────────────────────
  var rain = rainField({ count: small ? 900 : 1800, box: [30, 18, 30], color: '#b0bccc', opacity: 0.4, speed: 16, windSpeed: 5 });
  world.add(rain.lines);
  var clouds = [];
  for (k = 0; k < 30; k++) {
    var cl = new THREE.Sprite(new THREE.SpriteMaterial({ map: smoke, color: '#363240', transparent: true, depthWrite: false, fog: false, opacity: 0 }));
    var az = k / 30 * Math.PI * 2 + r() * 0.2, el = lerp(0.05, 0.45, r()), cd = 2500;
    cl.position.set(Math.sin(az) * Math.cos(el) * cd, Math.sin(el) * cd, Math.cos(az) * Math.cos(el) * cd);
    cl.scale.setScalar(lerp(900, 1600, r()));
    cl.renderOrder = 1;
    cl.visible = false;
    B.sky.add(cl);
    clouds.push(cl);
  }
  var bolt = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: boltTex(), color: '#e8f0ff', fog: false, opacity: 0 })));
  bolt.scale.set(500, 900, 1);
  bolt.renderOrder = 2;
  bolt.visible = false;
  B.sky.add(bolt);
  var skyFlash = sprite(warm, '#dde6ff', 2600, 2, B.sky);
  skyFlash.material.fog = false;
  var giant = fig(hanuman(), { count: small ? 7000 : 14000, size: 0.018, scaleSize: true, whirl: 1.5, halo: B.flameTex, haloColor: '#ffb050' });
  giant.group.position.copy(P.GIANT);
  giant.group.rotation.y = YAW_BACK;
  giant.group.scale.setScalar(GIANT_SC);
  var giantU = giant.uniforms;
  var domeU = { uA: { value: 0 }, uTime: { value: 0 } };
  var dome = new THREE.Mesh(new THREE.SphereGeometry(7, 48, 20, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.ShaderMaterial(additive({
    uniforms: domeU, side: THREE.DoubleSide,
    vertexShader: 'varying vec3 vN; varying vec3 vV; varying vec3 vP;\n' +
      'void main(){ vP = position; vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }',
    fragmentShader: 'uniform float uA; uniform float uTime; varying vec3 vN; varying vec3 vV; varying vec3 vP;\n' +
      'void main(){ float fr = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.0);\n' +
      ' float band = 0.5 + 0.5 * sin(vP.y * 2.2 - uTime * 1.6);\n' +
      ' float a = uA * (0.07 + fr * 0.65 + band * 0.05 + exp(-vP.y * 2.0) * 0.4) * smoothstep(0.0, 0.25, vP.y);\n' +
      ' if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.8, 0.45) * 1.3, a);\n #include <colorspace_fragment>\n }'
  })));
  dome.renderOrder = 13;
  dome.visible = false;
  world.add(dome);
  var lotuses = [];
  for (k = 0; k < 7; k++) {
    var lo = fig(lotus(0.45, 0.25), { count: small ? 250 : 500, size: 0.03, whirl: 0.5 });
    var la = k / 7 * Math.PI * 2 + 0.3, lr = lerp(2.3, 4.6, r());
    lotuses.push({ f: lo, x: Math.cos(la) * lr, z: Math.sin(la) * lr, at: r() * 0.4 });
  }

  // ── 23: splendour and the roar ────────────────────────────────────────
  var tejRays = sprite(rays, '#fff0c8', 10, 14), tejGlow = sprite(warm, '#fff4d8', 10, 14), heartStar = sprite(glint, '#fff6d0', 8, 15);
  // The roar: walls of light racing out over the sea, one after another,
  // and a ring across the sky.
  var wallGeo = new THREE.CylinderGeometry(1, 1, 1, 160, 1, true).translate(0, 0.5, 0);
  function waveMat() {
    return new THREE.ShaderMaterial(additive({
      uniforms: { uA: { value: 0 } }, side: THREE.DoubleSide,
      vertexShader: 'varying float vY; void main(){ vY = uv.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform float uA; varying float vY; void main(){ float a = uA * pow(1.0 - vY, 1.6);\n' +
        ' if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.82, 0.5) * 1.4, a);\n #include <colorspace_fragment>\n }'
    }));
  }
  var shocks = [0, 0.14, 0.28].map(function (lag) {
    var m = new THREE.Mesh(wallGeo, waveMat());
    m.visible = false; m.renderOrder = 12; m.frustumCulled = false;
    world.add(m);
    return { m: m, lag: lag };
  });
  var skyRing = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 160).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial(additive({ color: '#ffe0a8', opacity: 0, side: THREE.DoubleSide })));
  skyRing.visible = false; skyRing.renderOrder = 12; skyRing.frustumCulled = false;
  world.add(skyRing);

  // ── 24: the spirits, the name ─────────────────────────────────────────
  var spirits = [];
  for (k = 0; k < 18; k++) {
    var body = sprite(smoke, '#120a16', 1, 12, world, true);
    var eyes = [sprite(warm, '#ff3a10', 0.22, 13), sprite(warm, '#ff3a10', 0.22, 13)];
    spirits.push({ body: body, eyes: eyes, a: k / 18 * Math.PI * 2 + r() * 0.3, y: 0.6 + r() * 2.6, s: lerp(1.8, 3.2, r()), spin: (0.18 + r() * 0.2) * (k % 2 ? 1 : -1) });
  }
  var nameU = { map: { value: wordTex(NAME, 512, 160, 104) }, uA: { value: 0 }, uReveal: { value: 0 } };
  var nameMesh = new THREE.Mesh(new THREE.PlaneGeometry(4.2, 1.31), new THREE.ShaderMaterial(additive({
    uniforms: nameU,
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform sampler2D map; uniform float uA; uniform float uReveal; varying vec2 vUv;\n' +
      'void main(){ vec4 t = texture2D(map, vUv); float a = t.a * uA * (1.0 - smoothstep(uReveal - 0.08, uReveal, vUv.x));\n' +
      ' if (a < 0.003) discard; gl_FragColor = vec4(t.rgb * 1.4, a);\n #include <colorspace_fragment>\n }'
  })));
  nameMesh.renderOrder = 15;
  nameMesh.visible = false;
  world.add(nameMesh);
  var nameBurst = sprite(rings, '#ffe0a0', 2, 13);

  // ── 25: thorns of pain, the mala ──────────────────────────────────────
  var thornMap = thornTex(), thorns = [];
  for (k = 0; k < 24; k++) {
    var ta = r() * Math.PI * 2, tr0 = lerp(0.75, 2.4, r());
    thorns.push({ s: sprite(thornMap, '#ffffff', 1, 13, boat, true), spark: sprite(glint, '#ffd890', 1, 14, boat),
                  base: new THREE.Vector3(Math.cos(ta) * tr0, lerp(0.35, 2.0, r()), Math.sin(ta) * tr0 - 0.2), size: lerp(0.28, 0.5, r()),
                  ph: r() * 6.28, at: (k + 0.5) / 24 });
  }
  var BEADS = 108, beadPos = new Float32Array(BEADS * 3), beadCol = new Float32Array(BEADS * 3), beadGeo = new THREE.BufferGeometry();
  beadGeo.setAttribute('position', new THREE.BufferAttribute(beadPos, 3));
  beadGeo.setAttribute('color', new THREE.BufferAttribute(beadCol, 3));
  var beadMat = new THREE.PointsMaterial(additive({ map: warm, size: 0.11, vertexColors: true, opacity: 0 }));
  var mala = new THREE.Points(beadGeo, beadMat);
  mala.frustumCulled = false;
  mala.renderOrder = 14;
  mala.visible = false;
  boat.add(mala);
  var pulse = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 64).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial(additive({ color: '#ffd890', opacity: 0, side: THREE.DoubleSide })));
  pulse.position.y = 0.9;
  pulse.visible = false;
  boat.add(pulse);

  // ── 26: chains; mind, word and deed; the one who frees ────────────────
  var links = [], LINKS = 30, chainMat = new THREE.MeshLambertMaterial({ color: '#2e2630', emissive: '#100810' });
  var linkGeo = new THREE.TorusGeometry(0.17, 0.05, 6, 14);
  for (k = 0; k < LINKS; k++) {
    var s = k / (LINKS - 1), ang = s * Math.PI * 4.5, lm = new THREE.Mesh(linkGeo, chainMat);
    var at = new THREE.Vector3(Math.cos(ang) * 1.15, 0.2 + s * 1.5, Math.sin(ang) * 1.15 * 1.4 - 0.2);
    var tng = new THREE.Vector3(-Math.sin(ang) * 1.15, 1.5 / (Math.PI * 4.5), Math.cos(ang) * 1.6).normalize();
    lm.position.copy(at);
    lm.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), tng);
    if (k % 2) lm.rotateX(Math.PI / 2);
    lm.visible = false;
    boat.add(lm);
    links.push({ m: lm, at: at, q: lm.quaternion.clone(), out: new THREE.Vector3(at.x, 0.6, at.z + 0.2).normalize(), spin: r() * 6 - 3 });
  }
  var snapFlash = sprite(warm, '#fff0c8', 6, 15, boat), snapRing = sprite(rings, '#ffe0a0', 2, 14, boat);
  snapFlash.position.set(0, 0.9, -0.2);
  snapRing.position.copy(snapFlash.position);
  // On a wide screen the verse holds the middle, so all three threads bow
  // out to the left of him; on a phone they fan either side. Each word sits
  // beside its thread, at a different height, so none crowds another.
  var VOWS = [['mind', '#ffe27a', 'head', 'मन', -0.9, -1, 0.64], ['word', '#cfe6ff', 'mouth', 'बचन', -0.45, 0, 0.47], ['deed', '#ffa04a', 'palms', 'क्रम', 0, 1, 0.3]].map(function (q) {
    var label = sprite(wordTex(q[3], 256, 128, 78), '#ffffff', 1, 15);
    label.scale.set(1.5, 0.75, 1);
    return { track: q[0], line: comet(q[1], small ? 40 : 70, 4), from: q[2], label: label, wide: q[4], tall: q[5], at: q[6] };
  });
  var savior = fig(hanumanLeap(), { count: small ? 5000 : 9000, size: 0.02, whirl: 1.2, halo: B.flameTex, haloColor: '#ffb050' });
  savior.group.scale.setScalar(1.6);
  savior.group.rotation.y = YAW_F;

  // ── Each frame ─────────────────────────────────────────────────────────
  // Before the camera: the last shot sails with the boat.
  var FREE = SHOTS.free27, FREE_BASE = { pos: FREE.pos.clone(), look: FREE.look.clone(), tallPos: FREE.tallPos.clone(), tall: FREE.tall.clone() };
  var sailV = new THREE.Vector3();
  function sailAt(u, tr) { return sailV.copy(F).multiplyScalar(SAIL * Math.pow(smooth(0, 1, clamp(tr.sail(u), 0, 1)), 1.3)); }
  function pre(u, tr) {
    sailAt(u, tr);
    ['pos', 'look', 'tallPos', 'tall'].forEach(function (key) { FREE[key].copy(FREE_BASE[key]).add(sailV); });
  }

  var camR = new THREE.Vector3(), camUp = new THREE.Vector3(), ctl = new THREE.Vector3(), hp = new THREE.Vector3();
  function frame(u, time, dt, tr, camera, H) {
    function T(name) { return clamp(tr[name](u), 0, 1); }
    var tall = camera.aspect < 1, calm = Math.max(tr.calm(u), 0.02);
    camR.set(1, 0, 0).applyQuaternion(camera.quaternion);
    camUp.set(0, 1, 0).applyQuaternion(camera.quaternion);

    // ── The boat on the swell ────────────────────────────────────────────
    var bt = T('boat');
    boat.visible = bt > 0.001;
    var chainsOn = T('chains'), snapT = T('snap'), bound = chainsOn * (1 - smooth(0, 0.4, snapT));
    if (boat.visible) {
      boatPos.copy(BOAT_FROM).lerp(BOAT_AT, smooth(0, 1, T('boatIn'))).add(sailAt(u, tr));
      var w = waveHeight(B.SWELL, boatPos.x, boatPos.z, time, calm), toss = smooth(0, 1, T('storm')) * (1 - smooth(0, 1, T('dome')));
      boat.position.set(boatPos.x, w.h - 0.08 - 0.32 * bound, boatPos.z);
      boat.rotation.set(0, 0, 0);
      boat.rotation.y = YAW_F;
      boat.rotateX(-Math.atan(w.dz * F.z + w.dx * F.x) * 0.8 + Math.sin(time * 1.7) * 0.12 * toss);
      boat.rotateZ(Math.atan(w.dx * R.x + w.dz * R.z) * 0.8 + Math.sin(time * 1.3 + 1) * 0.16 * toss);
      boat.updateMatrixWorld(true);
      devotee.set(1, smooth(0, 1, bt));
    }

    // ── 21 ───────────────────────────────────────────────────────────────
    var gt = T('gate');
    gate.visible = gt > 0.001;
    if (gate.visible) {
      gate.position.y = lerp(-23, 0, smooth(0, 1, gt));
      var lv = smooth(0, 1, T('leave')), dr = smooth(0, 1, T('doors'));
      G.doors[0].rotation.y = 1.45 * dr;
      G.doors[1].rotation.y = -1.45 * dr;
      guard.set(T('guard'), 1);
      guard.group.rotation.y = -1.05 * lv;
      ramFig.set(T('ramIn'), 1);
      show(inner, dr * gt * (0.7 + 0.1 * Math.sin(time * 2)));
      inner.scale.setScalar(5.5);
      show(halo, gt * (0.35 + 0.4 * dr));
      gate.updateMatrixWorld(true);
      // The dark shapes, and the doorway turning them back.
      var it = T('intrude');
      barrierU.uA.value = gt * (1 - dr);
      HITS.forEach(function (h, i) {
        var p0 = h[2] - 0.3, p = clamp((it - p0) / 0.3, 0, 1), rip = (it - h[2]) / 0.25;
        barrierU.uHit.value[i].set(h[0], h[1], rip);
        var sp = intruders[i];
        sp.position.copy(FROM[i]).lerp(tmp.set(h[0], h[1], 0.9), smooth(0, 1, p));
        var gone = clamp(rip, 0, 1);
        sp.scale.setScalar(3.2 * (1 + 1.8 * gone));
        show(sp, smooth(0, 0.3, p) * (1 - gone) * 0.85 * (1 - dr));
      });
    }
    // The devotee's light goes in to Ram.
    var so = T('soul');
    if (so > 0.001 && so < 0.999 && gate.visible) {
      devoteeAt('heart', tmp);
      gate.localToWorld(tmp2.copy(RAM_HEART));
      ctl.copy(tmp).lerp(tmp2, 0.5).addScaledVector(UP, 5);
      var se = smooth(0, 1, so);
      hp.copy(tmp).multiplyScalar((1 - se) * (1 - se)).addScaledVector(ctl, 2 * se * (1 - se)).addScaledVector(tmp2, se * se);
      soul.position.copy(hp);
      show(soul, Math.sin(Math.PI * so) * 0.6 + 0.4 * (1 - so));
      soulTrail(tmp, ctl, tmp2, se, Math.sin(Math.PI * so), 0.35);
    } else { show(soul, 0); soulTrail(tmp, ctl, tmp2, 0, 0, 0.35); }

    // ── 22 ───────────────────────────────────────────────────────────────
    var st = smooth(0, 1, T('storm')), dm = smooth(0, 1, T('dome'));
    clouds.forEach(function (c) { c.visible = st > 0.002; c.material.opacity = st * 0.8; });
    // Lightning now and then, while the storm is open to us.
    var open = st * (1 - dm), ph = (time % 3.3) / 3.3, fl = open > 0.3 ? (ph < 0.025 || (ph > 0.05 && ph < 0.07) ? 1 : 0) : 0;
    bolt.visible = fl > 0;
    if (bolt.visible) {
      var baz = Math.atan2(F.x, F.z) + 0.1 + Math.floor(time / 3.3) % 3 * 0.2;
      bolt.position.set(Math.sin(baz) * 2200, 520, Math.cos(baz) * 2200);
      bolt.material.opacity = 0.95;
    }
    skyFlash.position.copy(bolt.position);
    show(skyFlash, fl * 0.5);
    rain.update({ dt: dt, wind: 0.6 }, camera.position, T('downpour') * (1 - dm), false);
    rain.lines.visible = T('downpour') * (1 - dm) > 0.001;
    var gi = T('giant');
    giant.group.position.y = P.GIANT.y + lerp(-22, -1, smooth(0, 1, gi));
    giant.group.updateMatrixWorld(true);
    giant.set(gi, 1);
    dome.visible = dm > 0.002;
    if (dome.visible) {
      dome.position.set(boat.position.x, 0, boat.position.z);
      dome.scale.setScalar(lerp(0.05, 1, Math.pow(dm, 0.6)));
      domeU.uA.value = dm;
      domeU.uTime.value = time;
    }
    var bl = T('bliss');
    show(lampGlow, (0.75 + 0.25 * Math.sin(time * 9)) * bt * (0.6 + 0.4 * bl));
    lotuses.forEach(function (lo) {
      var f = smooth(lo.at, lo.at + 0.6, bl);
      lo.f.set(f, 1);
      if (f <= 0.001) return;
      var lx = boat.position.x + R.x * lo.x + F.x * lo.z, lz = boat.position.z + R.z * lo.x + F.z * lo.z;
      lo.f.group.position.set(lx, waveHeight(B.SWELL, lx, lz, time, calm) - 0.05, lz);
      lo.f.group.updateMatrixWorld(true);
    });

    // ── 23 ───────────────────────────────────────────────────────────────
    var tj = T('tej'), hd = T('held');
    giant.group.localToWorld(tmp.set(0, 1.5, 0.25));
    var flare = smooth(0, 1, tj);
    tejRays.position.copy(tmp);
    tejGlow.position.copy(tmp);
    heartStar.position.copy(tmp);
    // As wide as the frame at most, wherever we watch from; a phone's frame
    // is far narrower.
    var span = camera.position.distanceTo(tmp) * (tall ? 0.45 : 1);
    tejRays.scale.setScalar(span * lerp(0.2, 1.5, flare));
    tejRays.material.rotation = time * 0.05;
    show(tejRays, flare * 0.75);
    tejGlow.scale.setScalar(span * lerp(0.2, 0.9, flare));
    show(tejGlow, flare * 0.55);
    heartStar.scale.setScalar(lerp(14, 7, hd) * (0.9 + 0.1 * Math.sin(time * 4)));
    show(heartStar, hd * (0.8 + 0.2 * Math.sin(time * 3)));
    giantU.uTint.value.setRGB(1 + 1.4 * flare + 0.25 * hd, 1 + 1.1 * flare + 0.15 * hd, 1 + 0.6 * flare);
    var rt = clamp(tr.roar(u), 0, 1);
    shocks.forEach(function (sh) {
      var q = clamp((rt - sh.lag) / (1 - sh.lag), 0, 1);
      sh.m.visible = q > 0.001 && q < 0.999;
      if (!sh.m.visible) return;
      var rad = 8 + Math.pow(q, 1.4) * 700;
      sh.m.position.set(P.GIANT.x, -1, P.GIANT.z);
      sh.m.scale.set(rad, 4 + 10 * (1 - q), rad);
      sh.m.material.uniforms.uA.value = Math.sin(Math.PI * Math.sqrt(q)) * 0.75;
    });
    skyRing.visible = rt > 0.001 && rt < 0.999;
    if (skyRing.visible) {
      skyRing.position.set(P.GIANT.x, 120, P.GIANT.z);
      skyRing.scale.setScalar(20 + Math.pow(rt, 1.2) * 900);
      skyRing.material.opacity = Math.sin(Math.PI * rt) * 0.8;
    }

    // ── 24 ───────────────────────────────────────────────────────────────
    var sp0 = T('spirits'), ga = smooth(0, 1, T('gather')), bn = smooth(0, 1, T('banish'));
    spirits.forEach(function (s, i) {
      var on = sp0 * (1 - bn);
      s.body.visible = s.eyes[0].visible = s.eyes[1].visible = on > 0.002;
      if (on <= 0.002) return;
      var a = s.a + time * s.spin, rad = lerp(15, 3.2, ga) + bn * bn * 60;
      s.body.position.set(boat.position.x + Math.cos(a) * rad, s.y + bn * 14, boat.position.z + Math.sin(a) * rad);
      s.body.scale.setScalar(s.s * (1 + bn));
      s.body.material.opacity = on * 0.8;
      // Two ember eyes on the side towards the boat.
      tmp.set(boat.position.x, s.body.position.y, boat.position.z).sub(s.body.position).normalize();
      s.eyes.forEach(function (e, j) {
        e.position.copy(s.body.position).addScaledVector(tmp, s.s * 0.2).addScaledVector(camR, (j - 0.5) * s.s * 0.17).addScaledVector(camUp, s.s * 0.08);
        e.scale.setScalar(s.s * 0.12);
        e.material.opacity = on * (0.75 + 0.25 * Math.sin(time * 7 + i));
      });
    });
    // The lamp gutters as they close in; the name rekindles it.
    lamp.scale.set(0.5, 0.7, 1).multiplyScalar(1 - 0.6 * ga * sp0 * (1 - bn) + 0.3 * T('name'));
    show(lamp, bt * (0.85 + 0.15 * Math.sin(time * 11) * Math.sin(time * 6.7)));
    var nm = T('name');
    nameMesh.visible = nm > 0.002;
    if (nameMesh.visible) {
      nameMesh.position.copy(boat.position).addScaledVector(UP, 3.2 + 0.4 * nm);
      nameMesh.quaternion.copy(camera.quaternion);
      nameU.uA.value = nm;
      nameU.uReveal.value = smooth(0, 1, T('nameReveal')) * 1.1;
    }
    nameBurst.position.copy(boat.position).addScaledVector(UP, 1.2);
    nameBurst.scale.setScalar(2 + 26 * bn);
    show(nameBurst, Math.sin(Math.PI * bn) * 0.8);

    // ── 25 ───────────────────────────────────────────────────────────────
    var th = T('thorns'), cu = T('cure'), sk = T('sick');
    thorns.forEach(function (t) {
      var burst = clamp((cu - t.at) / 0.1, 0, 1), on = th * (burst > 0 ? 0 : 1);
      t.s.position.copy(t.base).add(tmp.set(Math.sin(time * 0.6 + t.ph) * 0.12, Math.sin(time * 0.8 + t.ph * 2) * 0.1, 0));
      t.s.scale.setScalar(t.size * (0.9 + 0.1 * Math.sin(time * 3 + t.ph)));
      t.s.material.rotation = t.ph + time * 0.3;
      show(t.s, on * 0.95);
      t.spark.position.copy(t.s.position).addScaledVector(UP, burst * 0.8);
      t.spark.scale.setScalar(t.size * (1 + burst * 2.5));
      show(t.spark, th * Math.sin(Math.PI * burst));
    });
    var gold = smooth(0.5, 1, cu) * (1 - sk);
    bhaktU.uTint.value.setRGB(lerp(1, 0.5, sk) + 0.3 * gold, lerp(1, 0.52, sk) + 0.12 * gold, lerp(1, 0.66, sk) - 0.1 * gold);
    var ml = T('mala');
    mala.visible = ml > 0.002;
    if (mala.visible) {
      beadMat.opacity = ml;
      var turn = time * 0.45;
      for (k = 0; k < BEADS; k++) {
        var ba = k / BEADS * Math.PI * 2 + turn, rr = 1.08;
        var bx = Math.cos(ba) * rr, bz = Math.sin(ba) * rr, by = 0.92 + bz * 0.22;
        beadPos[k * 3] = bx; beadPos[k * 3 + 1] = by; beadPos[k * 3 + 2] = bz - 0.15;
        // The bead under the fingers, before him, burns brightest.
        var df = Math.atan2(Math.sin(ba - Math.PI / 2), Math.cos(ba - Math.PI / 2)), lit = 0.55 + 1.4 * Math.exp(-df * df * 30) + (k === 0 ? 0.8 : 0);
        beadCol[k * 3] = lit; beadCol[k * 3 + 1] = lit * 0.82; beadCol[k * 3 + 2] = lit * 0.5;
      }
      beadGeo.attributes.position.needsUpdate = true;
      beadGeo.attributes.color.needsUpdate = true;
    }
    var healing = ml * (cu > 0.001 && cu < 0.999 ? 1 : 0), pp = (time / 1.7) % 1;
    pulse.visible = healing > 0.002;
    pulse.scale.setScalar(0.8 + pp * 2.6);
    pulse.material.opacity = healing * (1 - pp) * 0.55;

    // ── 26 ───────────────────────────────────────────────────────────────
    var sv = T('savior'), dn = smooth(0, 1, T('saviorDown'));
    // He comes down from behind us and holds just above and ahead of the
    // boat, leading it.
    hp.copy(boat.position).addScaledVector(F, lerp(-24, 2.5, dn)).addScaledVector(UP, lerp(26, 4.4, dn)).addScaledVector(R, lerp(-6, 0, dn));
    savior.group.position.copy(hp);
    savior.group.updateMatrixWorld(true);
    savior.set(sv, 1);
    savior.group.localToWorld(tmp3.set(0, 1.15, 0.45));
    var vw = T('vows');
    VOWS.forEach(function (q) {
      var t = smooth(0, 1, T(q.track));
      devoteeAt(q.from, tmp);
      ctl.copy(tmp).lerp(tmp3, 0.45).addScaledVector(camR, tall ? q.tall * 2.4 : q.wide * 4.5).addScaledVector(UP, 1);
      q.line(tmp, ctl, tmp3, t, vw, 1);
      var lt = smooth(0, 0.4, t) * vw, a = q.at, b0 = (1 - a) * (1 - a), b1 = 2 * (1 - a) * a, b2 = a * a;
      // Its word on the outside of its thread.
      q.label.position.copy(tmp).multiplyScalar(b0).addScaledVector(ctl, b1).addScaledVector(tmp3, b2).addScaledVector(camR, tall ? (q.tall || 1) * 0.85 : -0.75);
      show(q.label, lt);
    });
    links.forEach(function (l, i) {
      var on = smooth(i / LINKS * 0.8, i / LINKS * 0.8 + 0.2, chainsOn);
      l.m.visible = on > 0.001 && snapT < 0.999;
      if (!l.m.visible) return;
      var fly = snapT * snapT;
      l.m.position.copy(l.at).addScaledVector(l.out, fly * 9).addScaledVector(UP, fly * 3);
      l.m.quaternion.copy(l.q);
      l.m.rotateY(l.spin * snapT);
      l.m.scale.setScalar(on * (1 - smooth(0.4, 1, snapT)));
    });
    show(snapFlash, Math.sin(Math.PI * snapT) * 0.9);
    snapFlash.scale.setScalar(4 + 10 * snapT);
    show(snapRing, Math.sin(Math.PI * snapT) * 0.8);
    snapRing.scale.setScalar(2 + 22 * snapT);

    cast.update(time, camera, H);
  }
  return { pre: pre, frame: frame };
}
