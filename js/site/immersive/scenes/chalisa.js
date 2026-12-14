/*
 * Scene for "Hanuman Chalisa": the shore, the sea and Lanka, night to morning.
 *
 * A small stone shrine on a sea cliff, a saffron pennant on a bamboo pole
 * beside it, a diya at the door. Out over the water, on the far horizon,
 * the golden city of Lanka. Figures appear as light (../figures.js).
 *
 * दोहा 1   Under the porch, the guru's padukas on a lotus and a dusty
 *          mirror. Gold dust lifts from the padukas and polishes the mirror
 *          clean; in it Ram appears, bow in hand; four fruits of light rise.
 * दोहा 2   बुद्धिहीन: grey motes of sorrow hang in the air. सुमिरौं पवन-कुमार:
 *          the wind rises off the sea and gathers into Hanuman at the cliff
 *          edge, mace on his shoulder. बल बुधि बिद्या: strength, wisdom and
 *          knowledge come to us as three lights; हरहु कलेस: the wind blows
 *          the grey motes away as sparks.
 * 1        Hanuman stands in light at the cliff edge.
 * 2-8      a portrait of him, each line staged in turn: Ram and Anjani in
 *          the sky, lightning, gold, the banner and thread, Shiva and
 *          Kesari, lamps over land and sea, the path to Lanka, and Ram,
 *          Lakshman and Sita in his heart (./chalisa-portrait.js).
 * 9-10     to Lanka and back: Sita in the Ashoka grove and Hanuman before
 *          her, tiny; he grows huge, his tail ablaze, and sets the city on
 *          fire; the asuras burst into embers under his mace; at home on the
 *          cliff he kneels before Ram with Sita's jewel (./chalisa-lanka.js).
 * 11-17    Ram's court on the cliff top and the sky over the sea: the herb
 *          mountain and Lakshman revived; the embrace; Bharat; Shesha
 *          singing; the gods; the guardians and the pillar of light; Sugriva's
 *          throne; Vibhishan crowned and Lanka's crown (./chalisa-praise.js).
 * 18-20    the child Hanuman leaps for the rising sun and swallows it;
 *          Ram's ring at his mouth, he leaps the ocean and we chase him; a
 *          wall of crags softens before him and a path of light opens to
 *          Lanka (./chalisa-sun.js).
 * 21-26    one devotee in a small boat with a lamp: Ram's gate rises from
 *          the sea with Hanuman guarding it, and opens at his leave; a storm,
 *          and Hanuman's dome of refuge over the boat; his splendour drawn in
 *          and his roar shaking sea and sky; spirits flung away by his name;
 *          a mala of light curing pain; chains of trouble bursting as mind,
 *          word and deed reach him (./chalisa-refuge.js).
 * 27-32    on the open sea on the way home: Ram as the ascetic king over all
 *          and Hanuman's stair of his works; wishes as floating lamps and the
 *          tree of fruit; the wheel of the four ages and light over the
 *          world; sages guarded and asuras burst; eight lamps and nine jewels
 *          and Sita's boon; Ram's name rising from a kalash, and Hanuman his
 *          servant (./chalisa-glory.js).
 * 33-40    the boat sails for home, a verse nearer the shore each time: the
 *          song that reaches Ram and the shades of past births melting;
 *          Raghubar's city and the child born a devotee; the scattered mind
 *          gathered into an aarti and the sea of lotuses; the thorns cut by
 *          one sweep of the mace; जय three times and the guru's grace; the
 *          cage, the hundred beads and bliss; the Chalisa's verses rising
 *          into a ring under Shiva's eye; at the shrine, Tulsidas, and
 *          Hanuman going into his heart (./chalisa-home.js).
 * दोहा     the shrine in full morning, marigold petals falling: the wind
 *          gathers into Hanuman, Ram, Lakshman and Sita stand behind him, and
 *          all of them draw into one light that comes to us.
 *
 * The engine samples keyframes with an ease between every row, which would
 * stop the flight at each one; this scene keeps its own tracks instead,
 * read from f.u with monotone cubic interpolation, so motion carries
 * through. keys() hands it the timeline (start/end of each panel).
 * Panels: 0-1 the opening dohas, 2-41 the chaupais 1-40, 42 the last doha.
 */
import { THREE, isSmall, makeRenderer, fitCamera, tinted, merge, softSprite, starField, terrain,
         broadleafGeometry, scatter, particleField, oceanMaterial, oceanMesh, disposeAll } from '../kit.js';
import { lightFigure, hanuman, hanumanBody, hanumanArm, ram, sharedUniforms, surfaceArea } from '../figures.js';
import * as portrait from './chalisa-portrait.js';
import * as lanka from './chalisa-lanka.js';
import * as praise from './chalisa-praise.js';
import * as sun from './chalisa-sun.js';
import * as refuge from './chalisa-refuge.js';
import * as glory from './chalisa-glory.js';
import * as home from './chalisa-home.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp, rng = PI.util.rng;

// ── Layout (metres): the sea lies towards -z, Lanka far out on it ─────────
var LANKA = new THREE.Vector3(320, 0, -2300);
var SUN_AZ = -0.16;                        // radians left of straight out to sea
var SWELL = [[1, 0.3, 0.11, 0.42, 0.55], [-0.4, 1, 0.17, 0.26, 0.75], [0.7, -0.8, 0.29, 0.12, 1.05], [0.2, 1, 0.34, 0.06, 1.4]];
var TL = null;                             // the timeline, from keys()

function edgeZ(x) { return -4 + 6 * Math.sin(x * 0.013) + 3 * Math.sin(x * 0.031 + 1); }
function bumps(x, z) { return Math.sin(x * 0.021) * Math.sin(z * 0.017) * 2.4 + Math.sin(x * 0.07 + z * 0.05) * 0.6; }
function height(x, z) {
  var d = z - edgeZ(x), top = 14 + bumps(x, z) * 0.5 + Math.max(0, z - 80) * 0.04 + Math.max(0, bumps(x * 0.3, z * 0.3)) * Math.max(0, z - 120) * 0.03;
  if (d >= 0) return top - Math.max(0, 3 - d) * 0.35;
  if (d < -16) return -7;
  // The cliff: steep at the top, a rubble slope into the water.
  var t = 1 + d / 16;
  return lerp(-7, top - 1, Math.pow(t, 3.2)) + Math.sin(x * 0.9 + z) * 0.4 * t;
}
var SHRINE = new THREE.Vector3(-10, 0, 6);
SHRINE.y = height(SHRINE.x, SHRINE.z);
var SHRINE_TURN = -Math.PI / 4;            // its door looks out to sea, a little east
var FLAG = new THREE.Vector3(0.5, 0, 1);
FLAG.y = height(FLAG.x, FLAG.z);
// Shrine-local coordinates (its door towards -z) in the world.
function shrineToWorld(x, y, z) {
  var c = Math.cos(SHRINE_TURN), s = Math.sin(SHRINE_TURN);
  return new THREE.Vector3(SHRINE.x + c * x + s * z, SHRINE.y + y, SHRINE.z - s * x + c * z);
}
// Under the porch: the padukas on their lotus, the mirror behind them.
var PADUKA = new THREE.Vector3(0.35, 0.8, -3.75), MIRROR = new THREE.Vector3(0.75, 0.8, -3.0), MR = 0.36;
// Hanuman's light gathers at the cliff edge with the sea behind him.
var HANU = new THREE.Vector3(6.4, 0, 0.6);
HANU.y = height(HANU.x, HANU.z) - 0.1;
var HANU_SCALE = 1.8;
// Set pieces the camera leaves the path for: where it stands, what it
// looks at, and on a portrait screen (verse centred) where it stands and
// looks so the subject sits above the verse.
var SHOTS = {
  altar: { pos: shrineToWorld(0.2, 1.95, -6.1), look: shrineToWorld(-0.3, 1.45, -3.3),
           tallPos: shrineToWorld(0.45, 2.5, -7.4), tall: shrineToWorld(0.55, -0.22, -3.75) },
  cliff: { pos: new THREE.Vector3(8.2, HANU.y + 2.1, 11.2), look: new THREE.Vector3(3.4, HANU.y + 2.6, 0.5),
           tallPos: new THREE.Vector3(8.74, HANU.y + 1.7, 14.4), tall: new THREE.Vector3(6.4, HANU.y - 4.0, 0.6) }
};
// Hanuman faces the cliff shot; the later sections move round him.
var HANU_FACE = Math.atan2(SHOTS.cliff.pos.x - HANU.x, SHOTS.cliff.pos.z - HANU.z);
// Where to look from P so that Q lands at (nx, ny) on screen (-1..1): on a
// desktop (55°, 4:3) or a phone (70°, portrait, which frame() tilts up 0.06).
var AIM_CAM = null;
function aim(P, Q, nx, ny, tall) {
  var cam = AIM_CAM || (AIM_CAM = new THREE.PerspectiveCamera());
  cam.fov = tall ? 70 : 55;
  cam.aspect = tall ? 375 / 812 : 4 / 3;
  cam.updateProjectionMatrix();
  cam.rotation.order = 'YXZ';
  cam.position.copy(P);
  var L = Q.clone(), q = new THREE.Vector3(), rt = new THREE.Vector3(), up = new THREE.Vector3();
  var d = P.distanceTo(Q), ty = Math.tan(cam.fov * Math.PI / 360), tx = ty * cam.aspect;
  for (var i = 0; i < 10; i++) {
    cam.lookAt(L);
    if (tall) cam.rotateX(0.06);
    cam.updateMatrixWorld(true);
    q.copy(Q).project(cam);
    rt.set(1, 0, 0).applyQuaternion(cam.quaternion);
    up.set(0, 1, 0).applyQuaternion(cam.quaternion);
    L.addScaledVector(rt, (q.x - nx) * tx * d).addScaledVector(up, (q.y - ny) * ty * d);
  }
  return L;
}
(function () {
  var C = { HANU: HANU, FACE: HANU_FACE, LANKA: LANKA, height: height, aim: aim, SUN_AZ: SUN_AZ, SHRINE: SHRINE, toShrine: shrineToWorld };
  Object.assign(SHOTS, portrait.shots(C), lanka.shots(C), praise.shots(C), sun.shots(C), refuge.shots(C), glory.shots(C), home.shots(C));
})();
var SHOT_NAMES = Object.keys(SHOTS);

// The flight: from behind the shrine, off the cliff, out to Lanka, round
// and home to hang just off the cliff facing the shrine.
var PATH = new THREE.CatmullRomCurve3([
  [8, 19, 24], [9, 19.5, 8], [7, 21, -9], [-10, 30, -120], [90, 32, -980],
  [60, 90, -1840], [-80, 75, -1560], [-70, 45, -640], [-16, 32, -66], [-7, 25, -16]
].map(function (p) { return new THREE.Vector3(p[0], p[1], p[2]); }), false, 'centripetal');
// Distance along PATH (0..1) at control point k (0..9, fractions between),
// so the camera can be keyed by point but moved by distance, smoothly.
var KNOT = null;
function knot(k) {
  if (!KNOT) KNOT = PATH.getLengths(900);
  var x = clamp(k, 0, 9) * 100, i = Math.min(Math.floor(x), 899);
  return lerp(KNOT[i], KNOT[i + 1], x - i) / KNOT[900];
}

// ── Tracks: [unit, value] pairs read with monotone cubic interpolation ──
function track(pts) {
  var n = pts.length, xs = pts.map(function (p) { return p[0]; }), ys = pts.map(function (p) { return p[1]; });
  var d = [], m = [];
  for (var i = 0; i < n - 1; i++) d.push((ys[i + 1] - ys[i]) / Math.max(xs[i + 1] - xs[i], 1e-6));
  m[0] = d[0] || 0;
  m[n - 1] = d[n - 2] || 0;
  for (i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
  for (i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = m[i + 1] = 0; continue; }
    var a = m[i] / d[i], b = m[i + 1] / d[i], s = a * a + b * b;
    if (s > 9) { var t = 3 / Math.sqrt(s); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
  }
  return function (x) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    var k = 0;
    while (x > xs[k + 1]) k++;
    var h = xs[k + 1] - xs[k], t = (x - xs[k]) / h, t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * ys[k] + (t3 - 2 * t2 + t) * h * m[k] + (-2 * t3 + 3 * t2) * ys[k + 1] + (t3 - t2) * h * m[k + 1];
  };
}

function tracks(T) {
  var S = T.start, E = T.end, END = T.total;
  var o = {
    // Where the camera is, by PATH's control points (0..9); see knot().
    cam: [[0, 0], [0.7, 0.04], [E(9), 0.63], [E(18), 1.62], [E(19), 2.0], [S(20) + 0.25, 2.12], [E(20), 3.7],
          [E(23), 4.6], [E(26), 5.0], [E(31), 6.0], [E(37), 7.75], [E(41), 8.8], [END, 9]],
    // How much the view turns towards Lanka instead of along the path.
    gaze: [[0, 0], [E(2), 0], [S(4), 0.15], [S(10), 0.3], [S(10) + 0.6, 0.75], [E(11), 0.6], [S(12) + 0.4, 0.25], [E(18), 0.1], [E(19), 0.05],
           [E(20), 0.45], [E(23), 0.6], [E(26), 0.75], [E(28), 0.6], [E(31), 0.1], [END, 0]],
    yaw: [[0, 0], [E(2), 0], [S(4), 0.05], [E(12), 0.05], [S(20), 0], [END, 0]],
    pitch: [[0, 0], [E(2), 0], [S(4), -0.08], [E(12), 0], [S(20) + 0.6, 0], [S(21), 0.03], [E(21), 0.03],
            [E(22), -0.06], [E(41), -0.04], [END, 0.02]],
    // The sea: still for the first doha; a storm in 22 that stills under
    // Hanuman's refuge; heaving at his roar in 23.
    calm: [[0, 1], [S(0) + 0.3, 1], [E(0) - 0.3, 0.04], [S(2), 0.08], [E(17), 0.25], [E(20), 0.55], [S(23), 0.6],
           [S(23) + 0.35, 2.0], [S(23) + 0.55, 2.0], [S(23) + 0.85, 0.45], [S(24) + 0.75, 0.5], [S(24) + 1.0, 2.4],
           [E(24), 1.1], [E(26), 0.7],
           // ...and still as glass in 35, a mind gathered.
           [S(36) - 0.1, 0.42], [S(36) + 0.55, 0.03], [S(36) + 1.35, 0.03], [S(37) + 0.3, 0.45], [END, 0.35]],
    wind: [[0, 0.12], [E(0), 0.12], [S(1) + 0.5, 0.85], [E(9), 0.55], [E(20), 0.8], [E(26), 0.5], [END, 0.45]],
    motes: [[0, 0], [S(0) + 0.6, 0.15], [E(1), 0.4], [S(3), 1], [E(9), 0.9], [E(10), 0.15], [E(37), 0.2], [S(41), 0.8], [END, 0.6]],
    dawn: [[0, 0], [E(1), 0], [E(9), 0.2], [E(17), 0.38], [S(19) + 0.3, 0.46], [E(19), 0.5], [E(23), 0.6], [E(31), 0.8], [E(41), 0.97], [END, 1]],
    fire: [[0, 0], [S(10) + 1.0, 0], [S(10) + 1.55, 1], [E(11), 0.9], [E(13), 0.3], [E(18), 0], [END, 0]],
    sun: [[0, 0], [S(19) - 0.1, 0], [S(19) + 0.45, 0.3], [E(19), 0.36], [E(23), 0.45], [E(31), 0.65], [END, 1]],
    roar: [[0, 0], [S(24) + 0.72, 0], [S(24) + 1.45, 1], [END, 1]],
    petals: [[0, 0], [S(41), 0], [S(42), 0.35], [E(42), 1], [END, 1]],
    // ── The opening dohas ──────────────────────────────────────────────
    // Weights of the set-piece shots (the portrait's take over from the cliff).
    shot_altar: [[0, 1], [E(0) - 0.1, 1], [S(1) + 0.55, 0], [END, 0]],
    shot_cliff: [[0, 0], [E(0) - 0.1, 0], [S(1) + 0.55, 1], [E(2) - 0.15, 1], [S(3) + 0.4, 0], [END, 0]],
    dust: [[0, 0], [S(0) + 0.05, 0], [S(0) + 0.65, 1], [END, 1]],        // gold dust lifts from the padukas
    polish: [[0, 0], [S(0) + 0.4, 0], [S(0) + 0.95, 1], [END, 1]],      // and wipes the mirror clean
    vision: [[0, 0], [S(0) + 0.85, 0], [S(0) + 1.2, 1], [S(1) + 0.2, 1], [S(1) + 0.6, 0], [END, 0]],
    fruits: [[0, 0], [S(0) + 1.05, 0], [S(0) + 1.5, 1], [S(1) + 0.2, 1], [S(1) + 0.6, 0], [END, 0]],
    sorrow: [[0, 0], [S(1) + 0.05, 0], [S(1) + 0.45, 1], [END, 1]],     // grey motes: without wisdom
    hanu: [[0, 0], [S(1) + 0.4, 0], [S(1) + 1.05, 1], [E(9), 1], [S(10) + 0.6, 0], [END, 0]],
    gifts: [[0, 0], [S(1) + 0.95, 0], [S(1) + 1.45, 1], [END, 1]],      // strength, wisdom, knowledge
    clear: [[0, 0], [S(1) + 1.2, 0], [E(1) - 0.05, 1], [END, 1]]        // sorrows blown away
  };
  // The set pieces' own tracks; a name used twice would silently drive one
  // piece with the other's timing.
  [portrait.tracks(S, E, END), lanka.tracks(S, E, END), praise.tracks(S, E, END), sun.tracks(S, E, END),
   refuge.tracks(S, E, END), glory.tracks(S, E, END), home.tracks(S, E, END)].forEach(function (part) {
    Object.keys(part).forEach(function (k) {
      if (k in o) console.warn('chalisa: track "' + k + '" is defined twice');
      o[k] = part[k];
    });
  });
  o.cam = o.cam.map(function (k) { return [k[0], knot(k[1])]; });
  var out = {};
  Object.keys(o).forEach(function (k) { out[k] = track(o[k]); });
  return out;
}

// ── Sounds ───────────────────────────────────────────────────────────────
var bell = PI.sounds.templeBell, bells = PI.sounds.templeBells, conch = PI.sounds.conch;
// The roar: a sub-bass growl under a swept band of noise.
function roar(ac, out) {
  var t = ac.currentTime, dur = 3.2, n = Math.floor(ac.sampleRate * dur);
  var buf = ac.createBuffer(1, n, ac.sampleRate), ch = buf.getChannelData(0), last = 0;
  for (var i = 0; i < n; i++) { last = last * 0.96 + (Math.random() * 2 - 1) * 0.04; ch[i] = last * 6; }
  var src = ac.createBufferSource(), lp = ac.createBiquadFilter(), g = ac.createGain();
  src.buffer = buf;
  lp.type = 'lowpass';
  lp.frequency.setValueAtTime(220, t);
  lp.frequency.exponentialRampToValueAtTime(900, t + 0.5);
  lp.frequency.exponentialRampToValueAtTime(120, t + dur);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.9, t + 0.25);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(lp);
  lp.connect(g);
  g.connect(out);
  src.start(t);
  var o = ac.createOscillator(), og = ac.createGain(), ol = ac.createBiquadFilter();
  o.type = 'sawtooth';
  o.frequency.setValueAtTime(70, t);
  o.frequency.exponentialRampToValueAtTime(42, t + dur);
  ol.type = 'lowpass';
  ol.frequency.value = 260;
  og.gain.setValueAtTime(0.0001, t);
  og.gain.exponentialRampToValueAtTime(0.35, t + 0.2);
  og.gain.exponentialRampToValueAtTime(0.0001, t + dur * 0.9);
  o.connect(ol);
  ol.connect(og);
  og.connect(out);
  o.start(t);
  o.stop(t + dur);
}

// A blow of the mace: a falling thump under a short crack.
function thud(ac, out) {
  var t = ac.currentTime, o = ac.createOscillator(), g = ac.createGain();
  o.type = 'sine';
  o.frequency.setValueAtTime(120, t);
  o.frequency.exponentialRampToValueAtTime(36, t + 0.4);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.7, t + 0.01);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.55);
  o.connect(g);
  g.connect(out);
  o.start(t);
  o.stop(t + 0.6);
  var n = Math.floor(ac.sampleRate * 0.18), buf = ac.createBuffer(1, n, ac.sampleRate), ch = buf.getChannelData(0);
  for (var i = 0; i < n; i++) ch[i] = (Math.random() * 2 - 1) * Math.exp(-i / ac.sampleRate * 40);
  var src = ac.createBufferSource(), bp = ac.createBiquadFilter(), ng = ac.createGain();
  src.buffer = buf;
  bp.type = 'bandpass';
  bp.frequency.value = 900;
  ng.gain.value = 0.35;
  src.connect(bp);
  bp.connect(ng);
  ng.connect(out);
  src.start(t);
}
// Fire catching across a city: a rushing swell with crackles in it.
function blaze(ac, out) {
  var t = ac.currentTime, dur = 3.4, n = Math.floor(ac.sampleRate * dur);
  var buf = ac.createBuffer(1, n, ac.sampleRate), ch = buf.getChannelData(0), last = 0;
  for (var i = 0; i < n; i++) {
    last = last * 0.9 + (Math.random() * 2 - 1) * 0.1;
    ch[i] = last * 3 + (Math.random() < 0.0012 ? (Math.random() * 2 - 1) * 0.9 : 0);
  }
  var src = ac.createBufferSource(), lp = ac.createBiquadFilter(), g = ac.createGain();
  src.buffer = buf;
  lp.type = 'lowpass';
  lp.frequency.setValueAtTime(300, t);
  lp.frequency.exponentialRampToValueAtTime(2200, t + 1.2);
  lp.frequency.exponentialRampToValueAtTime(500, t + dur);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.5, t + 0.9);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(lp);
  lp.connect(g);
  g.connect(out);
  src.start(t);
}
// A flight passing overhead: a band of wind swept up and down.
function whoosh(ac, out) {
  var t = ac.currentTime, dur = 2.4, n = Math.floor(ac.sampleRate * dur);
  var buf = ac.createBuffer(1, n, ac.sampleRate), ch = buf.getChannelData(0);
  for (var i = 0; i < n; i++) ch[i] = Math.random() * 2 - 1;
  var src = ac.createBufferSource(), bp = ac.createBiquadFilter(), g = ac.createGain();
  src.buffer = buf;
  bp.type = 'bandpass';
  bp.Q.value = 1.4;
  bp.frequency.setValueAtTime(260, t);
  bp.frequency.exponentialRampToValueAtTime(1500, t + dur * 0.45);
  bp.frequency.exponentialRampToValueAtTime(320, t + dur);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.4, t + dur * 0.45);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  src.connect(bp);
  bp.connect(g);
  g.connect(out);
  src.start(t);
}
// A swallow: a soft tone dropping away.
function gulp(ac, out) {
  var t = ac.currentTime, o = ac.createOscillator(), g = ac.createGain();
  o.type = 'sine';
  o.frequency.setValueAtTime(330, t);
  o.frequency.exponentialRampToValueAtTime(60, t + 0.4);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.5, t + 0.03);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.5);
  o.connect(g);
  g.connect(out);
  o.start(t);
  o.stop(t + 0.55);
}
// Many voices: a low chord of slightly detuned tones swelling and fading.
function hum(ac, out) {
  var t = ac.currentTime, dur = 5;
  [110, 110.6, 165, 164.4, 220, 220.9, 277.2, 330].forEach(function (f, i) {
    var o = ac.createOscillator(), g = ac.createGain();
    o.type = i % 2 ? 'triangle' : 'sine';
    o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(0.05, t + 1.6);
    g.gain.setValueAtTime(0.05, t + dur - 1.8);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g);
    g.connect(out);
    o.start(t);
    o.stop(t + dur + 0.05);
  });
}
// A veena: a few plucked strings, each a bright attack ringing down.
function veena(ac, out) {
  [[293.7, 0], [440, 0.32], [392, 0.6], [587.3, 0.95]].forEach(function (nt) {
    var t = ac.currentTime + nt[1];
    [[1, 0.16], [2, 0.08], [3, 0.05], [4.02, 0.03]].forEach(function (h) {
      var o = ac.createOscillator(), g = ac.createGain();
      o.type = 'sine';
      o.frequency.setValueAtTime(nt[0] * h[0] * 1.01, t);
      o.frequency.exponentialRampToValueAtTime(nt[0] * h[0], t + 0.08);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(h[1], t + 0.005);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 2.2 / h[0]);
      o.connect(g);
      g.connect(out);
      o.start(t);
      o.stop(t + 2.3);
    });
  });
}
// Thunder for the thunderbolt body: a crack, then a low roll.
function thunder(ac, out) {
  var t = ac.currentTime, dur = 2.6, n = Math.floor(ac.sampleRate * dur);
  var buf = ac.createBuffer(1, n, ac.sampleRate), ch = buf.getChannelData(0), last = 0;
  for (var i = 0; i < n; i++) {
    var x = i / ac.sampleRate, w = Math.random() * 2 - 1;
    last = last * 0.985 + w * 0.015;
    ch[i] = w * Math.exp(-x * 30) * 0.5 + last * 7 * Math.exp(-x * 1.4) * (0.6 + 0.4 * Math.sin(x * 9));
  }
  var src = ac.createBufferSource(), lp = ac.createBiquadFilter(), g = ac.createGain();
  src.buffer = buf;
  lp.type = 'lowpass';
  lp.frequency.setValueAtTime(2400, t);
  lp.frequency.exponentialRampToValueAtTime(180, t + 0.6);
  g.gain.value = 0.55;
  src.connect(lp);
  lp.connect(g);
  g.connect(out);
  src.start(t);
}

// ── Geometry helpers ─────────────────────────────────────────────────────
function box(geos, x0, x1, y0, y1, z0, z1, color) {
  geos.push(tinted(new THREE.BoxGeometry(Math.abs(x1 - x0), y1 - y0, Math.abs(z1 - z0))
    .translate((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), color));
}

// A curvilinear Nagara spire with its amalaka and finial.
function spire(geos, x, y, z, rad, h, color, top) {
  var pts = [];
  for (var i = 0; i <= 10; i++) {
    var t = i / 10 * 0.92;
    pts.push(new THREE.Vector2(rad * Math.pow(Math.cos(t * Math.PI / 2), 0.75), t * h));
  }
  geos.push(tinted(new THREE.LatheGeometry(pts, 8).translate(x, y, z), color));
  var y1 = y + h * 0.92;
  geos.push(tinted(new THREE.CylinderGeometry(rad * 0.34, rad * 0.34, h * 0.05, 12).translate(x, y1 + h * 0.02, z), color));
  geos.push(tinted(new THREE.ConeGeometry(rad * 0.12, h * 0.14, 6).translate(x, y1 + h * 0.11, z), top || color));
}

// The shrine, in its own frame: plinth and steps, sanctum with its spire,
// a pillared porch towards -z, the door painted sindoor orange.
function shrineGeometry() {
  var g = [], W = '#d9cdb6', D = '#b8a98e', S = '#e0601a', x = 0, y = -0.6, z = 0;
  box(g, x - 4, x + 4, y, y + 1.4, z - 4.5, z + 3.5, D);
  for (var k = 0; k < 3; k++) box(g, x - 1.4, x + 1.4, y, y + 1.4 - (k + 1) * 0.4, z - 4.5 - (k + 1) * 0.45, z - 4.5 - k * 0.45, D);
  box(g, x - 2.6, x + 2.6, y + 1.4, y + 5.4, z - 1.4, z + 3.2, W);
  spire(g, x, y + 5.4, z + 0.9, 2.7, 7.5, W, '#d8a030');
  // Porch: a flat roof on four pillars.
  [[-1.9, -4.1], [1.9, -4.1], [-1.9, -1.6], [1.9, -1.6]].forEach(function (p) {
    g.push(tinted(new THREE.CylinderGeometry(0.2, 0.24, 3.0, 8).translate(x + p[0], y + 2.9, z + p[1]), W));
  });
  box(g, x - 2.4, x + 2.4, y + 4.4, y + 4.8, z - 4.5, z - 1.2, D);
  g.push(tinted(new THREE.ConeGeometry(2.4, 1.3, 4).rotateY(Math.PI / 4).translate(x, y + 5.45, z - 2.85), W));
  // Door frame in sindoor, a dark doorway.
  box(g, x - 1.05, x + 1.05, y + 1.4, y + 4.0, z - 1.48, z - 1.38, S);
  box(g, x - 0.75, x + 0.75, y + 1.4, y + 3.65, z - 1.52, z - 1.46, '#1a0e08');
  // A mace leaning by the door: gilded head on a long shaft.
  var mace = [tinted(new THREE.CylinderGeometry(0.06, 0.08, 2.0, 6).translate(0, 1.0, 0), '#8a5a20'),
              tinted(new THREE.SphereGeometry(0.42, 10, 8).scale(1, 1.15, 1).translate(0, 2.3, 0), '#d8a030'),
              tinted(new THREE.ConeGeometry(0.12, 0.35, 6).translate(0, 2.9, 0), '#d8a030')];
  mace.forEach(function (m) { m.rotateZ(-0.22).translate(x + 1.6, y + 1.4, z - 1.2); g.push(m); });
  return merge(g);
}

// A hanging temple bell, under the porch.
function bellGeometry() {
  var pts = [[0, 0.5], [0.12, 0.48], [0.2, 0.36], [0.23, 0.1], [0.3, 0], [0.27, -0.02], [0, 0.02]]
    .map(function (p) { return new THREE.Vector2(p[0], p[1]); });
  return merge([tinted(new THREE.LatheGeometry(pts, 14), '#c89038'),
                tinted(new THREE.CylinderGeometry(0.01, 0.01, 0.9, 4).translate(0, 0.95, 0), '#3a2a1c')]);
}

// A pennant: triangular, pinned to the pole along its left edge.
function flagGeometry(len, h) {
  var geo = new THREE.PlaneGeometry(len, h, 24, 8).translate(len / 2, 0, 0), p = geo.attributes.position;
  for (var i = 0; i < p.count; i++) p.setY(i, p.getY(i) * (1 - 0.9 * p.getX(i) / len));
  return geo;
}

// Lanka: a hilly island with a golden city climbing it.
function lankaGeometry(r) {
  var g = [], pts = [];
  for (var i = 0; i <= 14; i++) {
    var t = i / 14;
    pts.push(new THREE.Vector2(280 * (1 - t) + 20, -12 + 130 * Math.pow(Math.sin(t * Math.PI / 2), 1.6)));
  }
  pts.push(new THREE.Vector2(0, 118));
  var hill = new THREE.LatheGeometry(pts, 28).toNonIndexed(), hp = hill.attributes.position;
  for (i = 0; i < hp.count; i++) {
    var hx = hp.getX(i), hz = hp.getZ(i), rr = Math.hypot(hx, hz), a = Math.atan2(hz, hx);
    hp.setY(i, hp.getY(i) + Math.sin(a * 3) * 12 * (rr / 300) + Math.sin(a * 7 + 1) * 6);
  }
  hill.computeVertexNormals();
  g.push(tinted(hill, '#5e6a46'));
  function hillY(rr) { return -12 + 130 * Math.pow(Math.sin((1 - (rr - 20) / 280) * Math.PI / 2), 1.6); }
  var gold = ['#c8952e', '#b0802a', '#d8a83a', '#a8742a'];
  for (i = 0; i < 260; i++) {
    var rad = 30 + Math.pow(r(), 0.8) * 210, ang = r() * Math.PI * 2;
    var x = Math.cos(ang) * rad, z = Math.sin(ang) * rad, y = hillY(rad) - 3, w = 6 + r() * 12, h = 8 + r() * 26 * (1.2 - rad / 260);
    var col = gold[i % 4];
    box(g, x - w / 2, x + w / 2, y, y + h, z - w / 2, z + w / 2, col);
    if (r() < 0.35) spire(g, x, y + h, z, w * 0.45, w * 1.4, col, '#ffd060');
    else if (r() < 0.4) g.push(tinted(new THREE.SphereGeometry(w * 0.4, 8, 4, 0, Math.PI * 2, 0, Math.PI / 2).translate(x, y + h, z), col));
  }
  // The palace crowning the hill.
  box(g, -26, 26, 100, 126, -26, 26, '#d8a83a');
  spire(g, 0, 126, 0, 20, 60, '#e0b040', '#ffe080');
  [[-18, -18], [18, -18], [-18, 18], [18, 18]].forEach(function (c) { spire(g, c[0], 126, c[1], 7, 26, '#d8a83a', '#ffe080'); });
  return merge(g).translate(LANKA.x, 0, LANKA.z);
}

function renderer3d(canvas, scene, env) {
  var small = isSmall(), r = rng(1104), tmpV3 = new THREE.Vector3();
  var TLx = TL || { start: function () { return 0; }, end: function () { return 0; }, total: 1 };
  var tr = tracks(TLx), HANU_GONE = TLx.end(9);   // after the portrait Hanuman fades away
  var gl = makeRenderer(canvas, { clear: '#0a0d20' });
  var world = new THREE.Scene();
  world.fog = new THREE.FogExp2('#1a1a3a', 0.00055);
  var camera = new THREE.PerspectiveCamera(55, 1, 0.3, 9000);
  camera.rotation.order = 'YXZ';

  // ── Sky: gradient, sun glow, the fire's glow over Lanka; stars; the sun ─
  var sky = new THREE.Group();
  world.add(sky);
  var lankaDir = LANKA.clone().normalize();
  var skyU = {
    uTop: { value: new THREE.Color() }, uMid: { value: new THREE.Color() }, uHor: { value: new THREE.Color() },
    uGlow: { value: new THREE.Color() }, uSunCol: { value: new THREE.Color() }, uSun: { value: new THREE.Vector3(0, -0.1, -1) },
    uFire: { value: 0 }, uLanka: { value: new THREE.Vector2(lankaDir.x, lankaDir.z).normalize() }
  };
  sky.add(new THREE.Mesh(new THREE.SphereGeometry(5000, 32, 16), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, uniforms: skyU,
    vertexShader: 'varying vec3 vP; void main(){ vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform vec3 uTop; uniform vec3 uMid; uniform vec3 uHor; uniform vec3 uGlow; uniform vec3 uSunCol; uniform vec3 uSun;\n' +
      'uniform float uFire; uniform vec2 uLanka; varying vec3 vP;\n' +
      'void main(){ vec3 d = normalize(vP); float h = max(d.y, 0.0);\n' +
      ' vec3 c = mix(uHor, uMid, smoothstep(0.0, 0.16, h)); c = mix(c, uTop, smoothstep(0.12, 0.65, h));\n' +
      ' vec2 dz = normalize(d.xz + 1e-5);\n' +
      ' float az = 0.5 + 0.5 * dot(dz, normalize(uSun.xz + 1e-5));\n' +
      ' c += uGlow * pow(az, 5.0) * exp(-h * 6.0);\n' +
      ' float lz = max(dot(dz, uLanka), 0.0);\n' +
      ' c += vec3(1.0, 0.32, 0.06) * uFire * (pow(lz, 600.0) * exp(-h * 16.0) * 1.3 + pow(lz, 40.0) * exp(-h * 9.0) * 0.35);\n' +
      ' float s = max(dot(d, normalize(uSun)), 0.0);\n' +
      ' c += uSunCol * (pow(s, 8.0) * 0.45 + pow(s, 60.0) * 1.1);\n' +
      ' gl_FragColor = vec4(c, 1.0);\n #include <tonemapping_fragment>\n #include <colorspace_fragment>\n }'
  })));
  var stars = starField(r, small ? 1400 : 2800, 4500, 0.04, 1.3);
  sky.add(stars);
  // The sun's disc, cut at the horizon, and the dark disc that swallows it.
  var sunMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, fog: false,
    uniforms: { uCol: { value: new THREE.Color('#ffe6a0') }, uA: { value: 0 }, uE: { value: 0 }, uCut: { value: 0 } },
    vertexShader: 'varying vec3 vW; varying vec2 vUv; void main(){ vUv = uv; vW = (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.0); }',
    fragmentShader: 'uniform vec3 uCol; uniform float uA; uniform float uE; uniform float uCut; varying vec3 vW; varying vec2 vUv;\n' +
      'void main(){ if (vW.y - cameraPosition.y < uCut) discard; vec2 p = (vUv - 0.5) * 2.0; float d = length(p);\n' +
      ' float core = smoothstep(0.30, 0.28, d), halo = exp(-d * 5.0) * 0.55 * (1.0 - core);\n' +
      ' vec2 oc = vec2(mix(0.62, 0.0, uE), mix(0.16, 0.0, uE)); float od = length(p - oc);\n' +
      ' float occ = smoothstep(0.315, 0.295, od) * smoothstep(0.0, 0.05, uE);\n' +
      ' float corona = exp(-abs(od - 0.31) * 26.0) * uE * uE * (1.0 - core * (1.0 - occ));\n' +
      ' vec3 col = mix(vec3(1.0, 0.42, 0.14), uCol * 1.25, core); float a = core + halo;\n' +
      ' col = mix(col, vec3(0.05, 0.02, 0.012), occ); a = max(a, occ * 0.97);\n' +
      ' col += vec3(1.0, 0.72, 0.42) * corona * 1.4; a = max(a, corona);\n' +
      ' gl_FragColor = vec4(col, clamp(a, 0.0, 1.0) * uA);\n #include <colorspace_fragment>\n }'
  });
  var sunDisc = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), sunMat);
  sky.add(sunDisc);

  var hemi = new THREE.HemisphereLight('#5a6aa0', '#1e1812', 0.6);
  var sunLight = new THREE.DirectionalLight('#ffc27a', 0);
  var moon = new THREE.DirectionalLight('#8aa0e0', 1.2);
  moon.position.set(-300, 400, 200);
  world.add(hemi, sunLight, sunLight.target, moon);

  // ── The shore: cliff, rocks and trees ───────────────────────────────────
  var cRock = new THREE.Color('#8a7664'), cGrass = new THREE.Color('#5e7440'), cDry = new THREE.Color('#9a8858'), cWet = new THREE.Color('#3a322c');
  var land = terrain(1500, small ? 150 : 230, 0, 690, height, new THREE.MeshLambertMaterial({ vertexColors: true }), function (x, z, y) {
    var d = z - edgeZ(x), c = new THREE.Color();
    if (d < 0) return c.copy(cRock).lerp(cWet, smooth(4, -4, y));
    return c.copy(cGrass).lerp(cDry, 0.35 + 0.35 * Math.sin(x * 0.05 + z * 0.03)).lerp(cRock, smooth(3, 0, d) * 0.6);
  });
  world.add(land);
  var rockGeo = tinted(new THREE.IcosahedronGeometry(1, 0), '#7a6a5c');
  var rocks = new THREE.InstancedMesh(rockGeo, new THREE.MeshLambertMaterial({ vertexColors: true }), 90);
  var up = new THREE.Vector3(0, 1, 0), axis = new THREE.Vector3();
  scatter(rocks, 400, function (i, p, q, s) {
    var x = (r() - 0.5) * 420, z = edgeZ(x) - 9 - r() * 10;
    p.set(x, -1.5 + r() * 2, z);
    q.setFromAxisAngle(axis.set(r(), r(), r()).normalize(), r() * 3);
    s.set(1.5 + r() * 3, 1 + r() * 2.5, 1.5 + r() * 3);
  });
  world.add(rocks);
  var trees = new THREE.InstancedMesh(broadleafGeometry(r, '#3a2c22'), new THREE.MeshLambertMaterial({ vertexColors: true }), small ? 160 : 320);
  scatter(trees, 3000, function (i, p, q, s, c) {
    var x = (r() - 0.5) * 900, z = 12 + Math.pow(r(), 1.4) * 600;
    if (z - edgeZ(x) < 14 || Math.hypot(x - SHRINE.x, z - SHRINE.z) < 26 || Math.hypot(x - 6, z - 16) < 30) return false;
    p.set(x, height(x, z) - 0.3, z);
    q.setFromAxisAngle(up, r() * 6.28);
    s.setScalar(0.8 + r() * 0.9);
    c.setRGB(0.3 + r() * 0.1, 0.42 + r() * 0.1, 0.2);
  });
  world.add(trees);

  // ── The shrine, its bell, the diya, the flag ────────────────────────────
  var shrine = new THREE.Group();
  shrine.position.copy(SHRINE);
  shrine.rotation.y = SHRINE_TURN;
  world.add(shrine);
  shrine.add(new THREE.Mesh(shrineGeometry(), new THREE.MeshLambertMaterial({ vertexColors: true })));
  var bellMesh = new THREE.Mesh(bellGeometry(), new THREE.MeshPhongMaterial({ vertexColors: true, shininess: 80, specular: '#ffd890', side: THREE.DoubleSide }));
  var bellPivot = new THREE.Group();
  bellPivot.position.set(-1.3, 3.8, -3.4);
  bellMesh.position.y = -1.4;
  bellPivot.add(bellMesh);
  shrine.add(bellPivot);
  // Lamplight from the sanctum and the diya on the threshold.
  var flameTex = softSprite('rgba(255,210,140,1)', 'rgba(255,120,40,0)');
  var diya = new THREE.Sprite(new THREE.SpriteMaterial({ map: flameTex, color: '#ffb060', transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  diya.position.set(0, 0.95, -1.9);
  diya.scale.set(0.5, 0.7, 1);
  shrine.add(diya);
  var diyaLight = new THREE.PointLight('#ff9a48', 2, 18, 1.6);
  diyaLight.position.set(0, 1.6, -3);
  shrine.add(diyaLight);
  var sanctum = new THREE.Sprite(new THREE.SpriteMaterial({ map: flameTex, color: '#ff7a2a', transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0.6 }));
  sanctum.position.set(0, 2.0, -1.6);
  sanctum.scale.set(1.6, 2.4, 1);
  shrine.add(sanctum);

  // ── The opening: the guru's padukas on a lotus, and the mirror ─────────
  var altar = [], lotusY = PADUKA.y + 0.24;
  altar.push(tinted(new THREE.BoxGeometry(0.62, 0.24, 0.52).translate(PADUKA.x, PADUKA.y + 0.12, PADUKA.z), '#5a3418'));
  [[10, 0.2, 0.4, '#f0a0b4'], [8, 0.14, 0.6, '#f8cad6']].forEach(function (ring, k) {
    for (var i = 0; i < ring[0]; i++) {
      altar.push(tinted(new THREE.SphereGeometry(1, 10, 6).scale(0.06, 0.02, ring[1]).translate(0, 0, ring[1] * 0.9)
        .rotateX(-ring[2]).rotateY((i + k * 0.5) / ring[0] * Math.PI * 2).translate(PADUKA.x, lotusY + 0.02, PADUKA.z), ring[3]));
    }
  });
  altar.push(tinted(new THREE.CylinderGeometry(0.12, 0.1, 0.08, 16).translate(PADUKA.x, lotusY + 0.06, PADUKA.z), '#e8c040'));
  // The padukas: two wooden soles with toe knobs, toes towards the devotee.
  var sole = new THREE.Shape();
  sole.moveTo(0, -0.13);
  sole.bezierCurveTo(0.05, -0.13, 0.045, -0.04, 0.035, 0);
  sole.bezierCurveTo(0.03, 0.05, 0.055, 0.08, 0.045, 0.12);
  sole.bezierCurveTo(0.035, 0.145, -0.035, 0.145, -0.045, 0.12);
  sole.bezierCurveTo(-0.055, 0.08, -0.03, 0.05, -0.035, 0);
  sole.bezierCurveTo(-0.045, -0.04, -0.05, -0.13, 0, -0.13);
  [-1, 1].forEach(function (sd) {
    var x = PADUKA.x + sd * 0.075, y = lotusY + 0.1;
    altar.push(tinted(new THREE.ExtrudeGeometry(sole, { depth: 0.022, bevelEnabled: true, bevelThickness: 0.005, bevelSize: 0.005, bevelSegments: 2 })
      .scale(1.35, 1.35, 1).rotateX(-Math.PI / 2).rotateY(sd * 0.08).translate(x, y, PADUKA.z), '#8a4c24'));
    altar.push(tinted(new THREE.CylinderGeometry(0.009, 0.009, 0.06, 6).translate(x, y + 0.06, PADUKA.z - 0.1), '#8a4c24'));
    altar.push(tinted(new THREE.SphereGeometry(0.02, 8, 6).translate(x, y + 0.095, PADUKA.z - 0.1), '#d8a040'));
  });
  // The mirror's stand.
  altar.push(tinted(new THREE.CylinderGeometry(0.16, 0.2, 0.05, 16).translate(MIRROR.x, MIRROR.y + 0.025, MIRROR.z), '#a87a30'));
  altar.push(tinted(new THREE.CylinderGeometry(0.025, 0.03, 0.66, 8).translate(MIRROR.x, MIRROR.y + 0.33, MIRROR.z), '#a87a30'));
  shrine.add(new THREE.Mesh(merge(altar), new THREE.MeshPhongMaterial({ vertexColors: true, shininess: 30, specular: '#6a5030' })));
  var altarLight = new THREE.PointLight('#ffb060', 1.2, 6, 1.6);
  altarLight.position.set(0.1, 2.0, -4.6);
  shrine.add(altarLight);

  // The mirror: a dusty face that a sweeping arc polishes to silver.
  var mirrorG = new THREE.Group();
  mirrorG.position.set(MIRROR.x, MIRROR.y + 1.05, MIRROR.z);
  shrine.add(mirrorG);
  mirrorG.add(new THREE.Mesh(new THREE.TorusGeometry(MR + 0.025, 0.03, 10, 48),
                             new THREE.MeshPhongMaterial({ color: '#c08a30', shininess: 70, specular: '#ffe0a0' })));
  var mirrorU = { uClean: { value: 0 }, uTime: { value: 0 }, uGlow: { value: 0 },
                  uSkyA: { value: new THREE.Color() }, uSkyB: { value: new THREE.Color() } };
  mirrorG.add(new THREE.Mesh(new THREE.CircleGeometry(MR, 48), new THREE.ShaderMaterial({
    uniforms: mirrorU,
    vertexShader: 'varying vec2 vP; void main(){ vP = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uClean; uniform float uTime; uniform float uGlow; uniform vec3 uSkyA; uniform vec3 uSkyB; varying vec2 vP;\n' +
      'float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\n' +
      'float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);\n' +
      ' return mix(mix(h(i), h(i + vec2(1.0, 0.0)), f.x), mix(h(i + vec2(0.0, 1.0)), h(i + vec2(1.0, 1.0)), f.x), f.y); }\n' +
      'void main(){ vec2 q = vP / ' + MR.toFixed(2) + ';\n' +
      ' float g = n(q * 7.0) * 0.6 + n(q * 19.0) * 0.4;\n' +
      ' float ang = fract(atan(q.x, q.y) / 6.28318);\n' +
      ' float edge = uClean * 1.1 - 0.05 + (g - 0.5) * 0.08;\n' +
      ' float clean = 1.0 - smoothstep(edge - 0.025, edge + 0.025, ang);\n' +
      ' vec3 dusty = vec3(0.13, 0.1, 0.075) * (0.45 + 0.8 * g);\n' +
      ' vec3 silver = mix(uSkyB, uSkyA, q.y * 0.5 + 0.5) * 0.6 + vec3(0.3, 0.32, 0.38);\n' +
      ' silver += vec3(1.0, 0.6, 0.28) * exp(-dot(q - vec2(-0.35, -0.45), q - vec2(-0.35, -0.45)) * 5.0) * 0.45;\n' +
      ' silver += vec3(1.0) * exp(-pow((q.x + q.y) * 3.0 - 0.7 + sin(uTime * 0.4) * 0.3, 2.0)) * 0.16;\n' +
      ' silver = mix(silver, vec3(0.05, 0.08, 0.16) + vec3(0.25, 0.4, 0.8) * (1.0 - length(q)) * 0.5, uGlow * 0.75);\n' +
      ' float front = smoothstep(0.035, 0.0, abs(ang - edge)) * smoothstep(0.0, 0.04, uClean) * (1.0 - smoothstep(0.92, 1.0, uClean));\n' +
      ' gl_FragColor = vec4(mix(dusty, silver, clean) + vec3(1.0, 0.75, 0.35) * front * 0.9, 1.0);\n #include <colorspace_fragment>\n }'
  })));
  shrine.updateMatrixWorld(true);
  mirrorG.lookAt(SHOTS.altar.pos);
  mirrorG.updateMatrixWorld(true);

  // Gold dust from the padukas to the mirror: each grain settles on the
  // glass and flares away when the polishing arc passes over it.
  var ND = small ? 280 : 560, dustSrc = shrine.localToWorld(new THREE.Vector3(PADUKA.x, lotusY + 0.16, PADUKA.z));
  var dustPos = new Float32Array(ND * 3), dustCol = new Float32Array(ND * 3), dustInfo = [], mirrorN = new THREE.Vector3(0, 0, 1).transformDirection(mirrorG.matrixWorld);
  for (var di = 0; di < ND; di++) {
    var ra = Math.sqrt(r()) * MR * 0.95, aa = r() * Math.PI * 2;
    dustInfo.push({ seed: r(), ang: aa / (Math.PI * 2), to: mirrorG.localToWorld(new THREE.Vector3(Math.sin(aa) * ra, Math.cos(aa) * ra, 0.012)),
                    jit: new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5), ph: r() * 6.28 });
  }
  var dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  dustGeo.setAttribute('color', new THREE.BufferAttribute(dustCol, 3));
  var dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ size: 0.03, map: softSprite('rgba(255,230,160,1)', 'rgba(255,180,60,0)'), vertexColors: true,
                                                                  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  dust.frustumCulled = false;
  world.add(dust);
  var dustP0 = new THREE.Vector3(), dustP1 = new THREE.Vector3(), dustGold = new THREE.Color('#ffc860');
  function updateDust(amount, polish, time) {
    for (var i = 0; i < ND; i++) {
      var d = dustInfo[i], k = clamp((amount - d.seed * 0.55) / 0.45, 0, 1), e = k * k * (3 - 2 * k), q = i * 3;
      var wiped = clamp((polish * 1.1 - 0.05 - d.ang) / 0.07, 0, 1), a = smooth(0, 0.08, k) * (1 - wiped);
      dustP0.copy(dustSrc).addScaledVector(d.jit, 0.12);
      dustP1.copy(dustSrc).lerp(d.to, 0.5).addScaledVector(d.jit, 0.5);
      dustP1.y += 0.55;
      // A quadratic arc up from the lotus and down onto the glass.
      var x = (1 - e) * (1 - e), y = 2 * (1 - e) * e, z = e * e;
      dustPos[q] = dustP0.x * x + dustP1.x * y + d.to.x * z + Math.sin(time * 2 + d.ph) * 0.02 * (1 - e) + mirrorN.x * wiped * 0.25;
      dustPos[q + 1] = dustP0.y * x + dustP1.y * y + d.to.y * z + Math.cos(time * 1.7 + d.ph) * 0.02 * (1 - e) + wiped * 0.15;
      dustPos[q + 2] = dustP0.z * x + dustP1.z * y + d.to.z * z + mirrorN.z * wiped * 0.25;
      var b = a * (1.4 + wiped * 2.5) * (0.75 + 0.25 * Math.sin(time * 6 + d.ph));
      dustCol[q] = dustGold.r * b; dustCol[q + 1] = dustGold.g * b; dustCol[q + 2] = dustGold.b * b;
    }
    dustGeo.attributes.position.needsUpdate = true;
    dustGeo.attributes.color.needsUpdate = true;
    dust.visible = amount > 0.001 && polish < 0.999;
  }

  // In the polished mirror: Ram, bow in hand, as a vision clipped to the glass.
  var ramFig = lightFigure(ram(), { rng: r, count: small ? 2000 : 3600, size: 0.0075, whirl: 1.4 });
  ramFig.group.scale.set(0.245, 0.245, 0.035);
  ramFig.group.position.set(0, -0.3, 0.02);
  mirrorG.add(ramFig.group);
  mirrorG.updateMatrixWorld(true);
  ramFig.uniforms.uClip.value.set(0, 0, 0, MR * 0.97);
  mirrorG.localToWorld(tmpV3.set(0, 0, 0));
  ramFig.uniforms.uClip.value.x = tmpV3.x; ramFig.uniforms.uClip.value.y = tmpV3.y; ramFig.uniforms.uClip.value.z = tmpV3.z;
  // The four fruits (dharma, artha, kama, moksha) rising from it.
  var fruitTex = softSprite('rgba(255,255,255,1)', 'rgba(255,255,255,0)');
  var fruits = [[-0.5, 0.48, '#ffe08a'], [-0.18, 0.62, '#ffb347'], [0.18, 0.62, '#ff9a8a'], [0.5, 0.48, '#bfe0ff']].map(function (fr) {
    var m = new THREE.Mesh(new THREE.SphereGeometry(0.038, 14, 10), new THREE.MeshBasicMaterial({ color: fr[2], transparent: true, opacity: 0 }));
    var g = new THREE.Sprite(new THREE.SpriteMaterial({ map: fruitTex, color: fr[2], transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
    g.scale.setScalar(0.32);
    m.add(g);
    m.userData = { x: fr[0], y: fr[1], glow: g };
    mirrorG.add(m);
    return m;
  });

  var poleH = 11.5;
  var pole = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.11, poleH, 6).translate(0, poleH / 2, 0), new THREE.MeshLambertMaterial({ color: '#6a5030' }));
  pole.position.copy(FLAG);
  world.add(pole);
  var FLEN = 4.6, flagU = { uTime: { value: 0 }, uWind: { value: 0 } };
  var flagMat = new THREE.MeshLambertMaterial({ color: '#ff6a10', emissive: '#5a1a00', side: THREE.DoubleSide });
  flagMat.onBeforeCompile = function (sh) {
    Object.assign(sh.uniforms, flagU);
    sh.vertexShader = 'uniform float uTime; uniform float uWind; varying float vFold;\n' + sh.vertexShader
      .replace('#include <beginnormal_vertex>',
        'float fx = position.x / ' + FLEN.toFixed(2) + ';\n' +
        'float amp = (0.12 + uWind * 0.55) * fx, ph = position.x * 1.5 - uTime * (2.5 + uWind * 6.0) + position.y * 0.4;\n' +
        'float wz = sin(ph) * amp + sin(ph * 2.3 + 1.0) * amp * 0.25;\n' +
        'float dzdx = cos(ph) * 1.5 * amp + sin(ph) * (0.12 + uWind * 0.55) / ' + FLEN.toFixed(2) + ';\n' +
        'vFold = cos(ph);\n' +
        'vec3 objectNormal = normalize(vec3(-dzdx, 0.0, 1.0));')
      .replace('#include <begin_vertex>',
        'vec3 transformed = vec3(position.x * (1.0 - (1.0 - uWind) * 0.25 * fx), position.y - (1.0 - uWind) * fx * fx * 0.9, position.z + wz);');
    sh.fragmentShader = 'varying float vFold;\n' + sh.fragmentShader
      .replace('#include <color_fragment>', '#include <color_fragment>\n diffuseColor.rgb *= 0.8 + 0.2 * vFold;');
  };
  var flag = new THREE.Mesh(flagGeometry(FLEN, 2.6), flagMat);
  flag.position.set(FLAG.x + 0.08, FLAG.y + poleH - 1.5, FLAG.z);
  world.add(flag);
  world.add(new THREE.Mesh(new THREE.SphereGeometry(0.16, 8, 6).translate(FLAG.x, FLAG.y + poleH + 0.1, FLAG.z), new THREE.MeshLambertMaterial({ color: '#d8a030' })));

  // ── Hanuman, gathered out of the wind at the cliff edge ─────────────────
  // A rig in his own frame: the body with the mace arm, and the left arm
  // apart so the portrait can change it. All share one tint and shine.
  var rig = new THREE.Group();
  rig.position.copy(HANU);
  rig.scale.setScalar(HANU_SCALE);
  rig.rotation.order = 'YXZ';
  rig.rotation.y = HANU_FACE;
  world.add(rig);
  var hanuShared = sharedUniforms(), HD = (small ? 4500 : 9000) / surfaceArea(hanuman());
  var hanu = lightFigure(hanumanBody().concat(hanumanArm('mace')), { rng: r, density: HD, size: 0.03, whirl: 2.6, halo: flameTex,
                                                                      haloColor: '#ff9a40', shared: hanuShared });
  var hanuHip = lightFigure(hanumanArm('hip'), { rng: r, density: HD, size: 0.03, whirl: 0.5, center: [0.45, 1.35, 0], shared: hanuShared });
  rig.add(hanu.group, hanuHip.group);
  rig.traverse(function (o) { o.renderOrder = 11; });   // shines through the haze of sorrow
  var hanuLight = new THREE.PointLight('#ffa040', 0, 30, 1.4);
  hanuLight.position.copy(HANU).y += 2.6;
  world.add(hanuLight);
  var HANU_CHEST = HANU.clone().add(new THREE.Vector3(0, 1.45 * HANU_SCALE, 0));
  // Strength, wisdom and knowledge: three lights that come to the viewer.
  var gifts = ['#ff7a3a', '#ffd35a', '#eaf2ff'].map(function (c) {
    var g = new THREE.Sprite(new THREE.SpriteMaterial({ map: flameTex, color: c, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
    g.renderOrder = 11;
    world.add(g);
    return g;
  });
  // Grey motes of sorrow round the viewer, blown off as sparks.
  var NS = small ? 120 : 240, sorrowPos = new Float32Array(NS * 3), sorrowBase = [], sorrowG = new THREE.Group();
  for (var si = 0; si < NS; si++) sorrowBase.push({ x: (r() - 0.5) * 9, y: (r() - 0.5) * 5, z: -1.5 - r() * 7, s: r(), ph: r() * 6.28 });
  var sorrowGeo = new THREE.BufferGeometry();
  sorrowGeo.setAttribute('position', new THREE.BufferAttribute(sorrowPos, 3));
  var sorrowMat = new THREE.PointsMaterial({ size: 0.09, map: fruitTex, color: '#9890b0', transparent: true, depthWrite: false,
                                             blending: THREE.AdditiveBlending, opacity: 0 });
  var sorrow = new THREE.Points(sorrowGeo, sorrowMat);
  sorrow.frustumCulled = false;
  sorrow.renderOrder = 11;
  sorrowG.add(sorrow);
  world.add(sorrowG);
  // A pall of smoke over the whole view that clears outward from Hanuman.
  var hazeU = { uAmt: { value: 0 }, uClear: { value: 0 }, uTime: { value: 0 }, uSrc: { value: new THREE.Vector2() }, uAspect: { value: 1 } };
  var haze = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms: hazeU, transparent: true, depthTest: false, depthWrite: false,
    vertexShader: 'varying vec2 vP; void main() { vP = position.xy; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader:
      'uniform float uAmt, uClear, uTime, uAspect; uniform vec2 uSrc; varying vec2 vP;\n' +
      'float h(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\n' +
      'float n(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);\n' +
      '  return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }\n' +
      'float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int k = 0; k < 4; k++) { s += a * n(p); p = p * 2.03 + 7.1; a *= 0.5; } return s; }\n' +
      'void main() {\n' +
      '  vec2 q = vec2(vP.x * uAspect, vP.y);\n' +
      '  float sm = fbm(q * 1.6 + vec2(uTime * 0.05, -uTime * 0.03));\n' +
      '  sm = fbm(q * 1.3 + sm * 1.8 - vec2(uTime * 0.04, 0.0));\n' +
      '  float d = length((vP - uSrc) * vec2(uAspect, 1.0)) + (sm - 0.5) * 0.5;\n' +
      '  float rad = uClear * uClear * 3.6;\n' +
      '  float keep = smoothstep(rad - 0.05, rad + 0.35, d);\n' +
      '  float edge = smoothstep(rad - 0.25, rad, d) * (1.0 - smoothstep(rad, rad + 0.18, d)) * step(0.001, uClear);\n' +
      '  float a = uAmt * keep * (0.42 + 0.4 * sm);\n' +
      '  vec3 c = mix(vec3(0.05, 0.045, 0.07), vec3(0.16, 0.15, 0.2), sm);\n' +
      '  c += vec3(1.0, 0.62, 0.22) * edge * 0.9 * uAmt;\n' +
      '  gl_FragColor = vec4(c, max(a, edge * 0.55 * uAmt));\n' +
      '}'
  }));
  haze.frustumCulled = false;
  haze.renderOrder = 10;
  haze.visible = false;
  world.add(haze);

  // ── Chaupais 2-8: the portrait (chalisa-portrait.js) ────────────────────
  var portraitFrame = portrait.build({ world: world, rig: rig, shared: hanuShared, hip: hanuHip, hanu: hanu, hanuLight: hanuLight,
                                       r: r, small: small, density: HD, flameTex: flameTex, HANU: HANU, SCALE: HANU_SCALE, FACE: HANU_FACE,
                                       LANKA: LANKA, SHRINE: SHRINE, height: height, edgeZ: edgeZ, SHOTS: SHOTS });

  // ── Lanka, its fire and embers ─────────────────────────────────────────
  var lankaMat = new THREE.MeshLambertMaterial({ vertexColors: true, emissive: '#000000' });
  var lankaMesh = new THREE.Mesh(lankaGeometry(r), lankaMat);
  world.add(lankaMesh);
  var fireGlow = [];
  for (var i = 0; i < 14; i++) {
    var gs = new THREE.Sprite(new THREE.SpriteMaterial({ map: flameTex, color: '#ff6a1a', transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
    var ga = r() * 6.28, gr = 20 + r() * 190;
    gs.position.set(LANKA.x + Math.cos(ga) * gr, 40 + (1 - gr / 220) * 90 + r() * 40, LANKA.z + Math.sin(ga) * gr);
    gs.scale.setScalar(120 + r() * 140);
    world.add(gs);
    gs.userData.th = 0.06 + ((i * 5) % 14) / 13 * 0.62;    // the order the fire catches them
    fireGlow.push(gs);
  }
  var fireLight = new THREE.PointLight('#ff6a1a', 0, 900, 1.2);
  fireLight.position.set(LANKA.x, 160, LANKA.z + 120);
  world.add(fireLight);
  var NE = small ? 500 : 1100, ePos = new Float32Array(NE * 3), eSeed = new Float32Array(NE);
  for (i = 0; i < NE; i++) {
    var ea = r() * 6.28, er = Math.sqrt(r()) * 230;
    ePos.set([LANKA.x + Math.cos(ea) * er, r() * 360, LANKA.z + Math.sin(ea) * er], i * 3);
    eSeed[i] = r();
  }
  var emberGeo = new THREE.BufferGeometry();
  emberGeo.setAttribute('position', new THREE.BufferAttribute(ePos, 3));
  emberGeo.setAttribute('aSeed', new THREE.BufferAttribute(eSeed, 1));
  var emberU = { uTime: { value: 0 }, uFire: { value: 0 }, uScale: { value: 400 } };
  var embers = new THREE.Points(emberGeo, new THREE.ShaderMaterial({
    uniforms: emberU, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: 'uniform float uTime; uniform float uFire; uniform float uScale; attribute float aSeed; varying float vA;\n' +
      'void main(){ vec3 p = position; float y = mod(p.y + uTime * (14.0 + aSeed * 22.0), 360.0);\n' +
      ' p.y = y + 20.0; p.x += sin(uTime * 0.6 + aSeed * 30.0) * 8.0 + y * 0.25;\n' +
      ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' vA = uFire * (1.0 - y / 360.0) * (0.6 + 0.4 * sin(uTime * 7.0 + aSeed * 50.0));\n' +
      ' gl_PointSize = max(2.2 * uScale / -mv.z, 1.2); }',
    fragmentShader: 'varying float vA; void main(){ vec2 p = gl_PointCoord - 0.5; float a = exp(-dot(p, p) * 16.0) * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(1.0, 0.55, 0.18, a);\n #include <colorspace_fragment>\n }'
  }));
  embers.frustumCulled = false;
  world.add(embers);

  // ── Chaupais 9-10: Lanka and back (chalisa-lanka.js) ─────────────────────
  var lankaFrame = lanka.build({ world: world, r: r, small: small, density: HD, flameTex: flameTex, HANU: HANU, FACE: HANU_FACE,
                                 LANKA: LANKA, height: height, lanka: lankaMesh, SHOTS: SHOTS,
                                 fireSpots: fireGlow.map(function (g) { return { pos: g.position, th: g.userData.th }; }) });

  // ── Chaupais 11-17: Ram's court and the sky (chalisa-praise.js) ─────────
  var praiseFrame = praise.build({ world: world, r: r, small: small, density: HD, flameTex: flameTex, HANU: HANU,
                                   LANKA: LANKA, height: height, SHOTS: SHOTS });

  // ── Chaupais 18-20: the sun, the ring, the leap (chalisa-sun.js) ────────
  var sunPart = sun.build({ world: world, r: r, small: small, density: HD, flameTex: flameTex, height: height, LANKA: LANKA,
                            SUN_AZ: SUN_AZ, SHOTS: SHOTS, PATH: PATH, sky: sky, sunDisc: sunDisc, sunMat: sunMat });

  // ── The sea ────────────────────────────────────────────────────────────
  var waterMat = oceanMaterial({ color: '#0b1628', specular: '#ffd09a', shininess: 110, waves: SWELL });
  var water = oceanMesh(waterMat, 4200, small ? 280 : 460);
  world.add(water);
  // Beyond it a flat sea to the horizon, low enough that the waves cover it
  // without the two fighting for depth far out.
  var farMat = oceanMaterial({ color: '#0b1628', specular: '#ffd09a', shininess: 110, waves: [] });
  var farSea = oceanMesh(farMat, 30000, 8);
  world.add(farSea);
  var wu = waterMat.userData.uniforms;

  // ── Chaupais 21-26: the devotee and his refuge (chalisa-refuge.js) ─────
  var refugePart = refuge.build({ world: world, r: r, small: small, density: HD, flameTex: flameTex, SUN_AZ: SUN_AZ, SHOTS: SHOTS,
                                  SWELL: SWELL, sky: sky });
  // ── Chaupais 27-32: his glory and his gifts (chalisa-glory.js) ─────────
  var gloryPart = glory.build({ world: world, r: r, small: small, flameTex: flameTex, SHOTS: SHOTS, SWELL: SWELL });
  // ── Chaupais 33-40 and the last doha: home (chalisa-home.js) ───────────
  var homePart = home.build({ world: world, r: r, small: small, flameTex: flameTex, SHOTS: SHOTS, SWELL: SWELL,
                              height: height, SHRINE: SHRINE, toShrine: shrineToWorld });

  // ── Things that travel with the camera ─────────────────────────────────
  var motes = particleField({ count: small ? 300 : 600, box: [40, 26, 40], fall: [-1.1, -0.35], size: 0.24, color: '#ffc860',
                              map: softSprite('rgba(255,220,140,1)', 'rgba(255,180,60,0)'), sway: 0.5 });
  motes.points.material.blending = THREE.AdditiveBlending;
  world.add(motes.points);
  var petalTex = (function () {
    var c = document.createElement('canvas');
    c.width = c.height = 32;
    var x = c.getContext('2d');
    x.fillStyle = '#fff';
    x.beginPath();
    x.ellipse(16, 16, 13, 7, 0.6, 0, Math.PI * 2);
    x.fill();
    var t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  })();
  var petals = particleField({ count: small ? 400 : 900, box: [36, 24, 36], fall: [0.9, 1.8], size: 0.24, map: petalTex, alphaTest: 0.4,
                               colors: ['#ff8c10', '#ffb52e', '#f06a14', '#ffd04a', '#e84a10'], sway: 0.9 });
  world.add(petals.points);

  // ── Colour ramps: night, first light, saffron dawn, sunrise, morning ────
  var RAMP = {
    top: ['#04061a', '#121c46', '#2a3e7a', '#3a68a8', '#5a90cc'],
    mid: ['#0a1030', '#2c2c5c', '#a0505a', '#e8904a', '#a8c8e0'],
    hor: ['#1a1a3a', '#6a3a5a', '#f07a30', '#ffae50', '#f4dcb0'],
    glow: ['#120a22', '#5a2a40', '#ff5a14', '#ff9a30', '#ffc070']
  };
  var cB = new THREE.Color(), tmp = new THREE.Color(), sunDir = new THREE.Vector3(), H = 800;
  function ramp(list, t, out) {
    var x = clamp(t, 0, 1) * (list.length - 1), i0 = Math.min(Math.floor(x), list.length - 2);
    return out.set(list[i0]).lerp(cB.set(list[i0 + 1]), x - i0);
  }

  var look = new THREE.Vector3(), tan = new THREE.Vector3(), fwd = new THREE.Vector3(), lankaLook = new THREE.Vector3(LANKA.x, 70, LANKA.z);
  var dim = new THREE.Color(), tmpCol = new THREE.Color(), shotPos = new THREE.Vector3(), shotLook = new THREE.Vector3(), tmpV = new THREE.Vector3(), tmpV2 = new THREE.Vector3();

  function frame(f) {
    var u = f.u, time = f.time, dt = f.dt;
    var cam = tr.cam(u), gaze = clamp(tr.gaze(u), 0, 1), calm = Math.max(tr.calm(u), 0.02), wind = clamp(tr.wind(u), 0, 1);
    var dawn = clamp(tr.dawn(u), 0, 1), fire = clamp(tr.fire(u), 0, 1), sunUp = clamp(tr.sun(u), 0, 1);
    // The sky darkens for the swallowed sun, for the storm and spirits, for
    // the wheel of the ages, and for the thorns.
    var dusk = clamp(tr.dusk(u), 0, 1);
    var ecl = Math.max(clamp(tr.eclipse(u), 0, 1), clamp(tr.gloom(u), 0, 1) * 0.8, dusk * 0.85, clamp(tr.dread37(u), 0, 1) * 0.5, clamp(tr.shiva40(u), 0, 1) * 0.4),
        roarT = clamp(tr.roar(u), 0, 1);
    var petalAmt = clamp(tr.petals(u), 0, 1), moteAmt = clamp(tr.motes(u), 0, 1);
    sunPart.pre(u, tr, camera);     // moves the shots that follow the child and the leap
    refugePart.pre(u, tr);          // and the one that sails with the boat

    // ── Camera: along the path, turned towards Lanka by `gaze` ───────────
    var t = clamp(cam, 0, 1);
    PATH.getPointAt(t, camera.position);
    camera.position.y += Math.sin(time * 0.6) * 0.08;
    // Along the path, levelled a little, so a climb or a dive reads as one
    // without staring at the sky or the ground.
    PATH.getTangentAt(t, tan);
    look.set(tan.x, tan.y * 0.5 - 0.08, tan.z).normalize();
    fwd.copy(lankaLook).sub(camera.position).normalize();
    look.lerp(fwd, gaze).normalize();
    // Set pieces take the camera off the path; their weights blend.
    var Wsum = 0, ew = 0, tall = camera.aspect < 1;
    shotPos.set(0, 0, 0);
    shotLook.set(0, 0, 0);
    for (var si = 0; si < SHOT_NAMES.length; si++) {
      var sw0 = clamp(tr['shot_' + SHOT_NAMES[si]](u), 0, 1), sh = SHOTS[SHOT_NAMES[si]];
      if (sw0 <= 0) continue;
      Wsum += sw0;
      shotPos.addScaledVector(tall && sh.tallPos || sh.pos, sw0);
      shotLook.addScaledVector(tall ? sh.tall : sh.look, sw0);
    }
    if (Wsum > 0.001) {
      shotPos.divideScalar(Wsum);
      shotLook.divideScalar(Wsum);
      var W = Math.min(1, Wsum);
      ew = W * W * (3 - 2 * W);
      // A slow drift, so a held shot still breathes.
      shotPos.x += Math.sin(time * 0.21) * 0.05;
      shotPos.y += Math.sin(time * 0.33) * 0.03;
      camera.position.lerp(shotPos, ew);
      fwd.copy(shotLook).sub(camera.position).normalize();
      look.lerp(fwd, ew).normalize();
    }
    look.add(camera.position);
    camera.lookAt(look);
    var yaw = tr.yaw(u) * (1 - ew), pitch = tr.pitch(u) * (1 - ew);
    if (camera.aspect < 1) pitch += 0.06;
    var shake = Math.sin(Math.PI * roarT) * (env.reduceMotion ? 0.1 : 1);
    camera.rotateY(yaw - f.mx * 0.14 + Math.sin(time * 37) * 0.012 * shake);
    camera.rotateX(pitch - f.my * 0.06 + Math.sin(time * 41 + 1) * 0.01 * shake);
    sky.position.copy(camera.position);
    water.userData.follow(camera.position);
    farSea.position.set(camera.position.x, -3, camera.position.z);

    // ── Sky, sun and light ───────────────────────────────────────────────
    var tone = dawn * (1 - 0.55 * ecl);
    var el = lerp(-0.05, 0.42, sunUp);
    sunDir.set(Math.sin(SUN_AZ) * Math.cos(el), Math.sin(el), -Math.cos(SUN_AZ) * Math.cos(el));
    skyU.uSun.value.copy(sunDir);
    ramp(RAMP.top, tone, skyU.uTop.value);
    ramp(RAMP.mid, tone, skyU.uMid.value);
    var hor = ramp(RAMP.hor, tone, skyU.uHor.value);
    ramp(RAMP.glow, tone, skyU.uGlow.value);
    skyU.uFire.value = fire * (1 - dawn * 0.5);
    skyU.uSunCol.value.set('#ffa040').multiplyScalar(smooth(0.0, 0.25, sunUp) * (0.6 + sunUp) * (1 - 0.9 * ecl));
    var sunDist = 3600, sunSize = lerp(720, 380, smooth(0.4, 1, sunUp));
    sunDisc.position.copy(sunDir).multiplyScalar(sunDist);
    sunDisc.scale.setScalar(sunSize);
    sunDisc.lookAt(camera.position.x, camera.position.y, camera.position.z);
    sunMat.uniforms.uA.value = smooth(0.0, 0.12, sunUp);
    sunMat.uniforms.uE.value = ecl;
    sunMat.uniforms.uCut.value = -sunDist * 0.012;
    sunMat.uniforms.uCol.value.set('#ff8a4a').lerp(tmp.set('#fff0c0'), smooth(0.25, 0.8, sunUp));
    stars.material.opacity = 0.85 * (1 - smooth(0.15, 0.6, dawn)) + 0.4 * ecl * (1 - smooth(0.6, 0.9, dawn)) + 0.6 * dusk;
    world.fog.color.copy(hor).multiplyScalar(lerp(0.9, 0.95, tone));
    world.fog.density = lerp(0.0005, 0.00034, tone);
    gl.setClearColor(hor);

    sunLight.position.copy(camera.position).addScaledVector(sunDir, 600);
    sunLight.target.position.copy(camera.position);
    sunLight.intensity = (smooth(0.0, 0.6, sunUp) * 2.2 + dawn * 0.35) * (1 - ecl);
    sunLight.color.set('#ff9a50').lerp(tmp.set('#fff0d8'), smooth(0.3, 1, sunUp));
    hemi.intensity = (0.9 + dawn * 0.5) * (1 - 0.4 * ecl);
    moon.intensity = 1.2 * (1 - smooth(0.2, 0.6, dawn));
    hemi.color.set('#4a5a90').lerp(tmp.set('#ffd0a0'), smooth(0.4, 1, tone));
    hemi.groundColor.set('#1a1410').lerp(tmp.set('#5a4030'), tone);

    // ── Sea: a mirror for the first doha, heaving for the roar ────────────
    wu.uTime.value = time;
    wu.uAmp.value = calm;
    wu.uFoamAmt.value = smooth(1.0, 2.0, calm) * 0.8;
    farMat.userData.uniforms.uSky.value.copy(hor).multiplyScalar(lerp(0.5, 0.42, tone));
    wu.uSky.value.copy(hor).multiplyScalar(lerp(0.5, 0.42, tone)).lerp(dim.set('#ff5a14'), fire * 0.12);

    // ── Shrine and flag ──────────────────────────────────────────────────
    var flick = 0.85 + 0.15 * Math.sin(time * 11) * Math.sin(time * 6.7);
    diya.material.opacity = flick;
    diya.scale.set(0.45 + flick * 0.1, 0.62 + flick * 0.14, 1);
    diyaLight.intensity = 3.2 * flick * (1 - smooth(0.5, 1, dawn) * 0.5);
    sanctum.material.opacity = 0.5 * flick;
    flagU.uTime.value = time;
    flagU.uWind.value = wind;
    flagMat.emissive.set('#5a1a00').multiplyScalar(1 - dawn * 0.6);
    bellPivot.rotation.x = Math.sin(time * 2.2) * 0.04 * wind + bellSwing * Math.sin(time * 4.5);
    bellSwing = Math.max(0, bellSwing - dt * 0.12);

    // ── Lanka burning ────────────────────────────────────────────────────
    // Lit windows by night, fire, then the gold catching the morning.
    lankaMat.emissive.set('#ff5a10').multiplyScalar(fire * 0.55).add(tmp.set('#3a2408').multiplyScalar((1 - dawn) * 0.6))
      .add(tmp.set('#5a3a08').multiplyScalar(smooth(0.4, 0.9, dawn) * 0.5));
    fireGlow.forEach(function (g, k) { g.material.opacity = smooth(g.userData.th, g.userData.th + 0.22, fire) * (0.35 + 0.15 * Math.sin(time * (2 + k * 0.3) + k)); });
    fireLight.intensity = fire * 9000 * flick;
    emberU.uTime.value = env.reduceMotion ? time * 0.4 : time;
    emberU.uFire.value = fire;
    emberU.uScale.value = H / (2 * Math.tan(camera.fov * Math.PI / 360));

    // ── The opening dohas ────────────────────────────────────────────────
    var polish = clamp(tr.polish(u), 0, 1), vision = clamp(tr.vision(u), 0, 1);
    updateDust(clamp(tr.dust(u), 0, 1), polish, time);
    mirrorU.uClean.value = polish;
    mirrorU.uTime.value = time;
    mirrorU.uGlow.value = vision;
    mirrorU.uSkyA.value.copy(skyU.uTop.value);
    mirrorU.uSkyB.value.copy(hor);
    ramFig.set(vision, 1);
    ramFig.update(time, camera, H);
    var fr = clamp(tr.fruits(u), 0, 1);
    fruits.forEach(function (m, k) {
      var a = smooth(k * 0.16, k * 0.16 + 0.45, fr), d = m.userData;
      m.visible = a > 0.001;
      m.position.set(d.x * a, d.y * a + Math.sin(a * Math.PI) * 0.08 + Math.sin(time * 1.4 + k) * 0.012 * a, 0.03 + 0.1 * a);
      m.material.opacity = a;
      d.glow.material.opacity = a * (0.7 + 0.3 * Math.sin(time * 3 + k * 2));
    });

    var hf = clamp(tr.hanu(u), 0, 1), ha = u > HANU_GONE ? smooth(0, 0.8, hf) : 1;
    hanu.set(hf, ha);   // gathers as a whirl, leaves as a fading breath
    hanu.update(time, camera, H);
    hanuHip.update(time, camera, H);
    hanuLight.intensity = 60 * smooth(0.3, 1, hf) * flick;
    portraitFrame(u, time, dt, tr, camera, H, hf, ha);
    lankaFrame(u, time, dt, tr, camera, H);
    praiseFrame(u, time, dt, tr, camera, H);
    sunPart.frame(u, time, dt, tr, camera, H);
    refugePart.frame(u, time, dt, tr, camera, H);
    gloryPart.frame(u, time, dt, tr, camera, H);
    homePart.frame(u, time, dt, tr, camera, H);
    var gf = clamp(tr.gifts(u), 0, 1);
    tmpV.set(0, 0, -1).applyQuaternion(camera.quaternion);
    tmpV2.set(1, 0, 0).applyQuaternion(camera.quaternion);
    gifts.forEach(function (g, k) {
      var p = clamp((gf - k * 0.2) / 0.6, 0, 1), e = p * p * (3 - 2 * p);
      g.visible = p > 0.001 && p < 0.999;
      if (!g.visible) return;
      shotPos.copy(camera.position).addScaledVector(tmpV, 1.8).addScaledVector(tmpV2, (k - 1) * 0.55);
      shotPos.y -= 0.35;
      g.position.copy(HANU_CHEST).lerp(shotPos, e);
      g.position.y += Math.sin(Math.PI * e) * 1.6;
      g.scale.setScalar(lerp(1.1, 0.5, e));
      g.material.opacity = Math.sin(Math.PI * Math.min(1, p * 1.15)) * 0.95;
    });
    var sw = clamp(tr.sorrow(u), 0, 1), cl = clamp(tr.clear(u), 0, 1);
    sorrowG.visible = sw > 0.001 && cl < 0.999;
    if (sorrowG.visible) {
      sorrowG.position.copy(camera.position);
      sorrowG.quaternion.copy(camera.quaternion);
      var blow = cl * cl;
      for (si = 0; si < NS; si++) {
        var sb = sorrowBase[si], q = si * 3;
        sorrowPos[q] = sb.x + Math.sin(time * 0.3 + sb.ph) * 0.3 + blow * (7 + sb.s * 9);
        sorrowPos[q + 1] = sb.y + Math.sin(time * 0.4 + sb.ph * 2) * 0.2 - 0.25 * (1 - sw) + blow * (2 + sb.s * 3);
        sorrowPos[q + 2] = sb.z;
      }
      sorrowGeo.attributes.position.needsUpdate = true;
      sorrowMat.color.set('#9890b0').lerp(tmpCol.set('#ffc060'), smooth(0.05, 0.4, cl));
      sorrowMat.opacity = sw * (1 - smooth(0.55, 1, cl));
      sorrowMat.size = 0.09 * (1 - cl * 0.5);
    }
    haze.visible = sw > 0.001 && cl < 0.999;
    if (haze.visible) {
      tmpV.copy(HANU_CHEST).project(camera);
      hazeU.uSrc.value.set(tmpV.x, tmpV.y);
      hazeU.uAmt.value = sw * 0.85;
      hazeU.uClear.value = cl;
      hazeU.uTime.value = time;
      hazeU.uAspect.value = camera.aspect;
    }

    // ── Motes and petals ─────────────────────────────────────────────────
    var slow = env.reduceMotion;
    motes.update({ dt: dt, time: time, wind: wind * 0.4, snow: moteAmt }, camera.position, slow);
    petals.update({ dt: dt, time: time, wind: 0.15 + wind * 0.3, snow: petalAmt }, camera.position, slow);

    gl.render(world, camera);
  }
  var bellSwing = 0;
  scene._ring = function () { bellSwing = 0.25; };

  return {
    resize: function (w, h, dpr) {
      fitCamera(gl, camera, w, h, dpr, small);
      H = h * gl.getPixelRatio();
    },
    frame: frame,
    destroy: function () { scene._ring = null; disposeAll(world, gl); }
  };
}

// A bell cue that also swings the shrine's bell.
function ringBell(play) {
  return function (ac, out) { play(ac, out); if (CHALISA._ring) CHALISA._ring(); };
}

var CHALISA = {
  renderer: renderer3d,
  scrim: 0.6,
  accent: '#ff8a2a',
  // The verse sits opposite each shot's subject: the opening swaps sides so
  // the padukas, mirror and Hanuman stay clear; through chaupais 2–8 it stays
  // right, since the shrine's flag would cross a verse on the left.
  align: Array.apply(null, Array(43)).map(function (_, i) {
    if (i >= 3 && i <= 9) return 'right';
    return { 0: 'right', 1: 'left' }[i] || ['left', 'right'][i % 2];
  }),
  // On a phone the verse sits low, leaving the upper half to the scene.
  phoneY: '63%',
  // Only the dohas and the start of the chaupais are labelled; each chaupai
  // carries its own number (॥१॥) at the end of its second line.
  numeral: function (n) { return n <= 2 || n >= 43 ? 'दोहा' : n === 3 ? 'चौपाई' : ''; },
  keys: function (T) {
    TL = T;
    return [[0, 0, 0, 0, 0], [T.total, 1, 0, 0, 0]];
  },
  sound: {
    src: '/audio/ocean.mp3',
    label: 'Play the shore: waves, temple bells, veena, a conch and a roar',
    volume: function () { return 0.22; },
    cues: [
      { stanza: 0, at: 0.4, play: ringBell(bell(660, 0.12)) },
      { stanza: 2, at: 0.3, play: conch },
      { stanza: 4, at: 0.12, play: thunder },
      { stanza: 9, at: 0.55, play: ringBell(bell(587, 0.1)) },
      { stanza: 10, at: 0.42, play: bell(784, 0.06) },
      { stanza: 10, at: 0.82, play: bell(1318, 0.05) },
      { stanza: 10, at: 1.02, play: blaze },
      { stanza: 11, at: 0.17, play: thud }, { stanza: 11, at: 0.27, play: thud }, { stanza: 11, at: 0.37, play: thud },
      { stanza: 11, at: 0.47, play: thud }, { stanza: 11, at: 0.57, play: thud },
      { stanza: 11, at: 1.28, play: ringBell(bell(523, 0.12)) },
      { stanza: 12, at: 0.1, play: whoosh },
      { stanza: 12, at: 0.85, play: bell(880, 0.06) },
      { stanza: 12, at: 1.25, play: ringBell(bell(523, 0.1)) },
      { stanza: 13, at: 0.3, play: bell(659, 0.05) },
      { stanza: 13, at: 0.9, play: bell(784, 0.05) },
      { stanza: 14, at: 0.35, play: hum },
      { stanza: 14, at: 1.0, play: ringBell(bell(523, 0.1)) },
      { stanza: 15, at: 0.3, play: veena },
      { stanza: 16, at: 0.1, play: bell(196, 0.12) },
      { stanza: 17, at: 0.95, play: ringBell(bell(587, 0.1)) },
      { stanza: 18, at: 0.05, play: whoosh },
      { stanza: 18, at: 0.75, play: ringBell(bells(659, 0.1, 2, 0.5)) },
      { stanza: 18, at: 1.0, play: conch },
      { stanza: 19, at: 0.5, play: whoosh },
      { stanza: 19, at: 1.02, play: gulp },
      { stanza: 19, at: 1.4, play: ringBell(bell(784, 0.08)) },
      { stanza: 20, at: 0.35, play: bell(1318, 0.05) },
      { stanza: 20, at: 0.52, play: whoosh },
      { stanza: 21, at: 0.55, play: hum },
      { stanza: 21, at: 0.95, play: ringBell(bells(523, 0.1, 2, 0.5)) },
      { stanza: 22, at: 0.78, play: ringBell(bell(523, 0.1)) },
      { stanza: 22, at: 1.0, play: hum },
      { stanza: 23, at: 0.15, play: thunder },
      { stanza: 23, at: 0.6, play: bell(784, 0.06) },
      { stanza: 24, at: 0.08, play: blaze },
      { stanza: 24, at: 0.75, play: roar },
      { stanza: 25, at: 0.62, play: conch },
      { stanza: 26, at: 0.5, play: bells(880, 0.05, 3, 0.6) },
      { stanza: 27, at: 0.8, play: thud },
      { stanza: 27, at: 0.98, play: ringBell(bells(523, 0.1, 2, 0.5)) },
      { stanza: 28, at: 0.15, play: hum },
      { stanza: 28, at: 0.67, play: bell(784, 0.05) }, { stanza: 28, at: 0.78, play: bell(880, 0.05) },
      { stanza: 28, at: 0.9, play: bell(988, 0.05) }, { stanza: 28, at: 1.02, play: bell(1046, 0.05) },
      { stanza: 28, at: 1.3, play: ringBell(bell(523, 0.12)) },
      { stanza: 29, at: 0.35, play: bells(1318, 0.03, 4, 0.35) },
      { stanza: 29, at: 0.7, play: veena },
      { stanza: 30, at: 0.1, play: hum },
      { stanza: 30, at: 0.7, play: conch },
      { stanza: 31, at: 0.82, play: thud }, { stanza: 31, at: 0.9, play: thud },
      { stanza: 31, at: 0.98, play: thud }, { stanza: 31, at: 1.06, play: thud },
      { stanza: 31, at: 1.15, play: ringBell(bells(659, 0.08, 2, 0.5)) },
      { stanza: 32, at: 0.08, play: bells(1046, 0.03, 8, 0.2) },
      { stanza: 32, at: 0.98, play: ringBell(bell(587, 0.1)) },
      { stanza: 33, at: 0.2, play: veena },
      { stanza: 33, at: 0.95, play: ringBell(bells(523, 0.12, 3, 1)) },
      { stanza: 34, at: 0.2, play: veena },
      { stanza: 34, at: 1.0, play: bells(659, 0.05, 2, 0.4) },
      { stanza: 35, at: 0.35, play: hum },
      { stanza: 35, at: 0.8, play: ringBell(bell(784, 0.06)) },
      { stanza: 35, at: 1.1, play: bell(1046, 0.05) },
      { stanza: 36, at: 0.65, play: ringBell(bells(523, 0.08, 3, 0.6)) },
      { stanza: 36, at: 1.05, play: bells(1318, 0.03, 4, 0.3) },
      { stanza: 37, at: 0.1, play: thunder },
      { stanza: 37, at: 0.58, play: whoosh },
      { stanza: 37, at: 0.8, play: thud },
      { stanza: 37, at: 0.85, play: blaze },
      { stanza: 38, at: 0.18, play: ringBell(bell(523, 0.14)) },
      { stanza: 38, at: 0.36, play: ringBell(bell(523, 0.14)) },
      { stanza: 38, at: 0.54, play: ringBell(bell(523, 0.14)) },
      { stanza: 38, at: 0.66, play: conch },
      { stanza: 38, at: 1.0, play: bell(784, 0.05) },
      { stanza: 39, at: 0.95, play: blaze },
      { stanza: 39, at: 1.05, play: ringBell(bells(659, 0.1, 2, 0.5)) },
      { stanza: 40, at: 0.3, play: hum },
      { stanza: 40, at: 0.9, play: bell(1046, 0.05) },
      { stanza: 40, at: 1.15, play: bell(196, 0.12) },
      { stanza: 41, at: 0.3, play: veena },
      { stanza: 41, at: 1.15, play: ringBell(bell(392, 0.18)) },
      { stanza: 42, at: 0.05, play: whoosh },
      { stanza: 42, at: 0.6, play: conch },
      { stanza: 42, at: 1.45, play: ringBell(bells(523, 0.12, 3, 1)) }
    ]
  }
};

PI.register('chalisa', CHALISA);
