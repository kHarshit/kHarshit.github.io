/*
 * Figures of light for the immersive scenes (first used by "Hanuman
 * Chalisa"). A figure is posed from simple solids, then drawn not as a
 * body but as light: thousands of glowing points sampled over its surface
 * and a soft rim where its outline turns away from the eye. Modelled
 * bodies looked artificial in these scenes; light keeps the pose readable
 * while staying in the scenes' own language of lamps and particles.
 *
 * lightFigure(parts, o) -> { group, uniforms, set(form, alpha), update(time, camera, px) }
 *   parts    geometries from the builders below, in one frame: feet at y = 0,
 *            facing +z (the figure's left hand is +x), about 2.3 units tall
 *   form     0 = scattered on a whirl of wind around it, 1 = gathered
 *   o.count or o.density (points per unit of surface), o.size (world units,
 *            or local units with o.scaleSize, for a figure that grows)
 *   o.whirl  radius of the scattered whirl; o.center its centre (local)
 *   o.shared uniforms to share between figures (uTint, uGlint, uClip)
 *   o.bend   GLSL run on `vec3 p` (local) before projection, e.g. a flag's wave
 *   uClip    vec4 (world centre, radius): only what lies inside is drawn,
 *            e.g. a vision inside a mirror
 *   uTint    colour multiplier; uGlint a band of shine at that local height
 */
import { THREE, tinted, merge } from './kit.js';

// ── Solids for posing ─────────────────────────────────────────────────────
var UP = new THREE.Vector3(0, 1, 0);

// A tapered rod from a to b (radius r0 at a, r1 at b) with round ends.
export function limb(a, b, r0, r1, color) {
  a = v3(a); b = v3(b);
  var d = b.clone().sub(a), len = d.length();
  var g = new THREE.CylinderGeometry(r1, r0, len, 12, 1, true).translate(0, len / 2, 0);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(UP, d.normalize())).translate(a.x, a.y, a.z);
  return [tinted(g, color), ball(a, r0, color), ball(b, r1, color)];
}

// A sphere at c, optionally squashed: s = [sx, sy, sz].
export function ball(c, r, color, s) {
  c = v3(c);
  var g = new THREE.SphereGeometry(r, 14, 10);
  if (s) g.scale(s[0], s[1], s[2]);
  return tinted(g.translate(c.x, c.y, c.z), color);
}

// A surface of revolution about the y axis through (x, z): pts = [[radius, y], ...].
export function lathe(x, z, pts, color, s) {
  var g = new THREE.LatheGeometry(pts.map(function (p) { return new THREE.Vector2(p[0], p[1]); }), 16);
  if (s) g.scale(s[0], 1, s[1]);
  return tinted(g.translate(x, 0, z), color);
}

// A tube along a smooth curve through pts, tapering from r0 to r1.
export function tube(pts, r0, r1, color) {
  var curve = new THREE.CatmullRomCurve3(pts.map(v3)), T = 48, R = 8;
  var g = new THREE.TubeGeometry(curve, T, 1, R, false), p = g.attributes.position, c = new THREE.Vector3(), q = new THREE.Vector3();
  for (var i = 0; i < p.count; i++) {
    var j = Math.floor(i / (R + 1)), t = j / T;
    curve.getPointAt(t, c);
    q.fromBufferAttribute(p, i).sub(c).multiplyScalar(r0 + (r1 - r0) * t).add(c);
    p.setXYZ(i, q.x, q.y, q.z);
  }
  g.computeVertexNormals();
  return tinted(g, color);
}

function v3(a) { return a.isVector3 ? a : new THREE.Vector3(a[0], a[1], a[2]); }
function flat(list) { return list.reduce(function (o, x) { return o.concat(x); }, []); }

// ── Figures ──────────────────────────────────────────────────────────────
// The parts every standing figure shares: legs, waist cloth, torso, neck,
// and (unless o.crown is false) the crown. o.wide broadens the chest; o.long
// lets the cloth fall to the ankles; o.legs / o.skirt false leave those off
// for another pose.
function standing(o) {
  var B = o.body, C = o.cloth, G = o.gold, w = o.wide || 1;
  return flat([
    o.legs === false ? [] : flat([
      limb([0.13, 1.0, 0], [0.15, 0.55, 0.04], 0.1 * w, 0.075, B), limb([0.15, 0.55, 0.04], [0.17, 0.09, 0], 0.075, 0.05, B),
      limb([-0.13, 1.0, 0], [-0.17, 0.55, 0.02], 0.1 * w, 0.075, B), limb([-0.17, 0.55, 0.02], [-0.19, 0.09, -0.02], 0.075, 0.05, B),
      [ball([0.18, 0.04, 0.06], 0.07, B, [0.8, 0.5, 1.5]), ball([-0.2, 0.04, 0.04], 0.07, B, [0.8, 0.5, 1.5])]]),
    // Waist cloth: a flared skirt to the knees (or the ankles), and a sash.
    o.skirt === false ? [] : [lathe(0, 0, o.long ? [[0.17, 1.1], [0.2, 0.95], [0.25, 0.5], [0.27, 0.15], [0.25, 0.12]]
                                                 : [[0.18, 1.1], [0.21, 0.95], [0.27, 0.62], [0.25, 0.58]], C, [1.15, 0.85])],
    lathe(0, 0, [[0.2, 1.12], [0.21, 1.06], [0.2, 1.0]], G, [1.2 * w, 0.9]),
    // Torso: broad at the chest, narrow at the waist.
    lathe(0, 0.01, [[0.16, 1.08], [0.19, 1.25], [0.24 * w, 1.45], [0.25 * w, 1.58], [0.18, 1.68], [0.07, 1.72]], B, [1.25, 0.7]),
    limb([0, 1.68, 0], [0, 1.8, 0.01], 0.06, 0.055, B),
    // A necklace and the crown (mukut) with its finial.
    lathe(0, 0.02, [[0.15, 1.6], [0.13, 1.63]], G, [1.2, 0.8]),
    o.crown === false ? [] : [lathe(0, 0, [[0.12, 1.93], [0.13, 2.0], [0.1, 2.12], [0.05, 2.22], [0.015, 2.3], [0, 2.3]], G),
                              ball([0, 2.32, 0], 0.025, G)]
  ]);
}
// An arm from the shoulder through the elbow to the hand.
function arm(sh, el, hand, B, r) {
  r = r || 1;
  return flat([ball(sh, 0.11 * r, B), limb(sh, el, 0.085 * r, 0.065 * r, B), limb(el, hand, 0.065 * r, 0.05 * r, B), ball(hand, 0.055 * r, B)]);
}

// Hanuman: broad-chested, a monkey's muzzle and round ears, the tail
// curling up behind him over his head. His arms are separate so a pose can
// change one at a time: the mace on his right shoulder, the left hand on his
// hip or raising a banner.
export var HANUMAN = { body: '#ffb84a', cloth: '#ff6a1a', gold: '#ffe27a' };
// His tail, from the base of his back round to its tip over his head.
export var HANUMAN_TAIL = [[0, 1.0, -0.14], [0.06, 0.72, -0.42], [0.3, 0.82, -0.62], [0.5, 1.4, -0.52], [0.52, 2.0, -0.32],
                           [0.38, 2.42, -0.14], [0.17, 2.42, -0.06], [0.14, 2.24, 0.0], [0.24, 2.18, 0.02]];
export function hanumanBody(c, legs, skirt) {
  c = c || HANUMAN;
  var B = c.body;
  return standing({ body: B, cloth: c.cloth, gold: c.gold, wide: 1.2, legs: legs, skirt: skirt }).concat(flat([
    ball([0, 1.86, 0.01], 0.13, B),
    ball([0, 1.81, 0.11], 0.075, B, [1.25, 0.8, 1]),                      // muzzle
    ball([0.135, 1.88, -0.01], 0.045, B, [0.6, 1, 1]), ball([-0.135, 1.88, -0.01], 0.045, B, [0.6, 1, 1]),
    tube(HANUMAN_TAIL, 0.05, 0.022, B)
  ]));
}
// Hanuman kneeling on his right knee, both hands held out together to
// offer something (it rests at KNEEL_HANDS).
export var KNEEL_HANDS = [0, 1.2, 0.47];
var KNEEL_DY = -0.42;
// Legs kneeling on the right knee, the left knee up (thighs in T).
function kneelLegs(B, T) {
  return flat([
    // Left leg: the knee up, the foot flat in front.
    limb([0.13, 0.58, 0], [0.15, 0.6, 0.42], 0.12, 0.075, T || B), limb([0.15, 0.6, 0.42], [0.17, 0.09, 0.44], 0.075, 0.05, B),
    [ball([0.18, 0.04, 0.52], 0.07, B, [0.8, 0.5, 1.5])],
    // Right leg: the knee on the ground, the shin back along it.
    limb([-0.13, 0.58, 0], [-0.17, 0.09, 0.16], 0.12, 0.075, T || B), limb([-0.17, 0.09, 0.16], [-0.19, 0.08, -0.3], 0.075, 0.05, B),
    [ball([-0.19, 0.06, -0.38], 0.06, B, [0.8, 0.5, 1.4])]
  ]);
}
export function hanumanKneel(c) {
  c = c || HANUMAN;
  var B = c.body;
  var upper = hanumanBody(c, false);
  upper.forEach(function (g) { g.translate(0, KNEEL_DY, 0); });
  return upper.concat(kneelLegs(B), flat([
    arm([0.31, 1.2, 0], [0.34, 0.98, 0.22], [0.07, 1.13, 0.43], B),
    arm([-0.31, 1.2, 0], [-0.34, 0.98, 0.22], [-0.07, 1.13, 0.43], B)
  ]));
}
export function hanumanArm(kind, c) {
  c = c || HANUMAN;
  var B = c.body, G = c.gold;
  if (kind === 'mace') {
    // Right arm (-x) bent up to hold the mace on the shoulder.
    return arm([-0.31, 1.62, 0], [-0.47, 1.38, 0.1], [-0.35, 1.63, 0.19], B).concat(flat([
      limb([-0.35, 1.45, 0.24], [-0.3, 2.02, -0.2], 0.025, 0.025, G),
      lathe(-0.29, -0.27, [[0, 1.98], [0.1, 2.02], [0.17, 2.14], [0.16, 2.24], [0.09, 2.32], [0.03, 2.36], [0, 2.4]], G)
    ]));
  }
  if (kind === 'banner') {
    // Left arm (+x) raised, the hand round a staff; a saffron pennant on top,
    // streaming away from him (its far end is x > 0.56: see BANNER_WAVE).
    return arm([0.31, 1.62, 0], [0.5, 1.42, 0.1], [0.53, 1.72, 0.16], B).concat(flat([
      limb([0.54, 0.95, 0.16], [0.54, 2.95, 0.16], 0.02, 0.016, G),
      ball([0.54, 2.98, 0.16], 0.035, G),
      [tinted(triangle([0.56, 2.9, 0.16], [0.56, 2.32, 0.16], [1.45, 2.66, 0.16]), c.cloth)]
    ]));
  }
  if (kind === 'fold') {
    // Both hands joined before his chest (both arms, so use it alone).
    return arm([-0.31, 1.62, 0], [-0.38, 1.34, 0.14], [-0.03, 1.5, 0.27], B)
      .concat(arm([0.31, 1.62, 0], [0.38, 1.34, 0.14], [0.03, 1.5, 0.27], B));
  }
  if (kind === 'bless') {
    // Right arm (-x) raised, the palm turned out in blessing (at HANU_BLESS).
    return flat([ball([-0.31, 1.62, 0], 0.11, B), limb([-0.31, 1.62, 0], [-0.45, 1.32, 0.1], 0.085, 0.065, B),
                 limb([-0.45, 1.32, 0.1], [-0.4, 1.6, 0.24], 0.065, 0.05, B), ball(HANU_BLESS, 0.06, B, [1, 1.3, 0.6])]);
  }
  if (kind === 'join') {
    // Both arms held out to either side, palms open, joining two who stand
    // there (both arms; the hands at JOIN_HANDS).
    return arm([-0.31, 1.62, 0], [-0.55, 1.45, 0.12], JOIN_HANDS[0], B).concat(arm([0.31, 1.62, 0], [0.55, 1.45, 0.12], JOIN_HANDS[1], B));
  }
  // Left arm (+x) akimbo, hand on the hip.
  return arm([0.31, 1.62, 0], [0.52, 1.32, -0.06], [0.25, 1.09, 0.05], B);
}
export var JOIN_HANDS = [[-0.8, 1.4, 0.22], [0.8, 1.4, 0.22]];
export var HANU_BLESS = [-0.4, 1.66, 0.25];
// Hanuman seated cross-legged, as a guru: his right hand raised in blessing
// (at HANU_SEATED_BLESS), his left resting on his knee. The hips at y = 0.3.
var SEAT_DY = -0.7;
export var HANU_SEATED_BLESS = [HANU_BLESS[0], HANU_BLESS[1] + SEAT_DY, HANU_BLESS[2]];
export function hanumanSeated(c) {
  c = c || HANUMAN;
  var B = c.body;
  var upper = hanumanBody(c, false, false).concat(hanumanArm('bless', c), arm([0.31, 1.62, 0], [0.43, 1.3, 0.06], [0.38, 1.03, 0.3], B));
  upper.forEach(function (g) { g.translate(0, SEAT_DY, 0); });
  return upper.concat(crossLegged(B, c.cloth));
}
export var BANNER_WAVE = 'float bx = max(p.x - 0.56, 0.0); p.z += sin(bx * 7.0 - uTime * 5.0) * 0.09 * bx; p.y -= bx * bx * 0.05;';
export function hanuman() { return hanumanBody().concat(hanumanArm('mace'), hanumanArm('hip')); }
// Earrings (kundal) and curling hair under the crown.
export function hanumanAdorn(c) {
  c = c || HANUMAN;
  var G = c.gold, H = '#ffd08a', out = [];
  [-1, 1].forEach(function (sd) {
    out.push(tinted(new THREE.TorusGeometry(0.042, 0.012, 8, 24).translate(sd * 0.15, 1.775, 0.01), G));
    out.push(ball([sd * 0.15, 1.725, 0.01], 0.016, G));
  });
  // Curls round the back and sides of the head: little falling spirals.
  for (var k = 0; k < 11; k++) {
    var a = Math.PI * (0.3 + 1.4 * k / 10), cx = Math.sin(a) * 0.135, cz = Math.cos(a) * 0.12 - 0.005, pts = [];
    for (var j = 0; j <= 10; j++) {
      var t = j / 10, sp = t * Math.PI * 3.2;
      pts.push([cx + Math.sin(a) * 0.02 + Math.cos(sp) * 0.022 * Math.cos(a), 1.97 - t * (0.12 + 0.05 * (k % 2)),
                cz + Math.cos(a) * 0.02 + Math.sin(sp) * 0.022]);
    }
    out.push(tube(pts, 0.011, 0.006, H));
  }
  return out;
}
// The sacred thread (janeu) over the left shoulder, across the chest to the
// right hip, as points along its length.
export var JANEU = [[0.27, 1.7, -0.02], [0.24, 1.63, 0.15], [0.13, 1.48, 0.215], [0.0, 1.34, 0.195],
                    [-0.1, 1.22, 0.155], [-0.17, 1.12, 0.18]];

// Ram: slender, a tall crown, the bow upright in his left hand, the right
// hand raised in blessing, his cloth falling to the ankles.
var RAM = { body: '#6ea4ff', cloth: '#ffd36a', gold: '#ffe8a0' };
function ramHead(c) {
  return [ball([0, 1.87, 0.01], 0.12, c.body, [0.92, 1.08, 0.95]),
          lathe(0, 0, [[0.12, 1.93], [0.14, 2.05], [0.1, 2.25], [0.05, 2.38], [0, 2.44]], c.gold)];
}
export function ram(c) {
  c = c || RAM;
  var B = c.body, G = c.gold;
  return standing({ body: B, cloth: c.cloth, gold: G, long: true }).concat(ramHead(c), flat([
    // Right arm (-x): elbow down, hand up, palm out.
    ball([-0.27, 1.6, 0], 0.09, B), limb([-0.27, 1.6, 0], [-0.36, 1.3, 0.08], 0.07, 0.055, B),
    limb([-0.36, 1.3, 0.08], [-0.32, 1.5, 0.2], 0.055, 0.045, B), ball([-0.32, 1.55, 0.21], 0.05, B, [1, 1.3, 0.6]),
    // Left arm (+x) down to the bow.
    ball([0.27, 1.6, 0], 0.09, B), limb([0.27, 1.6, 0], [0.38, 1.28, 0.02], 0.07, 0.055, B),
    limb([0.38, 1.28, 0.02], [0.42, 1.02, 0.08], 0.055, 0.045, B), ball([0.43, 1.0, 0.09], 0.05, B),
    tube([[0.45, 0.2, 0.09], [0.6, 0.6, 0.09], [0.66, 1.0, 0.09], [0.6, 1.45, 0.09], [0.45, 1.95, 0.09]], 0.022, 0.022, G),
    limb([0.45, 0.2, 0.09], [0.45, 1.95, 0.09], 0.006, 0.006, G)
  ]));
}
export var RAM_HAND = [-0.32, 1.55, 0.21];
// Ram the ascetic king: seated cross-legged, his hair knotted up like a
// hermit's, his right hand raised in blessing, the bow upright in his left;
// over him a king's parasol. Seated on y = 0; the head at RAM_SEATED_HEAD.
export var RAM_SEATED_HEAD = [0, 1.17, 0.01];
export function ramTapasvi() {
  var c = RAM, B = c.body, C = c.cloth, G = c.gold, H = '#c89868', DY = -0.7;
  var upper = standing({ body: B, cloth: C, gold: G, legs: false, skirt: false, crown: false }).concat(flat([
    ball([0, 1.87, 0.01], 0.12, B, [0.92, 1.08, 0.95]),
    // The knot of matted hair, bound with gold.
    ball([0, 2.04, -0.02], 0.085, H, [1, 1.15, 1]), ball([0, 2.15, -0.02], 0.05, H),
    lathe(0, -0.02, [[0.08, 1.98], [0.09, 2.01], [0.08, 2.04]], G),
    // Right arm (-x): elbow down, hand up, palm out.
    ball([-0.27, 1.6, 0], 0.09, B), limb([-0.27, 1.6, 0], [-0.36, 1.3, 0.08], 0.07, 0.055, B),
    limb([-0.36, 1.3, 0.08], [-0.32, 1.5, 0.2], 0.055, 0.045, B), ball([-0.32, 1.55, 0.21], 0.05, B, [1, 1.3, 0.6]),
    // Left arm (+x) out to the bow.
    ball([0.27, 1.6, 0], 0.09, B), limb([0.27, 1.6, 0], [0.48, 1.4, 0.08], 0.07, 0.055, B),
    limb([0.48, 1.4, 0.08], [0.68, 1.45, 0.22], 0.055, 0.045, B), ball([0.7, 1.45, 0.24], 0.05, B)
  ]));
  upper.forEach(function (g) { g.translate(0, DY, 0); });
  return upper.concat(crossLegged(B, C), flat([
    tube([[0.52, -0.1, 0.24], [0.68, 0.35, 0.24], [0.74, 0.75, 0.24], [0.68, 1.15, 0.24], [0.52, 1.6, 0.24]], 0.024, 0.024, G),
    limb([0.52, -0.1, 0.24], [0.52, 1.6, 0.24], 0.006, 0.006, G),
    // The parasol: a wide dome with a fringe and a finial.
    [lathe(0, -0.05, [[0, 2.02], [0.32, 1.97], [0.55, 1.85], [0.64, 1.76], [0.62, 1.74]], G),
     tinted(new THREE.TorusGeometry(0.63, 0.018, 6, 40).rotateX(Math.PI / 2).translate(0, 1.72, -0.05), G),
     ball([0, 2.07, -0.05], 0.05, G)]
  ]));
}
// Ram on one knee, his right hand reaching down in front of him (to
// RAM_REACH), his left on his raised knee; the bow laid by.
export var RAM_REACH = [-0.24, 0.6, 0.5];
export function ramKneel() {
  var c = RAM, B = c.body;
  var upper = standing({ body: B, cloth: c.cloth, gold: c.gold, legs: false, skirt: false, crown: false }).concat(ramHead(c));
  upper.push(lathe(0, 0, [[0.18, 1.1], [0.21, 0.97], [0.24, 0.84], [0.22, 0.82]], c.cloth, [1.15, 0.85]));
  upper.forEach(function (g) { g.translate(0, KNEEL_DY, 0); });
  return upper.concat(kneelLegs(B, c.cloth), flat([
    arm([-0.27, 1.18, 0], [-0.33, 0.9, 0.24], RAM_REACH, B, 0.8),
    arm([0.27, 1.18, 0], [0.37, 0.92, 0.16], [0.2, 0.7, 0.4], B, 0.8)
  ]));
}
// Ram holding Hanuman to his heart: Ram faces +z, Hanuman (a little
// smaller) faces him, his head at Ram's shoulder; their hearts meet near
// EMBRACE_HEART.
export var EMBRACE_HEART = [0.06, 1.48, 0.22];
export function embrace() {
  var c = RAM, B = c.body;
  var ramParts = standing({ body: B, cloth: c.cloth, gold: c.gold, long: true }).concat(ramHead(c), flat([
    arm([-0.27, 1.6, 0], [-0.38, 1.46, 0.3], [-0.06, 1.56, 0.64], B, 0.8),
    arm([0.27, 1.6, 0], [0.38, 1.38, 0.3], [0.18, 1.36, 0.66], B, 0.8)
  ]));
  var H = HANUMAN.body;
  var hanuParts = hanumanBody().concat(flat([
    arm([-0.31, 1.62, 0], [-0.42, 1.34, 0.26], [-0.16, 1.22, 0.58], H),
    arm([0.31, 1.62, 0], [0.42, 1.34, 0.26], [0.16, 1.22, 0.58], H)
  ]));
  hanuParts.forEach(function (g) { g.scale(0.93, 0.93, 0.93).rotateY(Math.PI).translate(0.1, 0, 0.42); });
  return ramParts.concat(hanuParts);
}
// Hanuman in flight, leaning far forward, his right arm straight up with
// the mountain of herbs on its palm (at FLY_PALM), his left fist forward.
export var FLY_PALM = [0, 0, 0];
export function hanumanFly() {
  var B = HANUMAN.body, P = 1.0;
  var m = new THREE.Matrix4().makeTranslation(0, 1, 0).multiply(new THREE.Matrix4().makeRotationX(P)).multiply(new THREE.Matrix4().makeTranslation(0, -1, 0));
  var body = hanumanBody();
  body.forEach(function (g) { g.applyMatrix4(m); });
  var rs = new THREE.Vector3(-0.31, 1.62, 0).applyMatrix4(m), ls = new THREE.Vector3(0.31, 1.62, 0).applyMatrix4(m);
  var hand = rs.clone().add(new THREE.Vector3(-0.02, 0.8, 0.04));
  FLY_PALM[0] = hand.x; FLY_PALM[1] = hand.y + 0.08; FLY_PALM[2] = hand.z;
  return body.concat(flat([
    arm(rs, rs.clone().add(new THREE.Vector3(-0.07, 0.42, 0)), hand, B),
    [ball(hand.clone().add(new THREE.Vector3(0, 0.05, 0)), 0.07, B, [1.3, 0.5, 1.3])],
    arm(ls, ls.clone().add(new THREE.Vector3(0.08, -0.05, 0.36)), ls.clone().add(new THREE.Vector3(0.04, 0.04, 0.74)), B)
  ]));
}
// Hanuman leaping: laid out almost flat along his flight, both arms
// reaching ahead; his mouth (where Ram's ring is held) at LEAP_MOUTH, his
// feet at LEAP_FEET.
export var LEAP_MOUTH = [0, 0, 0], LEAP_FEET = [0, 0, 0];
export function hanumanLeap() {
  var B = HANUMAN.body, P = 1.25;
  var m = new THREE.Matrix4().makeTranslation(0, 1, 0).multiply(new THREE.Matrix4().makeRotationX(P)).multiply(new THREE.Matrix4().makeTranslation(0, -1, 0));
  var body = hanumanBody();
  body.forEach(function (g) { g.applyMatrix4(m); });
  var mouth = new THREE.Vector3(0, 1.8, 0.19).applyMatrix4(m);
  LEAP_MOUTH[0] = mouth.x; LEAP_MOUTH[1] = mouth.y; LEAP_MOUTH[2] = mouth.z;
  new THREE.Vector3(0, 0, 0).applyMatrix4(m).toArray(LEAP_FEET);
  function reach(s) {
    var sh = new THREE.Vector3(0.31 * s, 1.62, 0).applyMatrix4(m), ahead = new THREE.Vector3(0, Math.cos(P), Math.sin(P));
    return arm(sh, sh.clone().addScaledVector(ahead, 0.36).add(new THREE.Vector3(0.08 * s, 0, 0)),
               sh.clone().addScaledVector(ahead, 0.72).add(new THREE.Vector3(-0.05 * s, 0, 0)), B);
  }
  return body.concat(reach(1), reach(-1));
}

// Hanuman as a child: a round belly, a big head, short limbs, a tuft of
// hair and his tail. 'reach': on his toes, his right hand up towards the
// sun; 'fly': laid out along his flight, both hands reaching ahead. His
// mouth is at BAL_MOUTH[pose].
export var BAL = { body: '#ffc45a', cloth: '#ff7a2a', gold: '#ffe48a' };
export var BAL_MOUTH = {};
export function balHanuman(pose) {
  var c = BAL, B = c.body, G = c.gold, fly = pose === 'fly';
  var parts = flat([
    limb([0.09, 0.36, 0], [0.1, 0.19, 0.03], 0.075, 0.06, B), limb([0.1, 0.19, 0.03], [0.11, 0.04, fly ? -0.04 : 0], 0.06, 0.045, B),
    limb([-0.09, 0.36, 0], [-0.1, 0.19, 0.03], 0.075, 0.06, B), limb([-0.1, 0.19, 0.03], [-0.11, 0.04, fly ? -0.06 : -0.02], 0.06, 0.045, B),
    [ball([0.11, 0.02, 0.04], 0.05, B, [0.8, 0.5, 1.4]), ball([-0.11, 0.02, 0.02], 0.05, B, [0.8, 0.5, 1.4])],
    [lathe(0, 0, [[0.13, 0.43], [0.155, 0.37], [0.165, 0.31], [0.15, 0.29]], c.cloth, [1.1, 0.9])],
    [lathe(0, 0.01, [[0.12, 0.34], [0.165, 0.42], [0.175, 0.5], [0.15, 0.58], [0.1, 0.64], [0.05, 0.665]], B, [1.1, 0.95])],
    [lathe(0, 0.03, [[0.11, 0.6], [0.095, 0.62]], G, [1.1, 0.9])],
    limb([0, 0.64, 0], [0, 0.68, 0.01], 0.05, 0.05, B),
    [ball([0, 0.79, 0.01], 0.15, B),
     ball([0, 0.745, 0.115], 0.072, B, [1.2, 0.85, 1]),
     ball([0.15, 0.81, -0.01], 0.05, B, [0.6, 1, 1]), ball([-0.15, 0.81, -0.01], 0.05, B, [0.6, 1, 1]),
     ball([0, 0.95, 0.03], 0.035, G, [1, 1.4, 1])],
    tube([[0, 0.36, -0.1], [0.04, 0.24, -0.28], [0.18, 0.32, -0.44], [0.29, 0.56, -0.42], [0.28, 0.82, -0.28], [0.19, 0.92, -0.2], [0.15, 0.86, -0.15]],
         0.035, 0.018, B)
  ]);
  var m = new THREE.Matrix4();
  if (fly) m.makeTranslation(0, 0.36, 0).multiply(new THREE.Matrix4().makeRotationX(1.2)).multiply(new THREE.Matrix4().makeTranslation(0, -0.36, 0));
  parts.forEach(function (g) { g.applyMatrix4(m); });
  var mouth = new THREE.Vector3(0, 0.74, 0.19).applyMatrix4(m);
  BAL_MOUTH[pose] = [mouth.x, mouth.y, mouth.z];
  var rs = new THREE.Vector3(-0.15, 0.58, 0).applyMatrix4(m), ls = new THREE.Vector3(0.15, 0.58, 0).applyMatrix4(m);
  if (fly) {
    var ahead = new THREE.Vector3(0, Math.cos(1.2), Math.sin(1.2));
    [[rs, -1], [ls, 1]].forEach(function (q) {
      parts = parts.concat(arm(q[0], q[0].clone().addScaledVector(ahead, 0.16).add(new THREE.Vector3(0.04 * q[1], 0, 0)),
                               q[0].clone().addScaledVector(ahead, 0.32).add(new THREE.Vector3(-0.04 * q[1], 0.02, 0)), B, 0.6));
    });
  } else {
    // The right hand up and out towards the sun, the left down by his side.
    parts = parts.concat(arm(rs, [-0.24, 0.76, 0.08], [-0.24, 0.98, 0.2], B, 0.6),
                         arm(ls, [0.22, 0.45, 0.06], [0.2, 0.34, 0.12], B, 0.6));
  }
  return parts;
}
// A devotee seated cross-legged (as in a boat), palms joined before his
// heart; a white dhoti, a shawl over one shoulder, a tuft of hair. Points
// to draw from: his head (mind), mouth (word), joined palms (deed), heart.
export var BHAKT = { body: '#ffd0a4', cloth: '#fff2d8', gold: '#ffe0a0' };
export var BHAKT_AT = { head: [0, 1.25, 0.02], mouth: [0, 1.12, 0.11], palms: [0, 0.86, 0.3], heart: [0, 0.88, 0.14] };
export function bhakt(c) {
  c = c || BHAKT;
  var B = c.body, C = c.cloth, DY = -0.7;
  var upper = standing({ body: B, cloth: C, gold: c.gold, legs: false, skirt: false, crown: false }).concat(flat([
    ball([0, 1.86, 0.01], 0.115, B, [0.92, 1.08, 0.95]),
    ball([0, 1.95, -0.07], 0.045, B),
    tube([[0.2, 1.66, 0.02], [0.12, 1.48, 0.16], [-0.06, 1.3, 0.17], [-0.21, 1.12, 0.1]], 0.045, 0.035, C)
  ]));
  upper.forEach(function (g) { g.translate(0, DY, 0); });
  return upper.concat(crossLegged(B, C), flat([
    // Palms joined before the heart.
    arm([-0.27, 0.9, 0], [-0.33, 0.68, 0.14], [-0.03, 0.86, 0.29], B, 0.85),
    arm([0.27, 0.9, 0], [0.33, 0.68, 0.14], [0.03, 0.86, 0.29], B, 0.85),
    [ball([0, 0.9, 0.3], 0.045, B, [0.7, 1.6, 0.6])]
  ]));
}
// Seated cross-legged: the cloth over the hips and the crossed legs, the
// feet; the hips at y = 0.3, for an upper body lowered by 0.7.
function crossLegged(B, C) {
  return flat([
    [lathe(0, 0, [[0.2, 0.42], [0.24, 0.32], [0.25, 0.22], [0.2, 0.18]], C, [1.15, 0.9])],
    limb([0.13, 0.26, 0.02], [0.4, 0.17, 0.3], 0.11, 0.08, C), limb([0.4, 0.17, 0.3], [-0.12, 0.12, 0.44], 0.075, 0.06, C),
    limb([-0.13, 0.26, 0.02], [-0.4, 0.17, 0.3], 0.11, 0.08, C), limb([-0.4, 0.17, 0.3], [0.12, 0.1, 0.42], 0.075, 0.06, C),
    [ball([-0.17, 0.12, 0.46], 0.05, B, [1.4, 0.5, 0.8]), ball([0.17, 0.1, 0.44], 0.05, B, [1.4, 0.5, 0.8])]
  ]);
}
// A sage at his fire: the devotee's pose in saffron, white hair knotted up
// and a long white beard.
export function rishi() {
  var W = '#fff6ec';
  return bhakt({ body: '#ffd8b0', cloth: '#ffa040', gold: '#ffe0a0' }).concat([
    ball([0, 1.34, -0.03], 0.075, W, [1, 1.2, 1]),
    ball([0, 0.99, 0.1], 0.07, W, [1, 1.7, 0.7])
  ]);
}
// Tulsidas: the devotee's pose in white, a short white beard and a saffron
// tilak on his brow.
export function tulsidas() {
  return bhakt({ body: '#ffd8b4', cloth: '#fffaf2', gold: '#ffe8c0' }).concat([
    ball([0, 1.05, 0.085], 0.06, '#fff6ec', [1.05, 1.15, 0.8]),
    ball([0, 1.23, 0.112], 0.012, '#ff6a1a', [1, 3, 0.6])
  ]);
}
// Lakshman: Ram's form in gold, a quiver on his back, the bow in his hand.
export function lakshman(c) {
  return ram(c || { body: '#ffcf7a', cloth: '#ff8a3a', gold: '#fff0b0' })
    .concat([tinted(new THREE.CylinderGeometry(0.06, 0.05, 0.55, 8).rotateZ(0.5).translate(0.12, 1.5, -0.2), '#ffb060')]);
}

// A woman in a sari: slighter, the cloth to the ankles and a fold over the
// shoulder, her hair in a bun; a small crown when she is a queen.
function woman(c, crown) {
  var B = c.body, G = c.gold;
  return standing({ body: B, cloth: c.cloth, gold: G, wide: 0.82, long: true, crown: false }).concat(flat([
    ball([0, 1.86, 0.01], 0.11, B, [0.9, 1.1, 0.95]),
    ball([0, 1.9, -0.11], 0.065, B),
    tube([[0.2, 1.66, 0.02], [0.13, 1.5, 0.17], [-0.05, 1.32, 0.17], [-0.2, 1.12, 0.12]], 0.05, 0.04, c.cloth),
    crown ? [lathe(0, 0, [[0.1, 1.95], [0.11, 2.01], [0.08, 2.1], [0.03, 2.16], [0, 2.17]], G)]
          : [tinted(new THREE.TorusGeometry(0.105, 0.01, 6, 24).rotateX(Math.PI / 2 - 0.25).translate(0, 1.93, 0.01), G)]
  ]));
}
// Anjani holding the infant Hanuman (in his own gold) in her arms.
export function anjani() {
  var c = { body: '#f4a6d8', cloth: '#c070ff', gold: '#ffd8f0' }, B = c.body;
  return woman(c, false).concat(flat([
    arm([-0.22, 1.58, 0], [-0.3, 1.3, 0.12], [0.06, 1.3, 0.27], B, 0.85),
    arm([0.22, 1.58, 0], [0.31, 1.34, 0.1], [0.02, 1.47, 0.27], B, 0.85),
    ball([0.02, 1.38, 0.28], 0.12, HANUMAN.body, [1.6, 0.85, 0.9]),
    ball([-0.19, 1.45, 0.28], 0.08, HANUMAN.body),
    ball([-0.19, 1.43, 0.36], 0.035, HANUMAN.body, [1.2, 0.8, 1]),
    tube([[0.2, 1.36, 0.26], [0.3, 1.42, 0.24], [0.3, 1.52, 0.26], [0.24, 1.55, 0.3]], 0.018, 0.01, HANUMAN.body)
  ]));
}
// Sita, hands joined in front of her heart.
export function sita() {
  var c = { body: '#ffc8a8', cloth: '#ff4a78', gold: '#ffe0a0' }, B = c.body;
  return woman(c, true).concat(flat([
    arm([-0.22, 1.58, 0], [-0.3, 1.32, 0.08], [-0.02, 1.45, 0.24], B, 0.85),
    arm([0.22, 1.58, 0], [0.3, 1.32, 0.08], [0.02, 1.45, 0.24], B, 0.85)
  ]));
}
// Sita as the mother who gives: her right hand raised in blessing (at
// SITA_BLESS), her left lowered, open.
export var SITA_BLESS = [-0.3, 1.56, 0.2];
export function sitaBless() {
  var c = { body: '#ffc8a8', cloth: '#ff4a78', gold: '#ffe0a0' }, B = c.body;
  return woman(c, true).concat(flat([
    ball([-0.22, 1.58, 0], 0.08, B), limb([-0.22, 1.58, 0], [-0.33, 1.3, 0.06], 0.065, 0.05, B),
    limb([-0.33, 1.3, 0.06], [-0.3, 1.51, 0.19], 0.05, 0.042, B), ball(SITA_BLESS, 0.045, B, [1, 1.3, 0.6]),
    arm([0.22, 1.58, 0], [0.31, 1.3, 0.06], [0.36, 1.08, 0.2], B, 0.85)
  ]));
}
// Sita seated on a low stone (its top at y = 0.45), her hands in her lap
// (cupped at SITA_LAP), the sari over her knees to her feet.
export var SITA_LAP = [0, 0.7, 0.33];
export function sitaSeated() {
  var c = { body: '#ffc8a8', cloth: '#ff4a78', gold: '#ffe0a0' }, B = c.body, C = c.cloth;
  var upper = standing({ body: B, cloth: C, gold: c.gold, wide: 0.82, long: true, crown: false, legs: false, skirt: false }).concat(flat([
    ball([0, 1.86, 0.03], 0.11, B, [0.9, 1.1, 0.95]),
    ball([0, 1.9, -0.09], 0.065, B),
    tube([[0.2, 1.66, 0.02], [0.13, 1.5, 0.17], [-0.05, 1.32, 0.17], [-0.2, 1.12, 0.12]], 0.05, 0.04, C),
    [tinted(new THREE.TorusGeometry(0.105, 0.01, 6, 24).rotateX(Math.PI / 2 - 0.25).translate(0, 1.93, 0.03), c.gold)]
  ]));
  upper.forEach(function (g) { g.translate(0, -0.5, 0); });
  return upper.concat(flat([
    [lathe(0, 0, [[0.21, 0.62], [0.25, 0.52], [0.26, 0.45], [0.2, 0.42]], C, [1.15, 0.9])],
    limb([0.12, 0.5, 0.02], [0.13, 0.5, 0.42], 0.11, 0.09, C), limb([0.13, 0.5, 0.42], [0.14, 0.08, 0.46], 0.085, 0.07, C),
    limb([-0.12, 0.5, 0.02], [-0.13, 0.5, 0.42], 0.11, 0.09, C), limb([-0.13, 0.5, 0.42], [-0.14, 0.08, 0.46], 0.085, 0.07, C),
    [ball([0, 0.36, 0.43], 0.16, C, [1.3, 1.3, 0.4]),
     ball([0.14, 0.04, 0.53], 0.06, B, [0.8, 0.5, 1.5]), ball([-0.14, 0.04, 0.53], 0.06, B, [0.8, 0.5, 1.5])],
    arm([-0.22, 1.08, 0], [-0.28, 0.84, 0.13], [-0.05, 0.69, 0.32], B, 0.85),
    arm([0.22, 1.08, 0], [0.28, 0.84, 0.13], [0.05, 0.69, 0.32], B, 0.85)
  ]));
}
// An asura: hulking, horned and tusked, a club raised in his right hand.
// Drawn dark, not as light: see the eyes at ASURA_EYES.
export var ASURA_EYES = [[0.065, 1.95, 0.2], [-0.065, 1.95, 0.2]];
export function asura() {
  var B = '#140a0c', E = '#ff2a10';
  return flat([
    limb([0.17, 1.0, 0], [0.22, 0.52, 0.06], 0.15, 0.11, B), limb([0.22, 0.52, 0.06], [0.24, 0.08, 0], 0.11, 0.08, B),
    limb([-0.17, 1.0, 0], [-0.22, 0.52, 0.06], 0.15, 0.11, B), limb([-0.22, 0.52, 0.06], [-0.24, 0.08, 0], 0.11, 0.08, B),
    [ball([0.25, 0.05, 0.07], 0.09, B, [0.9, 0.5, 1.5]), ball([-0.25, 0.05, 0.07], 0.09, B, [0.9, 0.5, 1.5]),
     lathe(0, 0, [[0.26, 1.12], [0.32, 0.86], [0.3, 0.8]], B, [1.15, 0.85]),
     lathe(0, 0.02, [[0.24, 1.02], [0.3, 1.22], [0.4, 1.46], [0.42, 1.62], [0.27, 1.76], [0.1, 1.82]], B, [1.2, 0.8]),
     ball([0, 1.92, 0.06], 0.16, B), ball([0, 1.83, 0.15], 0.1, B, [1.3, 0.8, 1])],
    tube([[0.1, 2.0, 0.02], [0.21, 2.1, 0], [0.25, 2.28, -0.04], [0.18, 2.42, -0.06]], 0.045, 0.008, B),
    tube([[-0.1, 2.0, 0.02], [-0.21, 2.1, 0], [-0.25, 2.28, -0.04], [-0.18, 2.42, -0.06]], 0.045, 0.008, B),
    tube([[0.07, 1.8, 0.22], [0.09, 1.86, 0.28], [0.08, 1.94, 0.29]], 0.02, 0.006, '#3a2a24'),
    tube([[-0.07, 1.8, 0.22], [-0.09, 1.86, 0.28], [-0.08, 1.94, 0.29]], 0.02, 0.006, '#3a2a24'),
    ASURA_EYES.map(function (e) { return ball(e, 0.028, E); }),
    arm([-0.42, 1.62, 0], [-0.62, 1.86, 0.05], [-0.56, 2.16, 0.1], B, 1.4),
    limb([-0.56, 2.16, 0.1], [-0.36, 2.78, -0.12], 0.05, 0.12, B),
    arm([0.42, 1.62, 0], [0.58, 1.42, 0.26], [0.52, 1.48, 0.52], B, 1.4)
  ]);
}

// Bharat, Ram's brother, as he waited for him: an ascetic, his hair knotted
// up, no crown, carrying Ram's padukas on his head with both hands.
export var BHARAT_HEART = [0, 1.45, 0.16];
export function bharat() {
  var B = '#7a9cf0', C = '#e0a050', G = '#ffe2a0';
  return standing({ body: B, cloth: C, gold: G, long: true, crown: false }).concat(flat([
    ball([0, 1.87, 0.01], 0.12, B, [0.92, 1.08, 0.95]),
    ball([0, 2.01, -0.03], 0.085, '#c09060', [1, 0.9, 1]),                   // the knot of his hair
    arm([-0.27, 1.6, 0], [-0.42, 1.88, 0.08], [-0.12, 2.12, 0.06], B, 0.8),
    arm([0.27, 1.6, 0], [0.42, 1.88, 0.08], [0.12, 2.12, 0.06], B, 0.8),
    // The padukas: two soles on his head, toes forward, each with its knob.
    [ball([-0.06, 2.14, 0.02], 0.09, G, [0.55, 0.16, 1.5]), ball([0.06, 2.14, 0.02], 0.09, G, [0.55, 0.16, 1.5]),
     ball([-0.06, 2.2, 0.08], 0.022, G), ball([0.06, 2.2, 0.08], 0.022, G)]
  ]));
}
// Sugriva, king of the vanaras: Hanuman's build in paler gold and green,
// his right hand held out to clasp another's (at SUGRIVA_HAND).
export var SUGRIVA_HAND = [-0.3, 1.38, 0.56];
export var SUGRIVA = { body: '#f0d070', cloth: '#5aa040', gold: '#fff0a0' };
export function sugriva() {
  var c = SUGRIVA, B = c.body;
  return hanumanBody(c).concat(hanumanArm('hip', c), flat([
    ball([0, 1.74, 0.1], 0.06, B, [1.2, 1.1, 0.8]),
    arm([-0.31, 1.62, 0], [-0.42, 1.4, 0.26], SUGRIVA_HAND, B)
  ]));
}
// Vibhishan: Ravan's brother who came over to Ram, dark violet, his hands
// joined; bareheaded until Ram crowns him (see crown()).
export var VIB_HEART = [0, 1.45, 0.18];
export function vibhishan() {
  var B = '#9a86ff', C = '#ffcf5a', G = '#ffe6a0';
  return standing({ body: B, cloth: C, gold: G, long: true, wide: 1.1, crown: false }).concat(flat([
    ball([0, 1.87, 0.01], 0.125, B, [0.95, 1.05, 0.95]),
    tube([[0.05, 1.8, 0.1], [0.06, 1.76, 0.13], [0.06, 1.72, 0.12]], 0.012, 0.004, '#ffffff'),
    tube([[-0.05, 1.8, 0.1], [-0.06, 1.76, 0.13], [-0.06, 1.72, 0.12]], 0.012, 0.004, '#ffffff'),
    arm([-0.29, 1.6, 0], [-0.36, 1.32, 0.14], [-0.03, 1.48, 0.27], B, 0.9),
    arm([0.29, 1.6, 0], [0.36, 1.32, 0.14], [0.03, 1.48, 0.27], B, 0.9)
  ]));
}
// A crown (mukut) on its own, its rim at y = 0, to set on someone's head.
export function crown(G) {
  G = G || '#ffe27a';
  var out = [lathe(0, 0, [[0.13, 0], [0.15, 0.1], [0.12, 0.28], [0.06, 0.42], [0.02, 0.5], [0, 0.5]], G), ball([0, 0.52, 0], 0.03, G)];
  for (var k = 0; k < 8; k++) {
    var a = k / 8 * Math.PI * 2;
    out.push(ball([Math.sin(a) * 0.15, 0.06, Math.cos(a) * 0.15], 0.02, k % 2 ? '#ff6a8a' : '#8affd0'));
  }
  return out;
}
// A throne: a seat on four legs, arms, a tall rounded back, a cushion, and
// a parasol (chhatra) over it.
export function throne() {
  var G = '#ffd870', R = '#ff6a6a';
  function bx(w, h, d, x, y, z, col) { return tinted(new THREE.BoxGeometry(w, h, d).translate(x, y, z), col); }
  return flat([
    [bx(0.9, 0.1, 0.7, 0, 0.55, 0, G), bx(0.82, 0.08, 0.62, 0, 0.64, 0.02, R)],
    [[-0.4, -0.3], [0.4, -0.3], [-0.4, 0.3], [0.4, 0.3]].map(function (p) { return bx(0.07, 0.5, 0.07, p[0], 0.25, p[1], G); }),
    [bx(0.07, 0.3, 0.6, -0.45, 0.78, 0, G), bx(0.07, 0.3, 0.6, 0.45, 0.78, 0, G)],
    [bx(0.9, 0.95, 0.07, 0, 1.08, -0.33, G),
     tinted(new THREE.TorusGeometry(0.45, 0.04, 8, 24, Math.PI).translate(0, 1.55, -0.33), G),
     ball([0, 2.02, -0.33], 0.06, G)],
    limb([0, 0.6, -0.45], [0, 3.0, -0.45], 0.025, 0.02, G),
    [lathe(0, -0.45, [[0, 3.25], [0.55, 2.95], [0.6, 2.9], [0, 2.92]], R)]
  ]);
}
// Ten guardians of the directions would crowd the sky; these are the eight,
// each with his emblem on a staff in his right hand (kind: yama, kubera,
// indra, agni, varuna, vayu, nirrti, ishana).
export var DIKPALA = {
  yama: { body: '#6a78c8', cloth: '#c83a3a' }, kubera: { body: '#ffd070', cloth: '#4aa070' },
  indra: { body: '#ffe8c0', cloth: '#ffa040' }, agni: { body: '#ff8a50', cloth: '#ffd040' },
  varuna: { body: '#70c0ff', cloth: '#e8f4ff' }, vayu: { body: '#d0f4ff', cloth: '#90c8ff' },
  nirrti: { body: '#9a80d0', cloth: '#5a3a6a' }, ishana: { body: '#f4f6ff', cloth: '#ffa0b0' }
};
export function dikpala(kind) {
  var c = DIKPALA[kind], B = c.body, G = '#ffe6a0', top = [-0.48, 2.3, 0.13];
  var out = standing({ body: B, cloth: c.cloth, gold: G, wide: kind === 'kubera' ? 1.35 : 1.1, long: true }).concat(flat([
    ball([0, 1.87, 0.01], 0.125, B),
    arm([-0.31, 1.62, 0], [-0.47, 1.34, 0.06], [-0.5, 1.22, 0.15], B),
    limb([-0.52, 0.0, 0.16], top, 0.022, 0.02, G)
  ]));
  if (kind === 'kubera') {
    // Round-bellied, a pot of jewels in his left hand.
    out = out.concat([ball([0, 1.25, 0.12], 0.24, B, [1, 0.9, 0.8])], arm([0.36, 1.6, 0], [0.5, 1.32, 0.12], [0.36, 1.3, 0.34], B),
                     [ball([0.36, 1.38, 0.36], 0.11, G, [1, 0.85, 1]), ball([0.33, 1.49, 0.36], 0.035, '#ff5a7a'),
                      ball([0.4, 1.5, 0.34], 0.035, '#6affc0'), ball([0.36, 1.52, 0.4], 0.03, '#ffffff')]);
  } else out = out.concat(arm([0.31, 1.62, 0], [0.52, 1.32, -0.06], [0.25, 1.09, 0.05], B));
  if (kind === 'yama') {
    // A buffalo's horns on his crown; a noose hangs from the staff's head.
    out = out.concat(tube([[0.1, 2.08, 0], [0.26, 2.12, 0], [0.34, 2.26, 0.02], [0.3, 2.38, 0.06]], 0.035, 0.008, G),
                     tube([[-0.1, 2.08, 0], [-0.26, 2.12, 0], [-0.34, 2.26, 0.02], [-0.3, 2.38, 0.06]], 0.035, 0.008, G),
                     [ball([-0.48, 2.36, 0.13], 0.08, G, [1, 1.5, 1]),
                      tinted(new THREE.TorusGeometry(0.13, 0.014, 6, 24).translate(-0.48, 2.12, 0.18), G)]);
  } else if (kind === 'kubera') out.push(ball([-0.48, 2.36, 0.13], 0.09, G));
  else if (kind === 'indra') {
    out = out.concat([ball([-0.48, 2.42, 0.13], 0.05, G)], limb([-0.48, 2.3, 0.13], [-0.48, 2.55, 0.13], 0.035, 0.01, G),
                     tube([[-0.48, 2.36, 0.13], [-0.6, 2.44, 0.13], [-0.56, 2.56, 0.13]], 0.02, 0.005, G),
                     tube([[-0.48, 2.36, 0.13], [-0.36, 2.44, 0.13], [-0.4, 2.56, 0.13]], 0.02, 0.005, G));
  } else if (kind === 'agni') out.push(tinted(new THREE.ConeGeometry(0.09, 0.32, 10).translate(-0.48, 2.46, 0.13), '#ffb040'));
  else if (kind === 'varuna') out.push(tinted(new THREE.TorusGeometry(0.14, 0.018, 6, 24).translate(-0.48, 2.45, 0.13), G));
  else if (kind === 'vayu') out.push(tinted(triangle([-0.48, 2.3, 0.13], [-0.48, 2.0, 0.13], [-0.05, 2.2, 0.13]), c.cloth));
  else if (kind === 'nirrti') out = out.concat(limb([-0.48, 2.3, 0.13], [-0.48, 2.8, 0.13], 0.03, 0.006, '#e0e8ff'));
  else {
    out = out.concat(limb([-0.48, 2.3, 0.13], [-0.48, 2.62, 0.13], 0.016, 0.004, G),
                     tube([[-0.48, 2.34, 0.13], [-0.62, 2.38, 0.13], [-0.64, 2.56, 0.13]], 0.016, 0.004, G),
                     tube([[-0.48, 2.34, 0.13], [-0.34, 2.38, 0.13], [-0.32, 2.56, 0.13]], 0.016, 0.004, G));
  }
  return out;
}
// Brahma: four faces under one crown, a white beard, four arms (blessing,
// a book, a rosary, a water pot), standing on a lotus.
export function brahma() {
  var B = '#ffc880', C = '#ff8a4a', G = '#ffe8a0', W = '#fff4e8';
  var out = standing({ body: B, cloth: C, gold: G, long: true, crown: false });
  out.forEach(function (g) { g.translate(0, 0.18, 0); });
  return out.concat(lotus(0.36, 0.2), flat([
    ball([0, 2.05, 0.03], 0.11, B), ball([0.12, 2.04, -0.02], 0.095, B), ball([-0.12, 2.04, -0.02], 0.095, B), ball([0, 2.04, -0.12], 0.095, B),
    ball([0, 1.93, 0.11], 0.07, W, [1.2, 1.5, 0.7]),
    lathe(0, -0.02, [[0.21, 2.12], [0.22, 2.22], [0.16, 2.4], [0.07, 2.52], [0, 2.55]], G),
    arm([-0.27, 1.78, 0], [-0.36, 1.48, 0.08], [-0.32, 1.7, 0.2], B, 0.85),
    arm([0.27, 1.78, 0], [0.38, 1.5, 0.1], [0.18, 1.48, 0.3], B, 0.85),
    [tinted(new THREE.BoxGeometry(0.22, 0.15, 0.06).translate(0.2, 1.5, 0.35), '#ffe0a0')],
    arm([-0.25, 1.8, -0.05], [-0.52, 1.98, -0.05], [-0.56, 2.26, 0], B, 0.75),
    [tinted(new THREE.TorusGeometry(0.1, 0.014, 6, 20).translate(-0.56, 2.3, 0.02), '#ffffff')],
    arm([0.25, 1.8, -0.05], [0.52, 1.98, -0.05], [0.55, 2.24, 0], B, 0.75),
    [ball([0.57, 2.3, 0.04], 0.075, G)], limb([0.6, 2.32, 0.08], [0.7, 2.4, 0.14], 0.012, 0.008, G)
  ]));
}
// A lotus of radius rad, its petals curling up round a seed head, top at y = h.
export function lotus(rad, h) {
  var out = [lathe(0, 0, [[0, h], [rad * 0.45, h], [rad * 0.4, h * 0.5], [0, 0]], '#ffe080')];
  [[12, 1, 0.5, '#ff8ab8'], [10, 0.7, 0.85, '#ffc0dc']].forEach(function (row, k) {
    for (var i = 0; i < row[0]; i++) {
      out.push(tinted(new THREE.SphereGeometry(1, 10, 6).scale(rad * 0.26, rad * 0.08, rad * 0.55 * row[1]).translate(0, 0, rad * 0.55 * row[1])
        .rotateX(-row[2]).rotateY((i + k * 0.5) / row[0] * Math.PI * 2).translate(0, h * 0.7, 0), row[3]));
    }
  });
  return out;
}
// Saraswati in white, the veena across her: its bowl at her right hip, its
// neck rising past her left shoulder.
export function saraswati() {
  var c = { body: '#fff0ea', cloth: '#ffffff', gold: '#ffe0a0' }, B = c.body, V = '#ffd8a0';
  return woman(c, true).concat(flat([
    [ball([-0.28, 1.05, 0.24], 0.16, V, [1, 1, 0.8]), ball([0.3, 1.66, 0.2], 0.07, V)],
    limb([-0.28, 1.05, 0.26], [0.42, 1.8, 0.18], 0.03, 0.022, V),
    arm([-0.22, 1.58, 0], [-0.32, 1.3, 0.12], [-0.08, 1.2, 0.32], B, 0.85),
    arm([0.22, 1.58, 0], [0.34, 1.36, 0.14], [0.24, 1.55, 0.26], B, 0.85)
  ]));
}
// Narada, the wandering sage: his hair in a knot, a small beard, a veena
// over his left shoulder, his right hand raised as he sings.
export function narada() {
  var B = '#ffd8a8', C = '#ffb04a', G = '#ffe8a0', V = '#ffe0b0';
  return standing({ body: B, cloth: C, gold: G, long: true, crown: false }).concat(flat([
    ball([0, 1.87, 0.01], 0.12, B), ball([0, 2.02, -0.02], 0.07, '#5a4030'), ball([0, 1.76, 0.09], 0.055, '#f0e8e0', [1.1, 1.4, 0.7]),
    [ball([0.3, 0.92, 0.12], 0.15, V, [1, 1, 0.85]), ball([0.17, 2.3, -0.06], 0.07, V)],
    limb([0.3, 0.95, 0.12], [0.16, 2.4, -0.07], 0.025, 0.02, V),
    arm([0.27, 1.6, 0], [0.4, 1.34, 0.1], [0.26, 1.36, 0.16], B, 0.85),
    arm([-0.27, 1.6, 0], [-0.42, 1.4, 0.14], [-0.38, 1.66, 0.24], B, 0.85)
  ]));
}
// One of the four Kumaras (Sanaka and his brothers): sages who stay
// children, a topknot, hands joined. Small: scale it down where used.
export function kumara() {
  var B = '#ffe2c4', C = '#fff0c0', G = '#fff0c0';
  return standing({ body: B, cloth: C, gold: G, crown: false }).concat(flat([
    ball([0, 1.9, 0.01], 0.15, B), ball([0, 2.08, -0.02], 0.06, '#5a4030'),
    arm([-0.27, 1.6, 0], [-0.34, 1.32, 0.14], [-0.03, 1.48, 0.27], B, 0.85),
    arm([0.27, 1.6, 0], [0.34, 1.32, 0.14], [0.03, 1.48, 0.27], B, 0.85)
  ]));
}
// Shesha, the serpent of a thousand heads: coils on the water, the body
// rising, and a hood of heads fanned in rows over it. The heads' mouths are
// returned on the parts as .mouths ([x, y, z] each), about 6.5 units tall.
export function shesha() {
  var S = '#dce8ff', H = '#f4f8ff', out = [], mouths = [];
  [[1.5, 0.16, 0], [1.1, 0.14, 0.9], [0.8, 0.12, 1.6]].forEach(function (c) {
    out.push(tinted(new THREE.TorusGeometry(c[0], c[1], 10, 48).rotateX(Math.PI / 2).translate(0.4, c[1] + c[2] * 0.15, -0.6), S));
  });
  out.push(tube([[1.2, 0.3, -0.6], [0.8, 1.4, -0.3], [-0.2, 2.6, 0], [0, 3.8, 0.1], [0, 4.4, 0.1]], 0.26, 0.2, S));
  // The hood: a fan of heads in three rows.
  [[7, 0.9, 4.9, 1.2], [11, 1.4, 5.3, 1.3], [15, 1.9, 5.7, 1.4]].forEach(function (row, k) {
    for (var i = 0; i < row[0]; i++) {
      var a = (i / (row[0] - 1) - 0.5) * row[3] * 2, hx = Math.sin(a) * row[1], hy = row[2] + Math.cos(a) * row[1] * 0.35 - row[1] * 0.35, hz = 0.35 - k * 0.15;
      out.push(tube([[0, 4.4, 0.1], [hx * 0.5, (4.4 + hy) / 2 + 0.2, 0.15], [hx, hy - 0.1, hz]], 0.12, 0.07, S));
      out.push(ball([hx, hy, hz + 0.06], 0.12, H, [1, 0.7, 1.4]));
      mouths.push([hx, hy - 0.02, hz + 0.22]);
    }
  });
  // The flare of the hood behind the heads.
  out.push(tinted(new THREE.CircleGeometry(2.1, 32, Math.PI * 0.12, Math.PI * 0.76).scale(1, 0.75, 1).translate(0, 4.4, -0.1), '#a8c0f0'));
  out.mouths = mouths;
  return out;
}

// Kesari, Hanuman's father: a heavier, older vanara chief, a staff at his side.
export function kesari() {
  var c = { body: '#e8964a', cloth: '#b8401a', gold: '#ffd070' }, B = c.body;
  return hanumanBody(c).concat(hanumanArm('hip', c), flat([
    ball([0, 1.74, 0.1], 0.07, B, [1.2, 1.1, 0.8]),                       // beard
    arm([-0.31, 1.62, 0], [-0.46, 1.34, 0.04], [-0.5, 1.2, 0.14], B),
    limb([-0.52, 0.0, 0.15], [-0.48, 2.15, 0.12], 0.024, 0.02, c.gold),
    ball([-0.48, 2.18, 0.12], 0.05, c.gold)
  ]));
}
// Shiva's emblem: the trident, the damaru tied to it, the crescent moon.
export function shivaEmblem() {
  var S = '#e4ecff', D = '#ffc890';
  return flat([
    limb([0, 0, 0], [0, 2.62, 0], 0.035, 0.03, S),
    ball([0, 2.62, 0], 0.07, S, [1.6, 0.7, 1]),
    limb([0, 2.62, 0], [0, 3.55, 0], 0.04, 0.004, S),
    tube([[0, 2.62, 0], [0.22, 2.66, 0], [0.36, 2.82, 0], [0.38, 3.08, 0], [0.33, 3.32, 0]], 0.03, 0.004, S),
    tube([[0, 2.62, 0], [-0.22, 2.66, 0], [-0.36, 2.82, 0], [-0.38, 3.08, 0], [-0.33, 3.32, 0]], 0.03, 0.004, S),
    // The damaru: two drums tip to tip, hung beside the shaft.
    [tinted(new THREE.ConeGeometry(0.14, 0.18, 14, 1, true).translate(0, -0.09, 0).rotateZ(Math.PI).translate(0.2, 2.2, 0.05), D),
     tinted(new THREE.ConeGeometry(0.14, 0.18, 14, 1, true).translate(0, -0.09, 0).translate(0.2, 2.2, 0.05), D)],
    tube([[0.035, 2.42, 0.03], [0.12, 2.35, 0.05], [0.2, 2.2, 0.05]], 0.008, 0.008, D),
    // The crescent moon beside the prongs, its horns turned up and out.
    [tinted(new THREE.TorusGeometry(0.3, 0.07, 8, 40, Math.PI * 1.2).rotateZ(Math.PI * 0.65).translate(-0.8, 3.55, -0.1), S)]
  ]);
}

function triangle(a, b, c) {
  var g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([].concat(a, b, c), 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  return g;
}

// ── Sampling ─────────────────────────────────────────────────────────────
// The surface area of a merged geometry (or a list of parts).
export function surfaceArea(geo) {
  if (Array.isArray(geo)) geo = merge(geo);
  var p = geo.attributes.position, a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3(), total = 0;
  for (var t = 0; t < p.count / 3; t++) {
    a.fromBufferAttribute(p, t * 3); b.fromBufferAttribute(p, t * 3 + 1); d.fromBufferAttribute(p, t * 3 + 2);
    total += b.sub(a).cross(d.sub(a)).length() / 2;
  }
  return total;
}
// n points spread over the surface by area, with the colour at each.
export function samplePoints(geo, n, r) {
  var p = geo.attributes.position, c = geo.attributes.color, tri = p.count / 3, cum = new Float32Array(tri), total = 0;
  var a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3();
  for (var t = 0; t < tri; t++) {
    a.fromBufferAttribute(p, t * 3); b.fromBufferAttribute(p, t * 3 + 1); d.fromBufferAttribute(p, t * 3 + 2);
    total += b.sub(a).cross(d.sub(a)).length() / 2;
    cum[t] = total;
  }
  var pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  for (var i = 0; i < n; i++) {
    var x = r() * total, lo = 0, hi = tri - 1;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (cum[mid] < x) lo = mid + 1; else hi = mid; }
    var u = r(), v = r();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    for (var k = 0; k < 3; k++) {
      var i0 = lo * 3 * 3 + k;
      pos[i * 3 + k] = p.array[i0] * (1 - u - v) + p.array[i0 + 3] * u + p.array[i0 + 6] * v;
      col[i * 3 + k] = c.array[i0];
    }
  }
  return { pos: pos, col: col, area: total };
}

// ── The figure of light ──────────────────────────────────────────────────
var HEAD = 'uniform vec4 uClip; uniform vec3 uTint; uniform float uGlint; uniform float uTime; varying vec3 vW;\n';
var CLIP_TEST = ' if (uClip.w > 0.0 && distance(vW, uClip.xyz) > uClip.w) discard;\n';
// Shine: a soft band of light at local height uGlint (off when far below).
var SHINE = 'vec3 shine(vec3 c, float y) { float g = exp(-pow((y - uGlint) * 5.0, 2.0)); return c * uTint + vec3(1.0, 0.86, 0.55) * g * 1.6; }\n';

export function sharedUniforms() {
  return { uTint: { value: new THREE.Color(1, 1, 1) }, uGlint: { value: -10 }, uClip: { value: new THREE.Vector4(0, 0, 0, 0) } };
}

export function lightFigure(parts, o) {
  var r = o.rng || Math.random, geo = merge(parts);
  var n = o.density ? Math.max(40, Math.round(surfaceArea(geo) * o.density)) : (o.count || 6000), s = samplePoints(geo, n, r);
  var from = new Float32Array(n * 3), seed = new Float32Array(n), ctr = o.center || [0, 0, 0];
  for (var i = 0; i < n; i++) {
    // Scattered: on a loose whirl of wind round the figure (or round o.center).
    var ang = r() * Math.PI * 2, rad = (o.whirl || 3) * (0.5 + r());
    var y = o.center ? ctr[1] + (r() - 0.5) * (o.whirl || 3) : s.pos[i * 3 + 1] * (0.4 + r() * 1.2) + (r() - 0.5);
    from.set([ctr[0] + Math.cos(ang) * rad, y, ctr[2] + Math.sin(ang) * rad], i * 3);
    seed[i] = r();
  }
  var pg = new THREE.BufferGeometry();
  pg.setAttribute('position', new THREE.BufferAttribute(s.pos, 3));
  pg.setAttribute('color', new THREE.BufferAttribute(s.col, 3));
  pg.setAttribute('aFrom', new THREE.BufferAttribute(from, 3));
  pg.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  var sh = o.shared || sharedUniforms();
  var U = { uForm: { value: 1 }, uAlpha: { value: 1 }, uTime: { value: 0 }, uScale: { value: 800 },
            uClip: sh.uClip, uTint: sh.uTint, uGlint: sh.uGlint };
  var bend = o.bend || '', cx = ctr[0].toFixed(3), cz = ctr[2].toFixed(3);
  var points = new THREE.Points(pg, new THREE.ShaderMaterial({
    uniforms: U, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexColors: true,
    vertexShader: '#define SIZE ' + (o.size || 0.04).toFixed(4) + (o.scaleSize ? ' * length(modelMatrix[0].xyz)' : '') + '\n' + HEAD + SHINE +
      'uniform float uForm; uniform float uAlpha; uniform float uScale;\n' +
      'attribute vec3 aFrom; attribute float aSeed; varying vec3 vC; varying float vA;\n' +
      'void main(){\n' +
      ' float p0 = smoothstep(0.0, 1.0, clamp(uForm * 1.7 - aSeed * 0.7, 0.0, 1.0));\n' +
      ' float sw = (1.0 - p0) * (2.6 + aSeed * 2.0) + uTime * 0.5 * (1.0 - p0);\n' +
      ' vec3 fa = aFrom - vec3(' + cx + ', 0.0, ' + cz + ');\n' +
      ' vec3 f = vec3(' + cx + ' + fa.x * cos(sw) - fa.z * sin(sw), aFrom.y + sin(uTime * 0.7 + aSeed * 20.0) * 0.3, ' + cz + ' + fa.x * sin(sw) + fa.z * cos(sw));\n' +
      ' vec3 p = position; ' + bend + '\n' +
      ' vec3 q = mix(f, p, p0) + vec3(sin(uTime * 1.3 + aSeed * 40.0), sin(uTime * 1.1 + aSeed * 70.0), cos(uTime * 1.7 + aSeed * 30.0)) * 0.006;\n' +
      ' vec4 w = modelMatrix * vec4(q, 1.0); vW = w.xyz; vec4 mv = viewMatrix * w; gl_Position = projectionMatrix * mv;\n' +
      ' vC = shine(color, position.y) * (1.25 + 0.35 * sin(uTime * 3.0 + aSeed * 50.0));\n' +
      ' vA = uAlpha * (0.25 + 0.75 * p0) * step(0.001, uForm);\n' +
      ' gl_PointSize = max(SIZE * uScale / -mv.z * (1.0 + (1.0 - p0)), 1.5); }',
    fragmentShader: HEAD + 'varying vec3 vC; varying float vA;\n' +
      'void main(){' + CLIP_TEST + ' vec2 d = gl_PointCoord - 0.5; float a = exp(-dot(d, d) * 18.0) * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(vC, a);\n #include <colorspace_fragment>\n }'
  }));
  points.frustumCulled = false;
  // The rim: the solids themselves, bright only where they turn away.
  var rim = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    uniforms: U, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexColors: true,
    vertexShader: HEAD + SHINE + 'varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
      'void main(){ vec3 p = position; ' + bend + '\n vec4 w = modelMatrix * vec4(p, 1.0); vW = w.xyz; vec4 mv = viewMatrix * w; gl_Position = projectionMatrix * mv;\n' +
      ' vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vC = shine(color, position.y); }',
    fragmentShader: HEAD + 'uniform float uForm; uniform float uAlpha; varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
      'void main(){' + CLIP_TEST + ' float fr = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.2);\n' +
      ' float a = (0.07 + fr * 0.75) * uAlpha * smoothstep(0.55, 1.0, uForm); if (a < 0.004) discard;\n' +
      ' gl_FragColor = vec4(vC * 1.2, a);\n #include <colorspace_fragment>\n }'
  }));
  rim.frustumCulled = false;
  var group = new THREE.Group();
  group.add(rim, points);
  // A warm glow behind the figure, so it lights the air it stands in.
  var halo = null;
  if (o.halo) {
    halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: o.halo, color: o.haloColor || '#ffb050', transparent: true,
                                                       depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
    halo.position.set(0, 1.4, -0.3);
    halo.scale.setScalar(4.2);
    group.add(halo);
  }
  return {
    group: group, uniforms: U, halo: halo, count: n,
    set: function (form, alpha) {
      U.uForm.value = form;
      U.uAlpha.value = alpha == null ? 1 : alpha;
      group.visible = form > 0.001 && U.uAlpha.value > 0.001;
      if (halo) halo.material.opacity = 0.35 * smoothstep(0.4, 1, form) * U.uAlpha.value;
    },
    update: function (time, camera, heightPx) {
      U.uTime.value = time;
      U.uScale.value = heightPx / (2 * Math.tan(camera.fov * Math.PI / 360));
    }
  };
}

function smoothstep(a, b, v) { var t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); }
