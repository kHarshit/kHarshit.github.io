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
export function hanumanBody(c, legs) {
  c = c || HANUMAN;
  var B = c.body;
  return standing({ body: B, cloth: c.cloth, gold: c.gold, wide: 1.2, legs: legs }).concat(flat([
    ball([0, 1.86, 0.01], 0.13, B),
    ball([0, 1.81, 0.11], 0.075, B, [1.25, 0.8, 1]),                      // muzzle
    ball([0.135, 1.88, -0.01], 0.045, B, [0.6, 1, 1]), ball([-0.135, 1.88, -0.01], 0.045, B, [0.6, 1, 1]),
    tube(HANUMAN_TAIL, 0.05, 0.022, B)
  ]));
}
// Hanuman kneeling on his right knee, both hands held out together to
// offer something (it rests at KNEEL_HANDS).
export var KNEEL_HANDS = [0, 1.2, 0.47];
export function hanumanKneel(c) {
  c = c || HANUMAN;
  var B = c.body, DY = -0.42;
  var upper = hanumanBody(c, false);
  upper.forEach(function (g) { g.translate(0, DY, 0); });
  return upper.concat(flat([
    // Left leg: the knee up, the foot flat in front.
    limb([0.13, 0.58, 0], [0.15, 0.6, 0.42], 0.12, 0.075, B), limb([0.15, 0.6, 0.42], [0.17, 0.09, 0.44], 0.075, 0.05, B),
    [ball([0.18, 0.04, 0.52], 0.07, B, [0.8, 0.5, 1.5])],
    // Right leg: the knee on the ground, the shin back along it.
    limb([-0.13, 0.58, 0], [-0.17, 0.09, 0.16], 0.12, 0.075, B), limb([-0.17, 0.09, 0.16], [-0.19, 0.08, -0.3], 0.075, 0.05, B),
    [ball([-0.19, 0.06, -0.38], 0.06, B, [0.8, 0.5, 1.4])],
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
  // Left arm (+x) akimbo, hand on the hip.
  return arm([0.31, 1.62, 0], [0.52, 1.32, -0.06], [0.25, 1.09, 0.05], B);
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
export function ram(c) {
  c = c || { body: '#6ea4ff', cloth: '#ffd36a', gold: '#ffe8a0' };
  var B = c.body, G = c.gold;
  return standing({ body: B, cloth: c.cloth, gold: G, long: true }).concat(flat([
    ball([0, 1.87, 0.01], 0.12, B, [0.92, 1.08, 0.95]),
    lathe(0, 0, [[0.12, 1.93], [0.14, 2.05], [0.1, 2.25], [0.05, 2.38], [0, 2.44]], G),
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
// Lakshman: Ram's form in gold, a quiver on his back, the bow in his hand.
export function lakshman() {
  return ram({ body: '#ffcf7a', cloth: '#ff8a3a', gold: '#fff0b0' })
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
