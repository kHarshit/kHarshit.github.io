/*
 * Figures of light for the immersive scenes (first used by "Hanuman
 * Chalisa"). A figure is posed from simple solids, then drawn not as a
 * body but as light: thousands of glowing points sampled over its surface
 * and a soft rim where its outline turns away from the eye. Modelled
 * bodies looked artificial in these scenes; light keeps the pose readable
 * while staying in the scenes' own language of lamps and particles.
 *
 * lightFigure(parts, o) -> { group, uniforms, set(form, alpha), update(f, camera, px) }
 *   parts   geometries from the builders below, in one frame: feet at y = 0,
 *           facing +z (the figure's left hand is +x), about 2.3 units tall
 *   form    0 = scattered on a whirl of wind around it, 1 = gathered
 *   clip    optional { center: Vector3, radius } in world space, e.g. a
 *           vision inside a mirror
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
// head and crown. o.wide broadens the chest; o.robe is the cloth's colour.
function standing(o) {
  var B = o.body, C = o.cloth, G = o.gold, w = o.wide || 1;
  return flat([
    limb([0.13, 1.0, 0], [0.15, 0.55, 0.04], 0.1 * w, 0.075, B), limb([0.15, 0.55, 0.04], [0.17, 0.09, 0], 0.075, 0.05, B),
    limb([-0.13, 1.0, 0], [-0.17, 0.55, 0.02], 0.1 * w, 0.075, B), limb([-0.17, 0.55, 0.02], [-0.19, 0.09, -0.02], 0.075, 0.05, B),
    ball([0.18, 0.04, 0.06], 0.07, B, [0.8, 0.5, 1.5]), ball([-0.2, 0.04, 0.04], 0.07, B, [0.8, 0.5, 1.5]),
    // Waist cloth: a flared skirt to the knees (or the ankles), and a sash.
    lathe(0, 0, o.long ? [[0.17, 1.1], [0.2, 0.95], [0.25, 0.5], [0.27, 0.15], [0.25, 0.12]]
                       : [[0.18, 1.1], [0.21, 0.95], [0.27, 0.62], [0.25, 0.58]], C, [1.15, 0.85]),
    lathe(0, 0, [[0.2, 1.12], [0.21, 1.06], [0.2, 1.0]], G, [1.2 * w, 0.9]),
    // Torso: broad at the chest, narrow at the waist.
    lathe(0, 0.01, [[0.16, 1.08], [0.19, 1.25], [0.24 * w, 1.45], [0.25 * w, 1.58], [0.18, 1.68], [0.07, 1.72]], B, [1.25, 0.7]),
    limb([0, 1.68, 0], [0, 1.8, 0.01], 0.06, 0.055, B),
    // A necklace and the crown (mukut) with its finial.
    lathe(0, 0.02, [[0.15, 1.6], [0.13, 1.63]], G, [1.2, 0.8]),
    lathe(0, 0, [[0.12, 1.93], [0.13, 2.0], [0.1, 2.12], [0.05, 2.22], [0.015, 2.3], [0, 2.3]], G),
    ball([0, 2.32, 0], 0.025, G)
  ]);
}

// Hanuman: broad-chested, a monkey's muzzle and round ears, the mace on
// his right shoulder, his left hand on his hip, the tail curling up behind
// him over his head.
export function hanuman() {
  var B = '#ffb84a', C = '#ff6a1a', G = '#ffe27a';
  return standing({ body: B, cloth: C, gold: G, wide: 1.2 }).concat(flat([
    ball([0, 1.86, 0.01], 0.13, B),
    ball([0, 1.81, 0.11], 0.075, B, [1.25, 0.8, 1]),                      // muzzle
    ball([0.135, 1.88, -0.01], 0.045, B, [0.6, 1, 1]), ball([-0.135, 1.88, -0.01], 0.045, B, [0.6, 1, 1]),
    // Right arm (-x) bent up to hold the mace on the shoulder.
    ball([-0.31, 1.62, 0], 0.11, B), limb([-0.31, 1.62, 0], [-0.47, 1.38, 0.1], 0.085, 0.065, B),
    limb([-0.47, 1.38, 0.1], [-0.36, 1.6, 0.18], 0.065, 0.05, B), ball([-0.35, 1.63, 0.19], 0.055, B),
    limb([-0.35, 1.45, 0.24], [-0.3, 2.02, -0.2], 0.025, 0.025, G),          // mace shaft
    lathe(-0.29, -0.27, [[0, 1.98], [0.1, 2.02], [0.17, 2.14], [0.16, 2.24], [0.09, 2.32], [0.03, 2.36], [0, 2.4]], G),
    // Left arm (+x) akimbo, hand on the hip.
    ball([0.31, 1.62, 0], 0.11, B), limb([0.31, 1.62, 0], [0.52, 1.32, -0.06], 0.085, 0.065, B),
    limb([0.52, 1.32, -0.06], [0.27, 1.1, 0.04], 0.065, 0.05, B), ball([0.25, 1.09, 0.05], 0.05, B),
    tube([[0, 1.0, -0.14], [0.06, 0.72, -0.42], [0.3, 0.82, -0.62], [0.5, 1.4, -0.52], [0.52, 2.0, -0.32],
          [0.38, 2.42, -0.14], [0.17, 2.42, -0.06], [0.14, 2.24, 0.0], [0.24, 2.18, 0.02]], 0.05, 0.022, B)
  ]));
}

// Ram: slender, a tall crown, the bow upright in his left hand, the right
// hand raised in blessing, his cloth falling to the ankles.
export function ram() {
  var B = '#6ea4ff', C = '#ffd36a', G = '#ffe8a0';
  return standing({ body: B, cloth: C, gold: G, long: true }).concat(flat([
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

// ── Sampling ─────────────────────────────────────────────────────────────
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
  return { pos: pos, col: col };
}

// ── The figure of light ──────────────────────────────────────────────────
var CLIP_HEAD = 'uniform vec4 uClip; varying vec3 vW;\n';
var CLIP_TEST = ' if (uClip.w > 0.0 && distance(vW, uClip.xyz) > uClip.w) discard;\n';

export function lightFigure(parts, o) {
  var r = o.rng || Math.random, n = o.count || 6000, geo = merge(parts), s = samplePoints(geo, n, r);
  var from = new Float32Array(n * 3), seed = new Float32Array(n);
  for (var i = 0; i < n; i++) {
    // Scattered: on a loose whirl of wind round the figure.
    var ang = r() * Math.PI * 2, rad = (o.whirl || 3) * (0.5 + r()), y = s.pos[i * 3 + 1] * (0.4 + r() * 1.2) + (r() - 0.5);
    from.set([Math.cos(ang) * rad, y, Math.sin(ang) * rad], i * 3);
    seed[i] = r();
  }
  var pg = new THREE.BufferGeometry();
  pg.setAttribute('position', new THREE.BufferAttribute(s.pos, 3));
  pg.setAttribute('color', new THREE.BufferAttribute(s.col, 3));
  pg.setAttribute('aFrom', new THREE.BufferAttribute(from, 3));
  pg.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  var U = { uForm: { value: 1 }, uAlpha: { value: 1 }, uTime: { value: 0 }, uScale: { value: 800 },
            uClip: { value: new THREE.Vector4(0, 0, 0, 0) } };
  var points = new THREE.Points(pg, new THREE.ShaderMaterial({
    uniforms: U, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexColors: true,
    vertexShader: '#define SIZE ' + (o.size || 0.04).toFixed(4) + '\n' + CLIP_HEAD +
      'uniform float uForm; uniform float uAlpha; uniform float uTime; uniform float uScale;\n' +
      'attribute vec3 aFrom; attribute float aSeed; varying vec3 vC; varying float vA;\n' +
      'void main(){\n' +
      ' float p = smoothstep(0.0, 1.0, clamp(uForm * 1.7 - aSeed * 0.7, 0.0, 1.0));\n' +
      ' float sw = (1.0 - p) * (2.6 + aSeed * 2.0) + uTime * 0.5 * (1.0 - p);\n' +
      ' vec3 f = vec3(aFrom.x * cos(sw) - aFrom.z * sin(sw), aFrom.y + sin(uTime * 0.7 + aSeed * 20.0) * 0.3, aFrom.x * sin(sw) + aFrom.z * cos(sw));\n' +
      ' vec3 q = mix(f, position, p) + vec3(sin(uTime * 1.3 + aSeed * 40.0), sin(uTime * 1.1 + aSeed * 70.0), cos(uTime * 1.7 + aSeed * 30.0)) * 0.006;\n' +
      ' vec4 w = modelMatrix * vec4(q, 1.0); vW = w.xyz; vec4 mv = viewMatrix * w; gl_Position = projectionMatrix * mv;\n' +
      ' vC = color * (1.25 + 0.35 * sin(uTime * 3.0 + aSeed * 50.0));\n' +
      ' vA = uAlpha * (0.25 + 0.75 * p) * step(0.001, uForm);\n' +
      ' gl_PointSize = max(SIZE * uScale / -mv.z * (1.0 + (1.0 - p)), 1.5); }',
    fragmentShader: CLIP_HEAD + 'varying vec3 vC; varying float vA;\n' +
      'void main(){' + CLIP_TEST + ' vec2 d = gl_PointCoord - 0.5; float a = exp(-dot(d, d) * 18.0) * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(vC, a);\n #include <colorspace_fragment>\n }'
  }));
  points.frustumCulled = false;
  // The rim: the solids themselves, bright only where they turn away.
  var rim = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    uniforms: U, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexColors: true,
    vertexShader: CLIP_HEAD + 'varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
      'void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vec4 mv = viewMatrix * w; gl_Position = projectionMatrix * mv;\n' +
      ' vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vC = color; }',
    fragmentShader: CLIP_HEAD + 'uniform float uForm; uniform float uAlpha; varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
      'void main(){' + CLIP_TEST + ' float fr = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.2);\n' +
      ' float a = (0.07 + fr * 0.75) * uAlpha * smoothstep(0.55, 1.0, uForm); if (a < 0.004) discard;\n' +
      ' gl_FragColor = vec4(vC * 1.2, a);\n #include <colorspace_fragment>\n }'
  }));
  var group = new THREE.Group();
  group.add(rim, points);
  // A warm glow behind the figure, so it lights the air it stands in.
  if (o.halo) {
    var halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: o.halo, color: o.haloColor || '#ffb050', transparent: true,
                                                          depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0 }));
    halo.position.set(0, 1.4, -0.3);
    halo.scale.setScalar(4.2);
    group.add(halo);
  }
  return {
    group: group, uniforms: U,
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
