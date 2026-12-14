/*
 * "Hanuman Chalisa", chaupais 9 and 10 (panels 10 and 11): to Lanka and back.
 *
 * 9  सूक्ष्म रूप धरि सियहिं दिखावा: from the window in his heart we fly out
 *    over the golden path to the Ashoka grove on Lanka's shore. Sita sits
 *    under the tree; Hanuman comes down onto a branch before her, no taller
 *    than her forearm, and lets Ram's ring fall into her lap.
 *    बिकट रूप धरि लंक जरावा: he grows until he towers over the city, his
 *    tail on fire, and flings the fire across Lanka.
 * 10 भीम रूप धरि असुर सँहारे: asuras rush him out of the burning city; each
 *    swing of his mace bursts one into embers.
 *    रामचंद्र के काज सँवारे: we draw back over the sea to the cliff, where he
 *    kneels before Ram with Sita's jewel, Lanka burning on the horizon.
 *
 * chalisa.js keeps Lanka itself and its fire (the `fire` track, the glows
 * passed in as B.fireSpots); this adds the grove, the figures, the streaks
 * of fire and the fight.
 */
import { THREE, tinted, merge, broadleafGeometry } from '../kit.js';
import { additive, facing, stage, starTex, ringTex } from './chalisa-kit.js';
import { hanumanBody, hanumanArm, hanumanKneel, KNEEL_HANDS, HANUMAN_TAIL, sitaSeated, SITA_LAP, asura, ASURA_EYES,
         ram, tube, samplePoints, sharedUniforms } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);
var GROUND = 2.0;                 // the grove's ground, at the water's edge
var SITA_SC = 0.8, TINY_SC = 0.16, GIANT_SC = 40, FIG_SC = 1.8;
var ASURAS = 5;

// ── Where things stand ──────────────────────────────────────────────────
// dir runs from Lanka back towards the cliff; rt is to the right for someone
// out at sea looking at Lanka. g(): metres from the grove's centre (along
// dir, along rt, up from its ground); h(): from Hanuman's place on the cliff
// (in front of him, to his left, up).
function sites(C) {
  var dir = new THREE.Vector3(C.HANU.x - C.LANKA.x, 0, C.HANU.z - C.LANKA.z).normalize();
  var rt = new THREE.Vector3(dir.z, 0, -dir.x);
  var f = new THREE.Vector3(Math.sin(C.FACE), 0, Math.cos(C.FACE)), L = new THREE.Vector3(Math.cos(C.FACE), 0, -Math.sin(C.FACE));
  var G = C.LANKA.clone().addScaledVector(dir, 262);
  G.y = GROUND;
  function g(a, b, c) { return G.clone().addScaledVector(dir, a).addScaledVector(rt, b).addScaledVector(UP, c); }
  function h(a, b, c) {
    var p = C.HANU.clone().addScaledVector(f, a).addScaledVector(L, b);
    p.y = C.height(p.x, p.z) + c;
    return p;
  }
  var giant = g(30, 34, 0);
  giant.y = -1;
  return { dir: dir, rt: rt, f: f, L: L, g: g, h: h, GROVE: G, giant: giant,
           SITA: g(-1.0, -0.45, 0), TREE: g(-2.6, 0.9, 0), TINY: g(-0.65, 0.46, 0.99),
           RAMP: h(0, 0.9, 0), KNEEL: h(0.6, -0.6, 0) };
}

// ── Shots ───────────────────────────────────────────────────────────────
// C: { HANU, FACE, LANKA, height, aim(pos, subject, nx, ny, tall) }
export function shots(C) {
  var P = sites(C);
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    [pos, tallPos].forEach(function (p) { p.y = Math.max(p.y, C.height(p.x, p.z) + 0.7); });
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  function at(p, a, b, y) { var q = p.clone().addScaledVector(P.dir, a).addScaledVector(P.rt, b); q.y = y; return q; }
  var mid = P.SITA.clone().addScaledVector(UP, 0.95).lerp(P.TINY.clone().addScaledVector(UP, 0.25), 0.5);
  var chest = P.giant.clone().addScaledVector(UP, 1.3 * GIANT_SC), waist = P.giant.clone().addScaledVector(UP, 1.0 * GIANT_SC);
  var pair = P.RAMP.clone().lerp(P.KNEEL, 0.5).addScaledVector(UP, 2.2);
  return {
    grove10: shot(P.g(3.2, -0.55, 1.1), mid, 0.4, 0.02, P.g(4.4, 0.15, 1.35), mid, 0.32),
    blaze10: shot(at(P.giant, 215, -85, 26), chest, 0.44, -0.08, at(P.giant, 330, -35, 30), chest, 0.34),
    fight11: shot(at(P.giant, 200, -15, 14), waist, -0.5, -0.05, at(P.giant, 290, -35, 16), waist, 0.34),
    offer11: shot(P.h(8.8, 0.3, 2.4), pair, -0.6, -0.05, P.h(8.6, 0.2, 2.4), pair, 0.33)
  };
}

// ── Tracks ──────────────────────────────────────────────────────────────
// The strikes of the mace, one asura each.
function strikes(S) { var t = []; for (var k = 0; k < ASURAS; k++) t.push(S(11) + 0.18 + k * 0.1); return t; }
export function tracks(S, E, END) {
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  var a = S(10), b = S(11), o = {};
  // From the portrait's last shot out to Lanka, round it, and home; the
  // last hands over to chalisa-praise.js's first.
  var seq = [['grove10', a - 0.05, a + 0.5], ['blaze10', a + 0.85, a + 1.25], ['fight11', b - 0.15, b + 0.3],
             ['offer11', b + 0.7, b + 1.05], ['', S(12) - 0.1, S(12) + 0.3]];
  for (var i = 0; i < seq.length - 1; i++) o['shot_' + seq[i][0]] = bump(seq[i][1], seq[i][2], seq[i + 1][1], seq[i + 1][2]);
  o.sita = bump(a + 0.05, a + 0.4, b + 0.6, b + 0.9);
  o.arrive = up(a + 0.26, a + 0.44);             // a streak of light down into the tree
  o.tiny = up(a + 0.38, a + 0.6);                // and Hanuman, tiny, on the branch
  o.ring = up(a + 0.6, a + 0.82);                // Ram's ring falls into her lap
  o.grow = up(a + 0.88, a + 1.3);                // the terrible form
  o.tailFire = bump(a + 0.98, a + 1.15, b + 0.72, b + 0.95);
  o.big = bump(a + 0.3, a + 0.4, b + 0.72, b + 0.95);
  o.faceFoes = up(b - 0.12, b + 0.2);            // to face the asuras
  var t = strikes(S), sw = [[0, 0]];
  t.forEach(function (tk, k) {
    o['run' + k] = up(tk - 0.32, tk);
    o['burst' + k] = up(tk, tk + 0.12);
    sw.push([tk - 0.07, 0], [tk - 0.01, 1], [tk + 0.05, 0]);
  });
  sw.push([END, 0]);
  o.swing = sw;
  o.offer = bump(b + 0.82, b + 1.12, S(12) + 0.3, S(12) + 0.7);
  o.jewel = up(b + 1.0, b + 1.3);
  return o;
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, r, small, density, flameTex, HANU, FACE, LANKA, height, lanka
//      (Lanka's mesh), fireSpots: [{ pos, th }], SHOTS }
export function build(B) {
  var world = B.world, r = B.r, small = B.small, SHOTS = B.SHOTS;
  var P = sites(B), dir = P.dir, rt = P.rt;
  var cast = stage(world, r), fig = cast.fig, comet = cast.comet, dotTex = cast.dotTex, glintTex = starTex();
  var groundRay = new THREE.Raycaster(), down = new THREE.Vector3(0, -1, 0);
  // The height of Lanka's ground at (x, z), or the sea's.
  function ground(x, z) {
    groundRay.set(new THREE.Vector3(x, 600, z), down);
    var hit = groundRay.intersectObject(B.lanka, false)[0];
    return hit ? Math.max(hit.point.y, 0) : 0;
  }
  function inFrame(p, frame) {   // a point given in a frame's local axes (x = rt, z = dir)
    return frame.clone().addScaledVector(rt, p[0]).addScaledVector(UP, p[1]).addScaledVector(dir, p[2]);
  }

  // ── The grove: ground, a stone, the Ashoka tree, a few bushes ──────────
  var land = new THREE.MeshLambertMaterial({ vertexColors: true });
  var groveG = new THREE.Group();
  // A low mound that slopes into the water, so from out at sea it reads as
  // part of the shore rather than a slab.
  var mound = [[46, -9], [36, -3.2], [28, 0.2], [21, 1.55], [14, 1.98], [0, 2.0]].map(function (m) { return new THREE.Vector2(m[0], m[1] - GROUND); });
  groveG.add(new THREE.Mesh(tinted(new THREE.LatheGeometry(mound, 40), '#46523a'), land));
  groveG.position.copy(P.GROVE);
  world.add(groveG);
  var stone = new THREE.Mesh(tinted(new THREE.DodecahedronGeometry(0.3).scale(1.3, 0.55, 1.1), '#4a4440'), land);
  stone.position.copy(P.SITA).y += 0.2;
  world.add(stone);
  var tree = new THREE.Group(), bark = '#3a2a20', leaf = '#1c3320';
  tree.position.copy(P.TREE);
  tree.rotation.y = Math.atan2(dir.x, dir.z);           // local x = rt, z = dir
  var treeParts = [
    tube([[0, 0, 0], [0.05, 1.0, 0.05], [-0.05, 2.0, 0], [0.05, 2.9, -0.1]], 0.24, 0.1, bark),
    tube([[0, 1.25, 0.1], [-0.1, 1.15, 0.8], [-0.3, 1.02, 1.5], [-0.5, 0.92, 2.15]], 0.08, 0.03, bark),   // his branch
    tube([[0, 1.9, 0], [0.8, 2.6, 0.2], [1.5, 3.0, 0.3]], 0.1, 0.04, bark),
    tube([[0, 2.1, 0], [-0.9, 2.7, 0.1], [-1.6, 3.0, -0.2]], 0.1, 0.04, bark),
    tube([[0, 2.6, 0], [0.2, 3.3, -0.6], [0.3, 3.7, -1.1]], 0.08, 0.03, bark)
  ];
  var CLUMPS = [[1.5, 3.2, 0.3, 1.1], [-1.5, 3.2, -0.1, 1.1], [0.2, 3.9, -0.8, 1.2], [0, 3.6, 0.5, 1.0],
                [0.9, 3.8, -0.6, 0.9], [-0.8, 3.9, -0.6, 0.9], [-0.5, 3.1, 1.1, 0.7], [1.1, 2.8, 1.0, 0.6]];
  var leaves = CLUMPS.map(function (c) { return tinted(new THREE.IcosahedronGeometry(c[3], 1).scale(1, 0.8, 1).translate(c[0], c[1], c[2]), leaf); });
  tree.add(new THREE.Mesh(merge(treeParts.concat(leaves)), land));
  // Its blossoms: orange-red, glowing a little in the dark.
  var NB = small ? 400 : 800, bl = samplePoints(merge(leaves), NB, r), bCol = new Float32Array(NB * 3), blossomCols = ['#ff5a1a', '#ff3a10', '#ffa030'];
  for (var i = 0; i < NB; i++) {
    var bc = new THREE.Color(blossomCols[i % 3]);
    bCol.set([bc.r, bc.g, bc.b], i * 3);
    bl.pos[i * 3 + 1] -= 0.05;
  }
  var bGeo = new THREE.BufferGeometry();
  bGeo.setAttribute('position', new THREE.BufferAttribute(bl.pos, 3));
  bGeo.setAttribute('color', new THREE.BufferAttribute(bCol, 3));
  var blossoms = new THREE.Points(bGeo, new THREE.PointsMaterial(additive({ size: 0.11, map: dotTex, vertexColors: true, opacity: 0.9 })));
  tree.add(blossoms);
  world.add(tree);
  var shrubMat = new THREE.MeshLambertMaterial({ vertexColors: true, color: '#2a3a26' });
  [[-6, -5], [-8, 4], [-4, 7.5], [-9.5, -1], [-3, -8]].forEach(function (p, k) {
    var s = new THREE.Mesh(broadleafGeometry(r), shrubMat);
    s.position.copy(P.g(p[0], p[1], 0));
    s.scale.setScalar(0.45 + (k % 2) * 0.15);
    world.add(s);
  });
  var groveLight = new THREE.PointLight('#ffb27a', 0, 16, 1.5);
  groveLight.position.copy(P.g(0.4, 0, 2.2));
  world.add(groveLight);

  // ── Sita ───────────────────────────────────────────────────────────────
  var sitaShared = sharedUniforms();
  var sita = fig(sitaSeated(), { density: B.density, size: 0.0135, whirl: 1.2, shared: sitaShared });
  sita.group.position.copy(P.SITA);
  sita.group.scale.setScalar(SITA_SC);
  facing(sita.group, P.g(5, 1.2, 0));
  sita.group.updateMatrixWorld(true);
  var LAP = sita.group.localToWorld(new THREE.Vector3().fromArray(SITA_LAP));
  var dim = new THREE.Color(0.72, 0.66, 0.85), glad = new THREE.Color(1.25, 1.1, 1.0);

  // ── Hanuman: tiny, then terrible ───────────────────────────────────────
  // One group grows from the branch to the shallows; inside it the body,
  // folded hands (tiny), and the mace and hip arms (huge), the mace arm on a
  // pivot at the shoulder so it can swing.
  var bigShared = sharedUniforms(), big = new THREE.Group();
  world.add(big);
  var bo = { density: B.density, size: 0.0167, scaleSize: true, whirl: 0.9, shared: bigShared };
  var body = fig(hanumanBody(), Object.assign({ halo: B.flameTex, haloColor: '#ff9a40' }, bo), big);
  var fold = fig(hanumanArm('fold'), bo, big);
  var hip = fig(hanumanArm('hip'), Object.assign({}, bo, { whirl: 0.4, center: [0.45, 1.35, 0] }), big);
  var pivot = new THREE.Group();
  pivot.position.set(-0.31, 1.62, 0);
  big.add(pivot);
  var mace = fig(hanumanArm('mace'), Object.assign({}, bo, { whirl: 0.4, center: [-0.35, 1.8, 0] }), pivot);
  mace.group.position.set(0.31, -1.62, 0);
  var arrive = comet('#ffe0a0', 40, 9);
  var arriveFrom = P.TINY.clone().addScaledVector(UP, 7).addScaledVector(dir, 3).addScaledVector(rt, 2);
  var arriveCtl = arriveFrom.clone().lerp(P.TINY, 0.5).addScaledVector(rt, 1.5), arriveTo = P.TINY.clone().addScaledVector(UP, 0.25);
  var TINY_HANDS = new THREE.Vector3(0, 1.5, 0.3);
  // Ram's ring, falling from his hands into her lap.
  var ring = new THREE.Group();
  ring.add(new THREE.Mesh(new THREE.TorusGeometry(0.028, 0.008, 8, 20), new THREE.MeshBasicMaterial({ color: '#ffd870' })));
  var ringGlint = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: glintTex, color: '#fff0c0', opacity: 0 })));
  ringGlint.scale.setScalar(0.3);
  ring.add(ringGlint);
  ring.visible = false;
  world.add(ring);
  var lapGlow = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: dotTex, color: '#ffd8a0', opacity: 0 })));
  lapGlow.position.copy(LAP);
  lapGlow.scale.setScalar(0.9);
  lapGlow.renderOrder = 12;
  world.add(lapGlow);
  // His tail on fire: flames rising off its upper half, in his own frame.
  var tailCurve = new THREE.CatmullRomCurve3(HANUMAN_TAIL.map(function (p) { return new THREE.Vector3().fromArray(p); }));
  var NF = small ? 220 : 420, fPos = new Float32Array(NF * 3), fSeed = new Float32Array(NF), q = new THREE.Vector3();
  for (i = 0; i < NF; i++) {
    var ft = 0.4 + 0.6 * Math.sqrt(r());
    tailCurve.getPointAt(ft, q);
    fPos.set([q.x + (r() - 0.5) * 0.05, q.y, q.z + (r() - 0.5) * 0.05], i * 3);
    fSeed[i] = r();
  }
  var fGeo = new THREE.BufferGeometry();
  fGeo.setAttribute('position', new THREE.BufferAttribute(fPos, 3));
  fGeo.setAttribute('aSeed', new THREE.BufferAttribute(fSeed, 1));
  var flameU = { uTime: { value: 0 }, uAmt: { value: 0 }, uScale: { value: 800 } };
  var flames = new THREE.Points(fGeo, new THREE.ShaderMaterial(additive({
    uniforms: flameU,
    vertexShader: 'uniform float uTime; uniform float uAmt; uniform float uScale; attribute float aSeed; varying float vA; varying float vH;\n' +
      'void main(){ float k = fract(uTime * (0.9 + aSeed * 0.6) + aSeed * 7.0); vH = k;\n' +
      ' vec3 p = position + vec3(sin(uTime * 3.0 + aSeed * 40.0) * 0.03 * k, k * 0.32, cos(uTime * 2.6 + aSeed * 30.0) * 0.03 * k);\n' +
      ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' vA = uAmt * (1.0 - k) * (0.6 + 0.4 * sin(uTime * 9.0 + aSeed * 60.0));\n' +
      ' gl_PointSize = max(0.07 * length(modelMatrix[0].xyz) * (1.0 - 0.5 * k) * uScale / -mv.z, 1.5); }',
    fragmentShader: 'varying float vA; varying float vH; void main(){ vec2 d = gl_PointCoord - 0.5; float a = exp(-dot(d, d) * 14.0) * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(mix(vec3(1.0, 0.85, 0.4), vec3(1.0, 0.3, 0.06), vH) * 1.4, a);\n #include <colorspace_fragment>\n }'
  })));
  flames.frustumCulled = false;
  flames.renderOrder = 12;
  big.add(flames);
  var tailGlow = [0.55, 0.75, 1].map(function (t) {
    var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: B.flameTex, color: '#ff7a20', opacity: 0 })));
    tailCurve.getPointAt(t, s.position);
    s.position.y += 0.08;
    s.scale.setScalar(t === 1 ? 0.55 : 0.4);
    s.renderOrder = 12;
    big.add(s);
    return s;
  });
  var TAIL_TIP = tailCurve.getPointAt(1, new THREE.Vector3());
  // Fire flung from his tail to the city: a streak to each of the first
  // glows to catch (chalisa.js lights them in order of th).
  var spots = B.fireSpots.slice().sort(function (x, y) { return x.th - y.th; }).slice(0, 8);
  var streaks = spots.map(function () { return comet('#ffb050', 36, 10); });
  var tip = new THREE.Vector3(), ctl = new THREE.Vector3();
  // Flames on the roofs: each roof catches when the glow nearest it does,
  // so the fire spreads where the streaks land, and dies back as it falls.
  var NR = small ? 70 : 140, PER = 7, rPos = [], rSeed = [], rTh = [];
  for (i = 0; i < NR; i++) {
    var ra = r() * Math.PI * 2, rr = 30 + Math.pow(r(), 0.8) * 200;
    var rx = B.LANKA.x + Math.cos(ra) * rr, rz = B.LANKA.z + Math.sin(ra) * rr, ry = ground(rx, rz);
    var near = B.fireSpots.reduce(function (m, sp) {
      var d = Math.hypot(sp.pos.x - rx, sp.pos.z - rz);
      return d < m.d ? { d: d, th: sp.th } : m;
    }, { d: Infinity, th: 0.5 });
    for (var j = 0; j < PER; j++) {
      rPos.push(rx + (r() - 0.5) * 9, ry - 1, rz + (r() - 0.5) * 9);
      rSeed.push(r());
      rTh.push(near.th + r() * 0.06);
    }
  }
  var rGeo = new THREE.BufferGeometry();
  rGeo.setAttribute('position', new THREE.Float32BufferAttribute(rPos, 3));
  rGeo.setAttribute('aSeed', new THREE.Float32BufferAttribute(rSeed, 1));
  rGeo.setAttribute('aTh', new THREE.Float32BufferAttribute(rTh, 1));
  var roofU = { uTime: { value: 0 }, uFire: { value: 0 }, uScale: { value: 800 } };
  var roofFire = new THREE.Points(rGeo, new THREE.ShaderMaterial(additive({
    uniforms: roofU,
    vertexShader: 'uniform float uTime; uniform float uFire; uniform float uScale; attribute float aSeed; attribute float aTh; varying float vA; varying float vH;\n' +
      'void main(){ float k = fract(uTime * (0.45 + aSeed * 0.5) + aSeed * 7.0); vH = k;\n' +
      ' vec3 p = position + vec3(sin(uTime * 2.0 + aSeed * 40.0) * 2.5 * k, k * (12.0 + aSeed * 16.0), cos(uTime * 1.7 + aSeed * 30.0) * 2.5 * k);\n' +
      ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' vA = smoothstep(aTh, aTh + 0.12, uFire) * (1.0 - k) * (0.55 + 0.45 * sin(uTime * 9.0 + aSeed * 60.0)) * 0.6;\n' +
      ' gl_PointSize = max((8.0 + aSeed * 7.0) * (1.0 - 0.5 * k) * uScale / -mv.z, 1.0); }',
    fragmentShader: 'varying float vA; varying float vH; void main(){ vec2 d = gl_PointCoord - 0.5; float a = exp(-dot(d, d) * 12.0) * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(mix(vec3(1.0, 0.82, 0.35), vec3(1.0, 0.25, 0.05), vH) * 1.3, a);\n #include <colorspace_fragment>\n }'
  })));
  roofFire.frustumCulled = false;
  world.add(roofFire);
  var yawTiny = Math.atan2(P.SITA.x - P.TINY.x, P.SITA.z - P.TINY.z) + 0.6;
  var yawBlaze = Math.atan2(SHOTS.blaze10.pos.x - P.giant.x, SHOTS.blaze10.pos.z - P.giant.z) - 0.35;

  // ── The asuras ─────────────────────────────────────────────────────────
  // Hulking shapes of darkness with red eyes and a red rim, running at him
  // from the city; each bursts into embers as the mace lands.
  var aGeo = merge(asura()), aSurf = samplePoints(aGeo, small ? 300 : 600, r).pos;
  // He turns to the camera and his right, where they come along the shore,
  // so the mace swings towards them.
  var yawFight = Math.atan2(dir.x - rt.x * 0.8, dir.z - rt.z * 0.8);
  var asuras = [];
  for (var k = 0; k < ASURAS; k++) {
    var aU = { uAlpha: { value: 0 } };
    var aMesh = new THREE.Mesh(aGeo, new THREE.ShaderMaterial({
      uniforms: aU, vertexColors: true, transparent: true,
      vertexShader: 'varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
        'void main(){ vC = color; vN = normalize(normalMatrix * normal); vec4 mv = modelViewMatrix * vec4(position, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }',
      fragmentShader: 'uniform float uAlpha; varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
        'void main(){ float fr = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.5);\n' +
        ' gl_FragColor = vec4(vC + vec3(0.9, 0.12, 0.04) * fr * 0.8, uAlpha);\n #include <colorspace_fragment>\n }'
    }));
    var eU = { uBurst: { value: 0 }, uScale: { value: 800 }, uTime: { value: 0 } };
    var eGeo = new THREE.BufferGeometry(), eSeed = new Float32Array(aSurf.length / 3);
    for (i = 0; i < eSeed.length; i++) eSeed[i] = r();
    eGeo.setAttribute('position', new THREE.BufferAttribute(aSurf, 3));
    eGeo.setAttribute('aSeed', new THREE.BufferAttribute(eSeed, 1));
    var embers = new THREE.Points(eGeo, new THREE.ShaderMaterial(additive({
      uniforms: eU,
      vertexShader: 'uniform float uBurst; uniform float uScale; uniform float uTime; attribute float aSeed; varying float vA;\n' +
        'void main(){ vec3 o = position - vec3(0.0, 1.3, 0.0);\n' +
        ' vec3 p = position + normalize(o + vec3(0.0001)) * uBurst * (0.8 + aSeed * 1.6) + vec3(0.0, uBurst * uBurst * 1.4, 0.0);\n' +
        ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
        ' vA = step(0.001, uBurst) * (1.0 - uBurst) * (0.6 + 0.4 * sin(uTime * 8.0 + aSeed * 50.0));\n' +
        ' gl_PointSize = max(0.06 * length(modelMatrix[0].xyz) * uScale / -mv.z, 1.5); }',
      fragmentShader: 'varying float vA; void main(){ vec2 d = gl_PointCoord - 0.5; float a = exp(-dot(d, d) * 14.0) * vA; if (a < 0.01) discard;\n' +
        ' gl_FragColor = vec4(1.0, 0.5, 0.15, a);\n #include <colorspace_fragment>\n }'
    })));
    embers.frustumCulled = false;
    var grp = new THREE.Group();
    grp.add(aMesh, embers);
    var eyes = ASURA_EYES.map(function (e) {
      var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: dotTex, color: '#ff3010', opacity: 0 })));
      s.position.fromArray(e);
      s.scale.setScalar(0.16);
      grp.add(s);
      return s;
    });
    grp.scale.setScalar(13 + (k % 2) * 1.5);
    grp.visible = false;
    world.add(grp);
    // Along the shore from the city on his right (the left of the frame).
    var from = P.giant.clone().addScaledVector(rt, -130 + k * 10).addScaledVector(dir, -30 + k * 10);
    from.y = ground(from.x, from.z);
    var to = P.giant.clone().addScaledVector(rt, -30 - (k % 2) * 6).addScaledVector(dir, -5 + k * 5);
    to.y = ground(to.x, to.z);
    asuras.push({ g: grp, u: aU, e: eU, eyes: eyes, from: from, to: to });
  }

  // ── The offering on the cliff ──────────────────────────────────────────
  var ramFig = fig(ram(), { density: B.density, size: 0.03, whirl: 1.2, halo: B.flameTex, haloColor: '#8ab0ff' });
  ramFig.group.position.copy(P.RAMP);
  ramFig.group.scale.setScalar(FIG_SC);
  var kneel = fig(hanumanKneel(), { density: B.density, size: 0.03, whirl: 1.0 });
  kneel.group.position.copy(P.KNEEL);
  kneel.group.scale.setScalar(FIG_SC);
  facing(kneel.group, P.RAMP);
  facing(ramFig.group, P.KNEEL.clone().lerp(SHOTS.offer11.pos, 0.6));
  kneel.group.updateMatrixWorld(true);
  ramFig.group.updateMatrixWorld(true);
  var jewelFrom = kneel.group.localToWorld(new THREE.Vector3().fromArray(KNEEL_HANDS));
  var jewelTo = ramFig.group.localToWorld(new THREE.Vector3(0, 1.45, 0.4));
  var jewel = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: glintTex, color: '#ffd0e0', opacity: 0 })));
  jewel.scale.setScalar(0.7);
  jewel.renderOrder = 13;
  world.add(jewel);
  var jewelGlow = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: dotTex, color: '#ff7aa0', opacity: 0 })));
  jewelGlow.scale.setScalar(0.8);
  jewelGlow.renderOrder = 12;
  world.add(jewelGlow);
  var pulse = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: ringTex(), color: '#ffe0b0', opacity: 0 })));
  pulse.position.copy(jewelTo);
  pulse.renderOrder = 12;
  world.add(pulse);

  var tint = new THREE.Color(), bigScale = new THREE.Vector3();
  return function frame(u, time, dt, tr, camera, H) {
    // 9: Sita under the tree; the light of his arrival; the ring.
    var sf = clamp(tr.sita(u), 0, 1), rg = clamp(tr.ring(u), 0, 1), glad0 = smooth(0.9, 1, rg);
    sita.set(sf, 1);
    sitaShared.uTint.value.copy(dim).lerp(glad, glad0);
    groveLight.intensity = (12 + 10 * glad0) * sf;
    var av = clamp(tr.arrive(u), 0, 1);
    arrive(arriveFrom, arriveCtl, arriveTo, av * 1.2, av > 0 && av < 1 ? 1 : 0, 0.3);

    // Tiny, then terrible: the scale runs exponentially from the branch to
    // the shallows; the folded hands give way to the mace.
    var gw = clamp(tr.grow(u), 0, 1), ba = clamp(tr.big(u), 0, 1), tf = clamp(tr.tiny(u), 0, 1);
    var sc = Math.exp(lerp(Math.log(TINY_SC), Math.log(GIANT_SC), smooth(0, 1, gw)));
    big.position.copy(P.TINY).lerp(P.giant, smooth(0.05, 0.6, gw));
    big.scale.setScalar(sc);
    var turn = clamp(tr.faceFoes(u), 0, 1);
    big.rotation.y = lerp(lerp(yawTiny, yawBlaze, smooth(0, 0.5, gw)), yawFight, smooth(0, 1, turn));
    // So small, his light would pool into a blot: dimmer until he grows.
    var bAlpha = ba * lerp(0.75, 1, smooth(0, 0.4, gw));
    body.set(tf, bAlpha);
    fold.set(tf, bAlpha * (1 - smooth(0.1, 0.35, gw)));
    hip.set(gw > 0.1 ? 1 : 0, bAlpha * smooth(0.15, 0.4, gw));
    mace.set(gw > 0.1 ? 1 : 0, bAlpha * smooth(0.15, 0.4, gw));
    pivot.rotation.x = clamp(tr.swing(u), 0, 1) * 1.9;
    big.updateMatrixWorld(true);
    ring.visible = rg > 0.001 && rg < 1;
    if (ring.visible) {
      big.localToWorld(tip.copy(TINY_HANDS));
      ctl.copy(tip).lerp(LAP, 0.5).addScaledVector(UP, 0.25);
      var e = rg * rg;
      ring.position.copy(tip).multiplyScalar((1 - e) * (1 - e)).addScaledVector(ctl, 2 * e * (1 - e)).addScaledVector(LAP, e * e);
      ring.rotation.x = time * 3;
      ringGlint.material.opacity = 0.9;
    }
    lapGlow.material.opacity = sf * (0.08 + glad0 * 0.4 * (1 - smooth(0.5, 1, gw)));

    // The tail ablaze; fire flung to the city.
    var tfr = clamp(tr.tailFire(u), 0, 1) * ba;
    flames.visible = tfr > 0.001;
    flameU.uAmt.value = tfr;
    flameU.uTime.value = time;
    flameU.uScale.value = H / (2 * Math.tan(camera.fov * Math.PI / 360));
    tailGlow.forEach(function (s, j) { s.material.opacity = tfr * (0.55 + 0.2 * Math.sin(time * (7 + j) + j)); });
    var fire = clamp(tr.fire(u), 0, 1);
    big.localToWorld(tip.copy(TAIL_TIP));
    spots.forEach(function (sp, j) {
      var t = (fire - (sp.th - 0.14)) / 0.14;
      ctl.copy(tip).lerp(sp.pos, 0.5).addScaledVector(UP, 60);
      streaks[j](tip, ctl, sp.pos, t, tfr, 0.35);
    });
    roofFire.visible = fire > 0.001;
    roofU.uFire.value = fire;
    roofU.uTime.value = time;
    roofU.uScale.value = flameU.uScale.value;

    // 10: the asuras run at him and burst.
    asuras.forEach(function (as, j) {
      var rn = clamp(tr['run' + j](u), 0, 1), bu = clamp(tr['burst' + j](u), 0, 1);
      as.g.visible = rn > 0.001 && bu < 0.999 && ba > 0.01;
      if (!as.g.visible) return;
      as.g.position.copy(as.from).lerp(as.to, smooth(0, 1, rn));
      as.g.position.y += Math.abs(Math.sin(rn * Math.PI * 7)) * 1.2 * (1 - bu) - bu * 3;
      facing(as.g, P.giant);
      as.g.rotation.x = -bu * 0.7;
      var al = smooth(0, 0.15, rn) * (1 - smooth(0, 0.35, bu)) * ba;
      as.u.uAlpha.value = al;
      as.g.children[0].visible = al > 0.005;
      as.e.uBurst.value = bu;
      as.e.uTime.value = time;
      as.e.uScale.value = H / (2 * Math.tan(camera.fov * Math.PI / 360));
      as.eyes.forEach(function (s) { s.material.opacity = al; });
    });

    // The offering: Ram, Hanuman on one knee, Sita's jewel rising to Ram.
    var of = clamp(tr.offer(u), 0, 1), jw = clamp(tr.jewel(u), 0, 1);
    ramFig.set(of, 1);
    kneel.set(of, 1);
    var je = smooth(0, 1, jw);
    jewel.position.copy(jewelFrom).lerp(jewelTo, je).addScaledVector(UP, Math.sin(je * Math.PI) * 0.4);
    jewelGlow.position.copy(jewel.position);
    var jo = smooth(0.6, 1, of) * smooth(0, 0.15, jw + 0.15);
    jewel.material.opacity = jo * (0.8 + 0.2 * Math.sin(time * 5));
    jewel.material.rotation = time * 0.4;
    jewelGlow.material.opacity = jo * 0.6;
    var pl = smooth(0.85, 1, jw) * of;
    pulse.material.opacity = pl * (1 - smooth(0.95, 1, jw) * 0.5) * 0.7;
    pulse.scale.setScalar(1.2 + 3 * smooth(0.85, 1, jw));

    cast.update(time, camera, H);
  };
}
