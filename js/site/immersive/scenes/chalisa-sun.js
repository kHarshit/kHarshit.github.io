/*
 * "Hanuman Chalisa", chaupais 18 to 20 (panels 19 to 21): the sun taken for
 * a fruit, the ring and the leap over the ocean, the hard made easy.
 *
 * 18 जुग सहस्र जोजन पर भानू: dawn; Hanuman as a child on the cliff top
 *    reaches up at the red sun lifting out of the sea, and a leaf opens on
 *    it: a fruit. लील्यो ताहि मधुर फल जानू: he springs after it and we fly
 *    with him as it swells; he swallows it, and the world goes dark round
 *    him, the sun glowing in him, until he lets it go.
 * 19 प्रभु मुद्रिका मेलि मुख माहीं: on the cliff edge Ram's ring rises from
 *    his raised hand and comes to rest at Hanuman's mouth.
 *    जलधि लाँघि गये अचरज नाहीं: he turns to the sea and leaps; we chase him
 *    out over the ocean towards Lanka, the ring glinting.
 * 20 दुर्गम काज जगत के जेते: a wall of jagged crags rises out of the sea
 *    across his way. सुगम अनुग्रह तुम्हरे तेते: a wave of gold goes out from
 *    him; where it passes the crags soften into low green hills, and a path
 *    of light opens over the water to Lanka.
 *
 * chalisa.js keeps the sun (its rise, the `sun` track) and the sky; the
 * darkening while the sun is swallowed is the `eclipse` track, defined
 * here. This moves and sizes the sun's disc while it is chased and
 * swallowed, and in pre(), before chalisa.js places the camera, moves the
 * shots that follow the child and Hanuman's leap. Over the sea Hanuman flies
 * a fixed way ahead of the camera on its path (B.PATH), so we follow him.
 */
import { THREE, softSprite } from '../kit.js';
import { additive, facing, stage, canvasTex, starTex, ringTex } from './chalisa-kit.js';
import { balHanuman, BAL_MOUTH, hanuman, hanumanLeap, LEAP_FEET, LEAP_MOUTH, ram, RAM_HAND, sharedUniforms } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);
var CHILD_SC = 1.3, FIG_SC = 1.8, LEAP_SC = 3;
var SUN_DIST = 3600;                 // as chalisa.js draws the sun's disc
var NEAR = 5;                        // how much the sun swells as he nears it
var REACH = 300;                     // how far out the child flies after it (m)
var CHASE_D = 26, CHASE_X = 8, CHASE_Y = -3;   // Hanuman ahead of the camera over the sea
var STAND_MOUTH = [0, 1.8, 0.2];     // hanuman()'s mouth

// The sun's direction for a given rise (0..1), as chalisa.js places it.
function sunDir(az, rise, out) {
  var el = lerp(-0.05, 0.42, rise);
  return out.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el));
}

// ── Where things stand ──────────────────────────────────────────────────
// The child on the cliff top east of the shrine; Ram and Hanuman at the
// cliff edge a little west of him; the crags far out, across the way to
// Lanka (cragFwd towards it, cragRt to the right looking at it).
function sites(C) {
  function at(x, z, up) { return new THREE.Vector3(x, C.height(x, z) + (up || 0), z); }
  var P = { at: at, CHILD: at(17, 1.6), H20: at(14, 1.2), R20: at(16.2, 3.4), CRAGS: new THREE.Vector3(150, 0, -1250) };
  P.cragFwd = new THREE.Vector3(C.LANKA.x - P.CRAGS.x, 0, C.LANKA.z - P.CRAGS.z).normalize();
  P.cragRt = new THREE.Vector3(-P.cragFwd.z, 0, P.cragFwd.x);
  return P;
}

// ── Shots ───────────────────────────────────────────────────────────────
// C: { HANU, FACE, LANKA, height, aim(pos, subject, nx, ny, tall), SUN_AZ }
// chase19 moves with the child; pre() sets it every frame.
export function shots(C) {
  var P = sites(C), at = P.at;
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    [pos, tallPos].forEach(function (p) { p.y = Math.max(p.y, C.height(p.x, p.z) + 0.7); });
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  function up(p, y) { return p.clone().addScaledVector(UP, y); }
  var head = up(P.CHILD, 1.0), pair = up(P.H20.clone().lerp(P.R20, 0.5), 1.7);
  return {
    child19: shot(at(17.97, 5.5, 1.06), head, -0.72, -0.25, at(17.8, 6.6, 1.1), head, 0.45),
    chase19: { pos: new THREE.Vector3(), look: new THREE.Vector3(), tallPos: new THREE.Vector3(), tall: new THREE.Vector3() },
    ring20: shot(at(9.5, 7.6, 2.0), pair, 0.42, 0, at(12.2, 11, 2.4), pair, 0.42)
  };
}

// ── Tracks ──────────────────────────────────────────────────────────────
export function tracks(S, E, END) {
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  var a = S(19), b = S(20), c = S(21), d = S(22), o = {};
  // The shots; the first takes over from chalisa-praise.js's last, and the
  // last hands back to the flight path as Hanuman leaps.
  var seq = [['child19', a - 0.1, a + 0.3], ['chase19', a + 0.55, a + 0.8], ['ring20', b - 0.1, b + 0.25], ['', b + 0.55, b + 0.85]];
  for (var i = 0; i < seq.length - 1; i++) o['shot_' + seq[i][0]] = bump(seq[i][1], seq[i][2], seq[i + 1][1], seq[i + 1][2]);
  // 18: the child, the fruit, the leap, the swallow.
  o.child = bump(a - 0.05, a + 0.25, a + 0.5, a + 0.56);
  o.leaf = bump(a + 0.22, a + 0.42, a + 0.98, a + 1.05);
  o.childFly = bump(a + 0.47, a + 0.56, a + 1.45, a + 1.6);
  o.flyT = up(a + 0.48, a + 1.0);
  o.near = [[0, 0], [a + 0.15, 0], [a + 0.45, 0.18], [a + 0.98, 1], [a + 1.4, 1], [a + 1.56, 0], [END, 0]];   // the sun swells: a fruit, then near
  o.swallow = bump(a + 0.98, a + 1.18, a + 1.36, a + 1.52);
  o.eclipse = bump(a + 1.02, a + 1.2, a + 1.36, a + 1.55);
  // 19: the ring, the leap.
  o.ramR = bump(b - 0.1, b + 0.2, b + 0.75, b + 0.95);
  o.hanuR = bump(b - 0.1, b + 0.2, b + 0.5, b + 0.56);
  o.ringT = up(b + 0.08, b + 0.4);
  o.seaTurn = up(b + 0.38, b + 0.5);
  o.leapH = bump(b + 0.48, b + 0.56, d, d + 0.3);
  o.leapT = up(b + 0.5, b + 0.85);
  o.side = [[0, 1], [c - 0.15, 1], [c + 0.3, -1], [END, -1]];    // he flies right of us, then left
  // 20: the crags, the wave of grace, the path.
  o.crags = bump(c - 0.15, c + 0.35, d - 0.1, d + 0.5);
  o.grace = up(c + 0.5, c + 1.1);
  o.goldWay = bump(c + 0.8, c + 1.2, d + 0.1, d + 0.6);
  o.goldReveal = up(c + 0.8, c + 1.3);
  return o;
}

// A crag: an upper hemisphere pushed into a jagged spire, with a morph to a
// low round hill (the same vertices) for when it is made easy.
function cragGeometry(r, Hc, R) {
  var geo = new THREE.SphereGeometry(1, 36, 14, 0, Math.PI * 2, 0, Math.PI / 2), p = geo.attributes.position;
  var s = [r() * 9, r() * 9, r() * 9, r() * 9], jag = [], soft = [], q = new THREE.Vector3();
  for (var i = 0; i < p.count; i++) {
    q.fromBufferAttribute(p, i);
    var h = clamp(q.y, 0, 1), ang = Math.atan2(q.z, q.x), cx = Math.cos(ang), cz = Math.sin(ang);
    var n = Math.sin(ang * 5 + s[0]) * 0.5 + Math.sin(ang * 11 + h * 7 + s[1]) * 0.3 + Math.sin(h * 13 + s[2]) * 0.2;
    var peaks = 0.7 + 0.3 * Math.sin(ang * 3 + s[3]);
    var rad = R * (Math.pow(1 - h, 1.15) * (1 + 0.38 * n) + 0.04);
    jag.push(cx * rad, Hc * Math.pow(h, 0.85) * lerp(1, peaks, h), cz * rad);
    var sr = R * 1.3 * Math.sqrt(1 - h * h);
    soft.push(cx * sr, Hc * 0.1 * h, cz * sr);
  }
  geo.setAttribute('position', new THREE.Float32BufferAttribute(jag, 3));
  geo.computeVertexNormals();
  var sg = new THREE.BufferGeometry();
  sg.setAttribute('position', new THREE.Float32BufferAttribute(soft, 3));
  sg.setIndex(geo.index);
  sg.computeVertexNormals();
  geo.morphAttributes.position = [sg.attributes.position];
  geo.morphAttributes.normal = [sg.attributes.normal];
  return geo;
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, r, small, density, flameTex, height, LANKA, SUN_AZ, SHOTS,
//      PATH, sky, sunDisc, sunMat }
export function build(B) {
  var world = B.world, r = B.r, small = B.small, D = B.density, SHOTS = B.SHOTS, PATH = B.PATH;
  var P = sites(B);
  var cast = stage(world, r), fig = cast.fig, comet = cast.comet;
  var tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3(), tmp3 = new THREE.Vector3(), k;
  function v(a) { return new THREE.Vector3().fromArray(a); }
  function wp(lf, local, out) { return lf.group.localToWorld((out || new THREE.Vector3()).copy(local)); }
  function sprite(map, color, scale, order, parent) {
    var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: map, color: color, opacity: 0 })));
    s.scale.setScalar(scale);
    s.renderOrder = order || 12;
    s.visible = false;
    (parent || world).add(s);
    return s;
  }
  function show(s, a) { s.visible = a > 0.002; s.material.opacity = a; }
  var warm = softSprite('rgba(255,225,160,1)', 'rgba(255,140,40,0)'), glintTex = starTex(), rings = ringTex();

  // ── 18: the child, the fruit ───────────────────────────────────────────
  var SEA_YAW = Math.atan2(Math.sin(B.SUN_AZ), -Math.cos(B.SUN_AZ));
  var childFig = fig(balHanuman('reach'), { density: D, size: 0.022, whirl: 0.8, halo: B.flameTex, haloColor: '#ffb050' });
  childFig.group.position.copy(P.CHILD);
  childFig.group.scale.setScalar(CHILD_SC);
  childFig.group.rotation.y = SEA_YAW;
  childFig.group.updateMatrixWorld(true);
  var flyShared = sharedUniforms();
  var flyChild = fig(balHanuman('fly'), { count: small ? 3000 : 6000, size: 0.02, whirl: 0.8, shared: flyShared, halo: B.flameTex, haloColor: '#ffb050' });
  flyChild.group.scale.setScalar(CHILD_SC);
  flyChild.group.rotation.order = 'YXZ';
  var MOUTH = v(BAL_MOUTH.fly);
  var BELLY = new THREE.Vector3(0, 0.12, 0.1).applyAxisAngle(new THREE.Vector3(1, 0, 0), 1.2).add(new THREE.Vector3(0, 0.36, 0));
  var inner = sprite(warm, '#ffb060', 1.6, 13);
  // A leaf on a stem, opening on top of the sun: drawn with the stem's foot
  // at the bottom centre of the texture.
  var leafTex = canvasTex(256, function (x) {
    x.translate(128, 128);
    x.shadowColor = 'rgba(170,255,120,0.9)';
    x.shadowBlur = 16;
    x.strokeStyle = '#7a5420';
    x.lineWidth = 10;
    x.lineCap = 'round';
    x.beginPath(); x.moveTo(0, 122); x.quadraticCurveTo(-8, 84, 4, 52); x.stroke();
    var g = x.createLinearGradient(0, 60, 110, -70);
    g.addColorStop(0, '#3e8a2a'); g.addColorStop(1, '#9ad84a');
    x.fillStyle = g;
    x.beginPath(); x.moveTo(4, 56); x.bezierCurveTo(26, -14, 84, -46, 118, -72); x.bezierCurveTo(92, -2, 54, 40, 4, 56); x.fill();
    x.shadowBlur = 0;
    x.strokeStyle = 'rgba(225,255,185,0.85)';
    x.lineWidth = 3;
    x.beginPath(); x.moveTo(8, 52); x.quadraticCurveTo(60, -4, 114, -68); x.stroke();
  });
  var leaf = new THREE.Sprite(new THREE.SpriteMaterial({ map: leafTex, transparent: true, depthWrite: false, depthTest: false, fog: false, opacity: 0 }));
  leaf.renderOrder = 2;
  leaf.visible = false;
  B.sky.add(leaf);

  // ── 19: Ram and Hanuman on the cliff edge; the ring; the leap ──────────
  var ramFig = fig(ram(), { density: D, size: 0.03, whirl: 1.2 });
  ramFig.group.position.copy(P.R20);
  ramFig.group.scale.setScalar(FIG_SC);
  facing(ramFig.group, P.H20);
  ramFig.group.updateMatrixWorld(true);
  var RAM_H = wp(ramFig, v(RAM_HAND));
  var hanuFig = fig(hanuman(), { density: D, size: 0.03, whirl: 1.2, halo: B.flameTex, haloColor: '#ffb050' });
  hanuFig.group.position.copy(P.H20);
  hanuFig.group.scale.setScalar(FIG_SC);
  var FACE_RAM = Math.atan2(P.R20.x - P.H20.x, P.R20.z - P.H20.z), FACE_SEA = Math.atan2(B.LANKA.x - P.H20.x, B.LANKA.z - P.H20.z);
  var leapFig = fig(hanumanLeap(), { count: small ? 5000 : 10000, size: 0.016, scaleSize: true, whirl: 1.5, halo: B.flameTex, haloColor: '#ffb050' });
  var LEAP_M = v(LEAP_MOUTH), LEAP_F = v(LEAP_FEET);
  var ring = new THREE.Group();
  ring.add(new THREE.Mesh(new THREE.TorusGeometry(0.07, 0.016, 10, 28), new THREE.MeshBasicMaterial({ color: '#ffd870' })));
  var ringGlint = sprite(glintTex, '#fff0c0', 0.55, 14, ring), ringHalo = sprite(warm, '#ffd080', 0.9, 13, ring);
  ring.visible = false;
  world.add(ring);
  var trail = comet('#ffd890', small ? 50 : 90, 5);
  var TAKEOFF = P.H20.clone().addScaledVector(UP, 1.6), seaDir = new THREE.Vector3(Math.sin(FACE_SEA), 0, Math.cos(FACE_SEA));
  var LEAP_CTL = TAKEOFF.clone().addScaledVector(seaDir, 10).addScaledVector(UP, 8);
  var LEAP_END = TAKEOFF.clone().addScaledVector(seaDir, 40).addScaledVector(UP, 12);
  var burst = sprite(rings, '#ffe0a0', 2, 12);
  burst.position.copy(P.H20).addScaledVector(UP, 0.6);

  // ── 20: the crags, the wave of grace, the path of light ────────────────
  var DARK = new THREE.Color('#3a3442'), GREEN = new THREE.Color('#6f9a46'), GREEN_LIT = new THREE.Color('#3f6e22'), GOLD = new THREE.Color('#ffb040');
  var glow = new THREE.Color();
  var crags = [], cragN = small ? 7 : 11;
  for (k = 0; k < cragN; k++) {
    var off = (k / (cragN - 1) - 0.5) * 520 + (r() - 0.5) * 30;
    var Hc = lerp(95, 185, r()) * (1 - Math.abs(off) / 700), Rc = lerp(36, 60, r());
    var cm = new THREE.Mesh(cragGeometry(r, Hc, Rc), new THREE.MeshLambertMaterial({ color: DARK.clone(), emissive: '#000000', flatShading: true }));
    cm.position.copy(P.CRAGS).addScaledVector(P.cragRt, off).addScaledVector(P.cragFwd, (r() - 0.5) * 120);
    cm.rotation.y = r() * 6.28;
    cm.visible = false;
    world.add(cm);
    // Made easy, the middle ones draw aside and open the way.
    crags.push({ m: cm, H: Hc, base: cm.position.clone(), aside: (off < 0 ? -1 : 1) * 150 * Math.max(0, 1 - Math.abs(off) / 320) });
  }
  // A ring over the water, brightest at its leading edge.
  var waveU = { uAmt: { value: 0 } };
  var wave = new THREE.Mesh(new THREE.RingGeometry(0.7, 1, 256, 1).rotateX(-Math.PI / 2), new THREE.ShaderMaterial(additive({
    uniforms: waveU, side: THREE.DoubleSide,
    vertexShader: 'varying float vR; void main(){ vR = length(position.xz); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uAmt; varying float vR; void main(){ float a = uAmt * pow(smoothstep(0.7, 0.985, vR), 2.0) * (1.0 - smoothstep(0.985, 1.0, vR));\n' +
      ' if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.82, 0.45) * 1.4, a);\n #include <colorspace_fragment>\n }'
  })));
  wave.frustumCulled = false;
  wave.renderOrder = 11;
  wave.visible = false;
  world.add(wave);
  var flash = sprite(warm, '#ffd890', 18, 13);
  // The path of light from where he is over the crags to Lanka's shore.
  var GP0 = P.CRAGS.clone().addScaledVector(P.cragFwd, -380), GP1 = B.LANKA.clone().addScaledVector(P.cragFwd, -170);
  GP0.y = GP1.y = 1.5;
  var gpLen = GP0.distanceTo(GP1), gpDir = GP1.clone().sub(GP0).normalize();
  var goldU = { uAmt: { value: 0 }, uReveal: { value: 0 }, uTime: { value: 0 } };
  var goldPath = new THREE.Mesh(new THREE.PlaneGeometry(30, gpLen, 1, 64).rotateX(-Math.PI / 2), new THREE.ShaderMaterial(additive({
    uniforms: goldU,
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uAmt; uniform float uReveal; uniform float uTime; varying vec2 vUv;\n' +
      'void main(){ float x = (vUv.x - 0.5) * 2.0; float a = uAmt * exp(-x * x * 3.0) * (1.0 - smoothstep(uReveal - 0.04, uReveal, vUv.y));\n' +
      ' a *= 0.65 + 0.35 * sin(vUv.y * 260.0 - uTime * 3.0) * sin(vUv.y * 90.0 + uTime);\n' +
      ' if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.8, 0.4) * 2.2, a);\n #include <colorspace_fragment>\n }'
  })));
  goldPath.position.copy(GP0).add(GP1).multiplyScalar(0.5);
  goldPath.rotation.y = Math.atan2(-gpDir.x, -gpDir.z);
  goldPath.renderOrder = 11;
  goldPath.visible = false;
  world.add(goldPath);

  // ── Each frame ─────────────────────────────────────────────────────────
  var sd = new THREE.Vector3(), cp = new THREE.Vector3(), rt = new THREE.Vector3(), mouthW = new THREE.Vector3(), dm = new THREE.Vector3();
  var camUp = new THREE.Vector3(), pp = new THREE.Vector3(), tan = new THREE.Vector3(), look = new THREE.Vector3(), fwd = new THREE.Vector3();
  var chase = new THREE.Vector3(), hp = new THREE.Vector3(), mv = new THREE.Vector3(), ctl = new THREE.Vector3();
  var LANKA_LOOK = new THREE.Vector3(B.LANKA.x, 70, B.LANKA.z), prt = new THREE.Vector3();
  // Where the child is along his leap after the sun.
  function childAt(ft, out) {
    return out.copy(P.CHILD).addScaledVector(UP, 1.0 + 4 * smooth(0, 0.3, ft)).addScaledVector(sd, REACH * Math.pow(smooth(0, 1, ft), 1.5));
  }

  // Before the camera: the chase shot rides just behind the child, so he
  // is dark against the sun, turned so the sun sits clear of the verse (on a
  // phone, above it). The shot on the cliff goes with him as it hands over,
  // or the blend of the two would leave the camera trailing far behind.
  var CH0 = SHOTS.child19, CH_BASE = { pos: CH0.pos.clone(), look: CH0.look.clone(), tallPos: CH0.tallPos.clone(), tall: CH0.tall.clone() };
  var cp0 = new THREE.Vector3(), moved = new THREE.Vector3();

  // Where Hanuman is on his leap. Over the sea he flies a fixed way ahead of
  // the camera on its path (as chalisa.js turns it towards Lanka), further
  // out on the left, where the verse leaves less room. He leaves the cliff
  // edge on an arc while the camera holds on him there, and comes onto that
  // place as the camera takes to its path, in step with the hand-over, so
  // the camera never outruns him.
  var L = { lh: 0, lt: 0, held: 1, scale: FIG_SC };
  function leapAt(u, tr, tall) {
    function T(name) { return clamp(tr[name](u), 0, 1); }
    var t = clamp(tr.cam(u), 0, 1), side = tr.side(u), lt;
    PATH.getPointAt(t, pp);
    PATH.getTangentAt(t, tan);
    look.set(tan.x, tan.y * 0.5 - 0.08, tan.z).normalize();
    fwd.copy(LANKA_LOOK).sub(pp).normalize();
    look.lerp(fwd, T('gaze')).normalize();
    prt.set(-look.z, 0, look.x).normalize();
    chase.copy(pp).addScaledVector(look, CHASE_D).addScaledVector(prt, tall ? 0 : CHASE_X * side * (side < 0 ? 1.35 : 1)).addScaledVector(UP, tall ? 1.5 : CHASE_Y);
    L.lh = T('leapH');
    L.lt = lt = smooth(0, 1, T('leapT'));
    L.held = smooth(0, 1, T('shot_ring20'));
    hp.copy(TAKEOFF).multiplyScalar((1 - lt) * (1 - lt)).addScaledVector(LEAP_CTL, 2 * lt * (1 - lt)).addScaledVector(LEAP_END, lt * lt);
    mv.copy(LEAP_CTL).sub(TAKEOFF).multiplyScalar(1 - lt).addScaledVector(tmp.copy(LEAP_END).sub(LEAP_CTL), lt).normalize();
    hp.lerp(chase, 1 - L.held);
    mv.lerp(look, 1 - L.held).normalize();
    L.scale = lerp(FIG_SC, LEAP_SC, 1 - L.held);
  }

  var R2 = SHOTS.ring20, R2_BASE = { look: R2.look.clone(), tall: R2.tall.clone() };
  function pre(u, tr, camera) {
    function T(name) { return clamp(tr[name](u), 0, 1); }
    // The shot on the cliff edge looks up after him as he leaps, and so does
    // the camera as it hands over to the path (looking back at the cliff
    // from out over the sea otherwise).
    // He keeps to the right of the verse (on a phone, above it).
    leapAt(u, tr, !!camera && camera.aspect < 1);
    var lk = smooth(0, 0.2, L.lt);
    tmp.copy(hp).addScaledVector(UP, L.scale);
    tmp2.copy(tmp).sub(R2.pos);
    tmp3.crossVectors(tmp2, UP).normalize();
    R2.look.copy(R2_BASE.look).lerp(tmp2.copy(tmp).addScaledVector(tmp3, -0.3 * tmp.distanceTo(R2.pos)), lk);
    R2.tall.copy(R2_BASE.tall).lerp(tmp2.copy(tmp).addScaledVector(UP, -0.15 * tmp.distanceTo(R2.tallPos)), lk);
    sunDir(B.SUN_AZ, T('sun'), sd);
    childAt(0, cp0);
    childAt(T('flyT'), cp);
    moved.copy(cp).sub(cp0);
    ['pos', 'look', 'tallPos', 'tall'].forEach(function (key) { CH0[key].copy(CH_BASE[key]).add(moved); });
    rt.set(-sd.z, 0, sd.x).normalize();
    var sh = SHOTS.chase19;
    sh.pos.copy(cp).addScaledVector(sd, -8).addScaledVector(rt, 0.6).addScaledVector(UP, -0.2);
    sh.look.copy(sh.pos).addScaledVector(sd, 100).addScaledVector(rt, 46);
    sh.tallPos.copy(cp).addScaledVector(sd, -9).addScaledVector(rt, 0.4).addScaledVector(UP, -0.3);
    sh.tall.copy(sh.tallPos).addScaledVector(sd, 100).addScaledVector(UP, -21);
    [sh.pos, sh.tallPos].forEach(function (p) { p.y = Math.max(p.y, B.height(p.x, p.z) + 0.7); });
  }

  function frame(u, time, dt, tr, camera, H) {
    function T(name) { return clamp(tr[name](u), 0, 1); }
    var tall = camera.aspect < 1;

    // ── 18 ───────────────────────────────────────────────────────────────
    var sunUp = T('sun');
    sunDir(B.SUN_AZ, sunUp, sd);
    childFig.set(T('child'), 1);
    var fc = T('childFly');
    childAt(T('flyT'), cp);
    flyChild.group.position.copy(cp);
    flyChild.group.rotation.set(-Math.asin(sd.y), Math.atan2(sd.x, sd.z), 0);
    flyChild.group.updateMatrixWorld(true);
    flyChild.set(fc, 1);
    wp(flyChild, MOUTH, mouthW);
    // The sun swells as he nears it, goes into his mouth, and comes out.
    var nr = smooth(0, 1, T('near')), sw = smooth(0, 1, T('swallow'));
    B.sunMat.uniforms.uE.value = 0;
    if (nr > 0.001 || sw > 0.001) {
      var size = lerp(720, 380, smooth(0.4, 1, sunUp)) * (1 + (NEAR - 1) * nr) * Math.max(Math.pow(1 - sw, 1.6), 0.002);
      dm.copy(mouthW).sub(camera.position).normalize();
      tmp.copy(sd).lerp(dm, sw).normalize();
      B.sunDisc.position.copy(tmp).multiplyScalar(SUN_DIST);
      B.sunDisc.scale.setScalar(size);
      B.sunDisc.lookAt(camera.position);
      B.sunMat.uniforms.uA.value *= 1 - smooth(0.8, 1, sw);
    }
    var lf = T('leaf') * (1 - smooth(0.1, 0.5, sw));
    leaf.visible = lf > 0.002;
    if (leaf.visible) {
      camUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
      var ds = B.sunDisc.scale.x;
      leaf.scale.setScalar(ds * 0.26 * smooth(0, 1, lf));
      leaf.position.copy(B.sunDisc.position).addScaledVector(camUp, ds * 0.14 + leaf.scale.x * 0.45);
      leaf.material.opacity = smooth(0, 0.5, lf);
    }
    // The sun in him: a glow in his belly, and he warms.
    var gw = T('swallow') * fc;
    show(inner, gw * (0.75 + 0.25 * Math.sin(time * 4)));
    wp(flyChild, BELLY, inner.position);
    inner.scale.setScalar(1.3 + 0.5 * gw);
    flyShared.uTint.value.setRGB(1 + 0.5 * gw, 1 + 0.12 * gw, 1 - 0.25 * gw);

    // ── 19 ───────────────────────────────────────────────────────────────
    ramFig.set(T('ramR'), 1);
    hanuFig.group.rotation.y = lerp(FACE_RAM, FACE_SEA, smooth(0, 1, T('seaTurn')));
    hanuFig.group.updateMatrixWorld(true);
    hanuFig.set(T('hanuR'), 1);
    // The leap, and over the sea.
    leapAt(u, tr, tall);
    var lh = L.lh, lt = L.lt, held = L.held;
    var dy = Math.atan2(look.x, look.z) - FACE_SEA;
    dy = Math.atan2(Math.sin(dy), Math.cos(dy));
    leapFig.group.position.copy(hp);
    leapFig.group.rotation.y = FACE_SEA + dy * (1 - held);
    leapFig.group.scale.setScalar(L.scale);
    leapFig.group.updateMatrixWorld(true);
    leapFig.set(lh, 1);
    show(burst, Math.sin(Math.PI * clamp(lt * 6, 0, 1)) * 0.9 * lh);
    burst.scale.setScalar(2 + 5 * clamp(lt * 6, 0, 1));
    wp(leapFig, LEAP_F, tmp3);
    ctl.copy(tmp3).addScaledVector(mv, -14);
    trail(tmp.copy(tmp3).addScaledVector(mv, -30), ctl, tmp3, 1, lh * 0.7, 1);
    // Ram's ring: from his hand to Hanuman's mouth, and there through the leap.
    var rg = smooth(0, 1, T('ringT')), ra = smooth(0, 0.1, T('ringT')) * (lt > 0 ? lh : 1);
    ring.visible = ra > 0.002;
    if (ring.visible) {
      var sm = wp(hanuFig, v(STAND_MOUTH), tmp2);
      if (lt > 0) sm.lerp(wp(leapFig, LEAP_M, tmp3), smooth(0, 0.12, lt));
      if (rg < 1) {
        ctl.copy(RAM_H).lerp(sm, 0.5).addScaledVector(UP, 1.2);
        ring.position.copy(RAM_H).multiplyScalar((1 - rg) * (1 - rg)).addScaledVector(ctl, 2 * rg * (1 - rg)).addScaledVector(sm, rg * rg);
      } else ring.position.copy(sm);
      ring.rotation.set(time * 2.2, time * 1.3, 0);
      ring.scale.setScalar(Math.max(1, camera.position.distanceTo(ring.position) / 8));
      show(ringGlint, ra * (0.7 + 0.3 * Math.sin(time * 5)));
      show(ringHalo, ra * 0.6);
    }

    // ── 20 ───────────────────────────────────────────────────────────────
    var cr = smooth(0, 1, T('crags')), gT = T('grace'), R = 8 + 950 * Math.pow(gT, 0.9);
    wave.visible = gT > 0.001 && gT < 0.999;
    wave.position.set(hp.x, 1.2, hp.z);
    wave.scale.setScalar(R);
    waveU.uAmt.value = Math.sin(Math.PI * gT) * 0.85;
    flash.position.copy(hp);
    show(flash, Math.sin(Math.PI * clamp(gT * 4, 0, 1)) * 0.8 * lh);
    crags.forEach(function (c) {
      c.m.visible = cr > 0.001;
      if (!c.m.visible) return;
      var dist = Math.hypot(c.base.x - hp.x, c.base.z - hp.z);
      var s = gT > 0.001 ? smooth(dist - 40, dist + 80, R) : 0;
      c.m.morphTargetInfluences[0] = s;
      c.m.position.copy(c.base).addScaledVector(P.cragRt, c.aside * smooth(0, 1, s));
      c.m.position.y = lerp(-c.H * 1.1 - 6, -4, cr);
      c.m.material.color.copy(DARK).lerp(GREEN, s);
      c.m.material.emissive.copy(GOLD).multiplyScalar(Math.sin(Math.PI * s) * 0.55).add(glow.copy(GREEN_LIT).multiplyScalar(0.5 * s));
    });
    var gd = T('goldWay');
    goldPath.visible = gd > 0.002;
    goldU.uAmt.value = gd * 0.9;
    goldU.uReveal.value = smooth(0, 1, T('goldReveal')) * 1.05;
    goldU.uTime.value = time;

    cast.update(time, camera, H);
  }
  return { pre: pre, frame: frame };
}
