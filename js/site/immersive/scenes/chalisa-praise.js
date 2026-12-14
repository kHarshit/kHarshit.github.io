/*
 * "Hanuman Chalisa", chaupais 11 to 17 (panels 12 to 18): Ram's court on the
 * cliff top east of the shrine as the night thins, and the sky over the sea.
 *
 * 11 लाय सजीवन लखन जियाये: Lakshman lies on the cliff, Ram on one knee by
 *    him; Hanuman flies in with the mountain of herbs on his palm, its light
 *    pours down on Lakshman and he rises. श्रीरघुबीर हरषि उर लाये: Ram holds
 *    Hanuman to his heart.
 * 12 रघुपति कीन्ही बहुत बड़ाई: gold falls on him from Ram's raised hand.
 *    तुम मम प्रिय भरतहि सम भाई: Bharat in the sky, Ram's padukas on his
 *    head; a thread from Ram's heart to each, and the two hearts lit alike.
 * 13 सहस बदन तुम्हरो जस गावैं: Shesha rises from the sea, a hood of heads,
 *    and sings: rings and gold from every mouth. अस कहि श्रीपति कंठ लगावैं:
 *    Ram embraces him again under the hood.
 * 14 सनकादिक ब्रह्मादि मुनीसा, नारद सारद सहित अहीसा: the four Kumaras,
 *    Brahma on his lotus, Narada and Saraswati with their veenas, on clouds
 *    in the dawn sky; Shesha comes over to join them.
 * 15 जम कुबेर दिगपाल जहाँ ते: the guardians of the directions stand round the
 *    sea; a pillar of light rises from Hanuman, and their praise climbs
 *    towards its top and fades halfway. कबि कोबिद कहि सके कहाँ ते: on a
 *    palm-leaf book letters write themselves, run over, and drift up.
 * 16 तुम उपकार सुग्रीवहिं कीन्हा: Sugriva comes; Hanuman, arms out, joins his
 *    hand to Ram's over a fire. राम मिलाय राज पद दीन्हा: a throne forms
 *    behind him and a crown comes down onto his head.
 * 17 तुम्हरो मंत्र बिभीषन माना: Vibhishan comes over the sea from Lanka;
 *    Hanuman's counsel reaches his heart and lights it; a crown comes down
 *    on him. लंकेस्वर भए सब जग जाना: a crown of light over Lanka, and a ring
 *    running out from it over all the sea.
 *
 * The court stands some 28 m east of the shrine, so its flag stays out of
 * every frame whichever side the verse is on: looking out to sea the verse
 * may sit right (the court left), looking along the coast it may sit left.
 */
import { THREE, softSprite } from '../kit.js';
import { additive, facing, stage, ringTex, glyphTex } from './chalisa-kit.js';
import { lakshman, ram, ramKneel, RAM_HAND, embrace, EMBRACE_HEART, hanumanBody, hanumanArm, hanumanFly, FLY_PALM,
         bharat, BHARAT_HEART, shesha, brahma, saraswati, narada, kumara, dikpala, sugriva, SUGRIVA_HAND,
         vibhishan, VIB_HEART, crown, throne, sharedUniforms } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);
var SC = 1.8;                                    // the figures in the court
var FLY_SC = 12, MOUNT_SC = 0.3, MOUNT_LIFT = 5;  // Hanuman in flight, the mountain on his palm
var SH_SEA = 11, SH_SKY = 6;                     // Shesha rising from the sea, and among the gods
// The guardians, left to right as seen from the court looking out to sea,
// and the bearing of each (degrees: 180 is straight out to sea).
var GUARDS = [['varuna', 150], ['nirrti', 144], ['yama', 138], ['kubera', 132], ['agni', 127], ['indra', 121], ['vayu', 115], ['ishana', 110]];

// ── Where things stand ──────────────────────────────────────────────────
// C: { HANU, LANKA, height }
function sites(C) {
  function at(x, z, up) { var p = new THREE.Vector3(x, 0, z); p.y = C.height(x, z) + (up || 0); return p; }
  var P = {
    at: at,
    R0: at(27.2, 4.4),       // Ram, facing east along the cliff
    H0: at(28.8, 4.4),       // Hanuman, facing him
    S0: at(30.4, 4.4),       // Sugriva, then Vibhishan
    T0: at(31.3, 4.4),       // Sugriva's throne behind him
    K0: at(27.0, 4.6),       // Ram on one knee by Lakshman's head
    LIE: at(21.9, 4.5),      // Lakshman lying (his feet), head to the east
    L0: at(25.6, 3.3),       // Lakshman standing, a step behind Ram
    ALTAR: at(28.9, 3.0),
    BOOK: at(34.8, 6.9),      // east of the court, looked at from the sea side
    MOUNT: new THREE.Vector3(58, 64, -92),        // where the mountain hangs over the sea
    BHARAT: new THREE.Vector3(-15, 30, -95),
    SHESHA: new THREE.Vector3(146, -1, -62),
    AS: new THREE.Vector3(-35, 40, -120),          // the gods' assembly in the sky
    LANKA_CROWN: C.LANKA.clone().addScaledVector(UP, 230)
  };
  P.toCourt = P.H0.clone().sub(P.AS).setY(0).normalize();
  P.side = new THREE.Vector3(P.toCourt.z, 0, -P.toCourt.x);
  return P;
}

// ── Shots ───────────────────────────────────────────────────────────────
// C: { HANU, FACE, LANKA, height, aim(pos, subject, nx, ny, tall) }
export function shots(C) {
  var P = sites(C), at = P.at;
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    [pos, tallPos].forEach(function (p) { p.y = Math.max(p.y, C.height(p.x, p.z) + 0.7); });
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  function up(p, y) { return p.clone().addScaledVector(UP, y); }
  var court = up(P.R0.clone().lerp(P.H0, 0.5), 2.2), hug = up(P.R0.clone().lerp(P.H0, 0.3), 2.5);
  var lying = up(P.LIE.clone().lerp(P.K0, 0.55), 1.0), mount = up(P.MOUNT, -6);
  // A point at a bearing and distance from Hanuman in the court, at a height.
  function ring(deg, d, y) { var b = deg * Math.PI / 180; return new THREE.Vector3(P.H0.x + Math.sin(b) * d, y, P.H0.z + Math.cos(b) * d); }
  function fromCourt(d, y) { return P.AS.clone().addScaledVector(P.toCourt, d).addScaledVector(UP, y); }
  return {
    herb12: shot(at(23.5, 15.5, 2.6), mount, 0.34, 0.3, at(26, 21, 4.5), mount, 0.24),
    revive12: shot(at(23, 12.8, 2.4), lying, 0.36, -0.2, at(23.2, 18.5, 3.4), lying, 0.3),
    hug12: shot(at(22.4, 11.4, 2.3), hug, 0.38, 0, at(22.6, 16.5, 3.1), up(hug, -0.4), 0.3),
    praise13: shot(at(32.6, 12.6, 2.4), court, -0.42, -0.02, at(31.6, 17.5, 3.1), court, 0.3),
    bharat13: shot(at(34.5, 15.5, 3.5), up(P.BHARAT, 14), -0.38, 0.45, at(33, 21, 5), up(P.BHARAT, 10), 0.2),
    shesha14: shot(at(19.5, 17, 5), up(P.SHESHA, 46), 0.58, 0.25, at(18.5, 22, 6), up(P.SHESHA, 40), 0.26),
    hug14: shot(at(23.5, 11, 2.3), hug, 0.36, -0.05, at(22.6, 15.5, 3), up(hug, -0.4), 0.32),
    gods15: shot(fromCourt(132, -26), up(P.AS, 8), -0.6, 0.25, fromCourt(140, -20), up(P.AS, 4), 0.25),
    heaven15: shot(fromCourt(102, -6), up(P.AS, 4), -0.6, 0.05, fromCourt(125, -4), up(P.AS, 2), 0.38),
    guard16: shot(at(11, 21.9, 9), ring(134.5, 250, 18), 0.4, 0.08, at(5, 30, 7), ring(138, 250, 30), 0.31),
    leaf16: shot(at(34.0, 3.7, 2.3), up(P.BOOK, 1.0), 0.32, -0.12, at(34.4, 3.4, 2.2), up(P.BOOK, 1.1), 0.25),
    meet17: shot(at(32.6, 12.8, 2.4), up(P.H0, 1.9), -0.42, -0.02, at(31.2, 17.5, 3.2), up(P.H0, 1.9), 0.3),
    crown17: shot(at(36.5, 11.5, 2.6), up(P.S0.clone().lerp(P.T0, 0.4), 2.8), -0.42, 0.02, at(35, 13.5, 3.2), up(P.S0, 2.8), 0.3),
    counsel18: shot(at(24.5, 12, 2.4), up(P.H0.clone().lerp(P.S0, 0.5), 1.9), 0.52, 0, at(25.5, 16.5, 3.2), up(P.H0.clone().lerp(P.S0, 0.5), 1.9), 0.3),
    lanka18: shot(new THREE.Vector3(120, 60, -700), up(C.LANKA, 150), 0.36, 0.05, new THREE.Vector3(250, 75, -820), up(C.LANKA, 150), 0.33)
  };
}

// ── Tracks ──────────────────────────────────────────────────────────────
export function tracks(S, E, END) {
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  // A track that is 1 over each [in0, in1, out0, out1] span, 0 between.
  function spans(list) {
    var t = [[0, 0]];
    list.forEach(function (s) { t.push([s[0], 0], [s[1], 1], [s[2], 1], [s[3], 0]); });
    t.push([END, 0]);
    return t;
  }
  var a = S(12), b = S(13), c = S(14), d = S(15), e = S(16), f = S(17), g = S(18), h = S(19), o = {};
  // The shots; the first takes over from chalisa-lanka.js's last, and the
  // last hands over to chalisa-sun.js's first.
  var seq = [['herb12', a - 0.1, a + 0.3], ['revive12', a + 0.55, a + 0.85], ['hug12', a + 1.02, a + 1.3],
             ['praise13', b - 0.1, b + 0.3], ['bharat13', b + 0.62, b + 0.95],
             ['shesha14', c - 0.1, c + 0.3], ['hug14', c + 0.8, c + 1.1],
             ['gods15', d - 0.1, d + 0.3], ['heaven15', d + 0.72, d + 1.05],
             ['guard16', e - 0.1, e + 0.3], ['leaf16', e + 0.7, e + 1.0],
             ['meet17', f - 0.1, f + 0.3], ['crown17', f + 0.75, f + 1.05],
             ['counsel18', g - 0.1, g + 0.3], ['lanka18', g + 0.85, g + 1.2], ['', h - 0.1, h + 0.3]];
  for (var i = 0; i < seq.length - 1; i++) o['shot_' + seq[i][0]] = bump(seq[i][1], seq[i][2], seq[i + 1][1], seq[i + 1][2]);
  // 11: the herb, Lakshman revived, the embrace.
  o.lie = bump(a - 0.05, a + 0.3, a + 0.95, a + 1.1);
  o.kneel = bump(a - 0.05, a + 0.3, a + 1.0, a + 1.15);
  o.fly = bump(a, a + 0.12, a + 0.82, a + 0.95);
  o.flight = up(a - 0.02, a + 0.5);
  o.herbs = bump(a, a + 0.12, a + 1.05, a + 1.35);
  o.rain = bump(a + 0.45, a + 0.6, a + 0.95, a + 1.15);
  o.heal = up(a + 0.62, a + 0.92);
  o.descend = up(a + 0.82, a + 1.0);
  o.lakStand = bump(a + 0.98, a + 1.18, h - 0.1, h + 0.3);
  o.hanuFold = spans([[a + 0.88, a + 1.05, a + 1.1, a + 1.25], [b - 0.05, b + 0.2, c + 0.8, c + 0.95],
                      [d - 0.1, d + 0.15, f, f + 0.15], [f + 1.2, f + 1.35, h - 0.1, h + 0.3]]);
  o.ramStand = spans([[b - 0.05, b + 0.2, c + 0.8, c + 0.95], [d - 0.1, d + 0.15, h - 0.1, h + 0.3]]);
  o.hug = spans([[a + 1.1, a + 1.3, b - 0.05, b + 0.2], [c + 0.85, c + 1.05, d - 0.1, d + 0.15]]);
  o.hugGlow = spans([[a + 1.2, a + 1.35, b - 0.05, b + 0.15], [c + 0.95, c + 1.1, d - 0.1, d + 0.1]]);
  // 12: praise, and Bharat.
  o.praise = bump(b + 0.2, b + 0.35, b + 0.75, b + 0.95);
  o.bharat = bump(b + 0.6, b + 0.9, c, c + 0.3);
  o.threads = bump(b + 0.85, b + 1.1, c - 0.05, c + 0.2);
  // 13-14: Shesha, his song; the gods.
  o.sheshaUp = up(c + 0.05, c + 0.6);
  o.sheshaGo = up(d + 0.45, d + 0.95);
  o.sing = bump(c + 0.4, c + 0.65, d + 0.1, d + 0.4);
  o.gods = up(d, d + 0.9);
  o.godsOff = up(e + 0.1, e + 0.5);
  // 15: the guardians and the pillar; the book.
  o.pillar = bump(e - 0.05, e + 0.35, f - 0.1, f + 0.2);
  o.guards = bump(e, e + 0.5, e + 0.75, e + 1.0);
  o.tell = bump(e + 0.3, e + 0.45, e + 0.8, e + 0.95);
  o.book = bump(e + 0.65, e + 0.85, f - 0.1, f + 0.15);
  o.write = up(e + 0.8, e + 1.4);
  // 16: Sugriva.
  o.sugriva = bump(f, f + 0.3, g - 0.1, g + 0.15);
  o.join = bump(f + 0.05, f + 0.25, f + 1.2, f + 1.35);
  o.agni = bump(f + 0.2, f + 0.4, g - 0.1, g + 0.15);
  o.bond = bump(f + 0.35, f + 0.55, f + 0.95, f + 1.15);
  o.throne = bump(f + 0.75, f + 0.95, g - 0.1, g + 0.15);
  o.crownS = up(f + 0.85, f + 1.2);
  // 17: Vibhishan.
  o.vibFly = up(g, g + 0.3);
  o.vib = bump(g + 0.22, g + 0.42, h - 0.1, h + 0.3);
  o.hanuTurn = bump(g + 0.12, g + 0.35, h - 0.1, h + 0.2);
  o.counsel = bump(g + 0.35, g + 0.5, g + 0.7, g + 0.85);
  o.vibHeart = up(g + 0.5, g + 0.75);
  o.crownV = up(g + 0.62, g + 0.9);
  o.lankaCrown = bump(g + 0.9, g + 1.1, h - 0.15, h + 0.2);
  o.world = up(g + 1.0, g + 1.55);
  return o;
}

// The mountain of herbs: a rough rock with a flat-ish underside.
function mountainGeometry(r) {
  var geo = new THREE.IcosahedronGeometry(30, 3), p = geo.attributes.position, cols = [], v = new THREE.Vector3();
  var seeds = [r() * 9, r() * 9, r() * 9];
  for (var i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    var n = 1 + 0.28 * Math.sin(v.x * 4 + seeds[0]) * Math.sin(v.z * 3 + seeds[1]) + 0.12 * Math.sin(v.y * 9 + seeds[2]);
    var lift = v.y > 0 ? 1 + v.y * 0.9 : 0.55;
    p.setXYZ(i, v.x * 30 * n, v.y * 30 * n * lift, v.z * 30 * n);
    var c = new THREE.Color('#4a3e34').lerp(new THREE.Color('#3a5a2a'), smooth(0.1, 0.6, v.y));
    cols.push(c.r, c.g, c.b);
  }
  geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
  geo.computeVertexNormals();
  return geo;
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, r, small, density, flameTex, HANU, LANKA, height, SHOTS }
export function build(B) {
  var world = B.world, r = B.r, small = B.small, D = B.density, SHOTS = B.SHOTS;
  var P = sites(B);
  var cast = stage(world, r), fig = cast.fig, comet = cast.comet, dotTex = cast.dotTex;
  var tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3(), tmp3 = new THREE.Vector3(), i, k;
  function v(a) { return new THREE.Vector3().fromArray(a); }
  // A figure in the court: placed, scaled, turned to look at `look`.
  function courtFig(parts, pos, look, o) {
    var lf = fig(parts, Object.assign({ density: D, size: 0.03, whirl: 1.2 }, o));
    lf.group.position.copy(pos);
    lf.group.scale.setScalar(SC);
    if (look) facing(lf.group, look);
    lf.group.updateMatrixWorld(true);
    return lf;
  }
  function wp(lf, local, out) { return lf.group.localToWorld((out || new THREE.Vector3()).copy(local)); }
  function sprite(map, color, scale, order) {
    var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: map, color: color, opacity: 0 })));
    s.scale.setScalar(scale);
    s.renderOrder = order || 12;
    s.visible = false;
    world.add(s);
    return s;
  }
  function show(s, a) { s.visible = a > 0.002; s.material.opacity = a; }
  // A stream of motes along a curve a -> c -> b, each looping along it; with
  // kmax < 1 they fade out before they arrive; pow < 1 flattens the fade so
  // a dense slow stream reads as a thread.
  function stream(n, color, size, o) {
    o = o || {};
    var seed = new Float32Array(n), offA = new Float32Array(n * 3), offB = new Float32Array(n * 3);
    for (var j = 0; j < n; j++) {
      seed[j] = r();
      offA.set([r() * 2 - 1, r() * 2 - 1, r() * 2 - 1], j * 3);
      offB.set([r() * 2 - 1, r() * 2 - 1, r() * 2 - 1], j * 3);
    }
    var geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geo.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    geo.setAttribute('aOffA', new THREE.BufferAttribute(offA, 3));
    geo.setAttribute('aOffB', new THREE.BufferAttribute(offB, 3));
    var U = { uA: { value: new THREE.Vector3() }, uC: { value: new THREE.Vector3() }, uB: { value: new THREE.Vector3() },
              uSA: { value: v(o.spreadA || [0.1, 0.1, 0.1]) }, uSB: { value: v(o.spreadB || [0.1, 0.1, 0.1]) },
              uTime: { value: 0 }, uAmt: { value: 0 }, uScale: { value: 800 }, uSpeed: { value: o.speed || 0.4 },
              uKmax: { value: o.kmax || 1 }, uPow: { value: o.pow || 1 }, uSize: { value: size }, uColor: { value: new THREE.Color(color) } };
    var pts = new THREE.Points(geo, new THREE.ShaderMaterial(additive({
      uniforms: U,
      vertexShader: 'uniform vec3 uA; uniform vec3 uC; uniform vec3 uB; uniform vec3 uSA; uniform vec3 uSB; uniform float uTime; uniform float uAmt;\n' +
        'uniform float uScale; uniform float uSpeed; uniform float uKmax; uniform float uPow; uniform float uSize;\n' +
        'attribute float aSeed; attribute vec3 aOffA; attribute vec3 aOffB; varying float vA;\n' +
        'void main(){ float k = fract(uTime * uSpeed * (0.8 + aSeed * 0.4) + aSeed * 13.0);\n' +
        ' vec3 a = uA + aOffA * uSA, b = uB + aOffB * uSB, c = uC + (aOffA + aOffB) * 0.5 * (uSA + uSB) * 0.5;\n' +
        ' vec3 p = a * (1.0 - k) * (1.0 - k) + c * 2.0 * k * (1.0 - k) + b * k * k;\n' +
        ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
        ' float q = clamp(k / uKmax, 0.0, 1.0);\n' +
        ' vA = uAmt * pow(sin(3.14159 * q), uPow) * step(k, uKmax) * (0.6 + 0.4 * sin(uTime * 6.0 + aSeed * 40.0));\n' +
        ' gl_PointSize = max(uSize * uScale / -mv.z, 1.5); }',
      fragmentShader: 'uniform vec3 uColor; varying float vA; void main(){ vec2 d = gl_PointCoord - 0.5; float a = exp(-dot(d, d) * 14.0) * vA;\n' +
        ' if (a < 0.01) discard; gl_FragColor = vec4(uColor * 1.4, a);\n #include <colorspace_fragment>\n }'
    })));
    pts.frustumCulled = false;
    pts.renderOrder = 12;
    pts.visible = false;
    world.add(pts);
    return function (a, c, b, amt, time, px) {
      pts.visible = amt > 0.002;
      if (!pts.visible) return;
      U.uA.value.copy(a); U.uC.value.copy(c); U.uB.value.copy(b);
      U.uAmt.value = amt; U.uTime.value = time; U.uScale.value = px;
    };
  }
  var heartTex = softSprite('rgba(255,200,220,1)', 'rgba(255,90,140,0)');
  var flameTex = B.flameTex, rings = ringTex();

  // ── 11: Lakshman, Ram, the mountain ────────────────────────────────────
  // Lakshman on his back, head to the east: ashen, until the herb's light
  // reaches him and his own gold comes back.
  function lying(c, o) {
    var parts = lakshman(c);
    parts.forEach(function (g) { g.rotateX(-Math.PI / 2).translate(0, 0.22, 0); });
    var lf = courtFig(parts, P.LIE, null, Object.assign({ whirl: 1.6, center: [0, 0.3, -1.1] }, o));
    lf.group.rotation.y = -Math.PI / 2;
    lf.group.updateMatrixWorld(true);
    return lf;
  }
  var lieFig = lying({ body: '#8a94a8', cloth: '#6a7490', gold: '#a8b0c0' }, { density: D * 0.8 });
  var lieShared = sharedUniforms();
  var liveFig = lying(null, { shared: lieShared });
  var LAK_MID = wp(lieFig, v([0, 0.25, -1.1]));
  var healGlow = sprite(softSprite('rgba(220,255,180,1)', 'rgba(140,255,90,0)'), '#c8ff9a', 7);
  healGlow.position.copy(LAK_MID).addScaledVector(UP, 0.4);
  healGlow.scale.set(9, 3, 1);
  var ramKn = courtFig(ramKneel(), P.K0, P.LIE.clone().setX(P.LIE.x + 4));
  var lakStand = courtFig(lakshman(), P.L0, P.at(29, 11));
  // Hanuman in flight, the mountain on his palm.
  var flyFig = fig(hanumanFly(), { count: small ? 4000 : 8000, size: 0.016, scaleSize: true, whirl: 2.4, halo: flameTex, haloColor: '#ff9a40' });
  flyFig.group.scale.setScalar(FLY_SC);
  var FLIGHT = new THREE.CatmullRomCurve3([new THREE.Vector3(-420, 230, -520), new THREE.Vector3(-150, 140, -250),
                                          new THREE.Vector3(15, 82, -125), P.MOUNT.clone()]);
  var yawToCourt = Math.atan2(P.H0.x - P.MOUNT.x, P.H0.z - P.MOUNT.z);
  var mountain = new THREE.Group();
  mountain.add(new THREE.Mesh(mountainGeometry(r), new THREE.MeshLambertMaterial({ vertexColors: true, emissive: '#1e3a14' })));
  var herbPos = [];
  for (i = 0; i < (small ? 260 : 520); i++) {
    var hv = new THREE.Vector3(r() * 2 - 1, 0.2 + r() * 0.8, r() * 2 - 1).normalize();
    herbPos.push(hv.x * 34, hv.y * 34 * (1 + hv.y * 0.9) * 0.98, hv.z * 34);
  }
  var herbGeo = new THREE.BufferGeometry();
  herbGeo.setAttribute('position', new THREE.Float32BufferAttribute(herbPos, 3));
  var herbMat = new THREE.PointsMaterial(additive({ color: '#b8ff7a', size: 2.4, map: softSprite('rgba(220,255,170,1)', 'rgba(120,255,80,0)') }));
  mountain.add(new THREE.Points(herbGeo, herbMat));
  var herbHalo = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: softSprite('rgba(200,255,150,0.6)', 'rgba(120,255,80,0)'), opacity: 0 })));
  herbHalo.scale.setScalar(190);
  mountain.add(herbHalo);
  var herbLight = new THREE.PointLight('#9aff6a', 0, 90, 1.4);
  world.add(herbLight);
  mountain.scale.setScalar(MOUNT_SC);
  mountain.visible = false;
  world.add(mountain);
  var rain = stream(small ? 700 : 1400, '#c8ff8a', 0.3, { spreadA: [4, 2, 4], spreadB: [1.8, 0.15, 0.35], speed: 0.3, pow: 0.5 });
  var descend = comet('#ffd890', 50, 11);
  var palm = new THREE.Vector3(), chest = new THREE.Vector3(), ctl = new THREE.Vector3();
  // Ram and Hanuman: standing, in the embrace, and Hanuman's other poses.
  var ramStand = courtFig(ram(), P.R0, P.H0, { halo: flameTex, haloColor: '#8ab0ff' });
  var hugFig = courtFig(embrace(), P.R0, P.H0, { halo: flameTex, haloColor: '#ffc080' });
  var hanuParts = function (arms) { return hanumanBody().concat(hanumanArm(arms)); };
  var hanuFold = courtFig(hanuParts('fold'), P.H0, P.R0, { halo: flameTex, haloColor: '#ff9a40' });
  var hanuJoin = courtFig(hanuParts('join'), P.H0, P.H0.clone().setZ(P.H0.z + 10), { halo: flameTex, haloColor: '#ff9a40' });
  var yawWest = hanuFold.group.rotation.y;
  var hugHeart = sprite(heartTex, '#ff9ab8', 1.6);
  hugHeart.position.copy(wp(hugFig, v(EMBRACE_HEART)));

  // ── 12: praise from Ram's hand; Bharat; a thread to each heart ─────────
  var praise = stream(small ? 140 : 260, '#ffd870', 0.09, { spreadA: [0.15, 0.15, 0.15], spreadB: [0.5, 0.6, 0.5], speed: 0.45 });
  var bharatFig = fig(bharat(), { count: small ? 3500 : 7000, size: 0.26, whirl: 2.4, halo: flameTex, haloColor: '#8ab0ff' });
  bharatFig.group.position.copy(P.BHARAT);
  bharatFig.group.scale.setScalar(12);
  facing(bharatFig.group, P.H0);
  bharatFig.group.updateMatrixWorld(true);
  var RAM_HEART = wp(ramStand, v([0, 1.45, 0.16])), HANU_HEART = wp(hanuFold, v([0, 1.45, 0.2])), BH_HEART = wp(bharatFig, v(BHARAT_HEART));
  var threadH = stream(small ? 50 : 90, '#ffb0c8', 0.08, { spreadA: [0.04, 0.04, 0.04], spreadB: [0.04, 0.04, 0.04], speed: 0.22, pow: 0.3 });
  var threadB = stream(small ? 160 : 320, '#ffb0c8', 0.1, { spreadA: [0.04, 0.04, 0.04], spreadB: [0.3, 0.3, 0.3], speed: 0.1, pow: 0.3 });
  var heartH = sprite(heartTex, '#ff8ab0', 1.4), heartB = sprite(heartTex, '#ff8ab0', 7.5), heartR = sprite(heartTex, '#ff8ab0', 1.4);
  heartH.position.copy(HANU_HEART);
  heartB.position.copy(BH_HEART);
  heartR.position.copy(RAM_HEART);

  // ── 13: Shesha; his song ───────────────────────────────────────────────
  var shParts = shesha(), MOUTHS = shParts.mouths.map(v);
  var shFig = fig(shParts, { count: small ? 7000 : 14000, size: 0.028, scaleSize: true, whirl: 4, center: [0, 3, 0] });
  var SH_SKY_POS = P.AS.clone().addScaledVector(P.toCourt, -10).addScaledVector(UP, -24);
  var songRings = MOUTHS.map(function () { return sprite(rings, '#ffe0a0', 1); });
  var song = stream(small ? 200 : 380, '#ffe6a0', 0.4, { spreadA: [14, 6, 3], spreadB: [0.6, 0.8, 0.6], speed: 0.16 });
  var HOOD = new THREE.Vector3(0, 5.2, 0.3);

  // ── 14: the gods on clouds ─────────────────────────────────────────────
  var cloudTex = softSprite('rgba(255,236,236,0.9)', 'rgba(255,200,210,0)');
  var gods = [];
  function god(parts, pos, scale, o) {
    var lf = fig(parts, Object.assign({ count: small ? 3000 : 6000, size: 0.24, whirl: 2.2 }, o));
    lf.group.position.copy(pos);
    lf.group.scale.setScalar(scale);
    facing(lf.group, P.H0);
    var cl = sprite(cloudTex, '#ffe8f0', scale * 4.2, 10);
    cl.position.copy(pos).addScaledVector(UP, scale * 0.15);
    cl.scale.set(scale * 5.5, scale * 1.6, 1);
    gods.push({ lf: lf, cloud: cl, at: gods.length });
    return lf;
  }
  var AS = P.AS, sd = P.side, tc = P.toCourt;
  for (k = 0; k < 4; k++) {
    var kum = kumara();
    kum.forEach(function (g) { g.scale(0.62, 0.62, 0.62); });
    god(kum, AS.clone().addScaledVector(tc, 12).addScaledVector(sd, (k - 1.5) * 6).addScaledVector(UP, -14), 7, { count: small ? 1500 : 3000 });
  }
  god(brahma(), AS.clone().addScaledVector(UP, 4), 8, { halo: flameTex, haloColor: '#ffc080' });
  god(narada(), AS.clone().addScaledVector(sd, 15).addScaledVector(tc, 4).addScaledVector(UP, -2), 7);
  god(saraswati(), AS.clone().addScaledVector(sd, -15).addScaledVector(tc, 4).addScaledVector(UP, -2), 7, { halo: flameTex, haloColor: '#ffffff' });
  // A host of lesser gods: lights in an arc behind them.
  var devaPos = [];
  for (i = 0; i < 70; i++) {
    var da = (i / 69 - 0.5) * 2.4, dr = 50 + r() * 14;
    tmp.copy(AS).addScaledVector(sd, Math.sin(da) * dr).addScaledVector(tc, -Math.cos(da) * dr * 0.5).addScaledVector(UP, 6 + r() * 24 + Math.cos(da) * 10);
    devaPos.push(tmp.x, tmp.y, tmp.z);
  }
  var devaGeo = new THREE.BufferGeometry();
  devaGeo.setAttribute('position', new THREE.Float32BufferAttribute(devaPos, 3));
  var devas = new THREE.Points(devaGeo, new THREE.PointsMaterial(additive({ color: '#ffe8b0', size: 2.6, map: dotTex, opacity: 0 })));
  devas.visible = false;
  world.add(devas);

  // ── 15: the guardians round the sea; the pillar; the book ──────────────
  var guards = GUARDS.map(function (gd, j) {
    var lf = fig(dikpala(gd[0]), { count: small ? 2500 : 5000, size: 0.6, whirl: 2.2, halo: flameTex, haloColor: '#ffc080' });
    var b = gd[1] * Math.PI / 180, rad = 235 + (j % 3) * 14;
    lf.group.position.set(P.H0.x + Math.sin(b) * rad, -2, P.H0.z + Math.cos(b) * rad);
    lf.group.scale.setScalar(24);
    facing(lf.group, P.H0);
    lf.group.updateMatrixWorld(true);
    return { lf: lf, head: wp(lf, v([0, 2.0, 0.2])), tell: stream(small ? 30 : 50, '#ffe0a0', 0.9, { spreadA: [3, 3, 3], spreadB: [14, 10, 14], speed: 0.3, kmax: 0.5 }) };
  });
  var PILLAR_TOP = P.H0.clone().addScaledVector(UP, 420);
  var pillarU = { uAmt: { value: 0 }, uTime: { value: 0 } };
  var pillar = new THREE.Mesh(new THREE.CylinderGeometry(1.5, 1.5, 900, 24, 1, true).translate(0, 450, 0), new THREE.ShaderMaterial(additive({
    uniforms: pillarU, side: THREE.DoubleSide,
    vertexShader: 'varying float vY; varying float vF; void main(){ vY = position.y; vec4 mv = modelViewMatrix * vec4(position, 1.0);\n' +
      ' vF = abs(dot(normalize(normalMatrix * normal), normalize(-mv.xyz))); gl_Position = projectionMatrix * mv; }',
    fragmentShader: 'uniform float uAmt; uniform float uTime; varying float vY; varying float vF;\n' +
      'void main(){ float a = uAmt * (0.1 + 0.5 * pow(vF, 2.0)) * (0.75 + 0.25 * sin(vY * 0.09 - uTime * 4.0)) * smoothstep(0.0, 3.0, vY) * (1.0 - smoothstep(120.0, 900.0, vY));\n' +
      ' if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.86, 0.55) * 1.3, a);\n #include <colorspace_fragment>\n }'
  })));
  pillar.position.copy(P.H0);
  pillar.frustumCulled = false;
  pillar.renderOrder = 11;
  pillar.visible = false;
  world.add(pillar);
  var sparks = stream(small ? 160 : 300, '#fff0c0', 0.1, { spreadA: [1.2, 0, 1.2], spreadB: [2, 0, 2], speed: 0.07 });
  // The book: palm leaves fanned on a reading stand, a lamp beside it.
  var bookG = new THREE.Group(), wood = new THREE.MeshLambertMaterial({ color: '#6a3e1c' }), leafMat = new THREE.MeshLambertMaterial({ color: '#e8d49a', emissive: '#3a2a10' });
  // A low writing table: four turned legs under the board the leaves lie on.
  [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(function (q) {
    bookG.add(new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.05, 0.94, 8).translate(q[0] * 0.58, 0.47, q[1] * 0.25), wood));
  });
  var LEAVES = 4, leafRows = [];
  for (k = 0; k < LEAVES; k++) {
    var leaf = new THREE.Mesh(new THREE.BoxGeometry(1.3, 0.012, 0.13), leafMat);
    leaf.position.set(0, 0.98 + k * 0.014, -0.21 + k * 0.14);
    leaf.rotation.x = -0.08;
    bookG.add(leaf);
    leafRows.push(leaf.position.clone().add(new THREE.Vector3(0, 0.02, 0)));
  }
  bookG.add(new THREE.Mesh(new THREE.BoxGeometry(1.34, 0.03, 0.62).translate(0, 0.955, -0.0), wood));
  bookG.position.copy(P.BOOK);
  facing(bookG, SHOTS.leaf16.pos);     // the leaves run across the view
  bookG.scale.setScalar(0.001);
  bookG.visible = false;
  world.add(bookG);
  bookG.updateMatrixWorld(true);
  var lamp = sprite(flameTex, '#ffb060', 0.45);
  var lampLight = new THREE.PointLight('#ffb070', 0, 8, 1.6);
  world.add(lampLight);
  var GL = ['ज', 'य', 'ह', 'नु', 'मा', 'न', 'रा', 'म', 'दू', 'त', 'अ', 'तु', 'लि', 'त', 'ब', 'ल', 'धा', 'म', 'क', 'पी', 'स', 'वी', 'र', 'श्री'];
  var glyphTexes = GL.map(glyphTex), PER_ROW = 11, letters = [];
  for (k = 0; k < LEAVES * PER_ROW + 26; k++) {
    var gs = sprite(glyphTexes[k % GL.length], '#ffffff', 0.13, 13);
    letters.push({ s: gs, row: Math.floor(k / PER_ROW), col: k % PER_ROW, seed: r() });
  }
  var bookOrigin = new THREE.Vector3();

  // ── 16: Sugriva, the fire, the throne, the crown ───────────────────────
  var sugFig = courtFig(sugriva(), P.S0, P.R0, { halo: flameTex, haloColor: '#c0ff80' });
  var thFig = courtFig(throne(), P.T0, P.R0, { density: D * 0.6, size: 0.025 });
  var crownS = courtFig(crown(), P.S0, P.R0, { count: small ? 900 : 1600, density: 0, size: 0.02, whirl: 0.3 });
  var CROWN_REST = 1.93 * SC;
  var altar = new THREE.Group();
  altar.add(new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.22, 0.9).translate(0, 0.11, 0), new THREE.MeshLambertMaterial({ color: '#8a6a50' })));
  altar.add(new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.18, 0.6).translate(0, 0.31, 0), new THREE.MeshLambertMaterial({ color: '#9a7a5a' })));
  altar.position.copy(P.ALTAR);
  altar.visible = false;
  world.add(altar);
  var flames = [0, 1, 2].map(function (j) { var s = sprite(flameTex, '#ff9a40', 0.9); s.position.copy(P.ALTAR).add(new THREE.Vector3((j - 1) * 0.14, 0.75, 0)); return s; });
  var fireLight = new THREE.PointLight('#ff9040', 0, 14, 1.4);
  fireLight.position.copy(P.ALTAR).addScaledVector(UP, 1);
  world.add(fireLight);
  var bond = stream(small ? 70 : 130, '#ffd080', 0.08, { spreadA: [0.04, 0.04, 0.04], spreadB: [0.04, 0.04, 0.04], speed: 0.2, pow: 0.3 });
  var RAM_H = wp(ramStand, v(RAM_HAND)), SUG_H = wp(sugFig, v(SUGRIVA_HAND));

  // ── 17: Vibhishan; Lanka's crown; the ring round the world ─────────────
  var vibFig = courtFig(vibhishan(), P.S0, P.R0, { halo: flameTex, haloColor: '#b0a0ff' });
  var crownV = courtFig(crown(), P.S0, P.R0, { count: small ? 900 : 1600, density: 0, size: 0.02, whirl: 0.3 });
  var VIB_H = wp(vibFig, v(VIB_HEART));
  var vibComet = comet('#c8b8ff', 50, 10);
  var VIB_FROM = B.LANKA.clone().addScaledVector(UP, 180), vibCtl = VIB_FROM.clone().lerp(P.S0, 0.5).addScaledVector(UP, 320);
  var counsel = stream(small ? 60 : 110, '#ffe0a0', 0.07, { spreadA: [0.06, 0.06, 0.06], spreadB: [0.12, 0.12, 0.12], speed: 0.35 });
  var heartV = sprite(heartTex, '#ffd0a0', 1.5);
  heartV.position.copy(VIB_H);
  var lankaCrown = fig(crown(), { count: small ? 2500 : 5000, size: 4.2, whirl: 0.6 });
  lankaCrown.group.position.copy(P.LANKA_CROWN);
  lankaCrown.group.scale.setScalar(380);
  var lankaHalo = sprite(heartTex, '#ffd890', 900, 10);
  lankaHalo.position.copy(P.LANKA_CROWN).addScaledVector(UP, 90);
  // Word of it spreads over the sea: bands of light running out from Lanka,
  // each brightest at its leading edge.
  var ringGeo = new THREE.RingGeometry(0.7, 1, 256, 1).rotateX(-Math.PI / 2);
  var worldRings = [0, 0.22].map(function (lag) {
    var u = { uAmt: { value: 0 } };
    var m = new THREE.Mesh(ringGeo, new THREE.ShaderMaterial(additive({
      uniforms: u, side: THREE.DoubleSide,
      vertexShader: 'varying float vR; void main(){ vR = length(position.xz); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform float uAmt; varying float vR; void main(){ float a = uAmt * pow(smoothstep(0.7, 0.985, vR), 2.0) * (1.0 - smoothstep(0.985, 1.0, vR));\n' +
        ' if (a < 0.003) discard; gl_FragColor = vec4(vec3(1.0, 0.85, 0.55) * 1.4, a);\n #include <colorspace_fragment>\n }'
    })));
    m.position.set(B.LANKA.x, 2, B.LANKA.z);
    m.frustumCulled = false;
    m.renderOrder = 11;
    m.visible = false;
    world.add(m);
    return { m: m, u: u, lag: lag };
  });

  var mouthW = new THREE.Vector3(), hoodW = new THREE.Vector3(), headW = new THREE.Vector3();
  return function frame(u, time, dt, tr, camera, H) {
    var px = H / (2 * Math.tan(camera.fov * Math.PI / 360));
    function T(name) { return clamp(tr[name](u), 0, 1); }

    // ── 11 ───────────────────────────────────────────────────────────────
    var heal = smooth(0, 1, T('heal')), lie = T('lie');
    lieFig.set(lie, (1 - heal) * 0.8);
    liveFig.set(lie, heal);
    lieShared.uGlint.value = heal > 0.01 && heal < 0.99 ? lerp(-0.3, 0.6, heal) : -10;
    show(healGlow, T('rain') * lie * (0.35 + 0.25 * heal) * (0.85 + 0.15 * Math.sin(time * 4)));
    ramKn.set(T('kneel'), 1);
    lakStand.set(T('lakStand'), 1);
    // In flight: the mountain follows the curve, and he hangs under it.
    var fe = smooth(0, 1, T('flight')), hb = T('herbs');
    FLIGHT.getPointAt(fe, mountain.position);
    mountain.position.y += Math.sin(time * 0.9) * 0.8 * fe;
    FLIGHT.getTangentAt(Math.min(fe, 0.995), tmp);
    flyFig.group.rotation.set(0, lerp(Math.atan2(tmp.x, tmp.z), yawToCourt, smooth(0.75, 1, fe)), 0);
    flyFig.group.position.set(0, 0, 0);
    flyFig.group.updateMatrixWorld(true);
    flyFig.group.localToWorld(palm.copy(v(FLY_PALM)));
    flyFig.group.position.copy(mountain.position).sub(palm).addScaledVector(UP, -MOUNT_LIFT);
    flyFig.set(T('fly'), 1);
    mountain.visible = hb > 0.001;
    mountain.rotation.set(0.12, time * 0.08, Math.sin(time * 0.3) * 0.05);
    herbMat.opacity = hb * (0.75 + 0.25 * Math.sin(time * 3));
    herbHalo.material.opacity = 0.6 * hb;
    herbLight.position.copy(mountain.position);
    herbLight.intensity = 160 * hb;
    tmp.copy(mountain.position).addScaledVector(UP, -6);
    ctl.copy(tmp).lerp(LAK_MID, 0.5).addScaledVector(UP, 14);
    rain(tmp, ctl, LAK_MID, T('rain'), time, px);
    // He comes down: a streak from where he hangs to beside Ram.
    var ds = T('descend');
    flyFig.group.updateMatrixWorld(true);
    wp(flyFig, tmp2.set(0, 1.45, 0), chest);
    tmp.copy(P.H0).addScaledVector(UP, 2.6);
    ctl.copy(chest).lerp(tmp, 0.5).addScaledVector(UP, 12);
    descend(chest, ctl, tmp, ds * 1.15, ds > 0 && ds < 1 ? 1 : 0, 0.3);
    // Ram and Hanuman.
    var turn = smooth(0, 1, T('hanuTurn'));
    hanuFold.group.rotation.y = yawWest + Math.PI * turn;
    hanuFold.set(T('hanuFold'), 1);
    ramStand.set(T('ramStand'), 1);
    hugFig.set(T('hug'), 1);
    show(hugHeart, T('hugGlow') * (0.55 + 0.25 * Math.sin(time * 3)));

    // ── 12 ───────────────────────────────────────────────────────────────
    tmp.copy(HANU_HEART).addScaledVector(UP, 0.8);
    ctl.copy(RAM_H).lerp(tmp, 0.5).addScaledVector(UP, 1.6);
    praise(RAM_H, ctl, tmp, T('praise'), time, px);
    bharatFig.set(T('bharat'), 1);
    var th = T('threads'), beat = 0.75 + 0.25 * Math.sin(time * 2.6);
    ctl.copy(RAM_HEART).lerp(HANU_HEART, 0.5).addScaledVector(UP, 0.5);
    threadH(RAM_HEART, ctl, HANU_HEART, th, time, px);
    ctl.copy(RAM_HEART).lerp(BH_HEART, 0.5).addScaledVector(UP, 22);
    threadB(RAM_HEART, ctl, BH_HEART, th * T('bharat'), time, px);
    show(heartH, th * beat * 0.8);
    show(heartB, th * beat * 0.8 * T('bharat'));
    show(heartR, th * 0.6);

    // ── 13-14 ────────────────────────────────────────────────────────────
    var su = T('sheshaUp'), sg = smooth(0, 1, T('sheshaGo')), off = T('godsOff');
    shFig.group.position.copy(P.SHESHA).lerp(SH_SKY_POS, sg);
    shFig.group.position.y += lerp(-26, 0, smooth(0, 1, su)) * (1 - sg) + Math.sin(sg * Math.PI) * 30;
    shFig.group.scale.setScalar(lerp(SH_SEA, SH_SKY, sg));
    facing(shFig.group, P.H0);
    shFig.set(su, 1 - off);
    shFig.group.updateMatrixWorld(true);
    var sing = T('sing') * (1 - sg);
    MOUTHS.forEach(function (m, j) {
      var s = songRings[j];
      if (sing < 0.002) { s.visible = false; return; }
      var kk = (time * 0.7 + j * 0.37) % 1;
      wp(shFig, m, s.position);
      s.scale.setScalar(lerp(2, 15, kk) * shFig.group.scale.x / SH_SEA);
      show(s, sing * (1 - kk) * 0.8);
    });
    wp(shFig, HOOD, hoodW);
    tmp.copy(P.H0).addScaledVector(UP, 3.4);
    ctl.copy(hoodW).lerp(tmp, 0.5).addScaledVector(UP, 40);
    song(hoodW, ctl, tmp, sing, time, px);
    var gd = T('gods');
    gods.forEach(function (gg, j) {
      var a = smooth(j * 0.09, j * 0.09 + 0.45, gd);
      gg.lf.set(a, 1 - off);
      show(gg.cloud, a * (1 - off) * 0.28);
    });
    devas.visible = gd > 0.001 && off < 0.999;
    devas.material.opacity = smooth(0.3, 1, gd) * (1 - off) * (0.7 + 0.3 * Math.sin(time * 2));

    // ── 15 ───────────────────────────────────────────────────────────────
    var pl = T('pillar');
    pillar.visible = pl > 0.002;
    pillarU.uAmt.value = pl;
    pillarU.uTime.value = time;
    pillar.scale.set(1, Math.max(smooth(0, 1, pl), 0.001), 1);
    tmp.copy(P.H0).addScaledVector(UP, 1);
    sparks(tmp, tmp2.copy(P.H0).addScaledVector(UP, 150), tmp3.copy(P.H0).addScaledVector(UP, 380), pl, time, px);
    var gu = T('guards'), tell = T('tell');
    guards.forEach(function (gg, j) {
      gg.lf.set(smooth(j * 0.05, j * 0.05 + 0.6, gu), smooth(0, 0.3, gu));
      ctl.copy(gg.head).lerp(PILLAR_TOP, 0.4).addScaledVector(UP, 60);
      gg.tell(gg.head, ctl, PILLAR_TOP, tell * gu, time + j * 0.7, px);
    });
    var bk = T('book'), wr = T('write');
    bookG.visible = bk > 0.002;
    bookG.scale.setScalar(Math.max(smooth(0, 1, bk), 0.001));
    bookG.updateMatrixWorld(true);
    var lampOn = smooth(0.3, 1, bk) * (0.85 + 0.15 * Math.sin(time * 11) * Math.sin(time * 6.7));
    bookG.localToWorld(lamp.position.set(0.85, 0.95, 0.1));
    show(lamp, lampOn);
    lampLight.position.copy(lamp.position).addScaledVector(UP, 0.3);
    lampLight.intensity = 6 * lampOn;
    var full = LEAVES * PER_ROW;
    letters.forEach(function (L, j) {
      if (bk < 0.002) { L.s.visible = false; return; }
      if (j < full) {
        // Written in order along each leaf.
        var on = smooth(j / full * 0.55, j / full * 0.55 + 0.03, wr);
        var lift = smooth(0.62, 1, wr) * ((L.seed * 0.5 + time * 0.12) % 1);
        bookG.localToWorld(L.s.position.copy(leafRows[L.row]).add(tmp.set(-0.55 + L.col * 0.11, 0.06 + lift * 3.2, 0)));
        L.s.position.x += Math.sin(time + L.seed * 20) * 0.2 * lift;
        show(L.s, on * bk * (1 - lift));
      } else {
        // Then more than the leaves can hold: letters spill over and rise.
        var sp = smooth(0.55, 0.7, wr), kk2 = (time * 0.16 + L.seed) % 1;
        bookG.localToWorld(L.s.position.set(-0.55 + L.seed * 1.1, 1.1 + kk2 * 3.6, 0.2 + Math.sin(L.seed * 30) * 0.3));
        L.s.position.x += Math.sin(time * 0.8 + L.seed * 30) * 0.25 * kk2;
        show(L.s, sp * bk * Math.sin(Math.PI * kk2) * 0.9);
      }
    });

    // ── 16 ───────────────────────────────────────────────────────────────
    var sgv = T('sugriva');
    sugFig.set(sgv, 1);
    hanuJoin.set(T('join'), 1);
    var ag = T('agni'), flick = 0.85 + 0.15 * Math.sin(time * 11) * Math.sin(time * 6.7);
    altar.visible = ag > 0.002;
    flames.forEach(function (s, j) { show(s, ag * flick * (0.8 + 0.2 * Math.sin(time * 9 + j * 2))); s.scale.set(0.7 + j % 2 * 0.25, (1.0 + 0.2 * Math.sin(time * 7 + j)) * ag, 1); });
    fireLight.intensity = 30 * ag * flick;
    ctl.copy(RAM_H).lerp(SUG_H, 0.5).addScaledVector(UP, 1.4);
    bond(RAM_H, ctl, SUG_H, T('bond'), time, px);
    thFig.set(T('throne'), sgv);
    var cs = smooth(0, 1, T('crownS'));
    crownS.group.position.copy(P.S0).addScaledVector(UP, CROWN_REST + (1 - cs) * 3.5);
    crownS.group.rotation.y = sugFig.group.rotation.y + (1 - cs) * 3;
    crownS.set(smooth(0, 0.4, T('crownS')), sgv);

    // ── 17 ───────────────────────────────────────────────────────────────
    var vf = T('vibFly');
    tmp.copy(P.S0).addScaledVector(UP, 3);
    vibComet(VIB_FROM, vibCtl, tmp, vf * 1.2, vf > 0 && vf < 1 ? 1 : 0, 0.3);
    var vb = T('vib');
    vibFig.set(vb, 1);
    wp(hanuFold, tmp2.set(0, 1.84, 0.16), headW);
    ctl.copy(headW).lerp(VIB_H, 0.5).addScaledVector(UP, 0.5);
    counsel(headW, ctl, VIB_H, T('counsel'), time, px);
    show(heartV, T('vibHeart') * vb * (0.7 + 0.2 * Math.sin(time * 2.6)));
    var cv = smooth(0, 1, T('crownV'));
    crownV.group.position.copy(P.S0).addScaledVector(UP, CROWN_REST + (1 - cv) * 3.5);
    crownV.group.rotation.y = vibFig.group.rotation.y + (1 - cv) * 3;
    crownV.set(smooth(0, 0.4, T('crownV')), vb);
    var lc = T('lankaCrown');
    lankaCrown.set(lc, 1);
    lankaCrown.group.rotation.y = time * 0.15;
    show(lankaHalo, lc * 0.35);
    var wd = T('world');
    worldRings.forEach(function (w) {
      var k = clamp((wd - w.lag) / (1 - 0.22), 0, 1);
      w.m.visible = k > 0.001 && k < 0.999;
      w.m.scale.setScalar(lerp(60, 4200, smooth(0, 1, k)));
      w.u.uAmt.value = Math.sin(Math.PI * k) * 0.8;
    });

    cast.update(time, camera, H);
  };
}
