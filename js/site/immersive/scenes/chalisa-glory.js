/*
 * "Hanuman Chalisa", chaupais 27 to 32 (panels 28 to 33): Hanuman's glory
 * and his gifts, on the open sea in the morning on the way home. The camera
 * turns a little further from the sun towards the shore with each verse.
 *
 * 27 सब पर राम तपस्वी राजा: Ram, vast, seated in the sky over the sea: an
 *    ascetic with his hair knotted up, yet a king under a royal parasol.
 *    तिन के काज सकल तुम साजा: Hanuman leaps up a stair of Ram's works (the ring
 *    for Sita, the mountain of herbs, Lanka's fire, a bridge stone marked
 *    राम), each lighting as he passes; then all of them rise with him to
 *    Ram's lotus.
 * 28 और मनोरथ जो कोई लावै: floating lamps, people's wishes, drift over the
 *    water to Hanuman on his lotus, and each sends its flame up to him.
 *    सोइ अमित जीवन फल पावै: a tree of light grows behind him, heavy with golden
 *    fruit beyond counting, and the fruit falls to every lamp.
 * 29 चारों जुग परताप तुम्हारा: the sky dims; a wheel of the four ages (सत्य,
 *    त्रेता, द्वापर, कलि) lights quarter by quarter round Hanuman, his banner
 *    at its hub. है परसिद्ध जगत उजियारा: his light runs out over the sea to
 *    the horizon, a lamp kindling wherever it passes, and the morning
 *    comes back.
 * 30 साधु संत के तुम रखवारे: sages sit at their fire on a rock in the sea,
 *    Hanuman standing over them and a ring of light round the rock. असुर
 *    निकंदन राम दुलारे: asuras rise from the sea behind; he turns and each
 *    bursts into embers; Ram appears above him and showers him with petals.
 * 31 अष्ट सिद्धि नौ निधि के दाता: eight lamps and then nine jewels kindle in
 *    rings round Hanuman, his hand raised in blessing, and send their light
 *    out to us. अस बर दीन जानकी माता: Sita appears above him, her blessing
 *    comes down to him, and the rings blaze.
 * 32 राम रसायन तुम्हरे पासा: Hanuman kneels with a golden kalash, and राम
 *    rises from it in a spiral of light. सदा रहो रघुपति के दासा: Ram stands
 *    before him, and the name settles into a ring turning round them both.
 *
 * chalisa.js keeps the sky and the sea; `dusk` here dims the sky (as the
 * eclipse does) and brings out the stars.
 */
import { THREE, softSprite, waveHeight, merge } from '../kit.js';
import { additive, stage, canvasTex, starTex, ringTex, raysTex, glyphTex, wordTex } from './chalisa-kit.js';
import { hanuman, hanumanBody, hanumanArm, hanumanLeap, hanumanKneel, KNEEL_HANDS, BANNER_WAVE, HANU_BLESS, ram,
         ramTapasvi, RAM_SEATED_HEAD, sitaBless, SITA_BLESS, rishi, asura, ASURA_EYES, lotus, ball, tube, samplePoints } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);

// ── Where things stand ──────────────────────────────────────────────────
// All six verses are staged round one point on the sea, past where the
// boat sailed; each looks out on its own bearing (degrees, 0 towards the
// shore), turning from the sun (189) towards home.
var STAGE = new THREE.Vector3(-20, 0, -1600);
var FACING = [250, 275, 300, 322, 345, 368];
var RAM_Z = 380, RAM_Y = 50, RAM_SC = 70;                          // 27: Ram over the sea
var WORKS = [[-8, 2.0, 30], [-3, 2.3, 31], [2, 2.6, 32], [7, 2.9, 33]];   // a row beneath him
var WHEEL = [0, 19, 62], WHEEL_R = 14;                             // 29: the wheel of ages
var AGES = ['सत्य', 'त्रेता', 'द्वापर', 'कलि'], AGE_COL = ['#ffd870', '#eef2ff', '#ffa060', '#a8bce0'];
var ISLE_Z = 22, ASURAS = [[-8, 31], [-4.8, 37], [-1.2, 36], [1.8, 33]];   // 30
var GEMS = ['#ff3048', '#fff4f0', '#ff7a4a', '#30e070', '#ffd640', '#d8f0ff', '#3a6aff', '#ffa040', '#b8e070'];
var NAAM = 26;                                                     // 32: glyphs of the name

// A frame per verse: F out along its bearing, R to its right; L(x, y, z) is
// x to the right, y up, z out from the stage.
function frames() {
  return FACING.map(function (deg) {
    var a = deg * Math.PI / 180, F = new THREE.Vector3(Math.sin(a), 0, Math.cos(a)), R = new THREE.Vector3(-F.z, 0, F.x);
    return {
      F: F, R: R,
      // Turned to face back along F, towards us.
      face: Math.atan2(-F.x, -F.z),
      L: function (x, y, z) { return STAGE.clone().addScaledVector(R, x).addScaledVector(UP, y).addScaledVector(F, z); }
    };
  });
}

// ── Shots ───────────────────────────────────────────────────────────────
export function shots(C) {
  var A = frames(), a = A[0], b = A[1], c = A[2], d = A[3], e = A[4], f = A[5];
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  var ramC = a.L(0, RAM_Y + 0.8 * RAM_SC, RAM_Z);
  return {
    king28: shot(a.L(0, 4.5, 0), ramC, 0.42, 0.15, a.L(0, 5, -14), ramC, 0.27),
    // From higher up, so he stands against the sea, not the bright sky.
    wish29: shot(b.L(0, 7.5, 0), b.L(-1.2, 4.2, 19), -0.5, 0.05, b.L(0, 8, -8), b.L(-1.2, 4.6, 19), 0.33),
    ages30: shot(c.L(0, 4, 0), c.L(WHEEL[0], WHEEL[1], WHEEL[2]), 0.42, 0.18, c.L(0, 4.5, -22), c.L(WHEEL[0], WHEEL[1], WHEEL[2]), 0.3),
    sages31: shot(d.L(0, 7, 2.5), d.L(0, 2.2, ISLE_Z + 3), -0.55, -0.15, d.L(0.5, 7, -2), d.L(0, 3, ISLE_Z + 3), 0.38),
    boon32: shot(e.L(0, 6.5, 2), e.L(0, 3.4, 18), 0.45, -0.05, e.L(-0.5, 7, -6), e.L(0, 5, 22), 0.31),
    dasa33: shot(f.L(0, 6.6, -1), f.L(0, 2.6, 15), -0.58, -0.02, f.L(0.3, 5.8, 2), f.L(0, 2.8, 15), 0.36)
  };
}

// ── Tracks ──────────────────────────────────────────────────────────────
export function tracks(S, E, END) {
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  var a = S(28), b = S(29), c = S(30), d = S(31), e = S(32), f = S(33), g = S(34), o = {};
  // The shots: the first takes over from the boat sailing off, the last
  // hands back to the flight path.
  var seq = [['king28', a - 0.1, a + 0.35], ['wish29', b - 0.15, b + 0.3], ['ages30', c - 0.15, c + 0.3], ['sages31', d - 0.15, d + 0.3],
             ['boon32', e - 0.15, e + 0.3], ['dasa33', f - 0.15, f + 0.3], ['', g - 0.1, g + 0.35]];
  for (var i = 0; i < seq.length - 1; i++) o['shot_' + seq[i][0]] = bump(seq[i][1], seq[i][2], seq[i + 1][1], seq[i + 1][2]);
  // 27: Ram over all; the works, the leap, the offering.
  o.ramSky = bump(a - 0.1, a + 0.4, b - 0.1, b + 0.25);
  o.works = bump(a + 0.2, a + 0.5, b - 0.1, b + 0.2);
  o.leap28 = up(a + 0.55, a + 1.25);
  o.leapOn = bump(a + 0.5, a + 0.6, a + 1.2, a + 1.35);
  o.offer28 = up(a + 1.02, a + 1.32);
  // 28: the wishes; the tree and its fruit.
  o.hanu29 = bump(b - 0.1, b + 0.3, c - 0.1, c + 0.2);
  o.diyas = bump(b - 0.1, b + 0.15, c - 0.1, c + 0.2);
  o.wishes = up(b - 0.05, b + 0.9);
  o.tree = up(b + 0.6, b + 1.0);
  o.treeOn = bump(b + 0.55, b + 0.6, c - 0.1, c + 0.2);
  o.fruit = up(b + 0.85, b + 1.2);
  o.fall = up(b + 1.0, b + 1.38);
  // 29: the dusk, the wheel of ages, the light over the world.
  o.dusk = bump(c - 0.15, c + 0.25, c + 0.72, c + 1.05);
  o.hub = bump(c - 0.05, c + 0.35, d - 0.1, d + 0.2);
  o.wheel = bump(c + 0.05, c + 0.2, d - 0.1, d + 0.2);
  o.circuit = up(c + 0.1, c + 0.62);
  o.flare = bump(c + 0.62, c + 0.72, c + 0.8, c + 1.0);
  o.spread = up(c + 0.68, c + 1.3);
  o.seaLamps = bump(c + 0.66, c + 0.7, d - 0.05, d + 0.25);
  // 30: the sages and their guard; the asuras; Ram's love.
  o.isle = bump(d - 0.15, d + 0.2, e - 0.1, e + 0.2);
  o.sages = bump(d - 0.05, d + 0.35, e - 0.1, e + 0.2);
  o.guard31 = bump(d + 0.05, d + 0.45, e - 0.1, e + 0.2);
  o.ward = bump(d + 0.25, d + 0.5, e - 0.1, e + 0.2);
  o.rise31 = up(d + 0.5, d + 0.72);
  o.charge = up(d + 0.68, d + 0.95);
  o.turn31 = bump(d + 0.55, d + 0.72, d + 1.1, d + 1.28);
  for (i = 0; i < ASURAS.length; i++) o['smite' + i] = up(d + 0.8 + i * 0.08, d + 0.92 + i * 0.08);
  o.beloved = bump(d + 1.0, d + 1.3, e - 0.1, e + 0.2);
  o.shower = up(d + 1.08, d + 1.55);
  // 31: the eight and the nine; the gifts; Sita's boon.
  o.hanu32 = bump(e - 0.1, e + 0.3, f - 0.1, f + 0.2);
  o.siddhi = up(e + 0.05, e + 0.4);
  o.nidhi = up(e + 0.3, e + 0.62);
  o.giving = up(e + 0.45, e + 0.85);
  o.mother = bump(e + 0.62, e + 0.98, f - 0.1, f + 0.2);
  o.boon = up(e + 0.95, e + 1.18);
  o.blaze32 = up(e + 1.12, e + 1.3);
  // 32: the kalash and the name; Ram; the ring of the name.
  o.hanu33 = bump(f - 0.1, f + 0.3, g + 0.2, g + 0.5);
  o.naam = up(f + 0.12, f + 0.6);
  o.lord = bump(f + 0.62, f + 0.98, g + 0.2, g + 0.5);
  o.circle33 = up(f + 0.78, f + 1.15);
  return o;
}

// ── Textures ────────────────────────────────────────────────────────────
// A bridge stone's face: rough grey with राम cut into it in gold.
function stoneTex() {
  var t = canvasTex(256, function () {});
  function draw() {
    var x = t.image.getContext('2d');
    x.clearRect(0, 0, 256, 256);
    x.fillStyle = '#8a8478';
    x.beginPath(); x.ellipse(128, 128, 122, 86, 0, 0, Math.PI * 2); x.fill();
    for (var k = 0; k < 140; k++) {
      x.fillStyle = 'rgba(' + (k % 2 ? '60,56,50' : '170,164,150') + ',0.25)';
      x.beginPath(); x.arc(20 + Math.random() * 216, 50 + Math.random() * 156, 2 + Math.random() * 6, 0, Math.PI * 2); x.fill();
    }
    x.font = '700 92px "Noto Serif Devanagari", "Kohinoor Devanagari", "Mangal", serif';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.shadowColor = 'rgba(255,170,60,1)'; x.shadowBlur = 18;
    x.fillStyle = '#ffe2a0';
    x.fillText('राम', 128, 140);
    t.needsUpdate = true;
  }
  draw();
  if (document.fonts && document.fonts.load) document.fonts.load('700 92px "Noto Serif Devanagari"', 'राम').then(draw, function () {});
  return t;
}
// A falling petal: a pink-gold teardrop.
function petalTex() {
  return canvasTex(64, function (x) {
    var g = x.createRadialGradient(32, 36, 2, 32, 32, 28);
    g.addColorStop(0, 'rgba(255,240,210,1)'); g.addColorStop(0.5, 'rgba(255,140,170,0.95)'); g.addColorStop(1, 'rgba(255,120,150,0)');
    x.fillStyle = g;
    x.beginPath(); x.ellipse(32, 32, 14, 24, 0.5, 0, Math.PI * 2); x.fill();
  });
}

// ── The wish-granting tree ──────────────────────────────────────────────
// A trunk that forks and forks again, a cluster of leaves at every tip
// (returned with the parts, for the fruit). In metres, its base at 0.
function wishTree(r) {
  var parts = [], tips = [], T = '#f0b868', Lf = '#c8f088';
  function branch(a, dir, len, rad, depth) {
    var b = a.clone().addScaledVector(dir, len);
    var mid = a.clone().lerp(b, 0.5).add(new THREE.Vector3((r() - 0.5) * 0.3 * len, 0, (r() - 0.5) * 0.3 * len));
    parts.push(tube([a, mid, b], rad, rad * 0.62, T));
    if (depth === 0) {
      var lr = 0.75 + r() * 0.4;
      parts.push(ball(b, lr, Lf, [1.25, 0.8, 1.25]));
      tips.push({ p: b, r: lr });
      return;
    }
    var n = depth === 2 ? 4 : 3;
    for (var i = 0; i < n; i++) {
      var az = (i / n + r() * 0.2) * Math.PI * 2, out = 0.7 + r() * 0.3;
      var d = new THREE.Vector3(Math.cos(az) * out, 1, Math.sin(az) * out).normalize().lerp(dir, 0.25).normalize();
      branch(b, d, len * 0.7, rad * 0.62, depth - 1);
    }
  }
  branch(new THREE.Vector3(0, 0, 0), UP, 4.0, 0.42, 2);
  return { parts: parts, tips: tips };
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, r, small, flameTex, SHOTS, SWELL }
export function build(B) {
  var world = B.world, r = B.r, small = B.small, SHOTS = B.SHOTS;
  var A = frames(), cast = stage(world, r), fig = cast.fig, comet = cast.comet;
  var tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3(), tmp3 = new THREE.Vector3(), ctl = new THREE.Vector3(), k, i;
  var dpr = Math.min(window.devicePixelRatio || 1, 2);
  function v(a) { return new THREE.Vector3().fromArray(a); }
  function sprite(map, color, scale, order, parent) {
    var s = new THREE.Sprite(new THREE.SpriteMaterial(additive({ map: map, color: color, opacity: 0 })));
    s.scale.setScalar(scale);
    s.renderOrder = order || 12;
    s.visible = false;
    (parent || world).add(s);
    return s;
  }
  function show(s, a) { s.visible = a > 0.002; s.material.opacity = a; }
  function basic(color, o) { return new THREE.MeshBasicMaterial(Object.assign({ color: color, transparent: true, opacity: 0 }, o || {})); }
  var warm = softSprite('rgba(255,225,160,1)', 'rgba(255,140,40,0)'), dot = cast.dotTex;
  var glint = starTex(), rings = ringTex(), rays = raysTex();
  var dim = new THREE.Color(), bright = new THREE.Color();

  // ── 27: Ram over all, and his works ───────────────────────────────────
  var a28 = A[0];
  var ramParts = ramTapasvi().concat(lotus(0.95, 0.24).map(function (g) { return g.translate(0, -0.2, 0); }));
  var ramK = fig(ramParts, { count: small ? 7000 : 12000, size: 0.016, scaleSize: true, whirl: 1.8, center: [0, 0.8, 0] });
  ramK.group.position.copy(a28.L(0, RAM_Y, RAM_Z));
  ramK.group.rotation.y = a28.face;
  ramK.group.scale.setScalar(RAM_SC);
  ramK.group.updateMatrixWorld(true);
  var ramHead = ramK.group.localToWorld(v(RAM_SEATED_HEAD)), lotusAt = a28.L(0, RAM_Y - 0.05 * RAM_SC, RAM_Z - 4);
  // His colour kept (so many points would add up to white), a halo behind
  // his head.
  ramK.uniforms.uTint.value.setRGB(0.62, 0.72, 0.95);
  var aureole = sprite(rings, '#ffe6b0', RAM_SC * 0.62, 10), aureoleGlow = sprite(warm, '#ffd890', RAM_SC * 1.2, 10);
  aureole.position.copy(ramHead).addScaledVector(a28.F, 3);
  aureoleGlow.position.copy(aureole.position);
  var bloom = sprite(warm, '#fff0c8', 60, 13), bloomRing = sprite(rings, '#ffe0a0', 30, 13);
  bloom.position.copy(lotusAt);
  bloomRing.position.copy(lotusAt);

  // The works: each a small thing, dim until he reaches it.
  var stoneMap = stoneTex();
  function emblem(kind, g) {
    var parts = [];
    if (kind === 0) {
      // Ram's ring, carried to Sita.
      var band = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.075, 12, 40), basic('#ffffff'));
      band.position.y = 0.5;
      var gem = new THREE.Mesh(new THREE.SphereGeometry(0.1, 12, 8), basic('#ffffff'));
      gem.position.set(0, 0.88, 0);
      g.add(band, gem);
      parts.push({ m: band, dim: '#6a6458', lit: '#ffd870' }, { m: gem, dim: '#5a4a50', lit: '#ff5a7a' });
    } else if (kind === 1) {
      // The mountain of herbs.
      var hill = new THREE.Mesh(new THREE.ConeGeometry(0.55, 0.9, 7).translate(0, 0.45, 0), basic('#ffffff'));
      g.add(hill);
      parts.push({ m: hill, dim: '#4a4a44', lit: '#8ab858' });
      for (var j = 0; j < 7; j++) {
        var hb = sprite(dot, '#b0ff90', 0.22, 13, g), ha = j * 2.4;
        hb.position.set(Math.cos(ha) * 0.28 * (1 - j / 9), 0.2 + j * 0.09, Math.sin(ha) * 0.28 * (1 - j / 9) + 0.12);
        parts.push({ s: hb, lit: 1 });
      }
    } else if (kind === 2) {
      // Lanka's fire.
      var ember = sprite(B.flameTex, '#ff7a2a', 0.9, 13, g), core = sprite(B.flameTex, '#ffe0a0', 0.55, 14, g);
      ember.position.y = 0.45;
      core.position.y = 0.36;
      parts.push({ s: ember, flame: 1 }, { s: core, flame: 0.7 });
    } else {
      // A stone of the bridge, Ram's name on it.
      var block = new THREE.Mesh(new THREE.SphereGeometry(0.5, 16, 10).scale(1.1, 0.62, 0.5).translate(0, 0.42, 0), basic('#ffffff'));
      var face = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.7), basic('#ffffff', { map: stoneMap, depthWrite: false }));
      face.position.set(0, 0.42, 0.26);
      g.add(block, face);
      parts.push({ m: block, dim: '#5a5650', lit: '#b8ae98' }, { m: face, dim: '#7a7468', lit: '#ffffff' });
    }
    return parts;
  }
  var works = WORKS.map(function (w, j) {
    var g = new THREE.Group(), s = 3.0;
    g.position.copy(a28.L(w[0], w[1], w[2]));
    g.rotation.y = a28.face;
    g.scale.setScalar(s);
    g.visible = false;
    world.add(g);
    var glow = sprite(warm, '#ffc060', 2.4, 11, g), pulse = sprite(rings, '#ffe8b0', 1, 13, g);
    glow.position.y = pulse.position.y = 0.5;
    return { g: g, s: s, base: g.position.clone(), glow: glow, pulse: pulse, parts: emblem(j, g),
             rise: comet('#ffe8b0', small ? 50 : 80, 10) };
  });
  // His way: a hop from one work to the next along the row, then up to
  // Ram's lotus. The works are every other point, from the second.
  var way = [a28.L(-14, 5, 28)];
  works.forEach(function (w, j) {
    way.push(w.base.clone().addScaledVector(UP, w.s * 0.5));
    if (j < works.length - 1) way.push(w.base.clone().lerp(works[j + 1].base, 0.5).addScaledVector(UP, w.s * 0.5 + 2.2));
  });
  way.push(a28.L(6, 18, 110), lotusAt);
  var leapWay = new THREE.CatmullRomCurve3(way, false, 'centripetal');
  var leaper = fig(hanumanLeap(), { count: small ? 4000 : 8000, size: 0.018, whirl: 1.2, halo: B.flameTex, haloColor: '#ffb050' });
  leaper.group.scale.setScalar(1.3);
  leaper.group.rotation.order = 'YXZ';

  // ── 28: wishes on the water; the tree and its fruit ───────────────────
  // He stands on his lotus with the tree behind him, a little to his right
  // (our left), clear of the verse.
  var b29 = A[1], HZ = 18, HB = b29.L(0, 0.35, HZ), TREE_AT = b29.L(-2.2, 0, HZ + 4.5);
  var hanu29 = fig(hanuman(), { count: small ? 4500 : 9000, size: 0.02, whirl: 1.4, halo: B.flameTex, haloColor: '#ffb050' });
  hanu29.group.position.copy(HB);
  hanu29.group.rotation.y = b29.face;
  hanu29.group.scale.setScalar(1.9);
  var lotus29 = fig(lotus(0.9, 0.3), { count: small ? 1500 : 3000, size: 0.02, whirl: 1 });
  lotus29.group.position.copy(HB).addScaledVector(UP, -0.38);
  lotus29.group.scale.setScalar(1.8);
  var heart29 = HB.clone().addScaledVector(UP, 1.45 * 1.9).addScaledVector(b29.F, -0.3);
  var treeShape = wishTree(r);
  var tree = fig(treeShape.parts, { count: small ? 6000 : 11000, size: 0.06, whirl: 2.5 });
  tree.uniforms.uTint.value.setRGB(0.55, 0.75, 0.45);
  tree.group.position.copy(TREE_AT);
  tree.group.rotation.y = b29.face;
  tree.group.updateMatrixWorld(true);
  // The diyas: a clay bowl and its flame, wherever they float from, round
  // his lotus at the last.
  var NDIYA = small ? 24 : 34, diyas = [];
  var bowlGeo = new THREE.SphereGeometry(1, 12, 6, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2).scale(0.2, 0.1, 0.2);
  var bowlMat = new THREE.MeshLambertMaterial({ color: '#b0582a', emissive: '#3a1406', transparent: true, opacity: 0 });
  for (k = 0; k < NDIYA; k++) {
    var bowl = new THREE.Mesh(bowlGeo, bowlMat);
    bowl.visible = false;
    world.add(bowl);
    var fx = -13 + r() * 27, fz = 9 + r() * 22;
    if (Math.abs(fx) < 3.5 && fz > 15) fx += fx < 0 ? -4 : 4;
    var ea = (k / NDIYA) * Math.PI * 2 + r() * 0.3, er = 2.4 + r() * 2.6;
    diyas.push({
      bowl: bowl, flame: sprite(B.flameTex, '#ffd27a', 0.32, 13), glow: sprite(warm, '#ffb050', 1.1, 12),
      from: b29.L(fx, 0, fz), to: b29.L(Math.sin(ea) * er, 0, HZ - Math.cos(ea) * er * 0.8),
      at: r() * 0.8, spark: comet('#ffe0a0', small ? 16 : 24, 4), pos: new THREE.Vector3(), seed: r() * 10
    });
  }
  // The fruit: in the leaves at every tip; the first few fall, one to each
  // diya.
  var NFRUIT = small ? 160 : 280, fPos = new Float32Array(NFRUIT * 3), fTo = new Float32Array(NFRUIT * 3), fSeed = new Float32Array(NFRUIT * 2);
  for (k = 0; k < NFRUIT; k++) {
    var tip = treeShape.tips[k % treeShape.tips.length], dir = new THREE.Vector3(r() - 0.5, r() * 0.8 - 0.3, r() - 0.5).normalize();
    var fp = tip.p.clone().add(dir.multiply(new THREE.Vector3(1.25, 0.8, 1.25)).multiplyScalar(tip.r * (0.85 + r() * 0.2)));
    tree.group.localToWorld(fp);
    fPos.set([fp.x, fp.y, fp.z], k * 3);
    fSeed[k * 2] = r();
    fSeed[k * 2 + 1] = k < NDIYA ? 1 : 0;
  }
  var fGeo = new THREE.BufferGeometry();
  fGeo.setAttribute('position', new THREE.BufferAttribute(fPos, 3));
  fGeo.setAttribute('aTo', new THREE.BufferAttribute(fTo, 3));
  fGeo.setAttribute('aSeed', new THREE.BufferAttribute(fSeed, 2));
  var fU = { uPop: { value: 0 }, uFall: { value: 0 }, uA: { value: 0 }, uTime: { value: 0 }, uScale: { value: 800 }, map: { value: warm } };
  var fruits = new THREE.Points(fGeo, new THREE.ShaderMaterial(additive({
    uniforms: fU,
    vertexShader: 'uniform float uPop; uniform float uFall; uniform float uA; uniform float uTime; uniform float uScale;\n' +
      'attribute vec3 aTo; attribute vec2 aSeed; varying float vA;\n' +
      'void main(){ float on = smoothstep(aSeed.x * 0.75, aSeed.x * 0.75 + 0.25, uPop);\n' +
      ' float f = aSeed.y * smoothstep(aSeed.x * 0.4, aSeed.x * 0.4 + 0.6, uFall);\n' +
      ' vec3 p = mix(position, aTo, f) + vec3(0.0, sin(3.14159 * f) * 1.2 + sin(uTime * 1.3 + aSeed.x * 30.0) * 0.04, 0.0);\n' +
      ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' vA = uA * on * (1.0 - aSeed.y * smoothstep(0.92, 1.0, f)) * (0.8 + 0.2 * sin(uTime * 3.0 + aSeed.x * 50.0));\n' +
      ' gl_PointSize = max(0.42 * (0.6 + on * 0.4) * uScale / -mv.z, 2.0); }',
    fragmentShader: 'uniform sampler2D map; varying float vA;\n' +
      'void main(){ vec4 t = texture2D(map, gl_PointCoord); float a = t.a * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(vec3(1.0, 0.62, 0.16) * 1.5, a);\n #include <colorspace_fragment>\n }'
  })));
  fruits.frustumCulled = false;
  fruits.visible = false;
  fruits.renderOrder = 13;
  world.add(fruits);
  // Each falls to where its diya will be.
  diyas.forEach(function (dy, j) { fTo.set([dy.to.x, 0.45, dy.to.z], j * 3); });

  // ── 29: the wheel of the four ages; light over the world ──────────────
  var c30 = A[2], WC = c30.L(WHEEL[0], WHEEL[1], WHEEL[2]);
  var wheel = new THREE.Group();
  wheel.position.copy(WC);
  wheel.rotation.y = c30.face;
  wheel.visible = false;
  world.add(wheel);
  var GAP = 0.14;
  function arcMat(color, wide) {
    return new THREE.ShaderMaterial(additive({
      uniforms: { uCol: { value: new THREE.Color(color) }, uP: { value: 0 }, uA: { value: 0 }, uTime: { value: 0 } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform vec3 uCol; uniform float uP; uniform float uA; uniform float uTime; varying vec2 vUv;\n' +
        'void main(){ float edge = 1.0 - uP; float on = smoothstep(edge - 0.01, edge + 0.01, vUv.x) * step(0.001, uP);\n' +
        ' float head = exp(-pow((vUv.x - edge) * 14.0, 2.0)) * step(0.001, uP) * (1.0 - step(0.999, uP));\n' +
        ' float a = (on * (0.8 + 0.2 * sin(uTime * 2.0 + vUv.x * 9.0)) + head) * uA * ' + (wide ? '0.22' : '1.0') + ';\n' +
        ' if (a < 0.004) discard; gl_FragColor = vec4(uCol * (1.1 + head), a);\n #include <colorspace_fragment>\n }'
    }));
  }
  var arcs = AGE_COL.map(function (col, j) {
    var len = Math.PI / 2 - GAP, start = -j * Math.PI / 2 + GAP / 2;
    var line = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R, 0.34, 8, 72, len), arcMat(col)),
        haze = new THREE.Mesh(new THREE.TorusGeometry(WHEEL_R, 1.3, 8, 72, len), arcMat(col, true));
    line.rotation.z = haze.rotation.z = start;
    wheel.add(line, haze);
    var mid = start + len / 2, lab = sprite(wordTex(AGES[j], 256, 128, 78), col, 1, 14, wheel);
    lab.scale.set(7.2, 3.6, 1);
    lab.position.set(Math.cos(mid) * (WHEEL_R + 4.2), Math.sin(mid) * (WHEEL_R + 4.2), 0);
    return { line: line, haze: haze, lab: lab };
  });
  var spokeMat = new THREE.MeshBasicMaterial(additive({ color: '#ffd890', opacity: 0 }));
  for (k = 0; k < 8; k++) {
    var sp = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, WHEEL_R - 3.4, 6).translate(0, 3.4 + (WHEEL_R - 3.4) / 2, 0), spokeMat);
    sp.rotation.z = k * Math.PI / 4;
    wheel.add(sp);
  }
  var hubRing = new THREE.Mesh(new THREE.TorusGeometry(3.2, 0.12, 6, 48), spokeMat);
  wheel.add(hubRing);
  var runner = sprite(glint, '#fff4d0', 4.5, 15, wheel), runGlow = sprite(warm, '#ffd080', 7, 14, wheel);
  var hubFig = fig(hanumanBody().concat(hanumanArm('banner'), hanumanArm('mace')),
                   { count: small ? 5000 : 10000, size: 0.045, whirl: 1.6, bend: BANNER_WAVE, halo: B.flameTex, haloColor: '#ffb050' });
  hubFig.group.position.copy(WC).addScaledVector(UP, -1.15 * 2.4);
  hubFig.group.rotation.y = c30.face;
  hubFig.group.scale.setScalar(2.4);
  var hubGlow = sprite(warm, '#ffd890', 12, 10), flareRays = sprite(rays, '#fff0c8', 30, 15);
  hubGlow.position.copy(WC);
  flareRays.position.copy(WC);
  // The light running out over the sea, and the lamps it kindles.
  var SEA_C = c30.L(WHEEL[0], 0.6, WHEEL[2]);
  var wave = new THREE.Mesh(new THREE.RingGeometry(0.985, 1, 160).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial(additive({ color: '#ffe0a0', opacity: 0 })));
  wave.position.copy(SEA_C);
  wave.visible = false;
  world.add(wave);
  var NLAMP = small ? 1600 : 3200, lPos = new Float32Array(NLAMP * 3), lInfo = new Float32Array(NLAMP * 2);
  for (k = 0; k < NLAMP; k++) {
    var la = r() * Math.PI * 2, ld = 8 + 2400 * Math.pow(r(), 2.2);
    lPos.set([SEA_C.x + Math.cos(la) * ld, 0.9, SEA_C.z + Math.sin(la) * ld], k * 3);
    lInfo[k * 2] = ld;
    lInfo[k * 2 + 1] = r();
  }
  var lGeo = new THREE.BufferGeometry();
  lGeo.setAttribute('position', new THREE.BufferAttribute(lPos, 3));
  lGeo.setAttribute('aInfo', new THREE.BufferAttribute(lInfo, 2));
  var lU = { uR: { value: 0 }, uA: { value: 0 }, uTime: { value: 0 }, uPx: { value: dpr }, map: { value: warm } };
  var seaLamps = new THREE.Points(lGeo, new THREE.ShaderMaterial(additive({
    uniforms: lU,
    vertexShader: 'uniform float uR; uniform float uA; uniform float uTime; uniform float uPx; attribute vec2 aInfo; varying float vA;\n' +
      'void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' float d = uR - aInfo.x, lit = smoothstep(0.0, 30.0, d), fl = exp(-pow(d / 22.0, 2.0)) * step(0.0, d);\n' +
      ' vA = uA * (lit * (0.6 + 0.4 * sin(uTime * 3.0 + aInfo.y * 60.0)) + fl);\n' +
      ' gl_PointSize = (clamp(60.0 / -mv.z, 2.2, 9.0) + fl * 3.0) * uPx; }',
    fragmentShader: 'uniform sampler2D map; varying float vA;\n' +
      'void main(){ float a = texture2D(map, gl_PointCoord).a * vA; if (a < 0.01) discard;\n' +
      ' gl_FragColor = vec4(1.0, 0.82, 0.48, a);\n #include <colorspace_fragment>\n }'
  })));
  seaLamps.frustumCulled = false;
  seaLamps.visible = false;
  seaLamps.renderOrder = 12;
  world.add(seaLamps);

  // ── 30: the sages, their guard, the asuras, Ram's love ────────────────
  var d31 = A[3], ISLE = d31.L(0, 0, ISLE_Z);
  var rockGeo = new THREE.SphereGeometry(3.3, 28, 12), rp = rockGeo.attributes.position;
  for (k = 0; k < rp.count; k++) {
    tmp.fromBufferAttribute(rp, k);
    var bumpy = 1 + Math.sin(tmp.x * 2.1 + tmp.z * 1.3) * 0.06 + Math.sin(tmp.z * 3.7 - tmp.x) * 0.04;
    rp.setXYZ(k, tmp.x * bumpy, tmp.y * bumpy, tmp.z * bumpy);
  }
  rockGeo.scale(1, 0.3, 0.85).computeVertexNormals();
  var rock = new THREE.Mesh(rockGeo, new THREE.MeshLambertMaterial({ color: '#6e6254', emissive: '#1c140c', transparent: true, opacity: 0 }));
  rock.position.copy(ISLE).addScaledVector(UP, -0.25);
  rock.rotation.y = d31.face;
  rock.visible = false;
  world.add(rock);
  var TOP = 0.72, FIRE = ISLE.clone().addScaledVector(UP, TOP);
  var kund = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.32, 0.3, 4).rotateY(Math.PI / 4),
                            new THREE.MeshLambertMaterial({ color: '#c06a30', emissive: '#4a1e08', transparent: true, opacity: 0 }));
  kund.position.copy(FIRE).addScaledVector(UP, 0.1);
  kund.visible = false;
  world.add(kund);
  var fireA = sprite(B.flameTex, '#ffb050', 1.1, 13), fireB = sprite(B.flameTex, '#fff0c0', 0.7, 14), fireGlow = sprite(warm, '#ff9a40', 4, 11);
  var sageList = [[-1.5, 0.1], [0, 1.4], [1.5, 0.1]].map(function (q) {
    var sg = fig(rishi(), { count: small ? 1800 : 3600, size: 0.018, whirl: 0.8 }), at = d31.L(q[0], TOP - 0.12, ISLE_Z + q[1]);
    sg.group.position.copy(at);
    sg.group.scale.setScalar(1.25);
    sg.group.rotation.y = Math.atan2(FIRE.x - at.x, FIRE.z - at.z);
    return sg;
  });
  var GUARD_AT = d31.L(-1.7, TOP - 0.3, ISLE_Z + 2.2);
  var guard = fig(hanuman(), { count: small ? 4500 : 9000, size: 0.02, whirl: 1.4, halo: B.flameTex, haloColor: '#ffb050' });
  guard.group.position.copy(GUARD_AT);
  guard.group.scale.setScalar(1.9);
  var wardRing = new THREE.Mesh(new THREE.RingGeometry(0.93, 1, 96).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial(additive({ color: '#ffd890', opacity: 0, side: THREE.DoubleSide })));
  wardRing.position.copy(ISLE).addScaledVector(UP, 0.35);
  wardRing.scale.setScalar(4.3);
  wardRing.visible = false;
  world.add(wardRing);
  // The asuras: shapes of darkness with a red rim and ember eyes, bursting
  // into embers at a blow (as at Lanka, chalisa-lanka.js).
  var aGeo = merge(asura()), aSurf = samplePoints(aGeo, small ? 300 : 600, r).pos;
  var foes = ASURAS.map(function (q, j) {
    var aU = { uAlpha: { value: 0 } };
    var body = new THREE.Mesh(aGeo, new THREE.ShaderMaterial({
      uniforms: aU, vertexColors: true, transparent: true,
      vertexShader: 'varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
        'void main(){ vC = color; vN = normalize(normalMatrix * normal); vec4 mv = modelViewMatrix * vec4(position, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }',
      fragmentShader: 'uniform float uAlpha; varying vec3 vC; varying vec3 vN; varying vec3 vV;\n' +
        'void main(){ float fr = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.5);\n' +
        ' gl_FragColor = vec4(vC + vec3(0.9, 0.12, 0.04) * fr * 0.8, uAlpha);\n #include <colorspace_fragment>\n }'
    }));
    var eU = { uBurst: { value: 0 }, uScale: { value: 800 }, uTime: { value: 0 } };
    var eGeo = new THREE.BufferGeometry(), eSeed = new Float32Array(aSurf.length / 3);
    for (var n = 0; n < eSeed.length; n++) eSeed[n] = r();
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
    grp.add(body, embers);
    var eyes = ASURA_EYES.map(function (e) {
      var s = sprite(dot, '#ff3010', 0.16, 13, grp);
      s.position.fromArray(e);
      return s;
    });
    grp.scale.setScalar(2.4 + (j % 2) * 0.3);
    grp.visible = false;
    world.add(grp);
    var from = d31.L(q[0], 0, q[1]), to = from.clone().lerp(ISLE, 0.42);
    return { g: grp, body: body, u: aU, e: eU, eyes: eyes, from: from, to: to, blow: sprite(rings, '#ffd890', 2, 14), flash: sprite(glint, '#fff0c0', 3, 15) };
  });
  // Ram above him, and the petals.
  var ram31 = fig(ram(), { count: small ? 4000 : 8000, size: 0.08, whirl: 1.6, halo: B.flameTex, haloColor: '#a0c0ff' });
  ram31.group.position.copy(d31.L(1.5, 4, 46));
  ram31.group.rotation.y = d31.face;
  ram31.group.scale.setScalar(4);
  ram31.uniforms.uTint.value.setRGB(0.5, 0.58, 0.8);
  ram31.group.updateMatrixWorld(true);
  var ramGlow31 = sprite(warm, '#ffe0b0', 18, 10);
  ramGlow31.position.copy(ram31.group.localToWorld(new THREE.Vector3(0, 1.6, -0.3)));
  var NPET = small ? 120 : 220, pPos = new Float32Array(NPET * 3), pSeed = new Float32Array(NPET);
  for (k = 0; k < NPET; k++) {
    var pa = r() * Math.PI * 2, pr = Math.sqrt(r()) * 2.6;
    pPos.set([Math.cos(pa) * pr, 0, Math.sin(pa) * pr], k * 3);
    pSeed[k] = r();
  }
  var pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute('aSeed', new THREE.BufferAttribute(pSeed, 1));
  var pU = { uT: { value: 0 }, uA: { value: 0 }, uTime: { value: 0 }, uScale: { value: 800 }, map: { value: petalTex() } };
  var petals = new THREE.Points(pGeo, new THREE.ShaderMaterial({
    uniforms: pU, transparent: true, depthWrite: false,
    vertexShader: 'uniform float uT; uniform float uA; uniform float uTime; uniform float uScale; attribute float aSeed; varying float vA; varying float vR;\n' +
      'void main(){ float t = clamp(uT * 1.6 - aSeed * 0.6, 0.0, 1.0);\n' +
      ' vec3 p = position + vec3(sin(uTime * 1.4 + aSeed * 40.0) * 0.25, mix(9.0, 0.2, t), cos(uTime * 1.1 + aSeed * 30.0) * 0.25);\n' +
      ' vec4 mv = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;\n' +
      ' vA = uA * smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.85, 1.0, t)); vR = uTime * (0.8 + aSeed) + aSeed * 6.0;\n' +
      ' gl_PointSize = max(0.16 * uScale / -mv.z, 2.0); }',
    fragmentShader: 'uniform sampler2D map; varying float vA; varying float vR;\n' +
      'void main(){ vec2 c = gl_PointCoord - 0.5; float s = sin(vR), co = cos(vR); c = vec2(c.x * co - c.y * s, c.x * s + c.y * co) + 0.5;\n' +
      ' vec4 t = texture2D(map, c); float a = t.a * vA; if (a < 0.02) discard; gl_FragColor = vec4(t.rgb, a);\n #include <colorspace_fragment>\n }'
  }));
  petals.frustumCulled = false;
  petals.visible = false;
  petals.renderOrder = 14;
  petals.position.copy(GUARD_AT);
  world.add(petals);
  var guardHalo = sprite(rings, '#ffe0a0', 1.6, 13);

  // ── 31: the eight and the nine, the gifts, Sita's boon ────────────────
  var e32 = A[4], H32 = e32.L(0, 0.35, 16);
  var hanu32 = fig(hanumanBody().concat(hanumanArm('bless'), hanumanArm('hip')), { count: small ? 4500 : 9000, size: 0.02, whirl: 1.4, halo: B.flameTex, haloColor: '#ffb050' });
  hanu32.group.position.copy(H32);
  hanu32.group.rotation.y = e32.face;
  hanu32.group.scale.setScalar(1.7);
  hanu32.group.updateMatrixWorld(true);
  var lotus32 = fig(lotus(0.9, 0.3), { count: small ? 1500 : 3000, size: 0.02, whirl: 1 });
  lotus32.group.position.copy(H32).addScaledVector(UP, -0.38);
  lotus32.group.scale.setScalar(1.7);
  var head32 = hanu32.group.localToWorld(new THREE.Vector3(0, 1.95, 0.05)), palm32 = hanu32.group.localToWorld(v(HANU_BLESS));
  // The rings, tilted towards us so they read as rings.
  var gifts = new THREE.Group();
  gifts.position.copy(H32).addScaledVector(UP, 1.4 * 1.7);
  gifts.rotation.y = e32.face;
  gifts.rotateX(0.42);
  world.add(gifts);
  var siddhis = [], nidhis = [];
  for (k = 0; k < 8; k++) {
    var sa = k / 8 * Math.PI * 2;
    var fl = sprite(B.flameTex, '#ffd27a', 0.5, 14, gifts), fg = sprite(warm, '#ffb050', 1.3, 13, gifts);
    siddhis.push({ f: fl, g: fg, a: sa, at: k / 8 });
  }
  var gemGeo = new THREE.OctahedronGeometry(0.2, 0);
  for (k = 0; k < 9; k++) {
    var gm = new THREE.Mesh(gemGeo, basic(GEMS[k]));
    gm.visible = false;
    gifts.add(gm);
    nidhis.push({ m: gm, g: sprite(warm, GEMS[k], 1.1, 13, gifts), a: k / 9 * Math.PI * 2 + 0.2, at: k / 9 });
  }
  var giftSparks = [];
  for (k = 0; k < 17; k++) giftSparks.push(comet(k < 8 ? '#ffd890' : GEMS[k - 8], small ? 20 : 32, 5));
  var sita32 = fig(sitaBless(), { count: small ? 4000 : 8000, size: 0.09, whirl: 1.6, halo: B.flameTex, haloColor: '#ff9ab8' });
  sita32.group.position.copy(e32.L(0.6, 2, 36));
  sita32.group.rotation.y = e32.face;
  sita32.group.scale.setScalar(4.6);
  sita32.uniforms.uTint.value.setRGB(0.62, 0.42, 0.52);
  sita32.group.updateMatrixWorld(true);
  var sitaHand = sita32.group.localToWorld(v(SITA_BLESS)), sitaHalo = sprite(rings, '#ffd0e0', 6, 11), sitaGlow = sprite(warm, '#ffc0d8', 22, 10);
  sitaHalo.position.copy(sita32.group.localToWorld(new THREE.Vector3(0, 1.88, -0.12)));
  sitaGlow.position.copy(sita32.group.localToWorld(new THREE.Vector3(0, 1.3, -0.3)));
  var boonBeam = comet('#ffe8f0', small ? 50 : 80, 7), boonHalo = sprite(rings, '#fff0c0', 1.4, 14), boonFlash = sprite(warm, '#fff0d0', 5, 14);
  boonHalo.position.copy(head32);
  boonFlash.position.copy(head32);

  // ── 32: the kalash and the name; Ram; the ring of the name ────────────
  var f33 = A[5], KN = f33.L(-1.05, 0.3, 15), RM = f33.L(1.15, 0.3, 15.5);
  var YAW_R = Math.atan2(f33.R.x, f33.R.z);
  var kneeler = fig(hanumanKneel(), { count: small ? 4500 : 9000, size: 0.02, whirl: 1.3, halo: B.flameTex, haloColor: '#ffb050' });
  kneeler.group.position.copy(KN);
  kneeler.group.rotation.y = YAW_R;
  kneeler.group.scale.setScalar(1.7);
  kneeler.group.updateMatrixWorld(true);
  var lotusK = fig(lotus(1.0, 0.3), { count: small ? 1500 : 3000, size: 0.02, whirl: 1 });
  lotusK.group.position.copy(KN).addScaledVector(UP, -0.36);
  lotusK.group.scale.setScalar(1.6);
  var ram33 = fig(ram(), { count: small ? 5000 : 10000, size: 0.02, whirl: 1.4, halo: B.flameTex, haloColor: '#a0c0ff' });
  ram33.group.position.copy(RM);
  ram33.group.rotation.y = YAW_R + Math.PI;
  ram33.group.scale.setScalar(1.75);
  var lotusR = fig(lotus(1.0, 0.3), { count: small ? 1500 : 3000, size: 0.02, whirl: 1 });
  lotusR.group.position.copy(RM).addScaledVector(UP, -0.36);
  lotusR.group.scale.setScalar(1.6);
  var kalashAt = kneeler.group.localToWorld(v(KNEEL_HANDS));
  var kalash = new THREE.Mesh(new THREE.LatheGeometry([[0, 0], [0.12, 0.02], [0.2, 0.12], [0.21, 0.22], [0.12, 0.33], [0.08, 0.36], [0.13, 0.4], [0.02, 0.44], [0, 0.5]]
    .map(function (p) { return new THREE.Vector2(p[0], p[1]); }), 20), new THREE.MeshLambertMaterial({ color: '#ffd060', emissive: '#b07818', transparent: true, opacity: 0 }));
  kalash.position.copy(kalashAt).addScaledVector(UP, -0.08);
  kalash.visible = false;
  world.add(kalash);
  var kalashGlow = sprite(warm, '#ffd890', 1.8, 12);
  kalashGlow.position.copy(kalash.position).addScaledVector(UP, 0.3);
  var naamTex = glyphTex('राम'), glyphs = [];
  for (k = 0; k < NAAM; k++) glyphs.push(sprite(naamTex, '#fff0c8', 0.55, 15));
  var RING_C = KN.clone().lerp(RM, 0.5).addScaledVector(UP, 1.55), pairGlow = sprite(warm, '#ffe0a0', 9, 10);
  pairGlow.position.copy(RING_C);

  // ── Each frame ─────────────────────────────────────────────────────────
  var camR = new THREE.Vector3(), camUp = new THREE.Vector3(), camF = new THREE.Vector3(), hp = new THREE.Vector3(), tan = new THREE.Vector3();
  function frame(u, time, dt, tr, camera, H) {
    function T(name) { return clamp(tr[name](u), 0, 1); }
    var calm = Math.max(tr.calm(u), 0.02), scalePx = H / (2 * Math.tan(camera.fov * Math.PI / 360));
    camR.set(1, 0, 0).applyQuaternion(camera.quaternion);
    camUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
    camF.set(0, 0, -1).applyQuaternion(camera.quaternion);

    // ── 27 ───────────────────────────────────────────────────────────────
    var rk = T('ramSky');
    ramK.set(rk, 0.8);
    show(aureole, smooth(0.5, 1, rk) * 0.75);
    show(aureoleGlow, smooth(0.3, 1, rk) * 0.18);
    var wk = T('works'), lp = T('leap28'), lo = T('leapOn'), of = T('offer28');
    // Where he is along his way: work j is point 1 + 2j of it.
    var NP = leapWay.points.length - 1;
    works.forEach(function (w, j) {
      var at = (1 + 2 * j) / NP, touch = smooth(at - 0.015, at + 0.03, lp), rise = smooth(0, 1, clamp(of * 1.25 - j * 0.08, 0, 1));
      w.g.visible = wk > 0.001 && rise < 0.98;
      if (w.g.visible) {
        w.g.position.copy(w.base).addScaledVector(UP, Math.sin(time * 0.8 + j) * 0.08 * w.s);
        var al = wk * (1 - smooth(0.0, 0.25, rise));
        w.parts.forEach(function (p) {
          if (p.m) {
            p.m.material.color.copy(dim.set(p.dim)).lerp(bright.set(p.lit), touch);
            p.m.material.opacity = al * (0.55 + 0.45 * touch);
          } else if (p.flame) {
            show(p.s, al * lerp(0.55, 1, touch) * (0.85 + 0.15 * Math.sin(time * 9 + j)));
            p.s.material.color.set(p.flame === 1 ? '#c03a10' : '#ff8a3a').lerp(bright.set(p.flame === 1 ? '#ff7a2a' : '#ffe0a0'), touch);
            p.s.scale.setScalar(p.flame * lerp(0.5, 1.15, touch));
          } else show(p.s, al * touch * (0.7 + 0.3 * Math.sin(time * 4 + j * 2)));
        });
        show(w.glow, al * lerp(0.1, 0.8, touch));
        var pt = clamp((lp - at) / 0.1, 0, 1);
        show(w.pulse, Math.sin(Math.PI * pt) * al * 0.9);
        w.pulse.scale.setScalar(1 + 3 * pt);
      }
      // Done, each rises to Ram's lotus.
      tmp.copy(w.base).addScaledVector(UP, w.s * 0.5);
      ctl.copy(tmp).lerp(lotusAt, 0.5).addScaledVector(UP, 60);
      w.rise(tmp, ctl, lotusAt, rise, (of > 0 ? 1 : 0) * (1 - smooth(0.9, 1, rise)), 0.35);
    });
    leaper.set(lo, 1);
    if (lo > 0.001) {
      var lt = lp * NP, seg = Math.min(Math.floor(lt), NP - 1);
      // Even through the stair; the last two legs, far longer, are flown fast.
      leapWay.getPoint(clamp(lt / NP, 0, 1), hp);
      leapWay.getTangent(clamp(lt / NP, 0, 0.999), tan);
      leaper.group.position.copy(hp);
      leaper.group.rotation.set(-Math.asin(clamp(tan.y, -1, 1)) * 0.7, Math.atan2(tan.x, tan.z), 0);
      leaper.group.scale.setScalar(1.3 * (seg >= NP - 1 ? lerp(1, 4, lt - seg) : 1));
    }
    // At his lotus, a flash as they arrive, and a glow that stays.
    show(bloom, Math.sin(Math.PI * clamp((of - 0.85) / 0.15, 0, 1)) * 0.8 + smooth(0.85, 1, of) * 0.25 * rk);
    show(bloomRing, Math.sin(Math.PI * clamp((of - 0.85) / 0.15, 0, 1)) * 0.7);
    bloomRing.scale.setScalar(30 + 90 * clamp((of - 0.85) / 0.15, 0, 1));

    // ── 28 ───────────────────────────────────────────────────────────────
    var h29 = T('hanu29');
    hanu29.set(h29, 1);
    lotus29.set(h29, 1);
    var dv = T('diyas'), ws = T('wishes'), fa = T('fall');
    bowlMat.opacity = dv;
    diyas.forEach(function (dy, j) {
      var on = dv > 0.001;
      dy.bowl.visible = on;
      if (!on) { show(dy.flame, 0); show(dy.glow, 0); return; }
      var p = smooth(0, 1, clamp((ws - dy.at * 0.5) / 0.45, 0, 1));
      dy.pos.copy(dy.from).lerp(dy.to, p);
      var wv = waveHeight(B.SWELL, dy.pos.x, dy.pos.z, time, calm);
      dy.bowl.position.set(dy.pos.x, wv.h + 0.02, dy.pos.z);
      dy.bowl.rotation.set(Math.atan(wv.dz) * 0.6, 0, -Math.atan(wv.dx) * 0.6);
      // Its fruit lands on it.
      var fs = fSeed[j * 2] * 0.4, got = smooth(0.85, 1, smooth(fs, fs + 0.6, fa));
      var fk = 0.85 + 0.15 * Math.sin(time * 10 + dy.seed);
      dy.flame.position.set(dy.pos.x, wv.h + 0.2 + got * 0.08, dy.pos.z);
      dy.flame.scale.set(0.24 * (1 + got * 0.9), 0.36 * (1 + got * 0.9), 1);
      dy.flame.material.color.set('#ffd27a').lerp(bright.set('#fff6d8'), got);
      show(dy.flame, dv * fk);
      dy.glow.position.copy(dy.flame.position);
      dy.glow.scale.setScalar(1.1 + got * 1.6);
      show(dy.glow, dv * (0.45 + got * 0.4));
      // Its wish goes up to him.
      var st = clamp((ws - dy.at * 0.5 - 0.4) / 0.15, 0, 1);
      ctl.copy(dy.flame.position).lerp(heart29, 0.5).addScaledVector(UP, 2.5);
      dy.spark(dy.flame.position, ctl, heart29, st, dv * (1 - smooth(0.9, 1, st)), 0.4);
    });
    var tg = T('tree'), ton = T('treeOn');
    tree.set(ton > 0.001 ? 1 : 0, ton * 0.55);
    tree.uniforms.uClip.value.set(TREE_AT.x, TREE_AT.y - 0.5, TREE_AT.z, Math.max(0.001, smooth(0, 1, tg) * 13));
    fruits.visible = ton > 0.001 && T('fruit') > 0.001;
    fU.uPop.value = T('fruit');
    fU.uFall.value = fa;
    fU.uA.value = ton;
    fU.uTime.value = time;
    fU.uScale.value = scalePx;

    // ── 29 ───────────────────────────────────────────────────────────────
    var wh = T('wheel'), hb = T('hub'), cr = T('circuit'), flr = T('flare'), spr = T('spread');
    hubFig.set(hb, 1);
    wheel.visible = wh > 0.001;
    show(hubGlow, hb * (0.35 + flr * 0.5));
    show(flareRays, flr * 0.7);
    flareRays.scale.setScalar(20 + 40 * flr);
    flareRays.material.rotation = time * 0.05;
    if (wheel.visible) {
      arcs.forEach(function (ac, j) {
        var p = clamp(cr * 4 - j, 0, 1);
        [ac.line, ac.haze].forEach(function (m) {
          m.material.uniforms.uP.value = p;
          m.material.uniforms.uA.value = wh * (1 + flr * 0.6);
          m.material.uniforms.uTime.value = time;
        });
        show(ac.lab, smooth(0.6, 1, p) * wh);
      });
      spokeMat.opacity = wh * cr * 0.35;
      // The runner: round the rim from the top, sunwise.
      var ang = Math.PI / 2 - cr * Math.PI * 2, run = wh * (cr > 0.001 && cr < 0.999 ? 1 : 0);
      runner.position.set(Math.cos(ang) * WHEEL_R, Math.sin(ang) * WHEEL_R, 0.5);
      runGlow.position.copy(runner.position);
      show(runner, run);
      runner.material.rotation = time * 2;
      show(runGlow, run * 0.6);
    }
    wave.visible = spr > 0.001 && spr < 0.999;
    var waveR = 3 + 2600 * Math.pow(spr, 1.7);
    wave.scale.setScalar(waveR);
    wave.material.opacity = (1 - smooth(0.6, 1, spr)) * 0.85;
    var sl = T('seaLamps');
    seaLamps.visible = sl > 0.001;
    lU.uR.value = waveR;
    lU.uA.value = sl;
    lU.uTime.value = time;

    // ── 30 ───────────────────────────────────────────────────────────────
    var is = T('isle');
    rock.visible = kund.visible = is > 0.001;
    rock.material.opacity = kund.material.opacity = is;
    var fk2 = 0.85 + 0.15 * Math.sin(time * 11) * Math.sin(time * 6.7);
    fireA.position.copy(FIRE).addScaledVector(UP, 0.55);
    fireB.position.copy(FIRE).addScaledVector(UP, 0.45);
    fireGlow.position.copy(FIRE).addScaledVector(UP, 0.5);
    fireA.scale.set(0.8, 1.1 * fk2, 1);
    show(fireA, is * fk2);
    show(fireB, is * 0.9);
    show(fireGlow, is * 0.55 * fk2);
    var sg = T('sages');
    sageList.forEach(function (s) { s.set(sg, 1); });
    var gd = T('guard31'), tu = smooth(0, 1, T('turn31'));
    guard.set(gd, 1);
    // He faces us over the sages; turns to the asuras; turns back.
    tmp.copy(ISLE).addScaledVector(d31.F, 14).sub(GUARD_AT);
    var faceFoes = Math.atan2(tmp.x, tmp.z), faceUs = d31.face;
    var dyaw = faceFoes - faceUs;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    var strike = 0;
    foes.forEach(function (fo, j) { var sm = T('smite' + j); strike = Math.max(strike, Math.sin(Math.PI * clamp(sm * 1.5, 0, 1))); });
    guard.group.rotation.y = faceUs + dyaw * tu + strike * 0.35;
    var wd = T('ward');
    wardRing.visible = wd > 0.001;
    wardRing.material.opacity = wd * (0.55 + 0.2 * Math.sin(time * 2.4));
    wardRing.scale.setScalar(4.3 + Math.sin(time * 1.6) * 0.08);
    var rs = T('rise31'), ch = smooth(0, 1, T('charge'));
    foes.forEach(function (fo, j) {
      var bu = T('smite' + j);
      fo.g.visible = rs > 0.001 && bu < 0.999 && is > 0.01;
      var bt = clamp((bu - 0.0) / 0.3, 0, 1);
      show(fo.blow, Math.sin(Math.PI * bt) * 0.9 * is);
      show(fo.flash, Math.sin(Math.PI * bt) * is);
      if (!fo.g.visible) return;
      fo.g.position.copy(fo.from).lerp(fo.to, ch);
      fo.g.position.y = lerp(-6, 0, smooth(0, 1, rs)) + Math.abs(Math.sin(ch * Math.PI * 4)) * 0.4 * (1 - bu) - bu * 2;
      fo.g.rotation.set(-bu * 0.7, Math.atan2(ISLE.x - fo.g.position.x, ISLE.z - fo.g.position.z), 0);
      var al = smooth(0, 0.4, rs) * (1 - smooth(0, 0.35, bu)) * is;
      fo.u.uAlpha.value = al;
      fo.body.visible = al > 0.005;
      fo.e.uBurst.value = bu;
      fo.e.uTime.value = time;
      fo.e.uScale.value = scalePx;
      fo.eyes.forEach(function (s) { show(s, al); });
      fo.g.updateMatrixWorld(true);
      fo.g.localToWorld(fo.flash.position.set(0, 1.4, 0.2));
      fo.blow.position.copy(fo.flash.position);
      fo.blow.scale.setScalar(2 + 6 * bt);
    });
    var bel = T('beloved'), sh = T('shower');
    ram31.set(bel, 0.6);
    show(ramGlow31, bel * 0.14);
    petals.visible = sh > 0.001 && is > 0.001;
    pU.uT.value = sh;
    pU.uA.value = is;
    pU.uTime.value = time;
    pU.uScale.value = scalePx;
    guard.group.updateMatrixWorld(true);
    guard.group.localToWorld(guardHalo.position.set(0, 1.9, -0.1));
    show(guardHalo, smooth(0, 1, sh) * is * 0.8);

    // ── 31 ───────────────────────────────────────────────────────────────
    var h32 = T('hanu32'), sd = T('siddhi'), nd = T('nidhi'), gv = T('giving'), mo = T('mother'), bo = T('boon'), bz = T('blaze32');
    hanu32.set(h32, 1);
    lotus32.set(h32, 1);
    var swell = 1 + 0.18 * bz, ringA = h32;
    siddhis.forEach(function (s, j) {
      var on = smooth(s.at - 0.02, s.at + 0.12, sd), a = s.a + time * 0.25, rad = 2.7 * swell;
      s.f.position.set(Math.cos(a) * rad, 0, Math.sin(a) * rad);
      s.g.position.copy(s.f.position);
      s.f.scale.set(0.42 * (1 + bz * 0.3), 0.6 * (1 + bz * 0.3), 1);
      show(s.f, on * ringA * (0.85 + 0.15 * Math.sin(time * 9 + j)));
      show(s.g, on * ringA * (0.5 + bz * 0.3));
    });
    nidhis.forEach(function (n, j) {
      var on = smooth(n.at - 0.02, n.at + 0.12, nd), a = n.a - time * 0.18, rad = 3.9 * swell;
      n.m.position.set(Math.cos(a) * rad, 0, Math.sin(a) * rad);
      n.m.rotation.set(time * 0.7 + j, time * 1.1, 0);
      n.m.scale.setScalar(lerp(0.3, 1, on) * (1 + bz * 0.3));
      n.m.visible = on * ringA > 0.002;
      n.m.material.opacity = on * ringA;
      n.g.position.copy(n.m.position);
      show(n.g, on * ringA * (0.55 + bz * 0.3));
    });
    gifts.updateMatrixWorld(true);
    // The gifts, out to us: from each light to a point just before the
    // camera, fanning out from him (on a wide screen only away from the
    // verse, to the right).
    var tall = camera.aspect < 1;
    tmp3.copy(gifts.position).sub(camera.position).normalize();
    giftSparks.forEach(function (gs, j) {
      var src = j < 8 ? siddhis[j].f : nidhis[j - 8].m, st = clamp((gv - j / 17 * 0.5) / 0.5, 0, 1), fan = j / 16;
      src.getWorldPosition(tmp);
      tmp2.copy(camera.position).addScaledVector(tmp3, 3).addScaledVector(camR, tall ? (fan - 0.5) * 1.6 : fan * 1.5 + 0.2)
        .addScaledVector(camUp, Math.sin(j * 2.3) * 0.6 - 0.2);
      ctl.copy(tmp).lerp(tmp2, 0.5).addScaledVector(UP, 2.5);
      gs(tmp, ctl, tmp2, st, ringA * (1 - smooth(0.9, 1, st)), 0.45);
    });
    sita32.set(mo, 0.6);
    show(sitaHalo, smooth(0.5, 1, mo) * 0.7);
    show(sitaGlow, mo * 0.12);
    ctl.copy(sitaHand).lerp(head32, 0.5).addScaledVector(UP, 1.5);
    boonBeam(sitaHand, ctl, head32, bo, mo * (1 - smooth(0.92, 1, bo)), 0.5);
    show(boonFlash, Math.sin(Math.PI * clamp((bo - 0.85) / 0.15, 0, 1)) * 0.9);
    show(boonHalo, bz * h32 * 0.8);
    boonHalo.scale.setScalar(1.2 + 0.08 * Math.sin(time * 3));

    // ── 32 ───────────────────────────────────────────────────────────────
    var h33 = T('hanu33'), nm = T('naam'), ld = T('lord'), cc = smooth(0, 1, T('circle33'));
    kneeler.set(h33, 1);
    lotusK.set(h33, 1);
    ram33.set(ld, 1);
    lotusR.set(ld, 1);
    kalash.visible = h33 > 0.001;
    kalash.material.opacity = smooth(0.5, 1, h33);
    kalash.rotation.y = time * 0.3;
    show(kalashGlow, smooth(0.5, 1, h33) * (0.45 + 0.35 * nm));
    show(pairGlow, ld * 0.3);
    glyphs.forEach(function (gl, j) {
      // Rising from the kalash in a spiral, without end...
      var ph = (time * 0.09 + j / NAAM) % 1, ha = ph * 9 + j * 0.2, hr = 0.2 + ph * 1.3;
      tmp.copy(kalash.position).addScaledVector(UP, 0.45 + ph * 5.2).addScaledVector(f33.R, Math.cos(ha) * hr).addScaledVector(f33.F, Math.sin(ha) * hr);
      // ...until it settles into a ring round them both, its far side
      // tipped up so it reads as a ring from here.
      var ra = j / NAAM * Math.PI * 2 + time * 0.15;
      tmp2.copy(RING_C).addScaledVector(f33.R, Math.cos(ra) * 2.3).addScaledVector(f33.F, Math.sin(ra) * 1.5).addScaledVector(UP, Math.sin(ra) * 0.8);
      gl.position.copy(tmp).lerp(tmp2, cc);
      var on = smooth(j / NAAM * 0.6, j / NAAM * 0.6 + 0.3, nm);
      show(gl, on * h33 * lerp(Math.sin(Math.PI * ph) * 0.9 + 0.1, 0.95, cc));
      gl.scale.setScalar(lerp(0.45 + ph * 0.25, 0.6, cc));
    });

    cast.update(time, camera, H);
  }
  return { frame: frame };
}
