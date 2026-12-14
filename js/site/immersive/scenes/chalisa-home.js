/*
 * "Hanuman Chalisa", chaupais 33 to 40 and the closing doha (panels 34 to
 * 42): the way home. The devotee's boat sails for the shore, a verse at a
 * time, each a little nearer the cliff; the last two are at the shrine.
 *
 * 33 तुम्हरे भजन राम को पावै: the devotee sings to Hanuman, the song a stream of
 *    light from the boat to him, and a path of light opens on the water past
 *    Hanuman to Ram. जनम जनम के दुख बिसरावै: behind the boat, a line of grey
 *    shades, his past births, each under a cloud of sorrow, melt away.
 * 34 अंत काल रघुबर पुर जाई: a golden city, Raghubar's, appears in the sky; the
 *    devotee's form dissolves into light, his lamp goes out, and the flame
 *    rises to the city's gate. जहाँ जन्म हरि-भक्त कहाई: a light comes down from
 *    the gate to a lotus on the sea; on it a child sits with joined palms,
 *    and over him in gold: हरि भक्त.
 * 35 और देवता चित्त न धरई: lights of many colours wander round the devotee,
 *    his scattered mind; the sea goes still and they gather into one flame
 *    in his aarti lamp; Hanuman is mirrored alone in the water. हनुमत सेइ
 *    सर्ब सुख करई: the lamp circles before him, and lotuses bloom all over
 *    the sea.
 * 36 संकट कटै मिटै सब पीरा: thorns rise out of the sea round the boat and the
 *    sky dims; red pain throbs on the devotee. जो सुमिरै हनुमत बलबीरा: his
 *    heart calls, Hanuman comes down out of the sky, mace in hand, and one
 *    sweep of it cuts every thorn; the pain turns to gold and floats away.
 * 37 जै जै जै हनुमान गोसाईं: जय in gold, three times, over Hanuman seated in
 *    majesty. कृपा करहु गुरुदेव की नाईं: as a guru, his hand raised: the
 *    guru's padukas shine on a lotus between them (as in the first doha),
 *    the devotee bows, and grace falls on his head.
 * 38 जो सत बार पाठ कर कोई: an iron cage round the boat; a mala of a hundred
 *    beads lights bead by bead as the count rises to १००. छूटहि बंदि महा
 *    सुख होई: the bars fly apart and the devotee rises in a blaze of bliss.
 * 39 जो यह पढ़ै हनुमान चालीसा: he reads the Chalisa from a palm-leaf pothi,
 *    its title over him; its 43 verses rise one by one into a ring. होय
 *    सिद्धि साखी गौरीसा: the ring closes, perfect; over the shore Shiva's
 *    trident stands, his third eye opens, and his witness comes down to it.
 * 40 तुलसीदास सदा हरि चेरा: at the shrine, Tulsidas sits writing on a palm
 *    leaf. कीजै नाथ हृदय महँ डेरा: Hanuman appears before him, grows small and
 *    enters his heart, and stays there in a glow.
 * दोहा पवनतनय संकट हरन, मंगल मूरति रूप: a wind gathers beside the shrine
 *    into Hanuman, kneeling, haloed. राम लखन सीता सहित: Ram, Lakshman and
 *    Sita stand behind him. हृदय बसहु सुर भूप: all four draw together into one
 *    light, which comes to us; the shrine stays, in the morning, petals
 *    falling.
 *
 * chalisa.js keeps the sky and the sea: `dread37` and `shiva40` dim the sky as
 * the eclipse does, and its `calm` stills the sea in 35.
 */
import { THREE, softSprite, waveHeight, merge, tinted } from '../kit.js';
import { additive, stage, canvasTex, starTex, ringTex, raysTex, glyphTex, wordTex } from './chalisa-kit.js';
import { hanuman, hanumanBody, hanumanArm, hanumanKneel, KNEEL_HANDS, hanumanSeated, HANU_SEATED_BLESS, bhakt, BHAKT_AT,
         tulsidas, ram, sita, lakshman, shivaEmblem, lotus, ball, lathe, limb, tube } from '../figures.js';

var PI = window.PoemImmersive;
var clamp = PI.util.clamp, smooth = PI.util.smooth, lerp = PI.util.lerp;
var UP = new THREE.Vector3(0, 1, 0);
var TAU = Math.PI * 2;

// ── Where things stand ──────────────────────────────────────────────────
// Chaupais 33 to 39 on the sea, each nearer the shore than the last (x, z,
// and a bearing in degrees: 0 looks straight at the shore). They alternate
// left and right so the camera, gliding from one to the next, passes beside
// what it leaves rather than through it.
var STAGES = [[-70, -1250, 4], [-10, -1080, -4], [-65, -900, 6], [-5, -720, -2], [-55, -560, 6], [0, -420, -2], [-40, -290, 5]];
var SEA_SHOTS = ['bhajan34', 'dham35', 'seva36', 'sankat37', 'jai38', 'bandi39', 'pothi40'];
// At the shrine, in its own frame (its door towards -z): Tulsidas before
// the steps, a little to the left; the darbar beside him.
var TUL = [2.2, -6.8], DARBAR = [5.5, -5.5], DARBAR_CAM = [12, -13.2];
// The darbar's own layout (dx across, dz back towards the shrine), turned
// to face the camera on the cliff top, which keeps the flag pole (at the
// cliff edge, in front of the door) out of the shot.
var DARBAR_ROT = (function () {
  var x = DARBAR_CAM[0] - DARBAR[0], z = DARBAR_CAM[1] - DARBAR[1], l = Math.hypot(x, z);
  return [-z / l, x / l];
})();
function darbarL(dx, dz) {
  return [DARBAR[0] + dx * DARBAR_ROT[0] - dz * DARBAR_ROT[1], DARBAR[1] + dx * DARBAR_ROT[1] + dz * DARBAR_ROT[0]];
}

function seaFrames() {
  return STAGES.map(function (s) {
    var a = s[2] * Math.PI / 180, F = new THREE.Vector3(Math.sin(a), 0, Math.cos(a)), R = new THREE.Vector3(-F.z, 0, F.x);
    var at = new THREE.Vector3(s[0], 0, s[1]);
    return {
      F: F, R: R, face: Math.atan2(-F.x, -F.z),
      L: function (x, y, z) { return at.clone().addScaledVector(R, x).addScaledVector(UP, y).addScaledVector(F, z); }
    };
  });
}
// The shrine's frame: L(x, y, z) with y above the shrine's base, G(x, z)
// the ground there (in the same y), out the way its door faces.
function homeFrame(C) {
  var o = C.toShrine(0, 0, 0), out = C.toShrine(0, 0, -1).sub(o), side = C.toShrine(1, 0, 0).sub(o);
  return {
    out: out, side: side, outYaw: Math.atan2(out.x, out.z),
    L: function (x, y, z) { return C.toShrine(x, y, z); },
    G: function (x, z) { var p = C.toShrine(x, 0, z); return C.height(p.x, p.z) - C.SHRINE.y; }
  };
}

// ── Shots ───────────────────────────────────────────────────────────────
export function shots(C) {
  var A = seaFrames(), H = homeFrame(C);
  function shot(pos, subj, nx, ny, tallPos, tallSubj, frac) {
    return { pos: pos, look: C.aim(pos, subj, nx, ny, false), tallPos: tallPos, tall: C.aim(tallPos, tallSubj, 0, 1 - 2 * frac, true) };
  }
  var a = A[0], b = A[1], c = A[2], d = A[3], e = A[4], f = A[5], g = A[6];
  var tul = H.L(TUL[0], H.G(TUL[0], TUL[1]) + 0.85, TUL[1]), dp = darbarL(-0.3, 0.5), dar = H.L(dp[0], H.G(DARBAR[0], DARBAR[1]) + 2.4, dp[1]);
  return {
    bhajan34: shot(a.L(0, 6.5, 0), a.L(0, 1.8, 18), 0.42, -0.05, a.L(0.5, 7.5, -8), a.L(0.5, 2.4, 20), 0.34),
    dham35: shot(b.L(0, 6.5, 0), b.L(-1, 4.5, 20), -0.5, 0.05, b.L(-1, 7, -8), b.L(-1.5, 6, 22), 0.32),
    seva36: shot(c.L(0, 6.5, 0), c.L(0, 1.8, 17), 0.42, -0.05, c.L(0, 7.5, -7), c.L(0, 2.6, 18), 0.34),
    sankat37: shot(d.L(0, 6.5, 0), d.L(-0.6, 2.2, 16.5), -0.68, -0.05, d.L(0, 7.5, -6), d.L(-0.6, 3, 16.5), 0.34),
    jai38: shot(e.L(0, 6.5, 0), e.L(0, 3, 18), 0.42, 0, e.L(0, 7.5, -7), e.L(0, 4, 19), 0.32),
    bandi39: shot(f.L(0, 6.5, 0), f.L(0, 2.2, 16), -0.6, -0.05, f.L(0, 7.5, -6), f.L(0, 3, 16), 0.34),
    pothi40: shot(g.L(0, 6.5, 0), g.L(1, 3.5, 18), 0.42, 0.02, g.L(1, 7.5, -7), g.L(1, 4.5, 20), 0.32),
    tulsi41: shot(H.L(0.3, 3.2, -14), tul, -0.42, -0.05, H.L(0.8, 3.8, -15.5), tul, 0.36),
    darbar42: shot(H.L(DARBAR_CAM[0], 4, DARBAR_CAM[1]), dar, 0.56, 0.02, H.L(DARBAR_CAM[0] + 1, 5.5, DARBAR_CAM[1] - 0.5), dar, 0.32)
  };
}

// ── Tracks ──────────────────────────────────────────────────────────────
export function tracks(S, E, END) {
  function bump(a0, a1, b0, b1) { return [[0, 0], [a0, 0], [a1, 1], [b0, 1], [b1, 0], [END, 0]]; }
  function up(a0, a1) { return [[0, 0], [a0, 0], [a1, 1], [END, 1]]; }
  var a = S(34), b = S(35), c = S(36), d = S(37), e = S(38), f = S(39), g = S(40), h = S(41), i = S(42), o = {}, k;
  // The shots: the first takes over from Ram's ring of the name; the last
  // holds to the end.
  var seq = [['bhajan34', a - 0.1, a + 0.35], ['dham35', b - 0.15, b + 0.3], ['seva36', c - 0.15, c + 0.3], ['sankat37', d - 0.15, d + 0.3],
             ['jai38', e - 0.15, e + 0.3], ['bandi39', f - 0.15, f + 0.3], ['pothi40', g - 0.15, g + 0.3], ['tulsi41', h - 0.2, h + 0.35],
             ['darbar42', i - 0.15, i + 0.3]];
  for (k = 0; k < seq.length; k++) {
    o['shot_' + seq[k][0]] = k < seq.length - 1 ? bump(seq[k][1], seq[k][2], seq[k + 1][1], seq[k + 1][2]) : up(seq[k][1], seq[k][2]);
  }
  // The boat sails through 33-39 and is left at the shore.
  o.boatHome = bump(a - 0.1, a + 0.3, h - 0.2, h + 0.15);
  // 33: the song, the shades, the way to Ram.
  o.shades34 = bump(a - 0.05, a + 0.3, b - 0.1, b + 0.2);
  o.song34 = bump(a + 0.15, a + 0.35, a + 0.95, a + 1.15);
  o.hanu34 = bump(a + 0.25, a + 0.6, b - 0.1, b + 0.2);
  o.forget34 = up(a + 0.6, a + 1.15);
  o.path34 = bump(a + 0.95, a + 1.25, b - 0.1, b + 0.2);
  o.ram34 = bump(a + 1.05, a + 1.4, b - 0.1, b + 0.2);
  // 34: the city; the flame that rises; the child.
  o.city35 = bump(b - 0.05, b + 0.35, c - 0.1, c + 0.2);
  o.soul35 = up(b + 0.3, b + 0.62);
  o.rise35 = up(b + 0.45, b + 0.8);
  o.gate35 = bump(b + 0.76, b + 0.84, b + 0.92, b + 1.15);
  o.descend35 = up(b + 0.88, b + 1.12);
  o.birth35 = bump(b + 1.05, b + 1.3, c - 0.1, c + 0.2);
  o.called35 = bump(b + 1.2, b + 1.42, c - 0.1, c + 0.2);
  // 35: the mind gathered; the aarti; the lotuses.
  o.reborn36 = up(c - 0.15, c + 0.2);
  o.hanu36 = bump(c - 0.1, c + 0.3, d - 0.1, d + 0.2);
  o.mind36 = bump(c - 0.05, c + 0.25, c + 0.62, c + 0.75);
  o.gather36 = up(c + 0.3, c + 0.72);
  o.aarti36 = bump(c + 0.6, c + 0.72, d - 0.1, d + 0.2);
  o.wave36 = up(c + 0.7, c + 1.25);
  o.still36 = bump(c + 0.25, c + 0.6, d - 0.15, d + 0.2);
  o.joy36 = up(c + 1.0, c + 1.45);
  o.joyOn36 = bump(c + 0.98, c + 1.0, d - 0.1, d + 0.2);
  // 36: the thorns and the pain; the call; the sweep of the mace.
  o.vines37 = bump(d - 0.05, d + 0.4, d + 1.2, d + 1.3);
  o.dread37 = bump(d + 0.05, d + 0.4, d + 0.85, d + 1.15);
  o.pain37 = bump(d + 0.2, d + 0.45, d + 1.2, d + 1.4);
  o.call37 = up(d + 0.42, d + 0.62);
  o.come37 = up(d + 0.55, d + 0.8);
  o.landed37 = up(d + 0.78, d + 0.92);
  o.hanu37 = bump(d + 0.55, d + 0.62, e - 0.1, e + 0.2);
  o.cut37 = up(d + 0.8, d + 1.02);
  o.heal37 = up(d + 0.98, d + 1.35);
  // 37: three times जय; the guru's grace.
  o.guru38 = bump(e - 0.1, e + 0.3, f - 0.1, f + 0.2);
  for (k = 0; k < 3; k++) o['jai38_' + k] = up(e + 0.15 + 0.18 * k, e + 0.45 + 0.18 * k);
  o.jaiOn38 = bump(e + 0.1, e + 0.15, f - 0.1, f + 0.2);
  o.paduka38 = bump(e + 0.7, e + 0.95, f - 0.1, f + 0.2);
  o.bow38 = bump(e + 0.85, e + 1.0, e + 1.3, e + 1.45);
  o.grace38 = bump(e + 0.95, e + 1.15, f - 0.1, f + 0.2);
  // 38: the cage, the mala's hundred, freedom and bliss.
  o.cage39 = bump(f - 0.1, f + 0.25, g - 0.1, g + 0.2);
  o.mala39 = bump(f + 0.05, f + 0.25, g - 0.1, g + 0.2);
  o.count39 = up(f + 0.2, f + 0.9);
  o.free39 = up(f + 0.92, f + 1.15);
  o.bliss39 = bump(f + 1.0, f + 1.3, g - 0.15, g + 0.15);
  // 39: the pothi; the verses rising; the ring; Shiva's witness.
  o.book40 = bump(g - 0.05, g + 0.3, h - 0.2, h + 0.1);
  o.read40 = up(g + 0.2, g + 0.85);
  o.siddhi40 = up(g + 0.85, g + 1.05);
  o.shiva40 = bump(g + 0.9, g + 1.2, h - 0.2, h + 0.15);
  o.eye40 = bump(g + 1.15, g + 1.3, h - 0.2, h + 0.15);
  // 40: Tulsidas; Hanuman into his heart.
  o.tulsi41 = bump(h - 0.15, h + 0.3, i - 0.1, i + 0.25);
  o.leaf41 = up(h + 0.15, h + 0.6);
  o.hanu41 = bump(h + 0.45, h + 0.75, i - 0.1, i + 0.25);
  o.enter41 = up(h + 0.95, h + 1.22);
  o.heart41 = bump(h + 1.1, h + 1.3, i - 0.1, i + 0.25);
  // The doha: the wind, Hanuman, the darbar; into us.
  o.wind42 = bump(i - 0.05, i + 0.2, i + 0.4, i + 0.6);
  o.hanu42 = up(i + 0.1, i + 0.45);
  o.aura42 = up(i + 0.35, i + 0.6);
  o.lord42 = up(i + 0.55, i + 0.95);
  o.dwell42 = up(i + 1.1, i + 1.5);
  o.warm42 = bump(i + 1.38, i + 1.5, i + 1.55, i + 2.0);
  return o;
}

// ── Textures ────────────────────────────────────────────────────────────
// A lotus in bloom, seen from the side, on its pad.
function lotusTex() {
  return canvasTex(128, function (x) {
    x.translate(64, 84);
    x.fillStyle = 'rgba(70,150,80,0.95)';
    x.beginPath(); x.ellipse(0, 6, 50, 10, 0, 0, TAU); x.fill();
    [[7, 46, 1.05, '#ffc8dc'], [5, 42, 0.75, '#ff86b0'], [3, 32, 0.45, '#ff5a92']].forEach(function (row) {
      for (var i = 0; i < row[0]; i++) {
        var a = (i / (row[0] - 1) - 0.5) * Math.PI * row[2], L = row[1];
        x.save(); x.rotate(a);
        var g = x.createLinearGradient(0, 0, 0, -L);
        g.addColorStop(0, row[3]); g.addColorStop(1, '#fff6fa');
        x.fillStyle = g;
        x.beginPath(); x.moveTo(0, 0); x.quadraticCurveTo(L * 0.34, -L * 0.55, 0, -L); x.quadraticCurveTo(-L * 0.34, -L * 0.55, 0, 0); x.fill();
        x.restore();
      }
    });
  });
}
// An eye, open: an almond of light with a bright centre.
function eyeTex() {
  return canvasTex(128, function (x) {
    x.translate(64, 64);
    var g = x.createRadialGradient(0, 0, 2, 0, 0, 58);
    g.addColorStop(0, 'rgba(255,250,235,1)'); g.addColorStop(0.35, 'rgba(255,214,150,0.95)'); g.addColorStop(1, 'rgba(255,170,80,0)');
    x.fillStyle = g;
    x.beginPath(); x.moveTo(-58, 0); x.quadraticCurveTo(0, -40, 58, 0); x.quadraticCurveTo(0, 40, -58, 0); x.fill();
    x.fillStyle = 'rgba(255,255,255,1)';
    x.beginPath(); x.arc(0, 0, 9, 0, TAU); x.fill();
  });
}
// A palm leaf with n lines of writing (0..4), its string holes, redrawn as
// the lines come; glow: ink of light rather than of soot.
function leafTex(glow) {
  var c = document.createElement('canvas');
  c.width = 512; c.height = 128;
  var t = new THREE.CanvasTexture(c), shown = -1;
  t.colorSpace = THREE.SRGBColorSpace;
  t.draw = function (n) {
    if (n === shown) return;
    shown = n;
    var x = c.getContext('2d');
    x.clearRect(0, 0, 512, 128);
    x.fillStyle = glow ? 'rgba(250,226,170,0.92)' : '#e6cf98';
    x.beginPath(); x.moveTo(30, 18); x.lineTo(482, 18); x.quadraticCurveTo(508, 64, 482, 110); x.lineTo(30, 110); x.quadraticCurveTo(4, 64, 30, 18); x.fill();
    x.fillStyle = '#8a6a3a';
    x.beginPath(); x.arc(150, 64, 5, 0, TAU); x.arc(362, 64, 5, 0, TAU); x.fill();
    x.strokeStyle = glow ? '#b85a10' : '#5a3a1a'; x.lineWidth = 3;
    if (glow) { x.shadowColor = 'rgba(255,150,40,1)'; x.shadowBlur = 6; }
    for (var l = 0; l < n; l++) {
      var y = 34 + l * 20, end = l === n - 1 && n < 4 ? 300 : 460;
      // A headline (shirorekha) and the letters hung below it.
      x.beginPath(); x.moveTo(48, y); x.lineTo(end, y); x.stroke();
      for (var s = 52; s < end - 6; s += 13 + (s * 7) % 9) {
        x.beginPath(); x.moveTo(s, y); x.lineTo(s + ((s * 3) % 5) - 2, y + 9 + (s % 4)); x.stroke();
        if ((s * 5) % 3 === 0) { x.beginPath(); x.arc(s + 5, y + 7, 3.5, 0, TAU); x.stroke(); }
      }
    }
    t.needsUpdate = true;
  };
  t.draw(4);
  return t;
}
// A number in Devanagari numerals, in gold, between double dandas.
var DIGITS = '०१२३४५६७८९';
function countTex() {
  var c = document.createElement('canvas');
  c.width = 256; c.height = 128;
  var t = new THREE.CanvasTexture(c), shown = -1;
  t.colorSpace = THREE.SRGBColorSpace;
  t.draw = function (n) {
    if (n === shown) return;
    shown = n;
    var x = c.getContext('2d'), s = String(n).split('').map(function (d) { return DIGITS[+d]; }).join('');
    x.clearRect(0, 0, 256, 128);
    x.font = '600 72px "Noto Serif Devanagari", "Kohinoor Devanagari", "Mangal", serif';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.shadowColor = 'rgba(255,150,40,1)'; x.shadowBlur = 14;
    x.fillStyle = '#ffe6a8';
    x.fillText('॥' + s + '॥', 128, 70);
    x.fillText('॥' + s + '॥', 128, 70);
    t.needsUpdate = true;
  };
  t.draw(0);
  if (document.fonts && document.fonts.load) document.fonts.load('600 72px "Noto Serif Devanagari"', '॥१००॥').then(function () { var n = shown; shown = -1; t.draw(n); }, function () {});
  return t;
}

// ── Raghubar's city ─────────────────────────────────────────────────────
// A terrace, a wall with a gate at its middle, and temples and towers
// rising behind it, highest at the palace in the centre; pennants on top.
// In units of its width (1); the gate faces +z at (0, 0.12, 0.16).
function ayodhya() {
  var G = '#ffd88a', W = '#fff0d0', S = '#ffb868', P = '#ff8a3a', parts = [];
  function box(w, h, d, x, y, z, col) { parts.push(tinted(new THREE.BoxGeometry(w, h, d).translate(x, y, z), col)); }
  function flag(x, y) {
    var g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([x, y, 0, x, y - 0.035, 0, x + 0.06, y - 0.017, 0], 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    parts.push(tinted(g, P), tinted(new THREE.CylinderGeometry(0.002, 0.002, 0.06, 4).translate(x, y - 0.025, 0), G));
  }
  function spire(x, z, base, h, r, col) {
    parts.push(tinted(new THREE.CylinderGeometry(r, r * 1.05, base, 10).translate(x, base / 2, z), W));
    parts.push(lathe(x, z, [[r * 1.1, base], [r * 1.15, base + h * 0.15], [r * 0.95, base + h * 0.45], [r * 0.55, base + h * 0.75],
                            [r * 0.2, base + h * 0.92], [0, base + h]], col));
    flag(x, base + h + 0.06);
  }
  box(1.0, 0.04, 0.34, 0, 0.02, 0, S);
  // The wall, either side of the gate, and the gate's two towers and arch.
  box(0.38, 0.12, 0.02, -0.27, 0.1, 0.15, W);
  box(0.38, 0.12, 0.02, 0.27, 0.1, 0.15, W);
  spire(-0.075, 0.15, 0.2, 0.1, 0.025, G);
  spire(0.075, 0.15, 0.2, 0.1, 0.025, G);
  parts.push(tinted(new THREE.TorusGeometry(0.05, 0.01, 6, 20, Math.PI).translate(0, 0.12, 0.155), G));
  // Temples and towers behind, rising to the palace.
  for (var k = -4; k <= 4; k++) {
    if (k === 0) continue;
    var x = k * 0.105, h = 0.16 + 0.22 * (1 - Math.abs(k) / 5) + (k % 2 ? 0.04 : 0);
    spire(x, -0.02 + (k % 2) * 0.05, h, 0.12 + 0.06 * (1 - Math.abs(k) / 5), 0.03, k % 2 ? G : W);
  }
  box(0.2, 0.26, 0.14, 0, 0.13, -0.04, W);
  spire(0, -0.04, 0.26, 0.3, 0.06, G);
  spire(-0.09, -0.01, 0.24, 0.1, 0.022, G);
  spire(0.09, -0.01, 0.24, 0.1, 0.022, G);
  return parts;
}

// A pair of padukas: the guru's wooden sandals, a knob on each.
function padukas(col) {
  var out = [];
  [-0.09, 0.09].forEach(function (x) {
    out.push(ball([x, 0.02, 0], 0.07, col, [0.75, 0.22, 1.7]), limb([x, 0.03, 0.05], [x, 0.09, 0.05], 0.012, 0.012, col)[0], ball([x, 0.1, 0.05], 0.022, col));
  });
  return merge(out);
}

// A thorny vine rising from the sea round a point and arching in over it:
// the curve in a frame whose x is out from the centre; thorns all along.
function vine(r, rad, h, twist) {
  var pts = [[rad, -0.6, 0], [rad * 1.02, h * 0.35, 0.15 * twist], [rad * 0.85, h * 0.75, 0.35 * twist], [rad * 0.45, h, 0.6 * twist],
             [rad * 0.1, h * 0.92, 0.75 * twist]];
  var parts = [tube(pts, 0.1, 0.03, '#2a1416')], curve = new THREE.CatmullRomCurve3(pts.map(function (p) { return new THREE.Vector3(p[0], p[1], p[2]); }));
  var p = new THREE.Vector3(), tan = new THREE.Vector3(), side = new THREE.Vector3();
  for (var k = 0; k < 16; k++) {
    var t = 0.08 + k / 16 * 0.86;
    curve.getPointAt(t, p);
    curve.getTangentAt(t, tan);
    side.set(r() - 0.5, r() - 0.5, r() - 0.5).cross(tan).normalize();
    var cone = new THREE.ConeGeometry(0.045 * (1 - t * 0.5), 0.3 * (1 - t * 0.4), 5).translate(0, 0.15, 0);
    cone.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(UP, side)).translate(p.x, p.y, p.z);
    parts.push(tinted(cone, '#3a1418'));
  }
  return merge(parts);
}

// ── Building ────────────────────────────────────────────────────────────
// B: { world, r, small, flameTex, SHOTS, SWELL, height, SHRINE, toShrine }
export function build(B) {
  var world = B.world, r = B.r, small = B.small;
  var A = seaFrames(), HF = homeFrame(B), cast = stage(world, r), fig = cast.fig, comet = cast.comet;
  var tmp = new THREE.Vector3(), tmp2 = new THREE.Vector3(), tmp3 = new THREE.Vector3(), ctl = new THREE.Vector3(), k, j;
  function v(a) { return new THREE.Vector3().fromArray(a); }
  function sprite(map, color, scale, order, parent, normal) {
    var o = { map: map, color: color, opacity: 0 };
    var s = new THREE.Sprite(new THREE.SpriteMaterial(normal ? Object.assign(o, { transparent: true, depthWrite: false }) : additive(o)));
    s.scale.setScalar(scale);
    s.renderOrder = order || 12;
    s.visible = false;
    (parent || world).add(s);
    return s;
  }
  function show(s, a) { s.visible = a > 0.002; s.material.opacity = a; }
  function yawTo(P, Q) { return Math.atan2(Q.x - P.x, Q.z - P.z); }
  function place(lf, at, yaw, sc) {
    lf.group.position.copy(at);
    lf.group.rotation.y = yaw;
    if (sc.length) lf.group.scale.set(sc[0], sc[1], sc[2]); else lf.group.scale.setScalar(sc);
    lf.group.updateMatrixWorld(true);
    return lf;
  }
  // A figure on a lotus (the lotus's own scale ls), the figure's feet at `at`.
  function onLotus(parts, at, yaw, sc, o, ls) {
    var f = place(fig(parts, o), at, yaw, sc);
    var l = place(fig(lotus(1.0, 0.3), { count: small ? 1200 : 2500, size: o.size, whirl: 1 }), at.clone().addScaledVector(UP, -0.36 * ls / 1.6), yaw, ls);
    return { f: f, l: l, set: function (a, al) { f.set(a, al); l.set(a, al); } };
  }
  // Points with a colour and an alpha each (vertexColors, rgba).
  function dots(n, size, normal, order) {
    var pos = new Float32Array(n * 3), col = new Float32Array(n * 4), geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 4));
    var m = { size: size, map: cast.dotTex, vertexColors: true, transparent: true, depthWrite: false };
    var pts = new THREE.Points(geo, new THREE.PointsMaterial(normal ? m : additive(m)));
    pts.frustumCulled = false;
    pts.renderOrder = order || 12;
    pts.visible = false;
    world.add(pts);
    return { pts: pts, pos: pos, col: col, geo: geo,
             set: function (i, p, c, a) { pos[i * 3] = p.x; pos[i * 3 + 1] = p.y; pos[i * 3 + 2] = p.z; col[i * 4] = c.r; col[i * 4 + 1] = c.g; col[i * 4 + 2] = c.b; col[i * 4 + 3] = a; },
             done: function (vis) { pts.visible = vis; geo.attributes.position.needsUpdate = true; geo.attributes.color.needsUpdate = true; } };
  }
  var warm = softSprite('rgba(255,225,160,1)', 'rgba(255,140,40,0)'), dot = cast.dotTex;
  var smokeTex = softSprite('rgba(46,40,58,0.85)', 'rgba(46,40,58,0)'), cloudTex = softSprite('rgba(255,246,232,0.85)', 'rgba(255,236,210,0)');
  var glint = starTex(), rings = ringTex(), rays = raysTex();
  var col = new THREE.Color(), col2 = new THREE.Color(), GOLD = new THREE.Color('#ffd27a');

  // ── The boat and the devotee ──────────────────────────────────────────
  var boat = new THREE.Group();
  var wood = new THREE.MeshLambertMaterial({ color: '#6a4426', emissive: '#1a0e06', side: THREE.DoubleSide, transparent: true, opacity: 0 });
  var rimMat = new THREE.MeshLambertMaterial({ color: '#9a6a3a', emissive: '#2a1808', transparent: true, opacity: 0 });
  var hull = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 10, 0, TAU, Math.PI / 2, Math.PI / 2), wood);
  hull.scale.set(0.8, 0.5, 1.9);
  hull.position.y = 0.3;
  var rim = new THREE.Mesh(new THREE.TorusGeometry(1, 0.05, 6, 40).rotateX(Math.PI / 2), rimMat);
  rim.scale.set(0.8, 1, 1.9);
  rim.position.y = 0.3;
  boat.add(hull, rim);
  var devotee = fig(bhakt(), { count: small ? 2500 : 5000, size: 0.02, whirl: 0.6 }, boat);
  devotee.group.position.set(0, -0.05, -0.2);
  var lamp = sprite(B.flameTex, '#ffd27a', 0.5, 13, boat), lampGlow = sprite(warm, '#ffb050', 1.8, 12, boat);
  lamp.position.set(0, 0.55, 1.55);
  lampGlow.position.copy(lamp.position);
  boat.visible = false;
  world.add(boat);
  // Where it lies in each verse and what it points at (set below).
  var BOAT = [];
  function devoteeAt(key, out) { return devotee.group.localToWorld(out.copy(v(BHAKT_AT[key]))); }

  // ── 33: the song; the shades of past births; the way to Ram ───────────
  var a34 = A[0], H34 = a34.L(-2.4, 0.35, 19.5), RAM34 = a34.L(-1.2, 0.32, 34);
  BOAT[0] = { p: a34.L(1.2, 0, 15), to: H34 };
  var hanu34 = onLotus(hanumanBody().concat(hanumanArm('fold')), H34, yawTo(H34, BOAT[0].p), 1.9,
                       { count: small ? 4500 : 9000, size: 0.02, whirl: 1.4, halo: B.flameTex, haloColor: '#ffb050' }, 1.6);
  var heart34 = hanu34.f.group.localToWorld(new THREE.Vector3(0, 1.5, 0.15));
  var ram34 = onLotus(ram(), RAM34, yawTo(RAM34, a34.L(0, 0, 0)), 2.3, { count: small ? 4000 : 8000, size: 0.05, whirl: 1.6, halo: B.flameTex, haloColor: '#a0c0ff' }, 2.2);
  ram34.f.uniforms.uTint.value.setRGB(0.6, 0.72, 0.95);
  var ramHalo34 = sprite(rings, '#e0ecff', 3.2, 11);
  ramHalo34.position.copy(ram34.f.group.localToWorld(new THREE.Vector3(0, 1.95, -0.15)));
  var shades = [];
  for (k = 0; k < 6; k++) {
    var sp = a34.L(2.8 + 1.7 * k, 0.05, 18.5 + 5 * k);
    var sh = place(fig(bhakt(), { count: small ? 1100 : 2200, size: 0.035, whirl: 1.2 }), sp, yawTo(sp, H34), 1.3);
    sh.uniforms.uTint.value.setRGB(0.5, 0.52, 0.62);
    var smk = sprite(smokeTex, '#ffffff', 2.4, 10, null, true), fl = sprite(glint, '#ffe0a0', 1.4, 13);
    smk.position.copy(sp).addScaledVector(UP, 1.9);
    fl.position.copy(sp).addScaledVector(UP, 0.9);
    shades.push({ f: sh, smoke: smk, flash: fl, base: sp });
  }
  var songs = [];
  for (k = 0; k < 3; k++) songs.push(comet('#ffe2a8', small ? 24 : 36, 6));
  // The way: on the water, from the boat's bow past Hanuman to Ram's lotus.
  var wayCurve = new THREE.CatmullRomCurve3([a34.L(0.4, 0, 16.6), a34.L(-1.4, 0, 18.4), H34.clone().addScaledVector(a34.F, 1.2),
                                             a34.L(-2.2, 0, 26), RAM34.clone().addScaledVector(a34.F, -1.6)]);
  var NW = small ? 90 : 160, way = dots(NW, 0.55, false, 11), wayPts = wayCurve.getSpacedPoints(NW - 1);

  // ── 34: the city; the flame rising; the child ─────────────────────────
  var b35 = A[1], CITY_SC = 26, CITY = b35.L(-6, 13.5, 85), CHILD = b35.L(-3.0, 0.3, 14);
  BOAT[1] = { p: b35.L(-0.3, 0, 13.5), to: b35.L(-2, 0, 22) };
  var city = place(fig(ayodhya(), { count: small ? 5000 : 9000, size: 0.012, scaleSize: true, whirl: 0.3, center: [0, 0.2, 0] }),
                   CITY, b35.face, CITY_SC);
  city.uniforms.uTint.value.setRGB(0.95, 0.6, 0.28);
  var cityGlow = sprite(warm, '#ffd890', CITY_SC * 1.5, 10);
  cityGlow.position.copy(CITY).addScaledVector(UP, CITY_SC * 0.18);
  var clouds = [];
  for (k = 0; k < 6; k++) {
    var cl = sprite(cloudTex, '#ffffff', CITY_SC * (0.45 + 0.15 * (k % 3)), 9, null, true);
    cl.position.copy(CITY).addScaledVector(b35.R, (k / 5 - 0.5) * CITY_SC * 1.1).addScaledVector(UP, -CITY_SC * (0.03 + 0.03 * (k % 2)))
      .addScaledVector(b35.F, -2 + (k % 3));
    clouds.push(cl);
  }
  var GATE = city.group.localToWorld(new THREE.Vector3(0, 0.12, 0.16));
  var gateFlash = sprite(warm, '#fff0c0', 16, 13), gateRing = sprite(rings, '#ffe0a0', 6, 13);
  gateFlash.position.copy(GATE);
  gateRing.position.copy(GATE);
  var soul = comet('#ffc870', small ? 50 : 80, 10), down = comet('#ffd890', small ? 40 : 60, 8);
  // The flame itself, at the comet's head: his lamp's flame, rising.
  var soulFlame = sprite(B.flameTex, '#ffd27a', 0.9, 15), soulGlow = sprite(warm, '#ffb050', 3, 14);
  var child = onLotus(bhakt({ body: '#ffd0a4', cloth: '#ffd890', gold: '#ffe0a0' }), CHILD, yawTo(CHILD, b35.L(0, 0, 0)), 0.95,
                      { count: small ? 1500 : 3000, size: 0.016, whirl: 0.8, halo: B.flameTex, haloColor: '#ffc070' }, 1.3);
  var birthGlow = sprite(warm, '#ffe0a0', 3.5, 12);
  birthGlow.position.copy(CHILD).addScaledVector(UP, 0.6);
  var bhaktWord = sprite(wordTex('हरि भक्त', 512, 160, 96), '#ffffff', 1, 14, null, true);
  bhaktWord.scale.set(3.0, 0.94, 1);
  bhaktWord.position.copy(CHILD).addScaledVector(UP, 2.1);

  // ── 35: the scattered mind; the aarti; the reflection; the lotuses ────
  var c36 = A[2], H36 = c36.L(-1.6, 0.4, 19);
  BOAT[2] = { p: c36.L(1.8, 0, 15.5), to: H36 };
  var yaw36 = yawTo(H36, BOAT[2].p);
  var guru36 = onLotus(hanumanSeated(), H36, yaw36, 1.9, { count: small ? 4500 : 9000, size: 0.02, whirl: 1.3, halo: B.flameTex, haloColor: '#ffb050' }, 1.8);
  // His likeness in the stilled sea: the same form upside down, drawn over
  // the water rather than hidden under it.
  var refl36 = place(fig(hanumanSeated(), { count: small ? 2500 : 5000, size: 0.026, whirl: 1.3 }), new THREE.Vector3(H36.x, -H36.y - 0.1, H36.z), yaw36, [1.9, -1.9, 1.9]);
  refl36.uniforms.uTint.value.setRGB(0.85, 0.7, 0.5);
  refl36.group.traverse(function (m) { if (m.material) m.material.depthTest = false; m.renderOrder = 9; });
  var NM = small ? 22 : 36, mind = [];
  for (k = 0; k < NM; k++) {
    var hue = (k * 0.137) % 1;
    mind.push({ s: sprite(dot, '#' + col.setHSL(hue, 0.85, 0.62).getHexString(), 0.34, 13),
                c: new THREE.Vector3((r() - 0.3) * 6, 1 + r() * 3.2, (r() - 0.5) * 4), ph: r() * TAU, sp: 0.4 + r() * 0.8, at: r() * 0.5 });
  }
  var plate = new THREE.Group(), plateFlames = [];
  var disc = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.19, 0.03, 20), new THREE.MeshBasicMaterial({ color: '#e8b040', transparent: true, opacity: 0 }));
  plate.add(disc);
  for (k = 0; k < 5; k++) {
    var pf = sprite(B.flameTex, '#ffd27a', 0.2, 14, plate), pa = k / 4 * TAU;
    pf.position.set(k === 4 ? 0 : Math.cos(pa) * 0.12, 0.1, k === 4 ? 0 : Math.sin(pa) * 0.12);
    plateFlames.push(pf);
  }
  var plateGlow = sprite(warm, '#ffc060', 1.6, 12, plate);
  plateGlow.position.y = 0.12;
  plate.scale.setScalar(2);
  plate.visible = false;
  world.add(plate);
  // The circle it makes before him, facing us, and the trail it leaves.
  var AARTI = H36.clone().addScaledVector(BOAT[2].p.clone().sub(H36).setY(0).normalize(), 2.3).addScaledVector(UP, 1.1), AR = 0.8;
  var NT = 60, trail = dots(NT, 0.26, false, 13);
  var NL = small ? 30 : 48, lotuses = [], lotusMap = lotusTex(), MID36 = H36.clone().lerp(BOAT[2].p, 0.5);
  for (k = 0; k < NL; k++) {
    var lr = 2.2 + Math.pow(r(), 0.7) * 22, la = r() * TAU;
    lotuses.push({ s: sprite(lotusMap, '#ffffff', 1, 10, null, true), x: MID36.x + Math.cos(la) * lr, z: MID36.z + Math.sin(la) * lr,
                   at: lr / 24 * 0.7, sz: 0.9 + r() * 0.7 });
  }

  // ── 36: the thorns; the pain; the call; Hanuman and his sweep ─────────
  var d37 = A[3];
  BOAT[3] = { p: d37.L(0, 0, 16), to: d37.L(0.4, 0, 0) };
  var NV = 11, vines = [], vineMat = new THREE.MeshLambertMaterial({ vertexColors: true, emissive: '#180406', transparent: true, opacity: 0 });
  for (k = 0; k < NV; k++) {
    var th = (k + 0.3 * r()) / NV * TAU, pivot = new THREE.Group(), vm = new THREE.Mesh(vine(r, 2.1, 3.2 + r() * 1.3, r() < 0.5 ? -1 : 1), vineMat.clone());
    // Vine frame x is out from the boat: turn it to its angle.
    pivot.position.copy(BOAT[3].p);
    pivot.rotation.y = th;
    pivot.add(vm);
    pivot.visible = false;
    world.add(pivot);
    vines.push({ p: pivot, m: vm, th: th, at: th / TAU, burst: sprite(glint, '#ff9a40', 1.2, 13) });
  }
  // The sweep of the mace: a ring round the boat lit behind its head.
  var sweepU = { uHead: { value: 0 }, uA: { value: 0 } };
  var sweep = new THREE.Mesh(new THREE.RingGeometry(1.2, 3.6, 120, 1).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
    uniforms: sweepU, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    vertexShader: 'varying vec2 vP; void main(){ vP = vec2(position.x, -position.z); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: 'uniform float uHead; uniform float uA; varying vec2 vP;\n' +
      'void main(){ float a = atan(vP.y, vP.x); if (a < 0.0) a += 6.2831853; float d = uHead - a; if (d < 0.0) discard;\n' +
      ' float r = length(vP), band = smoothstep(1.2, 2.1, r) * (1.0 - smoothstep(2.6, 3.6, r));\n' +
      ' float al = exp(-d * 1.1) * band * uA; gl_FragColor = vec4(vec3(1.0, 0.84, 0.5) * 2.0, al); }'
  }));
  sweep.position.copy(BOAT[3].p).addScaledVector(UP, 1.9);
  // Tipped towards us, so the swing reads as a wide arc, not a line.
  sweep.quaternion.setFromAxisAngle(d37.R, 0.5);
  sweep.renderOrder = 13;
  sweep.visible = false;
  world.add(sweep);
  var SKY37 = d37.L(-8, 15, 38), LAND37 = d37.L(-1.6, 0.3, 19.6), CTL37 = d37.L(-7, 7, 25);
  var hanu37 = fig(hanuman(), { count: small ? 4500 : 9000, size: 0.02, whirl: 1.4, halo: B.flameTex, haloColor: '#ffb050' });
  hanu37.group.scale.setScalar(1.9);
  var lotus37 = place(fig(lotus(1.0, 0.3), { count: small ? 1200 : 2500, size: 0.02, whirl: 1 }), LAND37.clone().addScaledVector(UP, -0.36), 0, 1.6);
  var land37 = sprite(rings, '#ffe0a0', 2, 13), call37 = comet('#fff0d0', small ? 40 : 60, 7);
  land37.position.copy(LAND37).addScaledVector(UP, 0.2);
  var PAIN = ['head', 'heart', 'palms', 'mouth'], pains = PAIN.map(function (p, i) {
    return { key: p, s: sprite(warm, '#ff3020', 0.9, 14), ph: i * 1.7 };
  });

  // ── 37: जय three times; the guru; the padukas; grace ──────────────────
  var e38 = A[4], G38 = e38.L(-1.4, 0.4, 19);
  BOAT[4] = { p: e38.L(1.9, 0, 15.6), to: G38 };
  var guru38 = onLotus(hanumanSeated(), G38, yawTo(G38, BOAT[4].p), 1.9, { count: small ? 4500 : 9000, size: 0.02, whirl: 1.3, halo: B.flameTex, haloColor: '#ffb050' }, 1.8);
  var guruHand = guru38.f.group.localToWorld(v(HANU_SEATED_BLESS)), guruHalo = sprite(rings, '#ffe8b0', 2.2, 11);
  guruHalo.position.copy(guru38.f.group.localToWorld(new THREE.Vector3(0, 1.2, -0.1)));
  var jaiTex = glyphTex('जय'), JAI = [e38.L(-3.2, 7.4, 24), e38.L(0, 9.4, 24), e38.L(3.2, 7.4, 24)];
  var jais = JAI.map(function (p) {
    var s = sprite(jaiTex, '#ff9a30', 3, 15, null, true), ring = sprite(rings, '#ffe0a0', 2, 14), fl = sprite(warm, '#ffd890', 7, 12);
    s.position.copy(p);
    ring.position.copy(p);
    fl.position.copy(p);
    return { s: s, ring: ring, fl: fl, p: p };
  });
  var PAD38 = e38.L(0.25, 0.32, 17.5);
  var paduka = new THREE.Mesh(padukas('#ffd890'), new THREE.MeshLambertMaterial({ vertexColors: true, emissive: '#a06a18', transparent: true, opacity: 0 }));
  paduka.position.copy(PAD38).addScaledVector(UP, 0.15);
  paduka.rotation.y = yawTo(PAD38, BOAT[4].p);
  paduka.scale.setScalar(3.2);
  paduka.visible = false;
  world.add(paduka);
  var padLotus = place(fig(lotus(1.0, 0.3), { count: small ? 1000 : 2000, size: 0.018, whirl: 0.8 }), PAD38.clone().addScaledVector(UP, -0.14), 0, 1.0);
  var padGlow = sprite(warm, '#ffd890', 2.4, 12);
  padGlow.position.copy(paduka.position).addScaledVector(UP, 0.2);
  var graces = [], headHalo = sprite(rings, '#fff0c0', 0.8, 14);
  for (k = 0; k < 3; k++) graces.push(comet('#fff0c8', small ? 24 : 36, 5));

  // ── 38: the cage; the mala of a hundred; the count; bliss ─────────────
  var f39 = A[5];
  BOAT[5] = { p: f39.L(0, 0, 16), to: f39.L(0.3, 0, 0) };
  var CAGE = BOAT[5].p, NB = 14, bars = [], cageMat = new THREE.MeshLambertMaterial({ color: '#3c3a44', emissive: '#0c0a12', transparent: true, opacity: 0 });
  var barGeo = new THREE.CylinderGeometry(0.05, 0.05, 3.5, 6).translate(0, 1.75, 0);
  for (k = 0; k < NB; k++) {
    var ba = k / NB * TAU, bar = new THREE.Mesh(barGeo, cageMat), dir = new THREE.Vector3(Math.cos(ba), 0, Math.sin(ba));
    bar.position.copy(CAGE).addScaledVector(dir, 1.8).addScaledVector(UP, -0.3);
    bar.visible = false;
    world.add(bar);
    bars.push({ m: bar, base: bar.position.clone(), dir: dir, spin: (r() - 0.5) * 4 });
  }
  var hoops = [0.05, 3.15].map(function (y) {
    var hp = new THREE.Mesh(new THREE.TorusGeometry(1.8, 0.07, 6, 48).rotateX(Math.PI / 2), cageMat);
    hp.position.copy(CAGE).addScaledVector(UP, y);
    hp.visible = false;
    world.add(hp);
    return hp;
  });
  var NBEAD = 100, mala = dots(NBEAD, 0.26, true, 13), beadAt = [];
  for (k = 0; k < NBEAD; k++) {
    var ma = Math.PI / 2 + k / NBEAD * TAU;
    // A ring round the cage, its near side dipped so it reads as a ring.
    beadAt.push(CAGE.clone().addScaledVector(f39.R, Math.cos(ma) * 3.0).addScaledVector(f39.F, -Math.sin(ma) * 2.2).addScaledVector(UP, 1.4 - Math.sin(ma) * 0.55));
  }
  var beadHead = sprite(warm, '#ffd890', 0.9, 14), counter = countTex(), countS = sprite(counter, '#ffffff', 1, 15, null, true);
  countS.scale.set(2.6, 1.3, 1);
  countS.position.copy(CAGE).addScaledVector(UP, 4.6);
  var freeFlash = sprite(warm, '#fff0c8', 14, 14), freeRing = sprite(rings, '#ffe0a0', 3, 14);
  freeFlash.position.copy(CAGE).addScaledVector(UP, 1.4);
  freeRing.position.copy(freeFlash.position);
  var blissRays = sprite(rays, '#ffe0a0', 5, 11), blissGlow = sprite(warm, '#ffe8b0', 6, 11);
  var NJ = small ? 90 : 160, joyMotes = dots(NJ, 0.14, false, 13), joySeed = [];
  for (k = 0; k < NJ; k++) joySeed.push([r() * TAU, 0.3 + r() * 1.6, r()]);

  // ── 39: the pothi; the verses rising; the ring; Shiva's witness ───────
  var g40 = A[6];
  BOAT[6] = { p: g40.L(1.0, 0, 15.5), to: g40.L(-4, 0, 6) };
  var pothi = new THREE.Group(), pothiLeaf = leafTex(true);
  pothi.add(new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.07, 0.17), new THREE.MeshLambertMaterial({ color: '#c8a060', emissive: '#3a2810', transparent: true, opacity: 0 })));
  var leafMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.16).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: pothiLeaf, transparent: true, opacity: 0, depthWrite: false }));
  leafMesh.position.y = 0.04;
  pothi.add(leafMesh);
  var leafGlow = sprite(warm, '#ffd890', 1.2, 12, pothi);
  leafGlow.position.y = 0.1;
  // On a little stand before him in the boat, tipped towards him.
  pothi.position.set(0, 0.62, 0.5);
  pothi.rotation.set(-0.5, Math.PI, 0);
  pothi.visible = false;
  boat.add(pothi);
  var title40 = sprite(wordTex('श्री हनुमान चालीसा', 1024, 160, 92), '#ffffff', 1, 14, null, true);
  title40.scale.set(4.2, 0.66, 1);
  var CIRC = g40.L(1.0, 4.6, 16.4), CR = 1.9, NVERSE = 43, verses = [];
  for (k = 0; k < NVERSE; k++) {
    var va = Math.PI / 2 - k / NVERSE * TAU;
    verses.push({ s: sprite(glint, '#ffe8b0', 0.42, 14), slot: CIRC.clone().addScaledVector(g40.R, Math.cos(va) * CR).addScaledVector(UP, Math.sin(va) * CR) });
  }
  var siddhiRing = sprite(rings, '#ffe6a8', CR * 2 / 0.86, 13), siddhiRays = sprite(rays, '#ffd890', CR * 3.2, 11), siddhiGlow = sprite(warm, '#ffe0a0', CR * 3, 11);
  siddhiRing.position.copy(CIRC);
  siddhiRays.position.copy(CIRC);
  siddhiGlow.position.copy(CIRC);
  var SHIVA = g40.L(6, 4, 170), SHIVA_SC = 10.5;
  var shiva = place(fig(shivaEmblem(), { count: small ? 4000 : 8000, size: 0.022, scaleSize: true, whirl: 0.6, center: [0, 1.8, 0] }), SHIVA, g40.face, SHIVA_SC);
  shiva.uniforms.uTint.value.setRGB(0.72, 0.8, 1.0);
  var EYE = shiva.group.localToWorld(new THREE.Vector3(0, 2.95, 0.1)), eye = sprite(eyeTex(), '#ffffff', 1, 13), eyeGlow = sprite(warm, '#e8f0ff', 40, 10);
  eye.position.copy(EYE);
  eyeGlow.position.copy(EYE);
  var witness = comet('#eef4ff', small ? 60 : 100, 8);

  // ── 40: Tulsidas; his leaf; Hanuman into his heart ────────────────────
  var TULP = HF.L(TUL[0], HF.G(TUL[0], TUL[1]), TUL[1]);
  var tul = fig(tulsidas(), { count: small ? 3000 : 6000, size: 0.016, whirl: 0.8, halo: B.flameTex, haloColor: '#ffe0b0' });
  place(tul, TULP, HF.outYaw, 1.35);
  var tulHeart = tul.group.localToWorld(v(BHAKT_AT.heart));
  var tulLeaf = leafTex(false), leaf41 = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.16).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ map: tulLeaf, transparent: true, opacity: 0, depthWrite: false }));
  leaf41.position.copy(TULP).addScaledVector(HF.out, 0.75).addScaledVector(UP, 0.3);
  leaf41.rotation.set(0, HF.outYaw + Math.PI, 0);
  leaf41.rotateX(0.35);
  leaf41.visible = false;
  world.add(leaf41);
  var HAN41 = TULP.clone().addScaledVector(HF.side, 1.2).addScaledVector(HF.out, 1.3);
  var hanu41 = fig(hanumanBody().concat(hanumanArm('bless'), hanumanArm('hip')), { count: small ? 4000 : 8000, size: 0.018, whirl: 1.2, halo: B.flameTex, haloColor: '#ffb050' });
  var heartGlow = sprite(warm, '#ffd890', 1.4, 13), heartRing = sprite(rings, '#ffe8b0', 0.8, 14);
  heartGlow.position.copy(tulHeart);
  heartRing.position.copy(tulHeart);

  // ── The doha: the wind; Hanuman; Ram, Lakshman and Sita; into us ─────
  function darbarAt(dx, dz, lift) {
    var p = darbarL(dx, dz);
    return HF.L(p[0], HF.G(p[0], p[1]) + lift, p[1]);
  }
  var RAM42 = darbarAt(0, 0.4, 1.0), LAK42 = darbarAt(1.35, 0.6, 0.95), SITA42 = darbarAt(-1.3, 0.6, 0.95), HAN42 = darbarAt(0.45, -1.4, 0.6);
  var lordO = function (c) { return { count: small ? 3500 : 7000, size: 0.018, whirl: 1.4, halo: B.flameTex, haloColor: c }; };
  // They turn to whoever watches from the cliff top: darshan, face to face.
  var FACE42 = yawTo(RAM42, B.SHOTS.darbar42.pos);
  var ram42 = onLotus(ram(), RAM42, FACE42, 1.5, lordO('#a0c0ff'), 1.5);
  var lak42 = onLotus(lakshman(), LAK42, FACE42 - 0.15, 1.45, lordO('#ffc070'), 1.4);
  var sita42 = onLotus(sita(), SITA42, FACE42 + 0.15, 1.42, lordO('#ff9ab8'), 1.4);
  var hanu42 = onLotus(hanumanKneel(), HAN42, FACE42 + 0.5, 1.45, { count: small ? 4000 : 8000, size: 0.018, whirl: 2.2, halo: B.flameTex, haloColor: '#ffb050' }, 1.3);
  [ram42, sita42].forEach(function (x) { x.f.uniforms.uTint.value.setRGB(0.85, 0.85, 0.95); });
  var lords = [hanu42, ram42, sita42, lak42], lordHome = lords.map(function (x) { return x.f.group.position.clone(); }), lordScale = [1.45, 1.5, 1.42, 1.45];
  var aura42 = sprite(rings, '#ffe8b0', 2.2, 11), auraRays = sprite(rays, '#ffd890', 4.2, 10);
  aura42.position.copy(hanu42.f.group.localToWorld(new THREE.Vector3(0, 1.6, -0.15)));
  auraRays.position.copy(aura42.position);
  var lordGlow = sprite(warm, '#ffe0b0', 9, 10), CENTRE42 = RAM42.clone().addScaledVector(UP, 1.6);
  lordGlow.position.copy(CENTRE42);
  var NWIND = small ? 160 : 300, wind = dots(NWIND, 0.12, false, 12), windSeed = [];
  for (k = 0; k < NWIND; k++) windSeed.push([r() * TAU, r(), 0.5 + r()]);
  var orb = sprite(warm, '#fff0c8', 2.4, 16), orbStar = sprite(glint, '#ffffff', 1.6, 16);
  var warmth = sprite(warm, '#ffd8a0', 3, 20);
  warmth.material.depthTest = false;
  var sanctumGlow = sprite(warm, '#ffb060', 3.2, 12);
  sanctumGlow.position.copy(HF.L(0, 2.0, -1.6));

  // ── Each frame ─────────────────────────────────────────────────────────
  var camR = new THREE.Vector3(), camUp = new THREE.Vector3(), camF = new THREE.Vector3(), bp = new THREE.Vector3(), q = new THREE.Vector3();
  BOAT.forEach(function (bt) { bt.yaw = yawTo(bt.p, bt.to); });
  function bez(a, c, b, t, out) {
    var s = 1 - t;
    return out.copy(a).multiplyScalar(s * s).addScaledVector(c, 2 * s * t).addScaledVector(b, t * t);
  }
  function frame(u, time, dt, tr, camera, H) {
    function T(name) { return clamp(tr[name](u), 0, 1); }
    var calm = Math.max(tr.calm(u), 0.02);
    camR.set(1, 0, 0).applyQuaternion(camera.quaternion);
    camUp.set(0, 1, 0).applyQuaternion(camera.quaternion);
    camF.set(0, 0, -1).applyQuaternion(camera.quaternion);

    // ── The boat: where the shots are, it is (so it glides with us) ─────
    var wsum = 0, ys = 0, yc = 0;
    bp.set(0, 0, 0);
    for (k = 0; k < SEA_SHOTS.length; k++) {
      var w = T('shot_' + SEA_SHOTS[k]);
      if (w <= 0) continue;
      wsum += w;
      bp.addScaledVector(BOAT[k].p, w);
      ys += Math.sin(BOAT[k].yaw) * w;
      yc += Math.cos(BOAT[k].yaw) * w;
    }
    var bv = T('boatHome'), gone = T('soul35') * (1 - T('reborn36'));
    boat.visible = bv > 0.001 && wsum > 0.001;
    if (boat.visible) {
      bp.divideScalar(wsum);
      var wv = waveHeight(B.SWELL, bp.x, bp.z, time, calm), byaw = Math.atan2(ys, yc);
      boat.position.set(bp.x, wv.h + 0.16, bp.z);
      boat.rotation.set(0, byaw, 0);
      var fx = Math.sin(byaw), fz = Math.cos(byaw);
      boat.rotateX(-Math.atan(wv.dz * fz + wv.dx * fx) * 0.8);
      boat.rotateZ(Math.atan(wv.dx * -fz + wv.dz * fx) * 0.8);
      wood.opacity = rimMat.opacity = bv;
      wood.depthWrite = rimMat.depthWrite = bv > 0.5;
      // Bowing in 37, lifted in bliss in 38.
      devotee.group.rotation.x = smooth(0, 1, T('bow38')) * 0.5;
      devotee.group.position.y = -0.05 + smooth(0, 1, T('bliss39')) * 1.4;
      boat.updateMatrixWorld(true);
      devotee.set(1 - gone, bv * (1 - gone));
      var lit = bv * (1 - gone), flick = 0.85 + 0.15 * Math.sin(time * 11) * Math.sin(time * 6.7);
      show(lamp, lit * flick);
      show(lampGlow, lit * 0.5 * flick);
    } else devotee.set(0);

    // ── 33 ───────────────────────────────────────────────────────────────
    var sh34 = T('shades34'), so = T('song34'), h34 = T('hanu34'), fg = T('forget34'), pa = T('path34'), rm = T('ram34');
    shades.forEach(function (s, i) {
      var fk = smooth(i * 0.08, i * 0.08 + 0.5, fg);
      s.f.set(sh34 * (1 - fk * 0.9), sh34 * 0.7 * (1 - fk));
      show(s.smoke, sh34 * 0.6 * (1 - fk));
      s.smoke.position.copy(s.base).addScaledVector(UP, 1.9 + fk * 2.5 + Math.sin(time * 0.6 + i) * 0.1);
      s.smoke.scale.setScalar(2.4 * (1 + fk * 1.4));
      show(s.flash, Math.sin(Math.PI * fk) * 0.8 * sh34);
    });
    hanu34.set(h34, 1);
    if (so > 0.001 && boat.visible) {
      devoteeAt('mouth', tmp);
      songs.forEach(function (sg, i) {
        var st = (time * 0.42 + i / 3) % 1;
        ctl.copy(tmp).lerp(heart34, 0.5).addScaledVector(UP, 1.2 + 0.4 * Math.sin(time + i));
        sg(tmp, ctl, heart34, st, so * h34 * (1 - smooth(0.85, 1, st)), 0.3);
      });
    } else songs.forEach(function (sg) { sg(tmp, tmp, tmp, 0, 0, 0.3); });
    if (pa > 0.001) {
      for (k = 0; k < NW; k++) {
        var wp = wayPts[k], f0 = k / NW, on = smooth(f0 - 0.06, f0, pa * 1.06);
        q.set(wp.x, waveHeight(B.SWELL, wp.x, wp.z, time, calm).h + 0.06, wp.z);
        way.set(k, q, GOLD, on * (0.55 + 0.35 * Math.sin(time * 3 - k * 0.3)));
      }
      way.done(true);
    } else way.pts.visible = false;
    ram34.set(rm, 0.75);
    show(ramHalo34, smooth(0.5, 1, rm) * 0.6);

    // ── 34 ───────────────────────────────────────────────────────────────
    var ci = T('city35'), ri = T('rise35'), ga = T('gate35'), de = T('descend35'), bi = T('birth35'), ca = T('called35');
    city.set(ci, 0.55);
    show(cityGlow, ci * (0.12 + 0.25 * ga));
    clouds.forEach(function (c2) { show(c2, ci * 0.5); });
    if (boat.visible) devoteeAt('heart', tmp); else tmp.copy(BOAT[1].p).addScaledVector(UP, 0.9);
    ctl.copy(tmp).lerp(GATE, 0.5).addScaledVector(UP, 10).addScaledVector(A[1].R, -5);
    var sa = (ri > 0 ? 1 : 0) * (1 - smooth(0.9, 1, ri)) * ci;
    soul(tmp, ctl, GATE, ri, sa, 0.35);
    bez(tmp, ctl, GATE, 1 - Math.pow(1 - ri, 3), soulFlame.position);
    soulGlow.position.copy(soulFlame.position);
    show(soulFlame, sa * (ri < 1 ? 1 : 0));
    show(soulGlow, sa * 0.6 * (ri < 1 ? 1 : 0));
    soulFlame.scale.setScalar(lerp(0.9, 3.5, ri));
    soulGlow.scale.setScalar(lerp(3, 10, ri));
    show(gateFlash, ga * 0.7);
    show(gateRing, ga * 0.8);
    gateRing.scale.setScalar(6 + 30 * ga);
    ctl.copy(GATE).lerp(CHILD, 0.5).addScaledVector(UP, 6);
    tmp2.copy(CHILD).addScaledVector(UP, 0.6);
    down(GATE, ctl, tmp2, de, (de > 0 ? 1 : 0) * (1 - smooth(0.9, 1, de)) * ci, 0.3);
    child.set(bi, 1);
    show(birthGlow, Math.sin(Math.PI * clamp(de * 1.2 - 0.2, 0, 1)) * 0.8 + bi * 0.1);
    show(bhaktWord, ca);
    bhaktWord.position.copy(CHILD).addScaledVector(UP, 2.0 + 0.2 * ca + Math.sin(time * 0.8) * 0.04);

    // ── 35 ───────────────────────────────────────────────────────────────
    var h36 = T('hanu36'), mi = T('mind36'), ge = T('gather36'), aa = T('aarti36'), wa = T('wave36'), st36 = T('still36'), jo = T('joy36'), jon = T('joyOn36');
    guru36.set(h36, 1);
    refl36.set(h36 * st36, 0.32 * st36 * h36);
    // The aarti lamp: from his palms up to the circle, then round it three times.
    var palms = boat.visible ? devoteeAt('palms', tmp3) : tmp3.copy(BOAT[2].p);
    if (aa > 0.001) {
      var ang = 0;
      tmp.copy(AARTI).addScaledVector(UP, AR);
      if (wa < 0.15) plate.position.copy(palms).lerp(tmp, smooth(0, 1, wa / 0.15));
      else {
        ang = (wa - 0.15) / 0.85 * 3 * TAU;
        plate.position.copy(AARTI).addScaledVector(camR, Math.sin(ang) * AR).addScaledVector(UP, Math.cos(ang) * AR);
      }
      plate.visible = true;
      disc.material.opacity = aa;
      plateFlames.forEach(function (pf, i) { show(pf, aa * (0.8 + 0.2 * Math.sin(time * 12 + i * 2))); });
      show(plateGlow, aa * 0.6);
      for (k = 0; k < NT; k++) {
        var ta = ang - k / NT * TAU * 0.9;
        q.copy(AARTI).addScaledVector(camR, Math.sin(ta) * AR).addScaledVector(UP, Math.cos(ta) * AR);
        trail.set(k, q, GOLD, wa >= 0.15 ? aa * Math.pow(1 - k / NT, 2) * 0.9 * smooth(0, 0.05, ang / TAU - k / NT * 0.9) : 0);
      }
      trail.done(true);
    } else { plate.visible = false; trail.pts.visible = false; }
    // The mind: wandering, then gathered into the lamp's flame.
    mind.forEach(function (m, i) {
      var gk = smooth(m.at, m.at + 0.5, ge);
      if (mi < 0.002 || gk > 0.995) { m.s.visible = false; return; }
      tmp.copy(BOAT[2].p).addScaledVector(c36.R, m.c.x + Math.sin(time * m.sp + m.ph) * 1.2)
        .addScaledVector(UP, m.c.y + Math.sin(time * m.sp * 1.3 + m.ph * 2) * 0.5).addScaledVector(c36.F, m.c.z + Math.cos(time * m.sp * 0.8 + m.ph));
      tmp.lerp(palms, gk);
      m.s.position.copy(tmp);
      show(m.s, mi * (1 - gk * 0.3));
      m.s.scale.setScalar(0.34 * (1 - gk * 0.5));
    });
    lotuses.forEach(function (l) {
      var bl = smooth(l.at, l.at + 0.3, jo) * jon;
      if (bl < 0.002) { l.s.visible = false; return; }
      var sz = l.sz * bl;
      l.s.position.set(l.x, waveHeight(B.SWELL, l.x, l.z, time, calm).h + sz * 0.38, l.z);
      l.s.scale.setScalar(sz);
      show(l.s, smooth(0, 0.3, bl));
    });

    // ── 36 ───────────────────────────────────────────────────────────────
    var vi = T('vines37'), pn = T('pain37'), cl37 = T('call37'), co = T('come37'), h37 = T('hanu37'), cu = T('cut37'), he = T('heal37');
    vines.forEach(function (vn, i) {
      var fall = smooth(vn.at, vn.at + 0.12, cu * 1.12), grow = smooth(i * 0.04, i * 0.04 + 0.6, vi);
      vn.p.visible = grow > 0.002 && fall < 0.995;
      if (!vn.p.visible) { vn.burst.visible = false; return; }
      vn.p.scale.set(1, grow, 1);
      vn.p.position.copy(BOAT[3].p).addScaledVector(UP, -fall * 2.5);
      vn.p.rotation.set(0, vn.th, 0);
      vn.p.rotateZ(-fall * 1.1);
      vn.m.material.opacity = Math.min(1, grow * 1.5) * (1 - fall);
      vn.burst.position.copy(BOAT[3].p).addScaledVector(UP, 1.9).add(tmp.set(Math.cos(vn.th) * 2.1, 0, -Math.sin(vn.th) * 2.1));
      show(vn.burst, Math.sin(Math.PI * clamp(fall * 3, 0, 1)) * 0.9);
    });
    sweep.visible = cu > 0.001 && cu < 0.999;
    sweepU.uHead.value = cu * TAU * 1.12;
    sweepU.uA.value = h37 * (1 - smooth(0.85, 1, cu));
    if (boat.visible) devoteeAt('heart', tmp); else tmp.copy(BOAT[3].p);
    ctl.copy(tmp).lerp(SKY37, 0.5).addScaledVector(UP, 4);
    call37(tmp, ctl, SKY37, cl37, (cl37 > 0 ? 1 : 0) * (1 - smooth(0.9, 1, cl37)) * pn, 0.3);
    hanu37.set(h37, 1);
    if (h37 > 0.001) {
      var ce = smooth(0, 1, co);
      bez(SKY37, CTL37, LAND37, ce, hanu37.group.position);
      hanu37.group.rotation.set(0, yawTo(LAND37, BOAT[3].p) + cu * TAU, 0);
      if (co < 0.999) hanu37.group.rotateX(0.5 * (1 - ce));
    }
    lotus37.set(smooth(0.9, 1, co) * h37, 1);
    var lt = T('landed37');
    show(land37, Math.sin(Math.PI * lt) * 0.8 * h37);
    land37.scale.setScalar(2 + 6 * lt);
    pains.forEach(function (p) {
      if (pn < 0.002 || !boat.visible) { p.s.visible = false; return; }
      devoteeAt(p.key, p.s.position);
      p.s.position.addScaledVector(UP, he * (1.5 + p.ph * 0.3));
      p.s.material.color.set('#ff3020').lerp(col.set('#ffd070'), smooth(0, 0.5, he));
      show(p.s, pn * (0.45 + 0.35 * Math.sin(time * 5 + p.ph)) * (1 - smooth(0.4, 1, he)));
      p.s.scale.setScalar(0.7 + 0.2 * Math.sin(time * 5 + p.ph));
    });

    // ── 37 ───────────────────────────────────────────────────────────────
    var g38 = T('guru38'), jon38 = T('jaiOn38'), pd = T('paduka38'), gr = T('grace38');
    guru38.set(g38, 1);
    show(guruHalo, smooth(0.5, 1, g38) * 0.55);
    jais.forEach(function (jy, i) {
      var t = T('jai38_' + i), pop = smooth(0, 0.3, t);
      show(jy.s, pop * jon38);
      jy.s.scale.setScalar(lerp(2.6, 4.2, pop) + Math.sin(Math.PI * clamp(t / 0.4, 0, 1)) * 0.8);
      jy.s.position.copy(jy.p).addScaledVector(UP, t * 0.5);
      var rt = clamp(t / 0.5, 0, 1);
      show(jy.ring, Math.sin(Math.PI * rt) * 0.7 * jon38);
      jy.ring.scale.setScalar(2 + 9 * rt);
      show(jy.fl, (Math.sin(Math.PI * rt) * 0.5 + pop * 0.12) * jon38);
    });
    paduka.visible = pd > 0.001;
    paduka.material.opacity = pd;
    padLotus.set(pd, 1);
    show(padGlow, pd * (0.4 + 0.2 * Math.sin(time * 2)));
    if (gr > 0.001 && boat.visible) {
      devoteeAt('head', tmp2);
      graces.forEach(function (gc, i) {
        var st = (time * 0.35 + i / 3) % 1;
        ctl.copy(guruHand).lerp(tmp2, 0.5).addScaledVector(UP, 1.4);
        gc(guruHand, ctl, tmp2, st, gr * (1 - smooth(0.85, 1, st)), 0.35);
      });
      headHalo.position.copy(tmp2).addScaledVector(UP, 0.2);
      show(headHalo, gr * 0.7);
    } else { graces.forEach(function (gc) { gc(tmp, tmp, tmp, 0, 0, 0.3); }); headHalo.visible = false; }

    // ── 38 ───────────────────────────────────────────────────────────────
    var cg = T('cage39'), ml = T('mala39'), cn = T('count39'), fr = T('free39'), bl39 = T('bliss39');
    var fe = smooth(0, 1, fr);
    bars.forEach(function (b) {
      b.m.visible = cg > 0.001 && fr < 0.999;
      if (!b.m.visible) return;
      b.m.position.copy(b.base).addScaledVector(b.dir, fe * 6).addScaledVector(UP, Math.sin(Math.PI * fe) * 1.6 - fe * 2.5);
      b.m.rotation.set(0, 0, 0);
      b.m.rotateOnAxis(tmp.set(-b.dir.z, 0, b.dir.x), fe * b.spin);
    });
    hoops.forEach(function (hp, i) {
      hp.visible = cg > 0.001 && fr < 0.6;
      hp.scale.setScalar(1 + fe * 2.5);
      hp.position.y = (i ? 3.15 : 0.05) - fe * 2;
    });
    cageMat.opacity = cg * (1 - fe);
    var n100 = Math.round(cn * 100);
    if (ml > 0.001) {
      for (k = 0; k < NBEAD; k++) {
        var litB = k < n100 ? 1 : 0;
        col.set('#5a4030').lerp(col2.set('#ffd060'), litB).lerp(col2.set('#fff6d0'), fe * 0.6);
        mala.set(k, beadAt[k], col, ml * (0.75 + 0.25 * litB));
      }
      mala.done(true);
      if (n100 > 0 && n100 < 100) { beadHead.position.copy(beadAt[n100 - 1]); show(beadHead, ml * 0.8); } else beadHead.visible = false;
    } else { mala.pts.visible = false; beadHead.visible = false; }
    counter.draw(n100);
    show(countS, smooth(0, 0.05, cn) * ml * (1 - smooth(0.6, 1, fr) * 0.4));
    show(freeFlash, Math.sin(Math.PI * clamp(fr * 1.6, 0, 1)) * 0.85);
    show(freeRing, Math.sin(Math.PI * fr) * 0.8);
    freeRing.scale.setScalar(3 + 16 * fr);
    if (bl39 > 0.001 && boat.visible) {
      devoteeAt('heart', tmp);
      blissRays.position.copy(tmp).addScaledVector(camF, 0.4);
      blissGlow.position.copy(tmp);
      blissRays.material.rotation = time * 0.15;
      show(blissRays, bl39 * 0.55);
      show(blissGlow, bl39 * 0.4);
      for (k = 0; k < NJ; k++) {
        var js = joySeed[k], jt = (time * 0.18 + js[2]) % 1;
        q.copy(tmp).add(tmp2.set(Math.cos(js[0] + jt * 2) * js[1], -0.8 + jt * 4, Math.sin(js[0] + jt * 2) * js[1]));
        joyMotes.set(k, q, GOLD, bl39 * Math.sin(Math.PI * jt) * 0.8);
      }
      joyMotes.done(true);
    } else { blissRays.visible = blissGlow.visible = false; joyMotes.pts.visible = false; }

    // ── 39 ───────────────────────────────────────────────────────────────
    var bk = T('book40'), rd = T('read40'), si = T('siddhi40'), sv = T('shiva40'), ey = T('eye40');
    pothi.visible = bk > 0.001 && boat.visible;
    pothi.children[0].material.opacity = bk;
    leafMesh.material.opacity = bk;
    show(leafGlow, bk * (0.3 + 0.4 * rd * (1 - si)));
    if (pothi.visible) {
      leafMesh.getWorldPosition(tmp3);
      title40.position.copy(tmp3).addScaledVector(UP, 2.4);
      show(title40, smooth(0.3, 1, bk));
    } else title40.visible = false;
    verses.forEach(function (vs, i) {
      var t0 = i / NVERSE * 0.8, p = clamp((rd - t0) / 0.2, 0, 1);
      if (p <= 0 || bk < 0.002) { vs.s.visible = false; return; }
      ctl.copy(tmp3).lerp(vs.slot, 0.5).addScaledVector(UP, 1.5);
      bez(tmp3, ctl, vs.slot, smooth(0, 1, p), vs.s.position);
      show(vs.s, bk * (0.6 + 0.3 * Math.sin(time * 4 + i)) * (1 - si * 0.4));
      vs.s.scale.setScalar(0.42 * (1 - si * 0.3));
    });
    show(siddhiRing, bk * smooth(0, 0.4, si) * 0.85);
    show(siddhiGlow, bk * Math.sin(Math.PI * clamp(si * 1.4, 0, 1)) * 0.5 + bk * si * 0.15);
    show(siddhiRays, bk * si * 0.35);
    siddhiRays.material.rotation = time * 0.1;
    shiva.set(sv, 0.65);
    eye.scale.set(11, 11 * smooth(0, 1, ey) * 0.75 + 0.01, 1);
    show(eye, ey * 0.9);
    show(eyeGlow, ey * 0.25);
    ctl.copy(EYE).lerp(CIRC, 0.5).addScaledVector(UP, 20);
    witness(EYE, ctl, CIRC, ey, (ey > 0 ? 1 : 0) * (1 - smooth(0.9, 1, ey)) * sv, 0.3);

    // ── 40 ───────────────────────────────────────────────────────────────
    var tu = T('tulsi41'), lf = T('leaf41'), h41 = T('hanu41'), en = T('enter41'), ht = T('heart41');
    tul.set(tu, 1);
    leaf41.visible = tu > 0.001;
    leaf41.material.opacity = tu;
    tulLeaf.draw(Math.floor(lf * 4.999));
    hanu41.set(h41, 1);
    if (h41 > 0.001) {
      var ee = smooth(0, 1, en);
      hanu41.group.position.copy(HAN41).lerp(tmp.copy(tulHeart).addScaledVector(UP, -0.18), ee);
      hanu41.group.rotation.y = lerp(yawTo(HAN41, TULP), HF.outYaw, ee);
      hanu41.group.scale.setScalar(lerp(1.5, 0.2, ee));
    }
    show(heartGlow, ht * (0.55 + 0.15 * Math.sin(time * 2)) + Math.sin(Math.PI * en) * 0.4 * h41);
    show(heartRing, ht * 0.6);
    heartRing.scale.setScalar(0.8 + 0.1 * Math.sin(time * 2));

    // ── The doha ─────────────────────────────────────────────────────────
    var wn = T('wind42'), h42 = T('hanu42'), au = T('aura42'), lo = T('lord42'), dw = T('dwell42'), wm = T('warm42');
    var draw = smooth(0, 0.5, dw), fly = smooth(0.45, 1, dw);
    // The wind: a spiral drawing in to where he kneels.
    if (wn > 0.001) {
      for (k = 0; k < NWIND; k++) {
        var ws = windSeed[k], wr = lerp(8, 0.4, smooth(0, 1, h42 * 1.1 - ws[1] * 0.1)) * (0.5 + ws[2] * 0.5);
        var wa2 = ws[0] + time * (1.2 + ws[2]) + h42 * 6;
        q.copy(HAN42).add(tmp.set(Math.cos(wa2) * wr, 0.3 + ws[1] * 3.2, Math.sin(wa2) * wr));
        wind.set(k, q, GOLD, wn * 0.7);
      }
      wind.done(true);
    } else wind.pts.visible = false;
    // Hanuman, then Ram, Sita and Lakshman, each drawn in and then gone into
    // the one light that comes to us.
    lords.forEach(function (ld, i) {
      var form = i === 0 ? h42 : smooth((i - 1) * 0.15, (i - 1) * 0.15 + 0.6, lo);
      // Four figures stand close: soften each, and their halos, so they
      // read as figures and not as one blaze.
      ld.f.set(form, 0.85 * (1 - smooth(0.6, 1, draw)));
      if (ld.f.halo) ld.f.halo.material.opacity *= 0.35;
      ld.l.set(form, 0.5 * (1 - smooth(0.2, 0.6, draw)));
      ld.f.group.position.copy(lordHome[i]).lerp(CENTRE42, draw);
      ld.f.group.scale.setScalar(lordScale[i] * lerp(1, 0.15, draw));
    });
    show(aura42, au * 0.4 * (1 - draw));
    show(auraRays, au * 0.16 * (1 - draw));
    auraRays.material.rotation = time * 0.1;
    show(lordGlow, lo * 0.08 * (1 - draw) + Math.sin(Math.PI * clamp(draw * 1.6, 0, 1)) * 0.6);
    if (fly > 0.001 && fly < 0.999) {
      tmp.copy(camera.position).addScaledVector(camF, 1.6).addScaledVector(camUp, -0.5);
      ctl.copy(CENTRE42).lerp(tmp, 0.5).addScaledVector(UP, 1.2);
      bez(CENTRE42, ctl, tmp, smooth(0, 1, fly), orb.position);
      orbStar.position.copy(orb.position);
      show(orb, 0.9);
      show(orbStar, 0.9);
      orb.scale.setScalar(lerp(2.4, 1.2, fly));
    } else { orb.visible = orbStar.visible = false; }
    warmth.position.copy(camera.position).addScaledVector(camF, 0.6);
    warmth.scale.setScalar(3);
    show(warmth, wm * 0.45);
    show(sanctumGlow, smooth(0.8, 1, dw) * (0.5 + 0.1 * Math.sin(time * 2)));

    cast.update(time, camera, H);
  }
  return { frame: frame };
}
