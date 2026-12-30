const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "../../../web_studio.html"), "utf8");
const w = 300, h = 300;
const rgba = new Uint8Array(w * h * 4);

// Exercise the same crop, shape rasterization and colour merge as the studio.
// This canvas only needs a 1:1 image crop, a filled rectangle and a round tap.
function canvas() {
  return {
    getContext() {
      const width = this.width, height = this.height;
      const data = new Uint8Array(width * height * 4);
      let circle;
      return {
        drawImage(_image, x, y) {
          for (let row = 0; row < height; row++) {
            const offset = ((y + row) * w + x) * 4;
            data.set(rgba.subarray(offset, offset + width * 4), row * width * 4);
          }
        },
        fillRect(x, y, rw, rh) {
          for (let row = y; row < y + rh; row++) {
            const offset = (row * width + x) * 4;
            data.fill(255, offset, offset + rw * 4);
          }
        },
        beginPath() {},
        arc(x, y, radius) { circle = { x, y, radius }; },
        fill() {
          const { x, y, radius } = circle;
          for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
            if (Math.hypot(col + 0.5 - x, row + 0.5 - y) <= radius) data[4 * (row * width + col) + 3] = 255;
          }
        },
        getImageData: () => ({ data }),
      };
    },
  };
}
const studio = {
  document: {
    createElement: canvas,
    getElementById: id => id === "rst-page-img" ? { naturalWidth: w, naturalHeight: h } : null,
  },
};
const start = html.indexOf("    /* ==================== RETOUCH & UNCENSOR STUDIO WINDOW ==================== */");
const end = html.indexOf("  </script>", start);
assert(start >= 0 && end > start, "Retouch Studio script missing");
vm.runInNewContext(html.slice(start, end) + "\nthis.rstState = rstState;", studio);
Object.assign(studio.rstState, { natW: w, natH: h });
const extract = studio.rstExtractBarMaskPixels;

function paint(x, y, width, height, gray) {
  for (let row = y; row < y + height; row++) {
    const start = (row * w + x) * 4;
    rgba.fill(gray, start, start + 4 * width);
  }
}
function run(mode = "black", selection = null, hint = null) {
  const { data, count } = extract(rgba, selection, w, h, mode, 4, hint);
  assert.equal(count, data.reduce((n, p) => n + (p !== 0), 0));
  return { count, at: (x, y) => data[y * w + x] };
}

// Two thin bars, separated by one pixel. The real drawing must survive.
rgba.fill(175);
paint(60, 100, 180, 4, 0);
paint(60, 105, 180, 4, 0);
paint(70, 160, 60, 60, 0);
paint(70, 250, 100, 2, 0);
const pair = run();
assert.equal(pair.count, 1440);
assert.equal(pair.at(110, 104), 0);
assert.equal(pair.at(90, 190), 0);
assert.equal(pair.at(90, 250), 0);
const hint = new Uint8Array(w * h);
hint[100 * w + 60] = 255;
assert.equal(run("black", null, hint).count, 720);
hint.fill(0);
hint[104 * w + 100] = 255;
assert.equal(run("black", null, hint).count, 0);
const selection = new Uint8Array(w * h).fill(255);
for (let y = 0; y < h; y++) selection.fill(0, y * w + 130, y * w + 145);
assert.equal(run("black", selection).count, 2 * 165 * 4);
assert.equal(run("black", selection).at(140, 101), 0);

// A thin crossing ink line cannot turn into a tail on the mask.
rgba.fill(180);
paint(100, 10, 2, 250, 15);
paint(40, 90, 130, 3, 15);
const crossing = run();
assert.equal(crossing.count, 130 * 3);
assert.equal(crossing.at(101, 89), 0);
assert.equal(crossing.at(101, 93), 0);

rgba.fill(150);
paint(20, 20, 10, 165, 255);
paint(110, 120, 60, 60, 0);
assert.equal(run().count, 0);
assert.equal(run("white").count, 1650);
rgba.fill(255);
assert.equal(run("white").count, 0);
rgba.fill(160);
paint(0, 0, w, 35, 255);
assert.equal(run("white").count, 0, "paper at three crop edges");

// Elongated artwork and a panel frame are not solid, straight strips.
rgba.fill(175);
for (let x = 0; x < 160; x++) {
  const r = Math.round(13 * Math.sqrt(1 - ((x - 80) / 80) ** 2));
  paint(50 + x, 70 - r, 1, 2 * r, 0);
  paint(50 + x, 140, 1, Math.floor(x / 6), 0);
}
paint(20, 190, 250, 80, 0);
paint(25, 195, 240, 70, 175);
assert.equal(run().count, 0);

for (const slope of [1, -0.5, 0.25]) {
  rgba.fill(175);
  for (let x = 0; x < 100; x++) paint(40 + x, 100 + Math.round(slope * x), 1, 7, 20);
  const diagonal = run();
  assert(diagonal.count >= 680 && diagonal.count <= 700, "sloped bar " + slope);
  assert.equal(diagonal.at(80, 103 + 40 * slope), 255);
}

// JPEG/WebP dark-gray anti-aliasing halo (lum ~95) right next to a black bar must be captured,
// while clean bright background (gray=175) and thin crossing ink (gray=15) remain untouched.
rgba.fill(175);
paint(60, 100, 140, 6, 8);       // core black bar
paint(60, 99, 140, 1, 95);       // 1px dark-gray JPEG halo above
paint(60, 106, 140, 1, 110);     // 1px dark-gray JPEG halo below
const halo = run();
assert.equal(halo.at(120, 102), 255, "core bar pixel");
assert.equal(halo.at(120, 99), 255, "top dark-gray JPEG halo captured");
assert.equal(halo.at(120, 106), 255, "bottom dark-gray JPEG halo captured");
assert.equal(halo.at(120, 98), 0, "clean skin/paper outside halo stays untouched");
assert.equal(halo.at(120, 107), 0, "clean skin/paper below halo stays untouched");
assert.equal(halo.count, 140 * 8, "capture exactly the bar and both dark fringes");
rgba.fill(150);
paint(60, 99, 140, 8, 220);
paint(60, 100, 140, 6, 255);
const lightHalo = run("white");
assert.equal(lightHalo.count, 140 * 8, "capture exactly the white bar and its light fringes");
assert.equal(lightHalo.at(120, 99), 255);
assert.equal(lightHalo.at(120, 107), 0);

// Constant grey immediately next to a strip is background, even when its
// luminance happens to be in the range of a compression fringe.
for (const [mode, background, ink] of [["black", 100, 0], ["white", 220, 255]]) {
  rgba.fill(background);
  paint(60, 100, 180, 4, ink);
  paint(60, 106, 180, 4, ink);
  const bars = run(mode);
  assert.equal(bars.count, 180 * 8, mode + " bars on flat grey");
  for (const y of [99, 104, 105, 110]) assert.equal(bars.at(140, y), 0, mode + " background row " + y);
}

// A thin grey line across a uniform dark background makes a few isolated
// contrast changes along the edges, not a continuous compression fringe.
rgba.fill(100);
paint(105, 97, 1, 1, 128);
paint(106, 98, 1, 1, 128);
paint(112, 110, 1, 1, 128);
paint(60, 100, 180, 4, 0);
paint(60, 105, 180, 4, 0);
assert.equal(run().count, 1440, "crossing grey line does not extend the edges");

// Both strips cross the frame. The opposite-colour gap must remain empty,
// even when the ends of both strips are outside the image itself.
const frame = { kind: "rect", x0: 100, y0: 100, x1: 200, y1: 115 };
for (const ink of [0, 255]) for (const length of [220, w]) {
  rgba.fill(255 - ink);
  paint((w - length) / 2, 100, length, 5, ink);
  paint((w - length) / 2, 110, length, 5, ink);
  const mask = studio.rstFindBars([frame], "manual");
  const label = "mixed mode, ink " + ink + ", length " + length;
  assert(mask, label);
  assert.deepEqual([mask.x0, mask.y0, mask.w, mask.h, mask.nonzero], [100, 100, 100, 15, 1000], label);
  for (let i = 0; i < mask.data.length; i++) {
    assert.equal(mask.data[i], i >= 500 && i < 1000 ? 0 : 255, label + ", pixel " + i);
  }
}

// The cursor disk touches both strips, but the tap centre is on just one.
rgba.fill(170);
paint(70, 98, 160, 4, 0);
paint(70, 103, 160, 4, 0);
for (const y of [100, 105]) {
  const tap = { kind: "brush", radius: 4, snap: true, points: [{ x: 150, y }] };
  const hit = studio.rstFindBars([tap], "manual", [tap], true);
  assert(hit, "smart tap at y=" + y);
  assert.deepEqual([hit.x0, hit.y0, hit.w, hit.h, hit.nonzero], [70, y - 2, 160, 4, 640]);
}

const dot = { kind: "mask", x0: 50, y0: 50, w: 1, h: 1, data: Uint8Array.of(255) };
// The browser may coalesce away all intermediate pointermove events.
const quick = {kind: "rect", x0: 0, y0: 1, x1: 0, y1: 1};
studio.rstExtendStroke(quick, {x: 95, y: 78}, true);
assert.deepEqual([quick.x1, quick.y1], [95, 78]);
const stroke = {kind: "brush", points: [{x: 5, y: 7}]};
studio.rstExtendStroke(stroke, {x: 6, y: 7}, true);
studio.rstExtendStroke(stroke, {x: 6, y: 7}, true);
assert.equal(stroke.points.length, 2);
const disk = studio.rstDilateMaskShape(dot, 8);
assert.deepEqual([disk.x0, disk.y0, disk.w, disk.h], [42, 42, 17, 17]);
for (const [dx, dy, expected] of [[0, 8, 255], [-8, 0, 255], [5, 5, 255], [6, 6, 0], [-7, 8, 0]]) {
  assert.equal(disk.data[(8 + dy) * disk.w + 8 + dx], expected, "radius 8 at " + [dx, dy]);
}

// ==================== RT-2.1: Axis-guided smart brush (tool 4) tests ====================
function strokeBar(points, color = "manual") {
  const s = { kind: "brush", radius: 4, snap: true, points };
  return studio.rstFindBars([s], color, [s], true);
}
function checkExactBox(mask, x0, y0, bw, bh, label) {
  assert(mask, label + ": expected non-null mask");
  assert.deepEqual([mask.x0, mask.y0, mask.w, mask.h, mask.nonzero], [x0, y0, bw, bh, bw * bh], label);
}

// 1. Thick crossing ink lines (where connected-component extractor fails because ink merges with bar)
rgba.fill(228);
for (let y = 0; y < h; y++) {
  for (let x = 0; x < w; x++) {
    if (((x + Math.round(0.35 * y)) % 29 + 29) % 29 < 4) {
      const o = (y * w + x) * 4;
      rgba[o] = 12; rgba[o + 1] = 12; rgba[o + 2] = 12; rgba[o + 3] = 255;
    }
  }
}
paint(60, 120, 180, 4, 0);
paint(60, 180, 180, 12, 0);
checkExactBox(strokeBar([{ x: 60, y: 122 }, { x: 239, y: 122 }]), 60, 120, 180, 4, "RT-2 crossing contours 4px");
checkExactBox(strokeBar([{ x: 60, y: 186 }, { x: 239, y: 186 }]), 60, 180, 180, 12, "RT-2 crossing contours 12px");

// 2. Dense screentone dots (must NOT leak dots outside bar, and must NOT refuse on dots!)
for (let y = 0; y < h; y++) {
  for (let x = 0; x < w; x++) {
    const p = 5;
    const u = (x % p) - 2, v = (y % p) - 2;
    const g = (u * u + v * v <= p * p * 0.09) ? 18 : 232;
    const o = (y * w + x) * 4;
    rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = 255;
  }
}
paint(60, 120, 180, 4, 0);
paint(60, 180, 180, 12, 0);
checkExactBox(strokeBar([{ x: 60, y: 122 }, { x: 239, y: 122 }]), 60, 120, 180, 4, "RT-2 screentone dots 4px");
checkExactBox(strokeBar([{ x: 60, y: 186 }, { x: 239, y: 186 }]), 60, 180, 180, 12, "RT-2 screentone dots 12px");

// 3. Dense hatching (zero leaked strokes)
for (let y = 0; y < h; y++) {
  for (let x = 0; x < w; x++) {
    const g = ((x + y) % 6 < 2) ? 20 : 221;
    const o = (y * w + x) * 4;
    rgba[o] = g; rgba[o + 1] = g; rgba[o + 2] = g; rgba[o + 3] = 255;
  }
}
paint(60, 140, 180, 6, 8);
checkExactBox(strokeBar([{ x: 60, y: 143 }, { x: 239, y: 143 }]), 60, 140, 180, 6, "RT-2 hatching 6px");

// 4. Imprecise strokes: slightly SHORT & 1px off-axis, and slightly LONG & 1px off-axis (both snap to exact ends!)
rgba.fill(210);
paint(60, 140, 180, 6, 8);
checkExactBox(strokeBar([{ x: 65, y: 141 }, { x: 234, y: 141 }]), 60, 140, 180, 6, "RT-2 short + off-axis snaps outward");
checkExactBox(strokeBar([{ x: 55, y: 144 }, { x: 244, y: 144 }]), 60, 140, 180, 6, "RT-2 long + off-axis trims overshoot");

// 5. Ultra-thin 2px black and white bars + slightly compressed gray bar (luma 60 / 232)
rgba.fill(160);
paint(50, 90, 160, 2, 0);
paint(50, 130, 160, 2, 255);
paint(50, 170, 160, 5, 60);
paint(50, 210, 160, 5, 232);
checkExactBox(strokeBar([{ x: 52, y: 91 }, { x: 208, y: 91 }]), 50, 90, 160, 2, "RT-2 ultra-thin 2px black bar");
checkExactBox(strokeBar([{ x: 52, y: 131 }, { x: 208, y: 131 }]), 50, 130, 160, 2, "RT-2 ultra-thin 2px white bar");
checkExactBox(strokeBar([{ x: 52, y: 172 }, { x: 208, y: 172 }]), 50, 170, 160, 5, "RT-2 compressed dark bar (luma 60)");
checkExactBox(strokeBar([{ x: 52, y: 212 }, { x: 208, y: 212 }]), 50, 210, 160, 5, "RT-2 off-white bar (luma 232)");

// 6. Parallel bars with 1px gap: stroking the top bar must NEVER leak into gap or bottom bar!
rgba.fill(200);
paint(60, 100, 180, 4, 0);
paint(60, 105, 180, 4, 0);
checkExactBox(strokeBar([{ x: 62, y: 102 }, { x: 237, y: 102 }]), 60, 100, 180, 4, "RT-2 1px gap top bar isolated");
checkExactBox(strokeBar([{ x: 62, y: 107 }, { x: 237, y: 107 }]), 60, 105, 180, 4, "RT-2 1px gap bottom bar isolated");

// 7. Vertical and diagonal (sloped) bars with crossing ink!
rgba.fill(220);
paint(140, 40, 8, 180, 10);
paint(80, 120, 140, 3, 10); // horizontal crossing ink line!
checkExactBox(strokeBar([{ x: 144, y: 44 }, { x: 144, y: 216 }]), 140, 40, 8, 180, "RT-2 vertical bar with crossing ink");

rgba.fill(220);
for (let t = 0; t < 160; t++) {
  const cx = 60 + t, cy = 80 + Math.round(0.5 * t);
  for (let d = -3; d <= 3; d++) {
    const px = cx, py = cy + d;
    if (px >= 0 && px < w && py >= 0 && py < h) {
      const o = (py * w + px) * 4;
      rgba[o] = 10; rgba[o + 1] = 10; rgba[o + 2] = 10; rgba[o + 3] = 255;
    }
  }
}
const diagMask = strokeBar([{ x: 64, y: 82 }, { x: 216, y: 158 }]);
assert(diagMask, "RT-2 diagonal bar detected");
assert(diagMask.nonzero >= 900 && diagMask.nonzero <= 1250, "RT-2 diagonal bar reasonable area: " + diagMask.nonzero);

// 8. Bar touching page border (x=0..120, y=0..4)
rgba.fill(200);
paint(0, 0, 120, 5, 0);
checkExactBox(strokeBar([{ x: 4, y: 2 }, { x: 116, y: 2 }]), 0, 0, 120, 5, "RT-2 bar at page border");

// 9. Negative cases: flat background, dark solid square, text-like letters -> MUST return null!
rgba.fill(175);
assert.equal(strokeBar([{ x: 40, y: 100 }, { x: 220, y: 100 }]), null, "RT-2 reject flat mid-gray background");
rgba.fill(10);
assert.equal(strokeBar([{ x: 40, y: 100 }, { x: 220, y: 100 }]), null, "RT-2 reject solid black fill");
rgba.fill(220);
paint(80, 80, 90, 90, 10);
assert.equal(strokeBar([{ x: 90, y: 120 }, { x: 160, y: 120 }]), null, "RT-2 reject solid black square");
// Dotted/broken letters along a line (not a solid continuous bar)
rgba.fill(235);
for (let x = 50; x < 230; x += 14) {
  paint(x, 120, 6, 12, 10);
  paint(x + 2, 123, 2, 6, 235);
}
assert.equal(strokeBar([{ x: 50, y: 126 }, { x: 230, y: 126 }]), null, "RT-2 reject row of text glyphs");
