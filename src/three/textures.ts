import * as THREE from "three";

const cache = new Map<string, THREE.CanvasTexture>();

function canvas(w: number, h: number) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/** Number badge: a filled rounded square with a digit. */
export function makeBadgeTexture(num: number, color: string) {
  const key = `badge-${num}-${color}`;
  const cached = cache.get(key);
  if (cached) return cached;

  const S = 256;
  const c = canvas(S, S);
  const ctx = c.getContext("2d")!;

  ctx.clearRect(0, 0, S, S);
  const grad = ctx.createLinearGradient(0, 0, S, S);
  grad.addColorStop(0, color);
  grad.addColorStop(1, shade(color, -30));
  ctx.fillStyle = grad;
  roundRect(ctx, 16, 16, S - 32, S - 32, 52);
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.55)";
  ctx.lineWidth = 6;
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = `700 148px "Inter", system-ui, -apple-system, "Segoe UI", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(String(num), S / 2, S / 2 + 8);

  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  cache.set(key, tex);
  return tex;
}

/** Title plate: subtitle line + big title, transparent background. */
export function makeTitleTexture(title: string, subtitle: string, color: string) {
  const key = `title-${title}-${subtitle}-${color}`;
  const cached = cache.get(key);
  if (cached) return cached;

  const W = 1024;
  const H = 256;
  const c = canvas(W, H);
  const ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, W, H);

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  ctx.font = `600 54px "Inter", system-ui, sans-serif`;
  ctx.fillStyle = color;
  ctx.fillText(subtitle.toUpperCase(), W / 2, 62);

  ctx.font = `800 104px "Inter", system-ui, sans-serif`;
  const fit = Math.min(1, (W - 48) / ctx.measureText(title.toUpperCase()).width);
  ctx.font = `800 ${Math.floor(104 * fit)}px "Inter", system-ui, sans-serif`;
  ctx.fillStyle = "#ffffff";
  ctx.shadowColor = "rgba(0,0,0,0.55)";
  ctx.shadowBlur = 18;
  ctx.fillText(title.toUpperCase(), W / 2, 168);
  ctx.shadowBlur = 0;

  ctx.fillStyle = color;
  roundRect(ctx, W / 2 - 120, 226, 240, 8, 4);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;
  cache.set(key, tex);
  return tex;
}

/** Small floating annotation plaque. */
export function makeNoteTexture(lines: string[], color: string, w = 512) {
  const key = `note-${lines.join("|")}-${color}-${w}`;
  const cached = cache.get(key);
  if (cached) return cached;

  const H = lines.length * 70 + 40;
  const c = canvas(w, H);
  const ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, w, H);

  ctx.fillStyle = "rgba(10, 16, 34, 0.72)";
  roundRect(ctx, 4, 4, w - 8, H - 8, 26);
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 5;
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  // shrink long captions instead of cutting them at the edge
  ctx.font = `600 42px "Inter", system-ui, sans-serif`;
  const widest = Math.max(...lines.map((line) => ctx.measureText(line).width));
  const px = Math.floor(42 * Math.min(1, (w - 48) / widest));
  ctx.font = `600 ${px}px "Inter", system-ui, sans-serif`;
  ctx.fillStyle = "#e6edff";
  lines.forEach((line, i) => {
    ctx.fillText(line, w / 2, 48 + i * 70);
  });

  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  tex.colorSpace = THREE.SRGBColorSpace;
  cache.set(key, tex);
  return tex;
}

/** A soft radial glow sprite texture. */
export function makeGlowTexture() {
  const key = "glow";
  const cached = cache.get(key);
  if (cached) return cached;
  const S = 128;
  const c = canvas(S, S);
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.35, "rgba(255,255,255,0.45)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, S, S);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  cache.set(key, tex);
  return tex;
}

export function shade(hex: string, amount: number) {
  const c = new THREE.Color(hex);
  const hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  c.setHSL(hsl.h, hsl.s, THREE.MathUtils.clamp(hsl.l + amount / 100, 0, 1));
  return `#${c.getHexString()}`;
}
