// Black–Scholes for a European option, plus the geometry of the value-vs-spot chart.
// Shared by the build (initial render) and the browser (live updates).

export interface Greeks { price: number; delta: number; gamma: number; vega: number; theta: number }

function erf(x: number): number {
  // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
  const s = Math.sign(x);
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const N = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
const phi = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);

/** vol and r as decimals, T in years. Vega per vol point, theta per calendar day. */
export function bs(S: number, K: number, vol: number, T: number, r: number, call: boolean): Greeks {
  const sq = vol * Math.sqrt(T);
  const d1 = (Math.log(S / K) + (r + 0.5 * vol * vol) * T) / sq;
  const d2 = d1 - sq;
  const df = Math.exp(-r * T);
  const price = call ? S * N(d1) - K * df * N(d2) : K * df * N(-d2) - S * N(-d1);
  const delta = call ? N(d1) : N(d1) - 1;
  const gamma = phi(d1) / (S * sq);
  const vega = (S * phi(d1) * Math.sqrt(T)) / 100;
  const decay = -(S * phi(d1) * vol) / (2 * Math.sqrt(T));
  const theta = (call ? decay - r * K * df * N(d2) : decay + r * K * df * N(-d2)) / 365;
  return { price, delta, gamma, vega, theta };
}

// Chart frame in SVG units (viewBox 0 0 320 160): plot area x 10..310, y 18..130
const L = 10, R = 310, TOP = 18, BASE = 130;

export interface Frame { lo: number; hi: number; yMax: number }

export interface Chart extends Frame {
  curve: string; payoff: string;
  spotX: number; dotY: number; strikeX: number;
}

const SAMPLES = 60;
const grid = (lo: number, hi: number) =>
  Array.from({ length: SAMPLES + 1 }, (_, i) => lo + ((hi - lo) * i) / SAMPLES);

/** Axis ranges that fit spot, strike and both curves. Continuous in the inputs, so it can be eased. */
export function frame(S: number, K: number, vol: number, T: number, r: number, call: boolean): Frame {
  const lo = Math.max(10, Math.min(S, K) * 0.6);
  const hi = Math.max(S, K) * 1.4;
  let yMax = 1;
  for (const s of grid(lo, hi)) {
    const p = call ? Math.max(s - K, 0) : Math.max(K - s, 0);
    yMax = Math.max(yMax, bs(s, K, vol, T, r, call).price, p);
  }
  return { lo, hi, yMax };
}

/** Draws the chart on the given axes (defaults to the fitted ones). */
export function chart(S: number, K: number, vol: number, T: number, r: number, call: boolean, f?: Frame): Chart {
  const { lo, hi, yMax } = f ?? frame(S, K, vol, T, r, call);
  const px = (s: number) => L + ((s - lo) / (hi - lo)) * (R - L);
  const pts: [number, number][] = [];
  const pay: [number, number][] = [];
  for (const s of grid(lo, hi)) {
    pts.push([s, bs(s, K, vol, T, r, call).price]);
    pay.push([s, call ? Math.max(s - K, 0) : Math.max(K - s, 0)]);
  }
  const py = (y: number) => BASE - (y / (yMax * 1.05)) * (BASE - TOP);
  const d = (arr: [number, number][]) =>
    arr.map(([s, y], i) => `${i ? 'L' : 'M'}${px(s).toFixed(1)},${py(y).toFixed(1)}`).join('');
  return {
    lo, hi, yMax,
    curve: d(pts), payoff: d(pay),
    spotX: px(S), dotY: py(bs(S, K, vol, T, r, call).price), strikeX: px(K),
  };
}

/** toFixed without a stray minus sign on values that round to zero ("-0.000"). */
export function fixed(x: number, digits: number): string {
  const s = x.toFixed(digits);
  return Number(s) === 0 ? (0).toFixed(digits) : s;
}
