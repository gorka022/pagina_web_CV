// Implied-volatility surface built from raw SVI slices (Gatheral 2004), one per maturity.
// Parameters are illustrative: a stressed equity market, with an inverted ATM term
// structure and a pronounced short-dated smile (skewed to the downside) that flattens
// as maturity grows. Total variance rises with T at every strike (no calendar arbitrage).
// Shared by the build (legend values) and the browser (the 3D drawing).

export const K_MIN = -0.5, K_MAX = 0.5; // log-moneyness ln(K/F)
export const T_MIN = 0.08, T_MAX = 2; // years

/** ATM implied vol term structure. */
const atm = (T: number) => 0.22 + 0.15 * Math.exp(-2.5 * T);

/** Implied vol at log-moneyness k and maturity T, from SVI total variance w(k). */
export function iv(k: number, T: number): number {
  const rho = -0.4, m = 0, s = 0.07;
  const b = 0.056 * (T / 0.08) ** 0.4;
  const wing = (x: number) => rho * (x - m) + Math.sqrt((x - m) ** 2 + s * s);
  const a = atm(T) ** 2 * T - b * wing(0); // pins w(0) to the ATM level
  const w = a + b * wing(k);
  return Math.sqrt(Math.max(w, 1e-8) / T);
}

export interface Grid { nk: number; nt: number; ks: number[]; ts: number[]; vol: number[][]; lo: number; hi: number }

export function grid(nk = 30, nt = 22): Grid {
  const ks = Array.from({ length: nk }, (_, i) => K_MIN + ((K_MAX - K_MIN) * i) / (nk - 1));
  // maturities evenly spaced in sqrt(T), so the short end, where the smile lives, gets room
  const r0 = Math.sqrt(T_MIN), r1 = Math.sqrt(T_MAX);
  const ts = Array.from({ length: nt }, (_, j) => (r0 + ((r1 - r0) * j) / (nt - 1)) ** 2);
  const vol = ks.map((k) => ts.map((t) => iv(k, t)));
  const flat = vol.flat();
  return { nk, nt, ks, ts, vol, lo: Math.min(...flat), hi: Math.max(...flat) };
}

// Colour ramp, low vol to high vol: navy, steel blue, brass, pale sand.
export const STOPS: [number, number, number][] = [
  [22, 43, 71],
  [59, 110, 165],
  [191, 163, 107],
  [241, 227, 191],
];

export function ramp(t: number): [number, number, number] {
  const x = Math.min(Math.max(t, 0), 1) * (STOPS.length - 1);
  const i = Math.min(Math.floor(x), STOPS.length - 2);
  const f = x - i;
  const [a, b] = [STOPS[i], STOPS[i + 1]];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
