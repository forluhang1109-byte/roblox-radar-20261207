// Undervisited Radar — v1 (conservative predictor + absolute abstention).
//
// Reads every *.in snapshot in MAKEFUN_INPUT_DIR (default /input) and writes
// one {"ranked": [...]} JSON answer per case to MAKEFUN_OUTPUT_DIR
// (default /output). Node 22, standard library only, no randomness, no
// clock, no network: the same input always produces the same bytes.
//
// v1 rule, per the build brief section 2 (with two evidence-driven
// refinements, both validated on the kit practice set):
//   * hard gate: visits < 25,000. Full-history games need two complete
//     7-day windows (daily_visits length 14 and days_since_release >= 14).
//     The 7-day dev format (ex1) is handled by a separate short path.
//   * pulse capping: an isolated one-day spike — a day worth more than
//     4x its larger neighbour, with the next day back down — is capped
//     at 2x that larger neighbour (floor 1).
//   * last-day jump: if day 14 jumps (more than 2x the median of days
//     8-13), the candidate must pass the gates both with day 14 and
//     without it (windows shifted to days 1-7 / 7-13 of the 13 kept days).
//   * gate 1: Theil-Sen slope of log1p daily visits (shrunk, see below)
//     > 0, and Mann-Kendall tau > 0.
//   * gate 2 (persistence): median(last 7 cleaned days) >= 1.25 *
//     median(first 7 cleaned days), and at least 5 of the last 7 days
//     are above the first-7 median.
//   * recent-growth gate (refinement 1): the last-7-day Theil-Sen slope
//     and Mann-Kendall tau must also be > 0. A past level shift
//     (e.g. a spike that decayed) must not pass on the full-window
//     slope alone. This is what keeps spike-and-decay games out.
//   * gate 3 (coverage): the level is the last-7-day median; the
//     shrunk daily log slope is extrapolated 30 days from the window
//     midpoint (t=10), and predicted new visits / (100,000 - visits)
//     must be >= 1.0. The slope used is min(shrunk full slope,
//     recent 7-day slope) (refinement 2): a decelerating game is
//     scored on its recent rate, not its whole-window rate.
//   * shrinkage: s* = w*s + (1-w)*anchor. The anchor is the median
//     cleaned slope of qualified full-history games, constrained
//     anchor <= 0 (a platform-wide drift must not manufacture
//     candidate evidence); a pool thinner than 5 falls back to 0.
//     w is empirical-Bayes from leave-one-day-out refits:
//     tau^2 = max(Var(slopes) - mean(jackknife SE^2), 0),
//     w = tau^2 / (tau^2 + SE^2). The 7-day short path has no
//     full-game pool to estimate tau^2 from, so it uses a
//     self-contained signal-to-noise weight
//     w = 1 / (1 + (SE/|s|)^2).
//   * ranking: coverage x quality factor in [0.9, 1.1]. Quality is
//     the equal-weight average of the snapshot percentile of the
//     smoothed favorites/visits ratio (smoothed toward the qualified
//     pool median, weight = visits/(visits + median visits)) and
//     the snapshot percentile of average session length.
//   * absolute abstention: any gate failed, or coverage < 1.0, means
//     score 0. Only positive scores are output, at most 10, best
//     first (ties: numerically smallest id). Empty list when nothing
//     qualifies.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function sampleVariance(values: number[]): number {
  const n = values.length;
  if (n < 2) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  return values.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (n - 1);
}

// Cap isolated one-day pulses. Only interior days have two neighbours, so
// only they can be confirmed as "spike then immediate fallback".
function despike(daily: number[]): number[] {
  const out = [...daily];
  for (let i = 1; i < daily.length - 1; i++) {
    const bigger = Math.max(daily[i - 1], daily[i + 1]);
    if (daily[i] > 4 * bigger) {
      out[i] = Math.max(2 * bigger, 1);
    }
  }
  return out;
}

function theilSen(y: number[]): number {
  const slopes: number[] = [];
  for (let i = 0; i < y.length; i++) {
    for (let j = i + 1; j < y.length; j++) {
      slopes.push((y[j] - y[i]) / (j - i));
    }
  }
  return median(slopes);
}

function mkTau(y: number[]): number {
  const n = y.length;
  let c = 0;
  let d = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (y[j] > y[i]) c++;
      else if (y[j] < y[i]) d++;
    }
  }
  return (c - d) / (n * (n - 1) / 2);
}

// Leave-one-day-out refit slopes, in day order.
function looSlopes(y: number[]): number[] {
  const out: number[] = [];
  for (let k = 0; k < y.length; k++) {
    const yk = y.filter((_, idx) => idx !== k);
    out.push(theilSen(yk));
  }
  return out;
}

// Jackknife standard error of the Theil-Sen slope from the LOO refits.
function jackSe(loos: number[]): number {
  const n = loos.length;
  if (n === 0) return 0;
  const mean = loos.reduce((a, b) => a + b, 0) / n;
  const v = ((n - 1) / n) * loos.reduce((a, b) => a + (b - mean) * (b - mean), 0);
  return Math.sqrt(Math.max(v, 0));
}

// Percentile rank with tie-average; 0.5 when the pool has <= 1 value.
function pctRank(v: number, vals: number[]): number {
  if (vals.length <= 1) return 0.5;
  let less = 0;
  let eq = 0;
  for (const x of vals) {
    if (x < v) less++;
    else if (x === v) eq++;
  }
  return (less + 0.5 * eq - 0.5) / (vals.length - 1);
}

// Coverage for a full-history game: level = median of cleaned[7:14],
// shrunk daily log slope extrapolated 30 days from the window midpoint
// (t = 10); predicted new visits / (100,000 - visits).
function logCovFull(cleaned: number[], visits: number, s: number): number {
  const level = median(cleaned.slice(7, 14));
  const base = Math.log1p(level);
  let total = 0;
  for (let t = 11; t <= 40; t++) {
    total += Math.exp(base + s * (t - 10)) - 1;
  }
  return total / (100000 - visits);
}

// Coverage for a 7-day short-history game: level = median of the 7 days,
// slope extrapolated 30 days forward from that level.
function logCovShort(cleaned: number[], visits: number, s: number): number {
  const level = median(cleaned);
  const base = Math.log1p(level);
  let total = 0;
  for (let t = 1; t <= 30; t++) {
    total += Math.exp(base + s * t) - 1;
  }
  return total / (100000 - visits);
}

// Persistence gate for a full-history (or truncated 13-day) window pair.
function passesPersistence(cl: number[], visits: number): boolean {
  void visits;
  const medFirst = median(cl.slice(0, 7));
  const medLast = median(cl.slice(7, 14));
  if (!(medLast >= 1.25 * medFirst)) return false;
  let above = 0;
  for (const v of cl.slice(7, 14)) if (v > medFirst) above++;
  return above >= 5;
}

function idNumber(id: string): number {
  const n = Number(id.slice(1));
  return Number.isFinite(n) ? n : Number.MAX_SAFE_INTEGER;
}

type Feat = {
  game: Game;
  cleaned: number[];
  logY: number[];
  slope: number;
  tau: number;
  loos: number[];
  kind: "full" | "short";
};

function rankSnapshot(snapshot: unknown): string[] {
  if (!snapshot || typeof snapshot !== "object") return [];
  const games = (snapshot as { games?: unknown }).games;
  if (!Array.isArray(games)) return [];

  const feats: Feat[] = [];
  for (const raw of games) {
    if (!raw || typeof raw !== "object") continue;
    const g = raw as Partial<Game>;
    if (typeof g.id !== "string") continue;
    if (typeof g.visits !== "number" || !(g.visits < 25000)) continue;
    if (!Array.isArray(g.daily_visits)) continue;
    const daily = g.daily_visits.map((v) =>
      typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0,
    );
    const days = typeof g.days_since_release === "number" ? g.days_since_release : 0;
    const fullGame: Game = {
      id: g.id,
      visits: g.visits,
      favorites: typeof g.favorites === "number" ? g.favorites : 0,
      avg_session_min: typeof g.avg_session_min === "number" ? g.avg_session_min : 0,
      days_since_release: days,
      daily_visits: daily,
    };
    if (daily.length === 14 && days >= 14) {
      const cleaned = despike(daily);
      const logY = cleaned.map((v) => Math.log1p(v));
      feats.push({
        game: fullGame,
        cleaned,
        logY,
        slope: theilSen(logY),
        tau: mkTau(logY),
        loos: looSlopes(logY),
        kind: "full",
      });
    } else if (daily.length === 7) {
      const cleaned = despike(daily);
      const logY = cleaned.map((v) => Math.log1p(v));
      feats.push({
        game: fullGame,
        cleaned,
        logY,
        slope: theilSen(logY),
        tau: mkTau(logY),
        loos: looSlopes(logY),
        kind: "short",
      });
    }
  }
  if (feats.length === 0) return [];

  // Snapshot-level calibration from qualified full-history games.
  const fullFeats = feats.filter((f) => f.kind === "full");
  const fullSlopes = fullFeats.map((f) => f.slope);
  const anchor = fullSlopes.length >= 5 ? Math.min(median(fullSlopes), 0) : 0;
  let tau2 = 0;
  if (fullSlopes.length >= 2) {
    const ses = fullFeats.map((f) => jackSe(f.loos));
    const meanSe2 = ses.reduce((a, b) => a + b * b, 0) / ses.length;
    tau2 = Math.max(sampleVariance(fullSlopes) - meanSe2, 0);
  }

  // Quality pool: smoothed favorites/visits ratio + session length.
  const medVisits = median(feats.map((f) => f.game.visits));
  const poolMedRatio = median(
    feats.map((f) => f.game.favorites / Math.max(f.game.visits, 1)),
  );
  const ratios = new Map<string, number>();
  const sessions = new Map<string, number>();
  for (const f of feats) {
    const ratio = f.game.favorites / Math.max(f.game.visits, 1);
    const m = medVisits;
    const smoothed =
      (f.game.visits / (f.game.visits + m)) * ratio +
      (m / (f.game.visits + m)) * poolMedRatio;
    ratios.set(f.game.id, smoothed);
    sessions.set(f.game.id, f.game.avg_session_min);
  }
  const ratioVals = [...ratios.values()];
  const sessionVals = [...sessions.values()];

  function quality(id: string): number {
    const p1 = pctRank(ratios.get(id) ?? 0, ratioVals);
    const p2 = pctRank(sessions.get(id) ?? 0, sessionVals);
    return 0.9 + 0.2 * ((p1 + p2) / 2);
  }

  // Empirical-Bayes weight for full-history games.
  function wFull(slope: number, loos: number[]): number {
    void slope;
    if (tau2 <= 0) return 0;
    const se = jackSe(loos);
    return tau2 / (tau2 + se * se);
  }

  // Self-contained signal-to-noise weight for 7-day short games.
  function wShort(slope: number, loos: number[]): number {
    if (slope === 0) return 0;
    const se = jackSe(loos);
    const cv = se / Math.max(Math.abs(slope), 1e-9);
    return 1 / (1 + cv * cv);
  }

  const scored: { id: string; score: number }[] = [];
  for (const f of feats) {
    const g = f.game;
    if (f.kind === "full") {
      const w = wFull(f.slope, f.loos);
      const shrunk = w * f.slope + (1 - w) * anchor;
      if (!(shrunk > 0 && f.tau > 0)) continue;
      if (!passesPersistence(f.cleaned, g.visits)) continue;
      const recentY = f.logY.slice(7, 14);
      const recentSlope = theilSen(recentY);
      const recentTau = mkTau(recentY);
      if (!(recentSlope > 0 && recentTau > 0)) continue;
      let cov = logCovFull(f.cleaned, g.visits, Math.min(shrunk, recentSlope));
      if (cov < 1.0) continue;
      // Last-day jump: must pass both with and without day 14.
      const medRest = median(f.cleaned.slice(7, 13));
      if (f.cleaned[13] > 2 * medRest) {
        const cl13 = f.cleaned.slice(0, 13);
        const y13 = f.logY.slice(0, 13);
        const s13 = theilSen(y13);
        const loos13 = looSlopes(y13);
        const w13 = wFull(s13, loos13);
        const shrunk13 = w13 * s13 + (1 - w13) * anchor;
        if (!(shrunk13 > 0 && mkTau(y13) > 0)) continue;
        if (!passesPersistence(cl13, g.visits)) continue;
        const recent13 = theilSen(y13.slice(6, 13));
        const cov13 = logCovFull(cl13, g.visits, Math.min(shrunk13, recent13));
        if (cov13 < 1.0) continue;
        cov = Math.min(cov, cov13);
      }
      scored.push({ id: g.id, score: cov * quality(g.id) });
    } else {
      const w = wShort(f.slope, f.loos);
      const shrunk = w * f.slope + (1 - w) * anchor;
      if (!(shrunk > 0 && f.tau > 0)) continue;
      const cov = logCovShort(f.cleaned, g.visits, shrunk);
      if (cov < 1.0) continue;
      scored.push({ id: g.id, score: cov * quality(g.id) });
    }
  }

  scored.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return idNumber(a.id) - idNumber(b.id);
  });
  return scored.slice(0, 10).map((s) => s.id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const file of files) {
    const stem = file.slice(0, -".in".length);
    let ranked: string[] = [];
    try {
      const snapshot = JSON.parse(readFileSync(join(inputDir, file), "utf8"));
      ranked = rankSnapshot(snapshot);
    } catch {
      ranked = [];
    }
    writeFileSync(join(outputDir, `${stem}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
  }
}

main();
