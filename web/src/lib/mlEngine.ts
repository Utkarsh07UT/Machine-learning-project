/**
 * Pure TypeScript Tree Ensemble Inference Engine & CPCB Domain Helpers.
 * Evaluates serialized scikit-learn RandomForest & XGBoost trees exported by
 * src/aqi/export_web.py with sub-millisecond latency and zero Python runtime.
 */

export type TreeNode = [number, number, number, number, number | number[]];

export interface RegressorPayload {
  kind: "random_forest_reg" | "xgboost_reg";
  name: string;
  base_score?: number;
  trees: TreeNode[][];
}

export interface ClassifierPayload {
  kind: "random_forest_clf" | "xgboost_clf";
  name: string;
  n_classes: number;
  base_scores?: number[];
  trees: TreeNode[][];
}

export interface CityBaseline {
  "PM2.5": number;
  PM10: number;
  NO: number;
  NO2: number;
  NOx: number;
  NH3: number;
  CO: number;
  SO2: number;
  O3: number;
  Benzene: number;
  Toluene: number;
  Xylene: number;
  AQI: number;
  expanding_mean_aqi: number;
  latest_date?: string;
  latest_aqi?: number;
  latest_lags?: { lag1: number; lag2: number; lag3: number; lag7: number };
  latest_pollutants?: Record<string, number>;
}

export interface ModelBundle {
  numeric_features: string[];
  categorical_features: string[];
  numeric_medians: number[];
  categorical_categories: string[][];
  aqi_buckets: string[];
  cities: string[];
  city_coords?: Record<string, [number, number]>;
  city_baselines: Record<string, CityBaseline>;
  monthly_climatology?: Record<string, Record<string, Record<string, number>>>;
  regressor: RegressorPayload;
  classifier: ClassifierPayload;
}

export const POLLUTANT_COLS = [
  "PM2.5",
  "PM10",
  "NO",
  "NO2",
  "NOx",
  "NH3",
  "CO",
  "SO2",
  "O3",
  "Benzene",
  "Toluene",
  "Xylene",
] as const;

export const BUCKET_META: Record<
  string,
  { color: string; bg: string; border: string; advisory: string; range: string }
> = {
  Good: {
    color: "#10b981",
    bg: "rgba(16, 185, 129, 0.14)",
    border: "rgba(16, 185, 129, 0.45)",
    range: "0–50",
    advisory: "Clean air quality. Ideal for all outdoor and athletic activities.",
  },
  Satisfactory: {
    color: "#84cc16",
    bg: "rgba(132, 204, 22, 0.14)",
    border: "rgba(132, 204, 22, 0.45)",
    range: "51–100",
    advisory: "Acceptable air. Minor breathing discomfort for unusually sensitive individuals.",
  },
  Moderate: {
    color: "#f59e0b",
    bg: "rgba(245, 158, 11, 0.14)",
    border: "rgba(245, 158, 11, 0.45)",
    range: "101–200",
    advisory: "Discomfort for people with asthma, lung, or heart conditions.",
  },
  Poor: {
    color: "#f97316",
    bg: "rgba(249, 115, 22, 0.15)",
    border: "rgba(249, 115, 22, 0.48)",
    range: "201–300",
    advisory: "Breathing discomfort to most people on prolonged exposure; mask advised.",
  },
  "Very Poor": {
    color: "#ef4444",
    bg: "rgba(239, 68, 68, 0.16)",
    border: "rgba(239, 68, 68, 0.50)",
    range: "301–400",
    advisory: "Respiratory illness risk on prolonged exposure. Limit outdoor exertion.",
  },
  Severe: {
    color: "#e11d48",
    bg: "rgba(225, 29, 72, 0.20)",
    border: "rgba(225, 29, 72, 0.60)",
    range: "401+",
    advisory: "Public health emergency. Affects healthy adults and severely impacts sensitive groups.",
  },
};

const CPCB_TABLES: Record<string, Array<[number, number, number, number]>> = {
  "PM2.5": [[0, 30, 0, 50], [30, 60, 51, 100], [60, 90, 101, 200], [90, 120, 201, 300], [120, 250, 301, 400], [250, 380, 401, 500]],
  PM10: [[0, 50, 0, 50], [50, 100, 51, 100], [100, 250, 101, 200], [250, 350, 201, 300], [350, 430, 301, 400], [430, 510, 401, 500]],
  NO2: [[0, 40, 0, 50], [40, 80, 51, 100], [80, 180, 101, 200], [180, 280, 201, 300], [280, 400, 301, 400], [400, 520, 401, 500]],
  SO2: [[0, 40, 0, 50], [40, 80, 51, 100], [80, 380, 101, 200], [380, 800, 201, 300], [800, 1600, 301, 400], [1600, 2400, 401, 500]],
  CO: [[0, 1.0, 0, 50], [1.0, 2.0, 51, 100], [2.0, 10.0, 101, 200], [10.0, 17.0, 201, 300], [17.0, 34.0, 301, 400], [34.0, 50.0, 401, 500]],
  O3: [[0, 50, 0, 50], [50, 100, 51, 100], [100, 168, 101, 200], [168, 208, 201, 300], [208, 748, 301, 400], [748, 1000, 401, 500]],
  NH3: [[0, 200, 0, 50], [200, 400, 51, 100], [400, 800, 101, 200], [800, 1200, 201, 300], [1200, 1800, 301, 400], [1800, 2400, 401, 500]],
};

export function getIndianSeason(month: number): string {
  if (month === 12 || month === 1 || month === 2) return "Winter";
  if (month >= 3 && month <= 5) return "Summer";
  if (month >= 6 && month <= 9) return "Monsoon";
  return "Post-Monsoon";
}

export function aqiToBucket(aqi: number): string {
  if (aqi <= 50) return "Good";
  if (aqi <= 100) return "Satisfactory";
  if (aqi <= 200) return "Moderate";
  if (aqi <= 300) return "Poor";
  if (aqi <= 400) return "Very Poor";
  return "Severe";
}

function finiteOr(val: unknown, fallback: number, min = 0, max = Infinity): number {
  return typeof val === "number" && Number.isFinite(val)
    ? Math.max(min, Math.min(max, val))
    : fallback;
}

function subIndex(val: number, bps: Array<[number, number, number, number]>): number {
  if (!Number.isFinite(val)) return 0;
  const v = Math.max(0, val);
  for (const [cLo, cHi, iLo, iHi] of bps) {
    if (v <= cHi) {
      return Math.min(500, ((iHi - iLo) / (cHi - cLo)) * (v - cLo) + iLo);
    }
  }
  return 500;
}

export function computeCpcbAqi(pollutants: Record<string, number>): {
  aqi: number;
  dominantPollutant: string;
  subIndices: Record<string, number>;
} {
  let maxVal = 0;
  let dominant = "PM2.5";
  const subIndices: Record<string, number> = {};
  for (const [p, bps] of Object.entries(CPCB_TABLES)) {
    const val = finiteOr(pollutants[p], 0);
    const si = subIndex(val, bps);
    subIndices[p] = Math.round(si * 10) / 10;
    if (si > maxVal) {
      maxVal = si;
      dominant = p;
    }
  }
  return { aqi: maxVal, dominantPollutant: dominant, subIndices };
}

function evalTree(nodes: TreeNode[], features: number[], useLt: boolean): number | number[] {
  let idx = 0;
  while (true) {
    const node = nodes[idx];
    const featIdx = node[0];
    if (featIdx === -1) {
      return node[4];
    }
    const val = Math.fround(features[featIdx]);
    const thresh = Math.fround(node[1]);
    const goLeft = useLt ? val < thresh : val <= thresh;
    idx = goLeft ? node[2] : node[3];
  }
}

export function encodeFeatureVector(
  bundle: ModelBundle,
  numericMap: Record<string, number>,
  categoricalMap: Record<string, string>
): number[] {
  const vec: number[] = [];
  for (let i = 0; i < bundle.numeric_features.length; i++) {
    const fname = bundle.numeric_features[i];
    const v = numericMap[fname];
    vec.push(Number.isFinite(v) ? v : bundle.numeric_medians[i]);
  }
  for (let i = 0; i < bundle.categorical_features.length; i++) {
    const cname = bundle.categorical_features[i];
    const val = categoricalMap[cname];
    const cats = bundle.categorical_categories[i];
    for (const cat of cats) {
      vec.push(val === cat ? 1 : 0);
    }
  }
  return vec;
}

export function predictFromVector(
  bundle: ModelBundle,
  vec: number[]
): { predictedAqi: number; predictedCategory: string; classProbabilities: Record<string, number> } {
  const reg = bundle.regressor;
  let predictedAqi = 0;
  if (reg.kind === "random_forest_reg") {
    let sum = 0;
    for (const tree of reg.trees) {
      sum += evalTree(tree, vec, false) as number;
    }
    predictedAqi = sum / reg.trees.length;
  } else {
    let sum = reg.base_score ?? 0.5;
    for (const tree of reg.trees) {
      sum += evalTree(tree, vec, true) as number;
    }
    predictedAqi = sum;
  }
  predictedAqi = Number.isFinite(predictedAqi) ? Math.max(0, Math.min(500, predictedAqi)) : 0;

  const clf = bundle.classifier;
  const nClasses = clf.n_classes;
  const probs = new Array<number>(nClasses).fill(0);

  if (clf.kind === "random_forest_clf") {
    for (const tree of clf.trees) {
      const leafProbs = evalTree(tree, vec, false) as number[];
      for (let c = 0; c < nClasses; c++) {
        probs[c] += leafProbs[c];
      }
    }
    for (let c = 0; c < nClasses; c++) {
      probs[c] /= clf.trees.length;
    }
  } else {
    const margins = new Array<number>(nClasses).fill(0);
    const baseScores = clf.base_scores ?? new Array<number>(nClasses).fill(0);
    for (let c = 0; c < nClasses; c++) {
      margins[c] = baseScores[c];
    }
    for (let k = 0; k < clf.trees.length; k++) {
      const clsIdx = k % nClasses;
      margins[clsIdx] += evalTree(clf.trees[k], vec, true) as number;
    }
    const maxM = Math.max(...margins);
    let expSum = 0;
    for (let c = 0; c < nClasses; c++) {
      probs[c] = Math.exp(margins[c] - maxM);
      expSum += probs[c];
    }
    for (let c = 0; c < nClasses; c++) {
      probs[c] /= expSum;
    }
  }

  let bestIdx = 0;
  const probMap: Record<string, number> = {};
  for (let c = 0; c < nClasses; c++) {
    const label = bundle.aqi_buckets[c];
    probMap[label] = Math.round(probs[c] * 1000) / 1000;
    if (probs[c] > probs[bestIdx]) bestIdx = c;
  }

  return {
    predictedAqi: Math.round(predictedAqi * 10) / 10,
    predictedCategory: bundle.aqi_buckets[bestIdx],
    classProbabilities: probMap,
  };
}

export interface ForecastRequest {
  city: string;
  targetDate: string; // YYYY-MM-DD
  observedDate?: string; // YYYY-MM-DD (defaults to targetDate - 1 day)
  pollutants: Record<string, number>;
  lag1: number;
  lag2: number;
  lag3: number;
  lag7: number;
  liveForecastDays?: Array<{ date: string; pollutants: Record<string, number> }>;
}

function addDays(dateStr: string, deltaDays: number): string {
  const dt = new Date(`${dateStr}T00:00:00Z`);
  if (Number.isNaN(dt.getTime())) return "2026-12-15";
  dt.setUTCDate(dt.getUTCDate() + deltaDays);
  return dt.toISOString().slice(0, 10);
}

function diffDays(fromStr: string, toStr: string): number {
  const a = new Date(`${fromStr}T00:00:00Z`).getTime();
  const b = new Date(`${toStr}T00:00:00Z`).getTime();
  if (Number.isNaN(a) || Number.isNaN(b)) return 1;
  return Math.round((b - a) / (24 * 60 * 60 * 1000));
}

function sanitizePollutants(
  pollutants: Record<string, number>,
  baseline: CityBaseline
): Record<string, number> {
  const out: Record<string, number> = {};
  for (const col of POLLUTANT_COLS) {
    out[col] = finiteOr(pollutants[col], baseline[col]);
  }
  return out;
}

function buildWindow7(req: ForecastRequest, baseline: CityBaseline): number[] {
  const fb = finiteOr(baseline.latest_aqi ?? baseline.AQI, 100, 0, 500);
  const lag1 = finiteOr(req.lag1, fb, 0, 500);
  const lag2 = finiteOr(req.lag2, lag1, 0, 500);
  const lag3 = finiteOr(req.lag3, lag2, 0, 500);
  const lag7 = finiteOr(req.lag7, lag3, 0, 500);
  const lag4 = lag3 + (lag7 - lag3) * (1 / 4);
  const lag5 = lag3 + (lag7 - lag3) * (2 / 4);
  const lag6 = lag3 + (lag7 - lag3) * (3 / 4);
  return [lag1, lag2, lag3, lag4, lag5, lag6, lag7];
}

function stepFeaturesAndPredict(
  bundle: ModelBundle,
  city: string,
  targetDate: string,
  pollutants: Record<string, number>,
  window7Desc: number[], // [T-1, T-2, T-3, T-4, T-5, T-6, T-7]
  pm25Diff1: number
) {
  const dt = new Date(`${targetDate}T00:00:00Z`);
  const month = Number.isNaN(dt.getTime()) ? 1 : dt.getUTCMonth() + 1;
  const jsDay = Number.isNaN(dt.getTime()) ? 0 : dt.getUTCDay();
  const dayOfWeek = (jsDay + 6) % 7;
  const isWeekend = dayOfWeek >= 5 ? 1 : 0;
  const season = getIndianSeason(month);

  const baseline = bundle.city_baselines[city] ?? Object.values(bundle.city_baselines)[0];
  const expandingMean = finiteOr(baseline.expanding_mean_aqi, baseline.AQI);

  const cleanPols = sanitizePollutants(pollutants, baseline);
  const [lag1, lag2, lag3, , , , lag7] = window7Desc;
  const roll3 = (lag1 + lag2 + lag3) / 3;
  const roll7 = window7Desc.reduce((a, b) => a + b, 0) / 7;
  const variance7 = window7Desc.reduce((acc, v) => acc + (v - roll7) ** 2, 0) / 6;
  const std7 = Math.sqrt(variance7);
  const max7 = Math.max(...window7Desc);
  const min7 = Math.min(...window7Desc);

  const chron = [...window7Desc].reverse();
  const ewm = (span: number) => {
    const alpha = 2 / (span + 1);
    let val = chron[0];
    for (let i = 1; i < chron.length; i++) {
      val = alpha * chron[i] + (1 - alpha) * val;
    }
    return val;
  };

  const cpcb = computeCpcbAqi(cleanPols);
  const pm25 = cleanPols["PM2.5"];
  const pm10 = cleanPols.PM10;

  const numericMap: Record<string, number> = {
    Month: month,
    DayOfWeek: dayOfWeek,
    IsWeekend: isWeekend,
    Month_sin: Math.sin((2 * Math.PI * month) / 12),
    Month_cos: Math.cos((2 * Math.PI * month) / 12),
    AQI_lag_1: lag1,
    AQI_lag_2: lag2,
    AQI_lag_3: lag3,
    AQI_lag_7: lag7,
    AQI_roll_mean_3: roll3,
    AQI_roll_mean_7: roll7,
    AQI_roll_std_7: std7,
    AQI_roll_max_7: max7,
    AQI_roll_min_7: min7,
    PM25_roll_mean_7: pm25,
    AQI_ewm_3: ewm(3),
    AQI_ewm_7: ewm(7),
    PM25_ewm_3: pm25,
    AQI_diff_1: lag1 - lag2,
    AQI_diff_3: lag1 - lag3,
    City_expanding_mean: expandingMean,
    AQI_rel_to_city: lag1 / (expandingMean + 1),
    PM25_diff_1: Number.isFinite(pm25Diff1) ? pm25Diff1 : 0,
    PM_ratio: pm25 / (pm10 + 1),
    AQI_cpcb_prev1: cpcb.aqi,
  };

  for (const col of POLLUTANT_COLS) {
    numericMap[`${col}_prev1`] = cleanPols[col];
  }

  const vec = encodeFeatureVector(bundle, numericMap, { City: city, Season: season });
  const pred = predictFromVector(bundle, vec);

  return {
    ...pred,
    regressionCategory: aqiToBucket(pred.predictedAqi),
    currentCpcbAqi: Math.round(cpcb.aqi * 10) / 10,
    currentCpcbCategory: aqiToBucket(cpcb.aqi),
    dominantPollutant: cpcb.dominantPollutant,
    subIndices: cpcb.subIndices,
    season,
  };
}

export function buildFeaturesAndPredict(bundle: ModelBundle, req: ForecastRequest) {
  const baseline = bundle.city_baselines[req.city] ?? Object.values(bundle.city_baselines)[0];
  return stepFeaturesAndPredict(
    bundle,
    req.city,
    req.targetDate,
    req.pollutants,
    buildWindow7(req, baseline),
    0
  );
}

export interface HorizonPoint {
  date: string;
  predictedAqi: number;
  category: string;
  isSelectedTarget: boolean;
}

/**
 * Multi-step autoregressive ML forecast from observedDate + 1 up to targetDate.
 * Uses Open-Meteo live atmospheric forecast drivers for near-term steps when
 * available and smoothly reverts toward per-city monthly climatology + weekday
 * modulation for longer horizons so future dates reflect real seasonal dynamics.
 */
export function forecastToTargetDate(bundle: ModelBundle, req: ForecastRequest) {
  const observedDate = req.observedDate ?? addDays(req.targetDate, -1);
  const rawHorizon = diffDays(observedDate, req.targetDate);
  const targetHorizon = Math.max(0, rawHorizon);
  const simSteps = Math.min(90, Math.max(7, targetHorizon));

  const baseline = bundle.city_baselines[req.city] ?? Object.values(bundle.city_baselines)[0];
  const cityClim = bundle.monthly_climatology?.[req.city];
  const forecastMap = new Map<string, Record<string, number>>();
  for (const item of req.liveForecastDays ?? []) {
    forecastMap.set(item.date, item.pollutants);
  }

  const initPols = sanitizePollutants(req.pollutants, baseline);
  let window7Desc = buildWindow7(req, baseline);

  let prevPols: Record<string, number> = { ...initPols };
  let prevPm25 = prevPols["PM2.5"];

  const trajectory: HorizonPoint[] = [];
  let selectedResult = buildFeaturesAndPredict(bundle, { ...req, pollutants: initPols });

  for (let k = 1; k <= simSteps; k++) {
    const stepDate = addDays(observedDate, k);
    let stepPols: Record<string, number>;

    const liveDriver = forecastMap.get(stepDate);
    const stepDt = new Date(`${stepDate}T00:00:00Z`);
    const stepMonth = String(Number.isNaN(stepDt.getTime()) ? 1 : stepDt.getUTCMonth() + 1);
    const stepDow = Number.isNaN(stepDt.getTime()) ? 0 : (stepDt.getUTCDay() + 6) % 7;
    const dowFactor = stepDow === 6 ? 0.94 : stepDow === 5 ? 0.97 : 1.02;
    const monthClim = cityClim?.[stepMonth] ?? baseline;

    if (liveDriver) {
      // Open-Meteo drivers are indexed by their forecast date, not the prior day.
      // Using prevDate left the first forecast day on today's pollutants, making
      // today's estimate and tomorrow's forecast effectively identical.
      stepPols = { ...prevPols };
      for (const p of POLLUTANT_COLS) {
        stepPols[p] = finiteOr(liveDriver[p], finiteOr(monthClim[p], baseline[p]));
      }
    } else {
      // Forecasts without a weather driver begin easing toward the target date's
      // seasonal profile immediately, including the first day ahead.
      const persist = Math.exp(-0.22 * k);
      stepPols = {};
      for (const p of POLLUTANT_COLS) {
        const climV = finiteOr(monthClim[p], baseline[p]) * dowFactor;
        stepPols[p] = persist * initPols[p] + (1 - persist) * climV;
      }
    }

    const curPm25 = stepPols["PM2.5"];
    const pm25Diff1 = k === 1 ? 0 : curPm25 - prevPm25;
    const stepRes = stepFeaturesAndPredict(bundle, req.city, stepDate, stepPols, window7Desc, pm25Diff1);

    trajectory.push({
      date: stepDate,
      predictedAqi: stepRes.predictedAqi,
      category: stepRes.regressionCategory,
      isSelectedTarget: targetHorizon >= 1 && k === Math.min(simSteps, targetHorizon),
    });

    if (targetHorizon >= 1 && (k === targetHorizon || (targetHorizon > simSteps && k === simSteps))) {
      selectedResult = stepRes;
    }

    window7Desc = [stepRes.predictedAqi, ...window7Desc.slice(0, 6)];
    prevPols = stepPols;
    prevPm25 = curPm25;
  }

  // For horizons > 90 days out, evaluate using target month's seasonal climatology + weekly cycle
  if (targetHorizon > simSteps) {
    const tDt = new Date(`${req.targetDate}T00:00:00Z`);
    const tMonth = String(Number.isNaN(tDt.getTime()) ? 1 : tDt.getUTCMonth() + 1);
    const tDow = Number.isNaN(tDt.getTime()) ? 0 : (tDt.getUTCDay() + 6) % 7;
    const dowFactor = tDow === 6 ? 0.94 : tDow === 5 ? 0.97 : 1.02;
    const mClim = cityClim?.[tMonth] ?? baseline;
    const climAqi = Math.max(15, Math.min(500, (mClim.AQI ?? baseline.AQI) * dowFactor));
    const climPols: Record<string, number> = {};
    for (const p of POLLUTANT_COLS) climPols[p] = (mClim[p] ?? baseline[p]) * dowFactor;
    selectedResult = stepFeaturesAndPredict(
      bundle,
      req.city,
      req.targetDate,
      climPols,
      [climAqi, climAqi, climAqi, climAqi, climAqi, climAqi, climAqi],
      0
    );
  }

  return {
    ...selectedResult,
    horizonDays: targetHorizon,
    observedDate,
    trajectory,
  };
}
