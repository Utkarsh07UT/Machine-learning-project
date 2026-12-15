import { computeCpcbAqi } from "@/lib/mlEngine";

export const CORE_POLS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"] as const;
export type CorePol = (typeof CORE_POLS)[number];

export function getIstNow(): { todayStr: string; hourStr: string; nowMs: number } {
  const now = new Date();
  const istMs = now.getTime() + 5.5 * 60 * 60 * 1000;
  const iso = new Date(istMs).toISOString();
  return { todayStr: iso.slice(0, 10), hourStr: iso.slice(0, 16), nowMs: now.getTime() };
}

export function isValidIsoDate(dateStr: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(dateStr)) return false;
  const date = new Date(`${dateStr}T00:00:00Z`);
  return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === dateStr;
}

export function addDays(dateStr: string, delta: number): string {
  const dt = new Date(`${dateStr}T00:00:00Z`);
  if (Number.isNaN(dt.getTime())) return dateStr;
  dt.setUTCDate(dt.getUTCDate() + delta);
  return dt.toISOString().slice(0, 10);
}

export function daysBetween(aStr: string, bStr: string): number {
  const a = new Date(`${aStr}T00:00:00Z`).getTime();
  const b = new Date(`${bStr}T00:00:00Z`).getTime();
  if (!Number.isFinite(a) || !Number.isFinite(b)) return 0;
  return Math.round((b - a) / (24 * 60 * 60 * 1000));
}

function median(nums: number[]): number | null {
  const finite = nums.filter((n) => Number.isFinite(n));
  if (!finite.length) return null;
  const s = [...finite].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function clamp(val: number, lo: number, hi: number): number {
  if (!Number.isFinite(val)) return lo;
  return Math.max(lo, Math.min(hi, val));
}

function roundPol(key: CorePol, val: number): number {
  if (!Number.isFinite(val)) return 0;
  return key === "CO" ? Math.round(val * 100) / 100 : Math.round(val * 10) / 10;
}

// Piecewise inverse from US-EPA AQI sub-index (used by WAQI iaqi & phone weather apps)
// back to physical pollutant concentrations in Indian CPCB units (ug/m3, CO mg/m3).
export type EpBp = [number, number, number, number]; // [I_lo, I_hi, C_lo, C_hi]

export const US_EPA_PM25: EpBp[] = [
  [0, 50, 0, 12.0],
  [51, 100, 12.1, 35.4],
  [101, 150, 35.5, 55.4],
  [151, 200, 55.5, 150.4],
  [201, 300, 150.5, 250.4],
  [301, 400, 250.5, 350.4],
  [401, 500, 350.5, 500.4],
];

export const US_EPA_PM10: EpBp[] = [
  [0, 50, 0, 54],
  [51, 100, 55, 154],
  [101, 150, 155, 254],
  [151, 200, 255, 354],
  [201, 300, 355, 424],
  [301, 400, 425, 504],
  [401, 500, 505, 604],
];

export const US_EPA_O3_UG: EpBp[] = [
  [0, 50, 0, 54 * 1.96],
  [51, 100, 55 * 1.96, 70 * 1.96],
  [101, 150, 71 * 1.96, 85 * 1.96],
  [151, 200, 86 * 1.96, 105 * 1.96],
  [201, 300, 106 * 1.96, 200 * 1.96],
];

export const US_EPA_NO2_UG: EpBp[] = [
  [0, 50, 0, 53 * 1.88],
  [51, 100, 54 * 1.88, 100 * 1.88],
  [101, 150, 101 * 1.88, 360 * 1.88],
  [151, 200, 361 * 1.88, 649 * 1.88],
  [201, 300, 650 * 1.88, 1249 * 1.88],
];

export const US_EPA_SO2_UG: EpBp[] = [
  [0, 50, 0, 35 * 2.62],
  [51, 100, 36 * 2.62, 75 * 2.62],
  [101, 150, 76 * 2.62, 185 * 2.62],
  [151, 200, 186 * 2.62, 304 * 2.62],
];

export const US_EPA_CO_MG: EpBp[] = [
  [0, 50, 0, 4.4 * 1.145],
  [51, 100, 4.5 * 1.145, 9.4 * 1.145],
  [101, 150, 9.5 * 1.145, 12.4 * 1.145],
  [151, 200, 12.5 * 1.145, 15.4 * 1.145],
  [201, 300, 15.5 * 1.145, 30.4 * 1.145],
];

export function invertUsEpa(val: number, table: EpBp[]): number {
  if (!Number.isFinite(val)) return 0;
  const v = Math.max(0, Math.min(500, val));
  for (const [iLo, iHi, cLo, cHi] of table) {
    if (v <= iHi) {
      return cLo + ((v - iLo) / Math.max(1, iHi - iLo)) * (cHi - cLo);
    }
  }
  const last = table[table.length - 1];
  return last[3];
}

const CITY_NAME_ALIASES: Record<string, string[]> = {
  Gurugram: ["gurugram", "gurgaon"],
  Bengaluru: ["bengaluru", "bangalore"],
  Kochi: ["kochi", "cochin", "ernakulam", "eloor"],
  Ernakulam: ["ernakulam", "kochi", "eloor"],
  Kolkata: ["kolkata", "calcutta"],
  Mumbai: ["mumbai", "bombay"],
  Thiruvananthapuram: ["thiruvananthapuram", "trivandrum"],
};

const WAQI_TO_CORE: Record<string, CorePol> = {
  pm25: "PM2.5",
  pm10: "PM10",
  no2: "NO2",
  so2: "SO2",
  co: "CO",
  o3: "O3",
};

export interface StationReading {
  id: string;
  name: string;
  usEpaAqi: number;
  cpcbAqi: number;
  timestamp: string;
}

export interface WaqiObservation {
  stationId: string;
  usEpaAqi: number;
  cpcbAqi: number;
  cityObservedAqi: number;
  cityObservedUsEpa: number;
  dominantPol: CorePol;
  stationName: string;
  selectedStationName?: string;
  selectedStationCpcbAqi?: number;
  selectedStationUsEpaAqi?: number;
  stationCount: number;
  stations: StationReading[];
  observedDate: string;
  observedTimestamp: string;
  pols: Partial<Record<CorePol, number>>;
}

export interface OmDay {
  day: string;
  pols: Record<string, number>;
  aqi: number;
}

export interface CalibratedWindow {
  mergedLatestPols: Record<string, number>;
  latestCpcbAqi: number;
  ratios: Record<CorePol, number>;
  scaleOmPols: (omPols: Record<string, number>) => Record<string, number>;
  calibratedDays: OmDay[];
}

function ceilPm10Floor(pm25: number): number {
  return Math.ceil(pm25 * 1.15 * 10 - 1e-9) / 10;
}

export function enforcePm10Floor(pols: Record<string, number>): Record<string, number> {
  const pm25 = pols["PM2.5"];
  const pm10 = pols.PM10;
  if (typeof pm25 === "number" && Number.isFinite(pm25) && typeof pm10 === "number" && Number.isFinite(pm10) && pm10 < pm25 * 1.15) {
    return {
      ...pols,
      PM10: ceilPm10Floor(pm25),
    };
  }
  return pols;
}

const UPSTREAM_TIMEOUT_MS = 4500;
const MAX_STATION_AGE_MS = 72 * 3600 * 1000;

function buildFetchInit(
  revalidateSeconds: number,
  refresh?: boolean,
  headers?: Record<string, string>
): RequestInit {
  const base: RequestInit = {
    signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    ...(headers ? { headers } : {}),
  };
  if (refresh) {
    return { ...base, cache: "no-store" };
  }
  return { ...base, next: { revalidate: revalidateSeconds } };
}

function getDiurnal24hFactor(tsStr: string): number {
  const hourMatch = tsStr.match(/\b(\d{2}):\d{2}/);
  const reportHour = hourMatch ? Number(hourMatch[1]) : 16;
  if (reportHour >= 20 || reportHour <= 8) return 0.68;
  if ((reportHour >= 9 && reportHour <= 11) || (reportHour >= 17 && reportHour <= 19)) return 0.86;
  return 1.0;
}

function clampObservedDate(tsStr: string, todayStr: string): string {
  const rawDate = (tsStr || todayStr).slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(rawDate)) return todayStr;
  return rawDate <= todayStr ? rawDate : todayStr;
}

function computeStationCpcbAqi(usEpaAqi: number, domPolRaw: string, tsStr: string): number {
  const diurnal = getDiurnal24hFactor(tsStr);
  const core = WAQI_TO_CORE[domPolRaw] ?? "PM2.5";
  let conc: number;
  if (core === "PM2.5") conc = invertUsEpa(usEpaAqi, US_EPA_PM25) * diurnal;
  else if (core === "PM10") conc = invertUsEpa(usEpaAqi, US_EPA_PM10) * (0.5 + 0.5 * diurnal);
  else if (core === "NO2") conc = invertUsEpa(usEpaAqi, US_EPA_NO2_UG);
  else if (core === "SO2") conc = invertUsEpa(usEpaAqi, US_EPA_SO2_UG);
  else if (core === "CO") conc = invertUsEpa(usEpaAqi, US_EPA_CO_MG);
  else conc = invertUsEpa(usEpaAqi, US_EPA_O3_UG);
  const cpcb = Math.round(computeCpcbAqi({ [core]: conc }).aqi);
  return Number.isFinite(cpcb) ? cpcb : Math.round(usEpaAqi);
}

function robustMean(vals: Array<number | undefined | null>): number | null {
  const clean = vals.filter((v): v is number => typeof v === "number" && Number.isFinite(v) && v >= 0);
  if (!clean.length) return null;
  if (clean.length < 3) {
    return clean.reduce((a, b) => a + b, 0) / clean.length;
  }
  const med = median(clean);
  const filtered = med != null && med > 0 ? clean.filter((v) => v <= 3 * med) : clean;
  const target = filtered.length ? filtered : clean;
  return target.reduce((a, b) => a + b, 0) / target.length;
}

function convertIaqiToPols(
  iaqi: Partial<Record<"pm25" | "pm10" | "no2" | "so2" | "co" | "o3", number | null>>,
  tsStr: string,
  medianCityPols?: Record<string, number>,
  allowPm10BaselineBoost = true
): Partial<Record<CorePol, number>> {
  const diurnal = getDiurnal24hFactor(tsStr);
  const pols: Partial<Record<CorePol, number>> = {};

  if (typeof iaqi.pm25 === "number" && Number.isFinite(iaqi.pm25)) {
    pols["PM2.5"] = roundPol("PM2.5", invertUsEpa(iaqi.pm25, US_EPA_PM25) * diurnal);
  }
  if (typeof iaqi.pm10 === "number" && Number.isFinite(iaqi.pm10)) {
    pols.PM10 = roundPol("PM10", invertUsEpa(iaqi.pm10, US_EPA_PM10) * (0.5 + 0.5 * diurnal));
  }
  if (typeof iaqi.no2 === "number" && Number.isFinite(iaqi.no2)) {
    pols.NO2 = roundPol("NO2", invertUsEpa(iaqi.no2, US_EPA_NO2_UG));
  }
  if (typeof iaqi.so2 === "number" && Number.isFinite(iaqi.so2)) {
    pols.SO2 = roundPol("SO2", invertUsEpa(iaqi.so2, US_EPA_SO2_UG));
  }
  if (typeof iaqi.co === "number" && Number.isFinite(iaqi.co)) {
    pols.CO = roundPol("CO", invertUsEpa(iaqi.co, US_EPA_CO_MG));
  }
  if (typeof iaqi.o3 === "number" && Number.isFinite(iaqi.o3)) {
    pols.O3 = roundPol("O3", invertUsEpa(iaqi.o3, US_EPA_O3_UG));
  }

  // Preserve Indian city PM10 co-dominance and enforce physical PM10 >= 1.15 * PM2.5 floor
  if (typeof pols["PM2.5"] === "number") {
    const basePm25 = Math.max(10, medianCityPols?.["PM2.5"] ?? 45);
    const basePm10 = medianCityPols?.PM10 ?? basePm25 * 2.1;
    const cityPmRatio = clamp(basePm10 / basePm25, 1.4, 2.8);
    const estPm10 = roundPol("PM10", pols["PM2.5"] * cityPmRatio);
    if (pols.PM10 == null || (allowPm10BaselineBoost && pols.PM10 < estPm10)) {
      pols.PM10 = estPm10;
    }
    if (pols.PM10 < pols["PM2.5"] * 1.15) {
      pols.PM10 = ceilPm10Floor(pols["PM2.5"]);
    }
  }

  return pols;
}

interface ParsedFeedStation {
  aqi: number;
  domPol: string;
  name: string;
  tsStr: string;
  dateStr: string;
  ageMs: number;
  iaqi: Record<string, number>;
}

async function fetchAndParseStationFeed(
  sid: string,
  fallbackCity: string,
  todayStr: string,
  nowMs: number,
  refresh?: boolean
): Promise<ParsedFeedStation | null> {
  const [nowRes, obsRes] = await Promise.allSettled([
    fetch(
      `https://api.waqi.info/api/feed/@${encodeURIComponent(sid)}/now.json`,
      buildFetchInit(300, refresh, { "User-Agent": "Mozilla/5.0" })
    ).then((r) => (r.ok ? r.json() : null)),
    fetch(
      `https://api.waqi.info/api/feed/@${encodeURIComponent(sid)}/obs.en.json`,
      buildFetchInit(300, refresh, { "User-Agent": "Mozilla/5.0" })
    ).then((r) => (r.ok ? r.json() : null)),
  ]);

  const nowJson = nowRes.status === "fulfilled" ? nowRes.value : null;
  const obsJson = obsRes.status === "fulfilled" ? obsRes.value : null;
  const nowList = (nowJson?.rxs?.obs ?? []) as Array<{
    status?: string;
    msg?: {
      aqi?: number | string;
      dominentpol?: string;
      city?: { name?: string };
      time?: { s?: string; iso?: string };
    };
  }>;
  const nowMsg = nowList.find((o) => o.status === "ok" && o.msg)?.msg;
  if (!nowMsg || typeof nowMsg.aqi !== "number" || !Number.isFinite(nowMsg.aqi) || nowMsg.aqi <= 0) {
    return null;
  }

  const tsIso = nowMsg.time?.iso ?? "";
  const tsStr = nowMsg.time?.s ?? tsIso.slice(0, 19).replace("T", " ");
  const tsEpoch = tsIso ? Date.parse(tsIso) : Date.parse(tsStr.replace(" ", "T") + "+05:30");
  const ageMs = Number.isFinite(tsEpoch) ? Math.abs(nowMs - tsEpoch) : 0;
  if (Number.isFinite(tsEpoch) && ageMs > MAX_STATION_AGE_MS) return null;

  // Optional detailed pollutant breakdown from obs.en.json ONLY when fresh (<= 72h)
  const iaqi: Record<string, number> = {};
  const obsList = (obsJson?.rxs?.obs ?? []) as Array<{
    status?: string;
    msg?: {
      time?: { utc?: { s?: string; v?: number } };
      iaqi?: Array<{ p: string; v: Array<number | string> }>;
    };
  }>;
  const obsMsg = obsList.find((o) => o.status === "ok" && o.msg)?.msg;
  const obsEpoch = obsMsg?.time?.utc?.v ? obsMsg.time.utc.v * 1000 : NaN;
  const obsFresh = Number.isFinite(obsEpoch) && Math.abs(nowMs - obsEpoch) <= MAX_STATION_AGE_MS;
  if (obsFresh && obsMsg) {
    for (const p of obsMsg.iaqi ?? []) {
      if (Array.isArray(p.v) && typeof p.v[0] === "number" && Number.isFinite(p.v[0])) {
        iaqi[p.p] = p.v[0];
      }
    }
  }

  // Keep now.json as primary truth for dominant pollutant AQI
  const rawDom = String(nowMsg.dominentpol ?? "pm25").toLowerCase();
  const domPol = WAQI_TO_CORE[rawDom] ? rawDom : "pm25";
  iaqi[domPol] = nowMsg.aqi;

  return {
    aqi: nowMsg.aqi,
    domPol,
    name: (nowMsg.city?.name ?? fallbackCity).replace(/,\s*India$/i, "").trim() || fallbackCity,
    tsStr: tsStr || todayStr,
    dateStr: clampObservedDate(tsStr, todayStr),
    ageMs,
    iaqi,
  };
}

export async function fetchWaqiLive(
  city: string,
  lat: number,
  lon: number,
  todayStr: string,
  nowMs: number,
  medianCityPols?: Record<string, number>,
  opts?: { stationId?: string; refresh?: boolean }
): Promise<WaqiObservation | null> {
  const refresh = opts?.refresh === true;
  const requestedStationId = opts?.stationId?.trim() || "city-average";
  const bounds = `${(lat - 0.45).toFixed(3)},${(lon - 0.45).toFixed(3)},${(lat + 0.45).toFixed(3)},${(lon + 0.45).toFixed(3)}`;

  const [boundsRes, searchRes] = await Promise.allSettled([
    fetch(
      `https://api.waqi.info/mapq/bounds/?bounds=${bounds}`,
      buildFetchInit(600, refresh, { "User-Agent": "AeroMetrix-AQI/1.0" })
    ),
    fetch(
      `https://search.waqi.info/nsearch/full/${encodeURIComponent(city)}`,
      buildFetchInit(600, refresh, { "User-Agent": "AeroMetrix-AQI/1.0" })
    ),
  ]);

  const aliases = CITY_NAME_ALIASES[city] ?? [city.toLowerCase()];
  interface RawStation {
    id: string;
    name: string;
    nameMatch: boolean;
    usEpaAqi: number;
    domPolRaw: string;
    timestamp: string;
    ageMs: number;
    dist: number;
  }
  const byId = new Map<string, RawStation>();

  if (boundsRes.status === "fulfilled" && boundsRes.value.ok) {
    const arr = (await boundsRes.value.json()) as Array<{
      lat: number;
      lon: number;
      city?: string;
      x?: string;
      aqi?: string;
      pol?: string;
      utime?: string;
      stamp?: number;
    }>;
    if (Array.isArray(arr)) {
      for (const s of arr) {
        const sid = String(s.x ?? "").trim();
        if (!sid) continue;
        const aqiNum = /^\d+$/.test(String(s.aqi ?? "").trim()) ? Number(s.aqi) : NaN;
        if (!Number.isFinite(aqiNum) || aqiNum <= 0) continue;

        const utime = String(s.utime ?? "").trim();
        const tsEpoch =
          typeof s.stamp === "number" && Number.isFinite(s.stamp) && s.stamp > 0
            ? s.stamp * 1000
            : utime
              ? Date.parse(utime.replace(" ", "T") + "+05:30")
              : NaN;
        if (!Number.isFinite(tsEpoch)) continue;
        const ageMs = Math.abs(nowMs - tsEpoch);
        if (ageMs > MAX_STATION_AGE_MS) continue;

        const cname = String(s.city ?? "").toLowerCase();
        const nameMatch = aliases.some((a) => cname.includes(a));
        const cleanName = String(s.city ?? city).replace(/,\s*India$/i, "").trim() || city;
        const rawPol = String(s.pol ?? "pm25").toLowerCase();
        const domPolRaw = WAQI_TO_CORE[rawPol] ? rawPol : "pm25";
        const dist =
          typeof s.lat === "number" &&
          typeof s.lon === "number" &&
          Number.isFinite(s.lat) &&
          Number.isFinite(s.lon)
            ? Math.hypot(s.lat - lat, s.lon - lon)
            : 0.25;

        byId.set(sid, {
          id: sid,
          name: cleanName,
          nameMatch,
          usEpaAqi: aqiNum,
          domPolRaw,
          timestamp: utime || todayStr,
          ageMs,
          dist,
        });
      }
    }
  }

  if (searchRes.status === "fulfilled" && searchRes.value.ok) {
    const payload = (await searchRes.value.json()) as {
      results?: Array<{
        x?: number;
        c?: string;
        n?: string[];
        s?: { a?: string; t?: string[]; n?: string[] };
      }>;
    };
    for (const item of payload.results ?? []) {
      if (item.c !== "IN" || !item.x) continue;
      const sid = String(item.x).trim();
      if (!sid || byId.has(sid)) continue;

      const aqiNum = /^\d+$/.test(String(item.s?.a ?? "").trim()) ? Number(item.s?.a) : NaN;
      if (!Number.isFinite(aqiNum) || aqiNum <= 0) continue;

      const nameParts = item.s?.n ?? item.n ?? [];
      const fullName = nameParts.join(" ").trim();
      if (!aliases.some((a) => fullName.toLowerCase().includes(a))) continue;

      const tArr = item.s?.t ?? [];
      let isoCandidate = "";
      let displayTs = todayStr;
      if (tArr.length >= 2 && /^[+-]\d{2}:\d{2}$/.test(tArr[1])) {
        isoCandidate = `${tArr[0].replace(" ", "T")}${tArr[1]}`;
        displayTs = tArr[0];
      } else if (tArr[0]) {
        isoCandidate = tArr[0].includes("T") ? tArr[0] : `${tArr[0].replace(" ", "T")}+05:30`;
        displayTs = tArr[0].slice(0, 19).replace("T", " ");
      }
      const tsEpoch = isoCandidate ? Date.parse(isoCandidate) : NaN;
      if (!Number.isFinite(tsEpoch)) continue;
      const ageMs = Math.abs(nowMs - tsEpoch);
      if (ageMs > MAX_STATION_AGE_MS) continue;

      const cleanName = (item.s?.n?.[0] ?? fullName).replace(/,\s*India$/i, "").trim() || city;
      byId.set(sid, {
        id: sid,
        name: cleanName,
        nameMatch: true,
        usEpaAqi: aqiNum,
        domPolRaw: "pm25",
        timestamp: displayTs,
        ageMs,
        dist: 0.05,
      });
    }
  }

  const allFresh = Array.from(byId.values());
  const matched = allFresh.filter((s) => s.nameMatch);
  const pool = matched.length > 0 ? matched : allFresh;
  if (!pool.length) return null;

  // Median used solely as an outlier guard (> 3x median) before computing true arithmetic mean
  const medAqi = median(pool.map((s) => s.usEpaAqi));
  const cleanPool =
    pool.length >= 3 && medAqi != null && medAqi > 0
      ? pool.filter((s) => s.usEpaAqi <= 3 * medAqi)
      : pool;
  const activePool = cleanPool.length > 0 ? cleanPool : pool;

  const stations: StationReading[] = activePool
    .map((s) => ({
      id: s.id,
      name: s.name,
      usEpaAqi: Math.round(s.usEpaAqi),
      cpcbAqi: computeStationCpcbAqi(s.usEpaAqi, s.domPolRaw, s.timestamp),
      timestamp: s.timestamp,
    }))
    .sort((a, b) => a.name.localeCompare(b.name));

  const cityObservedUsEpa = Math.round(
    stations.reduce((sum, s) => sum + s.usEpaAqi, 0) / stations.length
  );
  const cityObservedAqi = Math.round(
    stations.reduce((sum, s) => sum + s.cpcbAqi, 0) / stations.length
  );

  // If a specific station is selected, fetch only that exact station's now.json + obs.en.json
  if (requestedStationId !== "city-average") {
    const selectedFeed = await fetchAndParseStationFeed(
      requestedStationId,
      city,
      todayStr,
      nowMs,
      refresh
    );
    if (selectedFeed) {
      const pols = convertIaqiToPols(selectedFeed.iaqi, selectedFeed.tsStr, medianCityPols, false);
      const computedStationCpcb = Math.round(computeCpcbAqi(pols as Record<string, number>).aqi);
      const selectedStationCpcbAqi =
        Number.isFinite(computedStationCpcb) && computedStationCpcb > 0
          ? computedStationCpcb
          : computeStationCpcbAqi(selectedFeed.aqi, selectedFeed.domPol, selectedFeed.tsStr);
      const selectedStationUsEpaAqi = Math.round(selectedFeed.aqi);

      return {
        stationId: requestedStationId,
        usEpaAqi: selectedStationUsEpaAqi,
        cpcbAqi: selectedStationCpcbAqi,
        cityObservedAqi,
        cityObservedUsEpa,
        dominantPol: WAQI_TO_CORE[selectedFeed.domPol] ?? "PM2.5",
        stationName: selectedFeed.name,
        selectedStationName: selectedFeed.name,
        selectedStationCpcbAqi,
        selectedStationUsEpaAqi,
        stationCount: stations.length,
        stations,
        observedDate: selectedFeed.dateStr,
        observedTimestamp: selectedFeed.tsStr,
        pols,
      };
    }
  }

  // City Average mode: fetch obs.en.json / now.json only for top 3 freshest/closest stations
  const priorityPool = [...activePool].sort((a, b) => {
    const aRecent = a.timestamp.slice(0, 10) >= todayStr.slice(0, 8) ? 1 : 0;
    const bRecent = b.timestamp.slice(0, 10) >= todayStr.slice(0, 8) ? 1 : 0;
    if (bRecent !== aRecent) return bRecent - aRecent;
    if (a.ageMs !== b.ageMs) return a.ageMs - b.ageMs;
    return a.dist - b.dist;
  });

  const detailFeeds = await Promise.allSettled(
    priorityPool
      .slice(0, 3)
      .map((s) => fetchAndParseStationFeed(s.id, s.name, todayStr, nowMs, refresh))
  );
  const validDetails = detailFeeds
    .filter((r): r is PromiseFulfilledResult<ParsedFeedStation | null> => r.status === "fulfilled")
    .map((r) => r.value)
    .filter((v): v is ParsedFeedStation => v !== null)
    .sort((a, b) => a.ageMs - b.ageMs);

  const rep = validDetails[0];
  const repTsStr = rep?.tsStr ?? priorityPool[0].timestamp ?? todayStr;
  const repDateStr = rep?.dateStr ?? clampObservedDate(repTsStr, todayStr);
  const repDomRaw = rep?.domPol ?? priorityPool[0].domPolRaw;
  const dominantPol: CorePol = WAQI_TO_CORE[repDomRaw] ?? "PM2.5";

  const pm25Mean = robustMean(validDetails.map((s) => s.iaqi.pm25));
  const pm10Mean = robustMean(validDetails.map((s) => s.iaqi.pm10));
  const no2Mean = robustMean(validDetails.map((s) => s.iaqi.no2));
  const so2Mean = robustMean(validDetails.map((s) => s.iaqi.so2));
  const coMean = robustMean(validDetails.map((s) => s.iaqi.co));
  const o3Mean = robustMean(validDetails.map((s) => s.iaqi.o3));

  const anchoredIaqi: Partial<Record<"pm25" | "pm10" | "no2" | "so2" | "co" | "o3", number | null>> = {
    pm25: dominantPol === "PM2.5" ? cityObservedUsEpa : pm25Mean,
    pm10: dominantPol === "PM10" && pm10Mean == null ? cityObservedUsEpa : pm10Mean,
    no2: dominantPol === "NO2" && no2Mean == null ? cityObservedUsEpa : no2Mean,
    so2: dominantPol === "SO2" && so2Mean == null ? cityObservedUsEpa : so2Mean,
    co: dominantPol === "CO" && coMean == null ? cityObservedUsEpa : coMean,
    o3: dominantPol === "O3" && o3Mean == null ? cityObservedUsEpa : o3Mean,
  };

  const pols = convertIaqiToPols(anchoredIaqi, repTsStr, medianCityPols, true);

  return {
    stationId: "city-average",
    usEpaAqi: cityObservedUsEpa,
    cpcbAqi: cityObservedAqi,
    cityObservedAqi,
    cityObservedUsEpa,
    dominantPol,
    stationName: `City Average (${stations.length} Active ${stations.length === 1 ? "Station" : "Stations"})`,
    stationCount: stations.length,
    stations,
    observedDate: repDateStr,
    observedTimestamp: repTsStr,
    pols,
  };
}

function computeDominantRatio(
  waqiPols: Partial<Record<CorePol, number>>,
  dominantPol: CorePol,
  refPols?: Record<string, number>
): number {
  if (!refPols) return 1.0;
  const candidates: CorePol[] = [dominantPol, ...CORE_POLS.filter((k) => k !== dominantPol)];
  for (const k of candidates) {
    const wv = waqiPols[k];
    const ov = refPols[k];
    const thresh = k === "CO" ? 0.01 : 0.1;
    if (typeof wv === "number" && Number.isFinite(wv) && typeof ov === "number" && Number.isFinite(ov) && ov > thresh) {
      return clamp(wv / ov, 0.35, 3.0);
    }
  }
  return 1.0;
}

export async function fetchOpenMeteoDaily(
  lat: number,
  lon: number,
  opts: {
    pastDays?: number;
    forecastDays?: number;
    startDate?: string;
    endDate?: string;
    todayStr?: string;
    hourStr?: string;
    revalidateSeconds?: number;
    refresh?: boolean;
  },
  basePols: Record<string, number>
): Promise<OmDay[]> {
  const params = new URLSearchParams({
    latitude: String(lat),
    longitude: String(lon),
    hourly: "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone",
    timezone: "Asia/Kolkata",
  });
  if (opts.startDate && opts.endDate) {
    params.set("start_date", opts.startDate);
    params.set("end_date", opts.endDate);
  } else {
    params.set("past_days", String(opts.pastDays ?? 9));
    params.set("forecast_days", String(opts.forecastDays ?? 6));
  }

  const url = `https://air-quality-api.open-meteo.com/v1/air-quality?${params.toString()}`;
  const res = await fetch(url, buildFetchInit(opts.revalidateSeconds ?? 1800, opts.refresh));
  if (!res.ok) return [];

  const payload = await res.json();
  const hourly = payload?.hourly as
    | {
        time: string[];
        pm2_5: Array<number | null>;
        pm10: Array<number | null>;
        carbon_monoxide: Array<number | null>;
        nitrogen_dioxide: Array<number | null>;
        sulphur_dioxide: Array<number | null>;
        ozone: Array<number | null>;
      }
    | undefined;
  if (!hourly || !Array.isArray(hourly.time)) return [];

  const byDay = new Map<
    string,
    { pm25: number[]; pm10: number[]; co: number[]; no2: number[]; so2: number[]; o3: number[] }
  >();
  for (let i = 0; i < hourly.time.length; i++) {
    const ts = String(hourly.time[i] ?? "").slice(0, 16);
    const day = ts.slice(0, 10);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) continue;
    if (opts.todayStr && opts.hourStr && day === opts.todayStr && ts > opts.hourStr) continue;
    const pm25Val = hourly.pm2_5?.[i];
    const pm10Val = hourly.pm10?.[i];
    if (typeof pm25Val !== "number" || !Number.isFinite(pm25Val)) continue;
    if (typeof pm10Val !== "number" || !Number.isFinite(pm10Val)) continue;

    const entry = byDay.get(day) ?? { pm25: [], pm10: [], co: [], no2: [], so2: [], o3: [] };
    entry.pm25.push(pm25Val);
    entry.pm10.push(pm10Val);
    const coVal = hourly.carbon_monoxide?.[i];
    if (typeof coVal === "number" && Number.isFinite(coVal)) entry.co.push(coVal / 1000);
    const no2Val = hourly.nitrogen_dioxide?.[i];
    if (typeof no2Val === "number" && Number.isFinite(no2Val)) entry.no2.push(no2Val);
    const so2Val = hourly.sulphur_dioxide?.[i];
    if (typeof so2Val === "number" && Number.isFinite(so2Val)) entry.so2.push(so2Val);
    const o3Val = hourly.ozone?.[i];
    if (typeof o3Val === "number" && Number.isFinite(o3Val)) entry.o3.push(o3Val);
    byDay.set(day, entry);
  }

  const avg = (arr: number[], fb: number) => {
    const fallback = Number.isFinite(fb) ? fb : 0;
    return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : fallback;
  };

  return Array.from(byDay.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([day, g]) => {
      const pols: Record<string, number> = {
        ...basePols,
        "PM2.5": roundPol("PM2.5", avg(g.pm25, basePols["PM2.5"])),
        PM10: roundPol("PM10", avg(g.pm10, basePols.PM10)),
        CO: roundPol("CO", avg(g.co, basePols.CO)),
        NO2: roundPol("NO2", avg(g.no2, basePols.NO2)),
        SO2: roundPol("SO2", avg(g.so2, basePols.SO2)),
        O3: roundPol("O3", avg(g.o3, basePols.O3)),
      };
      const rawAqi = computeCpcbAqi(pols).aqi;
      return { day, pols, aqi: Number.isFinite(rawAqi) ? Math.round(rawAqi) : 0 };
    });
}

export function calibrateWithWaqi(
  allOmDays: OmDay[],
  waqi: WaqiObservation,
  basePols: Record<string, number>
): CalibratedWindow {
  const omRef =
    allOmDays.find((d) => d.day === waqi.observedDate) ??
    allOmDays.filter((d) => d.day <= waqi.observedDate).slice(-1)[0];
  const refPols = omRef?.pols ?? basePols;
  const domRatio = computeDominantRatio(waqi.pols, waqi.dominantPol, refPols);

  const mergedLatestPols: Record<string, number> = {
    ...basePols,
    ...refPols,
  };
  for (const k of CORE_POLS) {
    const wv = waqi.pols[k];
    const rv = refPols[k];
    if (typeof wv === "number" && Number.isFinite(wv)) {
      mergedLatestPols[k] = wv;
    } else if (typeof rv === "number" && Number.isFinite(rv)) {
      if (k === "PM2.5" || k === "PM10") {
        mergedLatestPols[k] = roundPol(k, rv * domRatio);
      } else if (k === "O3") {
        // Particulate surges titrate ground O3 down; never multiply O3 by PM domRatio
        const baseO3 = Number.isFinite(basePols.O3) ? basePols.O3 : 32;
        mergedLatestPols[k] = roundPol(k, clamp(0.45 * rv + 0.55 * baseO3, 4, 90));
      } else {
        const damped = clamp(domRatio, 0.75, 1.35);
        const cap = Number.isFinite(basePols[k]) ? basePols[k] * 2.5 : rv * 2.5;
        mergedLatestPols[k] = roundPol(k, clamp(rv * damped, 0.1, Math.max(0.2, cap)));
      }
    }
  }
  const enforcedLatest = enforcePm10Floor(mergedLatestPols);
  const rawLatestAqi = computeCpcbAqi(enforcedLatest).aqi;
  const latestCpcbAqi = Number.isFinite(rawLatestAqi) ? Math.round(rawLatestAqi) : waqi.cpcbAqi;

  // Anchor recent curve and forecast drivers with damped additive residual alignment
  // (avoids multiplying clean or already-spiked Open-Meteo days by a single hour's ratio)
  const ratios = {} as Record<CorePol, number>;
  const deltas = {} as Record<CorePol, number>;
  for (const k of CORE_POLS) {
    const wv = enforcedLatest[k];
    const ov = omRef?.pols[k];
    const thresh = k === "CO" ? 0.01 : 0.1;
    const rawRatio =
      typeof ov === "number" && Number.isFinite(ov) && ov > thresh && typeof wv === "number" && Number.isFinite(wv)
        ? wv / ov
        : domRatio;
    ratios[k] = clamp(rawRatio, 0.55, 1.85);
    const maxShift = k === "CO" ? 1.2 : k === "PM10" ? 75 : 50;
    deltas[k] =
      typeof ov === "number" && Number.isFinite(ov) && typeof wv === "number" && Number.isFinite(wv)
        ? clamp(wv - ov, -maxShift, maxShift)
        : 0;
  }

  const scaleOmPols = (omPols: Record<string, number>): Record<string, number> => {
    const out = { ...omPols };
    for (const k of CORE_POLS) {
      const cur = typeof omPols[k] === "number" && Number.isFinite(omPols[k]) ? Math.max(0, omPols[k]) : 0;
      const ovRaw = omRef?.pols[k];
      const ov = typeof ovRaw === "number" && Number.isFinite(ovRaw) ? Math.max(0, ovRaw) : cur;
      const damp = Math.min(1.0, (ov + 10) / (cur + 10));
      out[k] = Math.max(0, roundPol(k, cur + 0.5 * deltas[k] * damp));
    }
    return enforcePm10Floor(out);
  };

  const calibratedDays: OmDay[] = allOmDays.map((d) => {
    if (d.day === waqi.observedDate) {
      return { day: d.day, pols: enforcedLatest, aqi: latestCpcbAqi };
    }
    const sp = scaleOmPols(d.pols);
    const dayAqi = computeCpcbAqi(sp).aqi;
    return { day: d.day, pols: sp, aqi: Number.isFinite(dayAqi) ? Math.round(dayAqi) : d.aqi };
  });
  if (!calibratedDays.some((d) => d.day === waqi.observedDate)) {
    calibratedDays.push({
      day: waqi.observedDate,
      pols: enforcedLatest,
      aqi: latestCpcbAqi,
    });
    calibratedDays.sort((a, b) => a.day.localeCompare(b.day));
  }

  return {
    mergedLatestPols: enforcedLatest,
    latestCpcbAqi,
    ratios,
    scaleOmPols,
    calibratedDays,
  };
}
