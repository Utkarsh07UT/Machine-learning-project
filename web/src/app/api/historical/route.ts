import { NextResponse } from "next/server";
import modelBundleJson from "@/data/model_bundle.json";
import historyArchiveJson from "@/data/history_archive.json";
import { POLLUTANT_COLS, computeCpcbAqi, type ModelBundle } from "@/lib/mlEngine";
import {
  addDays,
  calibrateWithWaqi,
  daysBetween,
  enforcePm10Floor,
  fetchOpenMeteoDaily,
  fetchWaqiLive,
  getIstNow,
  isValidIsoDate,
  type OmDay,
} from "@/lib/liveStations";

const bundle = modelBundleJson as unknown as ModelBundle;

function calendarLags(days: OmDay[], targetDate: string, fallbackAqi: number) {
  const byDate = new Map(days.map((day) => [day.day, day.aqi]));
  const lagFor = (offset: number) => byDate.get(addDays(targetDate, -offset)) ?? fallbackAqi;
  return { lag1: lagFor(1), lag2: lagFor(2), lag3: lagFor(3), lag7: lagFor(7) };
}

function sanitizeOpenMeteoHistoricalDay(
  day: OmDay,
  basePols: Record<string, number>
): OmDay {
  const floored = enforcePm10Floor(day.pols);
  const o3 = floored.O3;
  const baseO3 = typeof basePols.O3 === "number" && Number.isFinite(basePols.O3) ? basePols.O3 : 32;
  let pols = floored;
  if (typeof o3 === "number" && Number.isFinite(o3) && (o3 > 60 || o3 > baseO3 * 1.3)) {
    const blendedO3 = Math.round(Math.max(4, Math.min(90, 0.45 * o3 + 0.55 * baseO3)) * 10) / 10;
    pols = { ...floored, O3: blendedO3 };
  }
  const rawAqi = computeCpcbAqi(pols).aqi;
  return {
    day: day.day,
    pols,
    aqi: Number.isFinite(rawAqi) ? Math.round(rawAqi) : day.aqi,
  };
}

function buildOpenMeteoHistoricalResponse(
  rawDays: OmDay[],
  city: string,
  targetDate: string,
  basePols: Record<string, number>
) {
  const dayList = rawDays.map((d) => sanitizeOpenMeteoHistoricalDay(d, basePols));
  const prior = dayList.filter((d) => d.day < targetDate);
  if (prior.length < 7) return null;
  const prev = prior[prior.length - 1];
  return NextResponse.json({
    source: "open-meteo-historical",
    city,
    targetDate,
    observedDate: prev.day,
    // CAMS is modeled/reanalysis data, not an official ground observation.
    actualAqi: null,
    pollutants: prev.pols,
    lags: calendarLags(dayList, targetDate, prev.aqi),
    recentHistory: prior.slice(-7).map((d) => ({ date: d.day, aqi: d.aqi })),
    futureObserved: [],
  });
}

type ArchiveRow = [
  string,
  number,
  number | null,
  number | null,
  number | null,
  number | null,
  number | null,
  number | null
];
interface HistoryArchive {
  pollutants: string[];
  cities: Record<string, ArchiveRow[]>;
}
const archive = historyArchiveJson as unknown as HistoryArchive;

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const requestedDate = searchParams.get("date");
  if (!requestedDate || !isValidIsoDate(requestedDate)) {
    return NextResponse.json(
      { error: "A valid date in YYYY-MM-DD format is required" },
      { status: 400 }
    );
  }
  const targetDate = requestedDate;
  const rawCity = searchParams.get("city") ?? "Delhi";
  if (!bundle.city_baselines[rawCity]) {
    return NextResponse.json({ error: `Unknown city: ${rawCity}` }, { status: 400 });
  }
  const city = bundle.city_baselines[rawCity] ? rawCity : bundle.cities[0];
  const base = bundle.city_baselines[city];
  const coords = bundle.city_coords?.[city];

  const basePols: Record<string, number> = {};
  const latestBasePols: Record<string, number> = {};
  for (const p of POLLUTANT_COLS) {
    basePols[p] = base[p];
    latestBasePols[p] = base.latest_pollutants?.[p] ?? base[p];
  }

  const { todayStr, hourStr, nowMs } = getIstNow();
  const daysFromToday = daysBetween(targetDate, todayStr);
  const rows = archive.cities[city] ?? [];
  // Use the bundled record immediately when it already covers this date. The
  // archive is static (and post-cutoff rows are estimates), while live-source
  // calibration otherwise adds several seconds to every date change.
  const hasExactArchiveRow = rows.some((row) => row[0] === targetDate);

  // Recent window (within 14 days of today and after official CPCB bulletin cutoff 2026-10-25):
  // calibrate Open-Meteo with live WAQI ground-station ratios so recent dates match Live Mode.
  // Official CPCB bulletins (<= 2026-10-25) remain untouched in Case 1.
  if (
    !hasExactArchiveRow &&
    coords &&
    targetDate > "2026-10-25" &&
    daysFromToday >= 0 &&
    daysFromToday <= 14
  ) {
    try {
      const [lat, lon] = coords;
      const startDate = addDays(targetDate, -8);
      const endDate = targetDate >= todayStr ? targetDate : todayStr;

      const [waqiRes, omRes] = await Promise.allSettled([
        fetchWaqiLive(city, lat, lon, todayStr, nowMs, basePols),
        fetchOpenMeteoDaily(
          lat,
          lon,
          { startDate, endDate, todayStr, hourStr, revalidateSeconds: 1800 },
          latestBasePols
        ),
      ]);

      const waqi = waqiRes.status === "fulfilled" ? waqiRes.value : null;
      const allOmDays = omRes.status === "fulfilled" ? omRes.value : [];

      if (waqi && allOmDays.length > 0) {
        const cal = calibrateWithWaqi(allOmDays, waqi, latestBasePols);
        const prior = cal.calibratedDays.filter((d) => d.day < targetDate);
        if (prior.length >= 7) {
          const prev = prior[prior.length - 1];

          return NextResponse.json({
            source: "waqi-calibrated-historical",
            city,
            targetDate,
            observedDate: prev.day,
            // Calibrated Open-Meteo values remain estimates, not CPCB observations.
            actualAqi: null,
            pollutants: prev.pols,
            lags: calendarLags(cal.calibratedDays, targetDate, prev.aqi),
            recentHistory: prior.slice(-7).map((d) => ({ date: d.day, aqi: d.aqi })),
            futureObserved: [],
          });
        }
      }

      if (allOmDays.length > 0) {
        const res = buildOpenMeteoHistoricalResponse(allOmDays, city, targetDate, basePols);
        if (res) return res;
      }
    } catch {
      // Fall through to archive or seasonal climatology fallback
    }
  }

  // Binary search for exact targetDate
  let lo = 0;
  let hi = rows.length - 1;
  let foundIdx = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const d = rows[mid][0];
    if (d === targetDate) {
      foundIdx = mid;
      break;
    }
    if (d < targetDate) lo = mid + 1;
    else hi = mid - 1;
  }

  // Archive rows can have missing calendar days. Resolve lags by date instead
  // of treating the previous row as T-1 (or seven rows back as T-7).
  if (foundIdx >= 0) {
    const target = rows[foundIdx];
    const rowsByDate = new Map(rows.map((row) => [row[0], row]));
    const exactPriorDays = Array.from({ length: 7 }, (_, i) => rowsByDate.get(addDays(targetDate, -(i + 1))));
    const priorRecords = rows
      .slice(0, foundIdx)
      .slice(-7)
      .map((r) => ({ date: r[0], aqi: r[1] }));
    const latestPrior = rows
      .slice(0, foundIdx)
      .filter((r) => daysBetween(r[0], targetDate) > 0)
      .at(-1);
    // Use the nearest recorded day for pollutant inputs if T-1 is absent, and
    // report its real date so the UI does not claim it was yesterday.
    const prev = latestPrior ?? target;
    const prevDt = new Date(`${prev[0]}T00:00:00Z`);
    const prevMonth = String(Number.isNaN(prevDt.getTime()) ? 1 : prevDt.getUTCMonth() + 1);
    const clim = bundle.monthly_climatology?.[city]?.[prevMonth];
    const seasonalPols: Record<string, number> = { ...basePols };
    if (clim) {
      for (const p of POLLUTANT_COLS) {
        if (typeof clim[p] === "number") seasonalPols[p] = clim[p];
      }
    }
    const fallbackPols = prev[2] === null ? seasonalPols : basePols;
    const rawPols: Record<string, number> = {
      ...fallbackPols,
      "PM2.5": prev[2] ?? seasonalPols["PM2.5"],
      PM10: prev[3] ?? seasonalPols.PM10,
      NO2: prev[4] ?? seasonalPols.NO2,
      SO2: prev[5] ?? seasonalPols.SO2,
      CO: prev[6] ?? seasonalPols.CO,
      O3: prev[7] ?? seasonalPols.O3,
    };
    const pols = prev[2] === null || prev[3] === null ? enforcePm10Floor(rawPols) : rawPols;
    const recent = priorRecords;
    const isOfficialObservation = targetDate <= "2026-10-25";
    const futureObserved = isOfficialObservation
      ? rows
          .slice(foundIdx, Math.min(rows.length, foundIdx + 14))
          .filter((r) => r[0] <= "2026-10-25")
          .map((r) => ({ date: r[0], aqi: r[1] }))
      : [];

    return NextResponse.json({
      source: "historical-archive",
      city,
      targetDate,
      observedDate: prev[0],
      actualAqi: isOfficialObservation ? target[1] : null,
      pollutants: pols,
      lags: {
        lag1: exactPriorDays[0]?.[1] ?? prev[1],
        lag2: exactPriorDays[1]?.[1] ?? prev[1],
        lag3: exactPriorDays[2]?.[1] ?? prev[1],
        lag7: exactPriorDays[6]?.[1] ?? prev[1],
      },
      recentHistory: recent,
      futureObserved,
    });
  }

  // Case 2: If targetDate is in 2022-08-12+ (not in archive), fetch Open-Meteo window
  if (coords && targetDate >= "2022-08-12") {
    try {
      const startDate = addDays(targetDate, -8);
      const [lat, lon] = coords;
      const dayList = await fetchOpenMeteoDaily(
        lat,
        lon,
        { startDate, endDate: targetDate, revalidateSeconds: 3600 },
        basePols
      );
      const res = buildOpenMeteoHistoricalResponse(dayList, city, targetDate, basePols);
      if (res) return res;
    } catch {
      // Fall through to seasonal climatology fallback
    }
  }

  // Case 3: Gap dates (e.g. 2020-07..2022-08) -> city's seasonal month climatology + day-of-week modulation
  const dt = new Date(`${targetDate}T00:00:00Z`);
  const month = String(Number.isNaN(dt.getTime()) ? 1 : dt.getUTCMonth() + 1);
  const dow = Number.isNaN(dt.getTime()) ? 0 : (dt.getUTCDay() + 6) % 7;
  const dowFactor = dow === 6 ? 0.94 : dow === 5 ? 0.97 : 1.02;
  const clim = bundle.monthly_climatology?.[city]?.[month] ?? base;
  const rawClimPols: Record<string, number> = {};
  for (const p of POLLUTANT_COLS) {
    rawClimPols[p] = Math.round((clim[p] ?? base[p]) * dowFactor * 100) / 100;
  }
  const climPols = enforcePm10Floor(rawClimPols);
  const climAqi = Math.round((clim.AQI ?? base.AQI) * dowFactor);
  const prevDate = addDays(targetDate, -1);

  return NextResponse.json({
    source: "seasonal-climatology",
    city,
    targetDate,
    observedDate: prevDate,
    actualAqi: null,
    pollutants: climPols,
    lags: { lag1: climAqi, lag2: climAqi, lag3: climAqi, lag7: climAqi },
    recentHistory: [{ date: prevDate, aqi: climAqi }],
  });
}
