import { NextResponse } from "next/server";
import modelBundleJson from "@/data/model_bundle.json";
import { POLLUTANT_COLS, type ModelBundle } from "@/lib/mlEngine";
import {
  calibrateWithWaqi,
  enforcePm10Floor,
  fetchOpenMeteoDaily,
  fetchWaqiLive,
  getIstNow,
} from "@/lib/liveStations";

const bundle = modelBundleJson as unknown as ModelBundle;

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);
  const rawCity = searchParams.get("city") ?? "Delhi";
  const requestedStationId = searchParams.get("stationId")?.trim() || "city-average";
  const refresh = searchParams.get("refresh") === "1" || searchParams.get("refresh") === "true";
  const city = bundle.city_baselines[rawCity] ? rawCity : bundle.cities[0];
  const base = bundle.city_baselines[city];
  const coords = bundle.city_coords?.[city];
  const { todayStr, hourStr, nowMs } = getIstNow();
  const responseInit = refresh ? { headers: { "Cache-Control": "no-store" } } : undefined;

  const basePols: Record<string, number> = {};
  const medianCityPols: Record<string, number> = {};
  for (const p of POLLUTANT_COLS) {
    basePols[p] = base.latest_pollutants?.[p] ?? base[p];
    medianCityPols[p] = base[p];
  }

  const archiveLags = base.latest_lags ?? {
    lag1: Math.round(base.AQI),
    lag2: Math.round(base.AQI),
    lag3: Math.round(base.AQI),
    lag7: Math.round(base.AQI),
  };

  if (!coords) {
    const fallbackAqi = Math.round(base.latest_aqi ?? base.AQI);
    return NextResponse.json(
      {
        source: "archive-latest",
        city,
        stationId: "city-average",
        stationName: "Latest Archive",
        stationCount: 0,
        stations: [],
        cityObservedAqi: fallbackAqi,
        cityObservedUsEpa: null,
        selectedStationName: null,
        selectedStationCpcbAqi: null,
        selectedStationUsEpaAqi: null,
        usEpaAqi: null,
        todayStr,
        observedDate: base.latest_date ?? "2026-12-13",
        targetDate: todayStr,
        pollutants: enforcePm10Floor(basePols),
        lags: archiveLags,
        recentHistory: [],
        forecastDays: [],
      },
      responseInit
    );
  }

  try {
    const [lat, lon] = coords;

    const [waqiRes, omRes] = await Promise.allSettled([
      fetchWaqiLive(city, lat, lon, todayStr, nowMs, medianCityPols, {
        stationId: requestedStationId,
        refresh,
      }),
      fetchOpenMeteoDaily(
        lat,
        lon,
        { pastDays: 9, forecastDays: 6, todayStr, hourStr, revalidateSeconds: 1800, refresh },
        basePols
      ),
    ]);

    const waqi = waqiRes.status === "fulfilled" ? waqiRes.value : null;
    const allOmDays = omRes.status === "fulfilled" ? omRes.value : [];

    if (waqi) {
      const cal = calibrateWithWaqi(allOmDays, waqi, basePols);
      const isSpecificStation = waqi.stationId !== "city-average";
      const latestAnchorAqi = isSpecificStation ? cal.latestCpcbAqi : waqi.cityObservedAqi;
      const priorOm = cal.calibratedDays.filter((d) => d.day < waqi.observedDate).slice(-6);
      const recentHistory = [
        ...priorOm.map((d) => ({ date: d.day, aqi: d.aqi })),
        { date: waqi.observedDate, aqi: latestAnchorAqi },
      ];
      const futureDays = cal.calibratedDays
        .filter((d) => d.day > waqi.observedDate)
        .map((d) => ({ date: d.day, pollutants: d.pols, cpcbAqi: d.aqi }));

      return NextResponse.json(
        {
          source: "waqi-live",
          city,
          stationId: waqi.stationId,
          stationName: waqi.stationName,
          stationCount: waqi.stationCount,
          stations: waqi.stations,
          cityObservedAqi: waqi.cityObservedAqi,
          cityObservedUsEpa: waqi.cityObservedUsEpa,
          selectedStationName: isSpecificStation ? (waqi.selectedStationName ?? waqi.stationName) : null,
          selectedStationCpcbAqi: isSpecificStation ? cal.latestCpcbAqi : null,
          selectedStationUsEpaAqi: isSpecificStation
            ? (waqi.selectedStationUsEpaAqi ?? waqi.usEpaAqi)
            : null,
          observedTimestamp: waqi.observedTimestamp,
          usEpaAqi: waqi.usEpaAqi,
          todayStr,
          observedDate: waqi.observedDate,
          targetDate: todayStr,
          pollutants: cal.mergedLatestPols,
          lags: {
            lag1: recentHistory[recentHistory.length - 1]?.aqi ?? latestAnchorAqi,
            lag2: recentHistory[recentHistory.length - 2]?.aqi ?? latestAnchorAqi,
            lag3: recentHistory[recentHistory.length - 3]?.aqi ?? latestAnchorAqi,
            lag7: recentHistory[0]?.aqi ?? latestAnchorAqi,
          },
          recentHistory,
          forecastDays: futureDays,
        },
        responseInit
      );
    }

    // Fallback to Open-Meteo if all ground monitors are unavailable
    const observedDays = allOmDays
      .filter((d) => d.day <= todayStr)
      .map((d) => ({ ...d, pols: enforcePm10Floor(d.pols) }));
    const futureDays = allOmDays
      .filter((d) => d.day > todayStr)
      .map((d) => ({ ...d, pols: enforcePm10Floor(d.pols) }));
    if (observedDays.length < 7) throw new Error("Insufficient live observed days");

    const last = observedDays[observedDays.length - 1];
    return NextResponse.json(
      {
        source: "open-meteo-live",
        city,
        stationId: "city-average",
        stationName: "Open-Meteo Regional Grid",
        stationCount: 0,
        stations: [],
        cityObservedAqi: last.aqi,
        cityObservedUsEpa: null,
        selectedStationName: null,
        selectedStationCpcbAqi: null,
        selectedStationUsEpaAqi: null,
        observedTimestamp: `${last.day} 12:00:00`,
        usEpaAqi: null,
        todayStr,
        observedDate: last.day,
        targetDate: todayStr,
        pollutants: last.pols,
        lags: {
          lag1: observedDays[observedDays.length - 1].aqi,
          lag2: observedDays[observedDays.length - 2].aqi,
          lag3: observedDays[observedDays.length - 3].aqi,
          lag7: observedDays[observedDays.length - 7].aqi,
        },
        recentHistory: observedDays.slice(-7).map((d) => ({ date: d.day, aqi: d.aqi })),
        forecastDays: futureDays.map((d) => ({ date: d.day, pollutants: d.pols, cpcbAqi: d.aqi })),
      },
      responseInit
    );
  } catch {
    const fallbackDate = base.latest_date ?? "2026-12-13";
    const fallbackAqi = Math.round(base.latest_aqi ?? base.AQI);
    return NextResponse.json(
      {
        source: "archive-latest",
        city,
        stationId: "city-average",
        stationName: "Latest Archive",
        stationCount: 0,
        stations: [],
        cityObservedAqi: fallbackAqi,
        cityObservedUsEpa: null,
        selectedStationName: null,
        selectedStationCpcbAqi: null,
        selectedStationUsEpaAqi: null,
        usEpaAqi: null,
        todayStr,
        observedDate: fallbackDate,
        targetDate: todayStr,
        pollutants: enforcePm10Floor(basePols),
        lags: archiveLags,
        recentHistory: [],
        forecastDays: [],
      },
      responseInit
    );
  }
}
