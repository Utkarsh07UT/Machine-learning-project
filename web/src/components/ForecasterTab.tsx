"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, AlertTriangle, MapPin, Radio, RefreshCw, Sparkles, Wind } from "lucide-react";
import {
  BUCKET_META,
  POLLUTANT_COLS,
  aqiToBucket,
  forecastToTargetDate,
  type ModelBundle,
} from "@/lib/mlEngine";
import { AqiGauge } from "@/components/AqiGauge";

interface MonthlyPoint {
  month: string;
  aqi: number;
}

interface StationReading {
  id: string;
  name: string;
  usEpaAqi: number;
  cpcbAqi: number;
  timestamp: string;
}

interface ForecasterTabProps {
  bundle: ModelBundle;
  monthlySeries: Record<string, MonthlyPoint[]>;
  dateMax: string;
}

const CORE_POLLUTANT_SPECS: Array<{
  key: string;
  label: string;
  unit: string;
  max: number;
}> = [
  { key: "PM2.5", label: "PM2.5", unit: "µg/m³", max: 450 },
  { key: "PM10", label: "PM10", unit: "µg/m³", max: 550 },
  { key: "NO2", label: "NO₂", unit: "µg/m³", max: 200 },
  { key: "SO2", label: "SO₂", unit: "µg/m³", max: 150 },
  { key: "CO", label: "CO", unit: "mg/m³", max: 50 },
  { key: "O3", label: "O₃", unit: "µg/m³", max: 180 },
];

interface PresetScenario {
  id: string;
  label: string;
  city: string;
  date: string;
  lag1: number;
  lag2: number;
  lag3: number;
  lag7: number;
  overrides: Record<string, number>;
}

const SCENARIO_PRESETS: PresetScenario[] = [
  {
    id: "delhi-winter",
    label: "Delhi Nov Stubble Spike",
    city: "Delhi",
    date: "2026-11-04",
    lag1: 425,
    lag2: 392,
    lag3: 360,
    lag7: 295,
    overrides: { "PM2.5": 295, PM10: 410, NO2: 78, SO2: 22, CO: 2.8, O3: 48 },
  },
  {
    id: "mumbai-monsoon",
    label: "Mumbai Monsoon Washout",
    city: "Mumbai",
    date: "2026-07-18",
    lag1: 54,
    lag2: 58,
    lag3: 62,
    lag7: 71,
    overrides: { "PM2.5": 19, PM10: 44, NO2: 20, SO2: 9, CO: 0.6, O3: 28 },
  },
  {
    id: "bengaluru-pleasant",
    label: "Bengaluru Pleasant",
    city: "Bengaluru",
    date: "2026-02-12",
    lag1: 76,
    lag2: 79,
    lag3: 82,
    lag7: 85,
    overrides: { "PM2.5": 28, PM10: 66, NO2: 27, SO2: 7, CO: 0.9, O3: 42 },
  },
  {
    id: "ahmedabad-peak",
    label: "Ahmedabad Industrial Peak",
    city: "Ahmedabad",
    date: "2026-12-10",
    lag1: 485,
    lag2: 465,
    lag3: 440,
    lag7: 390,
    overrides: { "PM2.5": 165, PM10: 290, NO2: 88, SO2: 68, CO: 28, O3: 52 },
  },
];

const MONTH_SHORT_NAMES = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

function nextDayStr(dateStr: string): string {
  const dt = new Date(`${dateStr}T00:00:00Z`);
  if (Number.isNaN(dt.getTime())) {
    const tomorrow = new Date();
    tomorrow.setUTCDate(tomorrow.getUTCDate() + 1);
    return tomorrow.toISOString().slice(0, 10);
  }
  dt.setUTCDate(dt.getUTCDate() + 1);
  return dt.toISOString().slice(0, 10);
}

interface LiveAnchorSnapshot {
  city: string;
  source: string;
  todayStr?: string;
  observedDate: string;
  stationId: string;
  stationName?: string;
  stationCount: number;
  stations: StationReading[];
  cityObservedAqi: number | null;
  selectedStationName: string | null;
  selectedStationCpcbAqi: number | null;
  observedTimestamp?: string;
  pollutants: Record<string, number>;
  lags: { lag1: number; lag2: number; lag3: number; lag7: number };
  recentHistory: Array<{ date: string; aqi: number }>;
  forecastDays: Array<{ date: string; pollutants: Record<string, number> }>;
}

export function ForecasterTab({ bundle, monthlySeries, dateMax }: ForecasterTabProps) {
  const defaultCity = bundle.cities.includes("Delhi") ? "Delhi" : bundle.cities[0];
  const initBase = bundle.city_baselines[defaultCity];
  const initLatestPols = initBase.latest_pollutants ?? initBase;
  const initLags = initBase.latest_lags ?? {
    lag1: Math.round(initBase.AQI),
    lag2: Math.round(initBase.AQI),
    lag3: Math.round(initBase.AQI),
    lag7: Math.round(initBase.AQI),
  };

  const [city, setCity] = useState<string>(defaultCity);
  const [targetDate, setTargetDate] = useState<string>("");
  const [stationId, setStationId] = useState<string>("city-average");
  const [liveStations, setLiveStations] = useState<StationReading[]>([]);
  const [stationCount, setStationCount] = useState<number>(0);
  const [cityObservedAqi, setCityObservedAqi] = useState<number | null>(null);
  const [selectedStationName, setSelectedStationName] = useState<string | null>(null);
  const [selectedStationCpcbAqi, setSelectedStationCpcbAqi] = useState<number | null>(null);

  const [pollutants, setPollutants] = useState<Record<string, number>>(() => {
    const map: Record<string, number> = {};
    for (const p of POLLUTANT_COLS) map[p] = initLatestPols[p] ?? initBase[p];
    return map;
  });
  const [lag1, setLag1] = useState<number>(initLags.lag1);
  const [lag2, setLag2] = useState<number>(initLags.lag2);
  const [lag3, setLag3] = useState<number>(initLags.lag3);
  const [lag7, setLag7] = useState<number>(initLags.lag7);
  const [apiLatency, setApiLatency] = useState<number | null>(null);
  const [liveStatus, setLiveStatus] = useState<{
    source: string;
    observedDate: string;
    stationName?: string;
    observedTimestamp?: string;
  }>({
    source: "syncing",
    observedDate: "",
  });
  const [recentHistory, setRecentHistory] = useState<Array<{ date: string; aqi: number }>>([]);
  const [liveForecastDays, setLiveForecastDays] = useState<
    Array<{ date: string; pollutants: Record<string, number> }>
  >([]);
  const [liveAnchor, setLiveAnchor] = useState<LiveAnchorSnapshot | null>(null);
  const [liveToday, setLiveToday] = useState<string | null>(null);
  const [actualHistoricalAqi, setActualHistoricalAqi] = useState<number | null>(null);
  const [futureObserved, setFutureObserved] = useState<Array<{ date: string; aqi: number }>>([]);
  const [initialSyncing, setInitialSyncing] = useState<boolean>(true);
  const [syncingLive, setSyncingLive] = useState<boolean>(true);
  const fetchSeqRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);

  const applyArchiveFallback = (targetCity: string) => {
    const b = bundle.city_baselines[targetCity];
    if (!b) return;
    const pols = b.latest_pollutants ?? b;
    const nextMap: Record<string, number> = {};
    for (const p of POLLUTANT_COLS) {
      nextMap[p] = Math.round((pols[p] ?? b[p]) * 100) / 100;
    }
    const lags = b.latest_lags ?? {
      lag1: Math.round(b.AQI),
      lag2: Math.round(b.AQI),
      lag3: Math.round(b.AQI),
      lag7: Math.round(b.AQI),
    };
    const obsDate = b.latest_date ?? dateMax;
    setPollutants(nextMap);
    setLag1(lags.lag1);
    setLag2(lags.lag2);
    setLag3(lags.lag3);
    setLag7(lags.lag7);
    setTargetDate((prev) => prev || liveToday || nextDayStr(obsDate));
    setLiveStations([]);
    setStationCount(0);
    setStationId("city-average");
    setCityObservedAqi(null);
    setSelectedStationName(null);
    setSelectedStationCpcbAqi(null);
    setLiveStatus({ source: "archive-latest", observedDate: obsDate });
  };

  const syncLiveCity = async (
    targetCity: string,
    targetStationId = "city-average",
    refresh = false,
    preserveTargetDate = false
  ) => {
    abortControllerRef.current?.abort();
    const seq = ++fetchSeqRef.current;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setSyncingLive(true);
    setActualHistoricalAqi(null);
    setFutureObserved([]);
    try {
      const qs = new URLSearchParams({
        city: targetCity,
        stationId: targetStationId,
      });
      if (refresh) qs.set("refresh", "1");

      const res = await fetch(`/api/live?${qs.toString()}`, {
        signal: controller.signal,
      });
      if (fetchSeqRef.current !== seq) return;
      if (res.ok) {
        const data = await res.json();
        if (fetchSeqRef.current !== seq) return;
        const b = bundle.city_baselines[targetCity];
        const nextMap: Record<string, number> = {};
        for (const p of POLLUTANT_COLS) {
          const val = data.pollutants?.[p] ?? b[p];
          nextMap[p] = Number.isFinite(val) ? Math.round(val * 100) / 100 : b[p];
        }
        const fallbackLags = b.latest_lags ?? {
          lag1: Math.round(b.AQI),
          lag2: Math.round(b.AQI),
          lag3: Math.round(b.AQI),
          lag7: Math.round(b.AQI),
        };
        const nextLags = data.lags
          ? {
              lag1: Number.isFinite(data.lags.lag1) ? Math.round(data.lags.lag1) : fallbackLags.lag1,
              lag2: Number.isFinite(data.lags.lag2) ? Math.round(data.lags.lag2) : fallbackLags.lag2,
              lag3: Number.isFinite(data.lags.lag3) ? Math.round(data.lags.lag3) : fallbackLags.lag3,
              lag7: Number.isFinite(data.lags.lag7) ? Math.round(data.lags.lag7) : fallbackLags.lag7,
            }
          : fallbackLags;
        const obsDate = data.observedDate ?? b.latest_date ?? dateMax;
        const rHist = Array.isArray(data.recentHistory) ? data.recentHistory : [];
        const fDays = Array.isArray(data.forecastDays) ? data.forecastDays : [];
        const nextStations: StationReading[] = Array.isArray(data.stations) ? data.stations : [];
        const nextStationId =
          typeof data.stationId === "string" && data.stationId ? data.stationId : "city-average";
        const nextStationCount =
          typeof data.stationCount === "number" && Number.isFinite(data.stationCount)
            ? data.stationCount
            : nextStations.length;
        const nextCityObsAqi =
          typeof data.cityObservedAqi === "number" && Number.isFinite(data.cityObservedAqi)
            ? data.cityObservedAqi
            : null;
        const nextSelName =
          typeof data.selectedStationName === "string" ? data.selectedStationName : null;
        const nextSelCpcb =
          typeof data.selectedStationCpcbAqi === "number" &&
          Number.isFinite(data.selectedStationCpcbAqi)
            ? data.selectedStationCpcbAqi
            : null;

        const src = data.source ?? "open-meteo-live";
        const resolvedToday = data.todayStr ?? data.targetDate ?? obsDate;

        setLiveToday(resolvedToday);
        setStationId(nextStationId);
        setLiveStations(nextStations);
        setStationCount(nextStationCount);
        setCityObservedAqi(nextCityObsAqi);
        setSelectedStationName(nextSelName);
        setSelectedStationCpcbAqi(nextSelCpcb);
        setPollutants(nextMap);
        setLag1(nextLags.lag1);
        setLag2(nextLags.lag2);
        setLag3(nextLags.lag3);
        setLag7(nextLags.lag7);
        if (data.targetDate && !preserveTargetDate) setTargetDate(data.targetDate);
        setRecentHistory(rHist);
        setLiveForecastDays(fDays);
        setLiveAnchor({
          city: targetCity,
          source: src,
          todayStr: resolvedToday,
          observedDate: obsDate,
          stationId: nextStationId,
          stationName: data.stationName,
          stationCount: nextStationCount,
          stations: nextStations,
          cityObservedAqi: nextCityObsAqi,
          selectedStationName: nextSelName,
          selectedStationCpcbAqi: nextSelCpcb,
          observedTimestamp: data.observedTimestamp,
          pollutants: nextMap,
          lags: nextLags,
          recentHistory: rHist,
          forecastDays: fDays,
        });
        setLiveStatus({
          source: src,
          observedDate: obsDate,
          stationName: data.stationName,
          observedTimestamp: data.observedTimestamp,
        });
      } else {
        applyArchiveFallback(targetCity);
      }
    } catch (err) {
      if ((err as { name?: string })?.name === "AbortError") return;
      if (fetchSeqRef.current === seq) {
        applyArchiveFallback(targetCity);
      }
    } finally {
      if (fetchSeqRef.current === seq) {
        setSyncingLive(false);
        setInitialSyncing(false);
      }
    }
  };

  useEffect(() => {
    syncLiveCity(defaultCity, "city-average", false);
    return () => {
      abortControllerRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleCityChange = (nextCity: string) => {
    setCity(nextCity);
    setStationId("city-average");
    setLiveStations([]);
    setStationCount(0);
    setCityObservedAqi(null);
    setSelectedStationName(null);
    setSelectedStationCpcbAqi(null);
    setActualHistoricalAqi(null);
    setFutureObserved([]);
    setLiveAnchor(null);
    const b = bundle.city_baselines[nextCity];
    if (!b) return;
    const pols = b.latest_pollutants ?? b;
    const nextMap: Record<string, number> = {};
    for (const p of POLLUTANT_COLS) nextMap[p] = Math.round((pols[p] ?? b[p]) * 100) / 100;
    setPollutants(nextMap);
    const lags = b.latest_lags ?? {
      lag1: Math.round(b.AQI),
      lag2: Math.round(b.AQI),
      lag3: Math.round(b.AQI),
      lag7: Math.round(b.AQI),
    };
    setLag1(lags.lag1);
    setLag2(lags.lag2);
    setLag3(lags.lag3);
    setLag7(lags.lag7);
    if (liveToday) setTargetDate(liveToday);
    setRecentHistory([]);
    setLiveForecastDays([]);
    setLiveStatus({ source: "syncing", observedDate: "" });
    syncLiveCity(nextCity, "city-average", false);
  };

  const handleStationChange = (nextStationId: string) => {
    setStationId(nextStationId);
    syncLiveCity(city, nextStationId, false);
  };

  const handleTargetDateChange = async (nextDate: string) => {
    setTargetDate(nextDate);
    if (!nextDate) return;
    const activeAnchor = liveAnchor && liveAnchor.city === city ? liveAnchor : null;
    const anchorToday = activeAnchor?.todayStr ?? liveToday ?? dateMax;
    const isHistoricalDate =
      activeAnchor?.todayStr || liveToday ? nextDate < anchorToday : nextDate <= dateMax;

    if (isHistoricalDate) {
      abortControllerRef.current?.abort();
      const seq = ++fetchSeqRef.current;
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setSyncingLive(true);
      setActualHistoricalAqi(null);
      setFutureObserved([]);
      setRecentHistory([]);
      try {
        const res = await fetch(
          `/api/historical?city=${encodeURIComponent(city)}&date=${encodeURIComponent(nextDate)}`,
          { signal: controller.signal }
        );
        if (fetchSeqRef.current !== seq) return;
        if (res.ok) {
          const data = await res.json();
          if (fetchSeqRef.current !== seq) return;
          if (data.targetDate && data.targetDate !== nextDate) {
            throw new Error("Historical AQI response date did not match the selection");
          }
          const b = bundle.city_baselines[city];
          const nextMap: Record<string, number> = {};
          for (const p of POLLUTANT_COLS) {
            const val = data.pollutants?.[p] ?? b[p];
            nextMap[p] = Number.isFinite(val) ? Math.round(val * 100) / 100 : b[p];
          }
          setPollutants(nextMap);
          if (data.lags) {
            setLag1(Number.isFinite(data.lags.lag1) ? Math.round(data.lags.lag1) : lag1);
            setLag2(Number.isFinite(data.lags.lag2) ? Math.round(data.lags.lag2) : lag2);
            setLag3(Number.isFinite(data.lags.lag3) ? Math.round(data.lags.lag3) : lag3);
            setLag7(Number.isFinite(data.lags.lag7) ? Math.round(data.lags.lag7) : lag7);
          }
          setRecentHistory(Array.isArray(data.recentHistory) ? data.recentHistory : []);
          setLiveForecastDays([]);
          setFutureObserved(Array.isArray(data.futureObserved) ? data.futureObserved : []);
          setActualHistoricalAqi(
            typeof data.actualAqi === "number" && Number.isFinite(data.actualAqi)
              ? data.actualAqi
              : null
          );
          setLiveStatus({
            source: data.source ?? "historical-archive",
            observedDate: data.observedDate ?? nextDate,
          });
        } else if (fetchSeqRef.current === seq) {
          throw new Error("Historical AQI request failed");
        }
      } catch {
        if (fetchSeqRef.current === seq) {
          const b = bundle.city_baselines[city];
          const basePols = b.latest_pollutants ?? b;
          const fallbackLags = b.latest_lags ?? {
            lag1: Math.round(b.AQI),
            lag2: Math.round(b.AQI),
            lag3: Math.round(b.AQI),
            lag7: Math.round(b.AQI),
          };
          setPollutants(Object.fromEntries(POLLUTANT_COLS.map((p) => [p, basePols[p] ?? b[p]])));
          setLag1(fallbackLags.lag1);
          setLag2(fallbackLags.lag2);
          setLag3(fallbackLags.lag3);
          setLag7(fallbackLags.lag7);
          setLiveStatus({ source: "historical-unavailable", observedDate: "" });
        }
      } finally {
        if (fetchSeqRef.current === seq) {
          setSyncingLive(false);
        }
      }
    } else {
      abortControllerRef.current?.abort();
      fetchSeqRef.current += 1;
      setSyncingLive(false);

      if (
        activeAnchor &&
        (liveStatus.source !== activeAnchor.source ||
          liveStatus.observedDate !== activeAnchor.observedDate ||
          actualHistoricalAqi !== null)
      ) {
        // Restore current live snapshot when moving back into future dates for the same city
        setStationId(activeAnchor.stationId);
        setLiveStations(activeAnchor.stations);
        setStationCount(activeAnchor.stationCount);
        setCityObservedAqi(activeAnchor.cityObservedAqi);
        setSelectedStationName(activeAnchor.selectedStationName);
        setSelectedStationCpcbAqi(activeAnchor.selectedStationCpcbAqi);
        setPollutants(activeAnchor.pollutants);
        setLag1(activeAnchor.lags.lag1);
        setLag2(activeAnchor.lags.lag2);
        setLag3(activeAnchor.lags.lag3);
        setLag7(activeAnchor.lags.lag7);
        setRecentHistory(activeAnchor.recentHistory);
        setLiveForecastDays(activeAnchor.forecastDays);
        setFutureObserved([]);
        setActualHistoricalAqi(null);
        setLiveStatus({
          source: activeAnchor.source,
          observedDate: activeAnchor.observedDate,
          stationName: activeAnchor.stationName,
          observedTimestamp: activeAnchor.observedTimestamp,
        });
      } else {
        setFutureObserved([]);
        setActualHistoricalAqi(null);
        if (nextDate > anchorToday) {
          // If live mode never produced a snapshot, refresh it before showing a
          // future forecast so values from the last historical date cannot stick.
          void syncLiveCity(city, stationId, false, true);
        }
      }
    }
  };

  const applyPreset = (preset: PresetScenario) => {
    abortControllerRef.current?.abort();
    fetchSeqRef.current += 1;
    setSyncingLive(false);
    setInitialSyncing(false);

    const targetCity = bundle.city_baselines[preset.city] ? preset.city : city;
    if (targetCity !== liveAnchor?.city) {
      setLiveAnchor(null);
    }
    const b = bundle.city_baselines[targetCity];
    const nextMap: Record<string, number> = {};
    for (const p of POLLUTANT_COLS) nextMap[p] = b[p];
    for (const [k, v] of Object.entries(preset.overrides)) nextMap[k] = v;
    setCity(targetCity);
    setStationId("city-average");
    setLiveStations([]);
    setStationCount(0);
    setCityObservedAqi(null);
    setSelectedStationName(null);
    setSelectedStationCpcbAqi(null);
    setTargetDate(preset.date);
    setPollutants(nextMap);
    setLag1(preset.lag1);
    setLag2(preset.lag2);
    setLag3(preset.lag3);
    setLag7(preset.lag7);
    setRecentHistory([]);
    setLiveForecastDays([]);
    setFutureObserved([]);
    setActualHistoricalAqi(null);
    const prevDt = new Date(`${preset.date}T00:00:00Z`);
    prevDt.setUTCDate(prevDt.getUTCDate() - 1);
    setLiveStatus({ source: "preset-scenario", observedDate: prevDt.toISOString().slice(0, 10) });
  };

  const effectiveTargetDate = targetDate || liveToday || nextDayStr(initBase.latest_date ?? dateMax);
  const effectiveObservedDate =
    liveStatus.observedDate || initBase.latest_date || dateMax;

  const forecast = useMemo(
    () =>
      forecastToTargetDate(bundle, {
        city,
        targetDate: effectiveTargetDate,
        observedDate: effectiveObservedDate,
        pollutants,
        lag1,
        lag2,
        lag3,
        lag7,
        liveForecastDays,
      }),
    [bundle, city, effectiveTargetDate, effectiveObservedDate, pollutants, lag1, lag2, lag3, lag7, liveForecastDays]
  );

  // Sync with live /api/predict serverless route for end-to-end latency telemetry
  useEffect(() => {
    if (initialSyncing || !/^\d{4}-\d{2}-\d{2}$/.test(targetDate)) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            city,
            targetDate,
            observedDate: liveStatus.observedDate,
            pollutants,
            lag1,
            lag2,
            lag3,
            lag7,
            liveForecastDays,
          }),
          signal: controller.signal,
        });
        if (res.ok) {
          const data = await res.json();
          if (typeof data.inferenceLatencyMs === "number") {
            setApiLatency(data.inferenceLatencyMs);
          }
        }
      } catch {
        // Ignore aborted requests
      }
    }, 180);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [initialSyncing, city, targetDate, liveStatus.observedDate, pollutants, lag1, lag2, lag3, lag7, liveForecastDays]);

  const isLiveMode =
    liveStatus.source === "waqi-live" || liveStatus.source === "open-meteo-live";
  const hasIndividualStation =
    isLiveMode && stationId !== "city-average" && selectedStationCpcbAqi !== null;

  const bucketMeta = BUCKET_META[forecast.regressionCategory] ?? BUCKET_META.Moderate;
  const deltaVsLag1 = forecast.predictedAqi - lag1;
  const cityHistory = useMemo(
    () => (monthlySeries[city] ?? []).filter((pt) => Number.isFinite(pt.aqi)),
    [monthlySeries, city]
  );

  const cityBaseline = bundle.city_baselines[city] ?? initBase;
  const histMean = Number.isFinite(cityBaseline.expanding_mean_aqi)
    ? cityBaseline.expanding_mean_aqi
    : Number.isFinite(cityBaseline.AQI)
    ? cityBaseline.AQI
    : 0;
  const histMeanRounded = Math.round(histMean);
  const histMeanCat = aqiToBucket(histMeanRounded);
  const histMeanMeta = BUCKET_META[histMeanCat] ?? BUCKET_META.Moderate;

  const parsedTargetDt = new Date(`${effectiveTargetDate}T00:00:00Z`);
  const targetMonth = Number.isNaN(parsedTargetDt.getTime())
    ? 1
    : parsedTargetDt.getUTCMonth() + 1;
  const monthName = MONTH_SHORT_NAMES[targetMonth - 1] ?? "Jan";

  const rawSeasonalMedian =
    bundle.monthly_climatology?.[city]?.[String(targetMonth)]?.AQI ??
    (Number.isFinite(cityBaseline.AQI) ? cityBaseline.AQI : histMean);
  const seasonalMedian = Number.isFinite(rawSeasonalMedian) ? rawSeasonalMedian : histMean;
  const seasonalMedianRounded = Math.round(seasonalMedian);
  const seasonalCat = aqiToBucket(seasonalMedianRounded);
  const seasonalMeta = BUCKET_META[seasonalCat] ?? BUCKET_META.Moderate;

  const deltaVsHistMean = forecast.predictedAqi - histMean;

  const next7Trajectory = forecast.trajectory.slice(0, 7);
  let peakPoint = next7Trajectory[0] ?? null;
  for (const pt of next7Trajectory) {
    if (
      Number.isFinite(pt.predictedAqi) &&
      (peakPoint === null ||
        !Number.isFinite(peakPoint.predictedAqi) ||
        pt.predictedAqi > peakPoint.predictedAqi)
    ) {
      peakPoint = pt;
    }
  }
  const peak7Aqi =
    peakPoint && Number.isFinite(peakPoint.predictedAqi) ? peakPoint.predictedAqi : null;
  const peak7Date = peakPoint?.date ? peakPoint.date.slice(5) : "";
  const peak7Cat = peak7Aqi !== null ? aqiToBucket(peak7Aqi) : "Moderate";
  const peak7Meta = BUCKET_META[peak7Cat] ?? BUCKET_META.Moderate;

  const horizonChartData = useMemo(() => {
    if (initialSyncing || !targetDate || !liveStatus.observedDate) return [];
    const obsPoints = recentHistory
      .filter((h) => typeof h.date === "string" && h.date.length >= 10 && Number.isFinite(h.aqi))
      .map((h) => ({
        date: h.date.slice(5),
        observed: h.aqi,
        forecast: null as number | null,
      }));
    const activeObservedAnchor = isLiveMode
      ? hasIndividualStation && selectedStationCpcbAqi !== null
        ? selectedStationCpcbAqi
        : cityObservedAqi
      : null;

    if (obsPoints.length === 0) {
      const fallbackObs =
        activeObservedAnchor !== null && Number.isFinite(activeObservedAnchor)
          ? activeObservedAnchor
          : Number.isFinite(lag1)
          ? lag1
          : 0;
      obsPoints.push({
        date: liveStatus.observedDate.slice(5),
        observed: fallbackObs,
        forecast: fallbackObs,
      });
    } else {
      const lastIdx = obsPoints.length - 1;
      const syncedFinalObs =
        activeObservedAnchor !== null &&
        Number.isFinite(activeObservedAnchor) &&
        obsPoints[lastIdx].date === liveStatus.observedDate.slice(5)
          ? activeObservedAnchor
          : obsPoints[lastIdx].observed;
      obsPoints[lastIdx] = {
        ...obsPoints[lastIdx],
        observed: syncedFinalObs,
        forecast: syncedFinalObs,
      };
    }
    const futureObsMap = new Map<string, number>();
    for (const f of futureObserved) {
      if (Number.isFinite(f.aqi)) futureObsMap.set(f.date, f.aqi);
    }
    if (actualHistoricalAqi !== null && Number.isFinite(actualHistoricalAqi) && !futureObsMap.has(targetDate)) {
      futureObsMap.set(targetDate, actualHistoricalAqi);
    }
    const futurePoints = forecast.trajectory.slice(0, 14).map((pt) => ({
      date: pt.date.slice(5),
      observed: futureObsMap.get(pt.date) ?? null,
      forecast: Number.isFinite(pt.predictedAqi) ? pt.predictedAqi : 0,
    }));
    return [...obsPoints, ...futurePoints];
  }, [
    initialSyncing,
    recentHistory,
    futureObserved,
    actualHistoricalAqi,
    targetDate,
    liveStatus.observedDate,
    isLiveMode,
    hasIndividualStation,
    selectedStationCpcbAqi,
    cityObservedAqi,
    lag1,
    forecast.trajectory,
  ]);

  const stationSelectDisabled =
    initialSyncing || syncingLive || !isLiveMode || liveStations.length === 0;

  const cityObservedDisplay =
    cityObservedAqi !== null ? cityObservedAqi : forecast.currentCpcbAqi;
  const cityObservedCategory = aqiToBucket(cityObservedDisplay);

  const pm25SubIdx = Number.isFinite(forecast.subIndices["PM2.5"])
    ? forecast.subIndices["PM2.5"]
    : 0;
  const pm25Bucket = aqiToBucket(pm25SubIdx);
  const pm25Conc = Number.isFinite(pollutants["PM2.5"]) ? Math.max(0, pollutants["PM2.5"]) : 0;

  const pm10SubIdx = Number.isFinite(forecast.subIndices["PM10"])
    ? forecast.subIndices["PM10"]
    : 0;
  const pm10Bucket = aqiToBucket(pm10SubIdx);
  const pm10Conc = Number.isFinite(pollutants["PM10"]) ? Math.max(0, pollutants["PM10"]) : 0;
  const isRefreshingForecast = initialSyncing || syncingLive;

  const liveTileCount =
    3 + (hasIndividualStation ? 1 : 0) + (actualHistoricalAqi !== null ? 1 : 0);

  return (
    <div className="space-y-6">
      {/* Live Telemetry & Scenario Presets Strip */}
      <div className="glass-panel flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-300">
            <Radio className={`h-3.5 w-3.5 ${syncingLive ? "animate-pulse" : ""}`} />
            {initialSyncing || liveStatus.source === "syncing"
              ? `Syncing Live WAQI/CPCB (${city})…`
              : liveStatus.source === "waqi-live"
              ? `LIVE Station (WAQI/CPCB)${liveStatus.stationName ? ` • ${liveStatus.stationName}` : ""} • Obs: ${liveStatus.observedDate}`
              : liveStatus.source === "open-meteo-live"
              ? `LIVE Open-Meteo • Obs: ${liveStatus.observedDate}`
              : liveStatus.source === "historical-archive" ||
                liveStatus.source === "open-meteo-historical" ||
                liveStatus.source === "waqi-calibrated-historical"
              ? `Historical Backtest • T−1: ${liveStatus.observedDate}`
              : liveStatus.source === "historical-unavailable"
              ? `Historical AQI unavailable for ${targetDate}`
              : liveStatus.source === "seasonal-climatology"
              ? `Seasonal Climatology • T−1: ${liveStatus.observedDate}`
              : liveStatus.source === "preset-scenario"
              ? `Scenario Preset • T−1: ${liveStatus.observedDate}`
              : `Latest Archive • T−1: ${liveStatus.observedDate}`}
          </div>
          <button
            type="button"
            onClick={() => syncLiveCity(city, stationId, true)}
            disabled={syncingLive}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-xs font-semibold text-sky-200 transition hover:bg-sky-500/25 disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 ${syncingLive ? "animate-spin" : ""}`} />
            Sync Live {city}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Sparkles className="h-3.5 w-3.5 text-sky-300" /> Presets:
          </span>
          {SCENARIO_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset)}
              className="rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-400/60 hover:bg-sky-500/15 hover:text-white"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Controls & Read-Only Telemetry Panel */}
        <div className="glass-panel space-y-6 rounded-2xl p-6 lg:col-span-7">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label
                htmlFor="city-select"
                className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400"
              >
                <MapPin className="h-3.5 w-3.5 text-sky-400" />
                Indian City (26 Hubs)
              </label>
              <select
                id="city-select"
                value={city}
                onChange={(e) => handleCityChange(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-900/90 px-3.5 py-2.5 text-sm text-white outline-none transition focus:border-sky-400"
              >
                {bundle.cities.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="station-select"
                className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400"
              >
                <Radio className="h-3.5 w-3.5 text-emerald-400" />
                Live Monitoring Station
              </label>
              <select
                id="station-select"
                value={stationId}
                disabled={stationSelectDisabled}
                onChange={(e) => handleStationChange(e.target.value)}
                title={
                  !isLiveMode && !initialSyncing
                    ? "Station selection is available in Live mode"
                    : "Select city average or an active ground monitoring station"
                }
                className="w-full rounded-xl border border-slate-700 bg-slate-900/90 px-3.5 py-2.5 text-sm text-white outline-none transition focus:border-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <option value="city-average">
                  {stationCount > 0
                    ? `City Average (${stationCount} Active Stations)`
                    : "City Average"}
                </option>
                {liveStations.map((st) => (
                  <option key={st.id} value={st.id}>
                    {st.name} (CPCB {st.cpcbAqi})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="target-date-input"
                className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-400"
              >
                Target Date ({initialSyncing ? "Syncing…" : forecast.season})
              </label>
              <input
                id="target-date-input"
                type="date"
                value={targetDate}
                disabled={initialSyncing}
                onChange={(e) => handleTargetDateChange(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-900/90 px-3.5 py-2.5 text-sm text-white outline-none transition focus:border-sky-400 disabled:cursor-wait disabled:opacity-60"
              />
            </div>
          </div>

          {/* Core Pollutants — Read-Only Visual Progress Meter Cards */}
          <div>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Wind className="h-4 w-4 text-sky-400" />
                {initialSyncing
                  ? "Syncing Live Pollutant Concentrations…"
                  : isLiveMode
                  ? `Live Observed Pollutants (${liveStatus.observedDate})`
                  : `Observed Pollutants (T−1: ${effectiveObservedDate})`}
              </h3>
              <span className="rounded-md border border-slate-700/80 bg-slate-900/80 px-2 py-0.5 text-[11px] font-medium text-slate-400">
                Read-Only Telemetry
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {CORE_POLLUTANT_SPECS.map((spec) => {
                const rawVal = pollutants[spec.key] ?? 0;
                const val = Number.isFinite(rawVal) ? Math.max(0, rawVal) : 0;
                const subIdx = forecast.subIndices[spec.key] ?? 0;
                const subMeta = BUCKET_META[aqiToBucket(subIdx)] ?? BUCKET_META.Good;
                const fillPct = Math.min(100, Math.max(2, (val / spec.max) * 100));
                const formatted = spec.key === "CO" && val < 10 ? val.toFixed(2) : val.toFixed(1);

                return (
                  <div
                    key={spec.key}
                    className="rounded-xl border border-slate-800/90 bg-slate-900/55 p-3"
                  >
                    <div className="mb-2 flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-slate-200">{spec.label}</span>
                        <span
                          className="font-mono-num rounded px-1.5 py-0.5 text-[10px] font-medium"
                          style={{
                            backgroundColor: subMeta.bg,
                            color: subMeta.color,
                            border: `1px solid ${subMeta.border}`,
                          }}
                        >
                          SI {Math.round(subIdx)}
                        </span>
                      </div>
                      <span className="font-mono-num font-semibold text-sky-300">
                        {initialSyncing ? "—" : formatted}{" "}
                        <span className="font-normal text-slate-500">{spec.unit}</span>
                      </span>
                    </div>
                    <div
                      role="progressbar"
                      aria-label={`${spec.label} concentration`}
                      aria-valuemin={0}
                      aria-valuemax={spec.max}
                      aria-valuenow={Math.round(val * 10) / 10}
                      className="h-2 w-full overflow-hidden rounded-full bg-slate-800/90"
                    >
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: initialSyncing ? "0%" : `${fillPct}%`,
                          backgroundColor: subMeta.color,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* City Climatology & 7-Day Outlook — Read-Only Metric Cards */}
          <div>
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Activity className="h-4 w-4 text-emerald-400" />
                City Climatology &amp; 7-Day Outlook
              </h3>
              <span className="text-[11px] text-slate-400">24h CPCB Scale</span>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5">
                <div className="text-[11px] font-medium text-slate-400">City Historical Mean</div>
                <div className="mt-1 flex items-center justify-between gap-1">
                  <span className="font-mono-num text-base font-bold text-white">
                    {histMeanRounded}
                  </span>
                  <span
                    className="inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold"
                    style={{
                      backgroundColor: histMeanMeta.bg,
                      color: histMeanMeta.color,
                      border: `1px solid ${histMeanMeta.border}`,
                    }}
                  >
                    {histMeanCat}
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">2015–2026 Mean</div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5">
                <div className="text-[11px] font-medium text-slate-400">
                  Seasonal Median ({initialSyncing ? "…" : monthName})
                </div>
                <div className="mt-1 flex items-center justify-between gap-1">
                  <span className="font-mono-num text-base font-bold text-white">
                    {initialSyncing ? "—" : seasonalMedianRounded}
                  </span>
                  {!initialSyncing && (
                    <span
                      className="inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold"
                      style={{
                        backgroundColor: seasonalMeta.bg,
                        color: seasonalMeta.color,
                        border: `1px solid ${seasonalMeta.border}`,
                      }}
                    >
                      {seasonalCat}
                    </span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  {initialSyncing ? "Syncing…" : `${forecast.season} Baseline`}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5">
                <div className="text-[11px] font-medium text-slate-400">vs. Historical Mean</div>
                <div className="mt-1 flex items-center justify-between gap-1">
                  <span
                    className={`font-mono-num text-base font-bold ${
                      initialSyncing
                        ? "text-white"
                        : deltaVsHistMean >= 0
                        ? "text-rose-400"
                        : "text-emerald-400"
                    }`}
                  >
                    {initialSyncing
                      ? "—"
                      : `${deltaVsHistMean >= 0 ? "+" : ""}${deltaVsHistMean.toFixed(1)}`}
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  {initialSyncing
                    ? "Syncing…"
                    : deltaVsHistMean >= 0
                    ? "Above Avg"
                    : "Below Avg"}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2.5">
                <div className="text-[11px] font-medium text-slate-400">7-Day Forecast Peak</div>
                <div className="mt-1 flex items-center justify-between gap-1">
                  <span className="font-mono-num text-base font-bold text-white">
                    {initialSyncing || peak7Aqi === null ? "—" : Math.round(peak7Aqi)}
                  </span>
                  {!initialSyncing && peak7Aqi !== null && (
                    <span
                      className="inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold"
                      style={{
                        backgroundColor: peak7Meta.bg,
                        color: peak7Meta.color,
                        border: `1px solid ${peak7Meta.border}`,
                      }}
                    >
                      {peak7Cat}
                    </span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">
                  {initialSyncing || !peak7Date ? "Syncing…" : `Peak ${peak7Date}`}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right Live Output Panel */}
        <div className="space-y-6 lg:col-span-5">
          <div
            className="glass-panel rounded-2xl p-6 transition-all"
            style={{
              boxShadow: isRefreshingForecast
                ? "0 0 42px -16px rgba(56, 189, 248, 0.35)"
                : `0 0 42px -16px ${bucketMeta.color}`,
            }}
          >
            <div className="flex items-center justify-between">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  {isRefreshingForecast
                    ? `Syncing Forecast • ${city}`
                    : targetDate === liveToday
                    ? `Today Forecast • ${city} (${targetDate})`
                    : actualHistoricalAqi !== null
                    ? `Historical Backtest • ${city} (${targetDate})`
                    : `Day +${forecast.horizonDays} Forecast • ${city} (${targetDate})`}
                </div>
                <div className="text-xs text-slate-500">
                  Regressor: {bundle.regressor.name}
                  {apiLatency !== null && !isRefreshingForecast && (
                    <span className="font-mono-num ml-2 text-emerald-400">• {apiLatency} ms API</span>
                  )}
                </div>
              </div>
              <div className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 text-xs">
                <span className="text-slate-400">24h Δ </span>
                <span
                  className={`font-mono-num font-semibold ${
                    deltaVsLag1 >= 0 ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {isRefreshingForecast
                    ? "—"
                    : `${deltaVsLag1 >= 0 ? "+" : ""}${deltaVsLag1.toFixed(1)}`}
                </span>
              </div>
            </div>

            {isRefreshingForecast ? (
              <div className="flex h-48 flex-col items-center justify-center gap-3 text-center">
                <RefreshCw className="h-7 w-7 animate-spin text-sky-400" />
                <div className="text-sm font-medium text-slate-300">
                  Loading AQI and pollutant data for {targetDate}…
                </div>
              </div>
            ) : (
              <>
                <AqiGauge aqi={forecast.predictedAqi} category={forecast.regressionCategory} />

                <div
                  className="mt-3 rounded-xl p-3.5 text-xs leading-relaxed"
                  style={{
                    backgroundColor: bucketMeta.bg,
                    border: `1px solid ${bucketMeta.border}`,
                  }}
                >
                  <div className="flex items-start gap-2">
                    <AlertTriangle
                      className="mt-0.5 h-4 w-4 shrink-0"
                      style={{ color: bucketMeta.color }}
                    />
                    <div>
                      <span className="font-semibold text-white">Health Advisory: </span>
                      <span className="text-slate-200">{bucketMeta.advisory}</span>
                    </div>
                  </div>
                </div>

                {/* Telemetry KPI Grid: City Avg / T-1 + Optional Selected Station + PM2.5 Scale + PM10 Scale + Optional Actual Observed */}
                <div
                  className={`mt-4 grid gap-3 ${
                    liveTileCount === 4 ? "grid-cols-2" : "grid-cols-1 sm:grid-cols-3"
                  }`}
                >
                  {isLiveMode ? (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                      <div className="text-[11px] uppercase tracking-wider text-slate-400">
                        Live Observed (City Avg)
                      </div>
                      <div className="font-mono-num mt-1 text-lg font-bold text-white">
                        {Number.isFinite(cityObservedDisplay)
                          ? Math.round(cityObservedDisplay)
                          : "—"}
                      </div>
                      <div className="text-xs text-slate-400">
                        {cityObservedCategory}
                        {stationCount > 0 ? ` • ${stationCount} stns` : ""}
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                      <div className="text-[11px] uppercase tracking-wider text-slate-400">
                        T-1 CPCB Formula
                      </div>
                      <div className="font-mono-num mt-1 text-lg font-bold text-white">
                        {forecast.currentCpcbAqi.toFixed(1)}
                      </div>
                      <div className="text-xs text-slate-400">{forecast.currentCpcbCategory}</div>
                    </div>
                  )}

                  {hasIndividualStation && selectedStationCpcbAqi !== null && (
                    <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-3">
                      <div className="text-[11px] uppercase tracking-wider text-emerald-300">
                        Selected Station
                      </div>
                      <div className="font-mono-num mt-1 text-lg font-bold text-white">
                        {Math.round(selectedStationCpcbAqi)}
                      </div>
                      <div
                        className="truncate text-[11px] text-emerald-200/80"
                        title={selectedStationName ?? undefined}
                      >
                        {selectedStationName ?? liveStatus.stationName ?? "Ground Monitor"}
                      </div>
                    </div>
                  )}

                  <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                    <div className="text-[11px] uppercase tracking-wider text-slate-400">
                      PM2.5 Scale
                    </div>
                    <div className="font-mono-num mt-1 text-lg font-bold text-white">
                      {Math.round(pm25SubIdx)}
                    </div>
                    <div className="text-xs text-slate-400">
                      {pm25Bucket} • {pm25Conc.toFixed(1)} µg/m³
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                    <div className="text-[11px] uppercase tracking-wider text-slate-400">
                      PM10 Scale
                    </div>
                    <div className="font-mono-num mt-1 text-lg font-bold text-white">
                      {Math.round(pm10SubIdx)}
                    </div>
                    <div className="text-xs text-slate-400">
                      {pm10Bucket} • {pm10Conc.toFixed(1)} µg/m³
                    </div>
                  </div>

                  {actualHistoricalAqi !== null && (
                    <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3">
                      <div className="text-[11px] uppercase tracking-wider text-emerald-300">
                        Actual Observed ({targetDate})
                      </div>
                      <div className="font-mono-num mt-1 text-lg font-bold text-white">
                        {actualHistoricalAqi.toFixed(1)}
                      </div>
                      <div className="font-mono-num text-xs text-emerald-200">
                        Err: {forecast.predictedAqi - actualHistoricalAqi >= 0 ? "+" : ""}
                        {(forecast.predictedAqi - actualHistoricalAqi).toFixed(1)}
                      </div>
                    </div>
                  )}
                </div>

                {/* 6-Class Classifier Probability Distribution */}
                <div className="mt-5">
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-200">
                      Classifier Confidence ({bundle.classifier.name})
                    </span>
                    <span className="font-semibold text-sky-300">
                      Top: {forecast.predictedCategory}
                    </span>
                  </div>
                  <div className="space-y-2">
                    {bundle.aqi_buckets.map((bucket) => {
                      const rawP = forecast.classProbabilities[bucket] ?? 0;
                      const p = Number.isFinite(rawP) ? Math.max(0, Math.min(1, rawP)) : 0;
                      const bMeta = BUCKET_META[bucket] ?? BUCKET_META.Moderate;
                      return (
                        <div key={bucket} className="grid grid-cols-12 items-center gap-2 text-xs">
                          <span className="col-span-3 truncate text-slate-300">{bucket}</span>
                          <div className="col-span-7 h-2 overflow-hidden rounded-full bg-slate-800">
                            <div
                              className="h-full rounded-full transition-all duration-300"
                              style={{
                                width: `${Math.round(p * 100)}%`,
                                backgroundColor: bMeta.color,
                              }}
                            />
                          </div>
                          <span className="font-mono-num col-span-2 text-right text-slate-300">
                            {(p * 100).toFixed(0)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Multi-Day Horizon Forecast Trajectory + City Historical Trend */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="glass-panel rounded-2xl p-6">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-white">
              {city} — {isLiveMode ? "Live Recent" : "Historical / Backtest"} vs. Multi-Day ML Trajectory
            </h3>
            <p className="text-xs text-slate-400">
              {initialSyncing
                ? "Waiting for live station history…"
                : liveStatus.source === "historical-unavailable"
                ? "Historical data could not be loaded. Choose another date or retry."
                : `Recent AQI history + iterative ${bundle.regressor.name} forecast after ${effectiveObservedDate}`}
            </p>
          </div>
          <div className="h-64 w-full">
            {horizonChartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-xs text-slate-400">
                Syncing live trajectory…
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={horizonChartData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, "auto"]} stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      border: "1px solid #334155",
                      borderRadius: "10px",
                      fontSize: "12px",
                    }}
                  />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="observed"
                    name="AQI History / Estimate"
                    stroke="#38bdf8"
                    strokeWidth={2.3}
                    dot={{ r: 3 }}
                    connectNulls
                  />
                  <Line
                    type="monotone"
                    dataKey="forecast"
                    name="ML Forecast AQI"
                    stroke="#f97316"
                    strokeDasharray="5 4"
                    strokeWidth={2.5}
                    dot={{ r: 3.5 }}
                    connectNulls
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-white">
                {city} — Historical Monthly AQI vs. Active Forecast
              </h3>
              <p className="text-xs text-slate-400">
                Observed monthly averages (2015–{dateMax.slice(0, 7)})
                {!initialSyncing && ` with target forecast line (${forecast.predictedAqi})`}
              </p>
            </div>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={cityHistory} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="cityAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="month" stroke="#94a3b8" fontSize={11} minTickGap={28} />
                <YAxis
                  domain={[
                    0,
                    (dataMaxVal: number) =>
                      Math.max(
                        Number.isFinite(dataMaxVal) ? dataMaxVal : 100,
                        initialSyncing
                          ? 100
                          : Math.ceil(
                              ((Number.isFinite(forecast.predictedAqi)
                                ? forecast.predictedAqi
                                : 100) +
                                15) /
                                20
                            ) * 20
                      ),
                  ]}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: "10px",
                    fontSize: "12px",
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="aqi"
                  name="Monthly Mean AQI"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  fill="url(#cityAreaGrad)"
                />
                {!initialSyncing && (
                  <ReferenceLine
                    y={forecast.predictedAqi}
                    stroke={bucketMeta.color}
                    strokeDasharray="5 5"
                    strokeWidth={2}
                    label={{
                      value: `Forecast: ${forecast.predictedAqi}`,
                      fill: bucketMeta.color,
                      fontSize: 11,
                      position: "insideTopRight",
                    }}
                  />
                )}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
