import { NextResponse } from "next/server";
import modelBundleJson from "@/data/model_bundle.json";
import { getIstNow, isValidIsoDate } from "@/lib/liveStations";
import {
  POLLUTANT_COLS,
  forecastToTargetDate,
  type ForecastRequest,
  type ModelBundle,
} from "@/lib/mlEngine";

const bundle = modelBundleJson as unknown as ModelBundle;

export async function GET() {
  return NextResponse.json({
    cities: bundle.cities,
    regressor: bundle.regressor.name,
    classifier: bundle.classifier.name,
    buckets: bundle.aqi_buckets,
  });
}

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as Partial<ForecastRequest>;
    if (body.city && !bundle.city_baselines[body.city]) {
      return NextResponse.json({ error: `Unknown city: ${body.city}` }, { status: 400 });
    }
    const city = body.city ?? bundle.cities[0];
    const base = bundle.city_baselines[city];
    const basePols: Record<string, number> = {};
    for (const p of POLLUTANT_COLS) {
      basePols[p] = base.latest_pollutants?.[p] ?? base[p];
    }
    const defaultLags = base.latest_lags ?? {
      lag1: base.AQI,
      lag2: base.AQI,
      lag3: base.AQI,
      lag7: base.AQI,
    };

    const defaultTargetDate = getIstNow().todayStr;
    const targetDate = body.targetDate ?? defaultTargetDate;
    if (typeof targetDate !== "string" || !isValidIsoDate(targetDate)) {
      return NextResponse.json(
        { error: "targetDate must be a real calendar date in YYYY-MM-DD format" },
        { status: 400 }
      );
    }
    if (body.observedDate !== undefined && !isValidIsoDate(body.observedDate)) {
      return NextResponse.json(
        { error: "observedDate must be a real calendar date in YYYY-MM-DD format" },
        { status: 400 }
      );
    }

    const safePollutants: Record<string, number> = { ...basePols };
    if (body.pollutants && typeof body.pollutants === "object") {
      for (const [k, v] of Object.entries(body.pollutants)) {
        if (typeof v === "number" && Number.isFinite(v) && v >= 0) {
          safePollutants[k] = v;
        }
      }
    }

    const req: ForecastRequest = {
      city,
      targetDate,
      observedDate: body.observedDate,
      pollutants: safePollutants,
      lag1: typeof body.lag1 === "number" && Number.isFinite(body.lag1) ? body.lag1 : defaultLags.lag1,
      lag2: typeof body.lag2 === "number" && Number.isFinite(body.lag2) ? body.lag2 : defaultLags.lag2,
      lag3: typeof body.lag3 === "number" && Number.isFinite(body.lag3) ? body.lag3 : defaultLags.lag3,
      lag7: typeof body.lag7 === "number" && Number.isFinite(body.lag7) ? body.lag7 : defaultLags.lag7,
      liveForecastDays: Array.isArray(body.liveForecastDays) ? body.liveForecastDays : undefined,
    };

    const started = performance.now();
    const result = forecastToTargetDate(bundle, req);
    const latencyMs = Math.round((performance.now() - started) * 100) / 100;

    return NextResponse.json({
      ...result,
      city,
      regressorName: bundle.regressor.name,
      classifierName: bundle.classifier.name,
      inferenceLatencyMs: latencyMs,
    });
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Invalid prediction payload" },
      { status: 400 }
    );
  }
}
