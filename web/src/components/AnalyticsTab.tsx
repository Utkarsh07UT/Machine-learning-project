"use client";

import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface AnalyticsBundle {
  city_rankings: Array<{ city: string; meanAqi: number }>;
  monthly_series: Record<string, Array<{ month: string; aqi: number }>>;
  seasonal_stats: Array<{ season: string; mean: number; median: number; p90: number }>;
  monthly_cycle: Array<{ month: number; meanAqi: number }>;
  aqi_correlations: Array<{ pollutant: string; corr: number }>;
  imputation_overall: Array<{ Method: string; MAE: number; RMSE: number }>;
  delhi_test_forecast: Array<{ date: string; actual: number; predicted: number; season: string }>;
  summary: {
    dataset_rows_raw: number;
    dataset_cols_raw: number;
    cities_count: number;
    date_min: string;
    date_max: string;
    split_date: string;
    train_rows: number;
    test_rows: number;
    num_features_count: number;
    imputation_winner: string;
    regression_results: Array<{ Model: string; MAE: number; RMSE: number; R2: number }>;
    classification_results: Array<{
      Model: string;
      Accuracy: number;
      F1_Weighted: number;
      F1_Macro: number;
    }>;
    error_analysis: {
      best_regressor: string;
      best_classifier: string;
      top_10_features: Array<{ Feature: string; Importance: number }>;
      season_rmse: Record<string, number>;
      top_5_hardest_cities_rmse: Record<string, number>;
      top_5_easiest_cities_rmse: Record<string, number>;
      delhi_postmonsoon_winter_rmse: number | null;
      delhi_severe_aqi_gt_400_mae: number | null;
      confusion_matrix: number[][];
    };
  };
}

const COMPARE_COLORS = ["#38bdf8", "#f97316", "#10b981", "#a855f7"];
const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function AnalyticsTab({ data }: { data: AnalyticsBundle }) {
  const availableCities = useMemo(() => Object.keys(data.monthly_series).sort(), [data.monthly_series]);
  const [selectedCities, setSelectedCities] = useState<string[]>(() => {
    const preferred = ["Delhi", "Kolkata", "Mumbai", "Bengaluru"].filter((c) =>
      availableCities.includes(c)
    );
    return preferred.length > 0 ? preferred : availableCities.slice(0, 4);
  });

  const toggleCity = (c: string) => {
    setSelectedCities((prev) => {
      if (prev.includes(c)) return prev.length > 1 ? prev.filter((x) => x !== c) : prev;
      if (prev.length >= 4) return [...prev.slice(1), c];
      return [...prev, c];
    });
  };

  const mergedMonthly = useMemo(() => {
    const byMonth = new Map<string, Record<string, string | number>>();
    for (const c of selectedCities) {
      for (const pt of data.monthly_series[c] ?? []) {
        if (!Number.isFinite(pt.aqi)) continue;
        const existing = byMonth.get(pt.month) ?? { month: pt.month };
        existing[c] = pt.aqi;
        byMonth.set(pt.month, existing);
      }
    }
    return Array.from(byMonth.values()).sort((a, b) => String(a.month).localeCompare(String(b.month)));
  }, [data.monthly_series, selectedCities]);

  const top12Cities = useMemo(
    () => data.city_rankings.filter((c) => Number.isFinite(c.meanAqi)).slice(0, 12),
    [data.city_rankings]
  );

  const safeCorrelations = useMemo(
    () =>
      data.aqi_correlations.map((d) => ({
        pollutant: d.pollutant,
        corr: Number.isFinite(d.corr) ? d.corr : 0,
      })),
    [data.aqi_correlations]
  );

  const safeSeasonalStats = useMemo(
    () =>
      data.seasonal_stats.map((s) => ({
        season: s.season,
        mean: Number.isFinite(s.mean) ? s.mean : 0,
        median: Number.isFinite(s.median) ? s.median : 0,
        p90: Number.isFinite(s.p90) ? s.p90 : 0,
      })),
    [data.seasonal_stats]
  );

  const monthlyCycleNamed = useMemo(
    () =>
      data.monthly_cycle
        .filter((m) => Number.isFinite(m.meanAqi))
        .map((m) => ({
          label: MONTH_NAMES[m.month - 1] ?? String(m.month),
          meanAqi: m.meanAqi,
        })),
    [data.monthly_cycle]
  );

  const corrMin = useMemo(() => {
    const minVal = Math.min(0, ...safeCorrelations.map((d) => d.corr));
    return minVal < 0 ? Math.floor(minVal * 10) / 10 : 0;
  }, [safeCorrelations]);

  return (
    <div className="space-y-6">
      {/* Multi-City Comparator */}
      <div className="glass-panel rounded-2xl p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white">Multi-City Monthly AQI Comparator</h3>
            <p className="text-xs text-slate-400">Select up to 4 Indian cities to compare long-term pollution cycles</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {availableCities.map((c) => {
              const active = selectedCities.includes(c);
              return (
                <button
                  key={c}
                  onClick={() => toggleCity(c)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                    active
                      ? "border border-sky-400/60 bg-sky-500/20 text-sky-200"
                      : "border border-slate-700/70 bg-slate-900/60 text-slate-400 hover:text-white"
                  }`}
                >
                  {c}
                </button>
              );
            })}
          </div>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={mergedMonthly} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
              <XAxis dataKey="month" stroke="#94a3b8" fontSize={11} minTickGap={30} />
              <YAxis domain={[0, "auto"]} stroke="#94a3b8" fontSize={11} />
              <Tooltip
                contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
              />
              <Legend />
              {selectedCities.map((c, idx) => (
                <Line
                  key={c}
                  type="monotone"
                  dataKey={c}
                  stroke={COMPARE_COLORS[idx % COMPARE_COLORS.length]}
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Top 12 Polluted Cities */}
        <div className="glass-panel rounded-2xl p-6">
          <h3 className="text-base font-semibold text-white">Top 12 Indian Cities by Mean AQI</h3>
          <p className="mb-4 text-xs text-slate-400">
            Delhi, Gurugram &amp; Indo-Gangetic hubs lead average AQI alongside Ahmedabad
          </p>
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={top12Cities}
                layout="vertical"
                margin={{ top: 0, right: 20, left: 20, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" domain={[0, "auto"]} stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="city" stroke="#cbd5e1" fontSize={11} width={90} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
                />
                <Bar dataKey="meanAqi" name="Mean AQI" radius={[0, 6, 6, 0]}>
                  {top12Cities.map((entry) => (
                    <Cell
                      key={entry.city}
                      fill={entry.meanAqi > 250 ? "#f43f5e" : entry.meanAqi > 150 ? "#f97316" : "#38bdf8"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Pollutant Correlations with AQI */}
        <div className="glass-panel rounded-2xl p-6">
          <h3 className="text-base font-semibold text-white">Pollutant Correlation with AQI (Pearson r)</h3>
          <p className="mb-4 text-xs text-slate-400">
            PM2.5, PM10, and NO2 exhibit the strongest linear correlation with composite AQI
          </p>
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={safeCorrelations} layout="vertical" margin={{ top: 0, right: 20, left: 10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis
                  type="number"
                  domain={[corrMin, 1]}
                  tickFormatter={(v) => Number(v).toFixed(1)}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <YAxis type="category" dataKey="pollutant" stroke="#cbd5e1" fontSize={11} width={70} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
                />
                {corrMin < 0 && <ReferenceLine x={0} stroke="#475569" />}
                <Bar dataKey="corr" name="Correlation (r)" radius={[0, 6, 6, 0]}>
                  {safeCorrelations.map((entry) => (
                    <Cell key={entry.pollutant} fill={entry.corr < 0 ? "#f43f5e" : "#10b981"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Seasonal Stats & Monthly Cycle */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="glass-panel rounded-2xl p-6">
          <h3 className="text-base font-semibold text-white">Seasonal AQI Distribution (Mean / Median / P90)</h3>
          <p className="mb-4 text-xs text-slate-400">Winter &amp; Post-Monsoon show steep tail spikes (P90 &gt; 300)</p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={safeSeasonalStats}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="season" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, "auto"]} stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
                />
                <Legend />
                <Bar dataKey="median" name="Median" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="mean" name="Mean" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="p90" name="90th Percentile" fill="#ef4444" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6">
          <h3 className="text-base font-semibold text-white">All-India Monthly Mean AQI Cycle</h3>
          <p className="mb-4 text-xs text-slate-400">Cleanest air in Jul–Sep monsoon washout; peak in Nov–Jan</p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={monthlyCycleNamed}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, "auto"]} stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
                />
                <Line type="monotone" dataKey="meanAqi" name="Mean AQI" stroke="#f97316" strokeWidth={2.5} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
