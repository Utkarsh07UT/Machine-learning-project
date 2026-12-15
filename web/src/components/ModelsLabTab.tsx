"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, Cpu, Layers, ShieldAlert } from "lucide-react";
import type { AnalyticsBundle } from "@/components/AnalyticsTab";

const BUCKETS_LIST = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"];

export function ModelsLabTab({ data }: { data: AnalyticsBundle }) {
  const { summary } = data;
  const bestReg = summary.regression_results[0];
  const bestClf = summary.classification_results[0];
  const err = summary.error_analysis;

  const seasonRmseRows = Object.entries(err.season_rmse ?? {}).map(([season, rmse]) => ({
    season,
    rmse: Number.isFinite(rmse) ? rmse : 0,
  }));

  const safeDelhiTestForecast = data.delhi_test_forecast.filter(
    (pt) => Number.isFinite(pt.actual) && Number.isFinite(pt.predicted)
  );

  const safeTop10Features = (err.top_10_features ?? []).map((f) => ({
    Feature: f.Feature,
    Importance: Number.isFinite(f.Importance) ? f.Importance : 0,
  }));

  const cm = err.confusion_matrix ?? [];
  const flatCm = cm.flat().filter((v) => Number.isFinite(v));
  const maxCm = Math.max(1, ...flatCm);

  const fmtNum = (val: number | null | undefined, digits: number) =>
    typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "—";

  return (
    <div className="space-y-6">
      {/* KPI Banner */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="glass-panel rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
            <Award className="h-4 w-4" /> Top Regressor
          </div>
          <div className="mt-2 text-xl font-bold text-white">{bestReg?.Model ?? "—"}</div>
          <div className="font-mono-num mt-1 text-xs text-slate-300">
            RMSE {fmtNum(bestReg?.RMSE, 3)} • MAE {fmtNum(bestReg?.MAE, 3)} • R² {fmtNum(bestReg?.R2, 4)}
          </div>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-sky-400">
            <Cpu className="h-4 w-4" /> Top 6-Class Classifier
          </div>
          <div className="mt-2 text-xl font-bold text-white">{bestClf?.Model ?? "—"}</div>
          <div className="font-mono-num mt-1 text-xs text-slate-300">
            Acc{" "}
            {bestClf && Number.isFinite(bestClf.Accuracy)
              ? `${(bestClf.Accuracy * 100).toFixed(2)}%`
              : "—"}{" "}
            • F1w {fmtNum(bestClf?.F1_Weighted, 4)}
          </div>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-400">
            <Layers className="h-4 w-4" /> Chronological Split
          </div>
          <div className="font-mono-num mt-2 text-xl font-bold text-white">
            {Number.isFinite(summary.train_rows) ? summary.train_rows.toLocaleString() : "—"} /{" "}
            {Number.isFinite(summary.test_rows) ? summary.test_rows.toLocaleString() : "—"}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Cutoff {summary.split_date} • {summary.num_features_count} causal features
          </div>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-rose-400">
            <ShieldAlert className="h-4 w-4" /> Delhi Severe (AQI &gt; 400) MAE
          </div>
          <div className="font-mono-num mt-2 text-xl font-bold text-white">
            {fmtNum(err.delhi_severe_aqi_gt_400_mae, 3)}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Post-Monsoon/Winter RMSE: {fmtNum(err.delhi_postmonsoon_winter_rmse, 3)}
          </div>
        </div>
      </div>

      {/* Tables: Regression & Classification */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="glass-panel rounded-2xl p-6">
          <h3 className="mb-1 text-base font-semibold text-white">Regression Model Benchmark (Unseen Test Set)</h3>
          <p className="mb-4 text-xs text-slate-400">Tuned with TimeSeriesSplit; evaluated chronologically</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400 uppercase">
                <tr>
                  <th className="py-2.5 pr-3">Model</th>
                  <th className="py-2.5 px-3 text-right">MAE</th>
                  <th className="py-2.5 px-3 text-right">RMSE</th>
                  <th className="py-2.5 pl-3 text-right">R²</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {summary.regression_results.map((r, i) => (
                  <tr key={r.Model} className={i === 0 ? "bg-emerald-500/10 text-white" : "text-slate-300"}>
                    <td className="py-2.5 pr-3 font-medium">
                      {r.Model} {i === 0 && <span className="ml-1.5 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">BEST</span>}
                    </td>
                    <td className="font-mono-num py-2.5 px-3 text-right">{fmtNum(r.MAE, 3)}</td>
                    <td className="font-mono-num py-2.5 px-3 text-right font-semibold">{fmtNum(r.RMSE, 3)}</td>
                    <td className="font-mono-num py-2.5 pl-3 text-right">{fmtNum(r.R2, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6">
          <h3 className="mb-1 text-base font-semibold text-white">6-Class CPCB Category Benchmark</h3>
          <p className="mb-4 text-xs text-slate-400">Predicting Good → Severe categories cleanly</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400 uppercase">
                <tr>
                  <th className="py-2.5 pr-3">Model</th>
                  <th className="py-2.5 px-3 text-right">Accuracy</th>
                  <th className="py-2.5 px-3 text-right">Weighted F1</th>
                  <th className="py-2.5 pl-3 text-right">Macro F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {summary.classification_results.map((c, i) => (
                  <tr key={c.Model} className={i === 0 ? "bg-sky-500/10 text-white" : "text-slate-300"}>
                    <td className="py-2.5 pr-3 font-medium">
                      {c.Model} {i === 0 && <span className="ml-1.5 rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] text-sky-300">BEST</span>}
                    </td>
                    <td className="font-mono-num py-2.5 px-3 text-right font-semibold">
                      {Number.isFinite(c.Accuracy) ? `${(c.Accuracy * 100).toFixed(2)}%` : "—"}
                    </td>
                    <td className="font-mono-num py-2.5 px-3 text-right">{fmtNum(c.F1_Weighted, 4)}</td>
                    <td className="font-mono-num py-2.5 pl-3 text-right">{fmtNum(c.F1_Macro, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Delhi Test Forecast Actual vs Predicted */}
      <div className="glass-panel rounded-2xl p-6">
        <h3 className="text-base font-semibold text-white">
          Delhi Chronological Test Set — Actual vs. Predicted ({err.best_regressor})
        </h3>
        <p className="mb-4 text-xs text-slate-400">
          {summary.split_date} to {summary.date_max} out-of-time forecast tracking post-monsoon stubble burning &amp; winter inversions
        </p>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={safeDelhiTestForecast} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
              <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} minTickGap={28} />
              <YAxis domain={[0, "auto"]} stroke="#94a3b8" fontSize={11} />
              <Tooltip
                contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
              />
              <Legend />
              <Line type="monotone" dataKey="actual" name="Actual Delhi AQI" stroke="#38bdf8" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="predicted" name="Predicted AQI" stroke="#f97316" strokeWidth={1.8} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Feature Importance + Seasonal RMSE + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-panel rounded-2xl p-6 lg:col-span-6">
          <h3 className="text-base font-semibold text-white">Top 10 Predictive Features</h3>
          <p className="mb-4 text-xs text-slate-400">Lag/EWMA trajectory + T−1 pollutants drive next-day accuracy</p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={safeTop10Features} layout="vertical" margin={{ top: 0, right: 20, left: 30, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis
                  type="number"
                  domain={[0, "auto"]}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                  stroke="#94a3b8"
                  fontSize={11}
                />
                <YAxis type="category" dataKey="Feature" stroke="#cbd5e1" fontSize={11} width={115} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155", borderRadius: "10px", fontSize: "12px" }}
                />
                <Bar dataKey="Importance" fill="#a855f7" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-6 lg:col-span-6">
          <h3 className="text-base font-semibold text-white">Confusion Matrix ({err.best_classifier})</h3>
          <p className="mb-4 text-xs text-slate-400">Errors concentrate strictly along adjacent severity boundaries</p>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-center text-[11px]">
              <thead>
                <tr>
                  <th className="p-1.5 text-left text-slate-400">Actual \ Pred</th>
                  {BUCKETS_LIST.map((b) => (
                    <th key={b} className="p-1.5 font-medium text-slate-300">
                      {b === "Satisfactory" ? "Satisf." : b}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, rIdx) => {
                  const bucketLabel = BUCKETS_LIST[rIdx] ?? `Class ${rIdx}`;
                  return (
                    <tr key={bucketLabel}>
                      <td className="p-1.5 text-left font-medium text-slate-300">{bucketLabel}</td>
                      {row.map((val, cIdx) => {
                        const safeVal = Number.isFinite(val) ? val : 0;
                        const intensity = safeVal / maxCm;
                        const isDiag = rIdx === cIdx;
                        return (
                          <td
                            key={cIdx}
                            className="font-mono-num rounded border border-slate-900/80 p-2 font-semibold"
                            style={{
                              backgroundColor: isDiag
                                ? `rgba(16, 185, 129, ${0.18 + intensity * 0.65})`
                                : `rgba(56, 189, 248, ${intensity * 0.45})`,
                              color: safeVal > 0 ? "#ffffff" : "#475569",
                            }}
                          >
                            {safeVal}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="mt-4">
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Test RMSE by Season
            </h4>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {seasonRmseRows.map((s) => (
                <div key={s.season} className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5 text-center">
                  <div className="text-[11px] text-slate-400">{s.season}</div>
                  <div className="font-mono-num text-sm font-bold text-white">{fmtNum(s.rmse, 3)}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
