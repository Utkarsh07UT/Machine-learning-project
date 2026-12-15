"use client";

import { useState } from "react";
import dynamic from "next/dynamic";
import { BarChart3, Cpu, Gauge, Wind } from "lucide-react";
import modelBundleJson from "@/data/model_bundle.json";
import analyticsBundleJson from "@/data/analytics_bundle.json";
import type { ModelBundle } from "@/lib/mlEngine";
import { ForecasterTab } from "@/components/ForecasterTab";
import type { AnalyticsBundle } from "@/components/AnalyticsTab";

const AnalyticsTab = dynamic(
  () => import("@/components/AnalyticsTab").then((mod) => mod.AnalyticsTab),
  {
    loading: () => (
      <div className="glass-panel flex h-72 items-center justify-center rounded-2xl text-sm text-slate-400">
        Loading City &amp; Seasonal EDA charts…
      </div>
    ),
  }
);

const ModelsLabTab = dynamic(
  () => import("@/components/ModelsLabTab").then((mod) => mod.ModelsLabTab),
  {
    loading: () => (
      <div className="glass-panel flex h-72 items-center justify-center rounded-2xl text-sm text-slate-400">
        Loading Model Lab &amp; Error Diagnostics…
      </div>
    ),
  }
);

const modelBundle = modelBundleJson as unknown as ModelBundle;
const analyticsBundle = analyticsBundleJson as unknown as AnalyticsBundle;

type TabId = "forecaster" | "analytics" | "models";

const TABS: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "forecaster", label: "Live Forecaster", icon: Gauge },
  { id: "analytics", label: "City & Seasonal EDA", icon: BarChart3 },
  { id: "models", label: "Model Lab & Errors", icon: Cpu },
];

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<TabId>("forecaster");
  const { summary } = analyticsBundle;

  return (
    <div className="min-h-screen pb-14">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070b12]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-sky-400/30 bg-sky-500/15 text-sky-300">
              <Wind className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white sm:text-lg">
                  AeroMetrix • India AQI Forecasting Platform
                </h1>
                <span className="hidden rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 sm:inline-block">
                  {summary.date_min.slice(0, 4)}–{summary.date_max.slice(0, 7)}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                26 Indian Cities • Live WAQI/CPCB Ground Monitors &amp; Bulletins • Chronological ML
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap gap-1.5 rounded-xl border border-slate-800 bg-slate-900/70 p-1">
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    active
                      ? "bg-sky-500/20 text-sky-200 shadow-inner ring-1 ring-sky-400/40"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 pt-6 sm:px-6">
        {activeTab === "forecaster" && (
          <ForecasterTab
            bundle={modelBundle}
            monthlySeries={analyticsBundle.monthly_series}
            dateMax={summary.date_max}
          />
        )}
        {activeTab === "analytics" && <AnalyticsTab data={analyticsBundle} />}
        {activeTab === "models" && <ModelsLabTab data={analyticsBundle} />}
      </main>
    </div>
  );
}
