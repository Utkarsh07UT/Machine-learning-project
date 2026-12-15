"use client";

import { BUCKET_META } from "@/lib/mlEngine";

interface AqiGaugeProps {
  aqi: number;
  category: string;
}

export function AqiGauge({ aqi, category }: AqiGaugeProps) {
  const meta = BUCKET_META[category] ?? BUCKET_META.Moderate;
  const clamped = Math.max(0, Math.min(500, aqi));
  const pct = clamped / 500;
  const radius = 84;
  const circumference = Math.PI * radius;
  const dashOffset = circumference * (1 - pct);

  return (
    <div className="relative flex flex-col items-center justify-center py-2">
      <svg viewBox="0 0 210 124" className="w-60 overflow-visible">
        <defs>
          <linearGradient id="aqiTrackGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#10b981" />
            <stop offset="20%" stopColor="#84cc16" />
            <stop offset="40%" stopColor="#f59e0b" />
            <stop offset="60%" stopColor="#f97316" />
            <stop offset="80%" stopColor="#ef4444" />
            <stop offset="100%" stopColor="#e11d48" />
          </linearGradient>
        </defs>
        <path
          d="M 21 108 A 84 84 0 0 1 189 108"
          fill="none"
          stroke="rgba(148,163,184,0.16)"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M 21 108 A 84 84 0 0 1 189 108"
          fill="none"
          stroke="url(#aqiTrackGrad)"
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 450ms ease" }}
        />
      </svg>
      <div className="-mt-14 text-center">
        <div className="font-mono-num text-5xl font-bold tracking-tight text-white">
          {aqi.toFixed(1)}
        </div>
        <div className="mt-1.5 inline-flex items-center gap-2 rounded-full px-3.5 py-1 text-xs font-semibold tracking-wide uppercase"
          style={{ backgroundColor: meta.bg, color: meta.color, border: `1px solid ${meta.border}` }}>
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: meta.color }} />
          {category} ({meta.range})
        </div>
      </div>
    </div>
  );
}
