import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AeroMetrix • India AQI Forecasting Intelligence",
  description:
    "Next-day Air Quality Index (AQI) forecasting and 6-class CPCB severity prediction across 26 Indian cities using chronological Machine Learning.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="antialiased selection:bg-sky-500/30 selection:text-sky-100">{children}</body>
    </html>
  );
}
