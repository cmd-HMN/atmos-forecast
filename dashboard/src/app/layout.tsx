import type { Metadata, Viewport } from "next";
import { Manrope } from "next/font/google";
import { Analytics } from "@vercel/analytics/next";

import { getSiteUrl } from "../lib/server-api";
import "../styles.css";

const manrope = Manrope({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
  variable: "--font-manrope",
  display: "swap",
});

const siteUrl = getSiteUrl();
const title = "AgentWeather | Lahore AI Weather & AQI Forecast";
const description =
  "Autonomous multi-metric 24-hour weather and air quality (AQI, PM2.5, temperature, humidity, UV, wind, rain) forecasting dashboard powered by PyTorch deep learning, statistical ensembles, and LangGraph MLOps agents.";

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: {
    default: title,
    template: "%s | AgentWeather",
  },
  description,
  applicationName: "AgentWeather",
  keywords: [
    "Lahore AQI forecast",
    "Lahore weather forecast",
    "AI weather forecasting",
    "air quality prediction",
    "AgentWeather",
    "Atmos",
    "LangGraph MLOps",
    "PyTorch time series forecasting",
  ],
  authors: [
    {
      name: "Hafiz Muhammad Noor",
      url: "https://hafiz-muhammad-noor.site",
    },
  ],
  creator: "Hafiz Muhammad Noor",
  publisher: "AgentWeather",
  alternates: {
    canonical: "/",
  },
  icons: {
    icon: [{ url: "/favicon.svg", type: "image/svg+xml" }],
    shortcut: "/favicon.svg",
  },
  openGraph: {
    type: "website",
    locale: "en_US",
    url: siteUrl,
    siteName: "AgentWeather",
    title,
    description,
  },
  twitter: {
    card: "summary_large_image",
    title,
    description,
  },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      "max-snippet": -1,
      "max-image-preview": "large",
      "max-video-preview": -1,
    },
  },
};

export const viewport: Viewport = {
  themeColor: "#ffffff",
  width: "device-width",
  initialScale: 1,
};

const structuredData = {
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "WebApplication",
      name: "AgentWeather",
      url: siteUrl,
      description,
      applicationCategory: "UtilitiesApplication",
      operatingSystem: "Any",
      inLanguage: "en",
      author: {
        "@type": "Person",
        name: "Hafiz Muhammad Noor",
        url: "https://hafiz-muhammad-noor.site",
      },
    },
    {
      "@type": "Dataset",
      name: "Lahore 24-Hour Weather & Air Quality Forecast",
      description:
        "Hourly 24-hour multi-metric forecasts for Lahore covering AQI, temperature, humidity, UV index, wind speed, and rainfall probability.",
      spatialCoverage: {
        "@type": "Place",
        name: "Lahore, Punjab, Pakistan",
        geo: {
          "@type": "GeoCoordinates",
          latitude: 31.5204,
          longitude: 74.3587,
        },
      },
      license: "https://opensource.org/licenses/MIT",
    },
  ],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={manrope.variable}>
      <body>
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(structuredData) }}
        />
        {children}
        <Analytics />
      </body>
    </html>
  );
}
