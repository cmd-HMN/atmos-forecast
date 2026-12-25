export const PKT_TIME_ZONE = "Asia/Karachi";

interface ZoneFormatters {
  date: Intl.DateTimeFormat;
  weekdayDate: Intl.DateTimeFormat;
  time: Intl.DateTimeFormat;
  hour: Intl.DateTimeFormat;
  chartHour: Intl.DateTimeFormat;
  dayParts: Intl.DateTimeFormat;
  fullParts: Intl.DateTimeFormat;
  zone: Intl.DateTimeFormat;
}

const zoneFormatterCache = new Map<string, ZoneFormatters>();

function formattersFor(timeZone: string): ZoneFormatters {
  const cached = zoneFormatterCache.get(timeZone);
  if (cached) return cached;
  const created: ZoneFormatters = {
    date: new Intl.DateTimeFormat("en-US", {
      timeZone,
      month: "short",
      day: "numeric",
      year: "numeric",
    }),
    weekdayDate: new Intl.DateTimeFormat("en-US", {
      timeZone,
      weekday: "short",
      month: "short",
      day: "numeric",
      year: "numeric",
    }),
    time: new Intl.DateTimeFormat("en-GB", {
      timeZone,
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }),
    hour: new Intl.DateTimeFormat("en-GB", {
      timeZone,
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    }),
    chartHour: new Intl.DateTimeFormat("en-US", {
      timeZone,
      hour: "numeric",
      minute: "2-digit",
      hour12: true,
    }),
    dayParts: new Intl.DateTimeFormat("en-US", {
      timeZone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }),
    fullParts: new Intl.DateTimeFormat("en-US", {
      timeZone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hourCycle: "h23",
    }),
    zone: new Intl.DateTimeFormat("en-US", {
      timeZone,
      timeZoneName: "short",
    }),
  };
  zoneFormatterCache.set(timeZone, created);
  return created;
}

export function zoneLabel(date: Date | null, timeZone = PKT_TIME_ZONE): string {
  if (timeZone === PKT_TIME_ZONE) return "PKT";
  if (!date) return timeZone;
  const part = formattersFor(timeZone)
    .zone.formatToParts(date)
    .find((item) => item.type === "timeZoneName");
  const label = part?.value ?? timeZone;
  return label === "GMT+0" ? "GMT" : label;
}

const utcTimeFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

/** Parse the UTC timestamps returned by the ledger/API, including "YYYY-MM-DD HH:MM UTC". */
export function parseUtc(value?: string | null): Date | null {
  if (!value) return null;
  let text = value.trim();
  if (!text) return null;
  if (/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2}(?:\.\d+)?)? UTC$/i.test(text)) {
    text = `${text.slice(0, -3).trim()}Z`.replace(" ", "T");
  } else if (/^\d{4}-\d{2}-\d{2} \d/.test(text)) {
    text = text.replace(" ", "T");
    if (!/[zZ]|[+-]\d{2}:?\d{2}$/.test(text)) text += "Z";
  }
  const date = new Date(text);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function formatPktDate(
  date: Date | null,
  weekday = false,
  timeZone = PKT_TIME_ZONE,
): string {
  if (!date) return "—";
  const formatters = formattersFor(timeZone);
  return (weekday ? formatters.weekdayDate : formatters.date).format(date);
}

export function formatPktTime(
  date: Date | null,
  timeZone = PKT_TIME_ZONE,
): string {
  if (!date) return "—";
  return `${formattersFor(timeZone).time.format(date)} ${zoneLabel(date, timeZone)}`;
}

export function formatPktHour(
  date: Date | null,
  timeZone = PKT_TIME_ZONE,
): string {
  if (!date) return "—";
  return formattersFor(timeZone).hour.format(date);
}


export function formatChartHour(
  date: Date | null,
  timeZone = PKT_TIME_ZONE,
): string {
  if (!date) return "—";
  return formattersFor(timeZone).chartHour.format(date);
}

function zonedTimeToUtc(
  year: number,
  month: number,
  day: number,
  timeZone: string,
): Date {
  const guess = Date.UTC(year, month - 1, day, 0, 0, 0);
  const parts = formattersFor(timeZone).fullParts.formatToParts(
    new Date(guess),
  );
  const values: Record<string, number> = {};
  parts.forEach((part) => {
    if (part.type !== "literal") values[part.type] = Number(part.value);
  });
  const asUtc = Date.UTC(
    values.year ?? year,
    (values.month ?? month) - 1,
    values.day ?? day,
    values.hour ?? 0,
    values.minute ?? 0,
    values.second ?? 0,
  );
  const offset = asUtc - guess;
  return new Date(guess - offset);
}

/** Local calendar day (midnight to next midnight) bounds in UTC. */
export function dayBoundsUtc(
  date: Date,
  timeZone = PKT_TIME_ZONE,
): { start: Date; end: Date } {
  const parts = formattersFor(timeZone).dayParts.formatToParts(date);
  const values: Record<string, number> = {};
  parts.forEach((part) => {
    if (part.type !== "literal") values[part.type] = Number(part.value);
  });
  const year = values.year ?? date.getUTCFullYear();
  const month = values.month ?? date.getUTCMonth() + 1;
  const day = values.day ?? date.getUTCDate();
  const start = zonedTimeToUtc(year, month, day, timeZone);
  const next = new Date(Date.UTC(year, month - 1, day + 1));
  const end = zonedTimeToUtc(
    next.getUTCFullYear(),
    next.getUTCMonth() + 1,
    next.getUTCDate(),
    timeZone,
  );
  return { start, end };
}

export function formatUtcTime(date: Date | null): string {
  if (!date) return "—";
  return `${utcTimeFormatter.format(date)} UTC`;
}

export function formatPktDateTime(
  date: Date | null,
  timeZone = PKT_TIME_ZONE,
): string {
  if (!date) return "—";
  return `${formatPktDate(date, false, timeZone)} · ${formatPktTime(date, timeZone)}`;
}

export function formatIssued(date: Date | null): string {
  if (!date) return "Issue time unavailable";
  return `${formatPktDate(date, true)} ${formatPktTime(date)} (${formatUtcTime(date)})`;
}

export function relativeAge(date: Date | null, now = Date.now()): string {
  if (!date) return "—";
  const diffMs = Math.max(0, now - date.getTime());
  const minutes = Math.floor(diffMs / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return `${days}d ago`;
}

export function hoursSince(date: Date | null, now = Date.now()): number | null {
  if (!date) return null;
  return Math.max(0, (now - date.getTime()) / 3_600_000);
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function formatSigned(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)}`;
}

export function formatGain(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}%`;
}

export function formatLatency(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (value < 1000) return `${Math.round(value)} ms`;
  return `${(value / 1000).toFixed(1)} s`;
}

export function prettyFeature(feature: string): string {
  return feature
    .replace(/_/g, " ")
    .replace(/\blag (\d+[hd])\b/gi, "lag $1")
    .replace(/\broll mean /gi, "rolling mean ")
    .replace(/\broll std /gi, "rolling std ")
    .replace(/\b(\d+)h\b/gi, "$1h");
}

export function prettyFile(path: string): string {
  const name = path.split("/").pop() ?? path;
  return name.replace(/\.(png|jpg|jpeg|webp|svg)$/i, "").replace(/_/g, " ");
}

export function safeNumber(value: unknown): number | null {
  const number = typeof value === "number" ? value : Number(value);
  return Number.isFinite(number) ? number : null;
}
