export const TIMEZONE = "Asia/Kolkata";

export function formatINR(amount: number) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(amount);
}

export function formatTime(date: Date) {
  return new Intl.DateTimeFormat("en-IN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: true,
    timeZone: TIMEZONE,
  })
    .format(date)
    .toUpperCase();
}

// YYYY-MM-DD key in IST, used to group showtimes by day.
export function dateKey(date: Date) {
  return new Intl.DateTimeFormat("en-CA", { timeZone: TIMEZONE }).format(date);
}

export function dayLabel(date: Date) {
  const weekday = new Intl.DateTimeFormat("en-IN", { weekday: "short", timeZone: TIMEZONE }).format(date);
  const day = new Intl.DateTimeFormat("en-IN", { day: "2-digit", timeZone: TIMEZONE }).format(date);
  const month = new Intl.DateTimeFormat("en-IN", { month: "short", timeZone: TIMEZONE }).format(date);
  return { weekday, day, month };
}

export function longDate(date: Date) {
  return new Intl.DateTimeFormat("en-IN", {
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: TIMEZONE,
  }).format(date);
}

export function formatDuration(mins: number) {
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return `${h}h ${m}m`;
}
