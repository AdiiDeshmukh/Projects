// Shared seat layout used by both the server (validation) and the client (rendering).
export const SEAT_ROWS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"] as const;
export const SEAT_COLUMNS = 14;
// Visual aisles appear after these column numbers.
export const AISLE_AFTER = [4, 10];
export const MAX_SEATS_PER_BOOKING = 8;
export const CONVENIENCE_FEE = 30;

export type SeatTier = "recliner" | "gold" | "classic";

export const TIERS: Record<
  SeatTier,
  { label: string; multiplier: number; description: string }
> = {
  recliner: { label: "Recliner", multiplier: 1.8, description: "Fully reclining luxury seats" },
  gold: { label: "Gold", multiplier: 1.3, description: "Extra legroom, premium cushioning" },
  classic: { label: "Classic", multiplier: 1, description: "Comfortable everyday seating" },
};

export function tierForRow(row: string): SeatTier {
  if (row === "A" || row === "B") return "recliner";
  if (row === "C" || row === "D" || row === "E") return "gold";
  return "classic";
}

export function isValidSeatId(seatId: string) {
  const row = seatId.charAt(0);
  const col = Number(seatId.slice(1));
  return (
    (SEAT_ROWS as readonly string[]).includes(row) &&
    Number.isInteger(col) &&
    col >= 1 &&
    col <= SEAT_COLUMNS
  );
}

export function seatPrice(basePrice: number, seatId: string) {
  const tier = tierForRow(seatId.charAt(0));
  return Math.round(basePrice * TIERS[tier].multiplier);
}

export function bookingTotal(basePrice: number, seatIds: string[]) {
  const seats = seatIds.reduce((sum, id) => sum + seatPrice(basePrice, id), 0);
  return seats + CONVENIENCE_FEE * seatIds.length;
}
