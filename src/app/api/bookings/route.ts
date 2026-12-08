import { randomBytes } from "crypto";
import { and, eq, inArray } from "drizzle-orm";
import { getMysqlDb, getPgDb, isMySqlDatabase, isUniqueViolation } from "@/db";
import * as pgSchema from "@/db/schema";
import * as mysqlSchema from "@/db/mysql-schema";
import { getCurrentUser } from "@/lib/auth";
import { MAX_SEATS_PER_BOOKING, bookingTotal, isValidSeatId } from "@/lib/seats";

export const dynamic = "force-dynamic";

const CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

function bookingCode() {
  const bytes = randomBytes(6);
  let code = "HDX";
  for (const b of bytes) code += CODE_CHARS[b % CODE_CHARS.length];
  return code;
}

export async function POST(request: Request) {
  const user = await getCurrentUser();
  if (!user) {
    return Response.json({ error: "Please sign in to book seats." }, { status: 401 });
  }

  let body: { showtimeId?: unknown; seats?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid request body." }, { status: 400 });
  }

  const showtimeId = Number(body.showtimeId);
  if (!Number.isInteger(showtimeId) || showtimeId <= 0) {
    return Response.json({ error: "Invalid showtime." }, { status: 400 });
  }

  if (!Array.isArray(body.seats) || body.seats.some((s) => typeof s !== "string")) {
    return Response.json({ error: "Please choose your seats." }, { status: 400 });
  }
  const seats = Array.from(
    new Set((body.seats as string[]).map((s) => s.trim().toUpperCase())),
  );
  if (seats.length === 0 || seats.length > MAX_SEATS_PER_BOOKING) {
    return Response.json(
      { error: `Please select between 1 and ${MAX_SEATS_PER_BOOKING} seats.` },
      { status: 400 },
    );
  }
  if (!seats.every(isValidSeatId)) {
    return Response.json({ error: "One or more seats are invalid." }, { status: 400 });
  }

  const useMysql = isMySqlDatabase();
  const showRows = useMysql
    ? await getMysqlDb()
        .select()
        .from(mysqlSchema.showtimes)
        .where(eq(mysqlSchema.showtimes.id, showtimeId))
        .limit(1)
    : await getPgDb()
        .select()
        .from(pgSchema.showtimes)
        .where(eq(pgSchema.showtimes.id, showtimeId))
        .limit(1);

  const show = showRows[0];
  if (!show) {
    return Response.json({ error: "This showtime no longer exists." }, { status: 404 });
  }
  if (show.startsAt.getTime() < Date.now()) {
    return Response.json({ error: "This show has already started." }, { status: 409 });
  }

  const total = bookingTotal(show.basePrice, seats);
  const sortedSeats = [...seats].sort((a, b) =>
    a.charAt(0) === b.charAt(0) ? Number(a.slice(1)) - Number(b.slice(1)) : a.localeCompare(b),
  );

  try {
    const result = useMysql
      ? await getMysqlDb().transaction(async (tx) => {
          const taken = await tx
            .select({ seatId: mysqlSchema.bookedSeats.seatId })
            .from(mysqlSchema.bookedSeats)
            .where(
              and(
                eq(mysqlSchema.bookedSeats.showtimeId, showtimeId),
                inArray(mysqlSchema.bookedSeats.seatId, seats),
              ),
            );

          if (taken.length > 0) {
            return { conflicts: taken.map((t) => t.seatId) } as const;
          }

          const code = bookingCode();
          const [booking] = await tx
            .insert(mysqlSchema.bookings)
            .values({
              code,
              userId: user.id,
              showtimeId,
              seats: sortedSeats.join(","),
              totalAmount: total,
            })
            .$returningId();

          await tx.insert(mysqlSchema.bookedSeats).values(
            sortedSeats.map((seatId) => ({ showtimeId, seatId, bookingId: booking.id })),
          );

          return { code } as const;
        })
      : await getPgDb().transaction(async (tx) => {
          const taken = await tx
            .select({ seatId: pgSchema.bookedSeats.seatId })
            .from(pgSchema.bookedSeats)
            .where(
              and(
                eq(pgSchema.bookedSeats.showtimeId, showtimeId),
                inArray(pgSchema.bookedSeats.seatId, seats),
              ),
            );

          if (taken.length > 0) {
            return { conflicts: taken.map((t) => t.seatId) } as const;
          }

          const code = bookingCode();
          const [booking] = await tx
            .insert(pgSchema.bookings)
            .values({
              code,
              userId: user.id,
              showtimeId,
              seats: sortedSeats.join(","),
              totalAmount: total,
            })
            .returning({ id: pgSchema.bookings.id });

          await tx.insert(pgSchema.bookedSeats).values(
            sortedSeats.map((seatId) => ({ showtimeId, seatId, bookingId: booking.id })),
          );

          return { code } as const;
        });

    if ("conflicts" in result) {
      return Response.json(
        {
          error: "Sorry, some of these seats were just booked. Please choose different seats.",
          conflicts: result.conflicts,
        },
        { status: 409 },
      );
    }

    return Response.json({ code: result.code, total, seats: sortedSeats }, { status: 201 });
  } catch (err) {
    // Unique index violation: another request grabbed one of the seats first.
    if (isUniqueViolation(err)) {
      return Response.json(
        { error: "Sorry, those seats were just taken. Please refresh and try again." },
        { status: 409 },
      );
    }
    console.error(err);
    return Response.json(
      { error: "Could not complete your booking. Please try again." },
      { status: 500 },
    );
  }
}
