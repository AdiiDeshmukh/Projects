import "dotenv/config";
import { randomBytes, scryptSync } from "crypto";
import { sql } from "drizzle-orm";
import { getMysqlDb, getMysqlPool, getPgDb, getPgPool, isMySqlDatabase } from "@/db";
import * as pgSchema from "@/db/schema";
import * as mysqlSchema from "@/db/mysql-schema";
import { buildMovieSeed, DEMO_USER, SHOWTIME_SLOTS, THEATER_SEED } from "@/db/seed-data";
import { SEAT_COLUMNS, SEAT_ROWS } from "@/lib/seats";

const TZ_OFFSET = "+05:30";

function hashPassword(password: string) {
  const salt = randomBytes(16).toString("hex");
  return `${salt}:${scryptSync(password, salt, 64).toString("hex")}`;
}

function istDateKey(offsetDays: number) {
  const d = new Date(Date.now() + offsetDays * 24 * 60 * 60 * 1000);
  return new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Kolkata" }).format(d);
}

function buildShowtimes(
  movieRows: { id: number; status: string }[],
  theaterRows: { id: number }[],
) {
  const values: {
    movieId: number;
    theaterId: number;
    startsAt: Date;
    screen: string;
    format: string;
    basePrice: number;
  }[] = [];

  for (const movie of movieRows.filter((m) => m.status === "now")) {
    for (const theater of theaterRows) {
      for (let d = 0; d < 4; d++) {
        const dateStr = istDateKey(d);
        for (const slot of SHOWTIME_SLOTS) {
          values.push({
            movieId: movie.id,
            theaterId: theater.id,
            startsAt: new Date(`${dateStr}T${slot.h}:${slot.m}:00${TZ_OFFSET}`),
            screen: `Screen ${1 + ((movie.id + theater.id) % 4)}`,
            format: slot.format,
            basePrice: slot.price,
          });
        }
      }
    }
  }
  return values;
}

function buildPrebookedSeats(insertedShowtimes: { id: number }[]) {
  const seatIds: string[] = [];
  for (const row of SEAT_ROWS) {
    for (let c = 1; c <= SEAT_COLUMNS; c++) seatIds.push(`${row}${c}`);
  }
  const rows: { showtimeId: number; seatId: string }[] = [];
  for (const st of insertedShowtimes) {
    for (const seatId of seatIds) {
      const row = seatId.charAt(0);
      const occupancy = row === "A" || row === "B" ? 0.1 : 0.28;
      if (Math.random() < occupancy) {
        rows.push({ showtimeId: st.id, seatId });
      }
    }
  }
  return rows;
}

async function seedPostgres() {
  const db = getPgDb();
  console.log("Resetting PostgreSQL tables...");
  await db.execute(
    sql`TRUNCATE booked_seats, bookings, sessions, showtimes, movies, theaters, users RESTART IDENTITY CASCADE`,
  );

  await db.insert(pgSchema.users).values({
    name: DEMO_USER.name,
    email: DEMO_USER.email,
    passwordHash: hashPassword(DEMO_USER.password),
  });

  const theaterRows = await db.insert(pgSchema.theaters).values([...THEATER_SEED]).returning();
  const movieRows = await db.insert(pgSchema.movies).values(buildMovieSeed()).returning();

  const showtimeValues = buildShowtimes(movieRows, theaterRows);
  const insertedShowtimes: { id: number }[] = [];
  for (let i = 0; i < showtimeValues.length; i += 200) {
    const chunk = await db
      .insert(pgSchema.showtimes)
      .values(showtimeValues.slice(i, i + 200))
      .returning({ id: pgSchema.showtimes.id });
    insertedShowtimes.push(...chunk);
  }

  const seatRows = buildPrebookedSeats(insertedShowtimes);
  for (let i = 0; i < seatRows.length; i += 2000) {
    await db.insert(pgSchema.bookedSeats).values(seatRows.slice(i, i + 2000));
  }

  console.log(
    `[PostgreSQL] Seeded ${theaterRows.length} theaters, ${movieRows.length} movies, ${insertedShowtimes.length} showtimes, ${seatRows.length} pre-booked seats.`,
  );
  await getPgPool().end();
}

async function seedMysql() {
  const db = getMysqlDb();
  console.log("Resetting MySQL tables...");
  const pool = getMysqlPool();
  const conn = await pool.getConnection();
  try {
    await conn.query("SET FOREIGN_KEY_CHECKS = 0");
    for (const table of [
      "booked_seats",
      "bookings",
      "sessions",
      "showtimes",
      "movies",
      "theaters",
      "users",
    ]) {
      await conn.query(`TRUNCATE TABLE \`${table}\``);
    }
    await conn.query("SET FOREIGN_KEY_CHECKS = 1");
  } finally {
    conn.release();
  }

  await db.insert(mysqlSchema.users).values({
    name: DEMO_USER.name,
    email: DEMO_USER.email,
    passwordHash: hashPassword(DEMO_USER.password),
  });

  await db.insert(mysqlSchema.theaters).values([...THEATER_SEED]);
  const theaterRows = await db.select({ id: mysqlSchema.theaters.id }).from(mysqlSchema.theaters);

  await db.insert(mysqlSchema.movies).values(buildMovieSeed());
  const movieRows = await db
    .select({ id: mysqlSchema.movies.id, status: mysqlSchema.movies.status })
    .from(mysqlSchema.movies);

  const showtimeValues = buildShowtimes(movieRows, theaterRows);
  for (let i = 0; i < showtimeValues.length; i += 200) {
    await db.insert(mysqlSchema.showtimes).values(showtimeValues.slice(i, i + 200));
  }
  const insertedShowtimes = await db
    .select({ id: mysqlSchema.showtimes.id })
    .from(mysqlSchema.showtimes);

  const seatRows = buildPrebookedSeats(insertedShowtimes);
  for (let i = 0; i < seatRows.length; i += 2000) {
    await db.insert(mysqlSchema.bookedSeats).values(seatRows.slice(i, i + 2000));
  }

  console.log(
    `[MySQL] Seeded ${theaterRows.length} theaters, ${movieRows.length} movies, ${insertedShowtimes.length} showtimes, ${seatRows.length} pre-booked seats.`,
  );
  await pool.end();
}

async function main() {
  if (isMySqlDatabase()) {
    await seedMysql();
  } else {
    await seedPostgres();
  }
  console.log(`Demo login: ${DEMO_USER.email} / ${DEMO_USER.password}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
