import {
  boolean,
  integer,
  pgTable,
  serial,
  text,
  timestamp,
  uniqueIndex,
  index,
  varchar,
} from "drizzle-orm/pg-core";

export const users = pgTable(
  "users",
  {
    id: serial("id").primaryKey(),
    name: varchar("name", { length: 120 }).notNull(),
    email: varchar("email", { length: 180 }).notNull(),
    passwordHash: text("password_hash").notNull(),
    createdAt: timestamp("created_at", { withTimezone: true }).defaultNow().notNull(),
  },
  (t) => [uniqueIndex("users_email_unique").on(t.email)],
);

export const sessions = pgTable(
  "sessions",
  {
    id: varchar("id", { length: 128 }).primaryKey(),
    userId: integer("user_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    expiresAt: timestamp("expires_at", { withTimezone: true }).notNull(),
    createdAt: timestamp("created_at", { withTimezone: true }).defaultNow().notNull(),
  },
  (t) => [index("sessions_user_idx").on(t.userId)],
);

export const movies = pgTable(
  "movies",
  {
    id: serial("id").primaryKey(),
    slug: varchar("slug", { length: 120 }).notNull(),
    title: varchar("title", { length: 160 }).notNull(),
    tagline: varchar("tagline", { length: 220 }).notNull(),
    description: text("description").notNull(),
    language: varchar("language", { length: 40 }).notNull(),
    genres: varchar("genres", { length: 200 }).notNull(),
    durationMins: integer("duration_mins").notNull(),
    certificate: varchar("certificate", { length: 10 }).notNull(),
    director: varchar("director", { length: 120 }).notNull(),
    cast: text("cast").notNull(),
    rating: integer("rating").notNull(), // score out of 100
    posterUrl: varchar("poster_url", { length: 255 }).notNull(),
    accent: varchar("accent", { length: 20 }).notNull(),
    status: varchar("status", { length: 20 }).notNull(), // now | coming
    featured: boolean("featured").notNull().default(false),
    releaseDate: timestamp("release_date", { withTimezone: true }).notNull(),
  },
  (t) => [uniqueIndex("movies_slug_unique").on(t.slug)],
);

export const theaters = pgTable("theaters", {
  id: serial("id").primaryKey(),
  name: varchar("name", { length: 160 }).notNull(),
  city: varchar("city", { length: 80 }).notNull(),
  address: varchar("address", { length: 255 }).notNull(),
  amenities: varchar("amenities", { length: 255 }).notNull(),
});

export const showtimes = pgTable(
  "showtimes",
  {
    id: serial("id").primaryKey(),
    movieId: integer("movie_id")
      .notNull()
      .references(() => movies.id, { onDelete: "cascade" }),
    theaterId: integer("theater_id")
      .notNull()
      .references(() => theaters.id, { onDelete: "cascade" }),
    startsAt: timestamp("starts_at", { withTimezone: true }).notNull(),
    screen: varchar("screen", { length: 40 }).notNull(),
    format: varchar("format", { length: 20 }).notNull(), // 2D | IMAX | 4DX
    basePrice: integer("base_price").notNull(), // in INR
  },
  (t) => [index("showtimes_movie_idx").on(t.movieId), index("showtimes_theater_idx").on(t.theaterId)],
);

export const bookings = pgTable(
  "bookings",
  {
    id: serial("id").primaryKey(),
    code: varchar("code", { length: 12 }).notNull(),
    userId: integer("user_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    showtimeId: integer("showtime_id")
      .notNull()
      .references(() => showtimes.id, { onDelete: "cascade" }),
    seats: text("seats").notNull(), // comma separated seat ids e.g. "D4,D5"
    totalAmount: integer("total_amount").notNull(),
    createdAt: timestamp("created_at", { withTimezone: true }).defaultNow().notNull(),
  },
  (t) => [uniqueIndex("bookings_code_unique").on(t.code), index("bookings_user_idx").on(t.userId)],
);

// One row per seat per showtime. The unique index guarantees no double booking
// even under concurrent requests.
export const bookedSeats = pgTable(
  "booked_seats",
  {
    id: serial("id").primaryKey(),
    showtimeId: integer("showtime_id")
      .notNull()
      .references(() => showtimes.id, { onDelete: "cascade" }),
    seatId: varchar("seat_id", { length: 8 }).notNull(),
    bookingId: integer("booking_id").references(() => bookings.id, { onDelete: "cascade" }),
  },
  (t) => [uniqueIndex("booked_seats_unique").on(t.showtimeId, t.seatId)],
);
