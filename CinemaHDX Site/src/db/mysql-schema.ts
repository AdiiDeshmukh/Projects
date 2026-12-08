import {
  boolean,
  index,
  int,
  mysqlTable,
  text,
  timestamp,
  uniqueIndex,
  varchar,
} from "drizzle-orm/mysql-core";

export const users = mysqlTable(
  "users",
  {
    id: int("id").autoincrement().primaryKey(),
    name: varchar("name", { length: 120 }).notNull(),
    email: varchar("email", { length: 180 }).notNull(),
    passwordHash: text("password_hash").notNull(),
    createdAt: timestamp("created_at").defaultNow().notNull(),
  },
  (t) => [uniqueIndex("users_email_unique").on(t.email)],
);

export const sessions = mysqlTable(
  "sessions",
  {
    id: varchar("id", { length: 128 }).primaryKey(),
    userId: int("user_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    expiresAt: timestamp("expires_at").notNull(),
    createdAt: timestamp("created_at").defaultNow().notNull(),
  },
  (t) => [index("sessions_user_idx").on(t.userId)],
);

export const movies = mysqlTable(
  "movies",
  {
    id: int("id").autoincrement().primaryKey(),
    slug: varchar("slug", { length: 120 }).notNull(),
    title: varchar("title", { length: 160 }).notNull(),
    tagline: varchar("tagline", { length: 220 }).notNull(),
    description: text("description").notNull(),
    language: varchar("language", { length: 40 }).notNull(),
    genres: varchar("genres", { length: 200 }).notNull(),
    durationMins: int("duration_mins").notNull(),
    certificate: varchar("certificate", { length: 10 }).notNull(),
    director: varchar("director", { length: 120 }).notNull(),
    cast: text("cast").notNull(),
    rating: int("rating").notNull(), // score out of 100
    posterUrl: varchar("poster_url", { length: 255 }).notNull(),
    accent: varchar("accent", { length: 20 }).notNull(),
    status: varchar("status", { length: 20 }).notNull(), // now | coming
    featured: boolean("featured").notNull().default(false),
    releaseDate: timestamp("release_date").notNull(),
  },
  (t) => [uniqueIndex("movies_slug_unique").on(t.slug)],
);

export const theaters = mysqlTable("theaters", {
  id: int("id").autoincrement().primaryKey(),
  name: varchar("name", { length: 160 }).notNull(),
  city: varchar("city", { length: 80 }).notNull(),
  address: varchar("address", { length: 255 }).notNull(),
  amenities: varchar("amenities", { length: 255 }).notNull(),
});

export const showtimes = mysqlTable(
  "showtimes",
  {
    id: int("id").autoincrement().primaryKey(),
    movieId: int("movie_id")
      .notNull()
      .references(() => movies.id, { onDelete: "cascade" }),
    theaterId: int("theater_id")
      .notNull()
      .references(() => theaters.id, { onDelete: "cascade" }),
    startsAt: timestamp("starts_at").notNull(),
    screen: varchar("screen", { length: 40 }).notNull(),
    format: varchar("format", { length: 20 }).notNull(), // 2D | IMAX | 4DX
    basePrice: int("base_price").notNull(), // in INR
  },
  (t) => [index("showtimes_movie_idx").on(t.movieId), index("showtimes_theater_idx").on(t.theaterId)],
);

export const bookings = mysqlTable(
  "bookings",
  {
    id: int("id").autoincrement().primaryKey(),
    code: varchar("code", { length: 12 }).notNull(),
    userId: int("user_id")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    showtimeId: int("showtime_id")
      .notNull()
      .references(() => showtimes.id, { onDelete: "cascade" }),
    seats: text("seats").notNull(), // comma separated seat ids e.g. "D4,D5"
    totalAmount: int("total_amount").notNull(),
    createdAt: timestamp("created_at").defaultNow().notNull(),
  },
  (t) => [uniqueIndex("bookings_code_unique").on(t.code), index("bookings_user_idx").on(t.userId)],
);

// One row per seat per showtime. The unique index guarantees no double booking
// even under concurrent requests.
export const bookedSeats = mysqlTable(
  "booked_seats",
  {
    id: int("id").autoincrement().primaryKey(),
    showtimeId: int("showtime_id")
      .notNull()
      .references(() => showtimes.id, { onDelete: "cascade" }),
    seatId: varchar("seat_id", { length: 8 }).notNull(),
    bookingId: int("booking_id").references(() => bookings.id, { onDelete: "cascade" }),
  },
  (t) => [uniqueIndex("booked_seats_unique").on(t.showtimeId, t.seatId)],
);
