import "dotenv/config";
import { defineConfig } from "drizzle-kit";

export default defineConfig({
  dialect: "mysql",
  schema: "./src/db/mysql-schema.ts",
  dbCredentials: {
    url: process.env.DATABASE_URL ?? "mysql://root:password@127.0.0.1:3306/cinemahdx",
  },
});
