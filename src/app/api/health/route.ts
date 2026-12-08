import { sql } from "drizzle-orm";
import { getMysqlDb, getPgDb, isMySqlDatabase } from "@/db";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    if (isMySqlDatabase()) {
      await getMysqlDb().execute(sql`select 1`);
    } else {
      await getPgDb().execute(sql`select 1`);
    }
    return Response.json({ ok: true });
  } catch {
    return Response.json({ ok: false }, { status: 500 });
  }
}
