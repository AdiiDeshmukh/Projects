import { eq } from "drizzle-orm";
import { getMysqlDb, getPgDb, isMySqlDatabase } from "@/db";
import * as pgSchema from "@/db/schema";
import * as mysqlSchema from "@/db/mysql-schema";
import { createSession, verifyPassword } from "@/lib/auth";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  let body: { email?: unknown; password?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid request." }, { status: 400 });
  }

  const email = typeof body.email === "string" ? body.email.trim().toLowerCase() : "";
  const password = typeof body.password === "string" ? body.password : "";
  if (!email || !password) {
    return Response.json({ error: "Please enter your email and password." }, { status: 400 });
  }

  const rows = isMySqlDatabase()
    ? await getMysqlDb()
        .select()
        .from(mysqlSchema.users)
        .where(eq(mysqlSchema.users.email, email))
        .limit(1)
    : await getPgDb()
        .select()
        .from(pgSchema.users)
        .where(eq(pgSchema.users.email, email))
        .limit(1);

  const user = rows[0];
  if (!user || !verifyPassword(password, user.passwordHash)) {
    return Response.json({ error: "Incorrect email or password." }, { status: 401 });
  }

  await createSession(user.id);
  return Response.json({ user: { name: user.name, email: user.email } });
}
