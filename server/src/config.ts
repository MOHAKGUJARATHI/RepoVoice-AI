import { z } from "zod";

const emptyToUndefined = (val: unknown): unknown =>
  typeof val === "string" && val.trim() === "" ? undefined : val;

const optionalSecret = z.preprocess(
  emptyToUndefined,
  z.string().min(1).optional(),
);

const envSchema = z.object({
  SERVER_PORT: z.preprocess(
    emptyToUndefined,
    z.coerce.number().int().min(1).max(65535).default(4000),
  ),
  CLIENT_ORIGIN: z.preprocess(
    emptyToUndefined,
    z.string().url().default("http://localhost:5173"),
  ),
  JWT_SECRET: optionalSecret,
  SERVICE_TOKEN: optionalSecret,
  MONGODB_URI: optionalSecret,
});

export type AppConfig = z.infer<typeof envSchema>;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): AppConfig {
  return envSchema.parse(env);
}
