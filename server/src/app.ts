import cors from "cors";
import express, { type Express, type Request, type Response } from "express";
import helmet from "helmet";

import { loadConfig, type AppConfig } from "./config.js";

export interface HealthResponse {
  status: "ok";
  service: "server";
}

export function createApp(config: AppConfig = loadConfig()): Express {
  const app = express();

  app.use(helmet());
  app.use(cors({ origin: config.CLIENT_ORIGIN }));
  app.use(express.json({ limit: "100kb" }));

  app.get("/health", (_req: Request, res: Response<HealthResponse>) => {
    res.json({ status: "ok", service: "server" });
  });

  return app;
}
