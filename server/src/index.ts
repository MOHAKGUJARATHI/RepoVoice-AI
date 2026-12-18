import { createApp } from "./app.js";
import { loadConfig } from "./config.js";

const config = loadConfig();
const app = createApp(config);

app.listen(config.SERVER_PORT, () => {
  console.log(`server listening on port ${config.SERVER_PORT}`);
});
