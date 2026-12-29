import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the page comes from Vite and the API from uvicorn.
const api = process.env.API_URL ?? "http://127.0.0.1:8000";
const routes = ["/login", "/demo-accounts", "/me", "/orders", "/conversations", "/chat", "/files", "/cases", "/approvals"];

export default defineConfig({
  plugins: [react()],
  server: { proxy: Object.fromEntries(routes.map((route) => [route, api])) },
});
