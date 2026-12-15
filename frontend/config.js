/* Runtime API origin override for split deployments (Vercel frontend + Render backend).
 * Leave empty ("") when served same-origin from FastAPI; on Vercel this file is
 * automatically generated from the ASKPAGE_API_URL environment variable at deploy time.
 */
window.ASKPAGE_API_BASE = window.ASKPAGE_API_BASE || "";
