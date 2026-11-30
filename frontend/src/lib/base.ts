/**
 * Base path of the app. Normally "/", but behind a JupyterHub proxy the app lives under
 * ".../user/<name>/proxy/8000/". All API calls, links and the router use this prefix, so the
 * same build works with nginx (Docker), uvicorn (run_local.sh) and jupyter-server-proxy.
 */
function computeBase(): string {
  const m = window.location.pathname.match(/^(.*?\/proxy\/\d+\/)/);
  return m ? m[1] : "/";
}

export const BASE = computeBase();

export function apiUrl(path: string): string {
  return BASE + path.replace(/^\//, "");
}
