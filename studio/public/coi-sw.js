/* Opt-in Cross-Origin Isolation Service Worker for static hosts (e.g. GitHub Pages).
 * Injects COOP: same-origin + COEP: credentialless on same-origin responses so
 * SharedArrayBuffer / WASM Atomics work without server config while keeping
 * cross-origin Hugging Face CDN model fetches working via credentialless mode.
 */

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "coi-deregister") {
    self.registration
      .unregister()
      .then(() => self.clients.matchAll())
      .then((clients) => {
        for (const client of clients) {
          client.navigate(client.url);
        }
      });
  }
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") {
    return;
  }

  let reqUrl;
  try {
    reqUrl = new URL(request.url);
  } catch {
    return;
  }

  // Only inject headers on same-origin documents/scripts/workers; let cross-origin CDN
  // fetches (e.g. Hugging Face) stream directly under COEP: credentialless.
  if (reqUrl.origin !== self.location.origin) {
    return;
  }

  event.respondWith(
    fetch(request)
      .then((response) => {
        if (response.status === 0) {
          return response;
        }
        const headers = new Headers(response.headers);
        headers.set("Cross-Origin-Embedder-Policy", "credentialless");
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        if (!headers.has("Cross-Origin-Resource-Policy")) {
          headers.set("Cross-Origin-Resource-Policy", "cross-origin");
        }
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      })
      .catch((err) => {
        throw err;
      }),
  );
});
