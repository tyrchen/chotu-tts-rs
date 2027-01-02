import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { WorkspaceErrorBoundary, WorkspaceSkeleton } from "./components/WorkspaceBoundary";
import { AppPreferencesProvider } from "./i18n";

const LandingPage = lazy(() =>
  import("./pages/LandingPage").then((m) => ({ default: m.LandingPage })),
);
const StudioShell = lazy(() =>
  import("./pages/StudioShell").then((m) => ({ default: m.StudioShell })),
);

function readHashRoute(): string {
  const raw = window.location.hash.replace(/^#/, "");
  if (!raw || raw === "/") return "/";
  return raw.startsWith("/") ? raw : `/${raw}`;
}

function RouterView() {
  const [route, setRoute] = useState<string>(readHashRoute);

  const navigate = useCallback((next: string) => {
    const normalized = next.startsWith("/") ? next : `/${next}`;
    window.location.hash = normalized === "/" ? "" : `#${normalized}`;
    setRoute(normalized);
    window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
  }, []);

  useEffect(() => {
    const onHashChange = () => setRoute(readHashRoute());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const isStudio = route === "/studio" || route.startsWith("/studio/");
  const subRoute = isStudio ? route.replace(/^\/studio\/?/, "") : "";

  return (
    <WorkspaceErrorBoundary key={isStudio ? "studio" : "landing"}>
      <Suspense fallback={<WorkspaceSkeleton />}>
        {isStudio ? (
          <StudioShell subRoute={subRoute} onNavigate={navigate} />
        ) : (
          <LandingPage onNavigate={navigate} />
        )}
      </Suspense>
    </WorkspaceErrorBoundary>
  );
}

export function App() {
  return (
    <AppPreferencesProvider>
      <RouterView />
    </AppPreferencesProvider>
  );
}
