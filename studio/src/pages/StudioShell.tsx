import {
  ArrowLeft,
  Cpu,
  ExternalLink,
  Globe,
  LayoutGrid,
  Menu,
  Moon,
  Sun,
  X,
} from "lucide-react";
import { Suspense, useState } from "react";
import { TensaZooLogo } from "../components/TensaZooLogo";
import { WorkspaceErrorBoundary, WorkspaceSkeleton } from "../components/WorkspaceBoundary";
import { usePrefs } from "../i18n";
import { findPlugin, ZOO_PLUGINS } from "../plugins/registry";
import { CatalogPage } from "./CatalogPage";
import { RuntimePage } from "./RuntimePage";

interface StudioShellProps {
  /** Current sub-route inside studio: `""` (catalog), `"runtime"`, or a plugin id. */
  subRoute: string;
  onNavigate: (route: string) => void;
}

export function StudioShell({ subRoute, onNavigate }: StudioShellProps) {
  const { lang, theme, toggleLang, toggleTheme, t } = usePrefs();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const activePlugin = findPlugin(subRoute);
  const ActiveComponent = activePlugin?.Component;

  const navClick = (route: string) => {
    onNavigate(route);
    setMobileMenuOpen(false);
  };

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between">
      <div>
        {/* Brand */}
        <div className="flex items-center justify-between border-b border-hairline px-4 py-3.5">
          <button
            type="button"
            onClick={() => navClick("/")}
            className="flex cursor-pointer items-center gap-2.5 text-left"
          >
            <TensaZooLogo className="h-8 w-8 shrink-0" />
            <div>
              <div className="flex items-center gap-1.5">
                <span className="text-sm font-semibold tracking-tight text-ink">tensa-zoo</span>
                <span className="rounded-md bg-accent/12 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent">
                  Studio
                </span>
              </div>
              <div className="text-[11px] text-ink-faint">
                {t({ en: "Pure-Rust Edge AI", zh: "纯 Rust 端侧小模型" })}
              </div>
            </div>
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-lg p-1 text-ink-muted hover:text-ink lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Navigation */}
        <nav className="space-y-1 p-3">
          <button
            type="button"
            onClick={() => navClick("/studio")}
            className={`flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium transition ${
              subRoute === ""
                ? "bg-accent/12 text-accent"
                : "text-ink-muted hover:bg-surface-soft hover:text-ink"
            }`}
          >
            <LayoutGrid className="h-4 w-4" />
            {t({ en: "Model Catalog", zh: "模型目录" })}
          </button>

          <div className="px-3 pb-1 pt-3 text-[10px] font-semibold uppercase tracking-wider text-ink-faint">
            {t({ en: "Models (Plugins)", zh: "已装载模型插件" })}
          </div>

          {ZOO_PLUGINS.map((plugin) => {
            const Icon = plugin.icon;
            const active = subRoute === plugin.id;
            return (
              <button
                key={plugin.id}
                type="button"
                onClick={() => navClick(`/studio/${plugin.id}`)}
                className={`flex w-full cursor-pointer items-center justify-between rounded-xl px-3 py-2 text-xs font-medium transition ${
                  active
                    ? "bg-accent/12 text-accent"
                    : "text-ink-muted hover:bg-surface-soft hover:text-ink"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4" />
                  {t(plugin.shortName)}
                </span>
                <span className="rounded-md bg-surface-soft px-1.5 py-0.5 font-mono text-[10px] text-ink-faint">
                  {plugin.category.toUpperCase()}
                </span>
              </button>
            );
          })}

          <div className="px-3 pb-1 pt-3 text-[10px] font-semibold uppercase tracking-wider text-ink-faint">
            {t({ en: "System", zh: "运行时" })}
          </div>

          <button
            type="button"
            onClick={() => navClick("/studio/runtime")}
            className={`flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium transition ${
              subRoute === "runtime"
                ? "bg-accent/12 text-accent"
                : "text-ink-muted hover:bg-surface-soft hover:text-ink"
            }`}
          >
            <Cpu className="h-4 w-4" />
            {t({ en: "WASM Runtime", zh: "WASM 运行时" })}
          </button>
        </nav>
      </div>

      {/* Bottom Controls */}
      <div className="space-y-2 border-t border-hairline p-3">
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={toggleLang}
            className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-2.5 py-1.5 text-xs font-medium text-ink transition hover:border-accent/40"
          >
            <Globe className="h-3.5 w-3.5" />
            {lang === "zh" ? "EN" : "中文"}
          </button>
          <button
            type="button"
            onClick={toggleTheme}
            className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-2.5 py-1.5 text-xs font-medium text-ink transition hover:border-accent/40"
          >
            {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            {theme === "dark" ? t({ en: "Light", zh: "浅色" }) : t({ en: "Dark", zh: "深色" })}
          </button>
        </div>

        <button
          type="button"
          onClick={() => navClick("/")}
          className="flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-hairline bg-paper px-3 py-1.5 text-xs text-ink-muted transition hover:text-ink"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          {t({ en: "Back to Overview", zh: "返回首页概览" })}
        </button>

        <a
          href="https://github.com/tyrchen/tensa"
          target="_blank"
          rel="noreferrer"
          className="flex w-full items-center justify-between rounded-xl px-3 py-1 text-[11px] text-ink-faint transition hover:text-ink"
        >
          <span>Powered by tensa</span>
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen w-full bg-paper text-ink">
      {/* Desktop Left Sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-hairline bg-surface lg:block">
        <div className="sticky top-0 h-screen">{sidebarContent}</div>
      </aside>

      {/* Mobile Top Header */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-68 border-r border-hairline bg-surface shadow-xl">{sidebarContent}</div>
          <button
            type="button"
            className="flex-1 bg-black/40 backdrop-blur-xs"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close drawer"
          />
        </div>
      )}

      {/* Main Content Area (full viewport width) */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-hairline bg-surface px-4 py-3 lg:hidden">
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border border-hairline p-1.5 text-ink"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <TensaZooLogo className="h-6 w-6" />
            <span className="text-sm font-semibold">tensa-zoo Studio</span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={toggleLang}
              className="rounded-lg border border-hairline bg-surface-soft px-2.5 py-1 text-xs font-medium"
            >
              {lang === "zh" ? "EN" : "中文"}
            </button>
            <button
              type="button"
              onClick={toggleTheme}
              className="rounded-lg border border-hairline bg-surface-soft p-1.5"
            >
              {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            </button>
          </div>
        </header>

        <main className="w-full flex-1">
          {subRoute === "runtime" ? (
            <RuntimePage />
          ) : ActiveComponent && activePlugin ? (
            <WorkspaceErrorBoundary
              key={activePlugin.id}
              onBack={() => onNavigate("/studio")}
            >
              <Suspense fallback={<WorkspaceSkeleton label={t(activePlugin.name)} />}>
                <ActiveComponent onNavigate={onNavigate} />
              </Suspense>
            </WorkspaceErrorBoundary>
          ) : (
            <CatalogPage onNavigate={onNavigate} />
          )}
        </main>
      </div>
    </div>
  );
}
