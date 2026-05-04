import { NavLink } from "react-router-dom";
import {
  Activity,
  ImageDown,
  Layers,
  LayoutDashboard,
  Settings,
  Wrench,
} from "lucide-react";
import { cn } from "@/lib/utils";

const NAV = [
  { to: "/",          label: "Dashboard",   icon: LayoutDashboard },
  { to: "/validate",  label: "Validate",    icon: ImageDown      },
  { to: "/batch",     label: "Batch",       icon: Activity       },
  { to: "/training",  label: "Training",    icon: Wrench         },
  { to: "/models",    label: "Models",      icon: Layers         },
  { to: "/settings",  label: "Settings",    icon: Settings       },
];

interface SidebarProps {
  health?: { status: string; device: string; redis_connected: boolean; version: string };
}

export function Sidebar({ health }: SidebarProps) {
  return (
    <aside className="hidden w-60 shrink-0 flex-col border-r bg-card md:flex">
      <div className="flex h-14 items-center gap-2 border-b px-5">
        <div className="grid h-8 w-8 place-items-center rounded-md bg-gradient-to-br from-indigo-500 to-cyan-500 text-white shadow-sm">
          <svg viewBox="0 0 32 32" className="h-5 w-5">
            <path d="M8 11h16M8 16h11M8 21h16" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
          </svg>
        </div>
        <div className="leading-tight">
          <div className="font-semibold">Fabric Defect</div>
          <div className="text-[11px] text-muted-foreground">v{health?.version ?? "0.1.0"}</div>
        </div>
      </div>

      <nav className="flex-1 space-y-1 p-3">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              cn(
                "flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors",
                isActive
                  ? "bg-primary/10 text-primary"
                  : "text-muted-foreground hover:bg-accent hover:text-foreground",
              )
            }
          >
            <Icon className="h-4 w-4" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="border-t p-4 text-xs text-muted-foreground">
        <div className="flex items-center justify-between">
          <span>Service</span>
          <span
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5",
              health?.status === "ok" ? "bg-success/10 text-success" : "bg-warning/10 text-warning",
            )}
          >
            <span
              className={cn(
                "h-1.5 w-1.5 rounded-full",
                health?.status === "ok" ? "bg-success" : "bg-warning",
              )}
            />
            {health?.status ?? "—"}
          </span>
        </div>
        <div className="mt-2 flex items-center justify-between">
          <span>Device</span>
          <span className="font-mono">{health?.device ?? "—"}</span>
        </div>
        <div className="mt-1 flex items-center justify-between">
          <span>Redis</span>
          <span className="font-mono">{health?.redis_connected ? "online" : "offline"}</span>
        </div>
      </div>
    </aside>
  );
}
