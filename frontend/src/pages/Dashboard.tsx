import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Cpu,
  Gauge,
  Layers3,
  ScanSearch,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Layout } from "@/components/Layout";
import { StatsCard } from "@/components/StatsCard";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Badge } from "@/components/ui/Badge";
import { api } from "@/lib/api";
import { useWebSocket } from "@/lib/ws";

interface DetectionEvent {
  type: string;
  event?: {
    imageId?: string;
    camId?: string;
    n_detections: number;
    classes: string[];
    max_score: number;
    latency_ms: number;
    timestamp?: string;
  };
}

export function Dashboard() {
  const { data: stats } = useQuery({
    queryKey: ["stats"],
    queryFn: api.stats,
    refetchInterval: 2000,
  });

  const { connected, events } = useWebSocket<DetectionEvent>("/api/ws/events", 60);

  const chartData = useMemo(() => {
    return events
      .slice()
      .reverse()
      .map((e, i) => ({
        idx: i,
        latency: e.event?.latency_ms ?? 0,
        detections: e.event?.n_detections ?? 0,
      }));
  }, [events]);

  const recent = events.slice(0, 12);

  return (
    <Layout
      title="Dashboard"
      subtitle="Real-time view of the inference service"
      actions={
        <Badge variant={connected ? "success" : "warning"}>
          <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-current" />
          {connected ? "Live" : "Reconnecting"}
        </Badge>
      }
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatsCard
          label="Average FPS"
          value={(stats?.avg_fps ?? 0).toFixed(1)}
          hint={`${stats?.processed ?? 0} processed`}
          icon={Gauge}
        />
        <StatsCard
          label="Latency (EMA)"
          value={`${(stats?.latency_ema_ms ?? 0).toFixed(1)} ms`}
          hint="exponentially-weighted average"
          icon={Activity}
          accent="text-cyan-500"
        />
        <StatsCard
          label="Total detections"
          value={stats?.detections_total ?? 0}
          hint={`across ${stats?.processed ?? 0} frames`}
          icon={ScanSearch}
          accent="text-fuchsia-500"
        />
        <StatsCard
          label="Service uptime"
          value={`${Math.floor((stats?.uptime_s ?? 0) / 60)}m`}
          hint={`${stats?.uptime_s ?? 0}s`}
          icon={Cpu}
          accent="text-emerald-500"
        />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Live throughput</CardTitle>
            <CardDescription>Per-frame latency and detection count from the live event stream.</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ top: 10, right: 12, left: -8, bottom: 0 }}>
                  <defs>
                    <linearGradient id="latencyFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="hsl(var(--primary))" stopOpacity={0.5} />
                      <stop offset="100%" stopColor="hsl(var(--primary))" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="detsFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#ec4899" stopOpacity={0.5} />
                      <stop offset="100%" stopColor="#ec4899" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis dataKey="idx" stroke="hsl(var(--muted-foreground))" fontSize={11} />
                  <YAxis yAxisId="left" stroke="hsl(var(--muted-foreground))" fontSize={11} />
                  <YAxis yAxisId="right" orientation="right" stroke="hsl(var(--muted-foreground))" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      background: "hsl(var(--card))",
                      borderRadius: 6,
                      border: "1px solid hsl(var(--border))",
                      fontSize: 12,
                    }}
                  />
                  <Area
                    yAxisId="left"
                    type="monotone"
                    dataKey="latency"
                    stroke="hsl(var(--primary))"
                    strokeWidth={2}
                    fill="url(#latencyFill)"
                    name="Latency (ms)"
                  />
                  <Area
                    yAxisId="right"
                    type="monotone"
                    dataKey="detections"
                    stroke="#ec4899"
                    strokeWidth={2}
                    fill="url(#detsFill)"
                    name="Detections"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Recent detections</CardTitle>
            <CardDescription>Most recent frames from the inference stream.</CardDescription>
          </CardHeader>
          <CardContent>
            {recent.length === 0 ? (
              <div className="flex h-72 items-center justify-center text-sm text-muted-foreground">
                <Layers3 className="mr-2 h-4 w-4" />
                Waiting for events…
              </div>
            ) : (
              <ul className="divide-y">
                {recent.map((e, i) => (
                  <li key={i} className="flex items-start justify-between gap-3 py-2.5">
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium">
                        {e.event?.imageId ?? "(unnamed)"}
                      </p>
                      <p className="truncate text-xs text-muted-foreground">
                        {e.event?.camId ?? "—"} ·{" "}
                        {(e.event?.classes ?? []).join(", ") || "no defects"}
                      </p>
                    </div>
                    <div className="flex flex-col items-end">
                      <Badge
                        variant={(e.event?.n_detections ?? 0) > 0 ? "destructive" : "success"}
                      >
                        {e.event?.n_detections ?? 0}
                      </Badge>
                      <span className="mt-1 text-[10px] text-muted-foreground">
                        {(e.event?.latency_ms ?? 0).toFixed(0)}ms
                      </span>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>
    </Layout>
  );
}
