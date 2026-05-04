import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, Save } from "lucide-react";

import { Layout } from "@/components/Layout";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Input, Label } from "@/components/ui/Input";
import { Badge } from "@/components/ui/Badge";
import { api } from "@/lib/api";

export function SettingsPage() {
  const qc = useQueryClient();
  const { data: cfg } = useQuery({ queryKey: ["config"], queryFn: api.config });

  const [threshold, setThreshold] = useState<number>(0.6);
  const [minBoxArea, setMinBoxArea] = useState<number>(64);
  const [maxBoxes, setMaxBoxes] = useState<number>(32);

  useEffect(() => {
    if (cfg) {
      setThreshold(cfg.anomaly_threshold);
      setMinBoxArea(cfg.min_box_area);
      setMaxBoxes(cfg.max_boxes);
    }
  }, [cfg]);

  const save = useMutation({
    mutationFn: () =>
      api.patchConfig({
        anomaly_threshold: threshold,
        min_box_area: minBoxArea,
        max_boxes: maxBoxes,
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["config"] }),
  });

  return (
    <Layout title="Settings" subtitle="Runtime configuration of the inference engine">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Detection thresholds</CardTitle>
            <CardDescription>Hot-reloaded into the post-processor on save.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <Label>Anomaly threshold</Label>
                <span className="font-mono text-sm">{threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(+e.target.value)}
                className="w-full accent-primary"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1">
                <Label>Min box area (px²)</Label>
                <Input
                  type="number"
                  min={1}
                  value={minBoxArea}
                  onChange={(e) => setMinBoxArea(+e.target.value)}
                />
              </div>
              <div className="space-y-1">
                <Label>Max boxes per frame</Label>
                <Input
                  type="number"
                  min={1}
                  value={maxBoxes}
                  onChange={(e) => setMaxBoxes(+e.target.value)}
                />
              </div>
            </div>
            {save.isError && (
              <Badge variant="destructive" className="w-full justify-center py-1">
                {(save.error as Error).message}
              </Badge>
            )}
            {save.isSuccess && (
              <Badge variant="success" className="w-full justify-center py-1">
                Settings saved
              </Badge>
            )}
            <Button onClick={() => save.mutate()} disabled={save.isPending}>
              {save.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
              Save changes
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Runtime</CardTitle>
            <CardDescription>Read-only view of effective configuration.</CardDescription>
          </CardHeader>
          <CardContent>
            {cfg ? (
              <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm">
                <Field label="Device" value={cfg.device} />
                <Field label="Half precision" value={cfg.use_half ? "yes" : "no"} />
                <Field label="Input size" value={`${cfg.input_size} px`} />
                <Field label="Patch size" value={`${cfg.classifier_size} px`} />
                <Field label="Workers" value={cfg.num_workers} />
                <Field label="Redis host" value={`${cfg.redis_host}:${cfg.redis_port}`} />
                <Field label="Input channel" value={cfg.input_channel} />
                <Field label="Output channel" value={cfg.output_channel} />
                <div className="col-span-2">
                  <dt className="text-xs uppercase tracking-wide text-muted-foreground">Classes</dt>
                  <dd className="mt-1 flex flex-wrap gap-1">
                    {cfg.class_names.map((c) => (
                      <Badge key={c} variant="secondary">
                        {c}
                      </Badge>
                    ))}
                  </dd>
                </div>
              </dl>
            ) : (
              <div className="text-sm text-muted-foreground">Loading…</div>
            )}
          </CardContent>
        </Card>
      </div>
    </Layout>
  );
}

function Field({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs uppercase tracking-wide text-muted-foreground">{label}</dt>
      <dd className="font-mono text-sm">{value}</dd>
    </div>
  );
}
