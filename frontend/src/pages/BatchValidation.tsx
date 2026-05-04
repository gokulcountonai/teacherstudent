import { useMemo, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  CheckCircle2,
  Files,
  Loader2,
  XCircle,
  Zap,
} from "lucide-react";

import { Layout } from "@/components/Layout";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Badge } from "@/components/ui/Badge";
import { api, type BatchResult } from "@/lib/api";

export function BatchValidation() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [result, setResult] = useState<BatchResult | null>(null);

  const mutation = useMutation({
    mutationFn: () => api.inferBatch(files),
    onSuccess: (r) => setResult(r),
  });

  const summary = useMemo(() => {
    if (!result) return null;
    const ok = result.results.filter((r) => !r.error);
    const detsTotal = ok.reduce((acc, r) => acc + (r.n_detections ?? 0), 0);
    const latAvg =
      ok.length > 0
        ? ok.reduce((acc, r) => acc + (r.latency_ms ?? 0), 0) / ok.length
        : 0;
    const withDefect = ok.filter((r) => (r.n_detections ?? 0) > 0).length;
    return { detsTotal, latAvg, withDefect, ok: ok.length };
  }, [result]);

  return (
    <Layout
      title="Batch validation"
      subtitle="Upload many images at once and inspect aggregate results."
    >
      <Card>
        <CardHeader>
          <CardTitle>Files</CardTitle>
          <CardDescription>
            Select one or more images. We run them all through the pipeline and tabulate results.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex flex-col items-start gap-3 sm:flex-row sm:items-center">
            <Button
              variant="outline"
              onClick={() => fileInputRef.current?.click()}
            >
              <Files className="h-4 w-4" /> Choose files
            </Button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                const fs = Array.from(e.target.files ?? []);
                setFiles(fs);
                setResult(null);
              }}
            />
            <span className="text-sm text-muted-foreground">
              {files.length === 0 ? "No files selected" : `${files.length} file(s) selected`}
            </span>
            <div className="flex-1" />
            <Button
              onClick={() => mutation.mutate()}
              disabled={files.length === 0 || mutation.isPending}
            >
              {mutation.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Zap className="h-4 w-4" />}
              Run batch
            </Button>
          </div>
          {mutation.isError && (
            <Badge variant="destructive" className="mt-3">
              {(mutation.error as Error).message}
            </Badge>
          )}
        </CardContent>
      </Card>

      {summary && (
        <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-4">
          <SummaryCell label="Processed" value={summary.ok} />
          <SummaryCell label="With defects" value={summary.withDefect} />
          <SummaryCell label="Total detections" value={summary.detsTotal} />
          <SummaryCell label="Avg latency" value={`${summary.latAvg.toFixed(1)} ms`} />
        </div>
      )}

      {result && (
        <Card className="mt-4">
          <CardHeader>
            <CardTitle>Per-image results</CardTitle>
            <CardDescription>
              {result.n_total} images processed · {result.n_failed} decode failures.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="overflow-auto rounded-md border">
              <table className="w-full text-sm">
                <thead className="bg-muted/40 text-xs uppercase tracking-wide text-muted-foreground">
                  <tr>
                    <th className="p-3 text-left font-medium">Status</th>
                    <th className="p-3 text-left font-medium">Image</th>
                    <th className="p-3 text-right font-medium">Resolution</th>
                    <th className="p-3 text-right font-medium">Detections</th>
                    <th className="p-3 text-left font-medium">Classes</th>
                    <th className="p-3 text-right font-medium">Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {result.results.map((r, i) => (
                    <tr key={i} className="border-t hover:bg-accent/40">
                      <td className="p-3">
                        {r.error ? (
                          <XCircle className="h-4 w-4 text-destructive" />
                        ) : (
                          <CheckCircle2 className="h-4 w-4 text-success" />
                        )}
                      </td>
                      <td className="max-w-xs truncate p-3 font-mono text-xs">{r.image_id}</td>
                      <td className="p-3 text-right font-mono text-xs">
                        {r.width && r.height ? `${r.width}×${r.height}` : "—"}
                      </td>
                      <td className="p-3 text-right font-mono">
                        {r.error ? "—" : r.n_detections}
                      </td>
                      <td className="max-w-xs truncate p-3 text-xs">
                        {r.error ? r.error : (r.detections ?? []).map((d) => d.class).join(", ") || "—"}
                      </td>
                      <td className="p-3 text-right font-mono text-xs">
                        {r.error ? "—" : `${(r.latency_ms ?? 0).toFixed(0)} ms`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}
    </Layout>
  );
}

function SummaryCell({ label, value }: { label: string; value: string | number }) {
  return (
    <Card>
      <CardContent className="p-4">
        <p className="text-xs uppercase tracking-wide text-muted-foreground">{label}</p>
        <p className="mt-1 text-2xl font-semibold">{value}</p>
      </CardContent>
    </Card>
  );
}
