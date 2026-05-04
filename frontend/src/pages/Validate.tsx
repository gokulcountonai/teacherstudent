import { useMemo, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Image as ImageIcon, Loader2, Upload, Zap } from "lucide-react";

import { Layout } from "@/components/Layout";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Badge } from "@/components/ui/Badge";
import { DetectionCanvas } from "@/components/DetectionCanvas";
import { api, type InferenceResult } from "@/lib/api";

export function Validate() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [returnHeatmap, setReturnHeatmap] = useState(true);
  const [result, setResult] = useState<InferenceResult | null>(null);

  const previewUrl = useMemo(
    () => (file ? URL.createObjectURL(file) : null),
    [file],
  );

  const mutation = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error("no file");
      return api.inferSingle(file, returnHeatmap);
    },
    onSuccess: (r) => setResult(r),
  });

  const onSelect = (f: File | null) => {
    setFile(f);
    setResult(null);
  };

  const onDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const f = e.dataTransfer.files?.[0];
    if (f) onSelect(f);
  };

  return (
    <Layout
      title="Single-image validation"
      subtitle="Upload an image and run the full detection pipeline."
    >
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Left column: upload + result preview */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Image</CardTitle>
            <CardDescription>JPEG / PNG / BMP / WebP. Max ~20MB.</CardDescription>
          </CardHeader>
          <CardContent>
            {!file && (
              <div
                className="grid place-items-center rounded-lg border-2 border-dashed border-border bg-muted/30 p-12 text-center transition hover:bg-muted/50"
                onDragOver={(e) => e.preventDefault()}
                onDrop={onDrop}
              >
                <ImageIcon className="mb-3 h-10 w-10 text-muted-foreground" />
                <p className="mb-1 text-sm font-medium">Drop an image here, or click to browse</p>
                <p className="text-xs text-muted-foreground">
                  We&apos;ll run the anomaly detector + classifier and overlay the bboxes.
                </p>
                <Button className="mt-4" onClick={() => fileInputRef.current?.click()}>
                  <Upload className="mr-1 h-4 w-4" /> Choose file
                </Button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => onSelect(e.target.files?.[0] ?? null)}
                />
              </div>
            )}

            {file && previewUrl && (
              <div className="space-y-3">
                <DetectionCanvas
                  imageUrl={previewUrl}
                  detections={result?.detections ?? []}
                  heatmapB64={result?.anomaly_map_b64}
                />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-sm text-muted-foreground">
                    <span className="truncate font-mono">{file.name}</span>
                    <span>·</span>
                    <span>{(file.size / 1024).toFixed(0)} KB</span>
                  </div>
                  <div className="flex gap-2">
                    <Button variant="outline" size="sm" onClick={() => onSelect(null)}>
                      Clear
                    </Button>
                    <Button
                      onClick={() => mutation.mutate()}
                      disabled={mutation.isPending}
                      size="sm"
                    >
                      {mutation.isPending ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Zap className="h-4 w-4" />
                      )}
                      Run inference
                    </Button>
                  </div>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Right column: results */}
        <Card>
          <CardHeader>
            <CardTitle>Results</CardTitle>
            <CardDescription>Detections returned by the model.</CardDescription>
          </CardHeader>
          <CardContent>
            <label className="mb-3 flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={returnHeatmap}
                onChange={(e) => setReturnHeatmap(e.target.checked)}
                className="h-4 w-4 rounded border-border"
              />
              Request anomaly heatmap
            </label>

            {mutation.isError && (
              <Badge variant="destructive" className="mb-3 w-full justify-center py-1">
                {(mutation.error as Error).message}
              </Badge>
            )}

            {!result && !mutation.isPending && (
              <div className="rounded-md border bg-muted/30 p-4 text-center text-sm text-muted-foreground">
                Upload an image and click <span className="font-medium">Run inference</span>.
              </div>
            )}

            {result && (
              <div className="space-y-4">
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div>
                    <dt className="text-xs text-muted-foreground">Detections</dt>
                    <dd className="font-mono text-base">{result.n_detections}</dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">Latency</dt>
                    <dd className="font-mono text-base">{result.latency_ms.toFixed(1)} ms</dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">Resolution</dt>
                    <dd className="font-mono text-base">
                      {result.width}×{result.height}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">Image ID</dt>
                    <dd className="truncate font-mono text-xs">{result.image_id}</dd>
                  </div>
                </dl>
                <div>
                  <h4 className="mb-2 text-xs font-medium uppercase tracking-wide text-muted-foreground">
                    Per-detection
                  </h4>
                  <ul className="space-y-1.5 max-h-72 overflow-auto pr-1">
                    {result.detections.map((d, i) => (
                      <li key={i} className="rounded-md border bg-card p-2.5 text-sm">
                        <div className="flex items-center justify-between">
                          <span className="font-medium capitalize">{d.class}</span>
                          <Badge variant="outline">
                            {Math.round(d.class_confidence * 100)}%
                          </Badge>
                        </div>
                        <div className="mt-1 font-mono text-xs text-muted-foreground">
                          score {d.score.toFixed(3)} · bbox [{d.bbox.join(", ")}]
                        </div>
                      </li>
                    ))}
                    {result.detections.length === 0 && (
                      <li className="text-sm text-muted-foreground">No defects detected.</li>
                    )}
                  </ul>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </Layout>
  );
}
