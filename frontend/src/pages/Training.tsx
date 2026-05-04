import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  CircleStop,
  Database,
  FileUp,
  Layers,
  Loader2,
  Play,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Layout } from "@/components/Layout";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Input, Label } from "@/components/ui/Input";
import { Badge } from "@/components/ui/Badge";
import { api, type DatasetSummary, type JobSummary } from "@/lib/api";
import { useWebSocket } from "@/lib/ws";
import { cn, formatDuration, timestampShort } from "@/lib/utils";

type Tab = "datasets" | "new" | "jobs";

export function Training() {
  const [tab, setTab] = useState<Tab>("jobs");
  const [selectedJob, setSelectedJob] = useState<string | null>(null);

  return (
    <Layout title="Training" subtitle="Datasets · jobs · live progress">
      <div className="mb-4 flex flex-wrap gap-2">
        <TabButton active={tab === "datasets"} onClick={() => setTab("datasets")}>
          <Database className="h-4 w-4" /> Datasets
        </TabButton>
        <TabButton active={tab === "new"} onClick={() => setTab("new")}>
          <Play className="h-4 w-4" /> New job
        </TabButton>
        <TabButton active={tab === "jobs"} onClick={() => setTab("jobs")}>
          <Layers className="h-4 w-4" /> Jobs
        </TabButton>
      </div>

      {tab === "datasets" && <DatasetsTab />}
      {tab === "new" && <NewJobTab onSubmitted={() => setTab("jobs")} />}
      {tab === "jobs" && (
        <JobsTab selected={selectedJob} setSelected={setSelectedJob} />
      )}
    </Layout>
  );
}

function TabButton({
  active,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { active: boolean }) {
  return (
    <button
      {...props}
      className={cn(
        "inline-flex items-center gap-2 rounded-md border px-3.5 py-2 text-sm font-medium transition-colors",
        active
          ? "border-primary bg-primary/10 text-primary"
          : "border-border text-muted-foreground hover:bg-accent hover:text-foreground",
      )}
    />
  );
}

// ============================================================ Datasets ====
function DatasetsTab() {
  const qc = useQueryClient();
  const { data: datasets, isLoading } = useQuery({
    queryKey: ["datasets"],
    queryFn: api.listDatasets,
    refetchInterval: 10_000,
  });

  const fileRef = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<"student" | "classifier">("classifier");
  const [file, setFile] = useState<File | null>(null);

  const upload = useMutation({
    mutationFn: () => {
      if (!file) throw new Error("no file");
      if (!name) throw new Error("dataset name required");
      return api.uploadDataset(name, kind, file);
    },
    onSuccess: () => {
      setName("");
      setFile(null);
      if (fileRef.current) fileRef.current.value = "";
      qc.invalidateQueries({ queryKey: ["datasets"] });
    },
  });

  const remove = useMutation({
    mutationFn: (n: string) => api.deleteDataset(n),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["datasets"] }),
  });

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
      <Card className="lg:col-span-2">
        <CardHeader>
          <CardTitle>Existing datasets</CardTitle>
          <CardDescription>
            Stored under <code className="font-mono">data/datasets/&lt;name&gt;</code>.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {isLoading && (
            <div className="flex items-center justify-center py-8 text-sm text-muted-foreground">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading…
            </div>
          )}
          {datasets && datasets.length === 0 && (
            <div className="rounded-md border bg-muted/30 p-4 text-sm text-muted-foreground">
              No datasets yet. Upload one on the right →
            </div>
          )}
          <ul className="space-y-2">
            {(datasets ?? []).map((d: DatasetSummary) => (
              <li
                key={d.name}
                className="flex items-center justify-between rounded-md border bg-card p-3"
              >
                <div className="min-w-0">
                  <p className="font-medium">{d.name}</p>
                  <p className="text-xs text-muted-foreground">
                    {d.n_files} images
                    {d.classes.length > 0 && ` · classes: ${d.classes.join(", ")}`}
                  </p>
                  <p className="truncate font-mono text-[11px] text-muted-foreground">{d.path}</p>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => remove.mutate(d.name)}
                  aria-label={`Delete ${d.name}`}
                >
                  <Trash2 className="h-4 w-4 text-destructive" />
                </Button>
              </li>
            ))}
          </ul>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Upload dataset (.zip)</CardTitle>
          <CardDescription>
            For <span className="font-mono">student</span>: a flat folder of defect-free images.
            <br />
            For <span className="font-mono">classifier</span>: one subfolder per class.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="space-y-1">
            <Label>Name</Label>
            <Input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="my_classifier_v1"
            />
          </div>
          <div className="space-y-1">
            <Label>Kind</Label>
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value as "student" | "classifier")}
              className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 py-1 text-sm"
            >
              <option value="classifier">classifier</option>
              <option value="student">student</option>
            </select>
          </div>
          <div className="space-y-1">
            <Label>Zip file</Label>
            <Input
              ref={fileRef}
              type="file"
              accept=".zip"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </div>
          {upload.isError && (
            <Badge variant="destructive" className="w-full justify-center py-1">
              {(upload.error as Error).message}
            </Badge>
          )}
          {upload.isSuccess && (
            <Badge variant="success" className="w-full justify-center py-1">
              Uploaded {upload.data.n_files} files
            </Badge>
          )}
          <Button onClick={() => upload.mutate()} disabled={!file || upload.isPending} className="w-full">
            {upload.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
            Upload
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}

// ============================================================ New job =====
function NewJobTab({ onSubmitted }: { onSubmitted: () => void }) {
  const { data: datasets } = useQuery({
    queryKey: ["datasets"],
    queryFn: api.listDatasets,
  });
  const [kind, setKind] = useState<"student" | "classifier">("classifier");
  const [datasetPath, setDatasetPath] = useState<string>("");
  const [epochs, setEpochs] = useState(15);
  const [batchSize, setBatchSize] = useState(64);
  const [lr, setLr] = useState(0.001);
  const [imageSize, setImageSize] = useState(64);

  useEffect(() => {
    setImageSize(kind === "student" ? 256 : 64);
    setBatchSize(kind === "student" ? 16 : 64);
    setEpochs(kind === "student" ? 10 : 15);
  }, [kind]);

  const submit = useMutation({
    mutationFn: () => {
      const body = {
        dataset_dir: datasetPath,
        epochs,
        batch_size: batchSize,
        lr,
        image_size: imageSize,
      };
      return kind === "student" ? api.trainStudent(body) : api.trainClassifier(body);
    },
    onSuccess: () => onSubmitted(),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Submit a new training job</CardTitle>
        <CardDescription>
          Jobs run in-process on the API server. Watch progress on the Jobs tab.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="space-y-1">
            <Label>Job kind</Label>
            <select
              value={kind}
              onChange={(e) => setKind(e.target.value as "student" | "classifier")}
              className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 py-1 text-sm"
            >
              <option value="classifier">Patch classifier (5-class)</option>
              <option value="student">Anomaly student (distillation)</option>
            </select>
          </div>
          <div className="space-y-1">
            <Label>Dataset</Label>
            <select
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 py-1 text-sm"
            >
              <option value="">— choose a dataset —</option>
              {(datasets ?? []).map((d: DatasetSummary) => (
                <option key={d.name} value={d.path}>
                  {d.name} ({d.n_files} files)
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1">
            <Label>Epochs</Label>
            <Input type="number" min={1} value={epochs} onChange={(e) => setEpochs(+e.target.value)} />
          </div>
          <div className="space-y-1">
            <Label>Batch size</Label>
            <Input
              type="number"
              min={1}
              value={batchSize}
              onChange={(e) => setBatchSize(+e.target.value)}
            />
          </div>
          <div className="space-y-1">
            <Label>Learning rate</Label>
            <Input
              type="number"
              step="0.0001"
              value={lr}
              onChange={(e) => setLr(+e.target.value)}
            />
          </div>
          <div className="space-y-1">
            <Label>Image size</Label>
            <Input
              type="number"
              min={32}
              value={imageSize}
              onChange={(e) => setImageSize(+e.target.value)}
            />
          </div>
        </div>
        {submit.isError && (
          <Badge variant="destructive" className="mt-4">
            {(submit.error as Error).message}
          </Badge>
        )}
        <div className="mt-6 flex justify-end">
          <Button onClick={() => submit.mutate()} disabled={!datasetPath || submit.isPending}>
            {submit.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            Start training
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

// ============================================================ Jobs ========
function JobsTab({
  selected,
  setSelected,
}: {
  selected: string | null;
  setSelected: (id: string | null) => void;
}) {
  const { data: jobs } = useQuery({
    queryKey: ["jobs"],
    queryFn: api.listJobs,
    refetchInterval: 3000,
  });

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
      <Card className="lg:col-span-1">
        <CardHeader>
          <CardTitle>Jobs</CardTitle>
          <CardDescription>Click a job to inspect its events.</CardDescription>
        </CardHeader>
        <CardContent>
          {!jobs && (
            <div className="text-sm text-muted-foreground">Loading…</div>
          )}
          {jobs && jobs.length === 0 && (
            <div className="text-sm text-muted-foreground">No jobs submitted yet.</div>
          )}
          <ul className="space-y-2">
            {(jobs ?? []).map((j) => (
              <li key={j.id}>
                <button
                  onClick={() => setSelected(j.id)}
                  className={cn(
                    "w-full rounded-md border bg-card p-3 text-left transition-colors hover:bg-accent",
                    selected === j.id && "border-primary bg-primary/5",
                  )}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs text-muted-foreground">{j.id}</span>
                    <StatusBadge status={j.status} />
                  </div>
                  <div className="mt-1 flex items-center justify-between">
                    <span className="text-sm font-medium capitalize">{j.kind}</span>
                    <span className="text-[11px] text-muted-foreground">
                      {timestampShort(j.created_at)}
                    </span>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        </CardContent>
      </Card>

      <div className="lg:col-span-2">
        {selected ? (
          <JobDetail jobId={selected} />
        ) : (
          <Card>
            <CardContent className="grid place-items-center py-16 text-sm text-muted-foreground">
              Select a job to see its progress and live logs.
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}

function StatusBadge({ status }: { status: JobSummary["status"] }) {
  switch (status) {
    case "running":
      return (
        <Badge variant="default">
          <Loader2 className="mr-1 h-3 w-3 animate-spin" />
          running
        </Badge>
      );
    case "succeeded":
      return (
        <Badge variant="success">
          <CheckCircle2 className="mr-1 h-3 w-3" />
          succeeded
        </Badge>
      );
    case "failed":
      return (
        <Badge variant="destructive">
          <XCircle className="mr-1 h-3 w-3" />
          failed
        </Badge>
      );
    case "cancelled":
      return <Badge variant="warning">cancelled</Badge>;
    default:
      return <Badge variant="secondary">{status}</Badge>;
  }
}

function JobDetail({ jobId }: { jobId: string }) {
  const { data: job } = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api.getJob(jobId),
    refetchInterval: 4000,
  });

  const { connected, events } = useWebSocket<any>(`/api/ws/training/${jobId}`, 1000);

  // Merge polled events with live events; events have a `ts`
  const merged = useMemo(() => {
    const all = [...(job?.events ?? []), ...events];
    const seen = new Set<string>();
    const dedup: any[] = [];
    for (const ev of all) {
      const k = `${ev.ts}-${ev.type ?? ""}-${ev.epoch ?? ""}-${ev.step ?? ""}`;
      if (seen.has(k)) continue;
      seen.add(k);
      dedup.push(ev);
    }
    return dedup;
  }, [job?.events, events]);

  const lossSeries = useMemo(() => {
    return merged
      .filter((e) => e.type === "step" || e.type === "epoch_end")
      .map((e, i) => ({
        i,
        loss: e.loss ?? e.train_loss ?? null,
        val: e.val_accuracy ?? null,
      }))
      .filter((p) => p.loss !== null || p.val !== null);
  }, [merged]);

  const cancel = useMutation({ mutationFn: () => api.cancelJob(jobId) });

  if (!job) return null;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="flex flex-row items-start justify-between">
          <div>
            <CardTitle className="font-mono">{job.id}</CardTitle>
            <CardDescription>
              {job.kind} · created {timestampShort(job.created_at)}
              {job.started_at && job.finished_at && (
                <> · ran {formatDuration(job.finished_at - job.started_at)}</>
              )}
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <Badge variant={connected ? "success" : "warning"}>
              <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-current" />
              {connected ? "live" : "polling"}
            </Badge>
            <StatusBadge status={job.status} />
            {job.status === "running" && (
              <Button variant="destructive" size="sm" onClick={() => cancel.mutate()}>
                <CircleStop className="h-4 w-4" /> Cancel
              </Button>
            )}
          </div>
        </CardHeader>
        <CardContent>
          <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <div>
              <dt className="text-xs text-muted-foreground">Dataset</dt>
              <dd className="truncate font-mono text-xs">{job.dataset_dir}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Output</dt>
              <dd className="truncate font-mono text-xs">{job.output_path}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Epochs</dt>
              <dd className="font-mono">{(job.params as any)?.epochs ?? "—"}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Batch size</dt>
              <dd className="font-mono">{(job.params as any)?.batch_size ?? "—"}</dd>
            </div>
          </dl>
          {job.error && (
            <Badge variant="destructive" className="mt-3">
              {job.error}
            </Badge>
          )}
        </CardContent>
      </Card>

      {lossSeries.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Training curves</CardTitle>
            <CardDescription>Loss and validation accuracy across steps.</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={lossSeries} margin={{ top: 10, right: 12, left: -8, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis dataKey="i" stroke="hsl(var(--muted-foreground))" fontSize={11} />
                  <YAxis yAxisId="left" stroke="hsl(var(--muted-foreground))" fontSize={11} />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    domain={[0, 1]}
                    stroke="hsl(var(--muted-foreground))"
                    fontSize={11}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "hsl(var(--card))",
                      borderRadius: 6,
                      border: "1px solid hsl(var(--border))",
                      fontSize: 12,
                    }}
                  />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="loss"
                    stroke="hsl(var(--primary))"
                    strokeWidth={2}
                    dot={false}
                    name="Loss"
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="val"
                    stroke="#10b981"
                    strokeWidth={2}
                    dot={false}
                    name="Val accuracy"
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Events</CardTitle>
          <CardDescription>Streaming log from the training process.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="max-h-96 overflow-auto rounded-md border bg-muted/30 p-3 font-mono text-xs">
            {merged.length === 0 && <div className="text-muted-foreground">No events yet…</div>}
            {merged
              .slice()
              .reverse()
              .map((ev, i) => (
                <div key={i} className="py-0.5">
                  <span className="text-muted-foreground">[{timestampShort(ev.ts ?? 0)}]</span>{" "}
                  <span className={cn(eventColor(ev.type))}>{ev.type ?? "?"}</span>
                  {ev.type === "step" && (
                    <>
                      {" "}
                      epoch {ev.epoch}/{ev.total_epochs ?? "?"} step {ev.step}/{ev.total_steps} · loss {Number(ev.loss).toFixed(4)} · lr {Number(ev.lr).toExponential(2)}
                    </>
                  )}
                  {ev.type === "epoch_end" && (
                    <>
                      {" "}
                      epoch {ev.epoch} done · loss {Number(ev.loss ?? ev.train_loss).toFixed(4)}
                      {ev.val_accuracy !== undefined && <> · val_acc {(ev.val_accuracy * 100).toFixed(2)}%</>}
                    </>
                  )}
                  {ev.type === "start" && (
                    <>
                      {" "}
                      task={ev.task} epochs={ev.epochs} steps/epoch={ev.steps_per_epoch} device={ev.device}
                    </>
                  )}
                  {ev.type === "registered" && (
                    <>
                      {" "}
                      → registered as model {ev.model_id}
                    </>
                  )}
                  {ev.type === "error" && <> {ev.error}</>}
                  {ev.type === "final" && <> status={ev.status}</>}
                </div>
              ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function eventColor(type: string): string {
  switch (type) {
    case "error":
      return "text-destructive";
    case "epoch_end":
      return "text-cyan-500";
    case "registered":
      return "text-success";
    case "final":
      return "text-primary";
    case "start":
      return "text-fuchsia-500";
    default:
      return "text-foreground";
  }
}
