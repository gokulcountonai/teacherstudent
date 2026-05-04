import { useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Check,
  Download,
  FileUp,
  Layers,
  Loader2,
  Trash2,
} from "lucide-react";

import { Layout } from "@/components/Layout";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/Card";
import { Button } from "@/components/ui/Button";
import { Input, Label } from "@/components/ui/Input";
import { Badge } from "@/components/ui/Badge";
import { api, type ModelEntry } from "@/lib/api";
import { timestampShort } from "@/lib/utils";

export function Models() {
  const qc = useQueryClient();
  const { data: models } = useQuery({
    queryKey: ["models"],
    queryFn: api.listModels,
    refetchInterval: 5000,
  });

  const fileRef = useRef<HTMLInputElement>(null);
  const [kind, setKind] = useState<"student" | "classifier" | "teacher">("classifier");
  const [activate, setActivate] = useState(true);
  const [file, setFile] = useState<File | null>(null);

  const upload = useMutation({
    mutationFn: () => {
      if (!file) throw new Error("no file");
      return api.uploadModel(kind, file, activate);
    },
    onSuccess: () => {
      setFile(null);
      if (fileRef.current) fileRef.current.value = "";
      qc.invalidateQueries({ queryKey: ["models"] });
    },
  });

  const activateMut = useMutation({
    mutationFn: (id: string) => api.activateModel(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["models"] }),
  });

  const remove = useMutation({
    mutationFn: (id: string) => api.deleteModel(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["models"] }),
  });

  const grouped: Record<string, ModelEntry[]> = {};
  for (const m of models ?? []) {
    if (!grouped[m.kind]) grouped[m.kind] = [];
    grouped[m.kind].push(m);
  }

  return (
    <Layout
      title="Model registry"
      subtitle="Versioned weights · activate to swap into the live engine"
    >
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-2">
          {(["teacher", "student", "classifier"] as const).map((k) => (
            <Card key={k}>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 capitalize">
                  <Layers className="h-4 w-4 text-muted-foreground" />
                  {k}
                </CardTitle>
                <CardDescription>
                  {grouped[k]?.length ?? 0} entries · the active one is loaded by the engine on reload.
                </CardDescription>
              </CardHeader>
              <CardContent>
                {!grouped[k] || grouped[k].length === 0 ? (
                  <div className="rounded-md border bg-muted/30 p-3 text-sm text-muted-foreground">
                    No {k} weights registered.
                  </div>
                ) : (
                  <ul className="space-y-2">
                    {grouped[k].map((m) => (
                      <li
                        key={m.id}
                        className="flex flex-wrap items-center justify-between gap-3 rounded-md border bg-card p-3"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs">{m.id}</span>
                            {m.active && (
                              <Badge variant="success">
                                <Check className="mr-1 h-3 w-3" /> active
                              </Badge>
                            )}
                            {m.job_id && (
                              <Badge variant="outline">job {m.job_id}</Badge>
                            )}
                          </div>
                          <div className="text-xs text-muted-foreground">
                            created {timestampShort(m.created_at)}
                          </div>
                          <div className="truncate font-mono text-[11px] text-muted-foreground">
                            {m.path}
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={m.active || activateMut.isPending}
                            onClick={() => activateMut.mutate(m.id)}
                          >
                            <Download className="h-4 w-4" />
                            {m.active ? "Active" : "Activate"}
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            onClick={() => remove.mutate(m.id)}
                            aria-label="Delete"
                          >
                            <Trash2 className="h-4 w-4 text-destructive" />
                          </Button>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </CardContent>
            </Card>
          ))}
        </div>

        <Card className="self-start">
          <CardHeader>
            <CardTitle>Upload weights</CardTitle>
            <CardDescription>PyTorch state_dict .pt / .pth files.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-1">
              <Label>Kind</Label>
              <select
                value={kind}
                onChange={(e) => setKind(e.target.value as any)}
                className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 py-1 text-sm"
              >
                <option value="classifier">classifier</option>
                <option value="student">student</option>
                <option value="teacher">teacher</option>
              </select>
            </div>
            <div className="space-y-1">
              <Label>File</Label>
              <Input
                ref={fileRef}
                type="file"
                accept=".pt,.pth"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </div>
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={activate}
                onChange={(e) => setActivate(e.target.checked)}
                className="h-4 w-4 rounded border-border"
              />
              Activate immediately
            </label>
            {upload.isError && (
              <Badge variant="destructive" className="w-full justify-center py-1">
                {(upload.error as Error).message}
              </Badge>
            )}
            <Button onClick={() => upload.mutate()} disabled={!file || upload.isPending} className="w-full">
              {upload.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
              Upload
            </Button>
          </CardContent>
        </Card>
      </div>
    </Layout>
  );
}
