import { useEffect, useMemo, useState } from "react";
import { CheckCircle2, Download, Loader2, ShieldCheck } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { api, type EvaluationRecord, type ModelInfo } from "@/lib/api";
import { formatMetric } from "@/lib/utils";

export function PerformancePage() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [activeEval, setActiveEval] = useState<EvaluationRecord | null>(null);
  const [searchId, setSearchId] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [confirmation, setConfirmation] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getModelInfo().then(setModelInfo).catch(() => {});
    api
      .getEvaluations()
      .then((res) => {
        const testRuns = res.evaluations.filter((e) => e.split === "test");
        if (testRuns.length > 0) {
          setActiveEval(testRuns[0]);
        } else if (res.evaluations.length > 0) {
          setActiveEval(res.evaluations[0]);
        }
      })
      .catch(() => {});
  }, []);

  const handleRunTestEval = async () => {
    if (!modelInfo?.model_ready || !modelInfo.checkpoint_path) {
      setError("Trained checkpoint models/best_model.pth is missing. Train the model first.");
      return;
    }
    setLoading(true);
    setError(null);
    setConfirmation(null);
    try {
      const rec = await api.runEvaluation({
        checkpoint_path: modelInfo.checkpoint_path,
        split: "test",
        threshold: 0.5,
      });
      setActiveEval(rec);
      setConfirmation(
        `Verified on ${rec.summary.num_images} unseen test images: Dice ${formatMetric(
          rec.summary.dice_mean
        )}, IoU ${formatMetric(rec.summary.iou_mean)}.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Test evaluation failed.");
    } finally {
      setLoading(false);
    }
  };

  const histogramData = useMemo(() => {
    if (!activeEval?.per_image?.length) return [];
    const bins = Array.from({ length: 10 }, (_, idx) => ({
      range: `${(idx * 0.1).toFixed(1)}-${((idx + 1) * 0.1).toFixed(1)}`,
      count: 0,
    }));
    for (const row of activeEval.per_image) {
      const idx = Math.min(9, Math.max(0, Math.floor(row.dice * 10)));
      bins[idx].count += 1;
    }
    return bins;
  }, [activeEval]);

  const filteredRows = useMemo(() => {
    if (!activeEval?.per_image) return [];
    const q = searchId.trim().toLowerCase();
    if (!q) return activeEval.per_image;
    return activeEval.per_image.filter((r) => r.id.toLowerCase().includes(q));
  }, [activeEval, searchId]);

  const summary = activeEval?.summary;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#1D1D1F]">Performance</h1>
          <p className="mt-1 text-sm text-[#6E6E73]">
            Final verified metrics of the trained U-Net + PM Dice model on the unseen Kvasir-SEG test dataset.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {activeEval && (
            <a href={activeEval.csv_url} download>
              <Button variant="secondary" size="sm">
                <Download className="h-3.5 w-3.5" />
                Export Test CSV
              </Button>
            </a>
          )}
          <Button
            variant="primary"
            size="sm"
            onClick={handleRunTestEval}
            disabled={loading || !modelInfo?.model_ready}
          >
            {loading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Evaluating Test Set...
              </>
            ) : (
              "Run Test Evaluation"
            )}
          </Button>
        </div>
      </div>

      {/* Clear distinction between Validation vs Unseen Test */}
      <Card>
        <CardContent className="py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1 text-xs text-[#424245]">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-[#1B6E35]" />
              <span className="font-semibold text-[#1D1D1F]">
                Held-Out Test Evaluation (150 Unseen Images)
              </span>
            </div>
            <p className="text-[#6E6E73]">
              Validation Dice during training (150 validation images):{" "}
              <strong className="text-[#1D1D1F] tabular-nums">
                {formatMetric(modelInfo?.val_dice)}
              </strong>{" "}
              · Checkpoint: <code>{modelInfo?.checkpoint_path || "models/best_model.pth"}</code>
            </p>
          </div>
          {summary && (
            <Badge variant="accent">
              Unseen {summary.split.toUpperCase()} Split · {summary.num_images} images
            </Badge>
          )}
        </CardContent>
      </Card>

      {error && (
        <div className="rounded-lg border border-[#F6D0CD] bg-[#FEF3F2] px-3.5 py-2.5 text-xs text-[#B42318]">
          {error}
        </div>
      )}

      {confirmation && !error && (
        <div className="rounded-lg border border-[#CDE7D4] bg-[#F2F9F4] px-3.5 py-2.5 flex items-center gap-2 text-xs text-[#1B6E35]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{confirmation}</span>
        </div>
      )}

      {!summary ? (
        <Card>
          <CardContent className="py-10 text-center text-xs text-[#6E6E73]">
            No test evaluation recorded yet. Click <strong>Run Test Evaluation</strong> above.
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: "Test Dice", mean: summary.dice_mean, std: summary.dice_std },
              { label: "Test IoU", mean: summary.iou_mean, std: summary.iou_std },
              { label: "Precision", mean: summary.precision_mean, std: summary.precision_std },
              { label: "Recall", mean: summary.recall_mean, std: summary.recall_std },
            ].map((m) => (
              <Card key={m.label}>
                <CardContent className="py-4">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                    {m.label}
                  </div>
                  <div className="mt-1 text-2xl font-semibold tabular-nums text-[#1D1D1F]">
                    {formatMetric(m.mean)}
                  </div>
                  <div className="text-xs tabular-nums text-[#6E6E73]">
                    SD ± {formatMetric(m.std)}
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Test Dice Score Distribution</CardTitle>
              <CardDescription>
                Distribution across all {summary.num_images} unseen test images.
              </CardDescription>
            </CardHeader>
            <CardContent className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histogramData}>
                  <CartesianGrid stroke="#EFEFF4" strokeDasharray="3 3" />
                  <XAxis dataKey="range" tick={{ fontSize: 11, fill: "#6E6E73" }} />
                  <YAxis tick={{ fontSize: 11, fill: "#6E6E73" }} width={40} />
                  <Tooltip />
                  <Bar dataKey="count" name="Test Images" fill="#0071E3" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-row items-center justify-between gap-4">
              <CardTitle>Per-Image Test Results ({filteredRows.length})</CardTitle>
              <Input
                placeholder="Filter by image ID..."
                value={searchId}
                onChange={(e) => setSearchId(e.target.value)}
                className="max-w-xs h-8 text-xs"
              />
            </CardHeader>
            <CardContent>
              <div className="max-h-96 overflow-auto rounded-lg border border-[#E5E5EA]">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-[#FAFAFC] border-b border-[#E5E5EA] text-[#6E6E73]">
                    <tr>
                      <th className="px-3 py-2.5 font-medium">Image ID</th>
                      <th className="px-3 py-2.5 font-medium">Resolution</th>
                      <th className="px-3 py-2.5 font-medium text-right">Dice</th>
                      <th className="px-3 py-2.5 font-medium text-right">IoU</th>
                      <th className="px-3 py-2.5 font-medium text-right">Precision</th>
                      <th className="px-3 py-2.5 font-medium text-right">Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F0F0F3] tabular-nums">
                    {filteredRows.map((r) => (
                      <tr key={r.id} className="hover:bg-[#FAFAFC]">
                        <td className="px-3 py-2 font-medium text-[#1D1D1F]">{r.id}</td>
                        <td className="px-3 py-2 text-[#6E6E73]">
                          {r.width}×{r.height}
                        </td>
                        <td className="px-3 py-2 text-right font-medium">
                          {formatMetric(r.dice)}
                        </td>
                        <td className="px-3 py-2 text-right">{formatMetric(r.iou)}</td>
                        <td className="px-3 py-2 text-right">{formatMetric(r.precision)}</td>
                        <td className="px-3 py-2 text-right">{formatMetric(r.recall)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
