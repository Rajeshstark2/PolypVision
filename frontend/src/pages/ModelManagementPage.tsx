import React, { useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Loader2, Play, Square } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { api, type ModelInfo, type TrainingStatusResponse } from "@/lib/api";
import { formatMetric } from "@/lib/utils";

export function ModelManagementPage() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [epochs, setEpochs] = useState<number>(10);
  const [batchSize, setBatchSize] = useState<number>(8);
  const [learningRate, setLearningRate] = useState<number>(0.001);
  const [seed, setSeed] = useState<number>(42);
  const [resumeFromBest, setResumeFromBest] = useState<boolean>(true);

  const [jobId, setJobId] = useState<string | null>(null);
  const [statusData, setStatusData] = useState<TrainingStatusResponse | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadModelInfo = () => {
    api.getModelInfo().then(setModelInfo).catch(() => {});
  };

  const fetchStatus = async (targetId?: string | null) => {
    try {
      const s = await api.getTrainingStatus(targetId);
      setStatusData(s);
      if (s.job_id && !jobId) setJobId(s.job_id);
      if (s.status === "completed" || s.status === "cancelled") {
        loadModelInfo();
      }
    } catch {
      // ignore transient errors
    }
  };

  useEffect(() => {
    loadModelInfo();
    fetchStatus(null);
  }, []);

  useEffect(() => {
    const active = statusData?.status === "running" || statusData?.status === "cancelling";
    if (!active) return;
    const timer = window.setInterval(() => {
      fetchStatus(jobId ?? statusData?.job_id);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [statusData?.status, jobId]);

  const validationError = useMemo(() => {
    if (!Number.isFinite(epochs) || epochs < 1 || epochs > 200) {
      return "Epochs must be between 1 and 200.";
    }
    if (!Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 0.1) {
      return "Learning rate must be > 0 and <= 0.1 (recommended: 0.001 or 0.0005).";
    }
    return null;
  }, [epochs, learningRate]);

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    setFeedback(null);
    if (validationError) {
      setError(validationError);
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      const res = await api.startTraining({
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        seeds: [seed],
        resume_from_best: resumeFromBest && Boolean(modelInfo?.model_ready),
      });
      setJobId(res.job_id);
      setFeedback(`Training started (${res.experiment_name}).`);
      await fetchStatus(res.job_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start training.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    const id = jobId ?? statusData?.job_id;
    if (!id) return;
    setCancelling(true);
    setError(null);
    try {
      const res = await api.cancelTraining(id);
      setFeedback(res.message);
      await fetchStatus(id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to cancel training.");
    } finally {
      setCancelling(false);
    }
  };

  const isRunning = statusData?.status === "running" || statusData?.status === "cancelling";
  const history = statusData?.history ?? [];

  const hasInvalidMetrics = useMemo(() => {
    if (history.length === 0) return false;
    return history.some(
      (r) =>
        !Number.isFinite(r.train_loss) ||
        !Number.isFinite(r.val_loss) ||
        !Number.isFinite(r.val_dice)
    );
  }, [history]);

  const hasZeroDice =
    history.length > 0 &&
    (statusData?.best_val_dice === null ||
      statusData?.best_val_dice === undefined ||
      statusData.best_val_dice <= 0);

  const trainingFailed = statusData?.status === "failed" || hasInvalidMetrics;
  const completedHealthy =
    statusData?.status === "completed" && !trainingFailed && !hasZeroDice && history.length > 0;

  const epochProgress =
    statusData && statusData.total_epochs > 0
      ? Math.min(100, Math.round((statusData.current_epoch / statusData.total_epochs) * 100))
      : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#1D1D1F]">
            Model Management
          </h1>
          <p className="mt-1 text-sm text-[#6E6E73]">
            Configure, train, and inspect the PolypVision U-Net + PM Dice segmentation checkpoint.
          </p>
        </div>
        {modelInfo && (
          <Badge variant={modelInfo.model_ready ? "success" : "warning"}>
            {modelInfo.model_ready ? "Checkpoint Ready" : "No Checkpoint Saved"}
          </Badge>
        )}
      </div>

      {/* Single Model Overview */}
      {modelInfo && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Card>
            <CardContent className="py-3.5">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                Architecture
              </div>
              <div className="mt-1 text-sm font-semibold text-[#1D1D1F]">
                {modelInfo.architecture}
              </div>
              <div className="text-[11px] text-[#6E6E73] mt-0.5">
                {modelInfo.parameter_count
                  ? `${(modelInfo.parameter_count / 1e6).toFixed(2)}M parameters · ${modelInfo.image_size}×${modelInfo.image_size}`
                  : `${modelInfo.image_size}×${modelInfo.image_size}`}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="py-3.5">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                Loss &amp; Seed
              </div>
              <div className="mt-1 text-sm font-semibold text-[#1D1D1F]">PM Dice Loss</div>
              <div className="text-[11px] text-[#6E6E73] mt-0.5">
                gamma = 1.0 · Seed {modelInfo.seed}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="py-3.5">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                Dataset Splits
              </div>
              <div className="mt-1 text-sm font-semibold text-[#1D1D1F] tabular-nums">
                {modelInfo.dataset.name} ({modelInfo.dataset.valid_pairs})
              </div>
              <div className="text-[11px] text-[#6E6E73] mt-0.5 tabular-nums">
                Train {modelInfo.dataset.splits.train} / Val {modelInfo.dataset.splits.val} / Test{" "}
                {modelInfo.dataset.splits.test}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="py-3.5">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                Saved Checkpoint
              </div>
              <div className="mt-1 text-sm font-semibold text-[#1D1D1F] tabular-nums">
                {modelInfo.val_dice !== null
                  ? `Val Dice ${formatMetric(modelInfo.val_dice)}`
                  : "Not Trained"}
              </div>
              <div className="text-[11px] text-[#6E6E73] mt-0.5 truncate">
                {modelInfo.checkpoint_path || "models/best_model.pth"}
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Training Controls */}
      <Card>
        <CardHeader>
          <CardTitle>Training Pipeline Controls</CardTitle>
          <CardDescription>
            Trains U-Net with PM Dice Loss on the 700-image training split and selects the best checkpoint using the 150-image validation split.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleStart} noValidate className="space-y-4">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="space-y-1">
                <label className="text-xs font-medium text-[#1D1D1F]">Epochs</label>
                <Input
                  type="number"
                  min={1}
                  max={200}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  disabled={isRunning}
                />
                <p className="text-[11px] text-[#6E6E73]">Passes over training data.</p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-medium text-[#1D1D1F]">Batch Size</label>
                <Select
                  value={String(batchSize)}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  disabled={isRunning}
                >
                  <option value="4">4</option>
                  <option value="8">8</option>
                  <option value="16">16</option>
                </Select>
                <p className="text-[11px] text-[#6E6E73]">Images per gradient update.</p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-medium text-[#1D1D1F]">Learning Rate</label>
                <Input
                  type="number"
                  step="any"
                  min={0.00001}
                  max={0.1}
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  disabled={isRunning}
                />
                <p className="text-[11px] text-[#6E6E73]">Adam step size (0.001 / 0.0005).</p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-medium text-[#1D1D1F]">Random Seed</label>
                <Input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  disabled={isRunning}
                />
                <p className="text-[11px] text-[#6E6E73]">Fixed seed for reproducibility.</p>
              </div>
            </div>

            {modelInfo?.model_ready && (
              <label className="flex items-center gap-2 text-xs text-[#424245] cursor-pointer">
                <input
                  type="checkbox"
                  checked={resumeFromBest}
                  onChange={(e) => setResumeFromBest(e.target.checked)}
                  disabled={isRunning}
                  className="h-3.5 w-3.5 accent-[#0071E3]"
                />
                <span>
                  Continue training from existing best checkpoint weights (
                  <code className="font-mono text-[11px]">models/best_model.pth</code>)
                </span>
              </label>
            )}

            {validationError && !error && (
              <div className="rounded-lg border border-[#F3DEC0] bg-[#FFF9EC] px-3.5 py-2.5 text-xs text-[#8A5300]">
                {validationError}
              </div>
            )}

            {error && (
              <div className="rounded-lg border border-[#F6D0CD] bg-[#FEF3F2] px-3.5 py-2.5 text-xs text-[#B42318]">
                {error}
              </div>
            )}

            {feedback && !error && (
              <div className="rounded-lg border border-[#C7E0FA] bg-[#EEF5FD] px-3.5 py-2.5 text-xs text-[#005BBF]">
                {feedback}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Button
                type="submit"
                variant="primary"
                disabled={isRunning || submitting || validationError !== null}
              >
                {submitting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                {submitting ? "Starting..." : "Start Training"}
              </Button>
              <Button
                type="button"
                variant="danger"
                onClick={handleCancel}
                disabled={!isRunning || cancelling}
              >
                {cancelling ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Square className="h-3.5 w-3.5" />
                )}
                Stop Training
              </Button>
            </div>
          </form>
        </CardContent>
      </Card>

      {trainingFailed && (
        <div className="rounded-xl border border-[#F6D0CD] bg-[#FEF3F2] px-4 py-3 flex items-start gap-3 text-xs text-[#B42318]">
          <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">Training failed</div>
            <div className="mt-0.5">
              {statusData?.error_message || "Invalid metrics detected during training."}
            </div>
          </div>
        </div>
      )}

      {!trainingFailed && hasZeroDice && (
        <div className="rounded-xl border border-[#F3DEC0] bg-[#FFF9EC] px-4 py-3 flex items-start gap-3 text-xs text-[#8A5300]">
          <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">Warning: Validation Dice is 0.0000</div>
            <div className="mt-0.5">
              The model has not learned polyp segmentation yet. Try additional epochs or lr=0.001.
            </div>
          </div>
        </div>
      )}

      {completedHealthy && (
        <div className="rounded-xl border border-[#CDE7D4] bg-[#F2F9F4] px-4 py-3 flex items-start gap-3 text-xs text-[#1B6E35]">
          <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">Training completed</div>
            <div className="mt-0.5">
              Best validation Dice: {formatMetric(statusData?.best_val_dice)} · Checkpoint:{" "}
              {statusData?.best_checkpoint}
            </div>
          </div>
        </div>
      )}

      {/* Progress & Live Charts */}
      {statusData && (
        <Card>
          <CardContent className="py-4 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[#1D1D1F]">
                Training Status: {statusData.status}
              </span>
              <span className="tabular-nums text-[#6E6E73]">
                Epoch {statusData.current_epoch} / {statusData.total_epochs}
                {statusData.total_batches > 0 && isRunning
                  ? ` · Batch ${statusData.current_batch}/${statusData.total_batches}`
                  : ""}
                {statusData.latest_loss !== null && Number.isFinite(statusData.latest_loss)
                  ? ` · Loss ${statusData.latest_loss.toFixed(4)}`
                  : ""}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#E5E5EA]">
              <div
                className="h-full bg-[#0071E3] transition-all duration-300"
                style={{ width: `${epochProgress}%` }}
              />
            </div>
          </CardContent>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Training Loss</CardTitle>
            <CardDescription>PM Dice loss on the 700-image training split.</CardDescription>
          </CardHeader>
          <CardContent className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid stroke="#EFEFF4" strokeDasharray="3 3" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: "#6E6E73" }} />
                <YAxis tick={{ fontSize: 11, fill: "#6E6E73" }} width={44} />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="train_loss"
                  name="Train Loss"
                  stroke="#1D1D1F"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Validation Dice</CardTitle>
            <CardDescription>Dice overlap on the 150-image validation split.</CardDescription>
          </CardHeader>
          <CardContent className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid stroke="#EFEFF4" strokeDasharray="3 3" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: "#6E6E73" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#6E6E73" }} width={44} />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="val_dice"
                  name="Validation Dice"
                  stroke="#0071E3"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
