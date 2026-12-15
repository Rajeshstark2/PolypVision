import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  Layers,
  Loader2,
  Maximize2,
  RotateCcw,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Slider } from "@/components/ui/slider";
import { api, type ModelInfo, type PredictionResponse } from "@/lib/api";
import { formatMetric } from "@/lib/utils";

const TURBO_GRADIENT =
  "linear-gradient(90deg, #30123b 0%, #4662d7 20%, #1ae4b6 45%, #a2fc3c 65%, #fb8022 85%, #7a0403 100%)";

type ViewLayer = "original" | "mask" | "overlay" | "heatmap" | "boundary";

function downloadBase64Png(b64: string, filename: string) {
  const link = document.createElement("a");
  link.href = `data:image/png;base64,${b64}`;
  link.download = filename;
  link.click();
}

export function ImageAnalysisPage({
  onOpenLibrary,
  onOpenModelMgmt,
}: {
  onOpenLibrary: () => void;
  onOpenModelMgmt: () => void;
}) {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [gtMaskFile, setGtMaskFile] = useState<File | null>(null);

  const [threshold, setThreshold] = useState<number>(0.5);
  const [overlayAlpha, setOverlayAlpha] = useState<number>(0.45);
  const [heatmapAlpha, setHeatmapAlpha] = useState<number>(0.55);

  const [loading, setLoading] = useState<boolean>(false);
  const [exportingPdf, setExportingPdf] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  // Zoom & Pan inspection modal
  const [inspectOpen, setInspectOpen] = useState<boolean>(false);
  const [inspectLayer, setInspectLayer] = useState<ViewLayer>("overlay");
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragRef = useRef<{ active: boolean; startX: number; startY: number }>({
    active: false,
    startX: 0,
    startY: 0,
  });

  const imgInputRef = useRef<HTMLInputElement>(null);
  const gtInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api
      .getModelInfo()
      .then(setModelInfo)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to connect to backend."));
  }, []);

  useEffect(() => {
    return () => {
      if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
    };
  }, [imagePreviewUrl]);

  const handleSelectImage = (file: File | null) => {
    if (!file) return;
    setImageFile(file);
    setError(null);
    const url = URL.createObjectURL(file);
    setImagePreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return url;
    });
  };

  const runPrediction = async (img: File, mask: File | null) => {
    if (!modelInfo?.model_ready || !modelInfo.checkpoint_path) {
      setError("Trained U-Net model is unavailable. Train the model in Model Management first.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("image", img);
      if (mask) {
        fd.append("gt_mask", mask);
      }
      fd.append("checkpoint_path", modelInfo.checkpoint_path);
      fd.append("threshold", String(threshold));
      fd.append("overlay_alpha", String(overlayAlpha));
      fd.append("heatmap_alpha", String(heatmapAlpha));
      fd.append("cmap_name", "turbo");

      const data = await api.predict(fd);
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleAnalyse = async () => {
    if (!imageFile) {
      setError("Upload a colonoscopy image (JPG, JPEG, or PNG) first.");
      return;
    }
    await runPrediction(imageFile, gtMaskFile);
  };

  const handleLoadDemo = async (kind: "polyp" | "normal") => {
    if (!modelInfo?.model_ready || !modelInfo.checkpoint_path) {
      setError("Trained U-Net model is unavailable. Train the model in Model Management first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const imgResp = await fetch(`/api/demo-samples/${kind}`);
      if (!imgResp.ok) throw new Error("Failed to load demo colonoscopy image.");
      const imgBlob = await imgResp.blob();
      const imgFilename = kind === "polyp" ? "cju7bgnvb1sf808717qa799ir.jpg" : "normal_cecum.jpg";
      const demoFile = new File([imgBlob], imgFilename, { type: imgBlob.type || "image/jpeg" });
      handleSelectImage(demoFile);

      let demoMask: File | null = null;
      if (kind === "polyp") {
        const mResp = await fetch("/api/demo-samples/polyp_mask");
        if (mResp.ok) {
          const mBlob = await mResp.blob();
          demoMask = new File([mBlob], "cju7bgnvb1sf808717qa799ir_mask.png", { type: "image/png" });
        }
      }
      setGtMaskFile(demoMask);
      await runPrediction(demoFile, demoMask);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Demo load failed.");
      setLoading(false);
    }
  };

  const handleExportPdf = async () => {
    if (!result) return;
    setExportingPdf(true);
    setError(null);
    try {
      const blob = await api.exportPdf({
        analysis_id: result.analysis_id,
        overlay_alpha: overlayAlpha,
        heatmap_alpha: heatmapAlpha,
        cmap_name: "turbo",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `polypvision_report_${result.analysis_id}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to export PDF report.");
    } finally {
      setExportingPdf(false);
    }
  };

  const openInspector = (layer: ViewLayer) => {
    setInspectLayer(layer);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setInspectOpen(true);
  };

  const modelUnavailable = useMemo(
    () => modelInfo !== null && !modelInfo.model_ready,
    [modelInfo]
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#1D1D1F]">Image Analysis</h1>
          <p className="mt-1 text-sm text-[#6E6E73]">
            Upload a colonoscopy image to run U-Net polyp segmentation, inspect probability heatmaps, and export reports.
          </p>
        </div>

        {result && (
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              onClick={() =>
                downloadBase64Png(result.images.mask_png_b64, `${result.filename}_mask.png`)
              }
            >
              <Download className="h-3.5 w-3.5" />
              Mask
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() =>
                downloadBase64Png(
                  result.images.heatmap_colorbar_png_b64,
                  `${result.filename}_heatmap.png`
                )
              }
            >
              <Download className="h-3.5 w-3.5" />
              Heatmap
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() =>
                downloadBase64Png(result.images.boundary_png_b64, `${result.filename}_boundary.png`)
              }
            >
              <Download className="h-3.5 w-3.5" />
              Boundary
            </Button>
            <Button size="sm" variant="primary" onClick={handleExportPdf} disabled={exportingPdf}>
              {exportingPdf ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FileText className="h-3.5 w-3.5" />
              )}
              Export Report
            </Button>
          </div>
        )}
      </div>

      {/* Unavailable model blocker */}
      {modelUnavailable && (
        <div className="rounded-xl border border-[#F6D0CD] bg-[#FEF3F2] px-4 py-3.5 flex flex-wrap items-center justify-between gap-3 text-xs text-[#B42318]">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>
              <strong>Trained model unavailable.</strong> No saved U-Net checkpoint was found at{" "}
              <code>models/best_model.pth</code>. Train the model before running analysis.
            </span>
          </div>
          <Button size="sm" variant="secondary" onClick={onOpenModelMgmt}>
            Go to Model Management
          </Button>
        </div>
      )}

      {/* Upload & Controls */}
      <Card>
        <CardContent className="pt-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-[#F0F0F3]">
            <span className="text-xs font-medium text-[#6E6E73]">
              Quick Demo Samples (Guide Walkthrough)
            </span>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                size="sm"
                variant="secondary"
                disabled={loading || modelUnavailable}
                onClick={() => handleLoadDemo("normal")}
              >
                Demo: Normal Colon
              </Button>
              <Button
                type="button"
                size="sm"
                variant="secondary"
                disabled={loading || modelUnavailable}
                onClick={() => handleLoadDemo("polyp")}
              >
                Demo: Polyp Problem
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-end">
            <div className="lg:col-span-5 space-y-1.5">
              <label className="text-xs font-medium text-[#1D1D1F]">Colonoscopy Image</label>
              <input
                ref={imgInputRef}
                type="file"
                accept=".jpg,.jpeg,.png"
                className="hidden"
                onChange={(e) => handleSelectImage(e.target.files?.[0] ?? null)}
              />
              <div
                onClick={() => imgInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleSelectImage(e.dataTransfer.files?.[0] ?? null);
                }}
                className="flex h-9 cursor-pointer items-center justify-between rounded-lg border border-dashed border-[#D2D2D7] bg-[#FAFAFC] px-3 text-sm hover:border-[#0071E3] transition-colors"
              >
                <span className="truncate text-[#424245]">
                  {imageFile ? imageFile.name : "Drop or browse colonoscopy image (JPG / PNG)"}
                </span>
                <Upload className="h-4 w-4 shrink-0 text-[#6E6E73]" />
              </div>
            </div>

            <div className="lg:col-span-4 space-y-1.5">
              <label className="text-xs font-medium text-[#6E6E73]">
                Ground-Truth Mask (Optional — only for accuracy check)
              </label>
              <input
                ref={gtInputRef}
                type="file"
                accept=".jpg,.jpeg,.png"
                className="hidden"
                onChange={(e) => setGtMaskFile(e.target.files?.[0] ?? null)}
              />
              <div className="flex items-center gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  className="w-full justify-between font-normal text-[#424245]"
                  onClick={() => gtInputRef.current?.click()}
                >
                  <span className="truncate">
                    {gtMaskFile ? gtMaskFile.name : "Attach ground-truth mask (optional)"}
                  </span>
                  <Layers className="h-3.5 w-3.5 shrink-0 text-[#6E6E73]" />
                </Button>
                {gtMaskFile && (
                  <Button size="sm" variant="ghost" onClick={() => setGtMaskFile(null)}>
                    Clear
                  </Button>
                )}
              </div>
            </div>

            <div className="lg:col-span-3">
              <Button
                variant="primary"
                className="w-full"
                onClick={handleAnalyse}
                disabled={loading || modelUnavailable || !imageFile}
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Running AI Analysis...
                  </>
                ) : (
                  "Run AI Analysis"
                )}
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 border-t border-[#F0F0F3] pt-3.5 sm:grid-cols-3">
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-[#424245] font-medium">Overlay Opacity</span>
                <span className="tabular-nums text-[#6E6E73]">{overlayAlpha.toFixed(2)}</span>
              </div>
              <Slider
                value={[overlayAlpha]}
                min={0}
                max={1}
                step={0.05}
                onValueChange={([v]) => setOverlayAlpha(v)}
                aria-label="Overlay Opacity"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-[#424245] font-medium">Heatmap Opacity</span>
                <span className="tabular-nums text-[#6E6E73]">{heatmapAlpha.toFixed(2)}</span>
              </div>
              <Slider
                value={[heatmapAlpha]}
                min={0}
                max={1}
                step={0.05}
                onValueChange={([v]) => setHeatmapAlpha(v)}
                aria-label="Heatmap Opacity"
              />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-[#424245] font-medium">Mask Threshold</span>
                <span className="tabular-nums text-[#6E6E73]">{threshold.toFixed(2)}</span>
              </div>
              <Slider
                value={[threshold]}
                min={0.1}
                max={0.9}
                step={0.05}
                onValueChange={([v]) => setThreshold(v)}
                aria-label="Mask Threshold"
              />
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-[#F6D0CD] bg-[#FEF3F2] px-3.5 py-2.5 text-xs text-[#B42318]">
              {error}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Main Preview or Results */}
      {!result ? (
        <Card>
          <CardContent className="py-12 flex flex-col items-center justify-center text-center">
            {imagePreviewUrl ? (
              <div className="space-y-3 max-w-md">
                <img
                  src={imagePreviewUrl}
                  alt="Colonoscopy preview"
                  className="mx-auto max-h-80 rounded-lg border border-[#E5E5EA] object-contain"
                />
                <p className="text-xs text-[#6E6E73]">
                  Image ready. Click <strong>Run AI Analysis</strong> to segment the polyp region.
                </p>
              </div>
            ) : (
              <div className="max-w-sm space-y-1.5">
                <p className="text-sm font-medium text-[#1D1D1F]">No colonoscopy image selected</p>
                <p className="text-xs text-[#6E6E73] leading-relaxed">
                  Upload a colonoscopy frame above to generate the segmentation mask, overlay, probability heatmap, and polyp boundary visualization.
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-5">
          {/* Saved confirmation + Summary Strip */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#CDE7D4] bg-[#F2F9F4] px-4 py-2.5 text-xs text-[#1B6E35]">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>
                Analysis complete for <strong>{result.filename}</strong> ({result.width}×{result.height}) and saved to Image Library.
              </span>
            </div>
            <button
              type="button"
              onClick={onOpenLibrary}
              className="font-medium underline underline-offset-2 hover:text-[#14532D]"
            >
              View in Image Library
            </button>
          </div>

          {/* Normal vs Polyp Segmentation Finding Summary */}
          {result.finding && (
            <Card
              className={
                result.finding.polyp_detected
                  ? "border-[#C7E0FA] bg-[#F5F9FF]"
                  : "border-[#D8E5DA] bg-[#F7FBF8]"
              }
            >
              <CardContent className="py-3.5 flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-medium uppercase tracking-wider text-[#6E6E73]">
                      Segmentation Finding
                    </span>
                    <Badge variant={result.finding.polyp_detected ? "accent" : "success"}>
                      {result.finding.status_label}
                    </Badge>
                  </div>
                  <p className="text-xs text-[#424245]">{result.finding.summary_text}</p>
                </div>
              </CardContent>
            </Card>
          )}

          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Card>
              <CardContent className="py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  Predicted Polyp Area
                </div>
                <div className="mt-0.5 text-lg font-semibold tabular-nums">
                  {result.polyp_area_pct.toFixed(2)}%
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  Peak Probability
                </div>
                <div className="mt-0.5 text-lg font-semibold tabular-nums">
                  {result.max_prob.toFixed(3)}
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  Mean Foreground Prob
                </div>
                <div className="mt-0.5 text-lg font-semibold tabular-nums">
                  {result.mean_polyp_prob.toFixed(3)}
                </div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="py-3">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  Inference Time
                </div>
                <div className="mt-0.5 text-lg font-semibold tabular-nums">
                  {result.processing_time_ms.toFixed(1)} ms
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Ground-Truth Metrics ONLY when GT mask is supplied */}
          {result.has_ground_truth && result.metrics && (
            <Card>
              <CardHeader className="pb-2 flex flex-row items-center justify-between">
                <CardTitle>Ground-Truth Comparison Metrics</CardTitle>
                <Badge variant="success">Ground Truth Supplied</Badge>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 pt-1 tabular-nums">
                  <div>
                    <div className="text-xs text-[#6E6E73]">Dice Coefficient</div>
                    <div className="text-lg font-semibold">{formatMetric(result.metrics.dice)}</div>
                  </div>
                  <div>
                    <div className="text-xs text-[#6E6E73]">IoU</div>
                    <div className="text-lg font-semibold">{formatMetric(result.metrics.iou)}</div>
                  </div>
                  <div>
                    <div className="text-xs text-[#6E6E73]">Precision</div>
                    <div className="text-lg font-semibold">
                      {formatMetric(result.metrics.precision)}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[#6E6E73]">Recall</div>
                    <div className="text-lg font-semibold">
                      {formatMetric(result.metrics.recall)}
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>
          )}

          {/* 5 Core Visualizations */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {/* 1. Original Image */}
            <Card className="overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#F0F0F3] px-3.5 py-2.5">
                <span className="text-xs font-medium text-[#1D1D1F]">Original Image</span>
                <button
                  onClick={() => openInspector("original")}
                  className="rounded p-1 text-[#6E6E73] hover:bg-[#F5F5F7]"
                  title="Inspect & Zoom"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="bg-[#111113] aspect-[4/3] flex items-center justify-center">
                <img
                  src={`data:image/png;base64,${result.images.original_png_b64}`}
                  alt="Original colonoscopy"
                  className="h-full w-full object-contain"
                />
              </div>
            </Card>

            {/* 2. Predicted Segmentation Mask */}
            <Card className="overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#F0F0F3] px-3.5 py-2.5">
                <span className="text-xs font-medium text-[#1D1D1F]">
                  Predicted Segmentation Mask
                </span>
                <button
                  onClick={() => openInspector("mask")}
                  className="rounded p-1 text-[#6E6E73] hover:bg-[#F5F5F7]"
                  title="Inspect & Zoom"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="bg-black aspect-[4/3] flex items-center justify-center">
                <img
                  src={`data:image/png;base64,${result.images.mask_png_b64}`}
                  alt="Predicted binary mask"
                  className="h-full w-full object-contain"
                />
              </div>
            </Card>

            {/* 3. Segmentation Overlay */}
            <Card className="overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#F0F0F3] px-3.5 py-2.5">
                <span className="text-xs font-medium text-[#1D1D1F]">Segmentation Overlay</span>
                <button
                  onClick={() => openInspector("overlay")}
                  className="rounded p-1 text-[#6E6E73] hover:bg-[#F5F5F7]"
                  title="Inspect & Zoom"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="relative bg-[#111113] aspect-[4/3] flex items-center justify-center">
                <img
                  src={`data:image/png;base64,${result.images.original_png_b64}`}
                  alt="Overlay base"
                  className="h-full w-full object-contain"
                />
                <img
                  src={`data:image/png;base64,${result.images.overlay_layer_rgba_b64}`}
                  alt="Segmentation overlay"
                  style={{ opacity: overlayAlpha }}
                  className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                />
              </div>
            </Card>

            {/* 4. Actual Pixel-Probability Heatmap */}
            <Card className="overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#F0F0F3] px-3.5 py-2.5">
                <span className="text-xs font-medium text-[#1D1D1F]">
                  Probability Heatmap (0 to 1)
                </span>
                <button
                  onClick={() => openInspector("heatmap")}
                  className="rounded p-1 text-[#6E6E73] hover:bg-[#F5F5F7]"
                  title="Inspect & Zoom"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="relative bg-[#111113] aspect-[4/3] flex items-center justify-center">
                <img
                  src={`data:image/png;base64,${result.images.original_png_b64}`}
                  alt="Heatmap base"
                  className="h-full w-full object-contain"
                />
                <img
                  src={`data:image/png;base64,${result.images.heatmap_pure_png_b64}`}
                  alt="Sigmoid probability heatmap"
                  style={{ opacity: heatmapAlpha }}
                  className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                />
              </div>
              <div className="border-t border-[#F0F0F3] px-3.5 py-2">
                <div className="h-1.5 w-full rounded-full" style={{ background: TURBO_GRADIENT }} />
                <div className="mt-1 flex justify-between text-[10px] tabular-nums text-[#6E6E73]">
                  <span>0.00</span>
                  <span>0.50</span>
                  <span>1.00</span>
                </div>
              </div>
            </Card>

            {/* 5. Polyp Boundary Visualization */}
            <Card className="overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#F0F0F3] px-3.5 py-2.5">
                <span className="text-xs font-medium text-[#1D1D1F]">
                  Polyp Boundary Visualization
                </span>
                <button
                  onClick={() => openInspector("boundary")}
                  className="rounded p-1 text-[#6E6E73] hover:bg-[#F5F5F7]"
                  title="Inspect & Zoom"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="bg-[#111113] aspect-[4/3] flex items-center justify-center">
                <img
                  src={`data:image/png;base64,${result.images.boundary_png_b64}`}
                  alt="Polyp boundary contours"
                  className="h-full w-full object-contain"
                />
              </div>
              <div className="border-t border-[#F0F0F3] px-3.5 py-2 flex items-center gap-4 text-[10px] text-[#424245]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[#0071E3]" /> Predicted Boundary
                </span>
                {result.has_ground_truth && (
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-full bg-[#16A34A]" /> Ground-Truth Boundary
                  </span>
                )}
              </div>
            </Card>
          </div>
        </div>
      )}

      {/* Zoom & Pan Inspection Dialog */}
      <Dialog open={inspectOpen} onOpenChange={setInspectOpen}>
        <DialogContent className="max-w-5xl">
          <div className="flex flex-wrap items-center justify-between gap-3 pr-8">
            <DialogTitle>Image Inspection</DialogTitle>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-lg bg-[#EFEFF4] p-0.5">
                {(["original", "mask", "overlay", "heatmap", "boundary"] as const).map((layer) => (
                  <button
                    key={layer}
                    onClick={() => setInspectLayer(layer)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition-colors ${
                      inspectLayer === layer
                        ? "bg-white text-[#1D1D1F] shadow-xs"
                        : "text-[#6E6E73] hover:text-[#1D1D1F]"
                    }`}
                  >
                    {layer}
                  </button>
                ))}
              </div>
              <Button size="sm" variant="secondary" onClick={() => setZoom((z) => Math.max(1, z - 0.5))}>
                <ZoomOut className="h-3.5 w-3.5" />
              </Button>
              <span className="w-12 text-center text-xs tabular-nums text-[#424245]">
                {zoom.toFixed(1)}×
              </span>
              <Button size="sm" variant="secondary" onClick={() => setZoom((z) => Math.min(5, z + 0.5))}>
                <ZoomIn className="h-3.5 w-3.5" />
              </Button>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Fit
              </Button>
            </div>
          </div>

          {result && (
            <div
              onMouseDown={(e) => {
                dragRef.current = {
                  active: true,
                  startX: e.clientX - pan.x,
                  startY: e.clientY - pan.y,
                };
              }}
              onMouseMove={(e) => {
                if (!dragRef.current.active) return;
                setPan({
                  x: e.clientX - dragRef.current.startX,
                  y: e.clientY - dragRef.current.startY,
                });
              }}
              onMouseUp={() => {
                dragRef.current.active = false;
              }}
              onMouseLeave={() => {
                dragRef.current.active = false;
              }}
              className="mt-4 relative h-[65vh] w-full overflow-hidden rounded-lg border border-[#E5E5EA] bg-[#111113] flex items-center justify-center cursor-grab active:cursor-grabbing select-none"
            >
              <div
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transition: dragRef.current.active ? "none" : "transform 120ms ease-out",
                }}
                className="relative max-h-full max-w-full flex items-center justify-center"
              >
                {inspectLayer === "mask" ? (
                  <img
                    src={`data:image/png;base64,${result.images.mask_png_b64}`}
                    alt="Inspected mask"
                    draggable={false}
                    className="max-h-[62vh] object-contain"
                  />
                ) : inspectLayer === "boundary" ? (
                  <img
                    src={`data:image/png;base64,${result.images.boundary_png_b64}`}
                    alt="Inspected boundary"
                    draggable={false}
                    className="max-h-[62vh] object-contain"
                  />
                ) : (
                  <>
                    <img
                      src={`data:image/png;base64,${result.images.original_png_b64}`}
                      alt="Inspected colonoscopy"
                      draggable={false}
                      className="max-h-[62vh] object-contain"
                    />
                    {inspectLayer === "overlay" && (
                      <img
                        src={`data:image/png;base64,${result.images.overlay_layer_rgba_b64}`}
                        alt="Inspected overlay"
                        draggable={false}
                        style={{ opacity: overlayAlpha }}
                        className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                      />
                    )}
                    {inspectLayer === "heatmap" && (
                      <img
                        src={`data:image/png;base64,${result.images.heatmap_pure_png_b64}`}
                        alt="Inspected heatmap"
                        draggable={false}
                        style={{ opacity: heatmapAlpha }}
                        className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                      />
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
