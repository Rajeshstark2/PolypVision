export interface ModelInfo {
  model_ready: boolean;
  checkpoint_path: string | null;
  architecture: string;
  loss_function: string;
  image_size: number;
  parameter_count: number | null;
  epoch: number | null;
  val_dice: number | null;
  val_iou: number | null;
  seed: number;
  experiment_name: string | null;
  dataset: {
    name: string;
    valid: boolean;
    valid_pairs: number;
    splits: {
      train: number;
      val: number;
      test: number;
    };
  };
  latest_test_summary: EvaluationSummary | null;
}

export interface SegmentationMetrics {
  dice: number;
  iou: number;
  precision: number;
  recall: number;
  sensitivity: number;
  specificity: number;
  hd95: number | null;
}

export interface PredictionResponse {
  analysis_id: string;
  filename: string;
  created_at: string;
  width: number;
  height: number;
  checkpoint_name: string;
  checkpoint_path: string;
  architecture: string;
  loss_function: string;
  device: string;
  threshold: number;
  polyp_area_pct: number;
  mean_polyp_prob: number;
  max_prob: number;
  prob_min: number;
  processing_time_ms: number;
  finding?: {
    polyp_detected: boolean;
    status_label: string;
    summary_text: string;
  };
  has_ground_truth: boolean;
  metrics: SegmentationMetrics | null;
  images: {
    original_png_b64: string;
    mask_png_b64: string;
    overlay_png_b64: string;
    overlay_layer_rgba_b64: string;
    boundary_png_b64: string;
    heatmap_pure_png_b64: string;
    heatmap_blended_png_b64: string;
    heatmap_colorbar_png_b64: string;
    gt_mask_png_b64: string | null;
  };
}

export interface SavedAnalysisItem {
  analysis_id: string;
  filename: string;
  checkpoint_path: string;
  loss_function: string;
  threshold: number;
  polyp_area_pct: number;
  mean_polyp_prob: number;
  max_prob: number;
  prob_min: number | null;
  processing_time_ms: number;
  has_ground_truth: number;
  metrics: SegmentationMetrics | null;
  created_at: string;
  width: number | null;
  height: number | null;
  image_urls: {
    original: string;
    mask: string;
    overlay: string;
    heatmap: string;
    boundary: string;
  };
  pdf_url: string;
}

export interface EpochHistoryRow {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_dice: number;
  val_iou: number;
  val_precision: number;
  val_recall: number;
  lr: number;
  epoch_time_sec: number;
}

export interface TrainingStatusResponse {
  job_id: string | null;
  experiment_name: string | null;
  status: "idle" | "running" | "cancelling" | "cancelled" | "completed" | "failed";
  current_epoch: number;
  total_epochs: number;
  current_batch: number;
  total_batches: number;
  latest_loss: number | null;
  history: EpochHistoryRow[];
  best_val_dice: number | null;
  best_checkpoint: string | null;
  error_message: string | null;
}

export interface EvaluationSummary {
  num_images: number;
  dice_mean: number;
  dice_std: number;
  iou_mean: number;
  iou_std: number;
  precision_mean: number;
  precision_std: number;
  recall_mean: number;
  recall_std: number;
  sensitivity_mean: number;
  sensitivity_std: number;
  specificity_mean: number;
  specificity_std: number;
  hd95_mean: number | null;
  hd95_std: number | null;
  split: string;
  threshold: number;
  checkpoint_path: string;
  loss_function: string;
  experiment_name: string;
}

export interface PerImageEvalRow {
  id: string;
  width: number;
  height: number;
  gt_polyp_pct: number;
  pred_polyp_pct: number;
  dice: number;
  iou: number;
  precision: number;
  recall: number;
}

export interface EvaluationRecord {
  eval_id: string;
  experiment_name: string;
  checkpoint_path: string;
  loss_function: string;
  split: string;
  threshold: number;
  num_images: number;
  summary: EvaluationSummary;
  per_image: PerImageEvalRow[];
  csv_url: string;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getModelInfo: () => apiFetch<ModelInfo>("/api/model/info"),
  predict: (formData: FormData) =>
    apiFetch<PredictionResponse>("/api/predict", { method: "POST", body: formData }),
  exportPdf: async (payload: {
    analysis_id: string;
    overlay_alpha: number;
    heatmap_alpha: number;
    cmap_name: string;
  }): Promise<Blob> => {
    const res = await fetch("/api/report/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      let detail = `PDF export failed (${res.status})`;
      try {
        const body = await res.json();
        if (body?.detail) detail = String(body.detail);
      } catch {
        // ignore
      }
      throw new Error(detail);
    }
    return res.blob();
  },
  getAnalyses: () => apiFetch<{ analyses: SavedAnalysisItem[] }>("/api/analyses"),
  deleteAnalysis: (analysisId: string) =>
    apiFetch<{ deleted: boolean }>(`/api/analyses/${encodeURIComponent(analysisId)}`, {
      method: "DELETE",
    }),
  startTraining: (payload: {
    epochs: number;
    batch_size: number;
    learning_rate: number;
    seeds: number[];
    resume_from_best: boolean;
    experiment_name?: string;
  }) =>
    apiFetch<{ job_id: string; experiment_name: string; status: string }>("/api/training/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        architecture_variant: "unet_base32_bilinear",
        loss_function: "pm_dice",
        image_size: 256,
        early_stopping_patience: 7,
        gamma_fg: 1.0,
        gamma_bg: 1.0,
        ...payload,
      }),
    }),
  getTrainingStatus: (jobId?: string | null) =>
    apiFetch<TrainingStatusResponse>(
      jobId ? `/api/training/status/${encodeURIComponent(jobId)}` : "/api/training/status"
    ),
  cancelTraining: (jobId: string) =>
    apiFetch<{ job_id: string; status: string; message: string }>(
      `/api/training/cancel/${encodeURIComponent(jobId)}`,
      { method: "POST" }
    ),
  runEvaluation: (payload: { checkpoint_path: string; split: string; threshold: number }) =>
    apiFetch<EvaluationRecord>("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getEvaluations: () => apiFetch<{ evaluations: EvaluationRecord[] }>("/api/evaluations"),
};
