import { useEffect, useMemo, useState } from "react";
import { FileText, Maximize2, Search, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { api, type SavedAnalysisItem } from "@/lib/api";
import { formatMetric } from "@/lib/utils";

export function ImageLibraryPage() {
  const [analyses, setAnalyses] = useState<SavedAnalysisItem[]>([]);
  const [search, setSearch] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [inspected, setInspected] = useState<SavedAnalysisItem | null>(null);

  const loadAnalyses = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getAnalyses();
      setAnalyses(res.analyses);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load saved analyses.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAnalyses();
  }, []);

  const handleDelete = async (analysisId: string) => {
    try {
      await api.deleteAnalysis(analysisId);
      setAnalyses((prev) => prev.filter((item) => item.analysis_id !== analysisId));
      if (inspected?.analysis_id === analysisId) setInspected(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete analysis.");
    }
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return analyses;
    return analyses.filter((a) => a.filename.toLowerCase().includes(q));
  }, [analyses, search]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#1D1D1F]">Image Library</h1>
          <p className="mt-1 text-sm text-[#6E6E73]">
            Browse previously analysed colonoscopy images, inspect saved visualizations, and download PDF reports.
          </p>
        </div>
        <div className="relative w-64">
          <Search className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-[#8E8E93]" />
          <Input
            placeholder="Filter by filename..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-8"
          />
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-[#F6D0CD] bg-[#FEF3F2] px-3.5 py-2.5 text-xs text-[#B42318]">
          {error}
        </div>
      )}

      {loading ? (
        <div className="py-12 text-center text-sm text-[#6E6E73]">Loading saved analyses...</div>
      ) : filtered.length === 0 ? (
        <Card>
          <CardContent className="py-12 text-center space-y-1.5">
            <p className="text-sm font-medium text-[#1D1D1F]">No saved analyses yet</p>
            <p className="text-xs text-[#6E6E73]">
              Analysed colonoscopy images from Image Analysis are stored here automatically.
            </p>
          </CardContent>
        </Card>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((item) => (
            <Card key={item.analysis_id} className="overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#F0F0F3] px-3.5 py-2.5">
                <div className="min-w-0">
                  <div className="truncate text-xs font-medium text-[#1D1D1F]">{item.filename}</div>
                  <div className="text-[11px] text-[#6E6E73] tabular-nums">
                    {item.created_at} · Area {item.polyp_area_pct.toFixed(1)}%
                  </div>
                </div>
                <div className="flex items-center gap-1">
                  <button
                    onClick={() => setInspected(item)}
                    className="rounded p-1.5 text-[#6E6E73] hover:bg-[#F5F5F7] hover:text-[#1D1D1F]"
                    title="Inspect saved outputs"
                  >
                    <Maximize2 className="h-3.5 w-3.5" />
                  </button>
                  <button
                    onClick={() => handleDelete(item.analysis_id)}
                    className="rounded p-1.5 text-[#6E6E73] hover:bg-[#FEF3F2] hover:text-[#B42318]"
                    title="Delete analysis"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 bg-[#111113]">
                <img
                  src={item.image_urls.original}
                  alt={item.filename}
                  className="aspect-square w-full object-cover border-r border-[#262629]"
                />
                <img
                  src={item.image_urls.overlay}
                  alt={`${item.filename} overlay`}
                  className="aspect-square w-full object-cover"
                />
              </div>

              <div className="flex items-center justify-between border-t border-[#F0F0F3] px-3.5 py-2.5 text-[11px]">
                <div className="flex items-center gap-2 tabular-nums text-[#6E6E73]">
                  <span>Peak {item.max_prob.toFixed(2)}</span>
                  {item.metrics && (
                    <Badge variant="success">Dice {formatMetric(item.metrics.dice, 3)}</Badge>
                  )}
                </div>
                <a href={item.pdf_url} download>
                  <Button size="sm" variant="secondary" className="h-7 px-2.5 text-[11px]">
                    <FileText className="h-3 w-3" />
                    PDF
                  </Button>
                </a>
              </div>
            </Card>
          ))}
        </div>
      )}

      {/* Inspect Saved Analysis Modal */}
      <Dialog open={inspected !== null} onOpenChange={(open) => !open && setInspected(null)}>
        <DialogContent className="max-w-5xl">
          {inspected && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3 pr-8">
                <DialogTitle>
                  {inspected.filename} ({inspected.width ?? "—"}×{inspected.height ?? "—"})
                </DialogTitle>
                <a href={inspected.pdf_url} download>
                  <Button size="sm" variant="primary">
                    <FileText className="h-3.5 w-3.5" />
                    Download PDF Report
                  </Button>
                </a>
              </div>

              <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {[
                  { label: "Original Image", url: inspected.image_urls.original },
                  { label: "Predicted Mask", url: inspected.image_urls.mask },
                  { label: "Segmentation Overlay", url: inspected.image_urls.overlay },
                  { label: "Probability Heatmap", url: inspected.image_urls.heatmap },
                  { label: "Polyp Boundary", url: inspected.image_urls.boundary },
                ].map((panel) => (
                  <div key={panel.label} className="space-y-1.5">
                    <div className="text-xs font-medium text-[#424245]">{panel.label}</div>
                    <img
                      src={panel.url}
                      alt={panel.label}
                      className="w-full rounded-lg border border-[#E5E5EA] bg-[#111113] object-contain"
                    />
                  </div>
                ))}
              </div>
            </>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
