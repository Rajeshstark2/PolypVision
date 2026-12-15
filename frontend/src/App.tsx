import React, { useState } from "react";
import { BarChart3, FolderOpen, Scan, SlidersHorizontal } from "lucide-react";
import { ImageAnalysisPage } from "@/pages/ImageAnalysisPage";
import { ImageLibraryPage } from "@/pages/ImageLibraryPage";
import { ModelManagementPage } from "@/pages/ModelManagementPage";
import { PerformancePage } from "@/pages/PerformancePage";

type NavKey = "analysis" | "library" | "model" | "performance";

const NAV_ITEMS: Array<{
  key: NavKey;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { key: "analysis", label: "Image Analysis", icon: Scan },
  { key: "library", label: "Image Library", icon: FolderOpen },
  { key: "model", label: "Model Management", icon: SlidersHorizontal },
  { key: "performance", label: "Performance", icon: BarChart3 },
];

export default function App() {
  const [active, setActive] = useState<NavKey>("analysis");

  return (
    <div className="min-h-screen bg-[#F5F5F7] text-[#1D1D1F] flex">
      {/* Minimal Sidebar */}
      <aside className="w-56 shrink-0 border-r border-[#E5E5EA] bg-white flex flex-col justify-between sticky top-0 h-screen">
        <div className="px-4 py-6 space-y-6">
          <div className="px-2">
            <div className="text-lg font-semibold tracking-tight text-[#1D1D1F]">
              PolypVision
            </div>
          </div>

          <nav className="space-y-1">
            {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
              const isSelected = active === key;
              return (
                <button
                  key={key}
                  onClick={() => setActive(key)}
                  className={`w-full flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[13px] font-medium transition-colors ${
                    isSelected
                      ? "bg-[#EEF5FD] text-[#0071E3]"
                      : "text-[#424245] hover:bg-[#F5F5F7] hover:text-[#1D1D1F]"
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="px-5 py-3.5 border-t border-[#F0F0F3] text-[11px] text-[#8E8E93]">
          PolypVision AI · v1.0
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0">
        <div className="mx-auto max-w-7xl px-6 py-7 lg:px-8">
          {active === "analysis" && (
            <ImageAnalysisPage
              onOpenLibrary={() => setActive("library")}
              onOpenModelMgmt={() => setActive("model")}
            />
          )}
          {active === "library" && <ImageLibraryPage />}
          {active === "model" && <ModelManagementPage />}
          {active === "performance" && <PerformancePage />}
        </div>
      </main>
    </div>
  );
}
