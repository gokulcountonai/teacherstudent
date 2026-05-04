import { useEffect, useRef, useState } from "react";
import type { Detection } from "@/lib/api";
import { cn } from "@/lib/utils";

const PALETTE: Record<string, string> = {
  defect: "#ef4444",
  dust:   "#f59e0b",
  fold:   "#8b5cf6",
  marker: "#10b981",
  insect: "#ec4899",
};

interface DetectionCanvasProps {
  imageUrl: string;
  detections: Detection[];
  heatmapB64?: string | null;
  className?: string;
}

/**
 * Renders the input image with bbox overlays as SVG.
 * If `heatmapB64` is provided, it is overlaid with low opacity.
 */
export function DetectionCanvas({ imageUrl, detections, heatmapB64, className }: DetectionCanvasProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [heatmapVisible, setHeatmapVisible] = useState(true);

  useEffect(() => {
    setSize(null);
  }, [imageUrl]);

  return (
    <div className={cn("relative overflow-hidden rounded-md border bg-black", className)}>
      <img
        ref={imgRef}
        src={imageUrl}
        alt=""
        className="block h-auto w-full"
        onLoad={(e) => {
          const t = e.currentTarget;
          setSize({ w: t.naturalWidth, h: t.naturalHeight });
        }}
      />
      {heatmapB64 && size && heatmapVisible && (
        <img
          src={`data:image/png;base64,${heatmapB64}`}
          alt=""
          className="pointer-events-none absolute inset-0 h-full w-full opacity-40 mix-blend-screen"
        />
      )}
      {size && (
        <svg
          className="pointer-events-none absolute inset-0"
          viewBox={`0 0 ${size.w} ${size.h}`}
          preserveAspectRatio="none"
        >
          {detections.map((d, i) => {
            const [x1, y1, x2, y2] = d.bbox;
            const colour = PALETTE[d.class] ?? "#3b82f6";
            const strokeW = Math.max(2, size.w * 0.0025);
            return (
              <g key={i}>
                <rect
                  x={x1}
                  y={y1}
                  width={x2 - x1}
                  height={y2 - y1}
                  fill="none"
                  stroke={colour}
                  strokeWidth={strokeW}
                />
                <rect
                  x={x1}
                  y={Math.max(0, y1 - 22)}
                  width={Math.max(120, (d.class.length + 8) * 9)}
                  height={20}
                  fill={colour}
                  opacity={0.9}
                />
                <text
                  x={x1 + 6}
                  y={Math.max(14, y1 - 6)}
                  fill="white"
                  fontSize={Math.max(11, size.w * 0.012)}
                  fontFamily="ui-sans-serif, system-ui"
                  fontWeight={600}
                >
                  {d.class} · {Math.round(d.class_confidence * 100)}%
                </text>
              </g>
            );
          })}
        </svg>
      )}
      {heatmapB64 && (
        <button
          onClick={() => setHeatmapVisible((v) => !v)}
          className="absolute right-2 top-2 rounded bg-black/60 px-2 py-1 text-xs font-medium text-white backdrop-blur hover:bg-black/80"
        >
          {heatmapVisible ? "Hide heatmap" : "Show heatmap"}
        </button>
      )}
    </div>
  );
}
