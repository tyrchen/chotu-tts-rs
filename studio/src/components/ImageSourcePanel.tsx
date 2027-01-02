/** Reusable Vision input toolbar supporting drag-and-drop image upload, sample presets, and webcam toggle. */

import { Camera, CameraOff, Upload } from "lucide-react";
import { useState, type DragEvent, type ReactNode } from "react";

export interface ImagePresetButton {
  id: string;
  label: string;
  onSelect: () => void;
  icon?: ReactNode;
  primary?: boolean;
  disabled?: boolean;
}

export interface ImageSourcePanelProps {
  /** Called when a user picks or drops an image file. */
  onFile: (file: File) => void;
  /** Disable interactive buttons while engine is loading or busy. */
  disabled?: boolean;
  /** Label for the file upload button. */
  uploadLabel: string;
  /** Optional drag-and-drop hint shown when dragging over the toolbar. */
  dropHint?: string;
  /** Optional preset / synthetic sample buttons. */
  presets?: readonly ImagePresetButton[];
  /** Optional webcam toggle control. */
  webcam?: {
    isOn: boolean;
    onToggle: () => void;
    disabled?: boolean;
    startLabel: string;
    stopLabel: string;
  };
  /** Optional additional action buttons (e.g. Download PNG, Reset). */
  extraActions?: ReactNode;
}

export function ImageSourcePanel({
  onFile,
  disabled = false,
  uploadLabel,
  dropHint,
  presets = [],
  webcam,
  extraActions,
}: ImageSourcePanelProps) {
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!disabled) setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith("image/")) {
      onFile(file);
    }
  };

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`mt-4 flex flex-wrap items-center gap-2.5 rounded-xl transition ${
        isDragging ? "bg-accent/10 p-2 ring-2 ring-accent/50" : ""
      }`}
    >
      {webcam && (
        <button
          type="button"
          disabled={disabled || webcam.disabled}
          onClick={webcam.onToggle}
          className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-medium transition disabled:opacity-50 ${
            webcam.isOn
              ? "bg-red-500 text-white hover:bg-red-600"
              : "bg-accent text-white hover:opacity-90"
          }`}
        >
          {webcam.isOn ? <CameraOff className="h-4 w-4" /> : <Camera className="h-4 w-4" />}
          {webcam.isOn ? webcam.stopLabel : webcam.startLabel}
        </button>
      )}

      {presets.map((p) => (
        <button
          key={p.id}
          type="button"
          disabled={disabled || p.disabled}
          onClick={p.onSelect}
          className={
            p.primary
              ? "inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2 text-sm font-medium text-white transition hover:opacity-90 disabled:opacity-50"
              : "inline-flex items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50 disabled:opacity-50"
          }
        >
          {p.icon}
          {p.label}
        </button>
      ))}

      <label
        className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-hairline bg-surface-soft px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50 ${
          disabled ? "pointer-events-none opacity-50" : ""
        }`}
      >
        <Upload className="h-3.5 w-3.5 text-ink-muted" />
        {uploadLabel}
        <input
          type="file"
          accept="image/*"
          disabled={disabled}
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) onFile(f);
            e.target.value = "";
          }}
        />
      </label>

      {extraActions}

      {isDragging && dropHint && (
        <span className="ml-auto text-xs font-medium text-accent">{dropHint}</span>
      )}
    </div>
  );
}
