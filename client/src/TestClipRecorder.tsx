import { useEffect, useRef, useState } from "react";

import { PCM_SAMPLE_RATE } from "./voice/pcm";
import {
  buildClipFilename,
  buildReferenceTxt,
  encodeWav16kMono,
  mergeFloat32Chunks,
  REFERENCE_SENTENCES,
  resampleToTargetRate,
  type AudioCaptureSettings,
} from "./voice/wav";

export interface ClipRecorderHandle {
  stop(): Promise<{ samples: Float32Array; sampleRate: number }>;
}

export type StartClipRecorderFn = (
  settings: AudioCaptureSettings,
) => Promise<ClipRecorderHandle>;

export type TriggerDownloadFn = (filename: string, blob: Blob) => void;

export interface TestClipRecorderProps {
  audioSettings: AudioCaptureSettings;
  startRecorder?: StartClipRecorderFn;
  triggerDownload?: TriggerDownloadFn;
}

function defaultTriggerDownload(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function defaultStartRecorder(
  settings: AudioCaptureSettings,
): Promise<ClipRecorderHandle> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Microphone API is unavailable in this browser context.");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: settings.echoCancellation,
      noiseSuppression: settings.noiseSuppression,
      autoGainControl: settings.autoGainControl,
    },
  });
  const ctx = new AudioContext();
  if (ctx.state === "suspended") {
    await ctx.resume();
  }
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;

  const chunks: Float32Array[] = [];
  processor.onaudioprocess = (event) => {
    const channelData = event.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(channelData));
  };

  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(ctx.destination);

  const sampleRate = ctx.sampleRate;
  return {
    stop: async () => {
      processor.onaudioprocess = null;
      source.disconnect();
      processor.disconnect();
      silentGain.disconnect();
      for (const track of stream.getTracks()) {
        track.stop();
      }
      await ctx.close();
      return {
        samples: mergeFloat32Chunks(chunks),
        sampleRate,
      };
    },
  };
}

/**
 * Local-only collapsible panel for recording 12 software-interview reference clips.
 * Encodes 16 kHz mono 16-bit WAV files and triggers browser downloads; nothing is uploaded or stored.
 */
export function TestClipRecorder({
  audioSettings,
  startRecorder = defaultStartRecorder,
  triggerDownload = defaultTriggerDownload,
}: TestClipRecorderProps) {
  const [expanded, setExpanded] = useState<boolean>(false);
  const [recordingIndex, setRecordingIndex] = useState<number | null>(null);
  const [clipError, setClipError] = useState<string | null>(null);
  const [lastSaved, setLastSaved] = useState<string | null>(null);

  const activeHandleRef = useRef<ClipRecorderHandle | null>(null);
  const activeSettingsRef = useRef<AudioCaptureSettings | null>(null);

  useEffect(() => {
    return () => {
      const handle = activeHandleRef.current;
      activeHandleRef.current = null;
      if (handle !== null) {
        void handle.stop();
      }
    };
  }, []);

  const handleToggleClip = async (idx: number) => {
    setClipError(null);
    if (recordingIndex === idx) {
      const handle = activeHandleRef.current;
      const recordedSettings = activeSettingsRef.current ?? audioSettings;
      activeHandleRef.current = null;
      activeSettingsRef.current = null;
      setRecordingIndex(null);
      if (handle === null) {
        return;
      }
      try {
        const { samples, sampleRate } = await handle.stop();
        const resampled = resampleToTargetRate(
          samples,
          sampleRate,
          PCM_SAMPLE_RATE,
        );
        const wavBytes = encodeWav16kMono(resampled, PCM_SAMPLE_RATE);
        const filename = buildClipFilename(idx + 1, recordedSettings);
        const blob = new Blob([wavBytes.slice().buffer], { type: "audio/wav" });
        triggerDownload(filename, blob);
        setLastSaved(filename);
      } catch (err) {
        setClipError(
          err instanceof Error ? err.message : "Failed to save recorded clip.",
        );
      }
      return;
    }

    if (recordingIndex !== null) {
      return;
    }

    try {
      const snapshot: AudioCaptureSettings = { ...audioSettings };
      const handle = await startRecorder(snapshot);
      activeHandleRef.current = handle;
      activeSettingsRef.current = snapshot;
      setRecordingIndex(idx);
    } catch (err) {
      setClipError(
        err instanceof Error
          ? err.message
          : "Unable to start microphone recording.",
      );
    }
  };

  const handleDownloadReference = () => {
    const text = buildReferenceTxt(REFERENCE_SENTENCES);
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    triggerDownload("reference.txt", blob);
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
          className="text-left text-xs font-semibold uppercase tracking-wide text-slate-300 transition hover:text-slate-100"
        >
          {expanded ? "▾" : "▸"} Record test clips
        </button>
        {expanded && (
          <button
            type="button"
            onClick={handleDownloadReference}
            className="rounded-md border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            Download reference.txt
          </button>
        )}
      </div>

      {expanded && (
        <div className="mt-4 flex flex-col gap-3">
          <p className="text-xs text-slate-400">
            Clips stay local in your browser (16 kHz mono 16-bit WAV download).
            Uses the current echo cancellation, noise suppression, and auto gain
            checkboxes.
          </p>

          {clipError && (
            <div
              role="alert"
              className="rounded-lg border border-rose-700 bg-rose-950/60 px-3 py-2 text-xs text-rose-200"
            >
              {clipError}
            </div>
          )}

          {lastSaved && (
            <p className="text-xs text-emerald-300">
              Saved locally: {lastSaved}
            </p>
          )}

          <ol className="flex flex-col gap-2">
            {REFERENCE_SENTENCES.map((sentence, idx) => {
              const isThisRecording = recordingIndex === idx;
              const isOtherRecording =
                recordingIndex !== null && recordingIndex !== idx;
              const numLabel = String(idx + 1).padStart(2, "0");
              return (
                <li
                  key={numLabel}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2"
                >
                  <span className="min-w-0 flex-1 text-xs text-slate-200">
                    <span className="mr-2 font-mono text-slate-500">
                      {numLabel}
                    </span>
                    {sentence}
                  </span>
                  <button
                    type="button"
                    disabled={isOtherRecording}
                    aria-label={
                      isThisRecording
                        ? `Stop clip ${numLabel}`
                        : `Record clip ${numLabel}`
                    }
                    onClick={() => void handleToggleClip(idx)}
                    className={`shrink-0 rounded-md px-3 py-1 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-40 ${
                      isThisRecording
                        ? "bg-rose-500 text-slate-950 hover:bg-rose-400"
                        : "border border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700"
                    }`}
                  >
                    {isThisRecording ? "Stop" : "Record"}
                  </button>
                </li>
              );
            })}
          </ol>
        </div>
      )}
    </div>
  );
}
