import { useEffect, useRef, useState } from "react";

import {
  CONSENT_TEXT,
  DEFAULT_LOBBY_API_BASE,
  formatErrorCode,
  formatFallbackReason,
  formatStageLabel,
  readApiErrorCode,
  validateResumeFile,
  type BuildJobView,
  type InterviewSessionResult,
  type RepoCandidate,
  type ScanResumeResult,
} from "./lobby/api";
import { AUDIO_MODE_SETTINGS } from "./voice/audioMode";

export interface LobbyPageProps {
  apiBaseUrl?: string;
  showDevReplay?: boolean;
  fetchFn?: typeof fetch;
  onStartInterview: (
    sessionId: string,
    audioMode: "headphones" | "speakers",
  ) => void;
}

type RepoChoice =
  { kind: "candidate"; url: string } | { kind: "manual" } | { kind: "none" };

const BASE_POLL_MS = 1500;
const MAX_POLL_MS = 6000;

export function LobbyPage({
  apiBaseUrl = DEFAULT_LOBBY_API_BASE,
  showDevReplay = import.meta.env.DEV,
  fetchFn = (input, init) => fetch(input, init),
  onStartInterview,
}: LobbyPageProps) {
  const [resumeFile, setResumeFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  const [scanResult, setScanResult] = useState<ScanResumeResult | null>(null);
  const [repoChoice, setRepoChoice] = useState<RepoChoice>({ kind: "none" });
  const [manualRepoUrl, setManualRepoUrl] = useState("");
  const [consent, setConsent] = useState(false);
  const [useReplay, setUseReplay] = useState(false);

  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<BuildJobView | null>(null);
  const [errorCode, setErrorCode] = useState<string | null>(null);
  const [startingSession, setStartingSession] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const [audioMode, setAudioMode] = useState<"headphones" | "speakers">(
    "headphones",
  );
  const [micActive, setMicActive] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [micError, setMicError] = useState<string | null>(null);

  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pollDelayRef = useRef<number>(BASE_POLL_MS);
  const unmountedRef = useRef(false);
  const micStreamRef = useRef<MediaStream | null>(null);
  const micCtxRef = useRef<AudioContext | null>(null);
  const micRafRef = useRef<number | null>(null);

  const clearPollTimer = () => {
    if (pollTimerRef.current !== null) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const stopMicCheck = () => {
    if (micRafRef.current !== null) {
      cancelAnimationFrame(micRafRef.current);
      micRafRef.current = null;
    }
    if (micStreamRef.current !== null) {
      for (const track of micStreamRef.current.getTracks()) {
        track.stop();
      }
      micStreamRef.current = null;
    }
    if (micCtxRef.current !== null) {
      void micCtxRef.current.close();
      micCtxRef.current = null;
    }
    setMicActive(false);
    setMicLevel(0);
  };

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      clearPollTimer();
      stopMicCheck();
    };
  }, []);

  const schedulePoll = (activeJobId: string) => {
    clearPollTimer();
    const delay = pollDelayRef.current;
    pollTimerRef.current = setTimeout(() => {
      void pollJob(activeJobId);
    }, delay);
  };

  const pollJob = async (activeJobId: string) => {
    try {
      const resp = await fetchFn(`${apiBaseUrl}/dev/build-jobs/${activeJobId}`);
      if (unmountedRef.current) {
        return;
      }
      if (!resp.ok) {
        const code = await readApiErrorCode(resp);
        setErrorCode(code);
        setJobId(null);
        return;
      }
      const view = (await resp.json()) as BuildJobView;
      if (unmountedRef.current) {
        return;
      }
      setJob(view);
      if (view.status === "done") {
        clearPollTimer();
        return;
      }
      if (view.status === "failed") {
        clearPollTimer();
        setErrorCode(view.error_code ?? "internal_error");
        return;
      }
      if (view.status === "cancelled") {
        clearPollTimer();
        setJobId(null);
        setJob(null);
        return;
      }
      pollDelayRef.current = Math.min(MAX_POLL_MS, pollDelayRef.current + 300);
      schedulePoll(activeJobId);
    } catch {
      if (unmountedRef.current) {
        return;
      }
      pollDelayRef.current = Math.min(MAX_POLL_MS, pollDelayRef.current * 1.5);
      schedulePoll(activeJobId);
    }
  };

  const handleFileChange = async (file: File | null) => {
    clearPollTimer();
    setJobId(null);
    setJob(null);
    setErrorCode(null);
    setScanResult(null);
    if (!file) {
      setResumeFile(null);
      setFileError(null);
      return;
    }
    const validationErr = validateResumeFile(file);
    if (validationErr) {
      setResumeFile(null);
      setFileError(validationErr);
      return;
    }
    setResumeFile(file);
    setFileError(null);
    setScanning(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await fetchFn(`${apiBaseUrl}/dev/scan-resume`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) {
        setErrorCode(await readApiErrorCode(resp));
        return;
      }
      const result = (await resp.json()) as ScanResumeResult;
      setScanResult(result);
      const first = result.repo_candidates[0];
      if (first) {
        setRepoChoice({ kind: "candidate", url: first.url });
      } else {
        setRepoChoice({ kind: "none" });
      }
    } catch {
      setErrorCode("internal_error");
    } finally {
      setScanning(false);
    }
  };

  const selectedRepoUrl = (): string | null => {
    if (repoChoice.kind === "candidate") {
      return repoChoice.url;
    }
    if (repoChoice.kind === "manual") {
      const trimmed = manualRepoUrl.trim();
      return trimmed ? trimmed : null;
    }
    return null;
  };

  const handlePrepare = async () => {
    if (!resumeFile) {
      setFileError("Please choose a resume PDF first.");
      return;
    }
    if (!consent) {
      setErrorCode("consent_required");
      return;
    }
    setErrorCode(null);
    setJob(null);
    setSubmitting(true);
    pollDelayRef.current = BASE_POLL_MS;
    try {
      const form = new FormData();
      form.append("file", resumeFile);
      form.append("consent", "true");
      const repoUrl = selectedRepoUrl();
      if (repoUrl) {
        form.append("repo_url", repoUrl);
      }
      if (showDevReplay && useReplay) {
        form.append("replay", "true");
      }
      const resp = await fetchFn(`${apiBaseUrl}/dev/build-jobs`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) {
        setErrorCode(await readApiErrorCode(resp));
        return;
      }
      const created = (await resp.json()) as { job_id: string };
      setJobId(created.job_id);
      void pollJob(created.job_id);
    } catch {
      setErrorCode("internal_error");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    clearPollTimer();
    const activeId = jobId ?? job?.job_id ?? null;
    setJobId(null);
    setJob(null);
    setErrorCode(null);
    if (!activeId) {
      return;
    }
    try {
      await fetchFn(`${apiBaseUrl}/dev/build-jobs/${activeId}`, {
        method: "DELETE",
      });
    } catch {
      // best-effort cancel
    }
  };

  const handleRetry = () => {
    clearPollTimer();
    setJobId(null);
    setJob(null);
    setErrorCode(null);
  };

  const handleStartMicCheck = async () => {
    if (micActive) {
      stopMicCheck();
      return;
    }
    setMicError(null);
    try {
      const preset = AUDIO_MODE_SETTINGS[audioMode];
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: preset.echoCancellation,
          noiseSuppression: preset.noiseSuppression,
          autoGainControl: preset.autoGainControl,
        },
      });
      micStreamRef.current = stream;
      const ctx = new AudioContext();
      micCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);
      setMicActive(true);
      const tick = () => {
        analyser.getByteTimeDomainData(data);
        let sumSq = 0;
        for (const val of data) {
          const norm = (val - 128) / 128;
          sumSq += norm * norm;
        }
        const rms = Math.sqrt(sumSq / data.length);
        setMicLevel(Math.min(100, Math.round(rms * 260)));
        micRafRef.current = requestAnimationFrame(tick);
      };
      micRafRef.current = requestAnimationFrame(tick);
    } catch {
      setMicError("Could not access microphone. Check browser permissions.");
    }
  };

  const handleStartSession = async () => {
    const activeId = job?.job_id ?? jobId;
    if (!activeId) {
      return;
    }
    setStartingSession(true);
    setErrorCode(null);
    stopMicCheck();
    try {
      const resp = await fetchFn(`${apiBaseUrl}/dev/interview-sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: activeId }),
      });
      if (!resp.ok) {
        setErrorCode(await readApiErrorCode(resp));
        return;
      }
      const data = (await resp.json()) as InterviewSessionResult;
      onStartInterview(data.session_id, audioMode);
    } catch {
      setErrorCode("internal_error");
    } finally {
      setStartingSession(false);
    }
  };

  const isRunning =
    job !== null && (job.status === "queued" || job.status === "running");
  const isDone = job !== null && job.status === "done";
  const canPrepare =
    resumeFile !== null &&
    consent &&
    !scanning &&
    !submitting &&
    !isRunning &&
    !isDone;

  return (
    <section
      data-testid="lobby-page"
      className="mx-auto flex w-full max-w-3xl flex-col gap-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl"
    >
      <div>
        <h2 className="text-lg font-semibold text-slate-100">
          Prepare Your Interview
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Upload your resume PDF, confirm your repository, and we will prepare
          grounded interview questions in memory only.
        </p>
      </div>

      {/* Step 1: Resume PDF upload */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
        <label className="block text-xs font-semibold uppercase tracking-wide text-slate-400">
          1. Resume PDF
          <input
            type="file"
            accept=".pdf,application/pdf"
            aria-label="Resume PDF"
            onChange={(e) => void handleFileChange(e.target.files?.[0] ?? null)}
            className="mt-2 block w-full text-sm text-slate-200 file:mr-4 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-slate-100 hover:file:bg-slate-700"
          />
        </label>
        {scanning && (
          <p className="mt-2 text-xs text-sky-300">
            Scanning your resume for GitHub links...
          </p>
        )}
        {fileError && (
          <p role="alert" className="mt-2 text-xs text-rose-300">
            {fileError}
          </p>
        )}
      </div>

      {/* Step 2: RepoConfirmCard */}
      {scanResult && (
        <div
          data-testid="repo-confirm-card"
          className="rounded-xl border border-slate-800 bg-slate-950/70 p-4"
        >
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
            2. Confirm Repository
          </h3>
          <div className="space-y-2 text-sm text-slate-200">
            {scanResult.repo_candidates.map((cand: RepoCandidate) => (
              <label key={cand.url} className="flex items-center gap-2">
                <input
                  type="radio"
                  name="repo-choice"
                  checked={
                    repoChoice.kind === "candidate" &&
                    repoChoice.url === cand.url
                  }
                  onChange={() =>
                    setRepoChoice({ kind: "candidate", url: cand.url })
                  }
                />
                <span className="font-mono text-xs">{cand.url}</span>
                <span className="text-[11px] text-slate-500">
                  ({cand.source}, p.{cand.page})
                </span>
              </label>
            ))}

            <label className="flex items-center gap-2">
              <input
                type="radio"
                name="repo-choice"
                checked={repoChoice.kind === "manual"}
                onChange={() => setRepoChoice({ kind: "manual" })}
              />
              <span>Enter a repository URL manually</span>
            </label>
            {repoChoice.kind === "manual" && (
              <input
                type="url"
                value={manualRepoUrl}
                onChange={(e) => setManualRepoUrl(e.target.value)}
                placeholder="https://github.com/owner/repo"
                className="ml-6 w-full max-w-md rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
              />
            )}

            <label className="flex items-center gap-2">
              <input
                type="radio"
                name="repo-choice"
                checked={repoChoice.kind === "none"}
                onChange={() => setRepoChoice({ kind: "none" })}
              />
              <span>No repository, interview me on my resume</span>
            </label>
          </div>
        </div>
      )}

      {/* Step 3: Consent */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
        <label className="flex items-start gap-3 text-xs leading-relaxed text-slate-300">
          <input
            type="checkbox"
            checked={consent}
            onChange={(e) => {
              setConsent(e.target.checked);
              if (e.target.checked && errorCode === "consent_required") {
                setErrorCode(null);
              }
            }}
            className="mt-0.5 rounded border-slate-700 bg-slate-900"
          />
          <span>{CONSENT_TEXT}</span>
        </label>
        {showDevReplay && (
          <label className="mt-3 flex items-center gap-2 text-xs text-amber-300">
            <input
              type="checkbox"
              checked={useReplay}
              onChange={(e) => setUseReplay(e.target.checked)}
              className="rounded border-slate-700 bg-slate-900"
            />
            <span>Use saved build (dev replay)</span>
          </label>
        )}
      </div>

      {/* Actions */}
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => void handlePrepare()}
          disabled={!canPrepare}
          className="rounded-lg bg-emerald-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Prepare my interview
        </button>
        {(isRunning || submitting) && (
          <button
            type="button"
            onClick={() => void handleCancel()}
            className="rounded-lg border border-slate-600 bg-slate-800 px-4 py-2 text-sm font-semibold text-slate-100 transition hover:bg-slate-700"
          >
            Cancel
          </button>
        )}
      </div>

      {/* Progress UI */}
      {isRunning && job && (
        <div
          data-testid="lobby-progress"
          className="rounded-xl border border-sky-800 bg-sky-950/40 p-4 text-sm text-sky-100"
        >
          <div className="flex items-center justify-between gap-2">
            <span data-testid="lobby-stage-label" className="font-medium">
              {formatStageLabel(job.stage, job.stage_done, job.stage_total)}
            </span>
            <span className="font-mono text-xs text-sky-300">
              {job.elapsed_s.toFixed(1)}s
            </span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full bg-sky-400 transition-all"
              style={{
                width: `${Math.min(
                  100,
                  Math.max(
                    8,
                    Math.round(
                      (job.stage_done / Math.max(1, job.stage_total)) * 100,
                    ),
                  ),
                )}%`,
              }}
            />
          </div>
        </div>
      )}

      {/* Error UI */}
      {errorCode && (
        <div
          role="alert"
          data-testid="lobby-error"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-700 bg-rose-950/60 p-4 text-sm text-rose-200"
        >
          <span>{formatErrorCode(errorCode)}</span>
          <button
            type="button"
            onClick={handleRetry}
            className="rounded-lg border border-rose-500 px-3 py-1 text-xs font-semibold text-rose-100 hover:bg-rose-900"
          >
            Retry
          </button>
        </div>
      )}

      {/* Done summary + Mic check + Start */}
      {isDone && job && (
        <div
          data-testid="lobby-done"
          className="space-y-4 rounded-xl border border-emerald-700/70 bg-emerald-950/20 p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-emerald-200">
                Your interview is ready
              </h3>
              <p className="text-xs text-slate-300">
                Mode:{" "}
                <strong data-testid="lobby-mode">
                  {job.mode === "github" ? "Repository-based" : "Resume-based"}
                </strong>
                {job.project_name ? ` — ${job.project_name}` : ""}
              </p>
            </div>
            <span className="rounded border border-emerald-700 px-2 py-0.5 font-mono text-xs text-emerald-200">
              {job.node_count} topics
            </span>
          </div>

          {job.fallback_reason && (
            <p className="rounded-lg border border-amber-700/70 bg-amber-950/40 px-3 py-2 text-xs text-amber-200">
              {formatFallbackReason(job.fallback_reason)}
            </p>
          )}

          {job.topics.length > 0 && (
            <div>
              <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-400">
                Topics we will cover
              </h4>
              <ul
                data-testid="lobby-topics"
                className="list-disc space-y-1 pl-5 text-xs text-slate-200"
              >
                {job.topics.map((topic, idx) => (
                  <li key={`${topic}-${idx}`}>{topic}</li>
                ))}
              </ul>
            </div>
          )}

          {job.warnings.length > 0 && (
            <div className="space-y-1 rounded-lg border border-amber-700/70 bg-amber-950/40 p-3 text-xs text-amber-200">
              {job.warnings.map((w, idx) => (
                <p key={`${w.path}-${w.line}-${idx}`}>
                  Something in {w.path}:{w.line} looks like a secret. Rotate it
                  if it is real.
                </p>
              ))}
            </div>
          )}

          {/* Mic check panel */}
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs text-slate-300">
                <p className="font-semibold text-slate-200">Mic check</p>
                <p className="text-slate-400">
                  Use headphones if possible so your mic doesn&apos;t pick up
                  the interviewer&apos;s voice.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <select
                  aria-label="Audio mode"
                  value={audioMode}
                  onChange={(e) =>
                    setAudioMode(
                      e.target.value === "speakers" ? "speakers" : "headphones",
                    )
                  }
                  className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-100"
                >
                  <option value="headphones">Headphones</option>
                  <option value="speakers">Speakers</option>
                </select>
                <button
                  type="button"
                  onClick={() => void handleStartMicCheck()}
                  className="rounded border border-slate-600 bg-slate-800 px-3 py-1 text-xs font-semibold text-slate-100 hover:bg-slate-700"
                >
                  {micActive ? "Stop mic test" : "Test mic"}
                </button>
              </div>
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                data-testid="mic-level-bar"
                className="h-full bg-emerald-400 transition-all"
                style={{ width: `${micLevel}%` }}
              />
            </div>
            {micError && (
              <p className="mt-1 text-xs text-rose-300">{micError}</p>
            )}
          </div>

          <button
            type="button"
            onClick={() => void handleStartSession()}
            disabled={startingSession}
            className="rounded-lg bg-emerald-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
          >
            {startingSession ? "Starting..." : "Start interview"}
          </button>
        </div>
      )}
    </section>
  );
}
