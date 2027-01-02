export const DEFAULT_LOBBY_API_BASE = "http://127.0.0.1:8000";
export const MAX_RESUME_PDF_BYTES = 5 * 1024 * 1024;

export const CONSENT_TEXT =
  "My resume text (email, phone and links removed) and selected code snippets (secrets removed) will be processed by third-party AI providers to prepare questions. Audio is processed by a speech provider. Nothing is stored after the session.";

export interface RepoCandidate {
  url: string;
  source: string;
  page: number;
}

export interface ScanResumeResult {
  repo_candidates: RepoCandidate[];
  filtered_out: Record<string, unknown>[];
  page_count: number;
  char_count: number;
}

export interface SecretWarning {
  path: string;
  rule: string;
  severity: "HIGH" | "LOW";
  line: number;
}

export interface CrossCheckItem {
  technology: string;
  status: "found" | "missing" | "not_detectable";
  confidence: "high" | "medium";
}

export type BuildJobStatus =
  "queued" | "running" | "done" | "failed" | "cancelled";

export interface BuildJobView {
  job_id: string;
  status: BuildJobStatus;
  stage: string;
  stage_done: number;
  stage_total: number;
  stage_timings: Record<string, number>;
  elapsed_s: number;
  error_code: string | null;
  fallback_reason: string | null;
  mode: "github" | "resume_only" | null;
  project_name: string | null;
  node_count: number;
  topics: string[];
  warnings: SecretWarning[];
  cross_check: CrossCheckItem[];
  stats: Record<string, unknown> | null;
}

export interface InterviewSessionResult {
  session_id: string;
  expires_in_s: number;
}

export function formatStageLabel(
  stage: string,
  done: number,
  total: number,
): string {
  switch (stage) {
    case "queued":
      return "waiting in line";
    case "scanning_resume":
      return "scanning your resume";
    case "cloning":
      return "fetching your repository";
    case "indexing":
      return "analyzing your code";
    case "extracting_claims":
      return "reading your projects";
    case "planning":
      return "planning questions";
    case "generating_nodes": {
      const safeTotal = Math.max(1, total);
      const current = Math.min(safeTotal, Math.max(1, done || 1));
      return `writing question ${current} of ${safeTotal}`;
    }
    case "validating":
      return "checking questions";
    case "preparing_voice":
      return "getting ready";
    case "done":
      return "ready";
    default:
      return stage.replaceAll("_", " ");
  }
}

export function formatFallbackReason(reason: string): string {
  switch (reason) {
    case "clone_failed":
    case "private_or_not_found":
    case "repo_not_found":
      return "Your repository is private or not found, so we'll focus on your resume.";
    case "clone_timeout":
      return "Fetching your repository took too long, so we'll focus on your resume.";
    case "repo_too_large":
      return "Your repository exceeded the size limit, so we'll focus on your resume.";
    case "unsupported_repo":
      return "No supported JS/TS/Python code was found in the repository, so we'll focus on your resume.";
    case "invalid_repo_url":
      return "That repository link wasn't a valid GitHub repository URL, so we'll focus on your resume.";
    default:
      return "We couldn't analyze the repository, so we'll focus on your resume.";
  }
}

export function formatErrorCode(code: string | null): string {
  switch (code) {
    case "consent_required":
      return "Please check the consent box before preparing your interview.";
    case "invalid_pdf":
      return "Please upload a valid PDF resume (up to 5 MB and 10 pages).";
    case "invalid_repo_url":
      return "Please enter a valid GitHub repository URL (https://github.com/owner/repo).";
    case "queue_full":
      return "The interview builder is busy right now. Please try again in a moment.";
    case "claims_unavailable":
      return "We couldn't read your resume projects right now. Please try again.";
    case "insufficient_nodes":
      return "We couldn't prepare enough grounded questions. Try adding a repository or another PDF.";
    case "quota_low":
      return "The AI provider quota is low right now. Please try again later.";
    case "builder_unavailable":
      return "The question builder service is temporarily unavailable. Please try again.";
    case "budget_exceeded":
      return "Preparing this interview reached its safety limit. Please try again.";
    case "replay_unavailable":
      return "Saved dev build drafts were not found. Disable dev replay or add drafts files.";
    case "internal_error":
    default:
      return "Something went wrong while preparing your interview. Please try again.";
  }
}

export function validateResumeFile(file: File): string | null {
  const nameLower = file.name.toLowerCase();
  const isPdfType = file.type === "application/pdf" || file.type === "";
  if (!nameLower.endsWith(".pdf") && file.type !== "application/pdf") {
    return "Please choose a PDF file.";
  }
  if (!isPdfType) {
    return "Only PDF files are supported.";
  }
  if (file.size === 0) {
    return "The selected file is empty.";
  }
  if (file.size > MAX_RESUME_PDF_BYTES) {
    return "Resume PDF must be 5 MB or smaller.";
  }
  return null;
}

export async function readApiErrorCode(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // ignore non-JSON error bodies
  }
  if (resp.status === 429) {
    return "queue_full";
  }
  return "internal_error";
}
