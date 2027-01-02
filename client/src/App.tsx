import { useState } from "react";

import { DevVoicePage } from "./DevVoicePage";
import { LobbyPage } from "./LobbyPage";

type ViewMode = "lobby" | "voice";

export function App() {
  const [view, setView] = useState<ViewMode>("lobby");
  const [activeSessionId, setActiveSessionId] = useState<string | undefined>(
    undefined,
  );
  const [presetAudioMode, setPresetAudioMode] = useState<
    "headphones" | "speakers"
  >("headphones");

  const handleStartInterview = (
    sessionId: string,
    audioMode: "headphones" | "speakers",
  ) => {
    setActiveSessionId(sessionId);
    setPresetAudioMode(audioMode);
    setView("voice");
  };

  return (
    <main className="flex min-h-screen flex-col items-center gap-6 bg-slate-950 px-6 py-10 text-slate-100">
      <div className="flex w-full max-w-3xl flex-wrap items-center justify-between gap-4">
        <h1 className="text-4xl font-bold tracking-tight">RepoVoice AI</h1>
        <nav className="flex gap-2" aria-label="View switch">
          <button
            type="button"
            onClick={() => setView("lobby")}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              view === "lobby"
                ? "bg-emerald-500 text-slate-950"
                : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            Lobby
          </button>
          <button
            type="button"
            onClick={() => setView("voice")}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              view === "voice"
                ? "bg-emerald-500 text-slate-950"
                : "border border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            Dev voice console
          </button>
        </nav>
      </div>
      {view === "lobby" ? (
        <LobbyPage onStartInterview={handleStartInterview} />
      ) : (
        <DevVoicePage
          key={activeSessionId ?? "default"}
          {...(activeSessionId ? { sessionId: activeSessionId } : {})}
          presetAudioMode={presetAudioMode}
        />
      )}
    </main>
  );
}

export default App;
