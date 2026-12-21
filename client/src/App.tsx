import { DevVoicePage } from "./DevVoicePage";

export function App() {
  return (
    <main className="flex min-h-screen flex-col items-center gap-6 bg-slate-950 px-6 py-10 text-slate-100">
      <h1 className="text-4xl font-bold tracking-tight">RepoVoice AI</h1>
      <DevVoicePage />
    </main>
  );
}

export default App;
