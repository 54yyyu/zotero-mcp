import type { Dictation, Proc, Spawner } from "../types.ts";

// PowerShell loads the local speech engine once. Neither loading the grammar nor
// waiting for a command connects an input device. Only a button press sends start.
export const WINDOWS_DICTATION = String.raw`
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
Add-Type -ReferencedAssemblies ([System.Speech.Recognition.SpeechRecognitionEngine].Assembly.Location) -TypeDefinition @'
using System;
using System.Collections.Concurrent;
using System.Linq;
using System.Text;
using System.Threading;
using System.Speech.Recognition;

public static class LocalDictation {
    public static void Run() {
        Console.OutputEncoding = new UTF8Encoding(false);
        var engines = SpeechRecognitionEngine.InstalledRecognizers();
        var language = System.Globalization.CultureInfo.CurrentUICulture;
        var engine = engines.FirstOrDefault(r => r.Culture.Equals(language))
            ?? engines.FirstOrDefault(r => r.Culture.TwoLetterISOLanguageName == language.TwoLetterISOLanguageName)
            ?? engines.First();
        using (var input = new SpeechRecognitionEngine(engine)) {
            input.LoadGrammar(new DictationGrammar());
            var commands = new BlockingCollection<string>();
            var reader = new Thread(() => {
                string line;
                while ((line = Console.ReadLine()) != null) {
                    if (line == "start" || line == "stop") commands.Add(line);
                }
                commands.Add("exit");
            });
            reader.IsBackground = true;
            reader.Start();
            input.SpeechRecognized += (s, e) => Console.WriteLine("text " + e.Result.Text);
            input.RecognizeCompleted += (s, e) => commands.Add(e.Error == null ? "done" : "error");
            Console.WriteLine("warm");
            while (true) {
                string command = commands.Take();
                if (command == "exit") return;
                if (command != "start") continue;
                input.SetInputToDefaultAudioDevice();
                input.RecognizeAsync(RecognizeMode.Multiple);
                Console.WriteLine("ready");
                if (!commands.TryTake(out command, 90000) || command == "stop") {
                    input.RecognizeAsyncStop();
                    if (!commands.TryTake(out command, 3000)) return;
                }
                if (command != "done") return;
                input.SetInputToNull();
                Console.WriteLine("done");
            }
        }
    }
}
'@
[LocalDictation]::Run()
`;

interface Capture {
  ready(): void;
  phrase(text: string): void;
  resolve(): void;
  reject(e: Error): void;
  state: "waiting" | "starting" | "listening" | "stopping";
}

interface Worker {
  proc?: Proc;
  warm: boolean;
  capture?: Capture;
  timer?: ReturnType<typeof setTimeout>;
}

/** One recognizer per visible panel. It releases the device between utterances,
 * and the process on hide or after five idle minutes. */
export function createDictation(spawner: Spawner) {
  let worker: Worker | undefined;

  function close(w = worker, failed = false): void {
    if (!w || worker !== w) return;
    worker = undefined;
    clearTimeout(w.timer);
    if (w.proc) void w.proc.kill().catch(() => {});
    if (failed && w.capture?.state !== "stopping") w.capture?.reject(new Error("Windows dictation failed"));
    else w.capture?.resolve();
  }

  function timeout(w: Worker, ms: number): void {
    clearTimeout(w.timer);
    w.timer = setTimeout(() => close(w, true), ms);
  }

  function begin(w: Worker): void {
    const c = w.capture;
    if (!w.warm || !w.proc || c?.state !== "waiting") return;
    c.state = "starting";
    timeout(w, 12_000);
    w.proc.write("start\n");
  }

  function receive(w: Worker, line: string): void {
    if (worker !== w) return;
    if (line === "warm") {
      w.warm = true;
      timeout(w, 300_000);
      begin(w);
      return;
    }
    const c = w.capture;
    if (!c) return;
    if (line === "ready" && c.state === "starting") {
      c.state = "listening";
      timeout(w, 96_000);
      c.ready();
    } else if (line.startsWith("text ") && line.slice(5).trim()) {
      c.phrase(line.slice(5).trim());
    } else if (line === "done") {
      w.capture = undefined;
      timeout(w, 300_000);
      c.resolve();
    }
  }

  async function launch(w: Worker): Promise<void> {
    const env = await spawner.baseEnv();
    if (worker !== w) return;
    const exe = (env.SystemRoot || "C:\\Windows") + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
    const p = await spawner.spawn(exe, ["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", WINDOWS_DICTATION], { env });
    if (worker !== w) { await p.kill(); return; }
    w.proc = p;
    p.onStdoutLine(line => receive(w, line.trim()));
    await p.exited;
    await p.drained;
    w.proc = undefined;
    close(w, true);
  }

  function prepare(): Worker {
    if (!worker) {
      const w: Worker = worker = { warm: false };
      timeout(w, 30_000);
      void launch(w).catch(() => close(w, true));
    } else if (worker.warm && !worker.capture) timeout(worker, 300_000);
    return worker;
  }

  function dictate(ready: () => void, phrase: (text: string) => void): Dictation {
    // A chat switch may still be draining the previous utterance. Never give
    // its final phrases to the new draft.
    if (worker?.capture) close();
    const w = prepare();
    const done = new Promise<void>((resolve, reject) => {
      w.capture = { ready, phrase, resolve, reject, state: "waiting" };
    });
    const capture = w.capture!;
    begin(w);
    return { done, stop() {
      if (worker !== w || w.capture !== capture || capture.state === "stopping") return;
      if (capture.state !== "listening") { close(w); return; }
      capture.state = "stopping";
      timeout(w, 4000);
      w.proc!.write("stop\n");
    } };
  }

  return { warm() { prepare(); }, dictate, close() { close(); } };
}
