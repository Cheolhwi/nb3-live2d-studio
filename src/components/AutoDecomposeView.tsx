import { useRef, useState } from 'react';

interface CompletedModel {
  id: string;
  name: string;
  rigUrl: string;
  partCount: number;
  zipUrl: string;
}

interface Props {
  hasServerKey: boolean;
  onCompleted: (model: CompletedModel) => void;
  onBackToStage: () => void;
}

interface ProgressEvent {
  stage: string;
  completed?: number;
  total?: number;
  message?: string;
  jobId?: string;
  rigUrl?: string;
  zipUrl?: string;
  partCount?: number;
  modelName?: string;
  error?: string;
}

export function AutoDecomposeView({ hasServerKey, onCompleted, onBackToStage }: Props) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [modelName, setModelName] = useState<string>('Untitled Character');
  const [apiKey, setApiKey] = useState<string>(() => sessionStorage.getItem('nb3_api_key') || '');
  const [alreadyFront, setAlreadyFront] = useState<boolean>(false);

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState({ completed: 0, total: 18 });
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [doneResult, setDoneResult] = useState<CompletedModel | null>(null);

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPreviewUrl(reader.result);
        const base = file.name.replace(/\.[^.]+$/, '');
        if (base) setModelName(base);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleStart = async () => {
    if (!previewUrl) {
      setError('Select a front-facing character image first.');
      return;
    }
    if (!hasServerKey && !apiKey.trim()) {
      setError('Enter Nano Banana 3 API Key (or start server with NB3_API_KEY env).');
      return;
    }
    if (apiKey.trim()) {
      sessionStorage.setItem('nb3_api_key', apiKey.trim());
    }

    setRunning(true);
    setError(null);
    setDoneResult(null);
    setLogs(['Submitting auto-decomposition job...']);
    setProgress({ completed: 0, total: 18 });

    try {
      const res = await fetch('/api/decompose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageDataUrl: previewUrl,
          apiKey: apiKey.trim() || undefined,
          modelName: modelName.trim() || 'Untitled Character',
          alreadyFront,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      const es = new EventSource(`/api/jobs/${data.jobId}/events`);
      es.onmessage = (evt) => {
        const ev = JSON.parse(evt.data) as ProgressEvent;
        if (typeof ev.completed === 'number' && typeof ev.total === 'number') {
          setProgress({ completed: ev.completed, total: ev.total });
        }
        if (ev.message) {
          setLogs((prev) => [...prev.slice(-40), ev.message!]);
        }
        if (ev.stage === 'complete' && ev.rigUrl && ev.jobId) {
          es.close();
          setRunning(false);
          const result: CompletedModel = {
            id: ev.jobId,
            name: ev.modelName || modelName,
            rigUrl: ev.rigUrl,
            partCount: ev.partCount ?? 0,
            zipUrl: ev.zipUrl || `/api/models/${ev.jobId}/zip`,
          };
          setDoneResult(result);
          onCompleted(result);
        } else if (ev.stage === 'error') {
          es.close();
          setRunning(false);
          setError(ev.error || 'Decomposition failed.');
        }
      };
      es.onerror = () => {
        es.close();
        setRunning(false);
        setError('Connection to local server lost. Start with `npm run studio`.');
      };
    } catch (err) {
      setRunning(false);
      setError(
        err instanceof Error
          ? `${err.message} (Run \`npm run studio\` locally to enable the NB3 backend)`
          : String(err)
      );
    }
  };

  const ratio = Math.min(1, progress.completed / Math.max(1, progress.total));

  return (
    <div
      className="w-full h-full bg-paper overflow-y-auto mask-rail view-enter"
      style={{
        paddingTop: 'calc(var(--pad) + 46px)',
        paddingBottom: 'var(--pad)',
        paddingLeft: 'calc(var(--pad) + var(--side) + 48px)',
        paddingRight: 'var(--pad)',
      }}
    >
      <div className="max-w-4xl grid grid-cols-1 md:grid-cols-12 gap-10">
        {/* Left column: Image Upload Frame (bounded cleanly within viewport height) */}
        <div className="md:col-span-5">
          <div className="flex items-baseline justify-between mb-3">
            <span className="text-[var(--grey)]">Input Reference</span>
            <span className="num text-[10px] text-[var(--grey)]">3:4 · PNG / JPG</span>
          </div>

          <div
            onClick={() => !running && fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (running) return;
              const f = e.dataTransfer.files?.[0];
              if (f) handleFile(f);
            }}
            className="w-full max-w-[320px] aspect-[3/4] max-h-[430px] bg-[var(--soft)] border border-[var(--line)] hover:border-[var(--ink)] transition-colors duration-300 flex items-center justify-center p-6 cursor-pointer overflow-hidden"
          >
            {previewUrl ? (
              <img src={previewUrl} alt="Reference" className="max-w-full max-h-full object-contain" />
            ) : (
              <div className="text-center space-y-3">
                <div className="text-[var(--ink)]">Drop or select image</div>
                <div className="cjk-body !text-center">
                  上传任意正面立绘或角色设定图
                </div>
              </div>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
              }}
            />
          </div>
        </div>

        {/* Right column: Swiss 2-col Editorial Metadata & Controls */}
        <div className="md:col-span-7 flex flex-col justify-between md:border-l md:border-[var(--line)] md:pl-9">
          <div className="space-y-8">
            <div>
              <div className="text-[var(--ink)] font-bold mb-2">
                Nano Banana 3 Auto-Decomposition
              </div>
              <p className="cjk-body">
                上传角色正面立绘后，系统将自动执行纯品红正交抠像基准归一化、16 组像素锁定隔离与遮挡补全（含防放大自动重试及 4 req/min 节流）、以及 2K 级反混色自动地标拆件，生成 35–45 个独立 RGBA 部件并直接载入 WebGL2 画布。
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-6">
              <div>
                <label className="block text-[var(--grey)] mb-2">Character Name</label>
                <input
                  type="text"
                  value={modelName}
                  disabled={running}
                  onChange={(e) => setModelName(e.target.value)}
                  className="w-full pb-2 border-b border-[var(--line)] focus:border-[var(--ink)] focus:outline-none text-[var(--ink)] transition-colors"
                />
              </div>

              <div>
                <label className="block text-[var(--grey)] mb-2">
                  API Key {hasServerKey ? '(Server env ready)' : '(Session only)'}
                </label>
                <input
                  type="password"
                  value={apiKey}
                  disabled={running}
                  placeholder={hasServerKey ? 'Optional — using NB3_API_KEY' : 'Bearer Token'}
                  onChange={(e) => setApiKey(e.target.value)}
                  className="w-full pb-2 border-b border-[var(--line)] focus:border-[var(--ink)] focus:outline-none text-[var(--ink)] transition-colors"
                />
              </div>

              <div>
                <div className="text-[var(--grey)] mb-2">Input Pose Mode</div>
                <div className="flex items-center gap-5 pt-1">
                  <button
                    type="button"
                    disabled={running}
                    onClick={() => setAlreadyFront(false)}
                    className={`ed-toggle ${!alreadyFront ? 'is-active' : ''}`}
                  >
                    Normalize to A-Pose
                  </button>
                  <button
                    type="button"
                    disabled={running}
                    onClick={() => setAlreadyFront(true)}
                    className={`ed-toggle ${alreadyFront ? 'is-active' : ''}`}
                  >
                    Already Front
                  </button>
                </div>
              </div>

              <div>
                <div className="text-[var(--grey)] mb-2">Pipeline</div>
                <div className="text-[var(--ink)] num pt-1">16 NB3 Layers → ~40 RGBA Parts</div>
              </div>
            </div>

            {/* Action links */}
            <div className="flex items-center gap-8 pt-2 border-t border-[var(--line)]">
              <button
                onClick={handleStart}
                disabled={running || !previewUrl}
                className="text-[var(--ink)] font-bold hover:italic disabled:text-[var(--grey)] disabled:cursor-not-allowed cursor-pointer transition-colors"
              >
                {running ? 'Decomposing...' : 'Start Auto-Decompose →'}
              </button>

              {doneResult && (
                <>
                  <a href={doneResult.zipUrl} className="ed-toggle text-[var(--ink)] hover:italic">
                    Download ZIP ({doneResult.partCount} parts)
                  </a>
                  <button onClick={onBackToStage} className="ed-toggle text-[var(--ink)] italic">
                    Open in Stage
                  </button>
                </>
              )}

              {!doneResult && (
                <button onClick={onBackToStage} disabled={running} className="ed-toggle">
                  Back to Stage
                </button>
              )}
            </div>

            {error && (
              <div className="border-l border-[var(--ink)] pl-3 text-[11px] text-[var(--ink)] leading-relaxed">
                {error}
              </div>
            )}

            {/* Hairline 1px Progress Bar & Tabular Log Stream */}
            {(running || logs.length > 0) && (
              <div className="space-y-3 pt-2">
                <div className="flex items-baseline justify-between text-[11px]">
                  <span className="text-[var(--grey)]">Progress</span>
                  <span className="num text-[var(--ink)]">
                    {String(progress.completed).padStart(2, '0')}/{String(progress.total).padStart(2, '0')}
                  </span>
                </div>
                <div className="w-full h-px bg-[var(--line)] overflow-hidden">
                  <div
                    className="h-full bg-[var(--ink)] origin-left transition-transform duration-500"
                    style={{
                      transform: `scaleX(${ratio})`,
                      transitionTimingFunction: 'var(--ease-out)',
                    }}
                  />
                </div>
                <div className="max-h-44 overflow-y-auto pt-2 space-y-1.5 text-[11px] text-[var(--grey)]">
                  {logs.map((line, i) => (
                    <div key={i} className="num truncate">
                      {line}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="pt-10 mt-10 border-t border-[var(--line)] flex items-baseline justify-between text-[10px] text-[var(--grey)]">
            <span>NB3 / L2D · Universal Pipeline</span>
            <span className="num">Chroma #FF00FF · Unmix · Auto-Landmark</span>
          </div>
        </div>
      </div>
    </div>
  );
}
