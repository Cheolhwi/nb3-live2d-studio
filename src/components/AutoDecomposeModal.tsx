import { useRef, useState } from 'react';
import { CheckCircle2, Download, Loader2, Sparkles, Upload, X, AlertCircle } from 'lucide-react';

interface Props {
  hasServerKey: boolean;
  onClose: () => void;
  onCompleted: (model: { id: string; name: string; rigUrl: string; partCount: number; zipUrl: string }) => void;
}

interface ProgressEvent {
  stage: string;
  layerId?: string;
  status?: string;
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

export function AutoDecomposeModal({ hasServerKey, onClose, onCompleted }: Props) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [modelName, setModelName] = useState<string>('我的新角色');
  const [apiKey, setApiKey] = useState<string>(() => sessionStorage.getItem('nb3_api_key') || '');
  const [alreadyFront, setAlreadyFront] = useState<boolean>(false);

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ completed: number; total: number }>({ completed: 0, total: 18 });
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [doneResult, setDoneResult] = useState<{
    id: string;
    name: string;
    rigUrl: string;
    partCount: number;
    zipUrl: string;
  } | null>(null);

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
      setError('请先选择一张角色立绘图片');
      return;
    }
    if (!hasServerKey && !apiKey.trim()) {
      setError('请输入 Nano Banana 3 API Key（或启动服务端时设置 NB3_API_KEY 环境变量）');
      return;
    }

    if (apiKey.trim()) {
      sessionStorage.setItem('nb3_api_key', apiKey.trim());
    }

    setRunning(true);
    setError(null);
    setDoneResult(null);
    setLogs(['正在提交自动拆件任务...']);
    setProgress({ completed: 0, total: 18 });

    try {
      const res = await fetch('/api/decompose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageDataUrl: previewUrl,
          apiKey: apiKey.trim() || undefined,
          modelName: modelName.trim() || '自定义角色',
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
          setLogs((prev) => [...prev.slice(-60), ev.message!]);
        }
        if (ev.stage === 'complete' && ev.rigUrl && ev.jobId) {
          es.close();
          setRunning(false);
          const result = {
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
          setError(ev.error || '拆件任务执行失败');
        }
      };
      es.onerror = () => {
        es.close();
        setRunning(false);
        setError('与本地拆件后端的连接中断，请确认已通过 `npm run studio` 启动服务。');
      };
    } catch (err) {
      setRunning(false);
      setError(
        err instanceof Error
          ? `${err.message}（若处于纯静态预览模式，请本地执行 npm run studio 启动自动拆件服务）`
          : String(err)
      );
    }
  };

  const pct = Math.min(100, Math.round((progress.completed / Math.max(1, progress.total)) * 100));

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-md p-4"
      onClick={() => !running && onClose()}
    >
      <div
        className="w-full max-w-2xl rounded-2xl border border-white/10 bg-slate-900/95 shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-white/10">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-white">上传立绘 · 自动调用 Nano Banana 3 拆分 Live2D 部件</h2>
          </div>
          <button
            onClick={onClose}
            disabled={running}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 disabled:opacity-40 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Upload Dropzone */}
            <div
              onClick={() => !running && fileInputRef.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                if (running) return;
                const f = e.dataTransfer.files?.[0];
                if (f) handleFile(f);
              }}
              className="relative h-64 rounded-xl border border-dashed border-white/20 hover:border-emerald-400/60 bg-slate-950/60 flex flex-col items-center justify-center p-3 cursor-pointer transition-colors overflow-hidden"
            >
              {previewUrl ? (
                <img src={previewUrl} alt="Preview" className="max-h-full max-w-full object-contain rounded-lg" />
              ) : (
                <div className="text-center space-y-2 text-slate-400">
                  <Upload className="w-8 h-8 mx-auto text-emerald-400/80" />
                  <div className="text-xs font-medium text-slate-200">点击或拖拽上传角色立绘</div>
                  <div className="text-[11px] text-slate-500">支持 PNG / JPG / WebP（正面图或动态立绘均可）</div>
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

            {/* Settings */}
            <div className="space-y-3 text-xs">
              <div>
                <label className="block text-slate-300 mb-1">角色名称</label>
                <input
                  type="text"
                  value={modelName}
                  disabled={running}
                  onChange={(e) => setModelName(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-slate-950/80 border border-white/10 text-slate-100 focus:outline-none focus:border-emerald-400/60"
                />
              </div>

              <div>
                <label className="block text-slate-300 mb-1">
                  Nano Banana 3 API Key {hasServerKey && <span className="text-emerald-400">（服务端已配置，可留空）</span>}
                </label>
                <input
                  type="password"
                  value={apiKey}
                  disabled={running}
                  placeholder={hasServerKey ? '留空将使用服务端 NB3_API_KEY' : '输入 Bearer Token（仅保存在当前会话内存）'}
                  onChange={(e) => setApiKey(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-slate-950/80 border border-white/10 text-slate-100 focus:outline-none focus:border-emerald-400/60 font-mono"
                />
              </div>

              <label className="flex items-start gap-2 pt-1 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={alreadyFront}
                  disabled={running}
                  onChange={(e) => setAlreadyFront(e.target.checked)}
                  className="mt-0.5 accent-emerald-400"
                />
                <span>
                  输入图已是标准正面站姿（勾选则仅做纯品红抠像归一化；未勾选则自动转为正面 A-pose 基准图）
                </span>
              </label>

              <div className="rounded-xl bg-slate-950/60 border border-white/5 p-3 text-[11px] text-slate-400 leading-relaxed">
                全自动 3 阶段流水线：正面基准归一化 → 16 组通用像素锁定部件隔离（含防放大自动重试）→ 2K 反混色抠像与自动地标微件拆分，完成后自动加载至 WebGL2 画布并支持打包下载 ZIP。
              </div>
            </div>
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {(running || logs.length > 0) && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300 flex items-center gap-1.5">
                  {running ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-emerald-400" />
                  ) : doneResult ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                  ) : null}
                  拆件进度 ({progress.completed}/{progress.total})
                </span>
                <span className="font-mono text-emerald-300">{pct}%</span>
              </div>
              <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-emerald-500 to-teal-300 transition-all duration-300"
                  style={{ width: `${pct}%` }}
                />
              </div>
              <div className="h-32 overflow-y-auto rounded-xl bg-slate-950/90 border border-white/5 p-2.5 font-mono text-[11px] text-slate-300 space-y-1">
                {logs.map((line, i) => (
                  <div key={i} className="truncate">
                    {line}
                  </div>
                ))}
              </div>
            </div>
          )}

          {doneResult && (
            <div className="flex items-center justify-between rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
              <span>
                拆件成功！「{doneResult.name}」已生成 <strong>{doneResult.partCount}</strong> 个独立 RGBA 部件并自动载入画布。
              </span>
              <a
                href={doneResult.zipUrl}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-400 text-slate-950 font-semibold hover:bg-emerald-300 transition-colors shrink-0 ml-3"
              >
                <Download className="w-3.5 h-3.5" />
                下载 ZIP 部件包
              </a>
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 px-5 py-3 border-t border-white/10 bg-slate-950/40">
          <button
            onClick={onClose}
            disabled={running}
            className="px-4 py-1.5 rounded-xl text-xs text-slate-300 hover:bg-white/10 disabled:opacity-40 cursor-pointer"
          >
            {doneResult ? '完成并预览' : '取消'}
          </button>
          <button
            onClick={handleStart}
            disabled={running || !previewUrl}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-slate-950 text-xs font-semibold transition-colors cursor-pointer"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            {running ? '自动拆件中...' : '开始自动拆件'}
          </button>
        </div>
      </div>
    </div>
  );
}
