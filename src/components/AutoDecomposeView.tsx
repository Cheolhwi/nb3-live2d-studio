import { useRef, useState } from 'react';

interface CompletedModel {
  id: string;
  name: string;
  rigUrl: string;
  partCount: number;
  zipUrl: string;
}

interface Props {
  serverOnline: boolean;
  hasServerKey: boolean;
  onCompleted: (model: CompletedModel) => void;
  onBackToStage: () => void;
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

const LAYER_ITEMS = [
  { id: 'master_front', label: '正面基准图' },
  { id: 'face_base', label: '无耳干净脸模' },
  { id: 'body_inner', label: '内搭躯干与腿' },
  { id: 'outerwear', label: '外套主体' },
  { id: 'arms_sleeves', label: '双臂与袖子' },
  { id: 'arms_raised', label: '举手挥舞双臂' },
  { id: 'back_hair', label: '后发轮廓' },
  { id: 'hair_bangs', label: '前刘海发冠' },
  { id: 'hair_sides', label: '左右侧发' },
  { id: 'headgear', label: '头饰与兽耳' },
  { id: 'ears_human', label: '人耳与耳环' },
  { id: 'accessories_back', label: '后置尾巴/武器' },
  { id: 'accessories_front', label: '前置挎包挂件' },
  { id: 'features_neutral', label: '中性五官层' },
  { id: 'eyes_iris_only', label: '完整椭圆虹膜' },
  { id: 'expr_alt', label: '闭眼与张口' },
  { id: 'mouth_pout', label: 'O/U 嘟嘴圆唇' },
  { id: 'eyes_starry', label: '星星眼星芒' },
  { id: 'process_rig', label: '2K 抠像拆件' },
] as const;

type LayerStatus = 'pending' | 'running' | 'retrying' | 'done';

export function AutoDecomposeView({ serverOnline, hasServerKey, onCompleted, onBackToStage }: Props) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [fileMeta, setFileMeta] = useState<string>('');
  const [dragOver, setDragOver] = useState(false);

  const [modelName, setModelName] = useState<string>('');
  const [apiKey, setApiKey] = useState<string>(() => sessionStorage.getItem('nb3_api_key') || '');
  const [alreadyFront, setAlreadyFront] = useState<boolean>(true);
  const [styleNote, setStyleNote] = useState<string>('');
  const [previewingFront, setPreviewingFront] = useState<boolean>(false);
  const [masterFrontPreview, setMasterFrontPreview] = useState<string>('');

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ completed: number; total: number }>({
    completed: 0,
    total: LAYER_ITEMS.length,
  });
  const [layerStatuses, setLayerStatuses] = useState<Record<string, LayerStatus>>({});
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [doneResult, setDoneResult] = useState<CompletedModel | null>(null);

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        const dataUrl = reader.result;
        setPreviewUrl(dataUrl);
        setMasterFrontPreview('');
        const base = file.name.replace(/\.[^.]+$/, '');
        if (base && !modelName) setModelName(base);

        const im = new Image();
        im.onload = () => {
          setFileMeta(`${file.name} · ${im.naturalWidth}×${im.naturalHeight}px · ${(file.size / 1024).toFixed(0)} KB`);
        };
        im.src = dataUrl;
      }
    };
    reader.readAsDataURL(file);
  };

  const handlePreviewFront = async () => {
    if (!previewUrl) {
      setError('请先上传一张角色立绘图片。');
      return;
    }
    if (!hasServerKey && !apiKey.trim()) {
      setError('请填写 Nano Banana 3 API Key（或启动服务端时配置 NB3_API_KEY 环境变量）。');
      return;
    }
    if (apiKey.trim()) {
      sessionStorage.setItem('nb3_api_key', apiKey.trim());
    }
    setPreviewingFront(true);
    setError(null);
    try {
      const res = await fetch('/api/frontalize-preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageDataUrl: previewUrl,
          apiKey: apiKey.trim() || undefined,
          alreadyFront,
          styleNote: styleNote.trim(),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      if (typeof data.masterFrontDataUrl === 'string') {
        setMasterFrontPreview(data.masterFrontDataUrl);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewingFront(false);
    }
  };

  const handleStart = async () => {
    if (!previewUrl) {
      setError('请先上传一张角色正面立绘。');
      return;
    }
    if (!hasServerKey && !apiKey.trim()) {
      setError('请填写 Nano Banana 3 API Key（或启动服务端时配置 NB3_API_KEY 环境变量）。');
      return;
    }
    if (apiKey.trim()) {
      sessionStorage.setItem('nb3_api_key', apiKey.trim());
    }

    setRunning(true);
    setError(null);
    setDoneResult(null);
    setLayerStatuses({ master_front: masterFrontPreview ? 'done' : 'running' });
    setLogs([
      masterFrontPreview
        ? '已采用预览确认的正面基准图，正在直接进入 17 组部件拆层...'
        : '已提交任务，正在以严格原画风锁定模式调用 Nano Banana 3...',
    ]);
    setProgress({ completed: 0, total: LAYER_ITEMS.length });

    try {
      const res = await fetch('/api/decompose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageDataUrl: previewUrl,
          masterFrontDataUrl: masterFrontPreview || undefined,
          apiKey: apiKey.trim() || undefined,
          modelName: modelName.trim() || '自定义角色',
          alreadyFront,
          styleNote: styleNote.trim(),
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
        if (ev.layerId && (ev.status === 'running' || ev.status === 'retrying' || ev.status === 'done')) {
          setLayerStatuses((prev) => ({ ...prev, [ev.layerId!]: ev.status as LayerStatus }));
        }
        if (ev.message) {
          setLogs((prev) => [...prev.slice(-50), ev.message!]);
        }
        if (ev.stage === 'complete' && ev.rigUrl && ev.jobId) {
          es.close();
          setRunning(false);
          setLayerStatuses((prev) => ({ ...prev, process_rig: 'done' }));
          const result: CompletedModel = {
            id: ev.jobId,
            name: ev.modelName || modelName || '自定义角色',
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
        setError('与本地后端的连接中断，请确认已运行 `npm run studio`。');
      };
    } catch (err) {
      setRunning(false);
      setError(
        err instanceof Error
          ? err.message
          : String(err)
      );
    }
  };

  const pct = Math.min(100, Math.round((progress.completed / Math.max(1, progress.total)) * 100));

  return (
    <div className="w-full h-full bg-paper overflow-y-auto view-enter">
      {/* Top Header */}
      <header className="px-6 py-4 border-b border-[var(--line)] flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-[14px] font-bold text-[var(--ink)]">上传立绘 · 自动拆分 Live2D 部件</h2>
          <p className="text-[11px] text-[var(--grey)] mt-0.5">
            支持任意角色正面图或动态立绘，自动调用 Nano Banana 3 生成像素锁定部件并完成 2K 抠像拆分
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 border border-[var(--line)] text-[11px] text-[var(--grey)]">
            <span
              className="w-2 h-2 inline-block"
              style={{ backgroundColor: serverOnline ? '#111111' : '#b4b5bc' }}
            />
            {serverOnline ? '本地拆件后端已连接' : '仅前端预览（需运行 npm run studio）'}
          </span>
          <button
            onClick={onBackToStage}
            disabled={running}
            className="h-8 px-3 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] disabled:opacity-40 cursor-pointer"
          >
            返回舞台
          </button>
        </div>
      </header>

      <div className="max-w-5xl mx-auto p-6 space-y-6">
        {/* Step indicator bar */}
        <div className="grid grid-cols-3 border border-[var(--line)] text-[12px]">
          {[
            ['01', '上传角色立绘', '选择正面图或设定图'],
            ['02', 'NB3 像素锁定拆层', '17 组隔离 + 自动防放大重试'],
            ['03', '2K 抠像与自动绑定', '生成 40+ 部件并载入舞台'],
          ].map(([num, title, desc], idx) => (
            <div
              key={num}
              className={`px-4 py-3 ${idx > 0 ? 'border-l border-[var(--line)]' : ''} ${
                (idx === 0 && !running && !doneResult) ||
                (idx === 1 && running) ||
                (idx === 2 && Boolean(doneResult))
                  ? 'bg-[var(--soft)]'
                  : 'bg-paper'
              }`}
            >
              <div className="flex items-baseline gap-2">
                <span className="num text-[11px] font-bold text-[var(--ink)]">{num}</span>
                <span className="font-medium text-[var(--ink)]">{title}</span>
              </div>
              <div className="text-[11px] text-[var(--grey)] mt-0.5">{desc}</div>
            </div>
          ))}
        </div>

        {!serverOnline && (
          <div className="p-4 border border-[var(--ink)] bg-[var(--soft)] text-[12px] space-y-1.5">
            <div className="font-bold text-[var(--ink)]">当前为纯静态前端模式，启动本地拆件后端即可一键上传拆分：</div>
            <div className="text-[var(--grey)]">
              在终端执行：<code className="px-1.5 py-0.5 bg-paper border border-[var(--line)] text-[var(--ink)]">NB3_API_KEY="YOUR_API_KEY" npm run studio</code>，然后刷新本页面。
            </div>
          </div>
        )}

        {/* Main 2-column form */}
        <div className="grid grid-cols-1 md:grid-cols-12 gap-6">
          {/* Left: Dropzone */}
          <div className="md:col-span-5 flex flex-col">
            <div className="flex items-baseline justify-between mb-2 text-[12px]">
              <span className="font-medium text-[var(--ink)]">角色立绘图片</span>
              {previewUrl && !running && (
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="text-[11px] text-[var(--grey)] hover:text-[var(--ink)] underline cursor-pointer"
                >
                  更换图片
                </button>
              )}
            </div>

            <div
              onClick={() => !running && fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                if (!running) setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                if (running) return;
                const f = e.dataTransfer.files?.[0];
                if (f) handleFile(f);
              }}
              className={`w-full aspect-[3/4] max-h-[420px] border flex flex-col items-center justify-center p-5 cursor-pointer transition-colors overflow-hidden ${
                dragOver
                  ? 'border-[var(--ink)] bg-[var(--soft-hover)]'
                  : 'border-dashed border-[var(--line-strong)] bg-[var(--soft)] hover:border-[var(--ink)]'
              }`}
            >
              {previewUrl ? (
                <img src={previewUrl} alt="Uploaded preview" className="max-w-full max-h-full object-contain" />
              ) : (
                <div className="text-center space-y-2.5">
                  <div className="w-10 h-10 mx-auto border border-[var(--line-strong)] bg-paper flex items-center justify-center text-[18px] text-[var(--ink)]">
                    +
                  </div>
                  <div className="text-[13px] font-medium text-[var(--ink)]">点击选择或拖拽角色图到此处</div>
                  <div className="text-[11px] text-[var(--grey)]">支持 PNG / JPG / WebP（推荐清晰正面图）</div>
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

            {fileMeta && (
              <div className="mt-2 text-[11px] text-[var(--grey)] num truncate">{fileMeta}</div>
            )}
          </div>

          {/* Right: Parameters & Start Action */}
          <div className="md:col-span-7 flex flex-col justify-between border border-[var(--line)] p-5 bg-paper space-y-5">
            <div className="space-y-4">
              <div>
                <label className="block text-[12px] font-medium text-[var(--ink)] mb-1.5">角色名称</label>
                <input
                  type="text"
                  value={modelName}
                  disabled={running}
                  placeholder="例如：银发巫女 / 机能猫娘"
                  onChange={(e) => setModelName(e.target.value)}
                  className="w-full h-9 px-3 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[13px]"
                />
              </div>

              <div>
                <label className="block text-[12px] font-medium text-[var(--ink)] mb-1.5">
                  Nano Banana 3 API Key
                  {hasServerKey && <span className="ml-2 text-[11px] font-normal text-[var(--grey)]">（服务端环境变量已配置，可留空）</span>}
                </label>
                <input
                  type="password"
                  value={apiKey}
                  disabled={running}
                  placeholder={hasServerKey ? '留空将直接使用服务端 NB3_API_KEY' : '输入 Bearer Token（仅缓存在当前浏览器会话）'}
                  onChange={(e) => setApiKey(e.target.value)}
                  className="w-full h-9 px-3 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[13px]"
                />
              </div>

              <div>
                <div className="text-[12px] font-medium text-[var(--ink)] mb-1.5">输入图片姿态</div>
                <div className="grid grid-cols-2 border border-[var(--line)]">
                  <button
                    type="button"
                    disabled={running || previewingFront}
                    onClick={() => {
                      setAlreadyFront(true);
                      setMasterFrontPreview('');
                    }}
                    className={`p-3 text-left cursor-pointer transition-colors ${
                      alreadyFront
                        ? 'bg-[var(--ink)] text-white'
                        : 'bg-paper text-[var(--grey)] hover:bg-[var(--soft)] hover:text-[var(--ink)]'
                    }`}
                  >
                    <div className="text-[12px] font-medium">已是正面站姿</div>
                    <div className="text-[10px] opacity-75 mt-0.5">保留原姿原画风，仅做纯品红背景归一化</div>
                  </button>
                  <button
                    type="button"
                    disabled={running || previewingFront}
                    onClick={() => {
                      setAlreadyFront(false);
                      setMasterFrontPreview('');
                    }}
                    className={`p-3 text-left border-l border-[var(--line)] cursor-pointer transition-colors ${
                      !alreadyFront
                        ? 'bg-[var(--ink)] text-white'
                        : 'bg-paper text-[var(--grey)] hover:bg-[var(--soft)] hover:text-[var(--ink)]'
                    }`}
                  >
                    <div className="text-[12px] font-medium">动态/斜视角立绘</div>
                    <div className="text-[10px] opacity-75 mt-0.5">严格锁定原画风与笔触，转正为对称 A-pose</div>
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-[12px] font-medium text-[var(--ink)] mb-1.5">
                  画风保持补充
                  <span className="ml-2 text-[11px] font-normal text-[var(--grey)]">
                    （可选 · 已内置锁定原笔触/线色/上色质感）
                  </span>
                </label>
                <input
                  type="text"
                  value={styleNote}
                  disabled={running || previewingFront}
                  placeholder="例如：保留厚涂笔触与油画颗粒 / 保持棕色细线稿与淡彩水彩质感"
                  onChange={(e) => setStyleNote(e.target.value)}
                  className="w-full h-9 px-3 bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none text-[12px]"
                />
              </div>

              {masterFrontPreview && (
                <div className="p-3 border border-[var(--ink)] bg-[var(--soft)] space-y-2.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-bold text-[var(--ink)]">正面化预览（已锁定原画风 · 确认后再拆件）</span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={running || previewingFront}
                        onClick={handlePreviewFront}
                        className="text-[11px] text-[var(--ink)] underline hover:opacity-70 disabled:opacity-40 cursor-pointer"
                      >
                        {previewingFront ? '重新生成中...' : '重新抽一次'}
                      </button>
                      <button
                        type="button"
                        disabled={running || previewingFront}
                        onClick={() => setMasterFrontPreview('')}
                        className="text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
                      >
                        清除
                      </button>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="border border-[var(--line)] bg-paper p-1.5">
                      <div className="text-[10px] text-[var(--grey)] mb-1">原图参考</div>
                      <img src={previewUrl} alt="Original" className="w-full aspect-[3/4] object-contain bg-[var(--soft)]" />
                    </div>
                    <div className="border border-[var(--line)] bg-paper p-1.5">
                      <div className="text-[10px] text-[var(--ink)] font-medium mb-1">正面化 A-pose（#FF00FF 抠像底）</div>
                      <img src={masterFrontPreview} alt="Frontalized preview" className="w-full aspect-[3/4] object-contain bg-[#ff00ff]" />
                    </div>
                  </div>
                </div>
              )}

              {error && (
                <div className="p-3 border border-[var(--ink)] bg-[var(--soft)] text-[12px] text-[var(--ink)]">
                  {error}
                </div>
              )}

              {doneResult && (
                <div className="p-4 border border-[var(--ink)] bg-[var(--soft)] flex flex-wrap items-center justify-between gap-3">
                  <div className="text-[12px]">
                    <div className="font-bold text-[var(--ink)]">拆件完成：{doneResult.name}</div>
                    <div className="text-[var(--grey)] num mt-0.5">共导出 {doneResult.partCount} 个独立 RGBA 部件，已自动载入模型库</div>
                  </div>
                  <div className="flex items-center gap-2">
                    <a
                      href={doneResult.zipUrl}
                      className="h-8 px-3 border border-[var(--ink)] bg-paper text-[12px] font-medium inline-flex items-center hover:bg-[var(--ink)] hover:text-white transition-colors"
                    >
                      下载 ZIP
                    </a>
                    <button
                      onClick={onBackToStage}
                      className="h-8 px-3.5 bg-[var(--ink)] text-white text-[12px] font-medium hover:opacity-85 cursor-pointer"
                    >
                      立即在舞台预览 →
                    </button>
                  </div>
                </div>
              )}
            </div>

            <div className="pt-4 border-t border-[var(--line)] flex flex-wrap items-center justify-between gap-3">
              <span className="text-[11px] text-[var(--grey)]">
                预计耗时约 5–6 分钟（串行节流 ≤ 4 req/min，内置 429 自动退避与断点续传）
              </span>
              <div className="flex items-center gap-2 shrink-0">
                {!alreadyFront && (
                  <button
                    type="button"
                    onClick={handlePreviewFront}
                    disabled={running || previewingFront || !previewUrl || !serverOnline}
                    className="h-9 px-3.5 border border-[var(--ink)] bg-paper text-[var(--ink)] text-[12px] font-medium hover:bg-[var(--soft)] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                  >
                    {previewingFront ? '正面化生成中...' : masterFrontPreview ? '重抽正面图' : '先预览正面化'}
                  </button>
                )}
                <button
                  onClick={handleStart}
                  disabled={running || previewingFront || !previewUrl || !serverOnline}
                  className="h-9 px-5 bg-[var(--ink)] text-white text-[13px] font-medium hover:opacity-85 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-opacity"
                >
                  {running ? `拆件中 (${pct}%)` : masterFrontPreview ? '采用此正面图并拆件 →' : '开始自动拆件 →'}
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* 18-Step Live Progress Matrix */}
        {(running || logs.length > 0) && (
          <div className="border border-[var(--line)] p-5 space-y-4">
            <div className="flex items-center justify-between text-[12px]">
              <span className="font-bold text-[var(--ink)]">实时拆件进度</span>
              <span className="num text-[var(--ink)]">
                {progress.completed} / {progress.total} ({pct}%)
              </span>
            </div>

            <div className="w-full h-1 bg-[var(--line)] overflow-hidden">
              <div
                className="h-full bg-[var(--ink)] transition-all duration-300"
                style={{ width: `${pct}%` }}
              />
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2">
              {LAYER_ITEMS.map((item) => {
                const st = layerStatuses[item.id] ?? 'pending';
                return (
                  <div
                    key={item.id}
                    className={`px-2.5 py-2 border text-[11px] transition-colors ${
                      st === 'done'
                        ? 'border-[var(--ink)] bg-[var(--ink)] text-white'
                        : st === 'running' || st === 'retrying'
                          ? 'border-[var(--ink)] bg-[var(--soft)] text-[var(--ink)] font-medium'
                          : 'border-[var(--line)] bg-paper text-[var(--grey)]'
                    }`}
                  >
                    <div className="truncate">{item.label}</div>
                    <div className="text-[10px] opacity-75 mt-0.5">
                      {st === 'done'
                        ? '已完成'
                        : st === 'running'
                          ? '生成中...'
                        : st === 'retrying'
                          ? '限流/重试中...'
                          : '等待'}
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="max-h-32 overflow-y-auto p-3 bg-[var(--soft)] border border-[var(--line)] text-[11px] text-[var(--grey)] num space-y-1">
              {logs.map((line, i) => (
                <div key={i} className="truncate">
                  {line}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
