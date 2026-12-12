import { ARKIT_52_NAMES } from './arkitRetargeter';

export type WebcamDelegateChoice = 'GPU' | 'CPU';

export type WebcamFaceWorkerRequest =
  | {
      type: 'init';
      wasmUrl: string;
      modelUrl: string;
      preferredDelegate?: WebcamDelegateChoice;
      outputBlendshapes?: boolean;
    }
  | { type: 'frame'; bitmap: ImageBitmap; timestampMs: number }
  | { type: 'dispose' };

export type WebcamFaceWorkerResponse =
  | { type: 'ready'; delegate: WebcamDelegateChoice; outputBlendshapes: boolean }
  | { type: 'error'; message: string }
  | {
      type: 'result';
      faceDetected: boolean;
      matrix16: Float32Array | null;
      scores52: Float32Array | null;
      inferMs: number;
      timestampMs: number;
    };

interface WorkerFaceLandmarker {
  detectForVideo(
    videoFrame: ImageBitmap,
    timestampMs: number
  ): {
    faceBlendshapes?: Array<{ categories: Array<{ categoryName: string; score: number }> }>;
    facialTransformationMatrixes?: Array<{ data: ArrayLike<number> }>;
  };
  close(): void;
}

interface DedicatedWorkerScopeLike {
  onmessage: ((event: MessageEvent<WebcamFaceWorkerRequest>) => void) | null;
  postMessage(message: WebcamFaceWorkerResponse, transfer?: Transferable[]): void;
  import?: (url: string) => Promise<void>;
  ModuleFactory?: unknown;
}

const workerScope = globalThis as unknown as DedicatedWorkerScopeLike;
const scriptSourceCache = new Map<string, string>();

/**
 * MediaPipe's `vision_wasm_internal.js` is a classic Emscripten script that declares
 * top-level `var ModuleFactory`. Inside an ES Module Worker, `importScripts()` throws
 * `TypeError` and MediaPipe falls back to `self.import(url)` (or native `import(url)`,
 * which module-scopes `var ModuleFactory` and fails with "ModuleFactory not set.").
 * Providing `self.import` evaluates the local classic script and exposes `ModuleFactory`
 * on `globalThis` so MediaPipe initializes cleanly inside the ES Module Worker.
 */
workerScope.import = async (url: string): Promise<void> => {
  let code = scriptSourceCache.get(url);
  if (code === undefined) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch MediaPipe script ${url}: HTTP ${resp.status}`);
    }
    code = await resp.text();
    scriptSourceCache.set(url, code);
  }
  const evalClassic = new Function(
    `${code}\nif (typeof ModuleFactory === 'function') { globalThis.ModuleFactory = ModuleFactory; }`
  );
  evalClassic();
};

/** Precomputed ARKit-52 name -> canonical index [0..51] lookup table. */
const ARKIT_52_INDEX_MAP: ReadonlyMap<string, number> = (() => {
  const map = new Map<string, number>();
  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    map.set(ARKIT_52_NAMES[i], i);
  }
  return map;
})();

let cachedVisionMod: typeof import('@mediapipe/tasks-vision') | null = null;
let cachedWasmUrl: string | null = null;
let cachedFileset: unknown = null;

let landmarker: WorkerFaceLandmarker | null = null;
let catMap: Int8Array | null = null;
let lastInferTsMs = 0;
let activeOutputBlendshapes = true;
let initGeneration = 0;

function post(msg: WebcamFaceWorkerResponse, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    workerScope.postMessage(msg, transfer);
  } else {
    workerScope.postMessage(msg);
  }
}

function buildCategoryIndexMap(
  categories: ReadonlyArray<{ categoryName: string; score: number }>
): Int8Array {
  const map = new Int8Array(categories.length);
  for (let i = 0; i < categories.length; i++) {
    const idx = ARKIT_52_INDEX_MAP.get(categories[i].categoryName);
    map[i] = idx !== undefined ? idx : -1;
  }
  return map;
}

function closeActiveLandmarker(): void {
  if (landmarker) {
    try {
      landmarker.close();
    } catch {
      // ignore close error
    }
    landmarker = null;
  }
  catMap = null;
}

async function initLandmarker(
  wasmUrl: string,
  modelUrl: string,
  preferredDelegate: WebcamDelegateChoice = 'GPU',
  outputBlendshapes = true
): Promise<void> {
  const gen = ++initGeneration;
  closeActiveLandmarker();
  lastInferTsMs = 0;
  activeOutputBlendshapes = outputBlendshapes;

  try {
    if (!cachedVisionMod) {
      cachedVisionMod = await import('@mediapipe/tasks-vision');
    }
    if (gen !== initGeneration) return;

    if (!cachedFileset || cachedWasmUrl !== wasmUrl) {
      cachedFileset = await cachedVisionMod.FilesetResolver.forVisionTasks(wasmUrl);
      cachedWasmUrl = wasmUrl;
    }
    if (gen !== initGeneration) return;

    const vision = cachedVisionMod;
    const fileset = cachedFileset as Awaited<
      ReturnType<typeof vision.FilesetResolver.forVisionTasks>
    >;

    const baseOpts = {
      runningMode: 'VIDEO' as const,
      numFaces: 1,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
      minTrackingConfidence: 0.45,
      outputFaceBlendshapes: outputBlendshapes,
      outputFacialTransformationMatrixes: true,
    };

    if (preferredDelegate === 'CPU') {
      const cpuLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: modelUrl,
          delegate: 'CPU',
        },
      });
      if (gen !== initGeneration) {
        try {
          cpuLandmarker.close();
        } catch {
          // ignore
        }
        return;
      }
      landmarker = cpuLandmarker as unknown as WorkerFaceLandmarker;
      post({ type: 'ready', delegate: 'CPU', outputBlendshapes });
      return;
    }

    try {
      const gpuLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: modelUrl,
          delegate: 'GPU',
        },
      });
      if (gen !== initGeneration) {
        try {
          gpuLandmarker.close();
        } catch {
          // ignore
        }
        return;
      }
      landmarker = gpuLandmarker as unknown as WorkerFaceLandmarker;
      post({ type: 'ready', delegate: 'GPU', outputBlendshapes });
    } catch {
      const cpuLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        ...baseOpts,
        baseOptions: {
          modelAssetPath: modelUrl,
          delegate: 'CPU',
        },
      });
      if (gen !== initGeneration) {
        try {
          cpuLandmarker.close();
        } catch {
          // ignore
        }
        return;
      }
      landmarker = cpuLandmarker as unknown as WorkerFaceLandmarker;
      post({ type: 'ready', delegate: 'CPU', outputBlendshapes });
    }
  } catch (err) {
    if (gen !== initGeneration) return;
    const message = err instanceof Error ? err.message : String(err);
    post({ type: 'error', message });
  }
}

function processFrame(bitmap: ImageBitmap, timestampMs: number): void {
  try {
    if (!landmarker) {
      post({
        type: 'result',
        faceDetected: false,
        matrix16: null,
        scores52: null,
        inferMs: 0,
        timestampMs,
      });
      return;
    }

    const monotonicTs = timestampMs > lastInferTsMs ? timestampMs : lastInferTsMs + 1;
    lastInferTsMs = monotonicTs;

    const t0 = performance.now();
    const res = landmarker.detectForVideo(bitmap, monotonicTs);
    const inferMs = performance.now() - t0;

    const rawMatrix = res.facialTransformationMatrixes?.[0]?.data;
    const categories = res.faceBlendshapes?.[0]?.categories;
    const hasMatrix = Boolean(rawMatrix && rawMatrix.length === 16);
    const hasCategories = Boolean(categories && categories.length > 0);

    if (hasMatrix && (!activeOutputBlendshapes || hasCategories)) {
      const matrix16 = new Float32Array(16);
      for (let i = 0; i < 16; i++) {
        matrix16[i] = rawMatrix![i];
      }

      if (activeOutputBlendshapes && hasCategories) {
        if (!catMap || catMap.length !== categories!.length) {
          catMap = buildCategoryIndexMap(categories!);
        }
        const scores52 = new Float32Array(52);
        const map = catMap;
        for (let i = 0, len = categories!.length; i < len; i++) {
          const idx = map[i];
          if (idx >= 0) {
            const s = categories![i].score;
            scores52[idx] = s > 0 ? (s < 1 ? s : 1) : 0;
          }
        }
        post(
          {
            type: 'result',
            faceDetected: true,
            matrix16,
            scores52,
            inferMs,
            timestampMs,
          },
          [matrix16.buffer, scores52.buffer]
        );
      } else {
        post(
          {
            type: 'result',
            faceDetected: true,
            matrix16,
            scores52: null,
            inferMs,
            timestampMs,
          },
          [matrix16.buffer]
        );
      }
    } else {
      post({
        type: 'result',
        faceDetected: false,
        matrix16: null,
        scores52: null,
        inferMs,
        timestampMs,
      });
    }
  } catch {
    post({
      type: 'result',
      faceDetected: false,
      matrix16: null,
      scores52: null,
      inferMs: 0,
      timestampMs,
    });
  } finally {
    bitmap.close();
  }
}

workerScope.onmessage = (event: MessageEvent<WebcamFaceWorkerRequest>) => {
  const msg = event.data;
  if (!msg) return;
  switch (msg.type) {
    case 'init':
      void initLandmarker(
        msg.wasmUrl,
        msg.modelUrl,
        msg.preferredDelegate ?? 'GPU',
        msg.outputBlendshapes ?? true
      );
      break;
    case 'frame':
      processFrame(msg.bitmap, msg.timestampMs);
      break;
    case 'dispose':
      initGeneration++;
      closeActiveLandmarker();
      break;
  }
};
