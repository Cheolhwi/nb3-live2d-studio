export type KimodoEngineState =
  | 'offline'
  | 'booting'
  | 'weights_missing'
  | 'ready'
  | 'generating'
  | 'benchmark_mlx'
  | 'error';

export type KimodoSkeletonId = 'somaskel30' | 'somaskel77';
export type KimodoEngineMode = 'mlx' | 'benchmark-mlx' | 'offline';
export type KimodoCacheTier = 'ram' | 'ssd' | 'miss';

export interface KimodoDeviceTelemetry {
  deviceName: string;
  architecture: string;
  mlxVersion: string;
  memoryTotalGb: number;
  wiredLimitGb: number;
  activeMemoryGb: number;
  cacheMemoryGb: number;
  activationDtype: 'bfloat16' | 'float16' | 'float32';
  naxEnabled: boolean;
  keepWarmActive: boolean;
}

export interface KimodoCacheStats {
  ramHits: number;
  ssdHits: number;
  misses: number;
  ramEntries: number;
  ssdEntries: number;
  ssdBytes: number;
}

export interface KimodoHealthResponse {
  ok: boolean;
  state: KimodoEngineState;
  ready: boolean;
  engineMode: KimodoEngineMode;
  modelId: string | null;
  skeleton: KimodoSkeletonId;
  installCommand: string;
  startCommand: string;
  message: string;
  device: KimodoDeviceTelemetry | null;
  cache: KimodoCacheStats | null;
  savedMotionCount: number;
}

export interface KimodoGenerateRequest {
  prompt: string;
  duration?: number;
  seed?: number;
  skeleton?: KimodoSkeletonId;
  frontalLock?: boolean;
  numSteps?: number;
  name?: string;
}

export interface KimodoMotionPayload {
  name: string;
  skeleton: KimodoSkeletonId;
  fps: number;
  posed_joints: number[][][];
  global_rot_mats: number[][][][];
  prompt?: string;
  seed?: number;
  engineMode?: 'mlx' | 'benchmark-mlx';
}

export interface KimodoGenerateMetrics {
  encodeMs: number;
  denoiseMs: number;
  totalMs: number;
  cacheTier: KimodoCacheTier;
  frames: number;
  joints: number;
  activeMemoryGb: number;
  wiredLimitGb: number;
  activationDtype: string;
}

export interface KimodoSavedMotionMeta {
  id: string;
  name: string;
  prompt: string;
  skeleton: KimodoSkeletonId;
  fps: number;
  duration: number;
  frames: number;
  createdAt: string;
  engineMode: 'mlx' | 'benchmark-mlx';
  fileUrl: string;
  promoted?: boolean;
}

export interface KimodoGenerateResponse {
  ok: boolean;
  saved: KimodoSavedMotionMeta;
  motion: KimodoMotionPayload;
  metrics: KimodoGenerateMetrics;
}
