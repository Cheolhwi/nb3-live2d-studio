import {
  forwardRef,
  useCallback,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from 'react';
import type { DeformerNode, DeformerTree, WarpDeformer } from '../types/deformerTree';
import type { ParamValues, RenderOptions } from '../types/live2d';
import {
  computeDeformerWorldCage,
  worldDeltaToDeformerLocalDelta,
} from '../engine/deformerEvaluator';
import {
  Live2DWebGLRenderer,
  screenDeltaToWorldDelta,
  screenToWorld,
  worldToScreen,
} from '../engine/webglRenderer';
import {
  enumerateBindingKeyforms,
  findMatchingKeyformIndex,
  findNearestKeyformEntry,
} from '../utils/keyformHelpers';

export type DeformerSelection =
  | { kind: 'deformer'; id: string }
  | { kind: 'mesh'; partId: string };

export interface MeshBrushConfig {
  enabled: boolean;
  mode: 'push' | 'smooth' | 'erase';
  radiusPx: number;
  strength: number;
}

export interface Live2DStageHandle {
  syncOverlay: () => void;
}

interface Live2DStageProps {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  rendererRef: RefObject<Live2DWebGLRenderer | null>;
  deformerTreeRef: RefObject<DeformerTree | null>;
  liveParamsRef: RefObject<ParamValues>;
  renderOptions: RenderOptions;
  isDarkCanvas: boolean;
  selection: DeformerSelection | null;
  selectedBindingIndex: number;
  selectedMeshBindingIndex: number;
  selectedMeshKeyformIndex: number;
  brushConfig: MeshBrushConfig;
  showDeformerOverlay: boolean;
  treeVersion: number;
  onPanChange: (panX: number, panY: number) => void;
  onZoomDelta: (delta: number) => void;
  onResetView: () => void;
  onSnapKeyform: (
    bindingIndex: number,
    keyformIndex: number,
    paramPatch: Partial<ParamValues>
  ) => void;
  onBeginGestureUndo: () => void;
  onEndGestureUndo: () => void;
  onDragWarpControlPoint: (
    deformerId: string,
    bindingIndex: number,
    keyformIndex: number,
    cpIndex: number,
    localDx: number,
    localDy: number,
    commit: boolean
  ) => void;
  onPrepareMeshBrushStroke: (
    partId: string
  ) => { bindingIndex: number; keyformIndex: number } | null;
  onApplyMeshBrushStroke: (
    partId: string,
    bindingIndex: number,
    keyformIndex: number,
    centerWorldX: number,
    centerWorldY: number,
    worldDx: number,
    worldDy: number,
    commit: boolean
  ) => void;
}

interface CpDragState {
  active: boolean;
  deformerId: string;
  bindingIndex: number;
  keyformIndex: number;
  cpIndex: number;
  lastClientX: number;
  lastClientY: number;
}

interface BrushStrokeState {
  active: boolean;
  partId: string;
  bindingIndex: number;
  keyformIndex: number;
  lastSx: number;
  lastSy: number;
}

export const Live2DStage = forwardRef<Live2DStageHandle, Live2DStageProps>(function Live2DStage(
  {
    canvasRef,
    rendererRef,
    deformerTreeRef,
    liveParamsRef,
    renderOptions,
    isDarkCanvas,
    selection,
    selectedBindingIndex,
    selectedMeshBindingIndex: _selectedMeshBindingIndex,
    selectedMeshKeyformIndex: _selectedMeshKeyformIndex,
    brushConfig,
    showDeformerOverlay,
    treeVersion,
    onPanChange,
    onZoomDelta,
    onResetView,
    onSnapKeyform,
    onBeginGestureUndo,
    onEndGestureUndo,
    onDragWarpControlPoint,
    onPrepareMeshBrushStroke,
    onApplyMeshBrushStroke,
  },
  ref
) {
  const panDragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    panX: number;
    panY: number;
  }>({
    active: false,
    startX: 0,
    startY: 0,
    panX: 0,
    panY: 0,
  });

  const cpDragRef = useRef<CpDragState>({
    active: false,
    deformerId: '',
    bindingIndex: 0,
    keyformIndex: 0,
    cpIndex: -1,
    lastClientX: 0,
    lastClientY: 0,
  });

  const brushStrokeRef = useRef<BrushStrokeState>({
    active: false,
    partId: '',
    bindingIndex: 0,
    keyformIndex: 0,
    lastSx: 0,
    lastSy: 0,
  });

  const brushPointerRef = useRef<{ visible: boolean; sx: number; sy: number }>({
    visible: false,
    sx: 0,
    sy: 0,
  });

  const brushConfigRef = useRef(brushConfig);
  brushConfigRef.current = brushConfig;

  const [draggedCpIndex, setDraggedCpIndex] = useState<number | null>(null);
  const [hoveredCpIndex, setHoveredCpIndex] = useState<number | null>(null);

  // Refs to imperative SVG elements updated at 60fps with zero React reconciler overhead
  const overlayGroupRef = useRef<SVGGElement | null>(null);
  const haloEdgeRefs = useRef<(SVGLineElement | null)[]>([]);
  const mainEdgeRefs = useRef<(SVGLineElement | null)[]>([]);
  const cpGroupRefs = useRef<(SVGGElement | null)[]>([]);
  const rotOriginGroupRef = useRef<SVGGElement | null>(null);
  const rotAxisXHaloRef = useRef<SVGLineElement | null>(null);
  const rotAxisXRef = useRef<SVGLineElement | null>(null);
  const rotAxisXCapRef = useRef<SVGRectElement | null>(null);
  const rotAxisXLabelRef = useRef<SVGTextElement | null>(null);
  const rotAxisYHaloRef = useRef<SVGLineElement | null>(null);
  const rotAxisYRef = useRef<SVGLineElement | null>(null);
  const rotAxisYLabelRef = useRef<SVGTextElement | null>(null);

  // Imperative SVG refs for ArtMesh wireframe & circular sculpt brush cursor
  const meshWireHaloRef = useRef<SVGPathElement | null>(null);
  const meshWireMainRef = useRef<SVGPathElement | null>(null);
  const meshDotsHaloRef = useRef<SVGPathElement | null>(null);
  const meshDotsMainRef = useRef<SVGPathElement | null>(null);
  const brushCursorGroupRef = useRef<SVGGElement | null>(null);
  const brushCircleHaloRef = useRef<SVGCircleElement | null>(null);
  const brushCircleMainRef = useRef<SVGCircleElement | null>(null);

  const selectedDeformerId = selection?.kind === 'deformer' ? selection.id : null;
  const selectedMeshPartId = selection?.kind === 'mesh' ? selection.partId : null;
  const isMeshBrushActive = Boolean(
    selectedMeshPartId && showDeformerOverlay && brushConfig.enabled
  );

  // Resolve selected deformer metadata (only re-runs when selection or tree changes)
  const selectedNode = useMemo<DeformerNode | null>(() => {
    const tree = deformerTreeRef.current;
    if (!tree || !selectedDeformerId) return null;
    return tree.deformers.find((d) => d.id === selectedDeformerId) ?? null;
  }, [deformerTreeRef, selectedDeformerId, treeVersion]);

  // Precompute grid edge pairs for a WarpDeformer
  const warpGeometry = useMemo(() => {
    if (!selectedNode || selectedNode.type !== 'warp') return null;
    const cols = selectedNode.cols;
    const rows = selectedNode.rows;
    const stride = cols + 1;
    const cpCount = stride * (rows + 1);
    const edges: [number, number][] = [];
    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c < cols; c++) {
        edges.push([r * stride + c, r * stride + c + 1]);
      }
    }
    for (let c = 0; c <= cols; c++) {
      for (let r = 0; r < rows; r++) {
        edges.push([r * stride + c, (r + 1) * stride + c]);
      }
    }
    return { cols, rows, cpCount, edges };
  }, [selectedNode]);

  const syncBrushCursor = useCallback(() => {
    const cg = brushCursorGroupRef.current;
    if (!cg) return;
    const ptr = brushPointerRef.current;
    const cfg = brushConfigRef.current;
    if (!showDeformerOverlay || !selectedMeshPartId || !cfg.enabled || !ptr.visible) {
      cg.style.display = 'none';
      return;
    }
    const proj = rendererRef.current?.getCanvasProjection();
    if (!proj) {
      cg.style.display = 'none';
      return;
    }
    const screenPerWorld = (proj.viewportWidth * proj.scaleX * proj.zoom) / Math.max(1, proj.canvasWidth);
    const screenRadius = Math.max(2, cfg.radiusPx * screenPerWorld);
    const rStr = screenRadius.toFixed(2);

    cg.style.display = 'inline';
    cg.setAttribute('transform', `translate(${ptr.sx.toFixed(2)}, ${ptr.sy.toFixed(2)})`);
    if (brushCircleHaloRef.current) brushCircleHaloRef.current.setAttribute('r', rStr);
    if (brushCircleMainRef.current) brushCircleMainRef.current.setAttribute('r', rStr);
  }, [showDeformerOverlay, selectedMeshPartId, rendererRef]);

  const syncOverlay = useCallback(() => {
    const g = overlayGroupRef.current;
    if (!g) return;

    if (!showDeformerOverlay || !selection) {
      g.style.display = 'none';
      if (brushCursorGroupRef.current) brushCursorGroupRef.current.style.display = 'none';
      return;
    }

    const renderer = rendererRef.current;
    const proj = renderer?.getCanvasProjection();
    if (!renderer || !proj) {
      g.style.display = 'none';
      if (brushCursorGroupRef.current) brushCursorGroupRef.current.style.display = 'none';
      return;
    }

    if (selection.kind === 'mesh') {
      const live = renderer.getPartLiveVertices(selection.partId);
      if (!live) {
        g.style.display = 'none';
        if (brushCursorGroupRef.current) brushCursorGroupRef.current.style.display = 'none';
        return;
      }

      g.style.display = 'inline';

      const { positions, cols, rows } = live;
      const stride = cols + 1;
      const vertCount = stride * (rows + 1);
      const sxArr = new Float32Array(vertCount);
      const syArr = new Float32Array(vertCount);

      for (let v = 0; v < vertCount; v++) {
        const [sx, sy] = worldToScreen(positions[v * 2], positions[v * 2 + 1], proj);
        sxArr[v] = sx;
        syArr[v] = sy;
      }

      const wireParts: string[] = [];
      for (let r = 0; r <= rows; r++) {
        const rowOff = r * stride;
        let seg = `M${sxArr[rowOff].toFixed(1)} ${syArr[rowOff].toFixed(1)}`;
        for (let c = 1; c <= cols; c++) {
          const idx = rowOff + c;
          seg += `L${sxArr[idx].toFixed(1)} ${syArr[idx].toFixed(1)}`;
        }
        wireParts.push(seg);
      }
      for (let c = 0; c <= cols; c++) {
        let seg = `M${sxArr[c].toFixed(1)} ${syArr[c].toFixed(1)}`;
        for (let r = 1; r <= rows; r++) {
          const idx = r * stride + c;
          seg += `L${sxArr[idx].toFixed(1)} ${syArr[idx].toFixed(1)}`;
        }
        wireParts.push(seg);
      }
      const wireD = wireParts.join('');
      if (meshWireHaloRef.current) meshWireHaloRef.current.setAttribute('d', wireD);
      if (meshWireMainRef.current) meshWireMainRef.current.setAttribute('d', wireD);

      const dotParts: string[] = new Array(vertCount);
      for (let v = 0; v < vertCount; v++) {
        dotParts[v] = `M${sxArr[v].toFixed(1)} ${syArr[v].toFixed(1)}l0.01 0`;
      }
      const dotD = dotParts.join('');
      if (meshDotsHaloRef.current) meshDotsHaloRef.current.setAttribute('d', dotD);
      if (meshDotsMainRef.current) meshDotsMainRef.current.setAttribute('d', dotD);

      syncBrushCursor();
      return;
    }

    // Deformer selection mode
    if (brushCursorGroupRef.current) brushCursorGroupRef.current.style.display = 'none';

    const tree = renderer.getDeformerTree();
    const evalTree = renderer.getLatestEvalStates();

    if (!tree || !evalTree) {
      g.style.display = 'none';
      return;
    }

    const cage = computeDeformerWorldCage(
      selection.id,
      tree,
      evalTree.states,
      evalTree.nodeMap
    );
    if (!cage) {
      g.style.display = 'none';
      return;
    }

    g.style.display = 'inline';

    if (cage.type === 'warp' && warpGeometry) {
      const screenPts: [number, number][] = new Array(cage.points.length);
      for (let i = 0; i < cage.points.length; i++) {
        const pt = cage.points[i];
        screenPts[i] = worldToScreen(pt[0], pt[1], proj);
      }

      const edges = warpGeometry.edges;
      for (let e = 0; e < edges.length; e++) {
        const [a, b] = edges[e];
        const pa = screenPts[a];
        const pb = screenPts[b];
        if (!pa || !pb) continue;
        const x1 = pa[0].toFixed(2);
        const y1 = pa[1].toFixed(2);
        const x2 = pb[0].toFixed(2);
        const y2 = pb[1].toFixed(2);

        const halo = haloEdgeRefs.current[e];
        if (halo) {
          halo.setAttribute('x1', x1);
          halo.setAttribute('y1', y1);
          halo.setAttribute('x2', x2);
          halo.setAttribute('y2', y2);
        }
        const main = mainEdgeRefs.current[e];
        if (main) {
          main.setAttribute('x1', x1);
          main.setAttribute('y1', y1);
          main.setAttribute('x2', x2);
          main.setAttribute('y2', y2);
        }
      }

      for (let i = 0; i < screenPts.length; i++) {
        const cpG = cpGroupRefs.current[i];
        if (cpG) {
          cpG.setAttribute(
            'transform',
            `translate(${screenPts[i][0].toFixed(2)}, ${screenPts[i][1].toFixed(2)})`
          );
        }
      }
    } else if (cage.type === 'rotation') {
      const [ox, oy] = worldToScreen(cage.origin[0], cage.origin[1], proj);
      const [xEndRawX, xEndRawY] = worldToScreen(
        cage.origin[0] + cage.axisX[0] * 10,
        cage.origin[1] + cage.axisX[1] * 10,
        proj
      );
      const [yEndRawX, yEndRawY] = worldToScreen(
        cage.origin[0] + cage.axisY[0] * 10,
        cage.origin[1] + cage.axisY[1] * 10,
        proj
      );

      const armLen = 48;
      const dxX = xEndRawX - ox;
      const dyX = xEndRawY - oy;
      const lenX = Math.hypot(dxX, dyX) || 1;
      const uxX = (dxX / lenX) * armLen;
      const uyX = (dyX / lenX) * armLen;

      const dxY = yEndRawX - ox;
      const dyY = yEndRawY - oy;
      const lenY = Math.hypot(dxY, dyY) || 1;
      const uxY = (dxY / lenY) * armLen;
      const uyY = (dyY / lenY) * armLen;

      const oxStr = ox.toFixed(2);
      const oyStr = oy.toFixed(2);
      const x2Str = (ox + uxX).toFixed(2);
      const y2Str = (oy + uyX).toFixed(2);
      const yx2Str = (ox + uxY).toFixed(2);
      const yy2Str = (oy + uyY).toFixed(2);

      if (rotOriginGroupRef.current) {
        rotOriginGroupRef.current.setAttribute('transform', `translate(${oxStr}, ${oyStr})`);
      }

      for (const el of [rotAxisXHaloRef.current, rotAxisXRef.current]) {
        if (!el) continue;
        el.setAttribute('x1', oxStr);
        el.setAttribute('y1', oyStr);
        el.setAttribute('x2', x2Str);
        el.setAttribute('y2', y2Str);
      }
      if (rotAxisXCapRef.current) {
        rotAxisXCapRef.current.setAttribute('x', (ox + uxX - 3).toFixed(2));
        rotAxisXCapRef.current.setAttribute('y', (oy + uyX - 3).toFixed(2));
      }
      if (rotAxisXLabelRef.current) {
        rotAxisXLabelRef.current.setAttribute('x', (ox + uxX * 1.22).toFixed(2));
        rotAxisXLabelRef.current.setAttribute('y', (oy + uyX * 1.22 + 3).toFixed(2));
      }

      for (const el of [rotAxisYHaloRef.current, rotAxisYRef.current]) {
        if (!el) continue;
        el.setAttribute('x1', oxStr);
        el.setAttribute('y1', oyStr);
        el.setAttribute('x2', yx2Str);
        el.setAttribute('y2', yy2Str);
      }
      if (rotAxisYLabelRef.current) {
        rotAxisYLabelRef.current.setAttribute('x', (ox + uxY * 1.22).toFixed(2));
        rotAxisYLabelRef.current.setAttribute('y', (oy + uyY * 1.22 + 3).toFixed(2));
      }
    }
  }, [showDeformerOverlay, selection, rendererRef, warpGeometry, syncBrushCursor]);

  useImperativeHandle(ref, () => ({ syncOverlay }), [syncOverlay]);

  const handleCpPointerDown = useCallback(
    (cpIndex: number, e: ReactPointerEvent<SVGGElement>) => {
      e.stopPropagation();
      e.preventDefault();

      const tree = deformerTreeRef.current;
      if (!tree || !selectedDeformerId) return;
      const node = tree.deformers.find(
        (d): d is WarpDeformer => d.id === selectedDeformerId && d.type === 'warp'
      );
      if (!node || node.bindings.length === 0) return;

      const bIdx = Math.max(0, Math.min(node.bindings.length - 1, selectedBindingIndex));
      const binding = node.bindings[bIdx];
      const liveParams = liveParamsRef.current;

      const exactIdx = findMatchingKeyformIndex(binding.paramIds, binding.keyValues, liveParams);
      let targetKfIdx: number;
      let targetPatch: Partial<ParamValues>;

      if (exactIdx !== null && exactIdx < binding.keyforms.length) {
        const entries = enumerateBindingKeyforms(binding.paramIds, binding.keyValues);
        targetKfIdx = exactIdx;
        targetPatch = entries[exactIdx]?.paramPatch ?? {};
      } else {
        const nearest = findNearestKeyformEntry(binding.paramIds, binding.keyValues, liveParams);
        targetKfIdx = nearest.flatIndex;
        targetPatch = nearest.paramPatch;
      }

      // Snap params to the active/nearest Keyform and switch to Manual mode
      onSnapKeyform(bIdx, targetKfIdx, targetPatch);
      // Capture undo snapshot once before first delta of this CP drag
      onBeginGestureUndo();

      panDragRef.current.active = false;
      cpDragRef.current = {
        active: true,
        deformerId: node.id,
        bindingIndex: bIdx,
        keyformIndex: targetKfIdx,
        cpIndex,
        lastClientX: e.clientX,
        lastClientY: e.clientY,
      };
      setDraggedCpIndex(cpIndex);
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    [
      deformerTreeRef,
      selectedDeformerId,
      selectedBindingIndex,
      liveParamsRef,
      onSnapKeyform,
      onBeginGestureUndo,
    ]
  );

  const handleCpPointerMove = useCallback(
    (e: ReactPointerEvent<SVGGElement>) => {
      const drag = cpDragRef.current;
      if (!drag.active) return;
      e.stopPropagation();

      const dsx = e.clientX - drag.lastClientX;
      const dsy = e.clientY - drag.lastClientY;
      drag.lastClientX = e.clientX;
      drag.lastClientY = e.clientY;
      if (dsx === 0 && dsy === 0) return;

      const renderer = rendererRef.current;
      const proj = renderer?.getCanvasProjection();
      const evalTree = renderer?.getLatestEvalStates();
      const tree = renderer?.getDeformerTree();
      if (!proj || !evalTree || !tree) return;

      const [worldDx, worldDy] = screenDeltaToWorldDelta(dsx, dsy, proj);
      const [localDx, localDy] = worldDeltaToDeformerLocalDelta(
        drag.deformerId,
        drag.cpIndex,
        worldDx,
        worldDy,
        tree,
        evalTree.states,
        evalTree.nodeMap
      );

      if (!Number.isFinite(localDx) || !Number.isFinite(localDy)) return;

      onDragWarpControlPoint(
        drag.deformerId,
        drag.bindingIndex,
        drag.keyformIndex,
        drag.cpIndex,
        localDx,
        localDy,
        false
      );
    },
    [rendererRef, onDragWarpControlPoint]
  );

  const handleCpPointerUp = useCallback(
    (e: ReactPointerEvent<SVGGElement>) => {
      const drag = cpDragRef.current;
      if (!drag.active) return;
      e.stopPropagation();
      drag.active = false;
      setDraggedCpIndex(null);
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      onDragWarpControlPoint(
        drag.deformerId,
        drag.bindingIndex,
        drag.keyformIndex,
        drag.cpIndex,
        0,
        0,
        true
      );
      onEndGestureUndo();
    },
    [onDragWarpControlPoint, onEndGestureUndo]
  );

  const handleCanvasPointerDown = useCallback(
    (e: ReactPointerEvent<HTMLCanvasElement>) => {
      if (cpDragRef.current.active) return;

      const rect = e.currentTarget.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      if (isMeshBrushActive && selectedMeshPartId && e.button === 0) {
        e.preventDefault();
        panDragRef.current.active = false;
        brushPointerRef.current = { visible: true, sx, sy };

        const prepared = onPrepareMeshBrushStroke(selectedMeshPartId);
        if (!prepared) {
          syncBrushCursor();
          return;
        }

        brushStrokeRef.current = {
          active: true,
          partId: selectedMeshPartId,
          bindingIndex: prepared.bindingIndex,
          keyformIndex: prepared.keyformIndex,
          lastSx: sx,
          lastSy: sy,
        };
        e.currentTarget.setPointerCapture(e.pointerId);

        const proj = rendererRef.current?.getCanvasProjection();
        if (proj && brushConfigRef.current.mode !== 'push') {
          const [wx, wy] = screenToWorld(sx, sy, proj);
          onApplyMeshBrushStroke(
            selectedMeshPartId,
            prepared.bindingIndex,
            prepared.keyformIndex,
            wx,
            wy,
            0,
            0,
            false
          );
        }
        syncBrushCursor();
        return;
      }

      panDragRef.current = {
        active: true,
        startX: e.clientX,
        startY: e.clientY,
        panX: renderOptions.panX,
        panY: renderOptions.panY,
      };
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    [
      isMeshBrushActive,
      selectedMeshPartId,
      onPrepareMeshBrushStroke,
      rendererRef,
      onApplyMeshBrushStroke,
      syncBrushCursor,
      renderOptions.panX,
      renderOptions.panY,
    ]
  );

  const handleCanvasPointerMove = useCallback(
    (e: ReactPointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      if (isMeshBrushActive) {
        brushPointerRef.current = { visible: true, sx, sy };
        syncBrushCursor();
      }

      const stroke = brushStrokeRef.current;
      if (stroke.active) {
        const dsx = sx - stroke.lastSx;
        const dsy = sy - stroke.lastSy;
        const midSx = (stroke.lastSx + sx) * 0.5;
        const midSy = (stroke.lastSy + sy) * 0.5;
        stroke.lastSx = sx;
        stroke.lastSy = sy;

        const proj = rendererRef.current?.getCanvasProjection();
        if (!proj) return;
        const mode = brushConfigRef.current.mode;
        if (mode === 'push' && dsx === 0 && dsy === 0) return;

        const [wx, wy] = screenToWorld(midSx, midSy, proj);
        const [worldDx, worldDy] = screenDeltaToWorldDelta(dsx, dsy, proj);
        if (!Number.isFinite(wx) || !Number.isFinite(wy)) return;

        onApplyMeshBrushStroke(
          stroke.partId,
          stroke.bindingIndex,
          stroke.keyformIndex,
          wx,
          wy,
          worldDx,
          worldDy,
          false
        );
        return;
      }

      if (cpDragRef.current.active || !panDragRef.current.active) return;
      const dx = ((e.clientX - panDragRef.current.startX) / Math.max(1, rect.width)) * 2;
      const dy = -((e.clientY - panDragRef.current.startY) / Math.max(1, rect.height)) * 2;
      onPanChange(panDragRef.current.panX + dx, panDragRef.current.panY + dy);
    },
    [isMeshBrushActive, syncBrushCursor, rendererRef, onApplyMeshBrushStroke, onPanChange]
  );

  const handleCanvasPointerUp = useCallback(
    (e: ReactPointerEvent<HTMLCanvasElement>) => {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      if (brushStrokeRef.current.active) {
        const stroke = brushStrokeRef.current;
        stroke.active = false;
        onApplyMeshBrushStroke(
          stroke.partId,
          stroke.bindingIndex,
          stroke.keyformIndex,
          0,
          0,
          0,
          0,
          true
        );
        onEndGestureUndo();
      }
      panDragRef.current.active = false;
    },
    [onApplyMeshBrushStroke, onEndGestureUndo]
  );

  const handleCanvasPointerLeave = useCallback(() => {
    if (!brushStrokeRef.current.active) {
      brushPointerRef.current.visible = false;
      if (brushCursorGroupRef.current) {
        brushCursorGroupRef.current.style.display = 'none';
      }
    }
  }, []);

  const strokeInk = isDarkCanvas ? '#ffffff' : '#111111';
  const strokeHalo = isDarkCanvas ? 'rgba(0, 0, 0, 0.72)' : 'rgba(255, 255, 255, 0.84)';
  const handleFill = isDarkCanvas ? '#ffffff' : '#111111';
  const handleStroke = isDarkCanvas ? '#111111' : '#ffffff';

  return (
    <>
      <canvas
        ref={canvasRef}
        className={`w-full h-full block touch-none ${
          isMeshBrushActive ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'
        }`}
        onPointerDown={handleCanvasPointerDown}
        onPointerMove={handleCanvasPointerMove}
        onPointerUp={handleCanvasPointerUp}
        onPointerCancel={handleCanvasPointerUp}
        onPointerLeave={handleCanvasPointerLeave}
        onDoubleClick={() => {
          if (cpDragRef.current.active || isMeshBrushActive) return;
          onResetView();
        }}
        onWheel={(e) => {
          const delta = -e.deltaY * 0.0011;
          onZoomDelta(delta);
        }}
      />

      {/* Synchronized 1:1 Interactive Deformer & ArtMesh Sculpt Overlay */}
      <svg
        className="absolute inset-0 w-full h-full pointer-events-none z-[5] overflow-visible select-none"
        aria-hidden={!showDeformerOverlay}
      >
        <g ref={overlayGroupRef} style={{ display: 'none' }}>
          {selection?.kind === 'deformer' && selectedNode?.type === 'warp' && warpGeometry && (
            <>
              {/* Contrast halo edges */}
              {warpGeometry.edges.map((_, idx) => (
                <line
                  key={`h-${idx}`}
                  ref={(el) => {
                    haloEdgeRefs.current[idx] = el;
                  }}
                  stroke={strokeHalo}
                  strokeWidth={2.75}
                  pointerEvents="none"
                />
              ))}
              {/* Crisp Swiss hairline edges */}
              {warpGeometry.edges.map((_, idx) => (
                <line
                  key={`m-${idx}`}
                  ref={(el) => {
                    mainEdgeRefs.current[idx] = el;
                  }}
                  stroke={strokeInk}
                  strokeWidth={1.1}
                  pointerEvents="none"
                />
              ))}
              {/* Interactive 8x8px Swiss square control-point handles */}
              {Array.from({ length: warpGeometry.cpCount }, (_, cpIdx) => {
                const isActive = draggedCpIndex === cpIdx || hoveredCpIndex === cpIdx;
                const size = isActive ? 10 : 8;
                const half = size / 2;
                return (
                  <g
                    key={`cp-${cpIdx}`}
                    ref={(el) => {
                      cpGroupRefs.current[cpIdx] = el;
                    }}
                    style={{ pointerEvents: 'all' }}
                    className="cursor-move"
                    onPointerDown={(e) => handleCpPointerDown(cpIdx, e)}
                    onPointerMove={handleCpPointerMove}
                    onPointerUp={handleCpPointerUp}
                    onPointerCancel={handleCpPointerUp}
                    onPointerEnter={() => setHoveredCpIndex(cpIdx)}
                    onPointerLeave={() =>
                      setHoveredCpIndex((prev) => (prev === cpIdx ? null : prev))
                    }
                  >
                    {/* Generous invisible hit area for effortless grabbing */}
                    <rect x={-9} y={-9} width={18} height={18} fill="transparent" />
                    {/* Crisp 8x8px Swiss monochrome square */}
                    <rect
                      x={-half}
                      y={-half}
                      width={size}
                      height={size}
                      fill={isActive ? handleStroke : handleFill}
                      stroke={isActive ? handleFill : handleStroke}
                      strokeWidth={isActive ? 2 : 1.5}
                    />
                  </g>
                );
              })}
            </>
          )}

          {selection?.kind === 'deformer' && selectedNode?.type === 'rotation' && (
            <>
              {/* Rotated local +X axis arm */}
              <line
                ref={rotAxisXHaloRef}
                stroke={strokeHalo}
                strokeWidth={3.2}
                pointerEvents="none"
              />
              <line
                ref={rotAxisXRef}
                stroke={strokeInk}
                strokeWidth={1.5}
                pointerEvents="none"
              />
              <rect
                ref={rotAxisXCapRef}
                width={6}
                height={6}
                fill={handleFill}
                stroke={handleStroke}
                strokeWidth={1.2}
                pointerEvents="none"
              />
              <text
                ref={rotAxisXLabelRef}
                fill={strokeInk}
                stroke={strokeHalo}
                strokeWidth={2.5}
                paintOrder="stroke"
                fontSize={10}
                fontWeight={700}
                textAnchor="middle"
                pointerEvents="none"
              >
                X
              </text>

              {/* Rotated local +Y axis arm */}
              <line
                ref={rotAxisYHaloRef}
                stroke={strokeHalo}
                strokeWidth={3}
                pointerEvents="none"
              />
              <line
                ref={rotAxisYRef}
                stroke={strokeInk}
                strokeWidth={1.2}
                strokeDasharray="4 3"
                pointerEvents="none"
              />
              <text
                ref={rotAxisYLabelRef}
                fill={strokeInk}
                stroke={strokeHalo}
                strokeWidth={2.5}
                paintOrder="stroke"
                fontSize={10}
                fontWeight={700}
                textAnchor="middle"
                pointerEvents="none"
              >
                Y
              </text>

              {/* Live world-space origin crosshair */}
              <g ref={rotOriginGroupRef} pointerEvents="none">
                <line x1={-14} y1={0} x2={14} y2={0} stroke={strokeHalo} strokeWidth={3} />
                <line x1={0} y1={-14} x2={0} y2={14} stroke={strokeHalo} strokeWidth={3} />
                <line x1={-14} y1={0} x2={14} y2={0} stroke={strokeInk} strokeWidth={1.2} />
                <line x1={0} y1={-14} x2={0} y2={14} stroke={strokeInk} strokeWidth={1.2} />
                <rect
                  x={-8}
                  y={-8}
                  width={16}
                  height={16}
                  fill="none"
                  stroke={strokeInk}
                  strokeWidth={1}
                />
                <rect
                  x={-4}
                  y={-4}
                  width={8}
                  height={8}
                  fill={handleStroke}
                  stroke={handleFill}
                  strokeWidth={1.5}
                />
              </g>
            </>
          )}

          {selection?.kind === 'mesh' && (
            <>
              {/* Live deformed ArtMesh grid lines (updated imperatively at 60fps) */}
              <path
                ref={meshWireHaloRef}
                fill="none"
                stroke={strokeHalo}
                strokeWidth={2.2}
                pointerEvents="none"
              />
              <path
                ref={meshWireMainRef}
                fill="none"
                stroke={strokeInk}
                strokeWidth={0.9}
                strokeOpacity={0.82}
                pointerEvents="none"
              />
              {/* Subtle vertex dots */}
              <path
                ref={meshDotsHaloRef}
                fill="none"
                stroke={strokeHalo}
                strokeWidth={4.6}
                strokeLinecap="round"
                pointerEvents="none"
              />
              <path
                ref={meshDotsMainRef}
                fill="none"
                stroke={strokeInk}
                strokeWidth={2.6}
                strokeLinecap="round"
                pointerEvents="none"
              />
            </>
          )}
        </g>

        {/* Live circular ArtMesh sculpt brush cursor */}
        <g ref={brushCursorGroupRef} style={{ display: 'none' }} pointerEvents="none">
          <circle
            ref={brushCircleHaloRef}
            cx={0}
            cy={0}
            r={30}
            fill="none"
            stroke={strokeHalo}
            strokeWidth={2.8}
            strokeDasharray="5 4"
          />
          <circle
            ref={brushCircleMainRef}
            cx={0}
            cy={0}
            r={30}
            fill="none"
            stroke={strokeInk}
            strokeWidth={1.2}
            strokeDasharray="5 4"
          />
          <line x1={-4} y1={0} x2={4} y2={0} stroke={strokeHalo} strokeWidth={2.4} />
          <line x1={0} y1={-4} x2={0} y2={4} stroke={strokeHalo} strokeWidth={2.4} />
          <line x1={-4} y1={0} x2={4} y2={0} stroke={strokeInk} strokeWidth={1.1} />
          <line x1={0} y1={-4} x2={0} y2={4} stroke={strokeInk} strokeWidth={1.1} />
        </g>
      </svg>
    </>
  );
});
