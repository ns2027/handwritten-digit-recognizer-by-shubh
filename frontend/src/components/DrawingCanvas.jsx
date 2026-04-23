import { useEffect, useRef, useState, useCallback } from "react";

/**
 * Minimal dependency-free drawing canvas.
 * - White background, black stroke (thick) => matches MNIST-style input after inversion.
 * - Supports mouse + touch.
 * - Exposes getDataURL() via ref callback and a Clear button.
 */
export default function DrawingCanvas({ onChange, onClear, size = 420 }) {
  const canvasRef = useRef(null);
  const drawing = useRef(false);
  const lastPoint = useRef(null);
  const [isEmpty, setIsEmpty] = useState(true);

  const resetCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setIsEmpty(true);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = size;
    canvas.height = size;
    resetCanvas();
  }, [size, resetCanvas]);

  const getPos = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    let clientX, clientY;
    if (e.touches && e.touches.length > 0) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    } else {
      clientX = e.clientX;
      clientY = e.clientY;
    }
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY,
    };
  };

  const begin = (e) => {
    e.preventDefault();
    drawing.current = true;
    lastPoint.current = getPos(e);
  };

  const draw = (e) => {
    if (!drawing.current) return;
    e.preventDefault();
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const p = getPos(e);
    ctx.strokeStyle = "#111111";
    ctx.lineWidth = Math.max(16, size / 22);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(lastPoint.current.x, lastPoint.current.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    lastPoint.current = p;
    if (isEmpty) setIsEmpty(false);
  };

  const end = () => {
    if (!drawing.current) return;
    drawing.current = false;
    lastPoint.current = null;
    if (onChange) {
      const canvas = canvasRef.current;
      onChange(canvas.toDataURL("image/png"));
    }
  };

  const handleClear = () => {
    resetCanvas();
    if (onClear) onClear();
  };

  // Expose snapshot helper via ref if parent passes a callback
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.__getDataURL = () => canvas.toDataURL("image/png");
    canvas.__isEmpty = () => isEmpty;
  }, [isEmpty]);

  return (
    <div className="relative w-full" data-testid="drawing-canvas-wrapper">
      <div className="relative">
        <canvas
          ref={canvasRef}
          className="mv-canvas mv-shadow-heavy w-full aspect-square bg-white border-2 border-[#111111]"
          onMouseDown={begin}
          onMouseMove={draw}
          onMouseUp={end}
          onMouseLeave={end}
          onTouchStart={begin}
          onTouchMove={draw}
          onTouchEnd={end}
          data-testid="drawing-canvas"
        />
        <button
          type="button"
          onClick={handleClear}
          className="absolute top-3 right-3 z-10 bg-white border-2 border-[#111111] px-3 py-1 text-xs font-bold uppercase tracking-wider hover:bg-[#111111] hover:text-white transition-colors"
          data-testid="clear-canvas-button"
        >
          Clear
        </button>
      </div>
      <p className="mt-3 text-xs tracking-[0.2em] uppercase text-[#666]">
        Draw a single digit (0-9) — centered, bold strokes work best.
      </p>
    </div>
  );
}

export const getCanvasDataURL = (canvasEl) => {
  if (!canvasEl) return null;
  return canvasEl.__getDataURL ? canvasEl.__getDataURL() : null;
};
