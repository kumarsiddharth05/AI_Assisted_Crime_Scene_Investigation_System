/* Exact CanvasViewport coordinate transform for CSS/DPR/letterbox/zoom/pan. */

(function (global) {
  "use strict";

  class CanvasViewport {
    constructor(contentWidth, contentHeight) {
      this.contentWidth = Number(contentWidth) || 1;
      this.contentHeight = Number(contentHeight) || 1;
      this.cssWidth = 1;
      this.cssHeight = 1;
      this.dpr = 1;
      this.zoom = 1;
      this.panX = 0;
      this.panY = 0;
    }

    setContentSize(width, height) {
      this.contentWidth = Math.max(1, Number(width) || 1);
      this.contentHeight = Math.max(1, Number(height) || 1);
    }

    resizeCanvas(canvas) {
      const rect = canvas.getBoundingClientRect();
      const dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? window.devicePixelRatio : 1;
      this.cssWidth = Math.max(1, rect.width || canvas.clientWidth || 1);
      this.cssHeight = Math.max(1, rect.height || canvas.clientHeight || 1);
      this.dpr = dpr;
      const targetW = Math.max(1, Math.round(this.cssWidth * dpr));
      const targetH = Math.max(1, Math.round(this.cssHeight * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      return rect;
    }

    setDisplayMetrics(cssWidth, cssHeight, dpr) {
      this.cssWidth = Math.max(1, Number(cssWidth) || 1);
      this.cssHeight = Math.max(1, Number(cssHeight) || 1);
      this.dpr = Math.max(1, Number(dpr) || 1);
    }

    resetView() {
      this.zoom = 1;
      this.panX = 0;
      this.panY = 0;
    }

    getTransformParams() {
      const fitScale = Math.min(this.cssWidth / this.contentWidth, this.cssHeight / this.contentHeight);
      const fitOffsetX = (this.cssWidth - this.contentWidth * fitScale) / 2.0;
      const fitOffsetY = (this.cssHeight - this.contentHeight * fitScale) / 2.0;
      return { fitScale, fitOffsetX, fitOffsetY, zoom: this.zoom, panX: this.panX, panY: this.panY };
    }

    canonicalToCss(u, v) {
      const { fitScale, fitOffsetX, fitOffsetY, zoom, panX, panY } = this.getTransformParams();
      const x = (u * fitScale + fitOffsetX) * zoom + panX;
      const y = (v * fitScale + fitOffsetY) * zoom + panY;
      return { x, y };
    }

    cssToCanonical(cssX, cssY) {
      const { fitScale, fitOffsetX, fitOffsetY, zoom, panX, panY } = this.getTransformParams();
      const u = ((cssX - panX) / zoom - fitOffsetX) / fitScale;
      const v = ((cssY - panY) / zoom - fitOffsetY) / fitScale;
      return { u, v };
    }

    clientToCanonical(clientX, clientY, rect) {
      const cssX = clientX - rect.left;
      const cssY = clientY - rect.top;
      return this.cssToCanonical(cssX, cssY);
    }

    applyContextTransform(ctx) {
      const { fitScale, fitOffsetX, fitOffsetY, zoom, panX, panY } = this.getTransformParams();
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.translate(panX, panY);
      ctx.scale(zoom, zoom);
      ctx.translate(fitOffsetX, fitOffsetY);
      ctx.scale(fitScale, fitScale);
    }
  }

  function drawPrecisionLoupe(ctx, image, canonicalU, canonicalV, canvasCssW, canvasCssH, dpr) {
    if (!image || !Number.isFinite(canonicalU) || !Number.isFinite(canonicalV)) return;
    const loupeRadius = 56;
    const mag = 3.0;
    const srcHalf = loupeRadius / mag;
    const cx = canvasCssW - loupeRadius - 14;
    const cy = loupeRadius + 14;
    if (cx - loupeRadius < 0 || cy + loupeRadius > canvasCssH) return;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.beginPath();
    ctx.arc(cx, cy, loupeRadius, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = "#0b0f13";
    ctx.fillRect(cx - loupeRadius, cy - loupeRadius, loupeRadius * 2, loupeRadius * 2);

    ctx.drawImage(
      image,
      canonicalU - srcHalf,
      canonicalV - srcHalf,
      srcHalf * 2,
      srcHalf * 2,
      cx - loupeRadius,
      cy - loupeRadius,
      loupeRadius * 2,
      loupeRadius * 2
    );

    // Crosshair
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(cx - 12, cy);
    ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12);
    ctx.lineTo(cx, cy + 12);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, loupeRadius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { CanvasViewport, drawPrecisionLoupe };
  } else {
    global.CanvasViewport = CanvasViewport;
    global.drawPrecisionLoupe = drawPrecisionLoupe;
  }
})(typeof window !== "undefined" ? window : globalThis);
