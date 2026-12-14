/* Dual-canvas controller supporting Phase S7 persistent workspace & Phase S2 prototype. */

(function () {
  "use strict";

  const origCanvas = document.getElementById("origCanvas");
  const rectCanvas = document.getElementById("rectCanvas");
  const origVp = new CanvasViewport(640, 480);
  const rectVp = new CanvasViewport(800, 600);

  let serverMode = "prototype_s2";
  let activeDraftSeq = 0;
  let draftDebounceTimer = null;
  let inFlightCount = 0;

  let currentScene = null;
  let origImage = null;
  let maskImages = {};
  let rectImage = null;
  let currentCalibration = null;
  let corners = [];
  let checkpoints = [];
  let markers = [];
  let hoverCanonical = null;
  let draggingTarget = null;

  // S7 persistent workspace state
  let activeCaseId = null;
  let casePhotos = [];
  let casePlanes = [];
  let caseCalibrations = [];
  let casePositions = [];
  let caseMeasurements = [];
  let activePhoto = null;
  let activePlaneEntry = null;
  let activeVisualContext = null;
  let activeCalRevId = null;
  let activeSuggestedPoint = null; // { u, v, det_ref, method, plane_x, plane_y }

  const statusEl = document.getElementById("statusText");
  const qualityEl = document.getElementById("qualityText");
  const condEl = document.getElementById("condText");
  const indepEl = document.getElementById("indepText");
  const measureEl = document.getElementById("measureText");
  const exportSelEl = document.getElementById("exportSelectionText");
  const savedMeasEl = document.getElementById("savedMeasurementsText");
  const errorBannerEl = document.getElementById("errorBanner");
  const loadingEl = document.getElementById("loadingIndicator");

  function setStatus(msg, isWarn) {
    if (statusEl) {
      statusEl.textContent = msg;
      statusEl.className = isWarn ? "status-warn" : "";
    }
  }

  function showError(msg) {
    if (errorBannerEl) {
      errorBannerEl.textContent = msg;
      errorBannerEl.style.display = "block";
    }
    setStatus(msg, true);
  }

  function clearError() {
    if (errorBannerEl) {
      errorBannerEl.textContent = "";
      errorBannerEl.style.display = "none";
    }
  }

  function setLoading(delta) {
    inFlightCount = Math.max(0, inFlightCount + delta);
    if (loadingEl) {
      loadingEl.style.display = inFlightCount > 0 ? "inline-block" : "none";
    }
  }

  function loadImg(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to load " + url));
      img.src = url;
    });
  }

  async function apiFetch(url, opts) {
    setLoading(1);
    try {
      const res = await fetch(url, opts);
      let data = {};
      try {
        data = await res.json();
      } catch (_) {
        data = {};
      }
      if (!res.ok) {
        const errMsg = data.error || `HTTP ${res.status} request failed`;
        showError(errMsg);
        throw new Error(errMsg);
      }
      clearError();
      return data;
    } finally {
      setLoading(-1);
    }
  }

  function isChecked(id, fallback) {
    const el = document.getElementById(id);
    return el ? !!el.checked : fallback;
  }

  function setDisabled(id, flag) {
    const el = document.getElementById(id);
    if (el) el.disabled = !!flag;
  }

  function defaultCornersForSize(w, h) {
    return [
      { u: w * 0.2, v: h * 0.2, label: "TL" },
      { u: w * 0.8, v: h * 0.2, label: "TR" },
      { u: w * 0.85, v: h * 0.85, label: "BR" },
      { u: w * 0.15, v: h * 0.85, label: "BL" },
    ];
  }

  function drawOrig() {
    if (!origCanvas) return;
    origVp.resizeCanvas(origCanvas);
    const ctx = origCanvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, origCanvas.width, origCanvas.height);

    if (!origImage) return;
    origVp.applyContextTransform(ctx);
    ctx.drawImage(origImage, 0, 0);

    const showMasks = isChecked("toggleMasks", true);
    const showBoxes = isChecked("toggleBBoxes", true);
    const showLabels = isChecked("toggleLabels", true);
    const showUnreviewed = isChecked("toggleUnreviewed", true);
    const showConfirmedPos = isChecked("toggleConfirmedPos", true);
    const showLoupe = isChecked("toggleLoupe", true);

    const dets = currentScene
      ? currentScene.detections
      : activeVisualContext
        ? [
            ...activeVisualContext.confirmed_detections,
            ...(showUnreviewed ? activeVisualContext.unreviewed_detections : []),
          ]
        : [];

    if (showMasks) {
      for (const det of dets) {
        const key = det.det_id || det.ref;
        const m = maskImages[key];
        if (m) ctx.drawImage(m, 0, 0);
      }
    }

    if (showBoxes) {
      ctx.lineWidth = 2;
      for (const det of dets) {
        const [x1, y1, x2, y2] = det.bbox_xyxy;
        const confirmed = det.disposition === "confirmed";
        ctx.strokeStyle = confirmed ? "#22c55e" : "#f59e0b";
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        if (showLabels) {
          ctx.fillStyle = confirmed ? "#22c55e" : "#fbbf24";
          ctx.font = "12px system-ui";
          ctx.fillText(det.evidence_ref || det.ref || det.label, x1 + 4, Math.max(14, y1 - 4));
        }
      }
    }

    // Fitting control points (amber numbered circles)
    if (corners.length === 4) {
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(corners[0].u, corners[0].v);
      for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].u, corners[i].v);
      ctx.closePath();
      ctx.stroke();

      corners.forEach((c) => {
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(c.u, c.v, 6, 0, Math.PI * 2);
        ctx.fill();
        if (showLabels) {
          ctx.fillStyle = "#fde68a";
          ctx.font = "bold 12px system-ui";
          ctx.fillText(c.label, c.u + 8, c.v - 6);
        }
      });
    }

    // Independent validation checkpoints (cyan diamonds)
    checkpoints.forEach((cp, idx) => {
      const r = 6;
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.moveTo(cp.u, cp.v - r);
      ctx.lineTo(cp.u + r, cp.v);
      ctx.lineTo(cp.u, cp.v + r);
      ctx.lineTo(cp.u - r, cp.v);
      ctx.closePath();
      ctx.fill();
      if (showLabels) {
        ctx.fillStyle = "#bae6fd";
        ctx.font = "bold 11px system-ui";
        ctx.fillText(cp.label || `CP${idx + 1}`, cp.u + 8, cp.v + 4);
      }
    });

    // Preview suggested point
    if (activeSuggestedPoint) {
      ctx.save();
      ctx.strokeStyle = "#a855f7";
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(activeSuggestedPoint.u, activeSuggestedPoint.v, 8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Evidence markers (dashed for draft, solid green for confirmed, red if stale)
    markers.forEach((m) => {
      if (m.confirmed && !showConfirmedPos) return;
      ctx.save();
      ctx.strokeStyle = m.stale ? "#ef4444" : m.confirmed ? "#22c55e" : "#facc15";
      ctx.lineWidth = 2;
      if (!m.confirmed) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(m.u, m.v, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      if (showLabels) {
        ctx.fillStyle = m.stale ? "#fca5a5" : m.confirmed ? "#86efac" : "#fef08a";
        ctx.font = "bold 12px system-ui";
        ctx.fillText(m.label || m.evidence_ref, m.u + 9, m.v + 4);
      }
    });

    if (showLoupe && hoverCanonical && typeof drawPrecisionLoupe === "function") {
      drawPrecisionLoupe(ctx, origImage, hoverCanonical.u, hoverCanonical.v, origVp.cssWidth, origVp.cssHeight, origVp.dpr);
    }
  }

  function drawRect() {
    if (!rectCanvas) return;
    rectVp.resizeCanvas(rectCanvas);
    const ctx = rectCanvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, rectCanvas.width, rectCanvas.height);

    if (!rectImage) return;
    rectVp.applyContextTransform(ctx);
    ctx.drawImage(rectImage, 0, 0);

    const showLabels = isChecked("toggleLabels", true);
    const showMeasurements = isChecked("toggleMeasurements", true);
    const showConfirmedPos = isChecked("toggleConfirmedPos", true);

    if (currentCalibration) {
      const s = currentCalibration.rect_pixels_per_unit || 100.0;
      const visibleMarkers = markers.filter((m) => Number.isFinite(m.plane_x) && Number.isFinite(m.plane_y));
      visibleMarkers.forEach((m) => {
        if (m.confirmed && !showConfirmedPos) return;
        const col = m.plane_x * s;
        const row = m.plane_y * s;
        ctx.save();
        ctx.strokeStyle = m.stale ? "#ef4444" : m.confirmed ? "#22c55e" : "#facc15";
        ctx.lineWidth = 2;
        if (!m.confirmed) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(col, row, 7, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
        if (showLabels) {
          ctx.fillStyle = m.stale ? "#fca5a5" : m.confirmed ? "#86efac" : "#fef08a";
          ctx.font = "bold 12px system-ui";
          ctx.fillText(`${m.label || m.evidence_ref} (${m.plane_x.toFixed(2)}, ${m.plane_y.toFixed(2)})`, col + 9, row + 4);
        }
      });

      if (showMeasurements && visibleMarkers.length >= 2) {
        const m0 = visibleMarkers[0];
        const m1 = visibleMarkers[1];
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(m0.plane_x * s, m0.plane_y * s);
        ctx.lineTo(m1.plane_x * s, m1.plane_y * s);
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  function renderAll() {
    drawOrig();
    drawRect();
  }

  function scheduleDraftCalibration() {
    if (draftDebounceTimer) clearTimeout(draftDebounceTimer);
    draftDebounceTimer = setTimeout(() => {
      if (serverMode === "workspace_s7") {
        runWorkspaceCalibrateDraft().catch(() => {});
      } else {
        runPrototypeCalibrate().catch(() => {});
      }
    }, 120);
  }

  // -------------------------------------------------------------------------
  // S2 Prototype Mode
  // -------------------------------------------------------------------------

  async function loadPrototypeDemoScene() {
    const exif = document.getElementById("exifSelect").value;
    setStatus("Loading synthetic scene...", false);
    const scene = await apiFetch(`/api/demo-scene?exif_orientation=${encodeURIComponent(exif)}`);
    currentScene = scene;
    currentCalibration = null;
    rectImage = null;
    checkpoints = [];
    origVp.setContentSize(scene.canonical_width, scene.canonical_height);
    origVp.resetView();

    corners = scene.corners_uv.map((pt, idx) => ({
      u: pt[0],
      v: pt[1],
      label: ["TL", "TR", "BR", "BL"][idx],
    }));
    markers = scene.detections.map((d) => ({
      det_id: d.det_id,
      evidence_ref: d.evidence_ref,
      label: d.evidence_ref,
      u: d.anchor_uv[0],
      v: d.anchor_uv[1],
      plane_x: null,
      plane_y: null,
      confirmed: false,
      stale: false,
    }));

    origImage = await loadImg(scene.image_url);
    maskImages = {};
    for (const det of scene.detections) {
      maskImages[det.det_id] = await loadImg(det.mask_url);
    }
    setStatus(`Loaded EXIF ${scene.exif_orientation} (${scene.canonical_width}x${scene.canonical_height})`, false);
    renderAll();
  }

  async function runPrototypeCalibrate() {
    if (!currentScene || corners.length !== 4) return;
    const seq = ++activeDraftSeq;
    const calState = document.getElementById("calStateSelect").value;
    const w = parseFloat(document.getElementById("planeWidth").value) || 4.0;
    const l = parseFloat(document.getElementById("planeLength").value) || 3.0;
    const planeCoords =
      calState === "metric_calibrated"
        ? [[0, 0], [w, 0], [w, l], [0, l]]
        : [[0, 0], [w / l, 0], [w / l, 1.0], [0, 1.0]];

    const correspondences = corners.map((c, idx) => ({
      u: c.u,
      v: c.v,
      x: planeCoords[idx][0],
      y: planeCoords[idx][1],
      label: c.label,
    }));

    const res = await apiFetch("/api/draft/calibrate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scene_id: currentScene.scene_id,
        calibration_state: calState,
        plane_width: w,
        plane_length: l,
        correspondences,
      }),
    });
    if (seq !== activeDraftSeq) return;

    currentCalibration = res;
    rectVp.setContentSize(res.rect_width_px, res.rect_height_px);
    rectVp.resetView();
    rectImage = await loadImg(res.rectified_url + "?t=" + Date.now());

    qualityEl.textContent = res.quality_state;
    condEl.textContent = `${res.diagnostics.normalized_condition_number.toExponential(2)} / ${res.diagnostics.min_denominator_ratio.toFixed(3)}`;
    indepEl.textContent = "false (unverified draft)";

    for (const m of markers) {
      const mapped = await apiFetch("/api/draft/map-point", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ calibration_id: res.calibration_id, u: m.u, v: m.v }),
      });
      m.plane_x = mapped.plane_x;
      m.plane_y = mapped.plane_y;
    }
    setStatus("Draft calibration & rectification updated.", false);
    renderAll();
  }

  async function runPrototypeMeasure() {
    if (!currentCalibration || markers.length < 2) return;
    const res = await apiFetch("/api/draft/measure", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        calibration_id: currentCalibration.calibration_id,
        p1: { plane_x: markers[0].plane_x, plane_y: markers[0].plane_y },
        p2: { plane_x: markers[1].plane_x, plane_y: markers[1].plane_y },
      }),
    });
    measureEl.textContent = `${res.distance_m.toFixed(3)} m (dx=${res.dx_m.toFixed(3)}, dy=${res.dy_m.toFixed(3)})`;
    renderAll();
  }

  // -------------------------------------------------------------------------
  // S7 Workspace Mode
  // -------------------------------------------------------------------------

  function getActivePlaneRev() {
    if (!activePlaneEntry) return null;
    const revs = activePlaneEntry.revisions || [];
    if (!revs.length) return null;
    const curId = activePlaneEntry.plane.current_revision_id;
    return revs.find((r) => r.plane_revision_id === curId) || revs[revs.length - 1];
  }

  function syncPlaneUI() {
    const badge = document.getElementById("planeStatusBadge");
    const rev = getActivePlaneRev();
    if (!activePlaneEntry || !rev) {
      if (badge) badge.textContent = "no plane";
      setDisabled("confirmPlaneBtn", true);
      setDisabled("calibrateBtn", true);
      return;
    }
    if (badge) {
      badge.textContent = `${activePlaneEntry.plane.plane_id} (${rev.status}, ${rev.calibration_state})`;
      badge.className = rev.status === "confirmed" ? "badge ok" : "badge";
    }
    if (rev.width_m) document.getElementById("planeWidth").value = rev.width_m;
    if (rev.length_m) document.getElementById("planeLength").value = rev.length_m;
    document.getElementById("calStateSelect").value = rev.calibration_state;
    setDisabled("confirmPlaneBtn", rev.status === "confirmed");
    const integrityOk = activePhoto ? !!activePhoto.integrity_ok : false;
    setDisabled("calibrateBtn", rev.status !== "confirmed" || !integrityOk);
  }

  function samePhotoId(a, b) {
    if (!a || !b) return false;
    return String(a).split("::").pop() === String(b).split("::").pop();
  }

  function syncCalibrationAndPositionsUI() {
    const calBadge = document.getElementById("calStatusBadge");
    const planeRev = getActivePlaneRev();
    let matchedCalRev = null;
    let matchedCheckpoints = [];

    if (activePhoto && planeRev) {
      for (const entry of caseCalibrations) {
        if (!samePhotoId(entry.calibration.photo_id, activePhoto.photo_id)) continue;
        const revs = entry.revisions || [];
        const cand = revs.find((x) => x.revision.plane_revision_id === planeRev.plane_revision_id);
        if (cand) {
          matchedCalRev = cand;
          matchedCheckpoints = cand.checkpoints || [];
        }
      }
    }

    if (matchedCalRev) {
      activeCalRevId = matchedCalRev.revision.calibration_revision_id;
      checkpoints = matchedCheckpoints.map((ck) => ({
        u: ck.image_u,
        v: ck.image_v,
        label: ck.label,
        residual_error: ck.residual_error,
      }));
      if (matchedCalRev.control_points && matchedCalRev.control_points.length === 4) {
        corners = matchedCalRev.control_points.map((cp) => ({
          u: cp.image_u,
          v: cp.image_v,
          label: cp.label || "PT",
        }));
      }
      if (calBadge) {
        const stTxt = matchedCalRev.status.is_current ? "current" : "STALE";
        calBadge.textContent = `${activeCalRevId} (${matchedCalRev.revision.confirmation_status}, ${stTxt})`;
        calBadge.className = matchedCalRev.revision.confirmation_status === "confirmed" && matchedCalRev.status.is_current ? "badge ok" : "badge";
      }
      qualityEl.textContent = matchedCalRev.revision.quality_state;
      indepEl.textContent = `${matchedCheckpoints.length > 0} (checkpoints: ${matchedCheckpoints.length})`;
      setDisabled("confirmCalBtn", matchedCalRev.revision.confirmation_status === "confirmed");
      setDisabled("addCheckpointBtn", matchedCalRev.revision.confirmation_status === "confirmed");
    } else {
      activeCalRevId = null;
      checkpoints = [];
      if (calBadge) {
        calBadge.textContent = "cal: none";
        calBadge.className = "badge";
      }
      setDisabled("confirmCalBtn", true);
      setDisabled("addCheckpointBtn", true);
    }

    // Populate position selectors & markers
    const posSel = document.getElementById("posSelect");
    const posASel = document.getElementById("posASelect");
    const posBSel = document.getElementById("posBSelect");
    const prevPos = posSel ? posSel.value : "";
    const prevPosA = posASel ? posASel.value : "";
    const prevPosB = posBSel ? posBSel.value : "";

    [posSel, posASel, posBSel].forEach((sel) => {
      if (sel) sel.innerHTML = "";
    });

    const newMarkers = [];
    const confirmedRevs = [];
    for (const pEntry of casePositions) {
      const revs = pEntry.revisions || [];
      for (const rWrap of revs) {
        const r = rWrap.revision;
        const st = rWrap.status;
        const label = `${r.position_revision_id} (${r.confirmation_status}${st.is_current ? "" : ", STALE"}${r.off_plane_flag ? ", OFF-PLANE" : ""})`;
        if (posSel) {
          const opt = document.createElement("option");
          opt.value = r.position_revision_id;
          opt.textContent = label;
          posSel.appendChild(opt);
        }
        if (r.confirmation_status === "confirmed" && st.is_current && !r.off_plane_flag) {
          confirmedRevs.push(r);
          [posASel, posBSel].forEach((sel) => {
            if (sel) {
              const opt = document.createElement("option");
              opt.value = r.position_revision_id;
              opt.textContent = `${r.position_revision_id} (${r.plane_x.toFixed(2)}, ${r.plane_y.toFixed(2)})`;
              sel.appendChild(opt);
            }
          });
        }
        if (!activePhoto || samePhotoId(r.photo_id, activePhoto.photo_id)) {
          newMarkers.push({
            position_id: r.position_id,
            position_revision_id: r.position_revision_id,
            evidence_ref: r.evidence_id,
            label: r.position_revision_id,
            u: r.image_u,
            v: r.image_v,
            plane_x: r.plane_x,
            plane_y: r.plane_y,
            confirmed: r.confirmation_status === "confirmed",
            stale: !st.is_current,
          });
        }
      }
    }
    markers = newMarkers;
    if (posSel && prevPos && [...posSel.options].some((o) => o.value === prevPos)) posSel.value = prevPos;
    if (posASel && prevPosA && [...posASel.options].some((o) => o.value === prevPosA)) posASel.value = prevPosA;
    if (posBSel) {
      if (prevPosB && [...posBSel.options].some((o) => o.value === prevPosB)) {
        posBSel.value = prevPosB;
      } else if (posBSel.options.length >= 2) {
        posBSel.selectedIndex = 1;
      }
    }

    if (savedMeasEl) {
      if (!caseMeasurements.length) {
        savedMeasEl.textContent = "-";
      } else {
        savedMeasEl.textContent = caseMeasurements
          .map((m) => `${m.measurement.measurement_id}: ${m.measurement.nominal_value.toFixed(3)} m (${m.status.is_current ? "current" : "STALE"})`)
          .join(" | ");
      }
    }
    renderAll();
  }

  async function refreshCaseSpatialData(caseId) {
    const [planesData, calsData, posData, measData] = await Promise.all([
      apiFetch(`/api/cases/${encodeURIComponent(caseId)}/planes`),
      apiFetch(`/api/cases/${encodeURIComponent(caseId)}/calibrations`),
      apiFetch(`/api/cases/${encodeURIComponent(caseId)}/positions`),
      apiFetch(`/api/cases/${encodeURIComponent(caseId)}/measurements`),
    ]);
    casePlanes = planesData.planes || [];
    caseCalibrations = calsData.calibrations || [];
    casePositions = posData.positions || [];
    caseMeasurements = measData.measurements || [];

    const planeSel = document.getElementById("planeSelect");
    const prevPlane = planeSel.value;
    planeSel.innerHTML = "";
    for (const pl of casePlanes) {
      const opt = document.createElement("option");
      opt.value = pl.plane.plane_id;
      opt.textContent = `${pl.plane.plane_id} — ${pl.plane.name}`;
      planeSel.appendChild(opt);
    }
    if (prevPlane && casePlanes.some((pl) => pl.plane.plane_id === prevPlane)) {
      planeSel.value = prevPlane;
      activePlaneEntry = casePlanes.find((pl) => pl.plane.plane_id === prevPlane) || null;
    } else {
      activePlaneEntry = casePlanes.length > 0 ? casePlanes[0] : null;
    }

    if (activePlaneEntry && exportSelEl) {
      try {
        const mp = await apiFetch(
          `/api/cases/${encodeURIComponent(caseId)}/planes/${encodeURIComponent(activePlaneEntry.plane.plane_id)}/multiphoto`
        );
        const entries = Object.entries(mp.export_resolutions || {});
        exportSelEl.textContent = entries.length
          ? entries.map(([ev, r]) => `${ev}: ${r.status}${r.selected_position_revision_id ? " -> " + r.selected_position_revision_id : ""}`).join(" | ")
          : "-";
      } catch (_) {}
    }

    syncPlaneUI();
    syncCalibrationAndPositionsUI();
  }

  async function initWorkspaceMode() {
    document.getElementById("workspaceControls").style.display = "flex";
    document.getElementById("loadDemoBtn").style.display = "none";
    document.getElementById("exifLabel").style.display = "none";
    document.getElementById("modeSubtitle").textContent = "Phase S7 Persistent SQLite Workspace";
    const badge = document.getElementById("modeBadge");
    badge.textContent = "PERSISTENT SQLITE WORKSPACE (PHASE S7)";
    badge.className = "badge ok";

    const data = await apiFetch("/api/cases");
    const caseSel = document.getElementById("caseSelect");
    caseSel.innerHTML = "";
    for (const c of data.cases) {
      const opt = document.createElement("option");
      opt.value = c.case_id;
      opt.textContent = `${c.case_id} — ${c.title}`;
      caseSel.appendChild(opt);
    }
    if (data.cases.length > 0) {
      await loadWorkspaceCase(data.cases[0].case_id);
    } else {
      setStatus("No cases found in workspace.", true);
    }
  }

  async function loadWorkspaceCase(caseId) {
    activeCaseId = caseId;
    activePhoto = null;
    activePlaneEntry = null;
    activeVisualContext = null;
    activeCalRevId = null;
    activeSuggestedPoint = null;
    origImage = null;
    rectImage = null;
    maskImages = {};
    corners = [];
    checkpoints = [];
    markers = [];
    if (measureEl) measureEl.textContent = "-";
    if (exportSelEl) exportSelEl.textContent = "-";
    const rptListEl = document.getElementById("reportList");
    if (rptListEl) rptListEl.textContent = "Loading reports...";
    const rptFrame = document.getElementById("reportPreviewFrame");
    if (rptFrame) rptFrame.removeAttribute("src");
    const openLnk = document.getElementById("openReportPreviewLink");
    const dlLnk = document.getElementById("downloadReportLink");
    if (openLnk) openLnk.classList.add("hidden");
    if (dlLnk) dlLnk.classList.add("hidden");

    const photosData = await apiFetch(`/api/cases/${encodeURIComponent(caseId)}/photos`);
    casePhotos = photosData.photos || [];
    const photoSel = document.getElementById("photoSelect");
    photoSel.innerHTML = "";
    for (const p of casePhotos) {
      const opt = document.createElement("option");
      opt.value = p.photo_id;
      opt.textContent = `${p.photo_id} (${p.canonical_width}x${p.canonical_height})${p.integrity_ok ? "" : " [INTEGRITY FAIL]"}`;
      photoSel.appendChild(opt);
    }

    await refreshCaseSpatialData(caseId);
    await refreshCaseReports(caseId);
    if (casePhotos.length > 0) {
      await loadWorkspacePhoto(casePhotos[0]);
    } else {
      renderAll();
    }
  }

  async function loadWorkspacePhoto(photoMeta) {
    activePhoto = photoMeta;
    activeSuggestedPoint = null;
    origVp.setContentSize(photoMeta.canonical_width, photoMeta.canonical_height);
    origVp.resetView();

    if (!photoMeta.integrity_ok) {
      origImage = null;
      rectImage = null;
      showError(`Photo ${photoMeta.photo_id} failed SHA-256 integrity check! Authoritative mapping blocked.`);
      syncPlaneUI();
      renderAll();
      return;
    }

    origImage = await loadImg(photoMeta.image_url);
    activeVisualContext = await apiFetch(
      `/api/cases/${encodeURIComponent(activeCaseId)}/photos/${encodeURIComponent(photoMeta.photo_id)}/visual-context`
    );

    const evSel = document.getElementById("evidenceSelect");
    const detSel = document.getElementById("detSelect");
    if (evSel) {
      evSel.innerHTML = "";
      for (const ev of activeVisualContext.eligible_evidence || []) {
        const opt = document.createElement("option");
        opt.value = ev.ref;
        opt.textContent = `${ev.ref} — ${ev.label}`;
        evSel.appendChild(opt);
      }
    }
    if (detSel) {
      detSel.innerHTML = "";
      const noneOpt = document.createElement("option");
      noneOpt.value = "";
      noneOpt.textContent = "(none / manual)";
      detSel.appendChild(noneOpt);
      for (const d of [...activeVisualContext.confirmed_detections, ...activeVisualContext.unreviewed_detections]) {
        const opt = document.createElement("option");
        opt.value = d.ref;
        opt.textContent = `${d.ref} [${d.disposition}]`;
        detSel.appendChild(opt);
      }
    }

    corners = defaultCornersForSize(photoMeta.canonical_width, photoMeta.canonical_height);
    maskImages = {};
    for (const det of [...activeVisualContext.confirmed_detections, ...activeVisualContext.unreviewed_detections]) {
      if (det.mask_path) {
        try {
          maskImages[det.ref] = await loadImg(
            `/api/cases/${encodeURIComponent(activeCaseId)}/photos/${encodeURIComponent(photoMeta.photo_id)}/masks/${encodeURIComponent(det.ref)}.png`
          );
        } catch (_) {}
      }
    }
    syncPlaneUI();
    syncCalibrationAndPositionsUI();
    setStatus(`Loaded ${photoMeta.photo_id} (${photoMeta.canonical_width}x${photoMeta.canonical_height}, SHA-256 verified).`, false);
    renderAll();
  }

  async function runWorkspaceCalibrateDraft() {
    if (!activeCaseId || !activePhoto || !activePlaneEntry || corners.length !== 4) return;
    const seq = ++activeDraftSeq;
    const planeRev = getActivePlaneRev();
    const w = parseFloat(document.getElementById("planeWidth").value) || 4.0;
    const l = parseFloat(document.getElementById("planeLength").value) || 3.0;
    const isMetric = !planeRev || planeRev.calibration_state === "metric_calibrated";
    const planeCoords = isMetric ? [[0, 0], [w, 0], [w, l], [0, l]] : [[0, 0], [w / l, 0], [w / l, 1.0], [0, 1.0]];
    const correspondences = corners.map((c, idx) => ({
      u: c.u,
      v: c.v,
      x: planeCoords[idx][0],
      y: planeCoords[idx][1],
      label: c.label,
    }));

    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/calibrations/draft`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        photo_id: activePhoto.photo_id,
        plane_id: activePlaneEntry.plane.plane_id,
        correspondences,
      }),
    });
    if (seq !== activeDraftSeq) return;

    activeCalRevId = res.revision.calibration_revision_id;
    currentCalibration = { rect_pixels_per_unit: 100.0 };
    rectImage = await loadImg(res.draft_rectified_url + "?t=" + Date.now());
    rectVp.setContentSize(rectImage.width || 400, rectImage.height || 300);
    rectVp.resetView();
    qualityEl.textContent = res.revision.quality_state;
    condEl.textContent = `${Number(res.diagnostics.normalized_condition_number || 0).toExponential(2)}`;
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Saved calibration draft ${activeCalRevId}.`, false);
    renderAll();
  }

  // -------------------------------------------------------------------------
  // S7 Button & Selector Wiring
  // -------------------------------------------------------------------------

  function onAsync(id, eventName, handler) {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener(eventName, (evt) => {
      Promise.resolve(handler(evt)).catch(() => {
        /* apiFetch already surfaces errors via showError/errorBanner */
      });
    });
  }

  document.getElementById("caseSelect").addEventListener("change", (evt) => {
    loadWorkspaceCase(evt.target.value).catch(() => {});
  });

  document.getElementById("photoSelect").addEventListener("change", (evt) => {
    const ph = casePhotos.find((p) => p.photo_id === evt.target.value);
    if (ph) loadWorkspacePhoto(ph).catch(() => {});
  });

  document.getElementById("planeSelect").addEventListener("change", (evt) => {
    activePlaneEntry = casePlanes.find((pl) => pl.plane.plane_id === evt.target.value) || null;
    syncPlaneUI();
    syncCalibrationAndPositionsUI();
  });

  onAsync("createPlaneBtn", "click", async () => {
    if (!activeCaseId) return;
    const name = document.getElementById("planeNameInput").value.trim() || "Primary Floor";
    const calState = document.getElementById("calStateSelect").value;
    const unit = document.getElementById("unitSelect").value;
    const width = parseFloat(document.getElementById("planeWidth").value);
    const length = parseFloat(document.getElementById("planeLength").value);
    const body =
      calState === "metric_calibrated"
        ? { name, room: activePhoto ? activePhoto.room : null, calibration_state: calState, width, length, unit, confirm: false }
        : { name, room: activePhoto ? activePhoto.room : null, calibration_state: calState, aspect_ratio: width / Math.max(length, 1e-6), confirm: false };

    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/planes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    await refreshCaseSpatialData(activeCaseId);
    document.getElementById("planeSelect").value = res.plane.plane_id;
    activePlaneEntry = casePlanes.find((pl) => pl.plane.plane_id === res.plane.plane_id) || null;
    syncPlaneUI();
    setStatus(`Created plane ${res.plane.plane_id} (${res.revision.plane_revision_id}, draft).`, false);
  });

  onAsync("confirmPlaneBtn", "click", async () => {
    const rev = getActivePlaneRev();
    if (!activeCaseId || !activePlaneEntry || !rev) return;
    await apiFetch(
      `/api/cases/${encodeURIComponent(activeCaseId)}/planes/${encodeURIComponent(activePlaneEntry.plane.plane_id)}/revisions/${encodeURIComponent(rev.plane_revision_id)}/confirm`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }
    );
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Confirmed plane revision ${rev.plane_revision_id}.`, false);
  });

  onAsync("addCheckpointBtn", "click", async () => {
    if (!activeCaseId || !activeCalRevId) {
      showError("Create a calibration draft before adding checkpoints.");
      return;
    }
    const u = parseFloat(document.getElementById("cpUInput").value);
    const v = parseFloat(document.getElementById("cpVInput").value);
    const x = parseFloat(document.getElementById("cpXInput").value);
    const y = parseFloat(document.getElementById("cpYInput").value);
    const res = await apiFetch(
      `/api/cases/${encodeURIComponent(activeCaseId)}/calibrations/${encodeURIComponent(activeCalRevId)}/checkpoints`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ u, v, x, y, label: `CP${checkpoints.length + 1}` }),
      }
    );
    await refreshCaseSpatialData(activeCaseId);
    const latest = res.checkpoints[res.checkpoints.length - 1];
    setStatus(`Added checkpoint ${latest.label} (residual=${Number(latest.residual_error).toFixed(4)}).`, false);
  });

  onAsync("confirmCalBtn", "click", async () => {
    if (!activeCaseId || !activeCalRevId) return;
    const res = await apiFetch(
      `/api/cases/${encodeURIComponent(activeCaseId)}/calibrations/${encodeURIComponent(activeCalRevId)}/confirm`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pixels_per_unit: 100.0 }),
      }
    );
    currentCalibration = { rect_pixels_per_unit: 100.0 };
    rectImage = await loadImg(res.asset_url + "?t=" + Date.now());
    rectVp.setContentSize(rectImage.width || 400, rectImage.height || 300);
    rectVp.resetView();
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Confirmed calibration ${activeCalRevId} (asset ${res.asset.asset_id}).`, false);
  });

  onAsync("suggestPosBtn", "click", async () => {
    if (!activeCaseId || !activePhoto || !activeCalRevId) {
      showError("Select an active photo and calibration before suggesting a position.");
      return;
    }
    const evRef = document.getElementById("evidenceSelect").value || null;
    const detRef = document.getElementById("detSelect").value || null;
    const method = document.getElementById("posMethodSelect").value;
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/positions/suggest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        photo_id: activePhoto.photo_id,
        calibration_revision_id: activeCalRevId,
        evidence_id: evRef,
        det_ref: detRef,
        method: method === "manual" ? "mask_centroid" : method,
      }),
    });
    activeSuggestedPoint = {
      u: res.suggestion.u,
      v: res.suggestion.v,
      det_ref: res.suggestion.source_det_ref,
      method: res.suggestion.method,
      plane_x: res.plane_point.x,
      plane_y: res.plane_point.y,
    };
    setStatus(`Preview suggestion (${res.suggestion.u.toFixed(1)}, ${res.suggestion.v.toFixed(1)}): ${res.suggestion.disclaimer}`, !res.eligible_for_confirmation);
    renderAll();
  });

  onAsync("saveDraftPosBtn", "click", async () => {
    if (!activeCaseId || !activeCalRevId) {
      showError("Calibration revision required before saving a position draft.");
      return;
    }
    const evidenceId = document.getElementById("evidenceSelect").value;
    if (!evidenceId) {
      showError("Select an evidence item first.");
      return;
    }
    const method = document.getElementById("posMethodSelect").value;
    const detRef = method === "manual" ? null : document.getElementById("detSelect").value || null;
    const pt = activeSuggestedPoint || hoverCanonical || { u: origVp.contentWidth / 2, v: origVp.contentHeight / 2 };
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/positions/draft`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        evidence_id: evidenceId,
        calibration_revision_id: activeCalRevId,
        image_u: pt.u,
        image_v: pt.v,
        det_ref: detRef,
        positioning_method: method,
        plane_membership_confirmed: isChecked("planeMembershipCheck", false),
      }),
    });
    activeSuggestedPoint = null;
    await refreshCaseSpatialData(activeCaseId);
    document.getElementById("posSelect").value = res.revision.position_revision_id;
    setStatus(`Saved position draft ${res.revision.position_revision_id}.`, false);
  });

  onAsync("confirmPosBtn", "click", async () => {
    const posRevId = document.getElementById("posSelect").value;
    if (!activeCaseId || !posRevId) return;
    const res = await apiFetch(
      `/api/cases/${encodeURIComponent(activeCaseId)}/positions/${encodeURIComponent(posRevId)}/confirm`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plane_membership_confirmed: isChecked("planeMembershipCheck", false) }),
      }
    );
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Confirmed position ${res.revision.position_revision_id}.`, false);
  });

  onAsync("markOffPlaneBtn", "click", async () => {
    if (!activeCaseId || !activePhoto || !activeCalRevId) return;
    const evidenceId = document.getElementById("evidenceSelect").value;
    const reason = document.getElementById("offPlaneReasonInput").value;
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/positions/off-plane`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        evidence_id: evidenceId,
        photo_id: activePhoto.photo_id,
        calibration_revision_id: activeCalRevId,
        reason,
      }),
    });
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Marked ${evidenceId} off-plane (${res.revision.position_revision_id}).`, true);
  });

  onAsync("selectExportBtn", "click", async () => {
    if (!activeCaseId) return;
    const evidenceId = document.getElementById("evidenceSelect").value;
    const posRevId = document.getElementById("posSelect").value;
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/export-selections`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ evidence_id: evidenceId, position_revision_id: posRevId }),
    });
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Selected ${res.selection.position_revision_id} for analytical export.`, false);
  });

  onAsync("measureBtn", "click", async () => {
    if (serverMode !== "workspace_s7") {
      await runPrototypeMeasure();
      return;
    }
    const posA = document.getElementById("posASelect").value;
    const posB = document.getElementById("posBSelect").value;
    if (!activeCaseId || !posA || !posB) {
      showError("Select two confirmed current positions (Pos A and Pos B) to measure.");
      return;
    }
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/measurements`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        position_revision_id_a: posA,
        position_revision_id_b: posB,
        include_uncertainty: true,
        uncertainty_config: { n_samples: 200, seed: 42 },
      }),
    });
    const m = res.measurement;
    const u = res.uncertainty;
    const intervalTxt = u && u.lower_p2_5 != null ? `95% MC [${u.lower_p2_5.toFixed(3)}, ${u.upper_p97_5.toFixed(3)}] m (${u.reliability_state})` : "MC unavailable";
    measureEl.textContent = `${m.distance_m.toFixed(3)} m (${m.axis_direction_label}) | ${intervalTxt}`;
    await refreshCaseSpatialData(activeCaseId);
    setStatus(`Saved measurement ${res.persisted_record.measurement_id}.`, false);
  });

  document.getElementById("resetCornersBtn").addEventListener("click", () => {
    const w = origVp.contentWidth || 640;
    const h = origVp.contentHeight || 480;
    corners = defaultCornersForSize(w, h);
    rectImage = null;
    currentCalibration = null;
    setStatus("Reset calibration corners.", false);
    renderAll();
  });

  document.getElementById("loadDemoBtn").addEventListener("click", () => loadPrototypeDemoScene().catch(() => {}));
  document.getElementById("calibrateBtn").addEventListener("click", () => {
    const fn = serverMode === "workspace_s7" ? runWorkspaceCalibrateDraft : runPrototypeCalibrate;
    fn().catch(() => {});
  });
  ["toggleBBoxes", "toggleMasks", "toggleLabels", "toggleUnreviewed", "toggleConfirmedPos", "toggleMeasurements", "toggleLoupe"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", renderAll);
  });
  document.getElementById("resetZoomBtn").addEventListener("click", () => {
    origVp.resetView();
    rectVp.resetView();
    renderAll();
  });

  if (origCanvas) {
    origCanvas.addEventListener("wheel", (evt) => {
      evt.preventDefault();
      const factor = evt.deltaY < 0 ? 1.15 : 1 / 1.15;
      origVp.zoom = Math.max(0.25, Math.min(8.0, origVp.zoom * factor));
      drawOrig();
    }, { passive: false });

    origCanvas.addEventListener("mousemove", (evt) => {
      const rect = origCanvas.getBoundingClientRect();
      hoverCanonical = origVp.clientToCanonical(evt.clientX, evt.clientY, rect);
      if (draggingTarget && draggingTarget.kind === "corner") {
        corners[draggingTarget.index].u = hoverCanonical.u;
        corners[draggingTarget.index].v = hoverCanonical.v;
        scheduleDraftCalibration();
      } else if (draggingTarget && draggingTarget.kind === "marker") {
        markers[draggingTarget.index].u = hoverCanonical.u;
        markers[draggingTarget.index].v = hoverCanonical.v;
      } else if (draggingTarget && draggingTarget.kind === "pan") {
        origVp.panX = draggingTarget.origPanX + (evt.clientX - draggingTarget.startX);
        origVp.panY = draggingTarget.origPanY + (evt.clientY - draggingTarget.startY);
      }
      drawOrig();
    });
    origCanvas.addEventListener("mousedown", (evt) => {
      const rect = origCanvas.getBoundingClientRect();
      const pt = origVp.clientToCanonical(evt.clientX, evt.clientY, rect);
      const hitCorner = corners.findIndex((c) => Math.hypot(c.u - pt.u, c.v - pt.v) <= 12);
      if (hitCorner >= 0) {
        draggingTarget = { kind: "corner", index: hitCorner };
        return;
      }
      const hitMarker = markers.findIndex((m) => Math.hypot(m.u - pt.u, m.v - pt.v) <= 12);
      if (hitMarker >= 0) {
        draggingTarget = { kind: "marker", index: hitMarker };
        return;
      }
      if (!evt.shiftKey && serverMode === "workspace_s7" && document.getElementById("posMethodSelect").value === "manual") {
        activeSuggestedPoint = { u: pt.u, v: pt.v, det_ref: null, method: "manual" };
        drawOrig();
        return;
      }
      draggingTarget = {
        kind: "pan",
        startX: evt.clientX,
        startY: evt.clientY,
        origPanX: origVp.panX,
        origPanY: origVp.panY,
      };
    });
    window.addEventListener("mouseup", () => {
      draggingTarget = null;
    });
  }

  let activeReportId = null;

  function setReportPreview(rev) {
    const rptFrame = document.getElementById("reportPreviewFrame");
    const openLnk = document.getElementById("openReportPreviewLink");
    const dlLnk = document.getElementById("downloadReportLink");
    if (!rev) {
      if (rptFrame) rptFrame.removeAttribute("src");
      if (openLnk) openLnk.classList.add("hidden");
      if (dlLnk) dlLnk.classList.add("hidden");
      return;
    }
    if (rptFrame) rptFrame.src = rev.preview_url;
    if (openLnk) {
      openLnk.href = rev.preview_url;
      openLnk.classList.remove("hidden");
    }
    if (dlLnk) {
      dlLnk.href = rev.download_url;
      dlLnk.classList.remove("hidden");
    }
  }

  async function refreshCaseReports(caseId) {
    const rptListEl = document.getElementById("reportList");
    const regenBtn = document.getElementById("regenerateReportBtn");
    if (!rptListEl) return;
    const data = await apiFetch(`/api/cases/${encodeURIComponent(caseId)}/reports`);
    const reports = data.reports || [];
    activeReportId = reports.length > 0 ? reports[reports.length - 1].report_id : null;
    if (regenBtn) regenBtn.disabled = !activeReportId;

    if (!reports.length) {
      rptListEl.textContent = "No reports generated for this case yet.";
      setReportPreview(null);
      return;
    }
    rptListEl.innerHTML = "";
    let latestRev = null;
    for (const rpt of reports) {
      for (const rev of rpt.revisions || []) {
        latestRev = rev;
        const row = document.createElement("div");
        const stateLbl = rev.is_current_state ? "Current" : "Historical";
        row.innerHTML =
          `<strong>${rev.report_revision_id}</strong> [${stateLbl}] — ${rev.page_count} page(s), ` +
          `${rev.pdf_size_bytes} bytes, sha256=${rev.pdf_sha256.slice(0, 12)}... ` +
          `<a href="${rev.preview_url}" target="_blank" rel="noopener">Preview</a> | ` +
          `<a href="${rev.download_url}">Download</a>`;
        rptListEl.appendChild(row);
      }
    }
    if (latestRev) setReportPreview(latestRev);
  }

  function readReportConfigFromUI() {
    return {
      include_notes_section: isChecked("rptNotesChk", true),
      include_confirmed_context_section: isChecked("rptContextChk", true),
      include_evidence_section: isChecked("rptEvidenceChk", true),
      include_visual_figures: isChecked("rptVisualsChk", true),
      include_timeline_section: isChecked("rptTimelineChk", true),
      include_spatial_section: isChecked("rptSpatialChk", true),
      include_analytical_section: isChecked("rptAnalyticalChk", true),
      include_historical_analyses: isChecked("rptHistChk", false),
      include_unreviewed_detections_appendix: isChecked("rptUnrevChk", false),
      include_disclosures_section: true,
    };
  }

  onAsync("generateReportBtn", "click", async () => {
    if (!activeCaseId) return;
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/reports/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: readReportConfigFromUI() }),
    });
    await refreshCaseReports(activeCaseId);
    setReportPreview(res.revision);
    setStatus(`Generated persisted report ${res.revision.report_revision_id} (${res.revision.page_count} pages).`, false);
  });

  onAsync("regenerateReportBtn", "click", async () => {
    if (!activeCaseId || !activeReportId) return;
    const res = await apiFetch(`/api/cases/${encodeURIComponent(activeCaseId)}/reports/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ report_id: activeReportId, config: readReportConfigFromUI() }),
    });
    await refreshCaseReports(activeCaseId);
    setReportPreview(res.revision);
    setStatus(`Regenerated report ${res.revision.report_revision_id} (${res.revision.page_count} pages).`, false);
  });

  window.__spatialDebug = () => ({
    origVp: {
      zoom: origVp.zoom,
      panX: origVp.panX,
      panY: origVp.panY,
      contentWidth: origVp.contentWidth,
      contentHeight: origVp.contentHeight,
    },
    corners: corners.map((c) => ({ u: c.u, v: c.v, label: c.label })),
    markers: markers.map((m) => ({ u: m.u, v: m.v, label: m.label })),
  });

  window.addEventListener("resize", renderAll);

  // Boot
  apiFetch("/api/health")
    .then((h) => {
      serverMode = h.mode === "workspace_s7" ? "workspace_s7" : "prototype_s2";
      if (serverMode === "workspace_s7") {
        return initWorkspaceMode();
      }
      document.getElementById("modeBadge").textContent = "DRAFT PROTOTYPE (UNSAVED — ZERO DB WRITES)";
      return loadPrototypeDemoScene();
    })
    .catch(() => {});
})();
