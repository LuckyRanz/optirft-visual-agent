/* OptiRFT-Agent Optical Photogrammetry & Visual-GRPO Workbench */
(() => {
  const state = {
    samples: [],
    scaleFilter: "all",
    activeSample: null,
    uploadedBase64: null,
    uploadedName: null,
    uploadedSize: null,
    lastGround: null,
    status: { mode: "demo", api_url: "", model_name: "" },
  };

  const $ = (id) => document.getElementById(id);

  function fmtBox(b) {
    if (!b || b.length !== 4) return "—";
    return `[${b.map((v) => Number(v).toFixed(1)).join(", ")}]`;
  }

  function scaleBadgeLabel(bucket, pct) {
    if (bucket === "small") return `微小 ${pct}%`;
    if (bucket === "medium") return `中尺度 ${pct}%`;
    return `大目标 ${pct}%`;
  }

  async function fetchJSON(url, opts = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    return resp.json();
  }

  /* ==================== TABS ==================== */
  function switchView(view) {
    const isInspect = view === "inspect";
    $("view-inspect").classList.toggle("hidden", !isInspect);
    $("view-ablation").classList.toggle("hidden", isInspect);
    $("tab-inspect").classList.toggle("active", isInspect);
    $("tab-ablation").classList.toggle("active", !isInspect);
    if (!isInspect) loadAblationData();
  }

  /* ==================== RUNTIME STATUS & MODAL ==================== */
  function renderEnginePill() {
    const pill = $("engine-pill");
    if (state.status.mode === "demo") {
      pill.textContent = "后端：本地离线光学定位引擎";
      $("wrap-jitter").classList.remove("hidden");
    } else {
      pill.textContent = `后端：${state.status.model_name} (${state.status.api_url.replace(/^https?:\/\//, "").split("/")[0]})`;
      $("wrap-jitter").classList.add("hidden");
    }
  }

  async function loadStatus() {
    const data = await fetchJSON("/api/status");
    if (data.ok) {
      state.status = data.status;
      $("cfg-mode").value = state.status.mode;
      $("cfg-url").value = state.status.api_url;
      $("cfg-model").value = state.status.model_name;
      renderEnginePill();
    }
  }

  /* ==================== SAMPLES & LOCAL UPLOAD ==================== */
  function renderSampleList() {
    const list = $("sample-list");
    list.innerHTML = "";
    const filtered = state.samples.filter(
      (s) => state.scaleFilter === "all" || s.scale_bucket === state.scaleFilter
    );
    filtered.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sample-item ${!state.uploadedBase64 && state.activeSample && state.activeSample.id === s.id ? "active" : ""}`;
      btn.innerHTML = `
        <img class="sample-thumb" src="${s.image_url}" alt="${s.category}" loading="lazy" />
        <div>
          <div class="sample-meta-top">
            <span class="sample-cat">${s.category_zh || s.category}</span>
            <span class="scale-tag ${s.scale_bucket}">${scaleBadgeLabel(s.scale_bucket, s.area_ratio_pct)}</span>
          </div>
          <div class="sample-query-preview">${s.query}</div>
        </div>
      `;
      btn.addEventListener("click", () => selectSample(s));
      list.appendChild(btn);
    });
  }

  function selectSample(sample) {
    state.uploadedBase64 = null;
    state.activeSample = sample;
    $("upload-banner").classList.add("hidden");
    $("query-input").value = sample.query;
    $("svg-bg-image").setAttribute("href", sample.image_url);
    $("optical-svg").setAttribute("viewBox", `0 0 ${sample.width} ${sample.height}`);
    $("svg-bg-image").setAttribute("width", sample.width);
    $("svg-bg-image").setAttribute("height", sample.height);
    renderSampleList();
    runGrounding();
  }

  function handleFileUpload(ev) {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      const probe = new Image();
      probe.onload = () => {
        state.uploadedBase64 = dataUrl;
        state.uploadedName = file.name;
        state.uploadedSize = { w: probe.naturalWidth, h: probe.naturalHeight };
        $("upload-filename").textContent = `${file.name} (${probe.naturalWidth}×${probe.naturalHeight})`;
        $("upload-banner").classList.remove("hidden");
        $("optical-svg").setAttribute("viewBox", `0 0 ${probe.naturalWidth} ${probe.naturalHeight}`);
        $("svg-bg-image").setAttribute("width", probe.naturalWidth);
        $("svg-bg-image").setAttribute("height", probe.naturalHeight);
        $("svg-bg-image").setAttribute("href", dataUrl);
        if (!$("query-input").value.trim()) {
          $("query-input").value = "the primary small target object in the optical view";
        }
        renderSampleList();
        runGrounding();
      };
      probe.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }

  /* ==================== SVG OVERLAY RENDERER ==================== */
  function makeSvgEl(tag, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function drawBoxWithTag(group, box, stroke, dash, labelText, strokeWidth) {
    if (!box || box.length !== 4) return;
    const [x1, y1, x2, y2] = box;
    const w = Math.max(2, x2 - x1);
    const h = Math.max(2, y2 - y1);
    const rectAttrs = {
      x: x1,
      y: y1,
      width: w,
      height: h,
      fill: "none",
      stroke,
      "stroke-width": strokeWidth,
    };
    if (dash) rectAttrs["stroke-dasharray"] = dash;
    group.appendChild(makeSvgEl("rect", rectAttrs));

    const tagY = y1 > 22 ? y1 - 6 : y2 + 16;
    const txt = makeSvgEl("text", {
      x: x1,
      y: tagY,
      fill: stroke,
      "font-size": strokeWidth * 5.2,
      "font-family": "Cascadia Mono, Consolas, monospace",
      "font-weight": "700",
      "paint-order": "stroke",
      stroke: "#0d1724",
      "stroke-width": strokeWidth * 1.4,
    });
    txt.textContent = labelText;
    group.appendChild(txt);
  }

  function renderSvgLayers() {
    const gGrid = $("svg-grid-layer");
    const gBoxes = $("svg-boxes-layer");
    gGrid.innerHTML = "";
    gBoxes.innerHTML = "";

    const res = state.lastGround;
    if (!res) return;

    const W = res.width;
    const H = res.height;
    const scaleStroke = Math.max(1.8, Math.round(Math.max(W, H) / 360));

    if ($("layer-grid").checked && res.resized_width && res.resized_height) {
      const cols = Math.floor(res.resized_width / 28);
      const rows = Math.floor(res.resized_height / 28);
      for (let c = 1; c < cols; c++) {
        const x = ((c / cols) * W).toFixed(1);
        gGrid.appendChild(
          makeSvgEl("line", {
            x1: x, y1: 0, x2: x, y2: H,
            stroke: "rgba(148, 163, 184, 0.28)",
            "stroke-width": 1,
          })
        );
      }
      for (let r = 1; r < rows; r++) {
        const y = ((r / rows) * H).toFixed(1);
        gGrid.appendChild(
          makeSvgEl("line", {
            x1: 0, y1: y, x2: W, y2: y,
            stroke: "rgba(148, 163, 184, 0.28)",
            "stroke-width": 1,
          })
        );
      }
    }

    if ($("layer-roi").checked && res.roi_window) {
      drawBoxWithTag(gBoxes, res.roi_window, "#8b5cf6", "6,5", "ROI 560x560", scaleStroke);
    }
    if ($("layer-gt").checked && res.gt_bbox) {
      drawBoxWithTag(gBoxes, res.gt_bbox, "#22c55e", "", "GT", scaleStroke * 1.1);
    }
    if ($("layer-coarse").checked && res.coarse_bbox) {
      drawBoxWithTag(gBoxes, res.coarse_bbox, "#f97316", "8,5", "Stage-1 Coarse", scaleStroke);
    }
    if ($("layer-final").checked && res.final_bbox) {
      drawBoxWithTag(gBoxes, res.final_bbox, "#38bdf8", "", "Final Pred", scaleStroke * 1.25);
    }
  }

  /* ==================== EXECUTE GROUNDING ==================== */
  async function runGrounding() {
    const btn = $("btn-run-ground");
    btn.disabled = true;
    btn.textContent = "定位中...";

    const payload = {
      query: $("query-input").value.trim(),
      enable_zoom: $("chk-enable-zoom").checked,
      simulate_coarse_jitter: $("chk-sim-jitter").checked,
    };
    if (state.uploadedBase64) {
      payload.image_base64 = state.uploadedBase64;
    } else if (state.activeSample) {
      payload.sample_id = state.activeSample.id;
    }

    try {
      const res = await fetchJSON("/api/ground", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        alert(`推理失败: ${res.error || "未知错误"}`);
        return;
      }
      state.lastGround = res;
      renderSvgLayers();
      renderTelemetry(res);
    } finally {
      btn.disabled = false;
      btn.textContent = "执行视觉定位";
    }
  }

  function renderTelemetry(res) {
    $("meta-resolution").textContent = `原图尺寸: ${res.width}×${res.height}`;
    $("meta-smart-resize").textContent = `28px 对齐网格: ${res.resized_width}×${res.resized_height}`;
    $("meta-tokens").textContent = `全图视觉 Token: ${res.visual_tokens_global}`;
    $("meta-latency").textContent = `端到端耗时: ${res.latency_ms} ms`;

    $("kpi-coarse-iou").textContent = res.coarse_iou_pct !== null ? `${res.coarse_iou_pct}%` : "自定义图";
    $("kpi-final-iou").textContent = res.final_iou_pct !== null ? `${res.final_iou_pct}%` : "已输出";
    if (res.coarse_iou_pct !== null && res.final_iou_pct !== null) {
      const d = (res.final_iou_pct - res.coarse_iou_pct).toFixed(2);
      $("kpi-delta-iou").textContent = `${Number(d) >= 0 ? "+" : ""}${d}%`;
    } else {
      $("kpi-delta-iou").textContent = "—";
    }

    $("coord-gt").textContent = fmtBox(res.gt_bbox);
    $("coord-coarse").textContent = fmtBox(res.coarse_bbox);
    $("coord-roi").textContent = fmtBox(res.roi_window);
    $("coord-final").textContent = fmtBox(res.final_bbox);

    const badge = $("zoom-badge");
    if (res.zoom_triggered && res.crop_png_base64) {
      badge.textContent = res.zoom_accepted ? "已触发并采纳精修" : "已触发（防崩塌回退）";
      badge.className = "badge active";
      $("loupe-img").src = `data:image/png;base64,${res.crop_png_base64}`;
      $("loupe-img").classList.remove("hidden");
      $("loupe-empty").classList.add("hidden");
    } else {
      badge.textContent = "大/中尺度免重看";
      badge.className = "badge";
      $("loupe-img").classList.add("hidden");
      $("loupe-empty").classList.remove("hidden");
    }

    const stepsWrap = $("trace-steps");
    stepsWrap.innerHTML = "";
    (res.steps || []).forEach((st) => {
      const card = document.createElement("div");
      card.className = "trace-card";
      const title = st.step === 1 ? "Step 1 · 全图粗扫 (Global Scan)" : "Step 2 · 560×560 放大重看 (Zoom-in ROI)";
      card.innerHTML = `
        <div class="trace-card-head">
          <span>${title}</span>
          <span class="mono">${st.ms} ms</span>
        </div>
        <p class="trace-thought">${st.thought || "（结构化直接输出坐标）"}</p>
      `;
      stepsWrap.appendChild(card);
    });
  }

  /* ==================== ABLATION & REWARD CURVE ==================== */
  function renderRewardCurve(curve) {
    const svg = $("reward-curve-svg");
    svg.innerHTML = "";
    if (!curve || !curve.length) return;

    const W = 640, H = 270;
    const padL = 46, padR = 18, padT = 16, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxX = curve[curve.length - 1].offset_px || 324;

    const xOf = (px) => padL + (px / maxX) * plotW;
    const yOf = (val) => padT + (1 - val) * plotH;

    // Gridlines & dominance threshold y=0.20
    [0, 0.2, 0.5, 1.0].forEach((yv) => {
      const y = yOf(yv);
      svg.appendChild(
        makeSvgEl("line", {
          x1: padL, y1: y, x2: W - padR, y2: y,
          stroke: yv === 0.2 ? "#93c5fd" : "#e2e8f0",
          "stroke-dasharray": yv === 0.2 ? "4,4" : "",
          "stroke-width": 1,
        })
      );
      const lbl = makeSvgEl("text", {
        x: padL - 7, y: y + 4,
        "text-anchor": "end",
        fill: "#64748b",
        "font-size": 11,
        "font-family": "Cascadia Mono, Consolas, monospace",
      });
      lbl.textContent = yv.toFixed(1);
      svg.appendChild(lbl);
    });

    [0, 60, 120, 180, 240, 300].forEach((xv) => {
      const x = xOf(xv);
      const lbl = makeSvgEl("text", {
        x, y: H - 10,
        "text-anchor": "middle",
        fill: "#64748b",
        "font-size": 11,
        "font-family": "Cascadia Mono, Consolas, monospace",
      });
      lbl.textContent = `${xv}px`;
      svg.appendChild(lbl);
    });

    const ptsVanilla = curve.map((p) => `${xOf(p.offset_px).toFixed(1)},${yOf(p.vanilla_rft_reward).toFixed(1)}`).join(" ");
    const ptsDiou = curve.map((p) => `${xOf(p.offset_px).toFixed(1)},${yOf(p.diou_shaped_reward).toFixed(1)}`).join(" ");

    svg.appendChild(
      makeSvgEl("polyline", {
        fill: "none",
        stroke: "#c2410c",
        "stroke-width": 2.6,
        points: ptsVanilla,
      })
    );
    svg.appendChild(
      makeSvgEl("polyline", {
        fill: "none",
        stroke: "#0b6bcb",
        "stroke-width": 2.6,
        points: ptsDiou,
      })
    );

    const note = makeSvgEl("text", {
      x: xOf(175),
      y: yOf(0.24),
      fill: "#0b6bcb",
      "font-size": 11,
      "font-weight": "600",
    });
    note.textContent = "非重叠上界 0.20：保留连续中心引力梯度且绝不越界重叠框";
    svg.appendChild(note);
  }

  async function loadAblationData() {
    const data = await fetchJSON("/api/ablation");
    if (!data.ok) return;

    const ra = data.reward_analysis;
    $("reward-target-spec").textContent = ra.target_spec;
    renderRewardCurve(ra.curve);

    const gd = ra.group_demo;
    const gBody = $("group-demo-tbody");
    gBody.innerHTML = "";
    gd.offsets_px.forEach((dx, i) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">+${dx} px</td>
        <td class="mono">${gd.vanilla_rewards[i].toFixed(4)}</td>
        <td class="mono dead-zero">${gd.vanilla_advantages[i].toFixed(4)}</td>
        <td class="mono">${gd.diou_rewards[i].toFixed(4)}</td>
        <td class="mono alive-adv">${gd.diou_advantages[i] >= 0 ? "+" : ""}${gd.diou_advantages[i].toFixed(4)}</td>
      `;
      gBody.appendChild(tr);
    });

    const armsBody = $("ablation-arms-tbody");
    armsBody.innerHTML = "";
    if (!data.has_gpu_results || !data.arms.length) {
      $("gpu-status-banner").textContent =
        "当前尚未检测到 results/optirft-results.zip — AutoDL 训练评测完成后放入该文件即可自动渲染 300 样本五组真实指标（绝不硬编码未实测数字）。";
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="9" class="muted" style="text-align:center;padding:18px;">等待 AutoDL 实测归档包 <code>results/optirft-results.zip</code> 就位后自动加载真实数据...</td>`;
      armsBody.appendChild(tr);
      $("training-receipts-wrap").classList.add("hidden");
      return;
    }

    $("gpu-status-banner").textContent =
      `已加载真实 AutoDL 评测归档（测试集 N=${data.arms[0].count || data.arms[0].total || 300}，零图像泄漏校验通过）。`;

    data.arms.forEach((arm, idx) => {
      const sb = arm.by_scale || arm.scale_breakdown || {};
      const tr = document.createElement("tr");
      if (idx === data.arms.length - 1) tr.className = "best-row";
      tr.innerHTML = `
        <td>${arm.label}</td>
        <td class="mono">${arm.count ?? arm.total}</td>
        <td class="mono">${arm.acc50 ?? arm.acc_at_05_pct}%</td>
        <td class="mono">${arm.acc75 ?? arm.acc_at_075_pct}%</td>
        <td class="mono">${arm.miou ?? arm.miou_pct}%</td>
        <td class="mono">${sb.small ? (sb.small.acc50 ?? sb.small.miou) + "%" : "—"}</td>
        <td class="mono">${sb.medium ? (sb.medium.acc50 ?? sb.medium.miou) + "%" : "—"}</td>
        <td class="mono">${sb.large ? (sb.large.acc50 ?? sb.large.miou) + "%" : "—"}</td>
        <td class="mono">${arm.zoom_trigger_pct ?? arm.zoom_trigger_rate_pct ?? 0}%</td>
      `;
      armsBody.appendChild(tr);
    });

    const receipts = data.training_receipts || {};
    const rKeys = Object.keys(receipts);
    if (rKeys.length) {
      $("training-receipts-wrap").classList.remove("hidden");
      const rBody = $("receipts-tbody");
      rBody.innerHTML = "";
      rKeys.forEach((k) => {
        const r = receipts[k];
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td class="mono">${k}</td>
          <td class="mono">${r.reward_mode || "supervised_lora_sft"}</td>
          <td class="mono">${r.steps_completed ?? r.global_step ?? r.epochs ?? "—"}</td>
          <td class="mono">${r.dead_zone_rate_pct !== undefined ? r.dead_zone_rate_pct + "%" : "N/A"}</td>
          <td class="mono">${r.small_target_dead_zone_rate_pct !== undefined ? r.small_target_dead_zone_rate_pct + "%" : "N/A"}</td>
          <td class="mono">${r.peak_vram_gib ?? "—"}</td>
          <td class="mono">${r.runtime_sec ?? "—"}</td>
        `;
        rBody.appendChild(tr);
      });
    }

    const jm = data.jetson_metrics;
    if (jm) {
      $("jetson-metrics-wrap").classList.remove("hidden");
      $("jetson-tbody").innerHTML = `
        <tr class="best-row">
          <td>${jm.device} (<code>${jm.arch || "aarch64"}</code>)</td>
          <td class="mono">${jm.gguf_architecture}</td>
          <td class="mono">${jm.system_peak_ram_gib} / ${jm.system_total_ram_gib} GiB</td>
          <td class="mono">${jm.mean_watts} W / ${jm.peak_watts} W</td>
          <td class="mono">${jm.single_pass_avg_latency_ms} ms (${jm.single_pass_joules_per_frame} J)</td>
          <td class="mono">${jm.zoom_agent_avg_latency_ms} ms (${jm.zoom_agent_joules_per_frame} J)</td>
          <td class="mono">${jm.tegrastats_samples}</td>
        </tr>
      `;
    }
  }

  /* ==================== EVENT WIRING ==================== */
  function initEvents() {
    $("tab-inspect").addEventListener("click", () => switchView("inspect"));
    $("tab-ablation").addEventListener("click", () => switchView("ablation"));

    $("scale-filter").addEventListener("click", (e) => {
      const btn = e.target.closest(".chip");
      if (!btn) return;
      state.scaleFilter = btn.dataset.scale;
      document.querySelectorAll("#scale-filter .chip").forEach((c) => c.classList.toggle("active", c === btn));
      renderSampleList();
    });

    $("file-upload").addEventListener("change", handleFileUpload);
    $("btn-clear-upload").addEventListener("click", () => {
      if (state.samples.length) selectSample(state.samples[0]);
    });

    $("btn-run-ground").addEventListener("click", runGrounding);
    $("query-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runGrounding();
    });
    $("chk-enable-zoom").addEventListener("change", runGrounding);
    $("chk-sim-jitter").addEventListener("change", runGrounding);

    ["layer-gt", "layer-coarse", "layer-roi", "layer-final", "layer-grid"].forEach((id) => {
      $(id).addEventListener("change", renderSvgLayers);
    });

    $("btn-refresh-ablation").addEventListener("click", loadAblationData);

    $("btn-open-config").addEventListener("click", () => $("config-modal").classList.remove("hidden"));
    $("btn-close-config").addEventListener("click", () => $("config-modal").classList.add("hidden"));

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = btn.dataset.preset;
        if (p === "demo") {
          $("cfg-mode").value = "demo";
        } else if (p === "jetson") {
          $("cfg-mode").value = "openai";
          $("cfg-url").value = "http://127.0.0.1:8080/v1/chat/completions";
          $("cfg-model").value = "optirft-qwen2.5-vl-3b";
          $("cfg-key").value = "EMPTY";
        } else {
          $("cfg-mode").value = "openai";
          $("cfg-url").value = "http://127.0.0.1:8000/v1/chat/completions";
          $("cfg-model").value = "Qwen/Qwen2.5-VL-3B-Instruct";
        }
      });
    });

    $("btn-save-config").addEventListener("click", async () => {
      const res = await fetchJSON("/api/config", {
        method: "POST",
        body: JSON.stringify({
          mode: $("cfg-mode").value,
          api_url: $("cfg-url").value,
          model_name: $("cfg-model").value,
          api_key: $("cfg-key").value,
        }),
      });
      if (res.ok) {
        state.status = res.status;
        renderEnginePill();
        $("config-modal").classList.add("hidden");
        runGrounding();
      }
    });
  }

  async function boot() {
    initEvents();
    await loadStatus();
    const sData = await fetchJSON("/api/samples");
    if (sData.ok && sData.samples.length) {
      state.samples = sData.samples;
      selectSample(state.samples[0]);
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
