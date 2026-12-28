/* ==========================================================================
   USTH OFFLINE FACE ATTENDANCE — FRONTEND CONTROLLER (ZERO EXTERNAL LIBS)
   ========================================================================== */

(function () {
  "use strict";

  const POSE_LABELS = [
    "1. Nhìn thẳng",
    "2. Quay trái",
    "3. Quay phải",
    "4. Ngửa lên",
    "5. Cúi xuống",
  ];

  const VALID_SECTIONS = new Set(["live", "enroll", "roster", "history"]);

  let activeSection = "live";
  let dashboardData = null;
  let allStudents = [];
  let todayAttendance = [];
  let selectedIds = new Set();
  let selectedBulkFiles = [];
  let historyDate = "";
  let enrollPollTimer = null;
  let settingsInitialized = false;
  let toastTimer = null;

  function $(id) {
    return document.getElementById(id);
  }

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function stripVi(str) {
    return String(str || "")
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/đ/g, "d")
      .replace(/Đ/g, "D")
      .toLowerCase();
  }

  function highlightSid(sid, query) {
    const clean = String(sid || "");
    const q = String(query || "").trim().toUpperCase();
    if (!q) return esc(clean);
    const idx = clean.toUpperCase().indexOf(q);
    if (idx < 0) return esc(clean);
    return (
      esc(clean.slice(0, idx)) +
      '<mark class="hl">' +
      esc(clean.slice(idx, idx + q.length)) +
      "</mark>" +
      esc(clean.slice(idx + q.length))
    );
  }

  function showToast(msg, isError = false) {
    const box = $("toast-banner");
    if (!box) return;
    box.textContent = msg;
    box.className = isError ? "toast-banner error" : "toast-banner";
    box.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => box.classList.add("hidden"), 3500);
  }

  async function apiJson(url, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const resp = await fetch(url, { ...options, headers });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_) {
      data = { detail: text || `HTTP ${resp.status}` };
    }
    if (!resp.ok) {
      throw new Error(data.detail || data.message || `Lỗi yêu cầu (HTTP ${resp.status})`);
    }
    return data;
  }

  function updateClock() {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const str = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())} • ${pad(
      now.getDate()
    )}/${pad(now.getMonth() + 1)}/${now.getFullYear()}`;
    const el = $("top-clock-label");
    if (el) el.textContent = str;
  }
  setInterval(updateClock, 1000);
  updateClock();

  // ---------------- Section Navigation ----------------
  function attachStreamToActiveView() {
    const liveImg = $("live-stream-img");
    const enrImg = $("enroll-stream-img");
    if (activeSection === "enroll") {
      if (liveImg && liveImg.getAttribute("src")) liveImg.removeAttribute("src");
      if (enrImg && !(enrImg.getAttribute("src") || "").startsWith("/enroll_feed")) {
        enrImg.setAttribute("src", `/enroll_feed?t=${Date.now()}`);
      }
    } else if (activeSection === "live") {
      if (enrImg && enrImg.getAttribute("src")) enrImg.removeAttribute("src");
      if (liveImg && !(liveImg.getAttribute("src") || "").startsWith("/video_feed")) {
        liveImg.setAttribute("src", `/video_feed?t=${Date.now()}`);
      }
    } else {
      if (liveImg && liveImg.getAttribute("src")) liveImg.removeAttribute("src");
      if (enrImg && enrImg.getAttribute("src")) enrImg.removeAttribute("src");
    }
  }

  function switchSection(name) {
    if (!VALID_SECTIONS.has(name)) return;
    activeSection = name;
    ["live", "enroll", "roster", "history"].forEach((sec) => {
      const el = $(`section-${sec}`);
      if (el) el.classList.toggle("hidden", sec !== name);
    });
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === name);
    });

    attachStreamToActiveView();
    if (name === "enroll") {
      setTimeout(() => $("enr-sid")?.focus(), 60);
    } else if (name === "history") {
      loadHistoryForDate($("hist-date-input").value || (dashboardData && dashboardData.today));
    }
  }

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.nav));
  });

  // ---------------- Dashboard Polling & Rendering ----------------
  async function refreshDashboard() {
    try {
      const data = await apiJson("/api/dashboard");
      dashboardData = data;
      allStudents = data.students || [];
      todayAttendance = data.attendance || [];

      renderHeaderAndKpis(data);
      renderCameraControls(data);
      renderLiveTables(allStudents, todayAttendance);
      renderRosterTable();
      syncEnrollLookup();

      if (!settingsInitialized) {
        fillSettingsForm(data);
        settingsInitialized = true;
      }
      if (!historyDate) {
        historyDate = data.today;
        if ($("hist-date-input")) $("hist-date-input").value = historyDate;
      }
      renderHistoryDateChips(data.session_dates || []);
    } catch (_) {}
  }

  function renderHeaderAndKpis(data) {
    const sName = data.session_name || "Lớp Thị giác Máy tính";
    $("header-course-title").textContent = sName;
    $("top-session-label").textContent = sName;
    $("kpi-today-date").textContent = data.today;

    const total = allStudents.length;
    const presentSet = new Set(todayAttendance.map((r) => r.student_id));
    const presentCnt = presentSet.size;
    const absentCnt = Math.max(0, total - presentCnt);
    const rate = total > 0 ? Math.round((presentCnt * 100) / total) : 0;
    const enrolledCnt = allStudents.filter((s) => s.num_samples > 0).length;

    $("kpi-present").textContent = `${presentCnt} / ${total}`;
    $("kpi-present-rate").textContent = `Tỉ lệ có mặt: ${rate}%`;
    $("kpi-absent").textContent = `${absentCnt} SV`;
    $("kpi-enrolled").textContent = `${enrolledCnt} / ${total}`;
    $("kpi-vectors").textContent = `${data.cv_state.enrolled_vectors} vectors đặc trưng 128-D`;

    $("cnt-present-pill").textContent = String(presentCnt);
    $("cnt-absent-pill").textContent = String(absentCnt);
  }

  function renderCameraControls(data) {
    const cv = data.cv_state;
    const cam = data.camera;
    const modeVi = cv.greeting_mode === "HAND_WAVE" ? "Vẫy tay chào" : "Nhìn thẳng nhanh";

    $("btn-cam-toggle").textContent = cam.paused ? "Bật Camera" : "Tạm dừng Camera";
    $("btn-cam-toggle").className = cam.paused ? "btn btn-green btn-sm" : "btn btn-outline btn-sm";

    $("btn-toggle-mode").textContent = `Chế độ: ${modeVi}`;
    $("btn-toggle-clahe").textContent = `YCbCr-CLAHE: ${cv.clahe_enabled ? "BẬT" : "TẮT"}`;
    $("btn-toggle-clahe").classList.toggle("is-on", Boolean(cv.clahe_enabled));

    $("btn-toggle-detector").textContent = `Detector: ${cv.detector_type}`;
    $("btn-toggle-debug").textContent = `Debug CV: ${cv.debug_overlay ? "BẬT" : "TẮT"}`;
    $("btn-toggle-debug").classList.toggle("is-on", Boolean(cv.debug_overlay));
  }

  // ---------------- Tab 1: Live Attendance & Absent Tables ----------------
  function setLiveSubTab(mode) {
    $("tab-att-present").classList.toggle("active", mode === "present");
    $("tab-att-absent").classList.toggle("active", mode === "absent");
    $("wrap-present-table").classList.toggle("hidden", mode !== "present");
    $("wrap-absent-table").classList.toggle("hidden", mode !== "absent");
    $("live-table-hint").innerHTML =
      mode === "present"
        ? "Bấm vào cặp ảnh để phóng to đối chiếu <strong>Ảnh lúc điểm danh</strong> và <strong>Ảnh hồ sơ gốc</strong>."
        : "Danh sách sinh viên chưa điểm danh hôm nay — có thể bấm <strong>Điểm danh tay</strong>.";
  }

  $("tab-att-present").addEventListener("click", () => setLiveSubTab("present"));
  $("tab-att-absent").addEventListener("click", () => setLiveSubTab("absent"));

  function renderLiveTables(students, logs) {
    const cacheBust = dashboardData ? dashboardData.selected_date : "";

    const pTbody = $("live-present-tbody");
    if (!logs.length) {
      pTbody.innerHTML = `<tr><td colspan="4" style="padding:36px 12px;text-align:center;color:#94a3b8">Chưa có sinh viên nào điểm danh trong phiên hôm nay.</td></tr>`;
    } else {
      pTbody.innerHTML = logs
        .map((r, idx) => {
          const timeOnly = String(r.checkin_time || "").slice(-8);
          const snapImg = r.snapshot_url
            ? `<img src="${esc(r.snapshot_url)}" class="thumb-snap" alt="Hôm nay" />`
            : "";
          const avImg = r.avatar_url
            ? `<img src="${esc(r.avatar_url)}?d=${esc(cacheBust)}" class="thumb-ref" alt="Gốc" />`
            : `<span class="thumb-empty">SV</span>`;
          const methodBadge =
            r.greeting_type === "MANUAL"
              ? `<span class="badge-muted" style="padding:2px 7px;font-size:10.5px">Thủ công</span>`
              : `<span class="badge-ok" style="padding:2px 7px;font-size:10.5px">Cosine ${Number(
                  r.cosine_score
                ).toFixed(2)}</span>`;

          return `
            <tr>
              <td>
                <button type="button" class="photo-pair-btn" data-log-idx="${idx}" title="Bấm đối chiếu ảnh phóng to">
                  ${snapImg}${avImg}
                </button>
              </td>
              <td>
                <div style="font-weight:700;color:#20328f">${esc(r.full_name)}</div>
                <div style="font-size:11.5px;color:#e31e24;font-weight:700">${esc(r.student_id)}</div>
              </td>
              <td style="text-align:right">
                <div style="font-weight:700;color:#111827">${esc(timeOnly)}</div>
                <div style="margin-top:2px">${methodBadge}</div>
              </td>
              <td style="text-align:center">
                <button type="button" class="btn btn-danger-outline btn-sm btn-del-log" data-log-id="${r.id}" title="Xóa lượt này">&times;</button>
              </td>
            </tr>`;
        })
        .join("");

      pTbody.querySelectorAll(".photo-pair-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const r = logs[Number(btn.dataset.logIdx)];
          const st = students.find((s) => s.student_id === r.student_id);
          openPhotoModal({
            title: `${r.full_name} (${r.student_id})`,
            meta: `Thời gian: ${r.checkin_time}`,
            refUrl: r.avatar_url,
            snapUrl: r.snapshot_url || r.avatar_url,
            sampleUrls: st ? st.sample_urls : [],
          });
        });
      });

      pTbody.querySelectorAll(".btn-del-log").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await apiJson(`/api/attendance/log/${btn.dataset.logId}`, { method: "DELETE" });
            showToast("Đã xóa lượt điểm danh.");
            refreshDashboard();
          } catch (err) {
            showToast(err.message, true);
          }
        });
      });
    }

    const presentIds = new Set(logs.map((r) => r.student_id));
    const absentList = students.filter((s) => !presentIds.has(s.student_id));
    const aTbody = $("live-absent-tbody");
    if (!absentList.length) {
      aTbody.innerHTML = `<tr><td colspan="4" style="padding:36px 12px;text-align:center;color:#16a34a;font-weight:600">Tất cả sinh viên trong danh sách đều đã có mặt!</td></tr>`;
    } else {
      aTbody.innerHTML = absentList
        .map((s) => {
          const av = s.avatar_url
            ? `<img src="${esc(s.avatar_url)}" class="thumb-ref" alt="Gốc" />`
            : `<span class="thumb-empty">--</span>`;
          const facePill =
            s.num_samples > 0
              ? `<span class="badge-ok">${s.num_samples} góc</span>`
              : `<span class="badge-muted">Chưa có ảnh</span>`;
          return `
            <tr>
              <td>${av}</td>
              <td>
                <div style="font-weight:700;color:#20328f">${esc(s.full_name)}</div>
                <div style="font-size:11.5px;color:#e31e24;font-weight:700">${esc(s.student_id)}</div>
              </td>
              <td style="text-align:center">${facePill}</td>
              <td style="text-align:right;white-space:nowrap">
                <button type="button" class="btn btn-outline btn-sm btn-manual-chk" data-sid="${esc(
                  s.student_id
                )}">Điểm danh tay</button>
              </td>
            </tr>`;
        })
        .join("");

      aTbody.querySelectorAll(".btn-manual-chk").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            const res = await apiJson("/api/attendance/manual", {
              method: "POST",
              body: JSON.stringify({ student_id: btn.dataset.sid }),
            });
            showToast(res.message);
            refreshDashboard();
          } catch (err) {
            showToast(err.message, true);
          }
        });
      });
    }
  }

  $("btn-cam-toggle").addEventListener("click", async () => {
    try {
      const paused = dashboardData?.camera?.paused;
      const res = await apiJson("/api/camera/control", {
        method: "POST",
        body: JSON.stringify({ running: Boolean(paused) }),
      });
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-cam-fullscreen").addEventListener("click", () => {
    const stage = $("live-video-stage");
    if (stage.requestFullscreen) stage.requestFullscreen();
  });

  [
    ["btn-toggle-mode", "/api/toggle_mode"],
    ["btn-toggle-clahe", "/api/toggle_clahe"],
    ["btn-toggle-detector", "/api/toggle_detector"],
    ["btn-toggle-debug", "/api/toggle_debug"],
    ["btn-calibrate-70", "/api/calibrate_70cm"],
  ].forEach(([btnId, endpoint]) => {
    $(btnId).addEventListener("click", async () => {
      try {
        const res = await apiJson(endpoint, { method: "POST" });
        showToast(res.message);
        refreshDashboard();
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  $("btn-export-today-xlsx").addEventListener("click", () => {
    window.open("/api/export_xlsx", "_blank");
  });

  $("btn-reset-today").addEventListener("click", async () => {
    if (!confirm("Xóa toàn bộ lượt điểm danh hôm nay để kiểm thử lại?")) return;
    try {
      const res = await apiJson("/api/attendance/clear", { method: "DELETE" });
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // ---------------- Tab 2: 5-Second Video Capture + Background Keyframe Extraction ----------------
  const KF_LABELS = ["Keyframe 1", "Keyframe 2", "Keyframe 3", "Keyframe 4", "Keyframe 5"];
  let videoStatusTimer = null;
  let wasRecording5s = false;
  const announcedCompletedJobs = new Set();
  let latestDisplayedJobId = "";

  function syncEnrollLookup() {
    const sid = ($("enr-sid")?.value || "").trim().toUpperCase();
    const nameEl = $("enr-display-name");
    const statusEl = $("enr-display-status");
    const boxEl = $("enr-student-display");
    if (!nameEl || !statusEl || !boxEl) return null;

    if (!sid) {
      nameEl.textContent = "--";
      nameEl.style.color = "#64748b";
      boxEl.style.background = "#f1f5fc";
      boxEl.style.borderColor = "#d5dfef";
      statusEl.classList.add("hidden");
      return null;
    }

    const found = allStudents.find((s) => s.student_id === sid);
    if (found) {
      nameEl.textContent = found.full_name;
      nameEl.style.color = "#20328f";
      boxEl.style.background = "#ecfdf5";
      boxEl.style.borderColor = "#86efac";
      statusEl.classList.remove("hidden");
      if (found.num_samples > 0) {
        statusEl.className = "badge-ok";
        statusEl.textContent = `Đã có ${found.num_samples} keyframes`;
      } else {
        statusEl.className = "badge-class";
        statusEl.textContent = "Chưa thu thập";
      }
      return found;
    } else {
      nameEl.textContent = "Không tìm thấy MSV trong danh sách";
      nameEl.style.color = "#e31e24";
      boxEl.style.background = "#fef2f2";
      boxEl.style.borderColor = "#fecaca";
      statusEl.classList.add("hidden");
      return null;
    }
  }

  $("enr-sid").addEventListener("input", syncEnrollLookup);

  function renderKeyframeSlots(thumbs) {
    for (let i = 0; i < 5; i++) {
      const slot = $(`pslot-${i}`);
      if (!slot) continue;
      const lbl = KF_LABELS[i];
      const hasThumb = thumbs && thumbs[i];
      if (hasThumb) {
        slot.className = "pose-slot done";
        slot.innerHTML = `<img src="${thumbs[i]}" class="pose-slot-img" alt="${lbl}" /><div class="pose-slot-lbl">${lbl}</div>`;
      } else {
        slot.className = "pose-slot";
        slot.innerHTML = `<div class="pose-slot-lbl">${lbl}</div>`;
      }
    }
  }

  function renderBackgroundQueue(queueData) {
    const panel = $("bg-kf-panel");
    const badge = $("bg-kf-badge");
    const list = $("bg-kf-list");
    if (!panel || !badge || !list) return;

    const jobs = (queueData && queueData.jobs) || [];
    const pending = (queueData && queueData.pending_count) || 0;
    if (!jobs.length) {
      panel.classList.add("hidden");
      return;
    }
    panel.classList.remove("hidden");

    if (pending > 0) {
      badge.className = "badge-class";
      badge.textContent = `Đang xử lý ${pending} video`;
    } else {
      badge.className = "badge-ok";
      badge.textContent = "Đã xử lý xong";
    }

    list.innerHTML = jobs
      .slice(0, 5)
      .map((j) => {
        let stPill = `<span class="badge-class" style="font-size:10.5px;padding:2px 7px">Đang lọc KF...</span>`;
        let bg = "#f8fafc";
        let border = "#dbe4f3";
        if (j.status === "completed") {
          stPill = `<span class="badge-ok" style="font-size:10.5px;padding:2px 7px">${j.saved_samples} Keyframes</span>`;
          bg = "#f0fdf4";
          border = "#bbf7d0";
        } else if (j.status === "failed") {
          stPill = `<span class="badge-miss" style="font-size:10.5px;padding:2px 7px">Lỗi</span>`;
          bg = "#fef2f2";
          border = "#fecaca";
        }
        return `
          <div class="kf-job-row" data-job-id="${esc(j.job_id)}" style="padding:7px 10px;border-radius:8px;background:${bg};border:1px solid ${border};display:flex;align-items:center;justify-content:space-between;gap:8px;cursor:pointer" title="Bấm để xem 5 Keyframes đã chọn">
            <div style="min-width:0">
              <div style="font-size:12.5px;font-weight:700;color:#20328f;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(j.full_name)} <span style="color:#e31e24">(${esc(j.student_id)})</span></div>
              <div style="font-size:11px;color:#64748b">${esc(j.status === "completed" ? "Đã tự chọn & lưu Keyframe chuẩn nhất" : j.message)}</div>
            </div>
            <div style="flex-shrink:0">${stPill}</div>
          </div>`;
      })
      .join("");

    list.querySelectorAll(".kf-job-row").forEach((row) => {
      row.addEventListener("click", () => {
        const foundJob = jobs.find((x) => x.job_id === row.dataset.jobId);
        if (foundJob && foundJob.thumbs && foundJob.thumbs.length) {
          latestDisplayedJobId = foundJob.job_id;
          renderKeyframeSlots(foundJob.thumbs);
          $("enroll-live-hint").textContent = `5 Keyframes chuẩn nhất đã chọn của ${foundJob.full_name} (${foundJob.student_id}).`;
        }
      });
    });

    // Tự động cập nhật 5 ô Keyframe & thông báo khi có job chạy ngầm vừa hoàn tất
    jobs.forEach((j) => {
      if (j.status === "completed" && !announcedCompletedJobs.has(j.job_id)) {
        announcedCompletedJobs.add(j.job_id);
        if (j.thumbs && j.thumbs.length && !wasRecording5s) {
          latestDisplayedJobId = j.job_id;
          renderKeyframeSlots(j.thumbs);
        }
        showToast(j.message);
        refreshDashboard();
      } else if (j.status === "failed" && !announcedCompletedJobs.has(j.job_id)) {
        announcedCompletedJobs.add(j.job_id);
        showToast(j.message, true);
      }
    });
  }

  async function pollVideoEnrollStatus() {
    if (activeSection !== "enroll" && !wasRecording5s) return;
    try {
      const st = await apiJson("/api/enroll/video/status");
      const rec = st.recording || {};
      const btnRec = $("btn-record-5s");
      const btnCancel = $("btn-cancel-5s");
      const pill = $("enroll-step-pill");
      const hint = $("enroll-live-hint");

      if (rec.active) {
        wasRecording5s = true;
        btnRec.disabled = true;
        btnRec.textContent = `Đang quay video... còn ${Number(rec.remain_sec).toFixed(1)}s`;
        btnCancel.classList.remove("hidden");
        $("enr-sid").disabled = true;
        pill.className = "badge-miss";
        pill.textContent = `REC • Còn ${Number(rec.remain_sec).toFixed(1)}s`;
        hint.textContent = `Đang thu video 5s cho ${rec.full_name} (${rec.student_id}) — Nhìn camera & xoay nhẹ mặt tự nhiên...`;
      } else {
        if (wasRecording5s) {
          // Vừa kết thúc đúng 5 giây quay -> Mở khóa ô MSV ngay lập tức cho SV tiếp theo, xử lý Keyframe ở phía sau!
          wasRecording5s = false;
          btnRec.disabled = false;
          btnRec.textContent = "Quay video 5 giây (Enter)";
          btnCancel.classList.add("hidden");
          $("enr-sid").disabled = false;
          $("enr-sid").value = "";
          syncEnrollLookup();
          $("enr-sid").focus();
          pill.className = "badge-ok";
          pill.textContent = "Đã đẩy xử lý ngầm";
          hint.textContent = "Đã thu xong video 5s — Hệ thống đang tự lọc Keyframe phía sau, mời nhập MSV tiếp theo!";
        } else {
          btnRec.disabled = false;
          btnRec.textContent = "Quay video 5 giây (Enter)";
          btnCancel.classList.add("hidden");
          $("enr-sid").disabled = false;
          const pending = st.queue?.pending_count || 0;
          if (pending > 0) {
            pill.className = "badge-class";
            pill.textContent = `Đang lọc KF ngầm (${pending})`;
          } else if (!latestDisplayedJobId) {
            pill.className = "badge-muted";
            pill.textContent = "Sẵn sàng quay 5s";
          } else {
            pill.className = "badge-ok";
            pill.textContent = "Sẵn sàng SV tiếp theo";
          }
        }
      }

      renderBackgroundQueue(st.queue);
    } catch (_) {}
  }

  videoStatusTimer = setInterval(pollVideoEnrollStatus, 280);

  async function triggerStart5sVideo() {
    if (wasRecording5s) return;
    const sid = $("enr-sid").value.trim().toUpperCase();
    if (!sid) {
      showToast("Vui lòng nhập Mã số sinh viên (MSV)!", true);
      $("enr-sid").focus();
      return;
    }
    const found = syncEnrollLookup();
    if (!found) {
      showToast(`MSV ${sid} chưa có trong danh sách sinh viên!`, true);
      $("enr-sid").focus();
      $("enr-sid").select();
      return;
    }
    try {
      const res = await apiJson("/api/enroll/video/start", {
        method: "POST",
        body: JSON.stringify({ student_id: sid, duration_sec: 5.0 }),
      });
      wasRecording5s = true;
      renderKeyframeSlots([]);
      pollVideoEnrollStatus();
      showToast(res.message);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("btn-record-5s").addEventListener("click", triggerStart5sVideo);
  $("enr-sid").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      triggerStart5sVideo();
    }
  });

  $("btn-cancel-5s").addEventListener("click", async () => {
    await apiJson("/api/enroll/video/cancel", { method: "POST" }).catch(() => {});
    wasRecording5s = false;
    $("enr-sid").disabled = false;
    $("btn-record-5s").disabled = false;
    $("btn-record-5s").textContent = "Quay video 5 giây (Enter)";
    $("btn-cancel-5s").classList.add("hidden");
    $("enroll-step-pill").className = "badge-muted";
    $("enroll-step-pill").textContent = "Đã hủy";
    $("enr-sid").focus();
  });

  function jumpToEnrollStudent(student) {
    $("enr-sid").value = student.student_id;
    syncEnrollLookup();
    switchSection("enroll");
  }

  // ---------------- Tab 3: Student Roster Management (No Class Column) ----------------
  function getFilteredRoster() {
    const status = $("filter-status").value || "ALL";
    const qSid = stripVi($("quick-mssv").value.trim());
    const qName = stripVi($("search-name").value.trim());

    return allStudents.filter((s) => {
      if (status === "HAS_FACE" && !(s.num_samples > 0)) return false;
      if (status === "NO_FACE" && s.num_samples > 0) return false;
      if (status === "PRESENT" && !s.last_checkin_time) return false;
      if (status === "ABSENT" && s.last_checkin_time) return false;
      if (qSid && !stripVi(s.student_id).includes(qSid)) return false;
      if (qName && !stripVi(s.full_name).includes(qName) && !stripVi(s.student_id).includes(qName)) {
        return false;
      }
      return true;
    });
  }

  function renderRosterTable() {
    const validIds = new Set(allStudents.map((s) => s.student_id));
    Array.from(selectedIds).forEach((id) => {
      if (!validIds.has(id)) selectedIds.delete(id);
    });

    const filtered = getFilteredRoster();
    const rawMssv = $("quick-mssv").value.trim();
    $("roster-count-label").textContent = `${filtered.length} / ${allStudents.length} SV`;

    const delBtn = $("btn-delete-selected");
    if (selectedIds.size > 0) {
      delBtn.textContent = `Xóa đã chọn (${selectedIds.size})`;
      delBtn.classList.remove("hidden");
      $("selection-summary").innerHTML = `Đã chọn <strong style="color:#20328f">${selectedIds.size} SV</strong>`;
    } else {
      delBtn.classList.add("hidden");
      $("selection-summary").textContent = `Đang hiển thị ${filtered.length} SV`;
    }

    $("chk-select-all").checked =
      filtered.length > 0 && filtered.every((s) => selectedIds.has(s.student_id));

    const tbody = $("roster-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="8" style="padding:40px 12px;text-align:center;color:#94a3b8">Chưa có sinh viên nào khớp bộ lọc. Hãy bấm "+ Nhập hàng loạt" để tải file Excel danh sách lớp!</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((s, idx) => {
        const checked = selectedIds.has(s.student_id);
        const av = s.avatar_url
          ? `<img src="${esc(s.avatar_url)}?n=${s.num_samples}" class="thumb-ref btn-view-samples" data-idx="${idx}" style="cursor:pointer" title="Xem các góc ảnh đã chụp" alt="${esc(
              s.student_id
            )}" />`
          : `<span class="thumb-empty">--</span>`;
        const faceBadge =
          s.num_samples > 0
            ? `<span class="badge-ok">${s.num_samples} góc</span>`
            : `<span class="badge-muted">Chưa thu thập</span>`;
        const checkinBadge = s.last_checkin_time
          ? `<span class="badge-ok">${esc(String(s.last_checkin_time).slice(-8))}</span>`
          : `<span class="badge-miss">Chưa điểm danh</span>`;

        return `
          <tr class="${checked ? "row-selected" : ""}">
            <td style="text-align:center">
              <input type="checkbox" class="chk-row" data-sid="${esc(s.student_id)}" ${
          checked ? "checked" : ""
        } />
            </td>
            <td style="text-align:center;color:#64748b;font-weight:600">${idx + 1}</td>
            <td>${av}</td>
            <td style="font-weight:700;color:#20328f">${highlightSid(s.student_id, rawMssv)}</td>
            <td style="font-weight:600">${esc(s.full_name)}</td>
            <td style="text-align:center">${faceBadge}</td>
            <td style="text-align:center">${checkinBadge}</td>
            <td style="text-align:center;white-space:nowrap">
              <button type="button" class="btn btn-outline btn-sm btn-row-enroll" data-idx="${idx}">Chụp mặt</button>
              <button type="button" class="btn btn-outline btn-sm btn-row-edit" data-idx="${idx}">Sửa</button>
              <button type="button" class="btn btn-danger-outline btn-sm btn-row-del" data-sid="${esc(
                s.student_id
              )}" data-name="${esc(s.full_name)}">Xóa</button>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll(".chk-row").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) selectedIds.add(chk.dataset.sid);
        else selectedIds.delete(chk.dataset.sid);
        renderRosterTable();
      });
    });

    tbody.querySelectorAll(".btn-view-samples").forEach((img) => {
      img.addEventListener("click", () => {
        const s = filtered[Number(img.dataset.idx)];
        openPhotoModal({
          title: `${s.full_name} (${s.student_id})`,
          meta: `Đã lưu ${s.num_samples} góc khuôn mặt`,
          refUrl: s.avatar_url,
          snapUrl: s.avatar_url,
          sampleUrls: s.sample_urls || [],
        });
      });
    });

    tbody.querySelectorAll(".btn-row-enroll").forEach((btn) => {
      btn.addEventListener("click", () => jumpToEnrollStudent(filtered[Number(btn.dataset.idx)]));
    });

    tbody.querySelectorAll(".btn-row-edit").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = filtered[Number(btn.dataset.idx)];
        $("add-sid").value = s.student_id;
        $("add-name").value = s.full_name;
        $("add-name").focus();
      });
    });

    tbody.querySelectorAll(".btn-row-del").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sid = btn.dataset.sid;
        if (!confirm(`Xóa sinh viên ${btn.dataset.name} (${sid}) và toàn bộ ảnh khuôn mặt?`)) return;
        try {
          await apiJson(`/api/students/${encodeURIComponent(sid)}`, { method: "DELETE" });
          selectedIds.delete(sid);
          showToast(`Đã xóa sinh viên ${sid}.`);
          refreshDashboard();
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });
  }

  $("filter-status").addEventListener("change", renderRosterTable);
  ["quick-mssv", "search-name"].forEach((id) => $(id).addEventListener("input", renderRosterTable));

  $("chk-select-all").addEventListener("change", (e) => {
    const filtered = getFilteredRoster();
    filtered.forEach((s) => {
      if (e.target.checked) selectedIds.add(s.student_id);
      else selectedIds.delete(s.student_id);
    });
    renderRosterTable();
  });

  $("btn-delete-selected").addEventListener("click", async () => {
    const ids = Array.from(selectedIds);
    if (!ids.length) return;
    if (!confirm(`Bạn có chắc muốn xóa ${ids.length} sinh viên đã chọn?`)) return;
    try {
      const res = await apiJson("/api/students/bulk_delete", {
        method: "POST",
        body: JSON.stringify({ student_ids: ids }),
      });
      selectedIds.clear();
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  async function saveQuickStudent() {
    const sid = $("add-sid").value.trim().toUpperCase();
    const name = $("add-name").value.trim();
    if (!sid || !name) {
      showToast("Vui lòng nhập đủ Mã SV và Họ tên!", true);
      return;
    }
    try {
      const res = await apiJson("/api/students", {
        method: "POST",
        body: JSON.stringify({ student_id: sid, full_name: name }),
      });
      $("add-sid").value = "";
      $("add-name").value = "";
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("btn-quick-save-student").addEventListener("click", saveQuickStudent);
  ["add-sid", "add-name"].forEach((id) => {
    $(id).addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        saveQuickStudent();
      }
    });
  });

  async function exportRosterPackage(format) {
    const visibleIds = getFilteredRoster().map((s) => s.student_id);
    const ids = selectedIds.size > 0 ? Array.from(selectedIds) : visibleIds;
    try {
      const resp = await fetch("/api/students/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format, student_ids: ids }),
      });
      if (!resp.ok) throw new Error("Không thể xuất dữ liệu.");
      const disp = resp.headers.get("Content-Disposition") || "";
      const m = disp.match(/filename="([^"]+)"/);
      const filename = m ? m[1] : `DuLieu_Lop.${format}`;
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("btn-export-zip").addEventListener("click", () => exportRosterPackage("zip"));
  $("btn-export-roster-xlsx").addEventListener("click", () => exportRosterPackage("xlsx"));

  // ---------------- Bulk Import Modal ----------------
  const bulkModal = $("bulk-modal");
  const bulkInput = $("bulk-files-input");
  const bulkDrop = $("bulk-dropzone");

  $("btn-open-bulk-modal").addEventListener("click", () => {
    $("bulk-result-box").classList.add("hidden");
    bulkModal.classList.remove("hidden");
  });
  $("btn-close-bulk").addEventListener("click", () => bulkModal.classList.add("hidden"));
  bulkModal.addEventListener("click", (e) => {
    if (e.target === bulkModal) bulkModal.classList.add("hidden");
  });

  function setBulkFiles(list) {
    selectedBulkFiles = Array.from(list || []);
    const info = $("bulk-files-info");
    const runBtn = $("btn-run-bulk");
    if (!selectedBulkFiles.length) {
      info.textContent = "Chấp nhận .xlsx, .zip, .jpg, .png, .webp (chọn nhiều tệp cùng lúc)";
      runBtn.disabled = true;
      return;
    }
    const names = selectedBulkFiles.slice(0, 3).map((f) => f.name).join(", ");
    const more = selectedBulkFiles.length > 3 ? ` (+${selectedBulkFiles.length - 3} tệp)` : "";
    info.innerHTML = `<strong style="color:#20328f">Đã chọn ${selectedBulkFiles.length} tệp:</strong> ${esc(
      names + more
    )}`;
    runBtn.disabled = false;
  }

  bulkInput.addEventListener("change", () => setBulkFiles(bulkInput.files));
  bulkDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    bulkDrop.classList.add("dragover");
  });
  bulkDrop.addEventListener("dragleave", () => bulkDrop.classList.remove("dragover"));
  bulkDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    bulkDrop.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) setBulkFiles(e.dataTransfer.files);
  });

  $("btn-run-bulk").addEventListener("click", async () => {
    if (!selectedBulkFiles.length) return;
    const btn = $("btn-run-bulk");
    const box = $("bulk-result-box");
    btn.disabled = true;
    btn.textContent = `Đang xử lý ${selectedBulkFiles.length} tệp...`;
    box.classList.add("hidden");

    try {
      const fd = new FormData();
      selectedBulkFiles.forEach((f) => fd.append("files", f));

      const res = await apiJson("/api/bulk_import", { method: "POST", body: fd });
      const r = res.report;
      box.style.background = "#ecfdf5";
      box.style.border = "1px solid #bbf7d0";
      box.style.color = "#15803d";
      box.innerHTML = `
        <div style="font-weight:700">${esc(res.message)}</div>
        ${
          r.errors && r.errors.length
            ? `<div style="margin-top:4px;color:#b45309">Lưu ý (${r.errors.length}): ${esc(
                r.errors.slice(0, 3).join(" | ")
              )}</div>`
            : ""
        }`;
      box.classList.remove("hidden");
      bulkInput.value = "";
      setBulkFiles([]);
      refreshDashboard();
    } catch (err) {
      box.style.background = "#fef2f2";
      box.style.border = "1px solid #fecaca";
      box.style.color = "#e31e24";
      box.textContent = err.message;
      box.classList.remove("hidden");
      btn.disabled = false;
    } finally {
      btn.textContent = "Bắt đầu nạp dữ liệu vào hệ thống";
    }
  });

  // ---------------- Tab 4: History & CV Settings ----------------
  function renderHistoryDateChips(dates) {
    const wrap = $("hist-dates-chips");
    if (!wrap) return;
    if (!dates.length) {
      wrap.innerHTML = `<span class="badge-muted">Chưa có lịch sử lưu trữ các buổi trước</span>`;
      return;
    }
    wrap.innerHTML = dates
      .slice(0, 12)
      .map(
        (d) => `
        <button type="button" class="btn btn-sm ${
          d.session_date === historyDate ? "btn-primary" : "btn-outline"
        } btn-hist-chip" data-date="${esc(d.session_date)}">
          ${esc(d.session_date)} (${d.present_students} SV)
        </button>`
      )
      .join("");
    wrap.querySelectorAll(".btn-hist-chip").forEach((b) => {
      b.addEventListener("click", () => {
        historyDate = b.dataset.date;
        $("hist-date-input").value = historyDate;
        loadHistoryForDate(historyDate);
      });
    });
  }

  async function loadHistoryForDate(dateStr) {
    if (!dateStr) return;
    historyDate = dateStr;
    try {
      const data = await apiJson(`/api/dashboard?session_date=${encodeURIComponent(dateStr)}`);
      renderHistoryDateChips(data.session_dates || []);
      const logs = data.attendance || [];
      const tbody = $("hist-logs-tbody");
      if (!logs.length) {
        tbody.innerHTML = `<tr><td colspan="4" style="padding:36px 12px;text-align:center;color:#94a3b8">Không có lượt điểm danh nào trong ngày ${esc(
          dateStr
        )}.</td></tr>`;
        return;
      }
      tbody.innerHTML = logs
        .map((r, idx) => {
          const av = r.snapshot_url
            ? `<img src="${esc(r.snapshot_url)}" class="thumb-snap" style="cursor:pointer" data-idx="${idx}" alt="Ảnh" />`
            : r.avatar_url
            ? `<img src="${esc(r.avatar_url)}" class="thumb-ref" alt="Ảnh" />`
            : `<span class="thumb-empty">--</span>`;
          return `
            <tr>
              <td>${av}</td>
              <td>
                <div style="font-weight:700;color:#20328f">${esc(r.full_name)}</div>
                <div style="font-size:11.5px;color:#e31e24;font-weight:700">${esc(r.student_id)}</div>
              </td>
              <td><span class="badge-ok">${esc(r.greeting_type)}</span></td>
              <td style="text-align:right;font-weight:600">${esc(r.checkin_time)}</td>
            </tr>`;
        })
        .join("");

      tbody.querySelectorAll("img[data-idx]").forEach((im) => {
        im.addEventListener("click", () => {
          const r = logs[Number(im.dataset.idx)];
          openPhotoModal({
            title: `${r.full_name} (${r.student_id})`,
            meta: `Ngày: ${r.checkin_time}`,
            refUrl: r.avatar_url,
            snapUrl: r.snapshot_url || r.avatar_url,
            sampleUrls: [],
          });
        });
      });
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("hist-date-input").addEventListener("change", (e) => loadHistoryForDate(e.target.value));
  $("btn-hist-export-xlsx").addEventListener("click", () => {
    const d = $("hist-date-input").value || historyDate;
    window.open(`/api/export_xlsx?session_date=${encodeURIComponent(d)}`, "_blank");
  });
  $("btn-hist-export-csv").addEventListener("click", () => {
    const d = $("hist-date-input").value || historyDate;
    window.open(`/api/export_csv?session_date=${encodeURIComponent(d)}`, "_blank");
  });

  function fillSettingsForm(data) {
    const cv = data.cv_state;
    $("cfg-session-name").value = data.session_name || "";
    $("cfg-cam-source").value = String(data.camera.source || "0");
    $("cfg-threshold").value = cv.cosine_threshold;
    $("cfg-cooldown").value = cv.cooldown_seconds;
    $("cfg-min-dist").value = cv.min_dist_cm;
    $("cfg-max-dist").value = cv.max_dist_cm;
    $("cfg-sound").checked = Boolean(cv.sound_enabled);
    $("cfg-snapshots").checked = Boolean(cv.save_snapshots);
    $("cfg-bg-wakeup").checked = Boolean(cv.bg_wakeup_enabled);
  }

  $("btn-apply-cam-source").addEventListener("click", async () => {
    try {
      const src = $("cfg-cam-source").value;
      const res = await apiJson("/api/camera/control", {
        method: "POST",
        body: JSON.stringify({ running: true, source: src }),
      });
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-save-settings").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/settings", {
        method: "POST",
        body: JSON.stringify({
          session_name: $("cfg-session-name").value,
          cosine_threshold: parseFloat($("cfg-threshold").value),
          cooldown_seconds: parseInt($("cfg-cooldown").value, 10),
          min_dist_cm: parseFloat($("cfg-min-dist").value),
          max_dist_cm: parseFloat($("cfg-max-dist").value),
          sound_enabled: $("cfg-sound").checked,
          save_snapshots: $("cfg-snapshots").checked,
          bg_wakeup_enabled: $("cfg-bg-wakeup").checked,
        }),
      });
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-rebuild-db").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/rebuild_db", { method: "POST" });
      showToast(res.message);
      refreshDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // ---------------- Photo Comparison & 5-Angle Gallery Modal ----------------
  const pModal = $("photo-modal");
  function openPhotoModal({ title, meta, refUrl, snapUrl, sampleUrls }) {
    $("pmodal-title").textContent = title;
    $("pmodal-meta").textContent = meta;
    $("pmodal-ref-img").src = refUrl || snapUrl || "";
    $("pmodal-snap-img").src = snapUrl || refUrl || "";

    const sWrap = $("pmodal-samples-wrap");
    const sGrid = $("pmodal-samples-grid");
    if (sampleUrls && sampleUrls.length > 0) {
      sGrid.innerHTML = sampleUrls
        .map(
          (u, idx) =>
            `<img src="${esc(u)}" alt="Mẫu ${idx + 1}" style="width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:8px;border:1.5px solid #bfd0f2" />`
        )
        .join("");
      sWrap.classList.remove("hidden");
    } else {
      sWrap.classList.add("hidden");
    }
    pModal.classList.remove("hidden");
  }

  $("btn-close-pmodal").addEventListener("click", () => pModal.classList.add("hidden"));
  pModal.addEventListener("click", (e) => {
    if (e.target === pModal) pModal.classList.add("hidden");
  });

  // ---------------- Boot ----------------
  refreshDashboard();
  setInterval(refreshDashboard, 2000);
})();
