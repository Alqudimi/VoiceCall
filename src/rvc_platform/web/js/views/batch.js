/* ============================================================
   batch.js — التحويل الدفعي (batch conversion studio).
   Multi-file queue over the existing POST /api/convert endpoint:
   - per-file progress (upload %) + status
   - sequential execution (engine is single-model; fairness)
   - cancel / retry per file, clear finished, shared settings
   - result playback (auth-safe ?token= URLs) + download
   ============================================================ */

import {
  get, postFormWithProgress, getBlob, el, icon, toast, confirmDialog,
  setBusy, fmtNum, fmtDuration, fmtMB, audioUrl, setUnloadGuard,
} from "../api.js";

const ALLOWED = /\.(wav|mp3|flac|ogg|m4a|opus|webm|aac)$/i;
const MAX_CONCURRENT = 1; // the engine serializes anyway — keep it explicit

export default {
  async mount(root) {
    root.replaceChildren(
      el("div", { class: "view-head" }, [
        el("h1", {}, ["التحويل الدفعي"]),
        el("div", { class: "vh-actions" }, [
          el("button", { class: "btn ghost btn-sm", type: "button", id: "b-clear-done" },
            [icon("trash", 14), " مسح المكتملة"]),
          el("button", { class: "btn primary", type: "button", id: "b-start" },
            [icon("play", 15), " ابدأ التحويل"]),
        ]),
      ]),
      el("p", { class: "view-sub" }, [
        "أفِد ملفات صوتية متعددة دفعة واحدة — تُحوَّل تباعاً بنفس الإعدادات، مع تقدم ومشغّل ونتيجة قابلة للتنزيل لكل ملف.",
      ]),
    );

    /* ---------------- state ---------------- */
    const queue = []; // {id, file, status, progress, result, error, controller}
    let uid = 0;
    let running = false;
    let settings = null;

    /* ---------------- engine/settings card ---------------- */
    const engineCard = el("section", { class: "card", id: "b-engine" });
    root.append(engineCard);

    const settingsCard = el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["الإعدادات المشتركة"])]);
    const slidersBox = el("div", { class: "settings-grid" });
    settingsCard.append(slidersBox);
    root.append(settingsCard);

    const sliderDefs = [
      { key: "pitch_shift", label: "إزاحة النغمة (أنصاف نغمات)", min: -24, max: 24, step: 1, fmt: (v) => `${v > 0 ? "+" : ""}${v}` },
      { key: "index_rate", label: "قوة الفهرس", min: 0, max: 1, step: 0.01, fmt: (v) => fmtNum(v, 2) },
      { key: "rms_mix_rate", label: "مزج الطاقة", min: 0, max: 1, step: 0.01, fmt: (v) => fmtNum(v, 2) },
      { key: "protect", label: "حماية السواكن", min: 0, max: 0.5, step: 0.01, fmt: (v) => fmtNum(v, 2) },
      { key: "filter_radius", label: "تنعيم النغمة", min: 0, max: 7, step: 1, fmt: (v) => String(v) },
      { key: "formant_shift", label: "إزاحة الفورمانت", min: -12, max: 12, step: 0.5, fmt: (v) => fmtNum(v, 1) },
    ];
    const inputs = {};

    function buildSliders() {
      slidersBox.replaceChildren();
      for (const def of sliderDefs) {
        const value = settings?.[def.key] ?? 0;
        const val = el("span", { class: "slider-val latin" }, [def.fmt(value)]);
        const range = el("input", {
          type: "range", min: def.min, max: def.max, step: def.step, value,
          "aria-label": def.label,
        });
        range.addEventListener("input", () => { val.textContent = def.fmt(range.value); });
        inputs[def.key] = range;
        slidersBox.append(el("label", { class: "slider-field" }, [
          el("span", { class: "slider-label" }, [def.label]), val, range,
        ]));
      }
    }

    async function refreshSettings() {
      try {
        const data = await get("/convert/settings");
        settings = data.defaults || {};
        buildSliders();
        renderEngine(data.engine);
      } catch (err) {
        renderEngine(null);
        toast(err.message, "error");
      }
    }

    function renderEngine(engine) {
      engineCard.replaceChildren();
      if (!engine) {
        engineCard.append(el("div", { class: "notice warn" }, [
          el("span", { class: "n-icon" }),
          el("p", {}, ["تعذّر جلب حالة المحرك — تأكد أن الخادم يعمل."]),
        ]));
        return;
      }
      const ok = engine.status === "ready";
      engineCard.append(el("div", { class: `notice ${ok ? "ok" : "warn"}` }, [
        el("span", { class: "n-icon" }),
        el("p", {}, [
          ok
            ? `المحرك جاهز — النموذج المحمّل: ${engine.loaded_model?.name || "غير معروف"}`
            : (engine.message || "المحرك غير جاهز — حمّل نموذجاً أولاً من تبويب النماذج."),
        ]),
      ]));
    }

    /* ---------------- dropzone ---------------- */
    const dz = el("div", {
      class: "dropzone", id: "b-drop", tabindex: "0",
      role: "button", "aria-label": "إضافة ملفات صوتية للتحويل الدفعي",
    }, [
      icon("upload", 26),
      el("p", { class: "dz-title" }, ["أفلِت ملفات الصوت هنا أو اضغط للاختيار"]),
      el("p", { class: "hint" }, ["WAV / MP3 / FLAC / OGG / M4A / OPUS / WebM / AAC"]),
    ]);
    const fileInput = el("input", { type: "file", accept: "audio/*", multiple: true, style: "display:none" });
    root.append(el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["الملفات"]), dz, fileInput]));

    dz.addEventListener("click", () => fileInput.click());
    dz.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); fileInput.click(); } });
    dz.addEventListener("dragover", (ev) => { ev.preventDefault(); dz.classList.add("over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("over"));
    dz.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dz.classList.remove("over");
      addFiles(ev.dataTransfer?.files || []);
    });
    fileInput.addEventListener("change", () => { addFiles(fileInput.files); fileInput.value = ""; });

    function addFiles(list) {
      let added = 0;
      for (const file of list) {
        if (!ALLOWED.test(file.name)) {
          toast(`تخطي ${file.name} — صيغة غير مدعومة`, "warn");
          continue;
        }
        queue.push({
          id: ++uid, file, status: "pending", progress: 0,
          result: null, error: null, controller: null,
        });
        added++;
      }
      if (added) { renderQueue(); toast(`أُضيف ${added} ملفاً إلى القائمة`, "ok"); }
    }

    /* ---------------- queue UI ---------------- */
    const queueCard = el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["قائمة الانتظار"])]);
    const queueList = el("div", { class: "queue-list" });
    const emptyHint = el("div", { class: "empty-state" }, [
      el("span", { class: "es-icon" }, [icon("layers", 34)]),
      el("span", { class: "es-title" }, ["القائمة فارغة"]),
      el("span", { class: "es-hint" }, ["أضف ملفات من الأعلى ثم اضغط «ابدأ التحويل»."]),
    ]);
    queueCard.append(queueList, emptyHint);
    root.append(queueCard);

    const STATUS_AR = {
      pending: "بالانتظار", uploading: "جارٍ الإرسال", converting: "جارٍ التحويل",
      done: "اكتمل", error: "فشل", canceled: "أُلغي",
    };

    function renderQueue() {
      emptyHint.style.display = queue.length ? "none" : "";
      queueList.replaceChildren();
      for (const item of queue) {
        const icon_ = el("span", { class: "qi-icon" }, [
          item.status === "done" ? icon("check", 16)
            : item.status === "error" ? icon("alert", 16)
            : item.status === "uploading" || item.status === "converting" ? icon("bolt", 16)
            : icon("wave", 16),
        ]);
        const bar = el("div", { class: "qi-bar" }, [
          el("div", { style: `width:${Math.round(item.progress * 100)}%` }),
        ]);
        const sub = el("div", { class: "qi-sub" }, [
          el("span", {}, [`${fmtMB(item.file.size / (1024 * 1024))}`]),
          el("span", {}, [STATUS_AR[item.status] || item.status]),
          item.result ? el("span", {}, [
            `${fmtDuration(item.result.duration_s)} → ${fmtDuration(item.result.processing_s)}`,
          ]) : null,
          item.result ? el("span", {}, [`RTF ×${fmtNum(item.result.realtime_factor, 2)}`]) : null,
        ]);
        const main = el("div", { class: "qi-main" }, [
          el("div", { class: "qi-name" }, [item.file.name]),
          sub,
          (item.status === "uploading" || item.status === "converting") ? bar : null,
          item.error ? el("div", { class: "hint", style: "color:var(--red)" }, [item.error]) : null,
        ]);

        const actions = el("div", { class: "qi-actions" });
        if (item.status === "uploading" || item.status === "converting") {
          actions.append(el("button", {
            class: "btn ghost btn-sm", type: "button", title: "إلغاء هذا الملف",
            onclick: () => cancelItem(item),
          }, [icon("stop", 13)]));
        } else if (item.status === "error" || item.status === "canceled") {
          actions.append(el("button", {
            class: "btn ghost btn-sm", type: "button", title: "إعادة المحاولة",
            onclick: () => { item.status = "pending"; item.error = null; renderQueue(); },
          }, [icon("refresh", 13)]));
        }
        actions.append(el("button", {
          class: "btn ghost btn-sm danger-ghost", type: "button", title: "إزالة من القائمة",
          onclick: () => { cancelItem(item); queue.splice(queue.indexOf(item), 1); renderQueue(); },
        }, [icon("trash", 13)]));

        const row = el("div", { class: `queue-item ${item.status === "done" ? "done" : item.status === "error" ? "error" : item.status === "uploading" || item.status === "converting" ? "active" : ""}` }, [
          icon_, main, actions,
        ]);
        if (item.status === "done" && item.result) {
          const audio = el("audio", {
            controls: true, preload: "none", src: audioUrl(`/convert/results/${item.result.output_path}/download`),
            style: "width:100%;height:36px;margin-top:6px",
          });
          const dl = el("button", {
            class: "btn ghost btn-sm", type: "button",
            onclick: async () => {
              try {
                const blob = await getBlob(`/convert/results/${item.result.output_path}/download`);
                const a = el("a", { href: URL.createObjectURL(blob), download: item.result.output_path });
                document.body.append(a); a.click(); a.remove();
              } catch (err) { toast(err.message, "error"); }
            },
          }, [icon("download", 13), " تنزيل"]);
          const expand = el("div", { style: "grid-column:1/-1;display:flex;gap:8px;align-items:center;flex-wrap:wrap" }, [audio, dl]);
          row.append(expand);
        }
        queueList.append(row);
      }
    }

    function cancelItem(item) {
      if (item.controller) { try { item.controller.abort(); } catch { /* noop */ } }
      if (item.status === "uploading" || item.status === "converting") {
        item.status = "canceled";
        renderQueue();
      }
    }

    /* ---------------- execution ---------------- */
    async function runQueue() {
      if (running) { toast("الدفعة قيد التنفيذ بالفعل", "warn"); return; }
      const pending = queue.filter((i) => i.status === "pending");
      if (!pending.length) { toast("لا توجد ملفات بانتظار التحويل", "warn"); return; }
      if (settings == null) await refreshSettings();

      running = true;
      setUnloadGuard("جارٍ تحويل دفعة ملفات — الخروج سيوقف العملية");
      const startBtn = document.getElementById("b-start");
      setBusy(startBtn, true, "جارٍ التحويل…");

      let done = 0;
      const total = pending.length;
      for (const item of pending) {
        if (item.status !== "pending") continue;
        item.status = "uploading";
        item.progress = 0;
        renderQueue();
        try {
          const form = new FormData();
          form.append("file", item.file, item.file.name);
          for (const def of sliderDefs) {
            const input = inputs[def.key];
            if (!input) continue;
            let v = parseFloat(input.value);
            if (def.key === "formant_shift" && !v) v = 0;
            form.append(def.key, String(v));
          }
          item.controller = new AbortController();
          const result = await postFormWithProgress("/convert", form, (p) => {
            item.progress = p;
            item.status = "converting";
            const bars = queueList.querySelectorAll(".qi-bar > div");
            // update in place (cheap: last rendered index)
            renderQueueSoft(item);
          }, { signal: item.controller.signal });
          item.result = result;
          item.status = "done";
          item.progress = 1;
        } catch (err) {
          if (err.detail === "aborted") item.status = "canceled";
          else { item.status = "error"; item.error = err.message; }
        } finally {
          item.controller = null;
          done++;
          renderQueue();
        }
      }

      running = false;
      setUnloadGuard("");
      setBusy(startBtn, false);
      const ok = queue.filter((i) => i.status === "done").length;
      toast(`اكتملت الدفعة: ${ok}/${total} ملفاً نُفّذ بنجاح`, ok === total ? "ok" : "warn");
    }

    let softTimer = null;
    function renderQueueSoft(item) {
      // throttle DOM updates during upload progress bursts
      if (softTimer) return;
      softTimer = setTimeout(() => { softTimer = null; renderQueue(); }, 180);
    }

    document.getElementById("b-start").addEventListener("click", runQueue);
    document.getElementById("b-clear-done").addEventListener("click", () => {
      const keep = queue.filter((i) => i.status !== "done");
      if (keep.length === queue.length) { toast("لا توجد عناصر مكتملة للمسح", "info"); return; }
      queue.length = 0;
      queue.push(...keep);
      renderQueue();
      toast("تم مسح العناصر المكتملة", "ok");
    });

    /* ---------------- boot ---------------- */
    await refreshSettings();
    renderQueue();

    return () => {
      setUnloadGuard("");
      for (const item of queue) {
        if (item.controller) { try { item.controller.abort(); } catch { /* noop */ } }
      }
      if (softTimer) clearTimeout(softTimer);
    };
  },
};
