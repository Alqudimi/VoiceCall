/* ============================================================
   models.js — صفحة النماذج (سجل نماذج الأصوات)
   ------------------------------------------------------------
   - لافتة الموافقة الأخلاقية (استخدام الأصوات بإذن)
   - بطاقة النموذج المحمّل في المحرك — تحديث حي عبر bus
   - رفع ملفات .pth مع شريط تقدم حقيقي (postFormWithProgress)
   - جدول النماذج: تحميل للمحرك، تفاصيل قابلة للطي، تنزيل،
     رفع فهرس FAISS مقترن، حذف مع تأكيد
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import {
  bus, get, post, del, getBlob, postFormWithProgress, ENGINE_LABELS,
} from "../core/api.js";
import { toast, confirmDialog } from "../core/ui.js";
import {
  el, clear, icon, fmtNum, fmtMB, fmtPct, setBusy,
} from "../core/dom.js";

const root = initShell();

/* ------------------------------ رأس الصفحة ------------------------------ */

const countBadge = el("span", { class: "badge idle latin", id: "models-count" }, ["—"]);

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("layers", 22)]),
        S("النماذج", "Models"),
      ]),
      el("div", { class: "page-sub" }, [
        S("سجل نماذج الأصوات: رفع ملفات .pth، اقتران فهارس FAISS، التحميل إلى المحرك وإدارة كل نموذج.",
          "Voice model registry: upload .pth files, attach FAISS indexes, load into the engine and manage every model."),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      countBadge,
      el("a", { class: "btn primary sm", href: "/modelhub" }, [icon("download", 14), S("تنزيل نماذج من مستودع", "Model Hub")]),
      el("a", { class: "btn ghost sm", href: "/evaluate" }, [icon("target", 14), S("تقييم نموذج", "Evaluate a model")]),
    ]),
  ]),

  /* لافتة الموافقة الأخلاقية */
  el("div", { class: "notice warn", id: "models-consent" }, [
    icon("alert", 18),
    S("ارفع فقط نماذج لأصوات تملك حق استخدامها — استنساخ صوت شخص دون إذنه الصريح غير مسموح.",
      "Only upload models for voices you have the right to use — cloning someone's voice without explicit consent is not allowed."),
  ]),

  el("div", { class: "grid cols-2 side", id: "models-top" }),
  el("div", { class: "stack", id: "models-bottom" }),
);

/* ------------------------------ بطاقة عامة ------------------------------ */

function card(ico, title, parent, { id = "", tools = [] } = {}) {
  const body = el("div", { class: "card-body" });
  parent.append(el("div", { class: `card${id ? ` ${id}` : ""}` }, [
    el("div", { class: "card-head" }, [
      el("div", { class: "card-title" }, [
        el("span", { class: "card-ico" }, [icon(ico, 17)]),
        title,
      ]),
      tools.length ? el("div", { class: "card-tools" }, tools) : null,
    ]),
    body,
  ]));
  return body;
}

function kvRow(k, v) {
  return el("div", { class: "kv-row" }, [
    el("span", { class: "k" }, [k]),
    el("span", { class: "v" }, [v]),
  ]);
}

function stateBadge(state, labels, extra = "dot") {
  const label = labels[state] || state || "—";
  const cls = ["ok", "ready", "completed", "running"].includes(state) ? "ok"
    : ["failed", "error", "bad", "unavailable"].includes(state) ? "bad"
    : ["warn", "paused", "loading", "busy"].includes(state) ? "warn" : "idle";
  return el("span", { class: `badge ${cls} ${extra}` }, [label]);
}

/* ------------------------------ النموذج المحمّل ------------------------------ */

const loadedBody = card("bolt", S("النموذج المحمّل في المحرك", "Loaded Model"), document.getElementById("models-top"), { id: "models-loaded" });
loadedBody.append(el("div", { class: "loading-line" }, [el("span", { class: "spin" }), S("جارٍ جلب حالة المحرك…", "Fetching engine state…")]));

function renderLoaded(loaded, system) {
  clear(loadedBody);
  if (!system && !loaded) {
    loadedBody.append(el("div", { class: "notice danger" }, [
      icon("alert", 16),
      S("تعذّر جلب حالة المحرك — تحقق من تشغيل الخادم.", "Could not fetch engine state — check the server."),
    ]));
    return;
  }

  if (!loaded) {
    loadedBody.append(el("div", { class: "empty-state", style: "padding:18px" }, [
      icon("layers", 26),
      el("div", { class: "es-title" }, [S("لا يوجد نموذج محمّل", "No model loaded")]),
      el("div", { class: "es-hint" }, [
        S("اختر نموذجًا من الجدول أدناه واضغط «تحميل إلى المحرك».",
          "Pick a model from the table below and press “Load into engine”."),
      ]),
    ]));
    return;
  }

  const engineState = system?.engine || "unknown";
  loadedBody.append(
    el("div", { class: "row" }, [
      el("span", { class: "badge idle dot" }, [
        `${S("المحرك", "Engine")}: ${ENGINE_LABELS[engineState] || engineState}`,
      ]),
      el("span", { class: "badge ok latin" }, [loaded.name]),
    ]),
    el("div", { class: "kv" }, [
      kvRow(S("معدل العينة", "Sample rate"), el("span", { class: "latin" }, [`${fmtNum(loaded.sample_rate / 1000, 1)} kHz`])),
      kvRow(S("استخراج النغمة (f0)", "Pitch (f0)"),
        loaded.f0
          ? el("span", { class: "badge ok" }, [S("مدعومة", "Supported")])
          : el("span", { class: "badge info" }, [S("غير مدعومة", "Not supported")])),
      kvRow(S("الإصدار", "Version"), el("span", { class: "latin" }, [loaded.version || "—"])),
      kvRow(S("الحجم", "Size"), el("span", { class: "latin" }, [fmtMB(loaded.size_mb)])),
      kvRow(S("فهرس الاسترجاع", "Retrieval index"),
        loaded.index_path
          ? el("span", { class: "badge ok" }, [S("مرفق", "Attached")])
          : el("span", { class: "badge idle" }, [S("لا يوجد", "None")])),
    ]),
  );

  const btnUnload = el("button", { class: "btn danger sm", type: "button" }, [
    icon("x", 14), S("تفريغ المحرك", "Unload engine"),
  ]);
  btnUnload.addEventListener("click", async () => {
    setBusy(btnUnload, true, S("جارٍ التفريغ…", "Unloading…"));
    try {
      await post("/models/unload");
      toast(S("تم تفريغ المحرك من النموذج.", "Engine unloaded."), "ok");
      await refreshLoaded();
    } catch (err) { toast(err.message, "error"); }
    finally { setBusy(btnUnload, false); }
  });

  loadedBody.append(el("div", { class: "row" }, [
    btnUnload,
    el("a", { class: "btn primary sm", href: "/convert" }, [icon("wave", 14), S("التحويل الآن", "Convert now")]),
  ]));
}

async function refreshLoaded() {
  try {
    const system = await get("/system");
    renderLoaded(system?.loaded_model || null, system);
  } catch {
    renderLoaded(null, null);
  }
}

/* ------------------------------ رفع نموذج جديد ------------------------------ */

const uploadBody = card("upload", S("رفع نموذج جديد", "Upload a Model"), document.getElementById("models-top"), { id: "models-upload" });

const fileInput = el("input", { type: "file", accept: ".pth", class: "hidden", "aria-hidden": "true" });
const dzTitle = el("span", { class: "dz-title" }, [
  S("اسحب ملف .pth هنا أو اضغط للاختيار", "Drop a .pth file here or click to browse"),
]);
const dropzone = el("div", {
  class: "dropzone", tabindex: "0", role: "button",
  "aria-label": S("اختيار ملف نموذج .pth", "Browse .pth model file"),
}, [
  icon("upload", 26),
  dzTitle,
  el("span", { class: "dz-hint" }, [
    S("ملف نموذج RVC فقط — الحد الأقصى 300 MB. إذا وُجد ملف .index بنفس الاسم بجواره فسيُقرَن تلقائيًا في الخادم.",
      "RVC model file only — 300 MB max. A sibling .index file with the same name is auto-paired server-side."),
  ]),
  fileInput,
]);

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); fileInput.click(); }
});
for (const evt of ["dragenter", "dragover"]) {
  dropzone.addEventListener(evt, (ev) => { ev.preventDefault(); dropzone.classList.add("over"); });
}
for (const evt of ["dragleave", "drop"]) {
  dropzone.addEventListener(evt, (ev) => { ev.preventDefault(); dropzone.classList.remove("over"); });
}
dropzone.addEventListener("drop", (ev) => {
  const files = Array.from(ev.dataTransfer?.files || []);
  const pth = files.find((f) => f.name.toLowerCase().endsWith(".pth"));
  if (pth) uploadFile(pth);
  else toast(S("الملف ليس نموذج .pth صالحًا.", "Not a valid .pth model file."), "error");
});
fileInput.addEventListener("change", () => {
  const f = fileInput.files && fileInput.files[0];
  if (f) uploadFile(f);
  fileInput.value = "";
});

uploadBody.append(dropzone);

async function uploadFile(file) {
  if (!file.name.toLowerCase().endsWith(".pth")) {
    toast(S("يُقبل فقط ملف بامتداد .pth", "Only .pth files are accepted"), "error");
    return;
  }

  const origTitle = dzTitle.textContent;
  dzTitle.textContent = S(`جارٍ رفع: ${file.name}`, `Uploading: ${file.name}`);
  dropzone.style.opacity = "0.55";
  dropzone.style.pointerEvents = "none";

  const sizeText = el("span", { class: "latin" }, [`${fmtMB(file.size / 1048576)} — 0%`]);
  const barFill = el("span", { class: "bar", style: "width:0%" });
  const progWrap = el("div", {}, [
    el("div", { class: "bar-label" }, [
      el("span", { class: "latin", style: "word-break:break-all" }, [file.name]),
      sizeText,
    ]),
    el("div", { class: "progress" }, [barFill]),
  ]);
  uploadBody.append(progWrap);

  const setPct = (p) => {
    barFill.style.width = `${Math.round(p * 100)}%`;
    sizeText.textContent = `${fmtMB(file.size / 1048576)} — ${fmtPct(p)}`;
  };

  const form = new FormData();
  form.append("file", file, file.name);
  try {
    const res = await postFormWithProgress("/models/upload", form, setPct);
    const name = res?.registered?.name || file.name;
    toast(S(`تم تسجيل النموذج "${name}" بنجاح.`, `Model "${name}" registered successfully.`), "ok");
    await refreshList();
  } catch (err) {
    toast(err.message, "error", 12000);
    if (err.detail) toast(err.detail, "error", 12000);
  } finally {
    progWrap.remove();
    dzTitle.textContent = origTitle;
    dropzone.style.opacity = "";
    dropzone.style.pointerEvents = "";
  }
}

/** رفع فهرس FAISS مستقل واقترانه بنموذج موجود. */
async function uploadIndexFile(modelName, file, btn) {
  if (!file.name.toLowerCase().endsWith(".index")) {
    toast(S("يُقبل فقط ملف بامتداد .index", "Only .index files are accepted"), "error");
    return;
  }
  setBusy(btn, true, S("جارٍ الرفع…", "Uploading…"));
  const form = new FormData();
  form.append("file", file, file.name);
  try {
    const res = await postFormWithProgress(`/models/${encodeURIComponent(modelName)}/index`, form, null);
    toast(S(`تم اقتران الفهرس بنجاح مع "${modelName}".`, `Index attached to "${modelName}" successfully.`)
      + (res?.registered_index ? ` (${res.registered_index})` : ""), "ok");
    await refreshList();
  } catch (err) {
    toast(err.message, "error", 12000);
    if (err.detail) toast(err.detail, "error", 12000);
  } finally {
    setBusy(btn, false);
  }
}

/* ------------------------------ جدول النماذج ------------------------------ */

const refreshBtn = el("button", { class: "btn ghost sm", type: "button", id: "models-refresh" }, [
  icon("refresh", 14), S("تحديث", "Refresh"),
]);
const listBody = card("db", S("النماذج المتوفرة", "Available Models"), document.getElementById("models-bottom"), {
  id: "models-list-card", tools: [refreshBtn],
});
const listBox = el("div", { id: "models-list" });
listBody.append(listBox);
listBox.append(el("div", { class: "loading-line" }, [el("span", { class: "spin" }), S("جارٍ جلب النماذج…", "Loading models…")]));

refreshBtn.addEventListener("click", () => refreshList());

async function refreshList() {
  try {
    const models = await get("/models");
    renderModels(Array.isArray(models) ? models : []);
  } catch (err) {
    clear(listBox);
    countBadge.textContent = "—";
    listBox.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  }
}

function renderModels(models) {
  clear(listBox);
  countBadge.textContent = String(models.length);
  countBadge.className = `badge ${models.length ? "info" : "idle"} latin`;

  if (!models.length) {
    listBox.append(el("div", { class: "empty-state" }, [
      icon("layers", 28),
      el("div", { class: "es-title" }, [S("لا توجد نماذج مسجّلة", "No registered models")]),
      el("div", { class: "es-hint" }, [
        S("ارفع أول نموذج .pth من البطاقة أعلاه للبدء.", "Upload your first .pth file from the card above to get started."),
      ]),
    ]));
    return;
  }

  const tbody = el("tbody");
  for (const m of models) {
    tbody.append(modelRow(m), detailRow(m));
  }

  listBox.append(el("div", { class: "table-wrap" }, [
    el("table", { class: "tbl" }, [
      el("thead", {}, [el("tr", {}, [
        el("th", {}, [S("الاسم", "Name")]),
        el("th", {}, [S("معدل العينة", "Sample rate")]),
        el("th", {}, ["f0"]),
        el("th", {}, [S("الإصدار", "Version")]),
        el("th", {}, [S("الحجم", "Size")]),
        el("th", {}, [S("الفهرس", "Index")]),
        el("th", {}, [S("التفاصيل", "Info")]),
        el("th", {}, [S("إجراءات", "Actions")]),
      ])]),
      tbody,
    ]),
  ]));
}

function modelRow(m) {
  return el("tr", { dataset: { name: m.name } }, [
    el("td", { class: "latin" }, [m.name]),
    el("td", { class: "num" }, [`${fmtNum(m.sample_rate / 1000, 1)} kHz`]),
    el("td", {}, [
      m.f0
        ? el("span", { class: "badge ok" }, [S("نعم", "Yes")])
        : el("span", { class: "badge info" }, [S("لا", "No")]),
    ]),
    el("td", { class: "latin" }, [m.version || "—"]),
    el("td", { class: "num" }, [fmtMB(m.size_mb)]),
    el("td", {}, [
      m.index_path
        ? el("span", { class: "badge ok" }, [S("مرفق", "Attached")])
        : el("span", { class: "muted" }, ["—"]),
    ]),
    el("td", {}, [
      m.info
        ? el("span", { class: "small dim" }, [m.info])
        : el("span", { class: "muted small" }, ["—"]),
    ]),
    el("td", {}, [actionsCell(m)]),
  ]);
}

function actionsCell(m) {
  const wrap = el("div", { class: "row tight", style: "flex-wrap:wrap" });

  const btnLoad = el("button", { class: "btn primary xs", type: "button" }, [
    icon("bolt", 13), S("تحميل إلى المحرك", "Load"),
  ]);
  btnLoad.addEventListener("click", async () => {
    setBusy(btnLoad, true, S("جارٍ التحميل…", "Loading…"));
    try {
      await post(`/models/${encodeURIComponent(m.name)}/load`);
      toast(S(`تم تحميل "${m.name}" إلى المحرك.`, `Loaded "${m.name}" into the engine.`), "ok");
      await refreshLoaded();
    } catch (err) {
      toast(err.message, "error", 10000);
    } finally { setBusy(btnLoad, false); }
  });

  const btnDetails = el("button", { class: "btn ghost xs", type: "button" }, [
    icon("eye", 13), S("تفاصيل", "Details"),
  ]);
  btnDetails.addEventListener("click", () => toggleDetails(m.name));

  const btnDownload = el("button", { class: "btn ghost xs", type: "button" }, [
    icon("download", 13), S("تنزيل", "Download"),
  ]);
  btnDownload.addEventListener("click", async () => {
    setBusy(btnDownload, true, S("جارٍ التنزيل…", "Downloading…"));
    try {
      const blob = await getBlob(`/models/${encodeURIComponent(m.name)}/download`);
      const url = URL.createObjectURL(blob);
      const a = el("a", { href: url, download: `${m.name}.pth` });
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      toast(S(`تم تنزيل "${m.name}".`, `Downloaded "${m.name}".`), "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally { setBusy(btnDownload, false); }
  });

  const btnIndex = el("button", {
    class: "btn ghost xs", type: "button",
    title: m.index_path
      ? S("استبدال فهرس FAISS المقترن", "Replace the attached FAISS index")
      : S("اقتران ملف فهرس FAISS (.index)", "Attach a FAISS index (.index) file"),
  }, [icon("db", 13), S("رفع فهرس", "Index")]);
  const indexInput = el("input", { type: "file", accept: ".index", class: "hidden", "aria-hidden": "true" });
  btnIndex.addEventListener("click", () => indexInput.click());
  indexInput.addEventListener("change", () => {
    const f = indexInput.files && indexInput.files[0];
    if (f) uploadIndexFile(m.name, f, btnIndex);
    indexInput.value = "";
  });
  wrap.append(indexInput);

  const btnDelete = el("button", { class: "btn danger xs", type: "button" }, [
    icon("trash", 13), S("حذف", "Delete"),
  ]);
  btnDelete.addEventListener("click", async () => {
    const ok = await confirmDialog({
      title: S("حذف النموذج", "Delete model"),
      message: S(
        `سيُحذف النموذج "${m.name}" نهائيًا من الخادم (مع فهرسه إن وُجد). هل أنت متأكد؟`,
        `Model "${m.name}" will be permanently deleted from the server (with its index if attached). Are you sure?`,
      ),
      confirmText: S("حذف نهائي", "Delete forever"),
      cancelText: S("إلغاء", "Cancel"),
      danger: true,
    });
    if (!ok) return;
    setBusy(btnDelete, true, S("جارٍ الحذف…", "Deleting…"));
    try {
      await del(`/models/${encodeURIComponent(m.name)}`);
      toast(S(`تم حذف "${m.name}".`, `Deleted "${m.name}".`), "ok");
      await Promise.allSettled([refreshList(), refreshLoaded()]);
    } catch (err) {
      toast(err.message, "error");
    } finally { setBusy(btnDelete, false); }
  });

  const btnForge = el("button", {
    class: "btn ghost xs", type: "button",
    title: S("تفعيل في البث اللحظي ودمج في VCClient Forge", "Activate in Realtime & import into Forge"),
  }, [icon("flame", 13), S("دمج مع Forge", "Integrate Forge")]);
  btnForge.addEventListener("click", async () => {
    setBusy(btnForge, true, S("جارٍ الدمج…", "Integrating…"));
    try {
      const res = await post("/model-hub/integrate", {
        model_name: m.name,
        activate_system: true,
        integrate_forge: true,
        activate_forge: true,
      });
      if (res?.started) {
        toast(
          S(`بدأ دمج "${m.name}" في النظام و Forge — تابع الشريط في متجر النماذج أو انتظر لحظات.`,
            `Started integrating "${m.name}" into System & Forge.`),
          "ok",
          { actionText: S("عرض التقدم", "View progress"), onAction: () => { location.href = "/modelhub"; } },
        );
      } else {
        toast(res?.message || S("توجد مهمة دمج نشطة حاليًا.", "An integration job is already running."), "warn");
      }
    } catch (err) {
      toast(err.message, "error", 9000);
    } finally { setBusy(btnForge, false); }
  });

  wrap.append(btnLoad, btnForge, btnDetails, btnDownload, btnIndex, btnDelete);
  return wrap;
}

function detailRow(m) {
  const cell = el("td", { colspan: "8", class: "hidden", dataset: { detailFor: m.name } }, []);
  return el("tr", {}, [cell]);
}

async function toggleDetails(name) {
  const cell = document.querySelector(`td[data-detail-for="${CSS.escape(name)}"]`);
  if (!cell) return;
  if (!cell.classList.contains("hidden")) {
    cell.classList.add("hidden");
    return;
  }
  cell.classList.remove("hidden");
  clear(cell);
  cell.append(el("div", { class: "loading-line" }, [el("span", { class: "spin" }), S("جارٍ جلب التفاصيل…", "Fetching details…")]));

  try {
    const info = await get(`/models/${encodeURIComponent(name)}`);
    clear(cell);
    const grid = el("div", {
      class: "kv-grid",
      style: "padding:12px 14px;background:var(--bg-3);border-radius:var(--r-md)",
    }, [
      kvRow(S("الاسم", "Name"), el("span", { class: "latin" }, [info.name || name])),
      kvRow(S("معدل العينة (SR)", "Sample rate (SR)"), info.sr ? el("span", { class: "latin" }, [`${fmtNum(info.sr / 1000, 1)} kHz`]) : "—"),
      kvRow(S("استخراج النغمة (f0)", "Pitch (f0)"),
        info.f0 === true ? el("span", { class: "badge ok" }, [S("مدعومة", "Supported")])
          : info.f0 === false ? el("span", { class: "badge info" }, [S("غير مدعومة", "Not supported")])
          : "—"),
      kvRow(S("الإصدار", "Version"), el("span", { class: "latin" }, [info.version || "—"])),
      kvRow(S("الحجم", "Size"), el("span", { class: "latin" }, [fmtMB(info.size_mb)])),
      kvRow(S("المعلومة الداخلية", "Internal info"), el("span", { class: "latin small" }, [info.info || "—"])),
      kvRow(S("الفهرس (index)", "Index (FAISS)"),
        info.index
          ? el("span", { class: "latin small" }, [info.index])
          : el("span", { class: "muted" }, [S("لا يوجد", "None")])),
      kvRow(S("مرجع فهرس داخل الملف", "Embedded index ref"),
        info.has_index_ref
          ? el("span", { class: "badge ok" }, [S("موجود", "Present")])
          : el("span", { class: "badge idle" }, [S("لا يوجد", "None")])),
      kvRow(S("محمّل في المحرك", "Loaded in engine"),
        info.engine_loaded
          ? el("span", { class: "badge ok" }, [S("نعم", "Yes")])
          : el("span", { class: "badge idle" }, [S("لا", "No")])),
      info.speakers && info.speakers.length
        ? kvRow(S("المتحدثون", "Speakers"), el("span", { class: "latin small" }, [info.speakers.join(", ")]))
        : null,
    ]);
    cell.append(grid);
  } catch (err) {
    clear(cell);
    cell.append(el("div", { class: "notice danger" }, [icon("alert", 16), err.message]));
  }
}

/* ------------------------------ البيانات الحية ------------------------------ */

const offSystem = bus.on("system", (system) => {
  renderLoaded(system?.loaded_model || null, system);
});
const offModels = bus.on("models.updated", () => {
  Promise.allSettled([refreshLoaded(), refreshList()]);
});

window.addEventListener("pagehide", () => {
  offSystem();
  offModels();
}, { once: true });

/* التحميل الأولي */
await Promise.allSettled([refreshLoaded(), refreshList()]);
