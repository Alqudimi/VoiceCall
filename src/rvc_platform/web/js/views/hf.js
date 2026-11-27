/* ============================================================
   hf.js — وحدة HuggingFace: إعداد كل أصول المشروع ورفعها
   ومزامنتها عبر كل بيئات التشغيل.
   - جرد الأصول (نماذج/بيانات/توثيق/أمثلة/إعدادات)
   - رفع ذرّي إلى HuggingFace مع محاكاة مسبقة (dry-run)
   - مزامنة عكسية (سحب) مع تسجيل النماذج وفك البيانات
   - توليد بطاقات النماذج والبيانات وبطاقة المشروع
   - أدلة البيئات الخمس (Colab/Kaggle/Ubuntu/Windows/macOS)
   - تقدم حي عبر SSE (hf.unit.job) مع استقصاء احتياطي
   ============================================================ */

import {
  get, post, el, icon, toast, fmtMB, fmtTime, setBusy, copyText,
  confirmDialog, liveData,
} from "../api.js";

const TABS = [
  { id: "assets", label: "الأصول المحلية" },
  { id: "push", label: "الرفع إلى HuggingFace" },
  { id: "pull", label: "المزامنة من HuggingFace" },
  { id: "cards", label: "البطاقات والتوثيق" },
  { id: "envs", label: "أدلة البيئات" },
];

const CAT_LABELS = {
  models: "النماذج", datasets: "مجموعات البيانات", docs: "التوثيقات",
  examples: "الأمثلة", configs: "الإعدادات",
};

export default {
  async mount(root) {
    root.replaceChildren(
      el("div", { class: "view-head" }, [el("h1", {}, ["وحدة HuggingFace"])]),
      el("p", { class: "view-sub" }, [
        "إعداد كل ما يخص المشروع على HuggingFace: جرد النماذج والبيانات والتوثيقات والأمثلة، توليد البطاقات المعيارية، رفعها بعملية ذرّية واحدة، ثم مزامنتها إلى كولاب وكاغل وأوبونتو وويندوز وماك بأوامر جاهزة.",
      ]),
    );

    const state = {
      status: null,
      scan: null,
      adapters: [],
      guideCache: {},
      activeTab: "assets",
      targets: new Set(["models", "datasets", "docs", "examples", "configs"]),
    };

    /* ---------------- status strip ---------------- */
    const strip = el("section", { class: "card", id: "hf-strip" });
    root.append(strip);

    /* ---------------- tab strip + panels ---------------- */
    const tabRow = el("div", { class: "kbd-row", role: "tablist", "aria-label": "أقسام وحدة HuggingFace", style: "flex-wrap:wrap;gap:6px" });
    root.append(tabRow);
    const panel = el("div", { id: "hf-panel" });
    root.append(panel);

    for (const tab of TABS) {
      const btn = el("button", {
        class: "btn btn-sm", type: "button", role: "tab",
        "aria-selected": String(tab.id === state.activeTab),
        dataset: { tab: tab.id },
      }, [tab.label]);
      btn.addEventListener("click", () => {
        state.activeTab = tab.id;
        for (const b of tabRow.children) {
          const on = b.dataset.tab === tab.id;
          b.classList.toggle("primary", on);
          b.setAttribute("aria-selected", String(on));
        }
        renderPanel();
      });
      tabRow.append(btn);
    }

    /* ---------------- jobs (live, bottom) ---------------- */
    const jobsCard = el("section", { class: "card", id: "hf-jobs" }, [
      el("h2", { class: "card-title" }, [
        icon("clock", 16), " سجل المهام",
        el("span", { class: "sub" }, ["تحديث حي"]),
      ]),
      el("div", { class: "table-wrap" }, [el("table", { class: "tbl", id: "hf-jobs-table" })]),
    ]);
    root.append(jobsCard);

    /* ================= helpers ================= */

    function renderStrip() {
      const s = state.status;
      if (!s) {
        strip.replaceChildren(el("div", { class: "loading-line" }, [
          el("span", { class: "spin" }), " جارٍ تحميل حالة الوحدة…"]));
        return;
      }
      const tokenBadge = el("span", {
        class: `badge ${s.token_configured ? "ok" : "warn"}`,
        title: "توكن HuggingFace (RVC_HF_TOKEN / HF_TOKEN)",
      }, [s.token_configured ? "التوكن: مضبوط" : "التوكن: غير مضبوط"]);
      const hubBadge = el("span", {
        class: `badge ${s.hub_library_available ? "ok" : "bad"}`,
      }, [s.hub_library_available ? "مكتبة hub: جاهزة" : "مكتبة hub: مفقودة"]);
      const envBadge = el("span", { class: "badge info" }, [
        `البيئة: ${envLabel(s.detected_env)}`,
      ]);
      const repoBadge = el("span", { class: "badge latin" }, [s.default_repo]);
      const verifyBtn = el("button", { class: "btn btn-sm", type: "button" }, [
        icon("key", 14), " فحص التوكن",
      ]);
      verifyBtn.addEventListener("click", async () => {
        setBusy(verifyBtn, true, "جارٍ الفحص…");
        try {
          const res = await post("/hf/unit/verify", {});
          if (res.ok) {
            toast(`الحساب: ${res.username} — صلاحية ${res.token_role || "غير معروفة"}`, "ok");
          } else {
            toast(res.reason || "فشل الفحص", "error");
          }
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(verifyBtn, false);
        }
      });
      strip.replaceChildren(
        el("h2", { class: "card-title" }, [icon("puzzle", 16), " حالة الوحدة"]),
        el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:8px" }, [
          tokenBadge, hubBadge, envBadge, repoBadge, verifyBtn,
        ]),
        el("p", { class: "hint", style: "margin:8px 0 0" }, [
          `مجلد النماذج: ${s.models_dir} · مجلد البيانات: ${s.datasets_dir} — ` +
          "التوكن لا يُخزَّن في الواجهة أبداً؛ يُقرأ من متغيرات البيئة على الخادم.",
        ]),
      );
    }

    function envLabel(id) {
      const found = state.adapters.find((a) => a.id === id);
      return found ? found.label_ar : id;
    }

    /* ================= tab: assets ================= */

    function renderAssets() {
      const scan = state.scan;
      const box = el("div", { class: "stack" });
      if (!scan) {
        box.append(el("div", { class: "loading-line" }, [
          el("span", { class: "spin" }), " جارٍ جرد الأصول…"]));
        return box;
      }
      const rescanBtn = el("button", { class: "btn btn-sm", type: "button" }, [
        icon("refresh", 14), " إعادة الفحص",
      ]);
      rescanBtn.addEventListener("click", async () => {
        setBusy(rescanBtn, true, "جارٍ الفحص…");
        try {
          state.scan = await post("/hf/unit/assets/scan", {});
          toast("اكتمل الجرد", "ok");
          renderPanel();
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(rescanBtn, false);
        }
      });

      const head = el("section", { class: "card" }, [
        el("h2", { class: "card-title" }, [icon("db", 16), " جرد الأصول القابلة للنشر"]),
        el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:6px" }, [
          rescanBtn,
          el("span", { class: "badge info" }, [
            `الإجمالي: ${fmtMB((scan.total_size_bytes || 0) / (1024 * 1024))}`,
          ]),
        ]),
      ]);
      box.append(head);

      for (const [cat, data] of Object.entries(scan.categories)) {
        const total = scan.totals[cat] || { count: 0, size_bytes: 0 };
        const on = state.targets.has(cat);
        const toggle = el("button", {
          class: `btn btn-sm ${on ? "primary" : ""}`,
          type: "button",
          title: "تضمين هذا الصنف في الرفع أو استثناؤه",
        }, [on ? "مشمول في الرفع ✓" : "مستثنى"]);
        toggle.addEventListener("click", () => {
          if (state.targets.has(cat)) state.targets.delete(cat);
          else state.targets.add(cat);
          renderPanel();
        });
        const card = el("section", { class: "card" }, [
          el("h2", { class: "card-title" }, [
            `${CAT_LABELS[cat]} — ${total.count} عنصر · ${fmtMB(total.size_bytes / (1024 * 1024))}`,
            " ",
            toggle,
          ]),
        ]);
        if (!total.count) {
          card.append(el("p", { class: "hint" }, [
            cat === "models" && "لا توجد نماذج في مجلد النماذج بعد — درّب نموذجاً أو نزّل النموذج الافتراضي أولاً.",
            cat === "datasets" && "لا توجد مجموعات بيانات — أضف مجلداً داخل data/raw باسم المتحدث.",
            cat === "docs" && "لا توجد ملفات توثيق في جذر المشروع.",
            cat === "examples" && "لا توجد أمثلة صوتية أو دفاتر — تُجمع تلقائياً من reports/ و notebooks/.",
            cat === "configs" && "لا توجد إعدادات — تُجمع من configs/ ووصفات best_settings.",
          ].filter(Boolean)));
        } else {
          const t = el("table", { class: "tbl" });
          t.append(el("thead", {}, [el("tr", {}, [
            el("th", {}, ["الاسم"]), el("th", {}, ["الحجم"]),
            el("th", {}, ["التفاصيل"]),
          ])]));
          const tb = el("tbody");
          for (const item of data.items.slice(0, 12)) {
            const details = [];
            if (cat === "models") {
              if (item.kind === "pth" || item.has_index !== undefined) {
                details.push(item.has_index ? "فهرس FAISS مقترن ✓" : "بدون فهرس");
                if (item.version) details.push(item.version);
                if (item.sample_rate) details.push(`${item.sample_rate / 1000}kHz`);
                if (item.f0) details.push("f0");
                if (item.is_default) details.push("النموذج الافتراضي");
              } else {
                details.push("فهرس مستقل");
              }
            }
            if (cat === "datasets") {
              details.push(`${item.files} ملف`, `${item.audio_files} صوتي`);
              if (item.extensions?.length) details.push(item.extensions.join(" "));
            }
            if (cat === "examples") details.push(item.kind === "notebook" ? "دفتر تشغيل" : "عينة صوتية");
            if (cat === "configs") details.push(item.kind === "recipe" ? "وصفة مضبوطة" : "إعداد");
            tb.append(el("tr", {}, [
              el("td", { class: "latin" }, [item.name]),
              el("td", { class: "latin" }, [fmtMB(item.size_bytes / (1024 * 1024))]),
              el("td", {}, [details.join(" · ") || "—"]),
            ]));
          }
          t.append(tb);
          card.append(el("div", { class: "table-wrap" }, [t]));
          if (data.items.length > 12) {
            card.append(el("p", { class: "hint" }, [`… و${data.items.length - 12} عنصر آخر يُرفع كاملين`]));
          }
        }
        box.append(card);
      }
      return box;
    }

    /* ================= tab: push ================= */

    function renderPush() {
      const box = el("div", { class: "stack" });
      const s = state.status;

      const repoInput = el("input", {
        class: "input latin", type: "text", id: "hf-push-repo",
        placeholder: "myuser/VoiceCall-assets", dir: "ltr",
        value: "", style: "max-width:320px", "aria-label": "معرّف المستودع",
      });
      const privateChk = el("input", { type: "checkbox", checked: true, id: "hf-push-private" });
      const shaChk = el("input", { type: "checkbox", id: "hf-push-sha" });
      const sepChk = el("input", { type: "checkbox", checked: true, id: "hf-push-sep" });

      const targetChips = el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:6px" });
      for (const cat of Object.keys(CAT_LABELS)) {
        const on = state.targets.has(cat);
        const chip = el("button", {
          class: `btn btn-sm ${on ? "primary" : ""}`, type: "button",
        }, [`${CAT_LABELS[cat]} ${on ? "✓" : ""}`]);
        chip.addEventListener("click", () => {
          if (state.targets.has(cat)) state.targets.delete(cat);
          else state.targets.add(cat);
          renderPanel();
        });
        targetChips.append(chip);
      }

      const dryBtn = el("button", { class: "btn", type: "button" }, [
        icon("search", 15), " محاكاة الرفع (بدون شبكة)",
      ]);
      const pushBtn = el("button", { class: "btn primary", type: "button" }, [
        icon("upload", 15), " رفع الآن",
      ]);
      const progressArea = el("div", { id: "hf-push-progress" });
      const planArea = el("div", { id: "hf-push-plan" });

      async function collectPayload() {
        const repo = repoInput.value.trim();
        if (!repo) {
          toast("أدخل معرّف المستودع بصيغة user/repo", "warn");
          repoInput.focus();
          return null;
        }
        if (!state.targets.size) {
          toast("اختر هدفاً واحداً على الأقل", "warn");
          return null;
        }
        return {
          repo_id: repo,
          targets: [...state.targets],
          private: privateChk.checked,
          checksums: shaChk.checked,
          separate_dataset_repo: sepChk.checked,
        };
      }

      dryBtn.addEventListener("click", async () => {
        const payload = await collectPayload();
        if (!payload) return;
        setBusy(dryBtn, true, "جارٍ بناء الخطة…");
        try {
          const res = await post("/hf/unit/push", { ...payload, dry_run: true });
          const job = res.job || {};
          const plan = job.result?.plan_preview || [];
          planArea.replaceChildren();
          const card = el("div", { class: "card nested" }, [
            el("h3", { class: "sub-title" }, [
              `خطة الرفع — ${job.total_files || plan.length} ملف · ${fmtMB((job.total_bytes || 0) / (1024 * 1024))}`,
            ]),
          ]);
          const repos = job.result?.repos || [];
          if (repos.length) {
            card.append(el("p", { class: "hint" }, [
              `المستودعات: ${repos.map((r) => `${r.repo_id} (${r.repo_type === "dataset" ? "بيانات" : "نماذج"} — ${r.files} ملف)`).join(" · ")}`,
            ]));
          }
          const t = el("table", { class: "tbl" });
          t.append(el("thead", {}, [el("tr", {}, [
            el("th", {}, ["المسار في المستودع"]), el("th", {}, ["الحجم"]),
          ])]));
          const tb = el("tbody");
          for (const f of plan) {
            tb.append(el("tr", {}, [
              el("td", { class: "latin" }, [f.path_in_repo]),
              el("td", { class: "latin" }, [fmtMB(f.size_bytes / (1024 * 1024))]),
            ]));
          }
          t.append(tb);
          card.append(el("div", { class: "table-wrap" }, [t]));
          planArea.append(card);
          planArea.scrollIntoView({ behavior: "smooth", block: "nearest" });
          toast(`المحاكاة جاهزة — ${job.total_files || plan.length} ملف`, "ok");
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(dryBtn, false);
        }
      });

      pushBtn.addEventListener("click", async () => {
        const payload = await collectPayload();
        if (!payload) return;
        if (!s?.token_configured) {
          toast("التوكن غير مضبوط على الخادم — اضبط RVC_HF_TOKEN أولاً (راجع تبويب البيئات)", "error");
          return;
        }
        const ok = await confirmDialog({
          title: "تأكيد الرفع إلى HuggingFace",
          message: `سيُرفع ما اختير من الأصول إلى «${payload.repo_id}» كعملية ذرّية واحدة` +
            `${payload.separate_dataset_repo ? " (والبيانات إلى مستودع -data منفصل)" : ""}. المتصفح لن ينتظر النهاية — تابع التقدم من سجل المهام بالأسفل.`,
          confirmText: "ابدأ الرفع",
        });
        if (!ok) return;
        setBusy(pushBtn, true, "جارٍ البدء…");
        try {
          const res = await post("/hf/unit/push", { ...payload, dry_run: false });
          if (!res.started) {
            toast(res.message || res.detail || "تعذّر بدء الرفع", "warn");
            return;
          }
          toast(`بدأت مهمة الرفع (${res.job.id.slice(0, 6)}…) — التقدم الحي بالأسفل`, "ok");
          focusJob(res.job.id);
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(pushBtn, false);
        }
      });

      box.append(
        el("section", { class: "card" }, [
          el("h2", { class: "card-title" }, [icon("upload", 16), " رفع الأصول إلى مستودعك"]),
          el("div", { class: "field" }, [
            el("label", { class: "lbl", for: "hf-push-repo" }, ["معرّف المستودع (user/repo)"]),
            repoInput,
            el("p", { class: "hint" }, [
              "يُنشأ المستودع تلقائياً إن لم يوجد — الافتراضي خاص. إن كتبت اسماً بدون مستخدم فسيُستكمل باسم حسابك.",
            ]),
          ]),
          el("div", { class: "field" }, [
            el("label", { class: "lbl" }, ["الأهداف المشمولة"]),
            targetChips,
          ]),
          el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:16px;margin-top:6px" }, [
            el("label", { class: "kbd-row", style: "gap:6px;cursor:pointer" }, [
              privateChk, " مستودع خاص (موصى به)"]),
            el("label", { class: "kbd-row", style: "gap:6px;cursor:pointer" }, [
              sepChk, " مستودع بيانات منفصل ‎-data"]),
            el("label", { class: "kbd-row", style: "gap:6px;cursor:pointer" }, [
              shaChk, " بصمات sha256 (أبطأ)"]),
          ]),
          el("div", { class: "kbd-row", style: "margin-top:12px;gap:8px" }, [dryBtn, pushBtn]),
          planArea,
          progressArea,
        ]),
      );
      return box;
    }

    /* ================= tab: pull ================= */

    function renderPull() {
      const box = el("div", { class: "stack" });
      const repoInput = el("input", {
        class: "input latin", type: "text", id: "hf-pull-repo",
        placeholder: "myuser/VoiceCall-assets", dir: "ltr", style: "max-width:320px",
        "aria-label": "معرّف المستودع للمزامنة",
      });
      const envSel = el("select", { class: "input", id: "hf-pull-env", "aria-label": "البيئة" });
      for (const a of state.adapters) {
        envSel.append(el("option", { value: a.id }, [
          a.label_ar + (a.detected ? " ← الحالية" : ""),
        ]));
      }
      const destInput = el("input", {
        class: "input latin", type: "text", id: "hf-pull-dest", placeholder: "افتراضي: جذر المشروع",
        dir: "ltr", style: "max-width:320px", "aria-label": "مجلد الوجهة",
      });
      const targetChips = el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:6px" });
      for (const cat of Object.keys(CAT_LABELS)) {
        const on = state.targets.has(cat);
        const chip = el("button", {
          class: `btn btn-sm ${on ? "primary" : ""}`, type: "button",
        }, [`${CAT_LABELS[cat]} ${on ? "✓" : ""}`]);
        chip.addEventListener("click", () => {
          if (state.targets.has(cat)) state.targets.delete(cat);
          else state.targets.add(cat);
          renderPanel();
        });
        targetChips.append(chip);
      }
      const pullBtn = el("button", { class: "btn primary", type: "button" }, [
        icon("download", 15), " مزامنة الآن",
      ]);
      pullBtn.addEventListener("click", async () => {
        const repo = repoInput.value.trim();
        if (!repo) { toast("أدخل معرّف المستودع user/repo", "warn"); repoInput.focus(); return; }
        if (!state.targets.size) { toast("اختر هدفاً واحداً على الأقل", "warn"); return; }
        setBusy(pullBtn, true, "جارٍ البدء…");
        try {
          const res = await post("/hf/unit/pull", {
            repo_id: repo, targets: [...state.targets],
            env: envSel.value || null,
            dest: destInput.value.trim() || null,
          });
          if (!res.started) {
            toast(res.message || res.detail || "تعذّر بدء المزامنة", "warn");
            return;
          }
          toast(`بدأت المزامنة (${res.job.id.slice(0, 6)}…) — التقدم الحي بالأسفل`, "ok");
          focusJob(res.job.id);
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(pullBtn, false);
        }
      });
      box.append(el("section", { class: "card" }, [
        el("h2", { class: "card-title" }, [icon("download", 16), " سحب الأصول من مستودع إلى هذه البيئة"]),
        el("div", { class: "field" }, [
          el("label", { class: "lbl", for: "hf-pull-repo" }, ["معرّف المستودع (user/repo)"]),
          repoInput,
        ]),
        el("div", { class: "kbd-row", style: "gap:12px;flex-wrap:wrap" }, [
          el("div", { class: "field", style: "margin:0" }, [
            el("label", { class: "lbl", for: "hf-pull-env" }, ["البيئة"]),
            envSel,
          ]),
          el("div", { class: "field", style: "margin:0" }, [
            el("label", { class: "lbl", for: "hf-pull-dest" }, ["مجلد الوجهة (اختياري)"]),
            destInput,
          ]),
        ]),
        el("div", { class: "field" }, [
          el("label", { class: "lbl" }, ["الأهداف"]),
          targetChips,
        ]),
        el("p", { class: "hint" }, [
          "المزامنة تنزّل الأنماط المطلوبة ثم: تُسجّل النماذج المسحوبة في سجل المنصة تلقائياً، وتُفكّ مجموعات البيانات إلى data/raw — لتشغيلها فوراً في التحويل والتدريب.",
        ]),
        el("div", { class: "kbd-row", style: "margin-top:8px" }, [pullBtn]),
      ]));
      return box;
    }

    /* ================= tab: cards ================= */

    function renderCards() {
      const box = el("div", { class: "stack" });
      const kindSel = el("select", { class: "input", id: "hf-card-kind", "aria-label": "نوع البطاقة" }, [
        el("option", { value: "model" }, ["بطاقة نموذج"]),
        el("option", { value: "dataset" }, ["بطاقة مجموعة بيانات"]),
        el("option", { value: "repo" }, ["بطاقة المشروع (README المستودع)"]),
      ]);
      const nameSel = el("select", { class: "input", id: "hf-card-name", "aria-label": "الاسم" });
      const genBtn = el("button", { class: "btn primary btn-sm", type: "button" }, [
        icon("book", 14), " توليد البطاقة",
      ]);
      const copyBtn = el("button", { class: "btn btn-sm", type: "button" }, [
        icon("copy", 14), " نسخ",
      ]);
      const pre = el("pre", {
        class: "log-viewer", style: "max-height:460px;direction:ltr;text-align:left",
      }, ["اختر نموذجاً أو مجموعة بيانات ثم اضغط «توليد البطاقة» — البطاقة تُرفع تلقائياً مع كل رفع."]);
      let currentText = "";

      function refreshNames() {
        nameSel.replaceChildren();
        const kind = kindSel.value;
        if (kind === "repo") {
          nameSel.append(el("option", { value: "README.md" }, ["README.md"]));
          nameSel.disabled = true;
          return;
        }
        nameSel.disabled = false;
        const items = kind === "model"
          ? (state.scan?.categories?.models?.items || []).filter((i) => i.kind !== "index" && !i.unpaired)
          : state.scan?.categories?.datasets?.items || [];
        if (!items.length) {
          nameSel.append(el("option", { value: "" }, [kind === "model" ? "لا توجد نماذج" : "لا توجد بيانات"]));
        }
        for (const item of items) {
          nameSel.append(el("option", { value: item.name }, [item.name]));
        }
      }
      kindSel.addEventListener("change", refreshNames);
      refreshNames();

      genBtn.addEventListener("click", async () => {
        const name = nameSel.value;
        if (kindSel.value !== "repo" && !name) {
          toast("لا يوجد عنصر لتوليد بطاقته", "warn");
          return;
        }
        setBusy(genBtn, true, "جارٍ التوليد…");
        try {
          const res = await post("/hf/unit/cards", { kind: kindSel.value, name });
          currentText = res.text || "";
          pre.textContent = currentText;
          toast("وُلّدت البطاقة", "ok");
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBusy(genBtn, false);
        }
      });
      copyBtn.addEventListener("click", async () => {
        if (!currentText) { toast("ولّد بطاقة أولاً", "warn"); return; }
        try { await copyText(currentText); toast("نُسخت البطاقة", "ok"); }
        catch { toast("تعذّر النسخ — انسخ يدوياً من الصندوق", "warn"); }
      });

      box.append(el("section", { class: "card" }, [
        el("h2", { class: "card-title" }, [icon("book", 16), " بطاقات HuggingFace المعيارية"]),
        el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:8px" }, [kindSel, nameSel, genBtn, copyBtn]),
        el("p", { class: "hint" }, [
          "كل بطاقة بصيغة YAML frontmatter الرسمية (language/license/tags/pipeline_tag) + توثيق عربي كامل: نظرة عامة، الاستخدام، المعاملات الموصى بها، القيود الأخلاقية، والترخيص.",
        ]),
        pre,
      ]));
      return box;
    }

    /* ================= tab: envs ================= */

    function codeBlock(text, copyTitle) {
      const pre = el("pre", {
        class: "log-viewer", style: "direction:ltr;text-align:left;white-space:pre-wrap",
      }, [text]);
      const btn = el("button", { class: "btn btn-sm", type: "button" }, [icon("copy", 13), " نسخ"]);
      btn.addEventListener("click", async () => {
        try { await copyText(text); toast(copyTitle || "نُسخ", "ok"); }
        catch { toast("تعذّر النسخ", "warn"); }
      });
      return el("div", { class: "stack", style: "gap:6px" }, [btn, pre]);
    }

    function renderEnvs() {
      const box = el("div", { class: "stack" });
      const row = el("div", { class: "kbd-row", style: "flex-wrap:wrap;gap:6px" });
      const guideBox = el("div", { class: "stack" });
      box.append(row, guideBox);

      async function showGuide(envId) {
        row.replaceChildren();
        for (const a of state.adapters) {
          const btn = el("button", {
            class: `btn btn-sm ${a.id === envId ? "primary" : ""}`, type: "button",
          }, [a.label_ar + (a.detected ? " ✓" : "")]);
          btn.addEventListener("click", () => showGuide(a.id));
          row.append(btn);
        }
        guideBox.replaceChildren(
          el("div", { class: "loading-line" }, [el("span", { class: "spin" }), " جارٍ تحميل الدليل…"]));
        let guide = state.guideCache[envId];
        if (!guide) {
          try {
            const repo = document.getElementById("hf-push-repo")?.value?.trim()
              || state.status?.default_repo || "";
            guide = await get(`/hf/unit/adapters/${envId}${repo ? `?repo_id=${encodeURIComponent(repo)}` : ""}`);
            state.guideCache[envId] = guide;
          } catch (err) {
            guideBox.replaceChildren(el("div", { class: "notice danger" }, [
              el("span", { class: "n-icon" }), el("p", {}, [err.message]),
            ]));
            return;
          }
        }

        const steps = el("ol", { class: "steps" });
        for (const [i, step] of (guide.token_setup || []).entries()) {
          steps.append(el("li", { class: "step" }, [
            el("span", { class: "step-num" }, [String(i + 1)]),
            el("div", {}, [el("p", { class: "small", style: "margin:0" }, [step])]),
          ]));
        }

        const notes = el("ul", { class: "steps", style: "list-style:none;padding:0" });
        for (const note of (guide.notes || [])) {
          notes.append(el("li", { class: "small muted", style: "margin:4px 0" }, ["· " + note]));
        }

        guideBox.replaceChildren(
          el("section", { class: "card" }, [
            el("h2", { class: "card-title" }, [
              guide.label_ar,
              guide.id === state.status?.detected_env
                ? el("span", { class: "badge ok", style: "margin-inline-start:8px" }, ["بيئتك الحالية"])
                : null,
            ]),
            el("dl", { class: "kv" }, [
              el("div", { class: "kv-row" }, [
                el("dt", {}, ["مسار المشروع"]), el("dd", { class: "latin" }, [guide.project_root])]),
              el("div", { class: "kv-row" }, [
                el("dt", {}, ["التخزين الدائم"]), el("dd", { class: "latin" }, [guide.persistent_root])]),
              el("div", { class: "kv-row" }, [
                el("dt", {}, ["الصدفة"]), el("dd", { class: "latin" }, [guide.shell])]),
              el("div", { class: "kv-row" }, [
                el("dt", {}, ["المعالج"]), el("dd", {}, [guide.gpu_note])]),
            ]),
            el("p", { class: "hint" }, [guide.persistence_hint]),
          ]),
          el("section", { class: "card" }, [
            el("h2", { class: "card-title" }, [icon("key", 15), " إعداد توكن HuggingFace"]),
            steps,
            codeBlock(guide.token_snippet, "نُسخ إعداد التوكن"),
          ]),
          el("section", { class: "card" }, [
            el("h2", { class: "card-title" }, [icon("puzzle", 15), " تثبيت المنصة"]),
            codeBlock(guide.install_cmd, "نُسخ أمر التثبيت"),
            el("p", { class: "hint" }, [`التحديث لاحقاً: ${guide.update_cmd}`]),
          ]),
          el("section", { class: "card" }, [
            el("h2", { class: "card-title" }, [icon("download", 15), " المزامنة من HuggingFace"]),
            codeBlock(guide.pull_snippet, "نُسخ أمر المزامنة"),
            el("p", { class: "hint" }, ["بديل بدون استنساخ المشروع — عبر huggingface_hub مباشرة:"]),
            codeBlock(guide.pull_snippet_hub, "نُسخ بديل المكتبة"),
            el("p", { class: "hint" }, ["التحقق بعد المزامنة:"]),
            codeBlock(guide.verify_snippet, "نُسخ أمر التحقق"),
          ]),
          el("section", { class: "card" }, [
            el("h2", { class: "card-title" }, [icon("info", 15), " ملاحظات خاصة بالبيئة"]),
            notes,
          ]),
        );
      }

      showGuide(state.status?.detected_env || "colab");
      return box;
    }

    /* ================= jobs table ================= */

    let jobs = [];

    function focusJob(jobId) {
      const row = document.querySelector(`tr[data-job="${jobId}"]`);
      if (row) row.scrollIntoView({ behavior: "smooth", block: "center" });
      else jobsCard.scrollIntoView({ behavior: "smooth", block: "center" });
    }

    function renderJobs() {
      const t = document.getElementById("hf-jobs-table");
      if (!t) return;
      t.replaceChildren();
      t.append(el("thead", {}, [el("tr", {}, [
        el("th", {}, ["النوع"]), el("th", {}, ["المستودع"]), el("th", {}, ["الحالة"]),
        el("th", {}, ["التقدم"]), el("th", {}, ["المرحلة"]), el("th", {}, ["الوقت"]),
      ])]));
      const tb = el("tbody");
      if (!jobs.length) {
        tb.append(el("tr", {}, [el("td", { colspan: "6", class: "muted" }, [
          "لا مهام بعد — ابدأ رفعاً أو مزامنة وسيظهر تقدمها هنا لحظياً.",
        ])]));
      }
      for (const job of jobs.slice(0, 12)) {
        const stateBadge = {
          done: "ok", error: "bad", running: "running", queued: "loading",
        }[job.state] || "info";
        const stateText = {
          done: "اكتملت", error: "فشلت", running: "تعمل", queued: "بالانتظار",
        }[job.state] || job.state;
        const pct = Math.round((job.progress || 0) * 100);
        const tr = el("tr", { dataset: { job: job.id } }, [
          el("td", {}, [job.kind === "push" ? "رفع ↑" : "مزامنة ↓"]),
          el("td", { class: "latin" }, [job.repo_id]),
          el("td", {}, [el("span", { class: `badge ${stateBadge}` }, [
            job.state === "error" ? "فشلت" : stateText,
          ])]),
          el("td", { class: "latin" }, [
            job.state === "done" ? "100%"
              : `${pct}%${job.total_files ? ` · ${job.total_files} ملف` : ""}`,
          ]),
          el("td", {}, [
            job.error
              ? el("span", { style: "color:var(--red)" }, [job.error.slice(0, 80)])
              : (job.phase || "—"),
          ]),
          el("td", { class: "latin" }, [fmtTime(job.created_at)]),
        ]);
        tb.append(tr);
      }
      t.append(tb);
    }

    function applyJobs(list) {
      jobs = list || [];
      renderJobs();
    }

    /* ================= panel router ================= */

    function renderPanel() {
      panel.replaceChildren();
      if (state.activeTab === "assets") panel.append(renderAssets());
      else if (state.activeTab === "push") panel.append(renderPush());
      else if (state.activeTab === "pull") panel.append(renderPull());
      else if (state.activeTab === "cards") panel.append(renderCards());
      else if (state.activeTab === "envs") panel.append(renderEnvs());
      // keep active tab highlighted
      for (const b of tabRow.children) {
        const on = b.dataset.tab === state.activeTab;
        b.classList.toggle("primary", on);
        b.setAttribute("aria-selected", String(on));
      }
    }

    /* ================= boot ================= */

    renderStrip();
    renderPanel();
    renderJobs();

    const cleaners = [];

    cleaners.push(liveData(
      "hf.unit.job",
      (data) => {
        if (Array.isArray(data)) { applyJobs(data); return; }
        // single job event — merge into the list
        const idx = jobs.findIndex((j) => j.id === data.id);
        if (idx >= 0) jobs[idx] = data;
        else jobs.unshift(data);
        applyJobs(jobs);
      },
      () => get("/hf/unit/jobs").then((r) => r.jobs),
      4000,
    ));

    (async () => {
      try {
        const [status, scan, adapters] = await Promise.all([
          get("/hf/unit/status"),
          get("/hf/unit/assets"),
          get("/hf/unit/adapters"),
        ]);
        state.status = status;
        state.scan = scan;
        state.adapters = adapters.adapters || [];
        renderStrip();
        renderPanel();
      } catch (err) {
        toast(err.message, "error");
      }
    })();

    return () => { for (const fn of cleaners) { try { fn(); } catch { /* noop */ } } };
  },
};
