/* ============================================================
   sessions.js — متصفح جلسات المحسّن وذاكرة التجارب.
   Surfaces previously-unwired backend capabilities:
   - GET /optimizer/sessions       — persisted session list + drill-down
   - GET /optimizer/memory/*       — cross-session experiment memory
   - GET /optimizer/preferences    — blind A/B preference learning state
   ============================================================ */

import {
  get, del, el, icon, toast, confirmDialog, fmtNum, fmtTime, fmtRelative,
  fmtDuration, audioUrl, setBusy,
} from "../api.js";

const PHASE_AR = {
  idle: "خامل", baseline: "خط الأساس", exploration: "استكشاف",
  optimization: "تحسين", fine_tuning: "ضبط دقيق", validation: "تحقق",
  robustness: "استقرارية", final_selection: "اختيار نهائي",
  completed: "اكتملت", stopped: "أُوقفت", failed: "فشلت", paused: "متوقفة مؤقتاً",
};

export default {
  async mount(root) {
    root.replaceChildren(
      el("div", { class: "view-head" }, [
        el("h1", {}, ["الجلسات والذاكرة"]),
        el("div", { class: "vh-actions" }, [
          el("button", { class: "btn ghost btn-sm", type: "button", id: "s-refresh" },
            [icon("refresh", 14), " تحديث"]),
        ]),
      ]),
      el("p", { class: "view-sub" }, [
        "كل جلسات التحسين الذكي محفوظة على القرص بعد كل تجربة — تصفّحها هنا، واستعرض ذاكرة التجارب الدائمة التي تتعلّم منها المحسّن عبر الجلسات.",
      ]),
    );

    /* ---------------- sessions table ---------------- */
    const sessionsCard = el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["جلسات التحسين الذكي"])]);
    const searchInput = el("input", {
      type: "search", class: "input", placeholder: "ابحث باسم النموذج أو الجلسة…",
      "aria-label": "بحث في الجلسات", style: "max-width:280px;margin-bottom:10px",
    });
    const table = el("table", { class: "table" });
    const emptyBox = el("div", { class: "empty-state" }, [
      el("span", { class: "es-icon" }, [icon("brain", 34)]),
      el("span", { class: "es-title" }, ["لا توجد جلسات محفوظة"]),
      el("span", { class: "es-hint" }, ["شغّل جلسة تحسين من تبويب «التحسين الذكي» ثم ارجع هنا لتصفح نتائجها."]),
    ]);
    sessionsCard.append(searchInput, table, emptyBox);
    root.append(sessionsCard);

    /* ---------------- drill-down ---------------- */
    const detailCard = el("section", { class: "card", id: "s-detail", style: "display:none" });
    root.append(detailCard);

    let allSessions = [];
    let currentDetail = null;

    function renderTable() {
      const q = (searchInput.value || "").trim().toLowerCase();
      const rows = q
        ? allSessions.filter((s) =>
            (s.model || "").toLowerCase().includes(q) || (s.session_id || "").toLowerCase().includes(q))
        : allSessions;
      emptyBox.style.display = rows.length ? "none" : "";
      table.replaceChildren();
      if (!rows.length) return;
      table.append(el("thead", {}, [el("tr", {}, [
        el("th", {}, ["النموذج"]), el("th", {}, ["الطور"]), el("th", {}, ["الوضع"]),
        el("th", {}, ["التجارب"]), el("th", {}, ["أفضل مركّب"]),
        el("th", {}, ["آخر نشاط"]), el("th", {}, ["إجراءات"]),
      ])]));
      const body = el("tbody");
      for (const s of rows) {
        body.append(el("tr", { dataset: { sid: s.session_id } }, [
          el("td", {}, [s.model || "—"]),
          el("td", {}, [
            el("span", { class: `badge ${s.phase === "completed" ? "ok" : s.phase === "failed" ? "bad" : ""}` },
              [PHASE_AR[s.phase] || s.phase || "—"]),
          ]),
          el("td", { class: "latin" }, [s.mode || "—"]),
          el("td", { class: "latin" }, [`${s.n_trials ?? 0}/${s.max_trials ?? "—"}`]),
          el("td", { class: "latin" }, [s.best_composite != null ? fmtNum(s.best_composite, 4) : "—"]),
          el("td", { title: s.updated_at ? fmtTime(s.updated_at) : "" }, [s.updated_at ? fmtRelative(s.updated_at) : "—"]),
          el("td", {}, [
            el("button", {
              class: "btn ghost btn-sm", type: "button",
              onclick: () => openDetail(s.session_id),
            }, ["استعراض"]),
          ]),
        ]));
      }
      table.append(body);
    }

    async function openDetail(sessionId) {
      detailCard.style.display = "";
      detailCard.replaceChildren(el("h2", { class: "card-title" }, ["جارٍ تحميل تفاصيل الجلسة…"]));
      try {
        const results = await get(`/optimizer/results?session_id=${encodeURIComponent(sessionId)}`);
        currentDetail = sessionId;
        renderDetail(sessionId, results);
      } catch (err) {
        detailCard.replaceChildren(
          el("div", { class: "notice danger" }, [
            el("span", { class: "n-icon" }),
            el("p", {}, [`تعذّر تحميل النتائج: ${err.message}`]),
          ]));
      }
    }

    function axisTiles(axes) {
      const box = el("div", { class: "tile-row" });
      if (!axes) return box;
      const AR = {
        speaker_similarity: "تشابه الهوية", timbre: "الطابع", pitch_consistency: "ثبات النغمة",
        naturalness: "الطبيعية", clarity: "الوضوح", artifact: "خلوّها من العيوب",
        prosody: "الإيقاع", content: "المحتوى", audio_quality: "جودة الصوت",
      };
      for (const [key, value] of Object.entries(axes)) {
        box.append(el("div", { class: "tile" }, [
          el("span", { class: "t-val latin" }, [fmtNum(value, 3)]),
          el("span", { class: "t-label" }, [AR[key] || key]),
        ]));
      }
      return box;
    }

    function audioRow(label, url) {
      return el("div", { style: "margin:8px 0" }, [
        el("div", { class: "hint", style: "margin-bottom:4px" }, [label]),
        el("audio", { controls: true, preload: "none", src: url, style: "width:100%;height:36px" }),
      ]);
    }

    function renderDetail(sessionId, r) {
      detailCard.replaceChildren();
      const head = el("div", { class: "view-head" }, [
        el("h2", { class: "card-title" }, [
          `جلسة ${(r.session_id || sessionId || "").slice(0, 14)}… — ${r.model || ""}`,
        ]),
        el("div", { class: "vh-actions" }, [
          el("button", {
            class: "btn ghost btn-sm", type: "button",
            onclick: () => exportReport(sessionId),
          }, [icon("download", 13), " تقرير JSON"]),
          el("button", {
            class: "btn ghost btn-sm", type: "button",
            onclick: () => { detailCard.style.display = "none"; },
          }, [icon("x", 13), " إغلاق"]),
        ]),
      ]);
      detailCard.append(head);

      if (r.best) {
        detailCard.append(el("h3", { class: "sub-title" }, ["أفضل نتيجة (استراتيجية متوازنة)"]));
        detailCard.append(axisTiles(r.best.axes));
        const params = r.best.params || {};
        const chips = el("div", { class: "chips-row", style: "margin:10px 0;flex-wrap:wrap;display:flex;gap:6px" });
        for (const [k, v] of Object.entries(params)) {
          chips.append(el("span", { class: "badge latin" }, [`${k}=${v}`]));
        }
        detailCard.append(chips);
      }

      const listenBox = el("div", { class: "kv-grid cols-2" });
      listenBox.append(
        el("div", { class: "card nested" }, [
          el("h3", { class: "sub-title" }, ["خط الأساس مقابل الأفضل — استماع"]),
          audioRow("الأصل (مدخل البحث)",
            audioUrl(`/optimizer/results/audio?session_id=${encodeURIComponent(sessionId)}&name=input_segment`)),
          audioRow("خط الأساس",
            audioUrl(`/optimizer/results/audio?session_id=${encodeURIComponent(sessionId)}&name=baseline`)),
        ]),
        el("div", { class: "card nested" }, [
          el("h3", { class: "sub-title" }, ["الأفضل"]),
          audioRow("النتيجة المثلى",
            audioUrl(`/optimizer/results/audio?session_id=${encodeURIComponent(sessionId)}&name=best`)),
          r.n_cache_replays != null
            ? el("p", { class: "hint" }, [`إعادة تشغيل من كاش الذاكرة: ${r.n_cache_replays} تجربة`])
            : null,
        ]),
      );
      detailBoxAppend(listenBox);

      function detailBoxAppend(node) { detailCard.append(node); }

      /* validation table */
      if (Array.isArray(r.validation) && r.validation.length) {
        const vt = el("table", { class: "table" });
        vt.append(el("thead", {}, [el("tr", {}, [
          el("th", {}, ["المرشّح"]), el("th", {}, ["المركّب"]),
          el("th", {}, ["التغير مقابل البحث"]), el("th", {}, ["ملاحظة"]),
        ])]));
        const vb = el("tbody");
        for (const v of r.validation) {
          vb.append(el("tr", {}, [
            el("td", { class: "latin" }, [String(v.number ?? "—")]),
            el("td", { class: "latin" }, [fmtNum(v.composite ?? 0, 4)]),
            el("td", { class: "latin" }, [
              v.drop != null ? `${v.drop > 0 ? "▼" : "▲"} ${fmtNum(Math.abs(v.drop), 4)}` : "—",
            ]),
            el("td", {}, [v.drop != null && v.drop < -0.02 ? "مؤشر إفراط في التلاؤم" : "مستقر"]),
          ]));
        }
        vt.append(vb);
        detailCard.append(el("h3", { class: "sub-title" }, ["التحقق على بيانات محجوزة"]));
        detailCard.append(vt);
      }
    }

    async function exportReport(sessionId) {
      try {
        const report = await get(`/optimizer/report?session_id=${encodeURIComponent(sessionId)}`);
        const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
        const a = el("a", { href: URL.createObjectURL(blob), download: `optimizer-report-${sessionId}.json` });
        document.body.append(a); a.click(); a.remove();
        toast("تم تنزيل التقرير", "ok");
      } catch (err) { toast(err.message, "error"); }
    }

    /* ---------------- memory ---------------- */
    const memCard = el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["ذاكرة التجارب الدائمة"])]);
    root.append(memCard);

    async function renderMemory() {
      memCard.replaceChildren(el("h2", { class: "card-title" }, ["ذاكرة التجارب الدائمة"]));
      try {
        const [stats, sessions, models] = await Promise.all([
          get("/optimizer/memory/stats").catch(() => null),
          get("/optimizer/memory/sessions").catch(() => ({ sessions: [] })),
          get("/models").catch(() => []),
        ]);

        if (stats) {
          const tiles = el("div", { class: "tile-row", style: "margin-bottom:12px" });
          const entries = Object.entries(stats).filter(([, v]) => typeof v === "number" || typeof v === "string");
          for (const [key, value] of entries.slice(0, 6)) {
            tiles.append(el("div", { class: "tile" }, [
              el("span", { class: "t-val latin" }, [String(value)]),
              el("span", { class: "t-label latin" }, [key]),
            ]));
          }
          memCard.append(tiles);
        }

        /* per-model best known params */
        const modelNames = (Array.isArray(models) ? models : []).map((m) => m.name).slice(0, 12);
        if (modelNames.length) {
          const grid = el("div", { class: "kv-grid cols-2" });
          for (const name of modelNames) {
            const box = el("div", { class: "card nested" }, [
              el("h3", { class: "sub-title" }, [`${name} — أفضل معاملات معروفة`]),
              el("p", { class: "hint" }, ["جارٍ الفحص…"]),
            ]);
            grid.append(box);
            get(`/optimizer/memory/best?model_name=${encodeURIComponent(name)}`)
              .then((res) => {
                box.replaceChildren(el("h3", { class: "sub-title" }, [`${name} — أفضل معاملات معروفة`]));
                const best = res?.best_known;
                if (!best || !best.params) {
                  box.append(el("p", { class: "hint" }, ["لا توجد تجارب ناجحة محفوظة لهذا النموذج بعد."]));
                  return;
                }
                const chips = el("div", { style: "display:flex;flex-wrap:wrap;gap:6px" });
                for (const [k, v] of Object.entries(best.params)) {
                  chips.append(el("span", { class: "badge latin" }, [`${k}=${v}`]));
                }
                box.append(chips);
                if (best.composite != null) {
                  box.append(el("p", { class: "hint" }, [
                    `أفضل مركّب مُقاس: ${fmtNum(best.composite, 4)} — تُستخدم كنقطة بدء دافئة للجلسات القادمة.`,
                  ]));
                }
              })
              .catch(() => {
                box.replaceChildren(el("h3", { class: "sub-title" }, [name]),
                  el("p", { class: "hint" }, ["غير متاح."]));
              });
          }
          memCard.append(grid);
        }

        const memSessions = sessions?.sessions || [];
        if (memSessions.length) {
          const t = el("table", { class: "table", style: "margin-top:10px" });
          t.append(el("thead", {}, [el("tr", {}, [
            el("th", {}, ["الجلسة"]), el("th", {}, ["النموذج"]),
            el("th", {}, ["التجارب"]), el("th", {}, ["التاريخ"]),
          ])]));
          const tb = el("tbody");
          for (const s of memSessions.slice(0, 15)) {
            tb.append(el("tr", {}, [
              el("td", { class: "latin" }, [String(s.session_id || s.session || "—").slice(0, 16)]),
              el("td", {}, [s.model || "—"]),
              el("td", { class: "latin" }, [String(s.n_trials ?? s.trials ?? "—")]),
              el("td", {}, [s.updated_at || s.ts ? fmtRelative(s.updated_at || s.ts) : "—"]),
            ]));
          }
          t.append(tb);
          memCard.append(el("h3", { class: "sub-title" }, ["ملخص الجلسات في الذاكرة"]));
          memCard.append(t);
        }
      } catch {
        memCard.append(el("p", { class: "hint" }, ["تعذّر جلب حالة الذاكرة."]));
      }
    }

    /* ---------------- preferences ---------------- */
    const prefCard = el("section", { class: "card" }, [el("h2", { class: "card-title" }, ["تعلّم التفضيلات (A/B الأعمى)"])]);
    root.append(prefCard);

    async function renderPreferences() {
      try {
        const models = await get("/models").catch(() => []);
        const names = (Array.isArray(models) ? models : []).map((m) => m.name);
        if (!names.length) {
          prefCard.append(el("p", { class: "hint" }, ["سجلّ تفضيلاتك الاستماعية يظهر هنا بعد أول اختبار A/B أعمى داخل التحسين الذكي."]));
          return;
        }
        const grid = el("div", { class: "kv-grid cols-2" });
        await Promise.all(names.slice(0, 6).map(async (name) => {
          const box = el("div", { class: "card nested" }, [
            el("h3", { class: "sub-title" }, [name]),
            el("p", { class: "hint" }, ["جارٍ الفحص…"]),
          ]);
          grid.append(box);
          try {
            const pref = await get(`/optimizer/preferences?model_name=${encodeURIComponent(name)}`);
            box.replaceChildren(el("h3", { class: "sub-title" }, [name]));
            const n = pref?.n_preferences ?? 0;
            if (!n) {
              box.append(el("p", { class: "hint" }, ["لا تفضيلات مسجّلة بعد."]));
              return;
            }
            box.append(el("p", { class: "hint" }, [`عدد التفضيلات المسجّلة: ${n}`]));
            const views = pref?.parameter_views || {};
            const t = el("table", { class: "table" });
            t.append(el("thead", {}, [el("tr", {}, [el("th", {}, ["المعامل"]), el("th", {}, ["المتوسط المفضّل"]), el("th", {}, ["عدّة"])])]));
            const tb = el("tbody");
            for (const [param, view] of Object.entries(views)) {
              tb.append(el("tr", {}, [
                el("td", { class: "latin" }, [param]),
                el("td", { class: "latin" }, [view.preferred_mean != null ? fmtNum(view.preferred_mean, 3) : "—"]),
                el("td", { class: "latin" }, [String(view.n ?? "—")]),
              ]));
            }
            t.append(tb);
            box.append(t);
          } catch {
            box.replaceChildren(el("h3", { class: "sub-title" }, [name]),
              el("p", { class: "hint" }, ["غير متاح."]));
          }
        }));
        prefCard.append(grid);
      } catch {
        prefCard.append(el("p", { class: "hint" }, ["تعذّر جلب التفضيلات."]));
      }
    }

    /* ---------------- load ---------------- */
    async function loadAll() {
      try {
        const data = await get("/optimizer/sessions");
        allSessions = (data?.sessions || []).slice().sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
        renderTable();
      } catch (err) {
        toast(err.message, "error");
      }
    }

    searchInput.addEventListener("input", renderTable);
    document.getElementById("s-refresh").addEventListener("click", async (ev) => {
      setBusy(ev.currentTarget, true, "جارٍ التحديث…");
      await Promise.all([loadAll(), renderMemory(), renderPreferences()]);
      setBusy(ev.currentTarget, false);
      toast("تم التحديث", "ok");
    });

    await Promise.all([loadAll(), renderMemory(), renderPreferences()]);
    return () => { /* one-shot data; nothing to clean */ };
  },
};
