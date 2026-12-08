/* ============================================================
   evaluate.js — مركز تقييم النماذج.
   Per-model quality report assembled from existing capabilities:
   - checkpoint inspection (/models/{name}) — layers, SR, version
   - FAISS index pairing state
   - applied optimizer settings + scores (/optimizer/models/{n}/applied)
   - best-known params from experiment memory (/optimizer/memory/best)
   - reference profiles + reliability (/optimizer/profiles)
   - one-glance comparison table: defaults vs applied vs best-known
   ============================================================ */

import {
  get, el, icon, toast, fmtNum, fmtTime, fmtMB, setBusy,
} from "../api.js";

export default {
  async mount(root) {
    root.replaceChildren(
      el("div", { class: "view-head" }, [
        el("h1", {}, ["تقييم النماذج"]),
      ]),
      el("p", { class: "view-sub" }, [
        "بطاقة جودة موحّدة لكل نموذج: بنية checkpoint، اقتران فهرس FAISS، إعدادات المحسّن المطبّقة، أفضل معاملات معروفة من ذاكرة التجارب، وموثوقية البصمة المرجعية.",
      ]),
    );

    /* ---------------- model selector ---------------- */
    const selCard = el("section", { class: "card" });
    const select = el("select", { class: "input", id: "ev-model", "aria-label": "اختيار النموذج" });
    selCard.append(
      el("h2", { class: "card-title" }, ["اختر نموذجاً"]),
      el("div", { class: "kbd-row" }, [
        select,
        el("button", { class: "btn primary btn-sm", type: "button", id: "ev-load" }, [
          icon("target", 14), " توليد التقرير",
        ]),
      ]),
    );
    root.append(selCard);

    /* ---------------- report area ---------------- */
    const report = el("div", { id: "ev-report" });
    root.append(report);

    let models = [];

    async function loadModels(preselect) {
      try {
        models = await get("/models");
      } catch (err) {
        toast(err.message, "error");
        models = [];
      }
      select.replaceChildren();
      if (!models.length) {
        select.append(el("option", { value: "" }, ["لا توجد نماذج مسجّلة"]));
        return;
      }
      for (const m of models) {
        select.append(el("option", { value: m.name }, [
          `${m.name} — ${m.sample_rate / 1000}kHz ${m.version}${m.f0 ? " · f0" : ""}`,
        ]));
      }
      if (preselect && models.some((m) => m.name === preselect)) select.value = preselect;
    }

    function kvRow(list, key, value, good = null) {
      const dd = el("dd", {}, [value]);
      if (good === true) dd.style.color = "var(--emerald)";
      if (good === false) dd.style.color = "var(--red)";
      list.append(el("div", { class: "kv-row" }, [el("dt", {}, [key]), dd]));
    }

    async function buildReport(name) {
      report.replaceChildren(
        el("div", { class: "loading-line" }, [el("span", { class: "spin" }), "جارٍ تجميع التقرير…"]));

      const [info, applied, best, profiles] = await Promise.all([
        get(`/models/${encodeURIComponent(name)}`).catch(() => null),
        get(`/optimizer/models/${encodeURIComponent(name)}/applied`).catch(() => null),
        get(`/optimizer/memory/best?model_name=${encodeURIComponent(name)}`).catch(() => null),
        get(`/optimizer/profiles?model_name=${encodeURIComponent(name)}`).catch(() => null),
      ]);

      report.replaceChildren();

      /* ---- header ---- */
      const head = el("section", { class: "card" }, [
        el("h2", { class: "card-title" }, [name]),
      ]);
      report.append(head);

      if (!info) {
        head.append(el("div", { class: "notice danger" }, [
          el("span", { class: "n-icon" }),
          el("p", {}, ["تعذّر فحص هذا النموذج — قد يكون الملف تالفاً."]),
        ]));
        return;
      }

      /* ---- checkpoint card ---- */
      const ckptList = el("dl", { class: "kv" });
      kvRow(ckptList, "معدل العينة", `${(info.sample_rate || info.sr || 0) / 1000} kHz`);
      kvRow(ckptList, "إصدار البنية", info.version || "—");
      kvRow(ckptList, "دعم النغمة (f0)", info.f0 ? "نعم" : "لا", info.f0);
      kvRow(ckptList, "حجم الملف", fmtMB(info.size_mb));
      if (info.layers) kvRow(ckptList, "عدد الطبقات (Synthesizer)", String(info.layers));
      if (info.hidden_channels) kvRow(ckptList, "قنوات مخفية", String(info.hidden_channels));
      const hasIndex = Boolean(info.index);
      kvRow(ckptList, "فهرس FAISS مقترن", hasIndex ? "مقترن ✓ (استرجاع الهوية أقوى)" : "غير مقترن — ارفع ملف .index من تبويب النماذج", hasIndex ? true : null);
      head.append(ckptList);

      /* ---- scores grid ---- */
      const grid = el("div", { class: "kv-grid cols-2" });
      report.append(grid);

      /* ---- optimizer applied card ---- */
      const appliedBox = el("div", { class: "card nested" }, [el("h3", { class: "sub-title" }, ["إعدادات المحسّن المطبّقة"])]);
      grid.append(appliedBox);
      const ap = applied?.applied;
      if (ap && ap.settings) {
        const chips = el("div", { style: "display:flex;flex-wrap:wrap;gap:6px;margin:6px 0" });
        for (const [k, v] of Object.entries(ap.settings)) {
          chips.append(el("span", { class: "badge latin" }, [`${k}=${v}`]));
        }
        appliedBox.append(chips);
        if (ap.applied_at) appliedBox.append(el("p", { class: "hint" }, [`طُبّقت: ${fmtTime(ap.applied_at)}`]));
        if (ap.scores) {
          appliedBox.append(el("p", { class: "hint" }, [
            `درجات وقت التطبيق — مركّب: ${fmtNum(ap.scores.composite ?? 0, 4)}`,
          ]));
        }
        if (ap.previous) {
          appliedBox.append(el("p", { class: "hint" }, ["توجد إعدادات سابقة قابلة للاسترجاع من تبويب التحويل (زر الاستعادة)."]));
        }
      } else {
        appliedBox.append(el("p", { class: "hint" }, [
          "لم تُطبّق إعدادات محسّن على هذا النموذج بعد — شغّل جلسة تحسين ثم اضغط «تطبيق الأفضل».",
        ]));
      }

      /* ---- best known card ---- */
      const bestBox = el("div", { class: "card nested" }, [el("h3", { class: "sub-title" }, ["أفضل معاملات معروفة (الذاكرة)"])]);
      grid.append(bestBox);
      const bk = best?.best_known;
      if (bk && bk.params) {
        const chips = el("div", { style: "display:flex;flex-wrap:wrap;gap:6px;margin:6px 0" });
        for (const [k, v] of Object.entries(bk.params)) {
          chips.append(el("span", { class: "badge latin" }, [`${k}=${v}`]));
        }
        bestBox.append(chips);
        if (bk.composite != null) {
          bestBox.append(el("p", { class: "hint" }, [
            `أفضل مركّب مُقاس عبر كل الجلسات: ${fmtNum(bk.composite, 4)} — تُستخدم كنقطة بدء دافئة تلقائياً.`,
          ]));
        }
      } else {
        bestBox.append(el("p", { class: "hint" }, [
          "لا توجد تجارب محفوظة لهذا النموذج في ذاكرة المحسّن بعد.",
        ]));
      }

      /* ---- reference profiles card ---- */
      const profilesBox = el("div", { class: "card nested" }, [el("h3", { class: "sub-title" }, ["البصمات المرجعية"])]);
      grid.append(profilesBox);
      const profilesList = profiles?.profiles || [];
      if (profilesList.length) {
        const t = el("table", { class: "table" });
        t.append(el("thead", {}, [el("tr", {}, [
          el("th", {}, ["البروفايل"]), el("th", {}, ["الموثوقية"]), el("th", {}, ["عدد العينات"]),
        ])]));
        const tb = el("tbody");
        for (const p of profilesList) {
          const rel = p.reliability || {};
          const relText = rel.level || rel.grade || "—";
          tb.append(el("tr", {}, [
            el("td", {}, [p.name || "default"]),
            el("td", {}, [String(relText)]),
            el("td", { class: "latin" }, [String(p.n_samples ?? rel.n_samples ?? "—")]),
          ]));
        }
        t.append(tb);
        profilesBox.append(t);
        profilesBox.append(el("p", { class: "hint" }, [
          "الموثوقية العالية تعني بصمة متحدث أقوى → درجات تشابه أدق في المحسّن.",
        ]));
      } else {
        profilesBox.append(el("p", { class: "hint" }, [
          "لا توجد بصمات مرجعية — ارفع عينات مرجعية من تبويب التحسين الذكي لتحسين دقة التقييم.",
        ]));
      }

      /* ---- comparison table ---- */
      const compCard = el("section", { class: "card" }, [
        el("h2", { class: "card-title" }, ["مقارنة سريعة: الافتراضي مقابل المحسّن مقابل الأفضل المعروف"]),
      ]);
      const comp = el("table", { class: "table" });
      comp.append(el("thead", {}, [el("tr", {}, [
        el("th", {}, ["المعامل"]), el("th", {}, ["افتراضي الخادم"]),
        el("th", {}, ["المطبّق (المحسّن)"]), el("th", {}, ["الأفضل المعروف"]),
      ])]));
      const cb = el("tbody");
      let defaults = {};
      try { defaults = (await get("/convert/settings")).defaults || {}; } catch { /* noop */ }
      const rows = [
        ["f0_method", defaults.f0_method, ap?.settings?.f0_method, bk?.params?.f0_method],
        ["index_rate", defaults.index_rate, ap?.settings?.index_rate, bk?.params?.index_rate],
        ["rms_mix_rate", defaults.rms_mix_rate, ap?.settings?.rms_mix_rate, bk?.params?.rms_mix_rate],
        ["protect", defaults.protect, ap?.settings?.protect, bk?.params?.protect],
        ["filter_radius", defaults.filter_radius, ap?.settings?.filter_radius, bk?.params?.filter_radius],
        ["pitch_shift", defaults.pitch_shift, ap?.settings?.pitch_shift, bk?.params?.pitch_shift],
      ];
      for (const [label, d, a, b] of rows) {
        const fmt = (v) => (v === undefined || v === null ? "—" : String(v));
        const row = el("tr", {}, [
          el("td", { class: "latin" }, [label]),
          el("td", { class: "latin" }, [fmt(d)]),
          el("td", { class: "latin" }, [fmt(a)]),
          el("td", { class: "latin" }, [fmt(b)]),
        ]);
        // highlight when applied/best differ from defaults
        if (a !== undefined && String(a) !== String(d)) row.children[1].style.color = "var(--muted)";
        if (b !== undefined && String(b) !== String(d)) row.children[3].style.color = "var(--amber-2)";
        cb.append(row);
      }
      comp.append(cb);
      compCard.append(comp);
      report.append(compCard);
    }

    document.getElementById("ev-load").addEventListener("click", () => {
      const name = select.value;
      if (!name) { toast("اختر نموذجاً أولاً", "warn"); return; }
      const btn = document.getElementById("ev-load");
      setBusy(btn, true, "جارٍ التجميع…");
      buildReport(name).catch((err) => toast(err.message, "error")).finally(() => setBusy(btn, false));
    });

    /* preselect the loaded model when available */
    await loadModels();
    try {
      const system = await get("/system");
      const loaded = system?.loaded_model?.name;
      if (loaded && models.some((m) => m.name === loaded)) {
        select.value = loaded;
        buildReport(loaded).catch(() => { /* report shows its own errors */ });
      }
    } catch { /* chips already signal connection issues */ }

    return () => { /* one-shot; nothing to clean */ };
  },
};
