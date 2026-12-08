/* ============================================================
   guide.js — دليل الاستخدام (صفحة مستقلة MPA)
   ------------------------------------------------------------
   - محتوى ثنائي اللغة بالكامل بدون أي استدعاءات API
   - بطاقة بداية سريعة (٦ خطوات) + شرح كل صفحة من المنصة
   - اختصارات لوحة المفاتيح (#shortcuts) + مفاهيم RVC
   - نصائح الجودة وحل المشكلات الشائعة
   ============================================================ */

import { S } from "../core/i18n.js";
import { initShell } from "../core/shell.js";
import { el, icon, qs } from "../core/dom.js";

const root = initShell();

/* ------------------------------ بناء الهيكل ------------------------------ */

root.append(
  el("div", { class: "page-head" }, [
    el("div", { class: "page-head-text" }, [
      el("div", { class: "page-title" }, [
        el("span", { class: "title-ico" }, [icon("book", 22)]),
        S("دليل الاستخدام", "User Guide"),
      ]),
      el("div", { class: "page-sub" }, [
        S(
          "شرح كل صفحة من المنصة خطوة بخطوة، مفاهيم RVC الأساسية، ونصائح الجودة وحل المشكلات الشائعة.",
          "A step-by-step walkthrough of every page, core RVC concepts, quality tips, and fixes for common issues.",
        ),
      ]),
    ]),
    el("div", { class: "page-actions" }, [
      el("a", { class: "btn ghost sm", href: "/dashboard" }, [icon("gauge", 14), S("لوحة التحكم", "Dashboard")]),
      el("a", { class: "btn ghost sm", href: "/convert" }, [icon("wave", 14), S("تحويل ملف", "Convert")]),
      el("a", { class: "btn ghost sm", href: "/realtime" }, [icon("bolt", 14), S("البث اللحظي", "Realtime")]),
    ]),
  ]),

  el("div", { class: "stack", id: "guide-stack" }, [
    buildIntro(),
    buildQuickStart(),
    buildSections(),
    buildShortcuts(),
    buildConcepts(),
    buildQuality(),
    buildTroubleshooting(),
  ]),
);

/* بطاقة دليل عامة: رأس + جسم */
function guideCard(id, ico, title, latinSub) {
  const body = el("div", { class: "card-body" });
  const head = el("div", { class: "card-head" }, [
    el("div", { class: "card-title" }, [el("span", { class: "card-ico" }, [icon(ico, 17)]), title]),
    latinSub ? el("span", { class: "card-sub latin" }, [latinSub]) : null,
  ]);
  const card = el("div", { class: `card${id ? ` ${id}` : ""}`, ...(id ? { id } : {}) }, [head, body]);
  return { card, body };
}

/* ------------------------------ المقدمة ------------------------------ */

function buildIntro() {
  return el("div", { class: "notice info" }, [
    el("span", {}, [icon("info", 18)]),
    el("div", {}, [
      el("div", { style: "font-weight:700;margin-bottom:4px" }, [
        S("دليل استخدام استوديو الصوت العراقي", "Iraqi Voice Studio user guide"),
      ]),
      el("div", { class: "small" }, [
        S(
          "منصة RVC v2 لاستنساخ الصوت العراقي: تحويل الملفات، البث اللحظي كالمكالمة، وتدريب نماذج جديدة — كل ذلك محليًا من المتصفح.",
          "An RVC v2 platform for Iraqi voice cloning: file conversion, call-style realtime streaming, and training new models — all locally from your browser.",
        ),
      ]),
    ]),
  ]);
}

/* ------------------------------ البداية السريعة ------------------------------ */

function buildQuickStart() {
  const steps = [
    [
      S("جهّز النموذج", "Prepare the model"),
      S(
        "اذهب إلى صفحة «النماذج» — نزّل نموذج الصوت العراقي الافتراضي من HuggingFace أو ارفع ملف .pth خاص بك، ثم اضغط «تحميل إلى المحرك». يجب أن تصبح حالة المحرك «جاهز» في لوحة التحكم.",
        "Open the Models page — download the default Iraqi voice model from HuggingFace or upload your own .pth file, then click “Load into engine”. The engine status on the Dashboard should turn “Ready”.",
      ),
    ],
    [
      S("أضف الرمز إن لزم", "Add the token if needed"),
      S(
        "إذا كانت المصادقة مفعّلة على الخادم (أو عند تشغيل النفق العام) فانسخ الرمز من ملف logs/auth.token والصقه في صفحة «الإعدادات» ← رمز المصادقة ← حفظ الرمز.",
        "If the server enforces authentication (or when the public tunnel is running), copy the token from the logs/auth.token file and paste it under Settings → Auth token → Save token.",
      ),
    ],
    [
      S("حوّل ملفًا", "Convert a file"),
      S(
        "صفحة «تحويل الملفات»: اسحب ملفًا صوتيًا أو سجّل من الميكروفون، اضبط النغمة والإعدادات، ثم اضغط زر التحويل. قارن الأصلي بالمحوّل جنبًا إلى جنب ونزّل الناتج.",
        "On the Convert Files page: drop an audio file or record from the microphone, tune pitch and settings, then hit convert. Compare original vs converted side by side and download the result.",
      ),
    ],
    [
      S("جرّب البث اللحظي", "Try realtime streaming"),
      S(
        "صفحة «البث اللحظي»: اختر نموذج f0 وميكروفونك واضغط «بدء البث» — تكلم فتسمع صوتك بالخامة المستهدفة فورًا. عدّل أي معامل أثناء الكلام وسيُطبَّق لحظيًا.",
        "On the Realtime page: pick an f0 model and your microphone and start streaming — speak and instantly hear your voice in the target timbre. Any parameter you tweak mid-speech applies on the fly.",
      ),
    ],
    [
      S("حسّن النموذج ذكيًا (موصى به)", "Run the AI optimizer (recommended)"),
      S(
        "صفحة «التحسين الذكي»: ارفع عينات مرجعية نظيفة من الصوت المستهدف وحلّلها، اختر ملفًا صوتيًا للتحويل، ثم ابدأ جلسة تحسين — المحسّن يبحث تلقائيًا عن أفضل معاملات لهذا النموذج ويطبّقها بضغطة زر.",
        "On the AI Optimizer page: upload clean reference samples of the target voice and analyze them, pick an audio file to convert, then start a session — the optimizer searches for the best parameters for this exact model and applies them in one click.",
      ),
    ],
    [
      S("درّب نموذجك (اختياري)", "Train your own model (optional)"),
      S(
        "صفحة «التدريب»: أدخل مجلد تسجيلاتك (10+ دقائق صوت نظيف) واتبع التجهيز ثم بدء التدريب. بعد الاكتمال صدّر النموذج ليظهر في صفحة النماذج.",
        "On the Training page: point to your recordings folder (10+ minutes of clean audio), run preparation, then start training. When finished, export the model and it appears on the Models page.",
      ),
    ],
  ];

  const { card, body } = guideCard("", "bolt", S("ابدأ في ٦ خطوات", "Get started in 6 steps"), "Quick Start");
  body.append(el("div", { class: "steps" }, steps.map(([title, text]) =>
    el("div", { class: "step" }, [
      el("div", { class: "step-body" }, [
        el("div", { class: "step-title" }, [title]),
        el("div", { class: "step-text" }, [text]),
      ]),
    ]),
  )));
  return card;
}

/* ------------------------------ شرح كل صفحة ------------------------------ */

function buildSections() {
  const sections = [
    [
      S("لوحة التحكم", "Dashboard"),
      [
        S(
          "ملخص حي للمنصة: حالة المحرك والنموذج المحمّل، المعالج والذاكرة (VRAM/RAM بأشرطة حية)، التدريب الجاري، الجلسات اللحظية، النفق العام، ونموذج HuggingFace الافتراضي مع تقدم تنزيله.",
          "A live summary of the platform: engine status and loaded model, CPU and memory (VRAM/RAM with live bars), in-progress training, realtime sessions, the public tunnel, and the default HuggingFace model with its download progress.",
        ),
        S(
          "بطاقة «الأصول المسبقة» تعرض HuBERT وRMVPE والمدرّبة المسبقة — إن كانت ناقصة اضغط «تنزيل الأصول الناقصة» وسترى حالتها تتحول إلى «جاهز» بعد دقائق.",
          "The “Pretrained Assets” card lists HuBERT, RMVPE and the pretrained base — if anything is missing, click “Download missing assets” and watch it turn “Ready” within minutes.",
        ),
      ],
    ],
    [
      S("مركز التحليلات", "Analytics"),
      [
        S(
          "رسوم بيانية مبنية على بياناتك الفعلية: نشاط التحويل اليومي، توزيع سرعة RTF، حصص طرق f0، أطول التحويلات، ومتوسط المعاملات المستخدمة.",
          "Charts built on your actual data: daily conversion activity, RTF speed distribution, f0 method shares, longest conversions, and the parameter values you use on average.",
        ),
        S(
          "تقدّم المحسّن عبر الجلسات يُرسم كمخطط زمني، وملخص تجارب التدريب مع أفضل نموذج لكل تجربة — وكل ذلك قابل للتصدير CSV/JSON.",
          "Optimizer progress across sessions is plotted as a timeline, plus a training-runs summary with each run's best model — all exportable to CSV/JSON.",
        ),
      ],
    ],
    [
      S("مراقب النظام", "System Monitor"),
      [
        S(
          "قياسات حية كل ٥ ثوانٍ للمعالج والذاكرة وكرت الرسوم والقرص — مع مخططات زمنية بنوافذ من ١٥ دقيقة إلى ٢٤ ساعة.",
          "Live readings every 5 seconds for CPU, memory, GPU and disk — with time-series charts over windows from 15 minutes to 24 hours.",
        ),
        S(
          "البيانات تصل مباشرة عبر البث الحي (SSE) بدون استقصاء، ويُحتفظ بها ٢٤ ساعة كاملة على الخادم.",
          "Data streams in directly over SSE with no polling, and is retained on the server for a full 24 hours.",
        ),
      ],
    ],
    [
      S("النماذج", "Models"),
      [
        S(
          "ارفع ملف .pth (حد 300 MB) بسحبه إلى منطقة الرفع؛ إذا وُجد ملف .index بنفس الاسم بجواره على الخادم فسيُرفع معه تلقائيًا.",
          "Upload a .pth file (300 MB limit) by dropping it on the upload zone; if a matching .index file sits next to it on the server, it is picked up automatically.",
        ),
        S(
          "لكل نموذج: «تحميل إلى المحرك» يجعله المستخدم في التحويل والبث، «تفاصيل» تعرض معدل العينة والمتحدثين والفهرس، «تنزيل» يحمّل نسخة احتياطية، و«حذف» يزيله نهائيًا بعد تأكيد.",
          "Per model: “Load into engine” makes it the one used for conversion and streaming, “Details” shows sample rate, speakers and index, “Download” fetches a backup copy, and “Delete” removes it for good after confirmation.",
        ),
        S(
          "لافتة الموافقة الأخلاقية في الأعلى تذكير دائم: ارفع فقط نماذج لأصوات تملك حق استخدامها.",
          "The ethics consent banner at the top is a standing reminder: only upload models for voices you have the right to use.",
        ),
      ],
    ],
    [
      S("تقييم النماذج", "Model Evaluation"),
      [
        S(
          "بطاقة جودة موحّدة لكل نموذج: بنية checkpoint، اقتران فهرس FAISS، إعدادات المحسّن المطبّقة، أفضل معاملات معروفة من الذاكرة، وموثوقية البصمة المرجعية.",
          "A unified quality card per model: checkpoint structure, FAISS index pairing, applied optimizer settings, best-known parameters from memory, and reference fingerprint reliability.",
        ),
        S(
          "جدول مقارنة سريعة يظهر الفرق بين افتراضيات الخادم وما طبّقه المحسّن وما تعرفه الذاكرة — لقرار واعٍ قبل أي تحويل.",
          "A quick comparison table shows the gaps between server defaults, what the optimizer applied, and what memory knows — so you decide with full context before converting.",
        ),
      ],
    ],
    [
      S("تحويل الملفات", "Convert Files"),
      [
        S(
          "المصدر: ملف (WAV/MP3/FLAC/OGG/M4A…) أو تسجيل مباشر من الميكروفون — كلاهما يمر بنفس مسار المعالجة.",
          "Source: a file (WAV/MP3/FLAC/OGG/M4A…) or a live microphone recording — both go through the same processing pipeline.",
        ),
        S(
          "الإعدادات المهمة: «انزياح النغمة» (‏+12 تقريبًا يميل بصوت الرجل نحو الخامة الأنثوية والعكس)، «نسبة الفهرس» (قوة البصمة الصوتية من فهرس الاسترجاع)، و«حماية السواكن» تحافظ على مخارج الحروف العربية.",
          "Key settings: “Pitch shift” (roughly +12 tilts a male voice toward a female timbre and vice versa), “Index rate” (how strongly the target voiceprint from the retrieval index is blended in), and “Consonant protection” preserves Arabic articulation.",
        ),
        S(
          "النتيجة: مقارنة الأصلي والمحوّل جنبًا إلى جنب مع إحصاءات السرعة وزر التنزيل. كل تحويل يُسجَّل تلقائيًا في صفحة «سجل التحويلات».",
          "The result: an original-vs-converted side-by-side with speed stats and a download button. Every conversion is logged automatically on the History page.",
        ),
      ],
    ],
    [
      S("التحويل الدفعي", "Batch Convert"),
      [
        S(
          "أفلِت عشرات الملفات دفعة واحدة — تُحوَّل تباعًا بنفس الإعدادات مع شريط تقدم وحالة لكل ملف، وإمكانية إلغاء أي ملف أو إعادة محاولة الفاشل.",
          "Drop dozens of files at once — they convert sequentially with the same settings, a per-file progress bar and status, and the ability to cancel any file or retry failed ones.",
        ),
        S(
          "كل نتيجة تظهر بمشغّلها وزر تنزيلها مباشرة داخل القائمة، مع ملخص الدفعة عند الانتهاء.",
          "Each result shows its own player and download button right inside the list, with a batch summary when everything finishes.",
        ),
      ],
    ],
    [
      S("سجل التحويلات", "History"),
      [
        S(
          "كل تحويل سابق مع تاريخه وإعداداته الكاملة وسرعته — شغّل أي نتيجة مباشرة من السجل أو نزّلها مجددًا. السجل محفوظ على الخادم ويبقى بعد إعادة التشغيل.",
          "Every past conversion with its date, full settings and speed — replay any result straight from the log or download it again. The log is stored server-side and survives restarts.",
        ),
        S(
          "البحث والترتيب والترقيم تعمل على الخادم (الأحدث/الأقدم/الأسرع/الأبطأ/الأطول)، ويمكنك حذف أي نتيجة نهائيًا أو تصدير السجل إلى CSV.",
          "Search, sorting and pagination run on the server (newest/oldest/fastest/slowest/longest), and you can permanently delete any result or export the log to CSV.",
        ),
      ],
    ],
    [
      S("البث اللحظي", "Realtime"),
      [
        S(
          "اختر النموذج والميكروفون وجهاز الإخراج وحجم الكتلة (أقل = استجابة أسرع لكن حمولة أعلى على الجهاز).",
          "Pick the model, microphone, output device and block size (lower = faster response but higher machine load).",
        ),
        S(
          "لوحة «معاملات النبرة والصوت» تُطبَّق أثناء البث دون قطعه: النغمة، نسبة الفهرس، مزج الشدة، بوابة الصمت، طريقة f0، وحجم الخرج.",
          "The “Tone & voice parameters” panel applies mid-stream without interruption: pitch, index rate, RMS mixing, silence gate, f0 method and output volume.",
        ),
        S(
          "«تسجيل بصمة صوتي (٣ ثوانٍ)» يقفل التحويل على صوتك أنت فقط — أي صوت آخر أو ضجيج يُحجب. «سماع الدخل» يشغّل صوتك الأصلي مع المحوّل (استخدم سماعات!).",
          "“Enroll my voiceprint (3 seconds)” locks conversion to your voice only — any other voice or noise is gated out. “Monitor input” plays your original voice alongside the converted one (use headphones!).",
        ),
        S(
          "لوحة «زمن الاستجابة» تقيس أدنى/متوسط/p95 لكل من الخادم والعميل، وتخبرك إن كان الأداء ضمن ميزانية الكتلة أم سيتكدس التأخير.",
          "The “Latency” panel measures min/avg/p95 for both server and client, and tells you whether performance fits the block budget or delay will pile up.",
        ),
      ],
    ],
    [
      S("التحسين الذكي", "AI Optimizer"),
      [
        S(
          "المحسّن يبحث تلقائيًا عن أفضل معاملات RVC لهذا النموذج تحديدًا: يبني بصمة متحدث مرجعية من عينات نظيفة (WavLM + ECAPA)، ثم يجري تجارب تحويل حقيقية ويقيّم كل نتيجة على ٩ محاور جودة مع بوابات صلابة تُستبعد النتائج المشوهة.",
          "The optimizer automatically searches for the best RVC parameters for this exact model: it builds a reference speaker embedding from clean samples (WavLM + ECAPA), runs real conversion trials and scores each result across 9 quality axes, with hard gates that discard distorted outputs.",
        ),
        S(
          "ابدأ بوضع «سريع» (١٢ تجربة) للتجربة، و«متقدم» أو «عميق» لنتائج أدق — الذاكرة الدائمة تتعلم من كل جلسة فتصبح الجلسات التالية أسرع (قياسًا: تسريع 2.77x).",
          "Start with “Fast” mode (12 trials) to experiment, and “Advanced” or “Deep” for finer results — permanent memory learns from every session, making later sessions faster (measured: 2.77× speedup).",
        ),
        S(
          "بعد الجلسة: قارن «خط الأساس» مقابل «الأفضل» استماعًا، وجرّب «A/B أعمى» حيث تُخفى المعاملات وتختار بأذنك فقط — اختياراتك تدرّب المحسّن على تفضيلاتك.",
          "After a session: listen-compare “Baseline” vs “Best”, and try “Blind A/B” where parameters are hidden and only your ears decide — your choices train the optimizer on your preferences.",
        ),
        S(
          "اضغط «تطبيق أفضل الإعدادات» (اختر الاستراتيجية: توازن/هوية/طبيعية/وضوح) لتُربط بالنموذج وتظهر جاهزة في صفحة التحويل بضغطة زر، مع إمكانية الاستعادة.",
          "Click “Apply best settings” (choose a strategy: balanced/identity/natural/clarity) to bind them to the model — they show up ready-to-use on the Convert page in one click, with rollback available.",
        ),
      ],
    ],
    [
      S("الجلسات والذاكرة", "Sessions & Memory"),
      [
        S(
          "كل جلسات التحسين الذكي تُحفظ على القرص بعد كل تجربة — تصفّحها هنا مع أفضل نتيجة لكل جلسة واستعراض تفاصيلها واستماع نتائجها وتنزيل تقريرها الكامل.",
          "Every AI optimizer session is persisted to disk after each trial — browse them here with each session's best result, inspect details, listen to outputs and download the full report.",
        ),
        S(
          "قسم «ذاكرة التجارب» يعرض أفضل معاملات معروفة لكل نموذج (تُستخدم كنقطة بدء دافئة)، وقسم «تعلّم التفضيلات» يلخّص ما تعلّمه المحسّن من اختياراتك العمياء.",
          "The “Experiment memory” section shows the best-known parameters per model (used as a warm starting point), and “Preference learning” summarizes what the optimizer learned from your blind choices.",
        ),
      ],
    ],
    [
      S("التدريب", "Training"),
      [
        S(
          "املأ اسم التجربة (أحرف إنجليزية وأرقام فقط) ومسار مجلد البيانات على الخادم، ثم «تجهيز البيانات» (قص + F0 + ميزات + فهرس) وأخيرًا «بدء التدريب».",
          "Fill in the experiment name (English letters and digits only) and the dataset folder path on the server, then run “Prepare data” (slicing + F0 + features + index) and finally “Start training”.",
        ),
        S(
          "المراقبة الحية: شريط الدورات، جدول الخسائر (مميّز/مولّد/Mel/KL/مطابقة الميزة) ورسمها البياني المباشر، ونقاط الحفظ مع استكمال أي نقطة.",
          "Live monitoring: the epoch bar, the losses table (discriminator/generator/Mel/KL/feature-match) plotted in real time, and checkpoints you can resume from.",
        ),
        S(
          "بعد الاكتمال: «تصدير النموذج» ينسج آخر نقطة حفظ إلى صفحة النماذج ليصبح جاهزًا للتحويل والبث.",
          "When done: “Export model” weaves the latest checkpoint into the Models page, ready for conversion and streaming.",
        ),
        S(
          "التدريب يحتاج GPU عمليًا — على Colab استخدم سكربت التثبيت الرسمي، وعلى CPU سيكون بطيئًا جدًا.",
          "Training realistically needs a GPU — on Colab use the official install script; on CPU it is far too slow.",
        ),
      ],
    ],
    [
      S("وحدة HuggingFace", "HuggingFace Unit"),
      [
        S(
          "غرفة التحكم الواحدة لكل ما يخص المشروع على HuggingFace: جرد الأصول الخمسة (نماذج، بيانات، توثيقات، أمثلة، إعدادات) مع أحجامها، وتحكم دقيق بما سيُرفع عبر زر «مشمول/مستثنى» لكل صنف.",
          "The single control room for everything project-related on HuggingFace: an inventory of the five asset classes (models, datasets, docs, examples, configs) with sizes, and fine-grained control over what gets uploaded via the per-class “include/exclude” toggle.",
        ),
        S(
          "اضبط توكن HF على الخادم (RVC_HF_TOKEN أو HF_TOKEN) ثم تحقق بزر «فحص التوكن» — التوكن لا يُخزَّن في الواجهة أبدًا.",
          "Set the HF token on the server (RVC_HF_TOKEN or HF_TOKEN), then verify with “Check token” — the token is never stored in the UI.",
        ),
        S(
          "قبل أي رفع: «محاكاة الرفع» تعرض خطة كاملة (كل ملف ومساره وحجمه والمستودعات) بدون شبكة — ثم «رفع الآن» يعمل بعملية ذرّية واحدة ويتابَع حيًا من سجل المهام.",
          "Before any upload: “Dry run” shows the full plan (every file, path, size and target repo) with zero network activity — then “Upload now” runs as a single atomic job, tracked live in the task log.",
        ),
        S(
          "«المزامنة من HuggingFace» تسحب الأصول إلى بيئتك وتجهّزها فورًا: النماذج تُسجَّل في صفحة النماذج ومجموعات البيانات تُفكّ إلى data/raw.",
          "“Sync from HuggingFace” pulls assets into your environment and prepares them instantly: models are registered on the Models page and datasets unpack into data/raw.",
        ),
        S(
          "تبويب «البطاقات» يولّد بطاقات HuggingFace المعيارية (نموذج/بيانات/مشروع) بنص عربي كامل وقابل للنسخ، و«أدلة البيئات» يعطيك أوامر جاهزة لكل بيئة: كولاب، كاغل، أوبونتو، ويندوز، ماك.",
          "The “Cards” tab generates standard HuggingFace cards (model/dataset/project) in full Arabic, ready to copy, and “Environment guides” hands you ready-made commands for every environment: Colab, Kaggle, Ubuntu, Windows, macOS.",
        ),
        S(
          "من الطرفية: أداة tools/hf_sync.py تعمل حتى قبل تثبيت الحزمة — doctor / scan / push / pull / envs.",
          "From the terminal: the tools/hf_sync.py tool works even before the package is installed — doctor / scan / push / pull / envs.",
        ),
      ],
    ],
    [
      S("الإعدادات", "Settings"),
      [
        S(
          "رمز المصادقة: احفظه هنا إن كان الخادم يطلبه (إجباري عند تشغيل النفق العام).",
          "Auth token: save it here if the server requires one (mandatory whenever the public tunnel is running).",
        ),
        S(
          "النفق العام (Cloudflare): ينشئ رابطًا مؤقتًا يعرض المنصة للإنترنت — انسخه وشاركه، وتذكر أن المصادقة تصبح إجبارية فور تشغيله.",
          "Public tunnel (Cloudflare): creates a temporary link that exposes the studio to the internet — copy and share it, and remember authentication becomes mandatory the moment it starts.",
        ),
        S(
          "كشف النظام يعرض كل ما يخص الخادم: نظام التشغيل، GPU، RAM، ffmpeg، cloudflared… مع سجلات المنصة الحية.",
          "System detection shows everything about the server: OS, GPU, RAM, ffmpeg, cloudflared… plus the live platform logs.",
        ),
      ],
    ],
  ];

  const { card, body } = guideCard("", "list", S("شرح كل صفحة", "Every page explained"), "Sections");
  const wrap = el("div", { class: "stack" });
  for (const [title, points] of sections) {
    wrap.append(el("div", { class: "guide-block" }, [
      el("h4", {}, [title]),
      ...points.map((p) => el("p", {}, [p])),
    ]));
  }
  body.append(wrap);
  return card;
}

/* ------------------------------ اختصارات لوحة المفاتيح ------------------------------ */

function buildShortcuts() {
  const rows = [
    ["Ctrl + K", S(
      "فتح لوحة الأوامر — انتقل لأي صفحة أو نفّذ إجراءات سريعة بالبحث.",
      "Open the command palette — search to jump to any page or run quick actions.",
    )],
    ["?", S(
      "فتح هذا الدليل على قسم الاختصارات (من خارج حقول الإدخال).",
      "Open this guide at the shortcuts section (outside input fields).",
    )],
    ["Alt + ← / →", S(
      "التنقل بين الصفحات (الاتجاهات معكوسة لتناسب RTL).",
      "Cycle through pages (directions are reversed to match RTL).",
    )],
    ["M", S(
      "كتم/إلغاء كتم الميكروفون — أثناء البث اللحظي فقط.",
      "Mute/unmute the microphone — realtime streaming only.",
    )],
    ["B", S(
      "مقارنة A/B بين صوتك الأصلي والمحوّل — أثناء البث اللحظي.",
      "A/B compare your original and converted voice — while streaming.",
    )],
    ["Space", S(
      "اضغط باستمرار لوضع الدفع للكلام Push-to-Talk — أثناء البث اللحظي.",
      "Hold down for push-to-talk mode — while streaming.",
    )],
    ["Esc", S(
      "إغلاق لوحة الأوامر أو حوارات التأكيد.",
      "Close the command palette or confirmation dialogs.",
    )],
  ];

  const { card, body } = guideCard("guide-shortcuts", "key", S("اختصارات لوحة المفاتيح", "Keyboard shortcuts"), "Shortcuts");
  for (const [keys, desc] of rows) {
    body.append(el("div", { class: "kbd-row", style: "align-items:baseline" }, [
      el("kbd", { class: "k" }, [keys]),
      el("span", { class: "small dim" }, [desc]),
    ]));
  }
  return card;
}

/* ------------------------------ مفاهيم أساسية ------------------------------ */

function buildConcepts() {
  const rows = [
    ["RVC v2", S(
      "Retrieval-based Voice Conversion — يحوّل خصائص الصوت (خامة المتحدث) من متحدث إلى آخر مع الحفاظ على النطق والمحتوى. الإصدار v2 يستخدم HuBERT بطبقة 768.",
      "Retrieval-based Voice Conversion — transfers a speaker's timbre onto another voice while preserving pronunciation and content. v2 uses HuBERT with a 768-unit layer.",
    )],
    ["f0", S(
      "تردد النغمة الأساسي. «انزياح النغمة» يرفعه أو يخفضه بأنصاف النغمات؛ ‏±12 نصف نغمة تقريبًا يبدّل الانطباع بين رجل/امرأة.",
      "The fundamental pitch frequency. “Pitch shift” raises or lowers it in semitones; roughly ±12 semitones flips the male/female impression.",
    )],
    ["RMVPE / FCPE / PM", S(
      "طرق استخراج f0. RMVPE الأدق للكلام العربي (الافتراضية)، FCPE أخف وأسرع، PM بديل على المعالجات الضعيفة.",
      "f0 extraction methods. RMVPE is the most accurate for Arabic speech (default), FCPE is lighter and faster, PM is a fallback for weak CPUs.",
    )],
    [S("نسبة الفهرس — Index Rate", "Index Rate"), S(
      "قوة مزج بصمة الصوت المستهدفة من فهرس FAISS (0..1). أعلى = تشابه أكبر بالهدف؛ ~0.88 موصى بها لنموذج الصوت العراقي.",
      "How strongly the target voiceprint from the FAISS index is blended in (0..1). Higher = closer to the target; ~0.88 is recommended for the Iraqi voice model.",
    )],
    ["HuBERT", S(
      "شبكة استخراج الميزات اللغوية من الصوت — «محتوى» الكلام الذي يُحافظ عليه أثناء التحويل.",
      "The feature-extraction network — the linguistic “content” of speech that is preserved during conversion.",
    )],
    ["RTF", S(
      "معامل الزمن الحقيقي: زمن المعالجة ÷ مدة الصوت. أقل من 1 = أسرع من الزمن الحقيقي (جيد للبث اللحظي).",
      "Realtime factor: processing time ÷ audio duration. Below 1 = faster than realtime (good for streaming).",
    )],
  ];

  const { card, body } = guideCard("", "brain", S("مفاهيم أساسية", "Core concepts"), "Concepts");
  body.append(el("div", { class: "kv" }, rows.map(([key, value]) =>
    el("div", { class: "kv-row" }, [
      el("span", { class: "k latin" }, [key]),
      el("span", { class: "v" }, [value]),
    ]),
  )));
  return card;
}

/* ------------------------------ نصائح الجودة ------------------------------ */

function buildQuality() {
  const tips = [
    S(
      "تسجيلات نظيفة قريبة من الميكروفون بلا ضجيج خلفي — النموذج يتعلم كل ما يسمعه بما فيه الضجيج.",
      "Clean recordings close to the microphone with no background noise — the model learns everything it hears, including the noise.",
    ),
    S(
      "للتدريب: 10–30 دقيقة صوت متصل لنفس المتحدث تعطي نتائج ممتازة؛ أقل من ٥ دقائق يُضعف التشابه.",
      "For training: 10–30 minutes of continuous audio from a single speaker gives excellent results; under 5 minutes weakens similarity.",
    ),
    S(
      "استخدم سماعات رأس في البث اللحظي — صدى المكبر قد يعود إلى الميكروفون ويُستنسخ.",
      "Use headphones while streaming — speaker echo can feed back into the mic and get cloned.",
    ),
    S(
      "«حماية السواكن» تحفظ مخارج الحروف العربية (الكاف والقاف والتاء المهموسة) من التشوه — لا تضعها على 0.",
      "“Consonant protection” keeps Arabic articulation (kāf, qāf, aspirated tāʼ) safe from distortion — never set it to 0.",
    ),
    S(
      "إن كان الصوت المحوّل «معدنيًا» جرّب خفض «نسبة الفهرس» قليلًا؛ وإن كان «شبيهًا بصوتك الأصلي» ارفعها.",
      "If the output sounds “metallic”, lower the Index rate a little; if it still sounds like you, raise it.",
    ),
    S(
      "عزّز بوابة الصمت إلى ‎-30‎ dB في الأماكن المزدحمة كي لا يُحوَّل إلا صوت المتحدث القريب.",
      "Raise the silence gate to -30 dB in noisy rooms so only the nearby speaker's voice gets converted.",
    ),
  ];

  const { card, body } = guideCard("", "heart", S("نصائح الجودة", "Quality tips"), "Quality Tips");
  body.append(el("div", { class: "stack tight" }, tips.map((tip) =>
    el("div", { class: "row tight", style: "align-items:flex-start" }, [
      el("span", { style: "color:var(--ok);flex-shrink:0;margin-top:2px" }, [icon("check", 15)]),
      el("span", { class: "small dim" }, [tip]),
    ]),
  )));
  return card;
}

/* ------------------------------ حل المشكلات ------------------------------ */

function buildTroubleshooting() {
  const rows = [
    [
      S("«المحرك: غير متاح» في كل الصفحات", "“Engine: unavailable” on every page"),
      S(
        "لا يوجد نموذج محمّل — افتح صفحة النماذج وحمّل نموذجًا (أو نزّل الافتراضي من HuggingFace).",
        "No model is loaded — open the Models page and load one (or download the default from HuggingFace).",
      ),
    ],
    [
      S("«الرمز غير صالح أو مفقود»", "“Invalid or missing token”"),
      S(
        "الخادم يفرض المصادقة: الصق الرمز من ملف logs/auth.token في صفحة الإعدادات ← حفظ الرمز، ثم أعد المحاولة.",
        "The server enforces auth: paste the token from logs/auth.token under Settings → Save token, then retry.",
      ),
    ],
    [
      S("«الأصول مفقودة» عند التحويل", "“Assets missing” when converting"),
      S(
        "اضغط «تنزيل الأصول الناقصة» في لوحة التحكم وانتظر اكتمال HuBERT وRMVPE (بضع مئات MB تُنزَّل مرة واحدة).",
        "Click “Download missing assets” on the Dashboard and wait for HuBERT and RMVPE to finish (a few hundred MB, downloaded once).",
      ),
    ],
    [
      S("تعذّر الوصول إلى الميكروفون", "Microphone inaccessible"),
      S(
        "المتصفح يسمح بالميكروفون عبر HTTPS أو localhost فقط وبعد إذن صريح — افتح المنصة عبر الرابط المحلي أو رابط النفق.",
        "Browsers only allow microphone access over HTTPS or localhost, and only after explicit permission — open the studio via the local URL or the tunnel link.",
      ),
    ],
    [
      S("تأخير متزايد في البث اللحظي", "Growing delay while streaming"),
      S(
        "ارفع «حجم الكتلة» (مثلًا 250–320 ms) أو خفّف الحمل: طريقة fcpe أخف، ونسبة فهرس أعلى تستهلك FAISS أكثر.",
        "Increase the block size (e.g. 250–320 ms) or reduce the load: FCPE is lighter, and a higher index rate costs more FAISS time.",
      ),
    ],
    [
      S("التدريب لا يبدأ", "Training won't start"),
      S(
        "تحقق من مسار مجلد البيانات على الخادم (مسار مطلق)، ومن توفر الأصول المسبقة، ومن كفاية كرت الرسوم.",
        "Check the dataset folder path on the server (absolute path), that pretrained assets exist, and that the GPU is sufficient.",
      ),
    ],
  ];

  const { card, body } = guideCard("", "puzzle", S("حل المشكلات الشائعة", "Troubleshooting"), "Troubleshooting");
  body.append(el("div", { class: "kv" }, rows.map(([problem, fix]) =>
    el("div", { class: "kv-row" }, [
      el("span", { class: "k" }, [problem]),
      el("span", { class: "v" }, [fix]),
    ]),
  )));
  return card;
}

/* ------------------------------ الانتقال إلى الاختصارات ------------------------------ */

/* الاختصار العام «؟» ينقل إلى /guide#shortcuts — نمرّر إلى القسم بعد اكتمال التخطيط.
   ندعم الحالتين: تحميل كامل بالهاش، وتغيير الهاش داخل نفس الصفحة (hashchange). */
function scrollToShortcuts() {
  const box = qs("#guide-shortcuts");
  if (box) box.scrollIntoView({ behavior: "smooth", block: "center" });
}

if (location.hash === "#shortcuts") {
  setTimeout(scrollToShortcuts, 120);
}

const onHashChange = () => {
  if (location.hash === "#shortcuts") scrollToShortcuts();
};
window.addEventListener("hashchange", onHashChange);

window.addEventListener("pagehide", () => {
  window.removeEventListener("hashchange", onHashChange);
}, { once: true });
