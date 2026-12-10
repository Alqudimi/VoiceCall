# وحدة VCClient Forge — VCFORGE

توثيق وحدة تكامل خادم VCClient Forge في Iraqi Voice Studio: التثبيت، النموذج،
خادم Forge، لوحة التحكم الكاملة، وبث لحظي جديد يعمل عبر Forge مباشرة.

---

## 1. ما هي الوحدة ولماذا

وحدة `vcforge` تُدمج خادم [VCClient Forge](https://github.com/w-okada/vcclient-forge)
داخل المنصة كوحدة أولية (unit) — تمامًا مثل وحدة HuggingFace — فتدير دورة حياته
كاملة من لوحة التحكم دون أي أوامر يدوية:

| المرحلة | ما يجري |
|---|---|
| الاستنساخ | `git clone --depth 1` لمستودع vcclient-forge |
| التثبيت | `uv sync --project backend --extra standard` على Python 3.14 |
| الصوت | تثبيت + تشغيل PipeWire في user-space (بدون root) — **اختيارية**: الخادم يعمل بلا أجهزة صوت لأن الصوت يصل عبر WebSocket من المتصفح |
| النموذج | تنزيل `.pth`+`.index` من HuggingFace عبر `RVC_HF_*` |
| الاستيراد | POST multipart إلى Forge — تحويل ONNX داخليًا |
| الخادم | `uv run python backend/main.py --port 18888` |
| الافتراضي | `model_id` في `settings/vc_conf.json` عبر ETag |

النموذج الافتراضي: `eng7mi/Iraqi-v3` (RVC v2، f0=1، 40000Hz، hubert_base_l12)
باسم محلي `iraqi_voice`.

---

## 2. لوحة التحكم — صفحة `/vcforge`

صفحة MPA كاملة (نفس هوية الاستوديو) بثمانية تبويبات:

| التبويب | الوظائف |
|---|---|
| الحالة | خط الأنابيب الحي + KPIs (خادم/نموذج/PipeWire/إصدار) + ذيل السجل |
| الخادم | تشغيل/إيقاف خادم Forge + تثبيت PipeWire + استيراد النموذج |
| النماذج | كتالوج Forge: عرض/حذف/أيقونة/ضبط الافتراضي/ترتيب |
| الإعدادات | قراءة-كتابة `settings/vc_conf.json` عبر ETag (كل الحقول) |
| الجلسة | PUT/DELETE `/api/session` مع محرر snapshot (حي/مقفل) |
| الأجهزة | أجهزة الصوت والحوسبة + إعادة تحميل + auto-select |
| السجلات | `/api/logs` خام + نسخ + تحديث |
| فحص API | `verify_api` لكل نقاط REST (8 نقاط) |

كل الطلبات تمر عبر بروكسي نفس الأصل `/api/vcforge/api/*` — **لا يُكشف منفذ
18888 خارجيًا إطلاقًا**.

### واجهات الوحدة (REST)

| المسار | الوظيفة |
|---|---|
| `GET /api/vcforge/status` | حالة الوحدة (خادم + PipeWire + نموذج + تقدم) |
| `POST /api/vcforge/setup` | المسار الكامل في خلفية |
| `POST /api/vcforge/pipewire` | تثبيت/تشغيل PipeWire فقط |
| `POST /api/vcforge/server/start` | تشغيل خادم Forge |
| `POST /api/vcforge/server/stop` | إيقاف الخادم |
| `POST /api/vcforge/model/import` | استيراد النموذج + ضبطه كافتراضي |
| `GET /api/vcforge/verify` | فحص شامل لنقاط REST |
| `/api/vcforge/api/*` | وكيل REST إلى Forge (GET/POST/PUT/DELETE) |
| `WS /api/vcforge/ws` | وكيل WebSocket الصوتي إلى Forge |
| `WS /api/vcforge/ws/status` | وكيل تليمتري Forge |

### CLI

```
rvc-platform vcforge status      # حالة فورية
rvc-platform vcforge setup        # المسار الكامل (مع تقدم)
rvc-platform vcforge start        # تشغيل الخادم فقط
rvc-platform vcforge stop         # إيقاف الخادم
rvc-platform vcforge pipewire     # تجهيز PipeWire
rvc-platform vcforge verify       # فحص REST
```

متغيرات البيئة: `VC_FORGE_HOST` (127.0.0.1)، `VC_FORGE_PORT` (18888)،
`RVC_HF_TOKEN`/`RVC_HF_REPO`/`RVC_HF_LOCAL_NAME` للنموذج.

---

## 3. البث اللحظي عبر Forge — صفحة `/forgestream`

قسم **جديد كليًا** ولا يمس البث القديم (`/realtime` → محرك RVC الداخلي):

```
مايكروفون → AudioWorklet (f32 @ معدل الجلسة)
    → WS /api/vcforge/ws (بروكسي)
        → خادم Forge /api/ws/audio (تحويل لحظي)
    ← إطارات f32 محوّلة
→ AudioContext تشغيل فوري + مرئيات + تليمتري
```

المزايا:
- **A/B أصلي⇄محوّل** — كتم فوري للخرج المحوّل للقياس الصادق.
- **معاملات حية** — `input_gain`/`pitch_shift`/`index_ratio` تُطبق PUT فوري (200)
  أو تُخبرك بإعادة البناء (409 `session_rebuild_required`).
- **تسجيل الخرج** — MediaRecorder على الخرج المحوّل (webm).
- **تليمتري حي** — إطار نصي دوري من `/api/ws/status`.
- **إعادة اتصال أسّية** — backoff تلقائي حتى عودة Forge.
- **دفع للكلام** — Space للتحكم الكامل بالإرسال.

> البث عبر Forge على CPU قد يكون متقطعًا — نفس قيود REALTIME.md تنطبق.
> اضبط `chunk_sec` أكبر (0.75–1.0) من تبويب الإعدادات لتحسين الاستقرار.

---

## 4. الفروق بين بثين

| | `/realtime` (القديم) | `/forgestream` (الجديد) |
|---|---|---|
| المحرك | RVC الداخلي (torch) | خادم VCClient Forge (ONNX) |
| المسار | `/api/realtime/ws` | `/api/vcforge/ws` (بروكسي) |
| النموذج | محمل في المحرك | كتالوج Forge (model_id) |
| الإعدادات | إطار settings بروتوكولنا | snapshot REST لـ Forge |
| الحالة | مستقل تمامًا | يحتاج خادم Forge يعمل |

الصفحتان لا تتقاسيان أي كود أو حالة — يمكن تشغيلهما في وقت واحد (منفصلان).

---

## 5. استكشاف الأخطاء

| المشكلة | الحل |
|---|---|
| 502 من البروكسي | خادم Forge متوقف — شغّله من تبويب الخادم |
| WS يُغلق بـ 4503 | خادم Forge غير مشغّل |
| WS يُغلق بـ 4502 | Forge رفض المصافحة — ابدأ الجلسة أولًا |
| 409 إعادة بناء | حقل مقفل تغيّر — أوقف وابدأ الجلسة |
| صوت متقطع | زد `chunk_sec` أو استخدم GPU |
| PipeWire متوقف | تبويب الخادم → زر PipeWire (user-space) — أو تجاهله: الخادم يعمل بلا أجهزة صوت محلية (الصوت عبر WebSocket) |
| `PipeWire daemon exited early (code 234)` | أُصلح جذريًا: الضبط المرفق (`vcforge-pipewire.conf`) لا يفرض مراقب ALSA على `hw:0` ولا يفشل بغياب كرت الصوت (سبب الخروج 234 في Ubuntu 24.04/hotless). سجل الخادم الفعلي الآن يُلتقط في `logs/pipewire.log` ويظهر ضمن رسالة الخطأ، وفشل الخطوة لا يوقف الأنبوب |

---

## 6. سكربتات التهيئة والتشغيل الشامل عبر curl-bash لكل المنصات

تمت إضافة سكربتات إعداد VCClient Forge (`setup_vcforge_*`) تستدعى تلقائيًا داخل المثبّتات ومُشغّلات البداية الكاملة لكل بيئة، وتقوم بـ: استنساخ/تحديث Forge ← مزامنة بيئة Python 3.14 ← تجهيز PipeWire (على لينكس) ← تنزيل ودمج النموذج (`ONNX`) وتعيينه افتراضيًا ← تشغيل خادم Forge (`18888`) ← متابعة تشغيل المنصة (`8320`):

| المنصة | سكربت VCClient Forge | أمر التشغيل الكامل |
|---|---|---|
| Ubuntu | `scripts/ubuntu/setup_vcforge_ubuntu.sh` | `curl -fsSL https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/ubuntu/start_ubuntu.sh \| bash` |
| RunPod | `scripts/runpod/setup_vcforge_runpod.sh` | `curl -fsSL https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/runpod/start_runpod.sh \| bash` |
| Colab | `scripts/colab/setup_vcforge_colab.sh` | `curl -fsSL https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/colab/start_colab.sh \| bash` |
| Kaggle | `scripts/kaggle/setup_vcforge_kaggle.sh` | `curl -fsSL https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/kaggle/start_kaggle.sh \| bash` |
| Windows | `scripts\windows\setup_vcforge_windows.ps1` | `irm https://raw.githubusercontent.com/Alqudimi/VoiceCall/main/scripts/windows/start_windows.ps1 \| iex` |

- السكربت المشترك الأساسي: `scripts/vcforge/setup_vcforge.sh` و`scripts/vcforge/provision_vcforge.py` (أو عبر CLI: `rvc-platform vcforge provision`).
- لتخطي تثبيت VCClient Forge أثناء التثبيت فقط مرّر `--skip-vcforge` (أو `-SkipVcForge` في PowerShell أو `SKIP_VCFORGE=1`).
- على Kaggle تُحفظ بيئة VCClient Forge تلقائيًا تحت `/kaggle/temp/iraqi_voice_runtime/vcclient-forge` (`VC_FORGE_ROOT`) للحفاظ على مساحة `/kaggle/working` (حد 20GB).
