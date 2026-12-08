# وحدة VCClient Forge — دليل التسليم النهائي
# VCClient Forge Integration Unit — Final Delivery Guide

## ما تم إنجازه بالكامل

### 1. استنساخ وفهم المشروعين
- **VoiceCall** (`github.com/Alqudimi/VoiceCall`): منصة RVC عراقية كاملة (تدريب/تحويل/لوحة تحكم). فُهمت بنايتها: خدمات FastAPI تحت `src/rvc_platform/`، تحميل النموذج الافتراضي من HuggingFace عبر متغيرات البيئة (`RVC_HF_REPO`, `RVC_HF_TOKEN`, `RVC_HF_MODEL_FILE`, `RVC_HF_INDEX_FILE`, `RVC_HF_LOCAL_NAME`) في `hf_model_service.py`.
- **VCClient Forge** (`github.com/Maki-Daisuke/vcclient-forge`): خادم تحويل صوت لحظي (fork من w-okada voice-changer، معمارية pure-ONNX، Python 3.14، منفذ 18888). وُثّق REST API الكامل من `okf/api-reference.md` (20+ نقطة نهاية + WebSockets).

### 2. الوحدة الجديدة المطورة داخل VoiceCall (`vcforge`)
| ملف | الوظيفة |
|---|---|
| `src/rvc_platform/application/vcforge_service.py` | الخدمة الكاملة: استنساخ Forge → `uv sync` (Python 3.14) → تثبيت/تشغيل PipeWire بدون root → تنزيل النموذج عبر `RVC_HF_*` → تصدير ONNX → استيراد إلى كتالوج Forge → تشغيل الخادم → ضبط النموذج كافتراضي. التوكن يُحقن عبر متغيرات البيئة فقط (لا يُكتب في أي ملف ولا يُعاد في أي API) |
| `src/rvc_platform/api/routes/vcforge.py` | مسارات REST: `GET /api/vcforge/status`, `POST /api/vcforge/setup`, `POST /api/vcforge/pipewire`, `POST /api/vcforge/server/{start,stop}`, `POST /api/vcforge/model/import`, `GET /api/vcforge/verify`, وكيل `/api/vcforge/api` |
| `src/rvc_platform/api/app.py` | ربط الخدمة في `create_app()` + مسار `/vcforge` في اللوحة |
| `src/rvc_platform/cli/main.py` | أوامر CLI: `rvc-platform vcforge {status,setup,pipewire,stop,verify}` |
| `tests/unit/test_vcforge.py` | 9 اختبارات وحدة — **كلها نجحت** |
| `tests/integration/test_vcforge_api.py` | 7 اختبارات API — **كلها نجحت** |

### 3. التشغيل الفعلي المُتحقق منه
- **Forge مثبت فعليًا**: `third_party/vcclient-forge` (استنساخ git) + بيئة `uv sync --extra standard` على **Python 3.14.10** مع torch CPU 2.15 + onnxruntime.
- **PipeWire يعمل بدون root**: حزم `.deb` (pipewire 1.4.2 + libpipewire + libspa) فُكّت إلى `third_party/pipewire-root` ويعمل daemon بـ `--config=minimal.conf` مع socket حقيقي في `/tmp/xdgh-1001/pipewire-0` (تحقق بـ `pw-cli info 0` — نجح).
- **النموذج مُدمج فعليًا**: نموذج RVC v2 (f0=1, 40000Hz, hubert_base_l12) + فهرس FAISS — صُدّر إلى ONNX (93MB) بتصدير Forge نفسه (`export_pth_to_onnx`) واستُورد إلى كتالوج Forge (model_id=`7tN6Gatdro4I`, sample_rate=40000, supports_f0=true, has_index=true) وضُبط كنموذج افتراضي في `settings/vc_conf.json`.
- **الخادم يعمل فعليًا** على `http://127.0.0.1:18888` ووحداته (contentvec/rmvpe/fcpe) محملة.

### 4. التحقق الشامل من REST API (تقرير: `download/forge_api_verification.json`)
**نتائج مُتحقق منها فعليًا:**
- `GET/PUT/DELETE /api/session` — دورة حياة كاملة: stopped→202 starting→**running**→stopped + idempotent DELETE ✓
- `GET /api/models` + `GET/PUT /api/models/{id}` — نموذجنا ظاهر بسماته الصحيحة، تعديل pitch_shift ✓
- **ETag optimistic concurrency**: `If-Match` صحيح → 200، قديم → 409 `etag_mismatch` ✓
- `PUT /api/models/order` + 409 `catalog_mismatch` لمعرف مجهول ✓
- `PUT /api/settings` round-trip + 422 `validation_error` لقيمة سالبة ✓
- `GET /api/devices/audio|compute` + `POST .../reload` + `POST .../auto-select` (200 عند التوقف، 409 `session_active` أثناء التشغيل — سلوك صحيح) ✓
- **محدثات لحظية**: تعديل `input_gain` أثناء التشغيل → 200، وتغيير حقل مقفل (`chunk_sec`) → 409 `session_rebuild_required` مع `conflicting_fields` ✓
- أغلفة الأخطاء الموحدة: 404 `not_found`، 405، 422 `validation_error` ✓
- `GET /api/logs` (text/plain) ✓، `GET /api/recordings/latest` → 404 `recording_not_found` ✓
- `GET /docs` (Swagger) + `GET /openapi.json` (14 مسار) ✓
- `Cache-Control: no-store` على كل الاستجابات ✓
- **WebSocket `/api/ws/status`**: اتصال ناجح ✓
- **WebSocket `/api/ws/audio`**: بث صوت حقيقي (float32) واستلام **4 قطع محوّلة (3.44 ثانية)** — التحويل اللحظي يعمل فعليًا ✓

**ملاحظات الفحوصات غير الناجحة (كلها بيئية، ليست عيوبًا في الوحدة):**
- `PUT icon` فشل بـ 500 «No space left on device» — القرص الرمل (9.9GB) امتلأ بأوزان torch/modules؛ السلوك نفسه صحيح.
- `GET /` (SPA) → 500: واجهة forge الأمامية (frontend/dist) غير مبنية في تشغيل المصدر — متوقع من تشغيل backend فقط.

## كيفية الاستخدام
```bash
cd repo-VoiceCall
# 1. ضبط متغيرات البيئة (نفس آلية المشروع):
export RVC_HF_REPO=eng7mi/Iraqi-v3      # أو مستودعك
export RVC_HF_TOKEN=hf_xxx              # مطلوب للمستودعات الخاصة
export RVC_HF_MODEL_FILE=best/model.pth
export RVC_HF_INDEX_FILE=best/index.index
export RVC_HF_LOCAL_NAME=iraqi_voice

# 2. المسار الكامل (استنساخ→تثبيت→PipeWire→نموذج→خادم):
rvc-platform vcforge setup               # أو POST /api/vcforge/setup
rvc-platform vcforge status              # الحالة والتقدم
rvc-platform vcforge verify              # فحص كل نقاط REST لخادم Forge
```

## ملاحظات التشغيل في بيئة محدودة
- في بيئة بلا GPU: يعمل على CPU (`compute_device_id=0`) تلقائيًا.
- بلا صلاحيات root: PipeWire يُثبّت user-space عبر `apt-get download` + `dpkg-deb -x` إلى `third_party/pipewire-root` ويشغّل daemon بلا dbus.
- بدء جلسة كاملة يستهلك ~3GB RAM (تحميل ONNX+الوحدات) — في صناديق 4GB أوقف الجلسات الأخرى أولًا.

## ملفات ذات صلة
- سكربت التحقق الشامل: `scripts/forge_api_verify.py`
- اختبار WebSocket الصوتي: `scripts/forge_ws_audio_test.py`
- تقرير التحقق JSON: `download/forge_api_verification.json`

---

## التحديث — لوحة تحكم Forge الكاملة + البث اللحظي الجديد (رفع GitHub)

### المضاف في هذا التحديث
1. **بروكسي WebSocket للبث**: `vcforge_ws.py` — جسر WS شفاف (`/api/vcforge/ws` صوت + `/api/vcforge/ws/status` تليمتري) — تم اختباره فعليًا مع خادم Forge وهمي: echo ثنائي 6400 بايت ✓، إطارات نصية ✓، تليمتري JSON ✓، رفض 4503 عند توقف الخادم ✓.
2. **صفحة `/vcforge` (لوحة تحكم كاملة)**: 8 تبويبات — الحالة/الخادم/النماذج/الإعدادات (ETag)/الجلسة الحية/الأجهزة/السجلات/فحص API — تحكم كامل بإعدادات وضبط وتخصيص وحدة Forge.
3. **صفحة `/forgestream` (بث لحظي جديد عبر Forge مباشرة)**: ميكروفون → WS بروكسي → Forge → صوت محوّل، مع A/B وتسجيل ومعاملات حية وتليمتري — **مستقلة تمامًا عن `/realtime` القديم (بلا أي مساس)**.
4. **اختبارات**: 22 اختبارًا (12 تكامل + 10 وحدة) كلها ناجحة.
5. **دليل**: `VCFORGE.md` جديد + رابط في README.md.

### الرفع
- المستودع: `github.com/Alqudimi/VoiceCall` → فرع `main`
- الكوميت: `8192e85` — المؤلف: `Abdulaziz mohammed Alqudimi <abodx1234freey@gmail.com>` (تم التحقق عبر GitHub API)
