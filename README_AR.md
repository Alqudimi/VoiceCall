<div dir="rtl">

# VoiceCall — Iraqi Voice Studio (RVC v2)

[![CI](https://github.com/Alqudimi/VoiceCall/actions/workflows/ci.yml/badge.svg)](https://github.com/Alqudimi/VoiceCall/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Alqudimi/VoiceCall/blob/main/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/Alqudimi/VoiceCall?style=social)](https://github.com/Alqudimi/VoiceCall/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/Alqudimi/VoiceCall)](https://github.com/Alqudimi/VoiceCall/issues)

**منصة تحويل صوت RVC v2 مع 26 سير عمل CI**

RVC v2 voice-conversion platform with 26 CI workflows

> بناء وصيانة [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) — Alqudimi Technology · abodx1234freey@gmail.com

---

## جدول المحتويات

- [نظرة عامة](#نظرة-عامة)
- [الميزات الرئيسية](#الميزات-الرئيسية)
- [كيف يعمل](#كيف-يعمل)
- [البدء السريع](#البدء-السريع)
  - [المتطلبات](#المتطلبات)
  - [التثبيت](#التثبيت)
  - [الاستخدام](#الاستخدام)
- [بنية المشروع](#بنية-المشروع)
- [التوثيق](#التوثيق)
- [المساهمة](#المساهمة)
- [الأمان](#الأمان)
- [الترخيص](#الترخيص)
- [الدعم](#الدعم)

## نظرة عامة

Iraqi Voice Studio — منصة تحويل الصوت RVC v2 (v2.0.0, package rvc-platform): voice conversion studio with an extraordinary 26 CI workflows (CI, CodeQL, Docker, docs pages, nightly, PyPI, release drafter, stale, todo-to-issue…).

**VoiceCall — Iraqi Voice Studio (RVC v2)** أحد مشاريع مجموعة [Alqudimi](https://github.com/Alqudimi?tab=repositories) — ذكاء اصطناعي، معالجة لغة عربية، أدوات مطورين، وهندسة قائمة على الأدلة. هذا المستودع يخدم مجال **web** وهو من نوع **webapp**.

**التقنيات المستخدمة:** Python · RVC v2 · Docker · CI/CD

## الميزات الرئيسية

- منصة تحويل صوت RVC v2 (حزمة rvc-platform)
- 26 سير عمل CI احترافية — أكثر المستودعات أتمتةً في الحساب
- نشر Docker وتوثيق على Pages ونشر PyPI
- أمن CodeQL وإصدار تلقائي وإدارة تسميات
- ترخيص MIT

## كيف يعمل

A flagship automation example: every aspect from PR labeling to releases and docs is automated. The RVC core handles voice conversion; the workflows guard quality.

## البدء السريع

### المتطلبات

- طرفية لينكس/ماك (bash)
- أدوات coreutils الأساسية

### التثبيت

```bash
pip install -r requirements.txt
# or docker compose up
```

### الاستخدام

```bash
python app.py  # or per README
```

## بنية المشروع

| المسار | الغرض |
|---|---|
| `src/` | RVC platform code |
| `.github/workflows/` | 26 workflows |
| `Dockerfile` | Container build |

## التوثيق

| المستند | اللغة | الغرض |
|---|---|---|
| [README_AR.md](README_AR.md) | العربية | هذا الملف — الدليل العربي الشامل |
| [README.md](README.md) | English | Project overview in English |
| [docs/GUIDE_AR.md](docs/GUIDE_AR.md) | العربية | الدليل الكامل خطوة بخطوة |
| [docs/GUIDE.md](docs/GUIDE.md) | English | Complete step-by-step guide |
| [docs/FAQ.md](docs/FAQ.md) | عربي + English | الأسئلة الشائعة |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | عربي + English | حل المشاكل الشائعة |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | English | تصميم النظام |
| [docs/SETUP.md](docs/SETUP.md) | English | التهيئة التفصيلية |
| [CONTRIBUTING.md](CONTRIBUTING.md) | English | دليل المساهمة |
| [SECURITY.md](SECURITY.md) | English | سياسة الأمان |

## المساهمة

المساهمات مرحب بها! اقرأ [CONTRIBUTING.md](CONTRIBUTING.md) لمعرفة سير العمل والمعايير. نُقدّر بشكل خاص مساهمات التوثيق بالعربية والإنجليزية معاً.

1. اعمل Fork للمستودع
2. أنشئ فرعاً (`git checkout -b feature/amazing`)
3. ارفع تغييراتك (`git commit -m "إضافة: ميزة رائعة"`)
4. ادفع الفرع (`git push origin feature/amazing`)
5. افتح Pull Request

## الأمان

وجدت مشكلة أمنية؟ اقرأ [SECURITY.md](SECURITY.md) — أبلغ عنها بشكل خاص فقط، وليس عبر المشاكل العامة.

## الترخيص

مرخص بموجب **رخصة MIT** — راجع [LICENSE](LICENSE) للنص الكامل.

```
MIT License — Copyright (c) 2026 Abdulaziz Mohammed Alqudimi
```

## الدعم

- 📖 راجع [التوثيق](#التوثيق) و[الأسئلة الشائعة](docs/FAQ.md) أولاً
- 🐛 [افتح مشكلة](../../issues/new/choose) للأخطاء أو طلبات الميزات
- 📧 راسل المشرف: abodx1234freey@gmail.com
- ⭐ امنح المستودع نجمة إذا ساعدك

---

**[⬆ العودة للأعلى](#readme)**

صُنع بـ ❤️ بواسطة [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · [Alqudimi Technology](https://github.com/Alqudimi)

</div>
