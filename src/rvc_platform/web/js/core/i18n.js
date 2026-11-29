/* ============================================================
   i18n.js — نظام ثنائي اللغة (عربي RTL + إنجليزي LTR)
   ------------------------------------------------------------
   - اللغة تُقرأ من localStorage عند تحميل الوحدة (قبل أي
     استدعاء S) وتُطبق على <html lang/dir> فورًا.
   - تبديل اللغة يحفظ الاختيار ثم يعيد تحميل الصفحة لضمان
     إعادة بناء كل النصوص بشكل متسق (صفحات محلية سريعة).
   - S(ar, en) تُستخدم inline في كل نص بالواجهة.
   ============================================================ */

export const LANG_KEY = "ivs_lang";

function readLang() {
  try {
    const v = localStorage.getItem(LANG_KEY);
    return v === "en" ? "en" : "ar";
  } catch {
    return "ar";
  }
}

/** اللغة الحالية — تُثبَّت عند تحميل الوحدة (ar افتراضيًا). */
export let LANG = readLang();

/** اختصار النص المزدوج: S("عربي", "English") */
export function S(ar, en) {
  return LANG === "en" ? en : ar;
}

/** كود اللغة الحالية: "ar" | "en" */
export function lang() {
  return LANG;
}

export function isRTL() {
  return LANG === "ar";
}

/** ضبط خصائص الاتجاه واللغة على عنصر <html> — تُستدعى فور التحميل. */
export function applyDocumentLang() {
  const html = document.documentElement;
  html.lang = LANG;
  html.dir = LANG === "ar" ? "rtl" : "ltr";
  html.dataset.lang = LANG;
}

/** تبديل اللغة (يحفظ ثم يعيد التحميل لضمان الاتساق الكامل). */
export function setLang(next) {
  const v = next === "en" ? "en" : "ar";
  try { localStorage.setItem(LANG_KEY, v); } catch { /* ignore */ }
  if (v !== LANG) {
    location.reload();
  }
}

applyDocumentLang();
