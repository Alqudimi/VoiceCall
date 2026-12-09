/* ============================================================
   theme.js — إدارة الثيم الفاتح/الداكن (Atelier)
   الافتراضي الآن: الفاتح الورقي. الداكن اختياري.
   ============================================================ */

const THEME_KEY = "ivs_theme";

export function getTheme() {
  try {
    const v = localStorage.getItem(THEME_KEY);
    if (v === "light" || v === "dark") return v;
  } catch { /* ignore */ }
  return "light";
}

export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "light" ? "#fbf9f4" : "#1b1c19");
}

export function setTheme(theme) {
  try { localStorage.setItem(THEME_KEY, theme); } catch { /* ignore */ }
  applyTheme(theme);
}

export function toggleTheme() {
  const next = getTheme() === "dark" ? "light" : "dark";
  setTheme(next);
  return next;
}

applyTheme(getTheme());
