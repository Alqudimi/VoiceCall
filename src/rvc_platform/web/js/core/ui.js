/* ============================================================
   ui.js — عناصر الواجهة التفاعلية: توستات + نوافذ منبثقة
   ============================================================ */

import { S } from "./i18n.js";
import { el, clear } from "./dom.js";

/* ------------------------------ التوستات ------------------------------ */

let lastToast = { key: "", at: 0 };

export function toast(message, type = "info", timeoutMs = 0, options = {}) {
  const root = document.getElementById("toasts");
  if (!root) { console.log(`[toast:${type}]`, message); return; }

  /* منع التكرار الفوري للرسالة نفسها */
  const key = `${type}::${message}`;
  const now = Date.now();
  if (key === lastToast.key && now - lastToast.at < 1500) return;
  lastToast = { key, at: now };

  while (root.children.length >= 5) root.firstElementChild.remove();

  const iconName = type === "ok" || type === "success" ? "check"
    : type === "warn" ? "alert"
    : type === "error" ? "alert" : "info";
  const cls = type === "success" ? "ok" : type;

  const box = el("div", { class: `toast ${cls}` }, [
    (() => { const i = el("span"); i.innerHTML = `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="${iconPath(iconName)}"/></svg>`; return i; })(),
    el("div", { class: "grow", style: "word-break:break-word" }, [String(message)]),
  ]);

  if (options.actionLabel && typeof options.onAction === "function") {
    box.append(el("button", {
      class: "toast-action",
      type: "button",
      onclick: () => { options.onAction(); dismiss(); },
    }, [options.actionLabel]));
  }

  box.append(el("button", {
    class: "toast-x", type: "button", "aria-label": S("إغلاق", "Close"),
    onclick: () => dismiss(),
  }, [textSvg()]));

  const ttl = timeoutMs || (type === "error" ? 9000 : 4500);
  const timer = setTimeout(dismiss, ttl);

  function dismiss() {
    clearTimeout(timer);
    if (!box.isConnected) return;
    box.classList.add("leaving");
    setTimeout(() => box.remove(), 150);
  }

  root.append(box);
}

function textSvg() {
  const span = document.createElement("span");
  span.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="m5 5 14 14"/><path d="m19 5-14 14"/></svg>`;
  return span;
}

function iconPath(name) {
  return name === "check" ? "m4 12.5 5 5L20 6.5"
    : name === "alert" ? "M12 3 2 20h20L12 3z M12 10v4 M12 17.5v.5"
    : "M12 11v5 M12 8v.5 M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z";
}

/* ------------------------------ نافذة التأكيد ------------------------------ */

export function confirmDialog({ title, message, confirmText, cancelText, danger = false } = {}) {
  return new Promise((resolve) => {
    const root = document.getElementById("modal-root");
    if (!root) { resolve(false); return; }

    const okBtn = el("button", {
      class: `btn ${danger ? "danger" : "primary"}`,
      type: "button",
    }, [confirmText || S("تأكيد", "Confirm")]);
    const cancelBtn = el("button", { class: "btn ghost", type: "button" }, [cancelText || S("إلغاء", "Cancel")]);

    const backdrop = el("div", { class: "modal-backdrop" }, [
      el("div", {
        class: "modal", role: "dialog", "aria-modal": "true",
        "aria-label": title || S("تأكيد", "Confirm"),
      }, [
        el("h3", {}, [title || S("تأكيد", "Confirm")]),
        el("div", { class: "modal-body" }, [String(message ?? "")]),
        el("div", { class: "modal-actions" }, [cancelBtn, okBtn]),
      ]),
    ]);

    function close(result) {
      document.removeEventListener("keydown", onKey, true);
      backdrop.remove();
      resolve(result);
    }

    function onKey(ev) {
      if (ev.key === "Escape") { ev.stopPropagation(); close(false); }
      if (ev.key === "Tab") {
        ev.preventDefault();
        const focusables = [okBtn, cancelBtn];
        const idx = focusables.indexOf(document.activeElement);
        const next = ev.shiftKey
          ? focusables[(idx - 1 + focusables.length) % focusables.length]
          : focusables[(idx + 1) % focusables.length];
        next.focus();
      }
      if (ev.key === "Enter" && document.activeElement !== cancelBtn) { ev.preventDefault(); close(true); }
    }

    okBtn.addEventListener("click", () => close(true));
    cancelBtn.addEventListener("click", () => close(false));
    backdrop.addEventListener("mousedown", (ev) => { if (ev.target === backdrop) close(false); });
    document.addEventListener("keydown", onKey, true);

    root.append(backdrop);
    okBtn.focus();
  });
}

/* ------------------------------ نافذة عامة بمحتوى مخصص ------------------------------ */

export function openModal(contentNode, { title = "", onClose = null, wide = false } = {}) {
  const root = document.getElementById("modal-root");
  if (!root) return () => {};

  const closeBtn = el("button", { class: "icon-btn", type: "button", "aria-label": S("إغلاق", "Close") });
  closeBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="m5 5 14 14"/><path d="m19 5-14 14"/></svg>`;

  const backdrop = el("div", { class: "modal-backdrop" }, [
    el("div", {
      class: "modal", role: "dialog", "aria-modal": "true",
      style: wide ? "width:min(760px, 100%)" : "",
    }, [
      el("div", { class: "row between" }, [
        el("h3", {}, [title]),
        closeBtn,
      ]),
      contentNode,
    ]),
  ]);

  function close() {
    document.removeEventListener("keydown", onKey, true);
    backdrop.remove();
    if (onClose) onClose();
  }

  function onKey(ev) { if (ev.key === "Escape") { ev.stopPropagation(); close(); } }

  closeBtn.addEventListener("click", close);
  backdrop.addEventListener("mousedown", (ev) => { if (ev.target === backdrop) close(); });
  document.addEventListener("keydown", onKey, true);

  root.append(backdrop);
  return close;
}
