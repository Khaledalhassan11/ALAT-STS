/**
 * Puts the Alat voice assistant on any page:
 *
 *   <script src="https://YOUR-SERVER/widget.js" data-lang="ar" defer></script>
 *
 * Adds a button in the corner that opens the assistant in a panel. The site
 * must be listed in EMBED_ORIGINS on the server, and served over https.
 * data-lang is "ar" or "en"; left out, it follows the page's own language.
 */
(() => {
  const script = document.currentScript;
  const base = new URL(script.src).origin;
  const lang = (script.dataset.lang || document.documentElement.lang || "ar").startsWith("en") ? "en" : "ar";
  const text = {
    en: { open: "Talk to Alat", close: "Close the assistant" },
    ar: { open: "تحدث مع آلات", close: "إغلاق المساعد" },
  }[lang];

  // A shadow root, so neither page's styles reach the other's.
  const host = document.createElement("div");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
    <style>
      :host { all: initial; }
      * { box-sizing: border-box; }
      .panel, .launch { position: fixed; inset-inline-end: 20px; z-index: 2147483000; }
      .launch { bottom: 20px; display: flex; align-items: center; gap: 12px; min-height: 52px; padding: 0 20px;
        border: 0; border-radius: 4px; background: #09dac5; color: #031b27; cursor: pointer;
        font: 500 16px/1 "Readex Pro", "Segoe UI", system-ui, sans-serif; box-shadow: 0 6px 24px rgb(3 27 39 / .28); }
      .launch:hover { background: #3be6d5; }
      .launch:focus-visible { outline: 3px solid #031b27; outline-offset: 3px; }
      .launch svg { width: 26px; height: 18px; }
      .panel { bottom: 84px; width: min(400px, calc(100vw - 40px)); height: min(680px, calc(100vh - 110px));
        border: 0; border-radius: 6px; background: #031b27; box-shadow: 0 18px 60px rgb(3 27 39 / .38); }
      [hidden] { display: none !important; }
      /* On a phone the panel takes the screen, and the button becomes its closing bar. */
      @media (max-width: 480px) {
        .panel { inset: 0; width: 100%; height: calc(100% - 52px); border-radius: 0; box-shadow: none; }
        .launch[aria-expanded="true"] { inset: auto 0 0; justify-content: center; border-radius: 0; box-shadow: none; }
      }
    </style>
    <button class="launch" type="button" aria-expanded="false">
      <svg viewBox="0 0 29 20" fill="currentColor" aria-hidden="true"><path d="M14.4445 1.04157L0.75 14.4792L5.31611 18.9547L9.87838 14.4792L14.4445 10L19.0106 14.4792L23.5729 18.9547L28.139 14.4792L14.4445 1.04157Z"/><path d="M14.4445 18.9547L19.0106 14.4792H9.87838L14.4445 18.9547Z"/></svg>
      <span></span>
    </button>`;
  const button = root.querySelector(".launch");
  const label = button.querySelector("span");
  label.textContent = text.open;
  button.dir = lang === "ar" ? "rtl" : "ltr";
  host.dir = document.documentElement.dir || (lang === "ar" ? "rtl" : "ltr");

  /** @type {HTMLIFrameElement | null} */
  let panel = null;
  button.addEventListener("click", () => {
    if (panel) {
      // Taken off the page rather than hidden: that hangs up and frees the microphone.
      panel.remove();
      panel = null;
    } else {
      panel = document.createElement("iframe");
      panel.className = "panel";
      panel.title = text.open;
      panel.allow = "microphone; autoplay; speaker-selection";
      panel.src = `${base}/?embed=1&lang=${lang}`;
      root.append(panel);
    }
    label.textContent = panel ? text.close : text.open;
    button.setAttribute("aria-expanded", String(Boolean(panel)));
  });

  const add = () => document.body.append(host);
  if (document.body) add();
  else addEventListener("DOMContentLoaded", add);
})();
