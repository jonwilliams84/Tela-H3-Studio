/* Presentation-only localization. Never pass configuration or generation inputs here. */
(() => {
  'use strict';
  const storageKey = 'tela.ui.language';
  const languages = { en: 'English' };
  const han = /[\u3400-\u9fff]+/g;
  const attributes = ['title', 'placeholder', 'aria-label', 'alt', 'label'];
  const excluded = 'script,style,[data-i18n-skip],#pCliOut,#hudPre';
  const records = new WeakMap();
  const missing = new Set();
  let language = 'en';  // English-only build: language is pinned, the switcher is removed.
  let dictionaries = {};
  let messagePatterns = {};
  let observer;
  const protectedValues = new Map();
  const protectedTokens = new Map();
  function protect(value) {
    value = String(value ?? '');
    if (protectedTokens.has(value)) return protectedTokens.get(value);
    const token = `\ue000${protectedValues.size}\ue001`;
    protectedValues.set(token, value);
    protectedTokens.set(value, token);
    return token;
  }
  function restore(value) {
    return value.replace(/\ue000\d+\ue001/g, token => protectedValues.get(token) ?? token);
  }

  function text(source) {
    if (typeof source !== 'string') return source;
    if (language === 'zh-CN') return restore(source);
    const dictionary = dictionaries[language] || {};
    const trimmed = source.trim();
    if (Object.prototype.hasOwnProperty.call(dictionary, trimmed)) return restore(source.replace(trimmed, dictionary[trimmed]));
    // File paths and filenames are data, even when they contain Chinese UI words.
    const saved = [];
    source = source.replace(/(?:[A-Za-z]:[\\/]|https?:\/\/)[^\s<>"'）)，。：；！？、】》]+|[^\s<>"'\\/]+\.(?:safetensors|gguf|json|png|jpg|jpeg|webp|mp4|mov|mkv|wav|mp3|flac|m4a|ogg)\b/gi,
      value => { saved.push(value); return `\ue002${saved.length - 1}\ue003`; });
    // Prefer complete contextual messages, including when surrounded by icons or punctuation.
    const pattern = messagePatterns[language];
    if (language === 'zh-TW') {
      // Keep Chinese punctuation and spacing, and restore protected values verbatim.
      const translated = pattern ? source.replace(pattern, key => dictionary[key] ?? key) : source;
      return restore(translated).replace(/\ue002(\d+)\ue003/g, (_, index) => saved[index]);
    }
    if (pattern) source = source.replace(pattern, message => dictionary[message]);
    // Technical terms, numbers and model identifiers stay intact between translated clauses.
    return restore(source.replace(han, phrase => {
      if (Object.prototype.hasOwnProperty.call(dictionary, phrase)) return ` ${dictionary[phrase]} `;
      missing.add(phrase);
      return phrase;
    }).replace(/，/g, ', ').replace(/。/g, '. ').replace(/：/g, ': ')
      .replace(/；/g, '; ').replace(/！/g, '!').replace(/？/g, '?')
      .replace(/[（「『]/g, '(').replace(/[）」』]/g, ')')
      .replace(/、/g, ', ').replace(/[^\S\r\n]+/g, ' ')
      .replace(/ +([,.;:!?)])/g, '$1').replace(/([(]) +/g, '$1')
      .replace(/^ | $/g, '')).replace(/\ue002(\d+)\ue003/g, (_, index) => saved[index]);
  }

  function update(node, key, read, write) {
    const current = read();
    let slots = records.get(node);
    if (!slots) { slots = {}; records.set(node, slots); }
    let entry = slots[key];
    if (!entry || current !== entry.rendered) entry = { source: current };
    entry.rendered = text(entry.source);
    slots[key] = entry;
    if (current !== entry.rendered) write(entry.rendered);
  }

  function visit(root) {
    if (root.nodeType === 3) {
      if (!root.parentElement?.closest(excluded + ',textarea')) {
        const key = root.parentElement?.getAttribute('data-i18n-key');
        if (key) root.nodeValue = dictionaries[language]?.[key] ?? root.nodeValue;
        else update(root, 'text', () => root.nodeValue, v => { root.nodeValue = v; });
      }
      return;
    }
    if (root.nodeType !== 1 || root.closest(excluded)) return;
    for (const attr of attributes) {
      if (root.hasAttribute(attr)) {
        update(root, attr, () => root.getAttribute(attr), v => root.setAttribute(attr, v));
      }
    }
    if (root.tagName !== 'TEXTAREA') for (const child of root.childNodes) visit(child);
    // Template contents are inert and must retain their Chinese source for later cloning.
  }

  function observe() {
    observer.observe(document.body, { subtree: true, childList: true, characterData: true,
      attributes: true, attributeFilter: attributes });
  }


  const NOTES_EN = 'Release notes are published on GitHub in Chinese by the author. Use the release '
    + 'link below to read them on the release page; the English UI changes are in the README changelog.';
  function englishOnlyChrome() {
    // The experimental Infinite Canvas is a separate third-party component (Douyin @筑梦空间)
    // that ships Chinese only, so its entry point is removed in this build.
    document.getElementById('btnOpenCanvas')?.remove();
    // The Update dialog shows the author's release notes fetched live from GitHub, in Chinese.
    const notes = document.getElementById('updNotesBox');
    if (notes && /[\u3400-\u9fff]/.test(notes.textContent || '')) notes.textContent = NOTES_EN;
  }

  // Upstream marks a few elements data-i18n-skip, which leaves Chinese in their tooltips.
  // This build still translates those attributes (never inside log panes or textareas).
  const skipAttrSeen = new WeakMap();
  function translateSkippedAttributes(root) {
    if (!root || root.nodeType !== 1 && root.nodeType !== 9) return;
    const scope = root.nodeType === 9 ? root : root;
    const nodes = [];
    if (scope.matches?.('[data-i18n-skip]')) nodes.push(scope);
    scope.querySelectorAll?.('[data-i18n-skip]').forEach(el => nodes.push(el));
    for (const el of nodes) {
      if (el.closest('#pCliOut, #hudPre, textarea, .language-switch')) continue;
      for (const attr of attributes) {
        if (!el.hasAttribute(attr)) continue;
        const raw = el.getAttribute(attr);
        if (!raw || !/[\u3400-\u9fff]/.test(raw)) continue;
        const rendered = text(raw);
        if (rendered !== raw) el.setAttribute(attr, rendered);
      }
      // Their inner text is skipped too (e.g. the "Not uploaded" placeholder chips).
      const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        if (node.parentElement?.closest('script,style,textarea')) continue;
        const raw = node.nodeValue || '';
        if (!/[\u3400-\u9fff]/.test(raw)) continue;
        const rendered = text(raw);
        if (rendered !== raw) node.nodeValue = rendered;
      }
    }
  }

  function refresh() {
    observer?.disconnect();
    visit(document.body);
    translateSkippedAttributes(document);
    document.documentElement.lang = language;
    document.querySelectorAll('[data-language]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.language === language));
    });
    // English-only build: drop the 简体/繁體 switcher entirely.
    document.querySelectorAll('.language-switch').forEach(node => node.remove());
    englishOnlyChrome();
    if (observer) observe();
  }

  function setLanguage(next) {
    if (!Object.prototype.hasOwnProperty.call(languages, next)) return;
    language = next;
    try { localStorage.setItem(storageKey, language); } catch { /* Session-only fallback. */ }
    refresh();
  }

  // Read source labels before temporarily replacing a button's label during asynchronous work.
  function sourceText(element) {
    return [...element.childNodes].map(node =>
      records.get(node)?.text?.source ?? node.textContent).join('');
  }
  function taskText(value) {
    return /\[(?:PROMPT UTF-8|CMD|ENV)\]/.test(value || '') ? protect(value) : value;
  }

  const ready = Promise.all(Object.keys(languages).map(async locale => {
    const response = await fetch(`/static/locales/${locale}.json`);
    if (!response.ok) throw new Error(`Could not load ${locale} translations`);
    dictionaries[locale] = await response.json();
    const messages = Object.keys(dictionaries[locale]).filter(key => /[\u3400-\u9fff]/.test(key) && /[^\u3400-\u9fff]/.test(key));
    messages.sort((a, b) => b.length - a.length);
    if (messages.length || locale === 'zh-TW') {
      const parts = messages.map(key => key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
      if (locale === 'zh-TW') parts.push('[\\u3400-\\u9fff]+');
      messagePatterns[locale] = new RegExp(parts.join('|'), 'g');
    }
  })).catch(error => {
    console.error(error);
  });

  window.I18n = { ready, text, protect, taskText, setLanguage, sourceText, refresh, missing,
    get language() { return language; } };
  document.addEventListener('DOMContentLoaded', async () => {
    await ready;
    observer = new MutationObserver(changes => {
      observer.disconnect();
      // Only inspect changed subtrees, not the whole application on every log update.
      const roots = new Set();
      for (const change of changes) {
        if (change.type === 'childList') change.addedNodes.forEach(node => roots.add(node));
        else roots.add(change.target);
      }
      roots.forEach(node => { visit(node); translateSkippedAttributes(node); });
      englishOnlyChrome();
      observe();
    });
    refresh();
  });
})();
