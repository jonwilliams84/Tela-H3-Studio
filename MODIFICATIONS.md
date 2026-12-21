# Modifications in this fork

Upstream: https://github.com/panxxpan/Tela-H3-Studio (Tela Studio v0.5.7, commit 2c617b2)
Licence: Source-Available Community License v1.1. This fork is for personal, non-commercial
use. `LICENSE`, `studio/STUDIO_LICENSE.txt`, the author attributions, the anti-scam notices,
the official repository links and the integrity modules
(`studio/core/integrity_guard.py` and the signed `studio/integrity_manifest.json`) are kept
intact, and none of the ten files pinned by the signed manifest has been edited.
Modifications are listed here, branch by branch, as required by clause 5(c).

## Branch `feat/english-only-ui`

Makes the workbench display in English with no Chinese text, without touching any
manifest-pinned file.

- `studio/static/i18n.js` (not tracked by the integrity manifest)
  - language pinned to `en`; the `localStorage` and `navigator.language` overrides removed,
    because upstream falls back to `zh-CN` for any browser that is not set to Chinese or
    English
  - the 简体 / 繁體 language switcher removed from the top bar
  - the experimental Infinite Canvas entry (`#btnOpenCanvas`) removed: that component is a
    separate third-party bundle (Douyin @筑梦空间) with 198 distinct Chinese strings that
    never passes through the translation layer
  - elements marked `data-i18n-skip` now have their text and attributes translated too, minus
    log panes, textareas and the removed switcher, which fixes the tooltips left in Chinese
    upstream
  - the Update dialog's release-notes block is replaced with an English pointer, because the
    notes are fetched live from the author's GitHub release body and published in Chinese
- `studio/static/locales/en.json`: added six entries for strings Studio composes at runtime
  (the gallery headings built from `之前生成的…作品（…）` and the `最近…（点击回看 / 复用参数）`
  family), which had no English entry and therefore rendered in Chinese
- `studio/i18n.py`: `request_language()` always resolves to `en` and `message()` defaults to
  `en`, so backend dialogs and the startup console are English instead of falling back to
  `zh-CN`

## Branch `feat/remote-engine`

Adds an engine mode that submits work to a `tela serve` instance over HTTP instead of
spawning the local `bin/tela` binary. See `docs/REMOTE_ENGINE.md` on that branch.
