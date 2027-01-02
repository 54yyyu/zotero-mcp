export const TURN_NAV_STYLES = `
.zmc .chat { --turn-width: 21px; }
.zmc .chat:has(.feed--turns) .dock { padding-left: max(var(--s4), calc(var(--turn-width) + 4px)); }
.zmc .feed--turns .feed__inner { padding-left: max(var(--s4), calc(var(--turn-width) + 4px)); }
.zmc .turn-nav {
  position: absolute; left: 0; top: 50%; transform: translateY(-50%); z-index: 3;
  width: var(--turn-width); max-height: min(72%, 480px); overflow: hidden auto;
  overscroll-behavior: contain; scrollbar-width: none; scroll-behavior: auto;
}
.zmc .turn-nav__item {
  display: flex; align-items: center; width: 100%; height: 18px; margin: 0; padding: 0 0 0 5px;
  border: 0; background: none; color: var(--rule-strong); outline-offset: -2px;
}
.zmc .turn-nav__item::before {
  content: ""; display: block; width: 58%; height: 2px; border-radius: var(--pill);
  background: currentColor; transition: width var(--ease), background var(--ease);
}
.zmc .turn-nav__item:is(:hover, :focus-visible) { color: var(--ink-muted); }
.zmc .turn-nav__item[aria-current] { color: var(--ink); }
.zmc .turn-nav__item:is([aria-current], :hover, :focus-visible)::before { width: 90%; }
.zmc .turn-preview {
  pointer-events: none; position: absolute; z-index: 6; left: calc(var(--turn-width) + 3px);
  top: clamp(min(50%, 84px), var(--turn-y), max(50%, 100% - 84px)); transform: translateY(-50%);
  width: min(300px, 100% - var(--turn-width) - 14px); max-height: min(160px, 100% - 8px);
  padding: var(--s2) var(--s3); background: var(--paper-raised); color: var(--ink);
  border: 1px solid var(--rule); border-radius: var(--r2); box-shadow: var(--shadow);
  overflow: hidden; overflow-wrap: anywhere; font-size: var(--fs-3); line-height: 1.45;
}
.zmc .turn-preview__question, .zmc .turn-preview__answer {
  overflow: hidden; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2;
}
.zmc .turn-preview__question { font-weight: 600; }
.zmc .turn-preview__answer { margin-top: var(--s1); color: var(--ink-muted); -webkit-line-clamp: 3; }
@container zmc (max-width: 360px) {
  .zmc .chat { --turn-width: 15px; }
  .zmc .turn-nav__item { padding-left: 3px; }
}
@media (prefers-reduced-motion: reduce) {
  .zmc .turn-nav__item::before { transition: none; }
}
`;
