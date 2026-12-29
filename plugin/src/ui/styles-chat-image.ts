export const CHAT_IMAGE_STYLES = `
.zmc button.chat-image {
  display: flex; flex-direction: column; align-items: center; gap: 5px; width: 100%; max-width: 36rem;
  margin: var(--s2) auto; padding: var(--s2); border: 1px solid var(--rule); border-radius: var(--r2);
  background: var(--paper-raised); color: var(--ink-muted); font: 400 var(--fs-3)/1.45 var(--font);
  overflow-wrap: anywhere; cursor: zoom-in;
}
.zmc button.chat-image:hover { border-color: var(--link); }
.zmc .chat-image__thumb { display: block; max-width: 100%; max-height: min(42vh, 380px); object-fit: contain; }
.zmc .chat-image__title { color: var(--link); font-weight: 500; }
.zmc .chat-image__retry { text-decoration: underline; color: var(--link); cursor: pointer; }
.zmc .chat-image-view[open] {
  display: flex; flex-direction: column; position: fixed; inset: 0; width: calc(100vw - 20px); height: calc(100vh - 20px);
  max-width: none; max-height: none; margin: auto; padding: 0; overflow: hidden; border: 1px solid var(--rule);
  border-radius: var(--r2); background: var(--paper); color: var(--ink); font: 400 var(--fs-3)/1.4 var(--font);
}
.zmc .chat-image-view::backdrop { background: rgb(0 0 0 / .6); }
.zmc .chat-image-view__bar, .zmc .chat-image-view__tools, .zmc .chat-image-view__message {
  display: flex; gap: 5px; align-items: center; justify-content: center;
}
.zmc .chat-image-view__bar { padding: var(--s2); background: var(--paper-raised); }
.zmc .chat-image-view__tools { flex: 1; min-width: 0; flex-wrap: wrap; }
.zmc .chat-image-view .btn { padding: 0 var(--s2); min-width: 30px; }
.zmc .chat-image-view .chat-image-view__close { margin-left: auto; font-size: 19px; }
.zmc .chat-image-view__scale { text-align: center; min-width: 5ch; font-variant-numeric: tabular-nums; }
.zmc .chat-image-view__stage {
  display: flex; flex: 1; min-height: 0; overflow: auto; overscroll-behavior: contain; background: var(--paper-sunk);
}
.zmc .chat-image-view__stage:focus-visible { outline-offset: -2px; }
.zmc .chat-image-view__message { margin: auto; flex-wrap: wrap; }
.zmc .chat-image-view img.chat-image-view__image {
  display: block; flex: none; max-width: none; max-height: none; margin: auto; border-radius: 0;
}
`;
