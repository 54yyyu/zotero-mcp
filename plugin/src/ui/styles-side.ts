export const SIDE_STYLES = `
.zmc.side-question { position: fixed; inset: 0; padding: var(--s3); gap: var(--s2); }
.zmc .side-context { flex: none; background: var(--paper-raised); border: 1px solid var(--rule); border-radius: var(--r2); }
.zmc .side-context summary { display: flex; align-items: center; gap: var(--s2); padding: var(--s2) var(--s3); list-style: none; cursor: pointer; }
.zmc .side-context summary::-webkit-details-marker { display: none; }
.zmc .side-context summary svg { width: 14px; height: 14px; color: var(--ink-muted); }
.zmc .side-context[open] summary svg { transform: rotate(90deg); }
.zmc .side-context summary strong { flex: none; font-weight: 600; }
.zmc .side-context__preview { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--ink-muted); }
.zmc .side-context[open] .side-context__preview { display: none; }
.zmc .side-context__text { padding: var(--s2) var(--s3); white-space: pre-wrap; overflow-wrap: anywhere; max-height: 32vh; overflow: auto; border-top: 1px solid var(--rule); user-select: text; }
.zmc .side-hint { color: var(--ink-muted); font-size: var(--fs-2); padding-inline: var(--s1); }
.zmc .side-log { flex: 1; min-height: 0; overflow: auto; overscroll-behavior: contain; padding: var(--s1); scrollbar-width: thin; }
.zmc .side-user { width: fit-content; margin-inline-start: auto; }
.zmc .side-answer { margin-block: var(--s3) var(--s5); }
.zmc .side-pending { color: var(--ink-muted); animation: zmc-pulse 1.5s ease-in-out infinite; }
.zmc .side-error { display: flex; align-items: center; gap: var(--s1); flex-wrap: wrap; color: var(--ink-muted); }
.zmc .side-retry { color: var(--link); }
.zmc .side-compose { display: flex; align-items: flex-end; gap: var(--s2); background: var(--paper-raised); border: 1px solid var(--rule-strong); border-radius: var(--r3); padding: var(--s2); box-shadow: var(--shadow); }
.zmc .side-compose:focus-within { border-color: var(--focus); }
.zmc .side-input { min-width: 0; max-height: min(168px, 25vh); margin: var(--s1); }
.zmc .side-input:focus-visible { outline: none; }
`;
