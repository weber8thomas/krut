type Child = Node | string | null | undefined | false
type Props = Record<string, unknown>

/** Crée un élément : h('button', { class: 'x', onclick: f }, 'texte'). */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Props = {}, ...kids: Child[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag)
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v as EventListener)
    else if (k === 'class') e.className = String(v)
    else e.setAttribute(k, v === true ? '' : String(v))
  }
  e.append(...kids.filter((c): c is Node | string => !!c))
  return e
}
