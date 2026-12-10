(() => {
  const root = document.documentElement
  const button = document.querySelector('.theme-toggle')
  const system = window.matchMedia('(prefers-color-scheme: dark)')
  const saved = () => { try { return localStorage.getItem('theme') } catch { return null } }

  const apply = theme => {
    root.dataset.theme = theme
    button.setAttribute('aria-label', theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode')
  }

  apply(saved() || (system.matches ? 'dark' : 'light'))
  system.addEventListener('change', event => { if (!saved()) apply(event.matches ? 'dark' : 'light') })
  button.addEventListener('click', () => {
    const next = root.dataset.theme === 'dark' ? 'light' : 'dark'
    try { localStorage.setItem('theme', next) } catch {}
    apply(next)
  })
})()
