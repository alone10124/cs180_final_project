(() => {
  // Links into the folded appendix open the part they point to
  const unfold = (hash, rescroll) => {
    const target = hash && document.getElementById(decodeURIComponent(hash.slice(1)))
    const details = target && target.closest('details')
    if (!details || details.open) return
    details.open = true
    if (rescroll) requestAnimationFrame(() => target.scrollIntoView())
  }
  unfold(location.hash, true)
  window.addEventListener('hashchange', () => unfold(location.hash, true))
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href^="#"]')
    if (link) unfold(link.hash)
  })

  document.querySelectorAll('.slider input').forEach(input => {
    input.addEventListener('input', () => input.parentElement.style.setProperty('--pos', input.value + '%'))
  })
  // Hero animation: one video per theme, step labels timed to playback
  const hero = document.querySelector('.hero-anim video')
  const step = document.querySelector('.hero-step')
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const steps = [[0, 2.5, '1 · Two photos of an ornament'], [2.5, 7.5, '2 · Each unwarped into a panorama'],
    [7.5, 11.5, '3 · Aligned and stitched'], [11.5, 16.5, '4 · Sharpened']]
  if (hero) {
    const load = () => {
      const theme = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'
      if (hero.dataset.current === theme) return
      const t = hero.currentTime || 0
      const first = !hero.dataset.current
      hero.dataset.current = theme
      // First frame while the video loads, the finished panorama when motion is reduced, none on a mid-loop theme switch
      if (first || reduced) hero.poster = `assets/img/hero_${reduced ? 'poster' : 'start'}_${theme}.jpg`
      else hero.removeAttribute('poster')
      if (reduced) return
      hero.src = hero.dataset[theme]
      hero.addEventListener('loadedmetadata', () => { hero.currentTime = t; hero.play().catch(() => {}) }, { once: true })
    }
    load()
    new MutationObserver(load).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    if (!reduced) {
      const tick = () => {
        const t = hero.currentTime
        const s = steps.find(([a, b]) => t >= a && t < b)
        const on = !!s && t > s[0] + 0.3 && t < s[1] - 0.5 && !hero.paused
        if (s && step.textContent !== s[2] && !step.classList.contains('on')) step.textContent = s[2]
        step.classList.toggle('on', on && step.textContent === s[2])
        requestAnimationFrame(tick)
      }
      requestAnimationFrame(tick)
    }
  }
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return

  if (window.Lenis && window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
    window.projectPageScroll = new Lenis({
      autoRaf: true,
      smoothWheel: true,
      lerp: .1,
      wheelMultiplier: 1
    })

    // A glide still in progress would cancel the native smooth scroll to an in-page anchor
    document.addEventListener('click', event => {
      if (event.target.closest('a[href^="#"]')) window.projectPageScroll.reset()
    })
  }
})()
