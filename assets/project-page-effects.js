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

  // Arriving from the other page with a #target: land on it again once images have loaded and moved the layout
  window.addEventListener('load', () => {
    const target = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)))
    if (!target) return
    const land = () => {
      const lenis = window.projectPageScroll
      if (lenis) { lenis.resize(); lenis.scrollTo(target, { immediate: true, force: true }) }
      else target.scrollIntoView()
    }
    requestAnimationFrame(land)
    setTimeout(land, 400)
  })

  // Moving between the report and the appendix page.
  // Browsers with cross-document view transitions cross-fade on their own (see @view-transition in style.css),
  // the others get a short fade-out here.
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const nativeFade = 'onpagereveal' in window
  const go = href => {
    const back = !href.startsWith('appendix.html')
    try { sessionStorage.setItem('page-switch', JSON.stringify({ t: Date.now(), back })) } catch (e) {}
    if (reducedMotion || nativeFade) { location.href = href; return }
    document.documentElement.classList.toggle('going-back', back)
    document.body.classList.add('leaving')
    setTimeout(() => { location.href = href }, 450)
  }
  window.addEventListener('pageshow', () => document.body.classList.remove('leaving'))
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href="appendix.html"], a.back, #to-report')
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return
    event.preventDefault()
    go(link.getAttribute('href'))
  })

  // After switching pages, hold the new page still until the gesture that caused the switch has ended,
  // so leftover wheel or trackpad momentum does not carry on scrolling the destination
  const page = url => (new URL(url, location.href).pathname.match(/appendix\.html$/) ? 'appendix' : 'report')
  const settle = () => {
    let info = null
    try { info = JSON.parse(sessionStorage.getItem('page-switch')); sessionStorage.removeItem('page-switch') } catch (e) {}
    if (info && Date.now() - info.t > 4000) info = null
    // A prerendered page may not see that flag, so also ask the Navigation API where we came from
    const from = window.navigation?.activation?.from?.url
    if (!info && from && page(from) !== page(location.href) && window.navigation.activation.navigationType === 'push') {
      info = { back: page(location.href) === 'report' }
    }
    if (!info && !window.__hold) return
    const start = performance.now()
    if (!window.__hold) {
      window.__holdLast = start
      window.__hold = e => { window.__holdLast = performance.now(); e.preventDefault(); e.stopImmediatePropagation() }
      window.addEventListener('wheel', window.__hold, { passive: false, capture: true })
      window.addEventListener('touchmove', window.__hold, { passive: false, capture: true })
    }
    window.projectPageScroll?.stop()
    const check = () => {
      const now = performance.now()
      // At least half a second, and at least a quarter second after the last input
      if (now - start < 500 || now - window.__holdLast < 250) return requestAnimationFrame(check)
      window.removeEventListener('wheel', window.__hold, { capture: true })
      window.removeEventListener('touchmove', window.__hold, { capture: true })
      window.__hold = null
      window.projectPageScroll?.start()
    }
    requestAnimationFrame(check)
  }
  // A prerendered page runs its scripts early, so wait until it is actually shown
  if (document.prerendering) document.addEventListener('prerenderingchange', () => settle(), { once: true })
  else settle()
  window.addEventListener('pageshow', e => { if (e.persisted) settle() })

  // Load the other page in the background once its card is in view, so the switch is instant
  const speculate = (card, mode) => {
    if (!card || !HTMLScriptElement.supports?.('speculationrules')) return
    const io = new IntersectionObserver(entries => {
      if (!entries.some(e => e.isIntersecting)) return
      io.disconnect()
      const rules = document.createElement('script')
      rules.type = 'speculationrules'
      rules.textContent = JSON.stringify({ [mode]: [{ urls: [card.getAttribute('href').split('#')[0]] }] })
      document.head.append(rules)
    }, { rootMargin: '0px 0px 1200px 0px' })
    io.observe(card)
  }

  // Pulling past an end of the page: down at the bottom of the report, up at the top of the appendix.
  // Only a gesture that starts at the edge counts, so momentum that merely lands there does nothing.
  const pullPast = (card, dir) => {
    if (!card) return
    let target = 0, shown = 0, lastInput = 0, lastWheel = 0, fresh = false, gone = false, touchY = null
    const atEdge = () => dir > 0
      ? window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4
      : window.scrollY <= 2
    const add = (amount, now) => {
      if (gone) return
      target = Math.min(1, target + amount)
      lastInput = now
      if (target >= 1) { gone = true; go(card.getAttribute('href')) }
    }
    let lastDelta = 0, decaying = false
    window.addEventListener('wheel', e => {
      const now = performance.now()
      const gap = now - lastWheel
      lastWheel = now
      const d = (e.deltaMode ? e.deltaY * 16 : e.deltaY) * dir
      const prev = lastDelta
      lastDelta = d
      // A new swipe starts after a pause, or speeds up again while the last one's momentum is fading out.
      // Only a swipe that starts at the edge counts.
      const newSwipe = gap > 100 || (decaying && d > 4 && d > prev * 1.4)
      decaying = gap <= 100 && d < prev
      if (!atEdge()) { fresh = false; return }
      if (newSwipe) fresh = true
      if (fresh && d > 0) add(d / 260, now)
    }, { passive: true })
    window.addEventListener('touchstart', e => { touchY = e.touches[0].clientY; fresh = atEdge() }, { passive: true })
    window.addEventListener('touchmove', e => {
      if (touchY === null) return
      const d = (touchY - e.touches[0].clientY) * dir
      touchY = e.touches[0].clientY
      if (fresh && atEdge() && d > 0) add(d / 180, performance.now())
    }, { passive: true })
    const keys = dir > 0 ? [' ', 'PageDown', 'ArrowDown', 'End'] : ['PageUp', 'ArrowUp', 'Home']
    window.addEventListener('keydown', e => {
      if (atEdge() && keys.includes(e.key) && !(e.key === ' ' && e.shiftKey)) add(1, performance.now())
    })
    const tick = () => {
      const now = performance.now()
      if (!gone && target > 0 && now - lastInput > 220) target = Math.max(0, target - 0.035)
      shown += (target - shown) * 0.25
      if (Math.abs(target - shown) < 0.001) shown = target
      card.style.setProperty('--pull', shown.toFixed(3))
      card.classList.toggle('pulling', shown > 0.01)
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  }
  const toAppendix = document.getElementById('to-appendix'), toReport = document.getElementById('to-report')
  pullPast(toAppendix, 1)
  pullPast(toReport, -1)
  speculate(toAppendix, 'prerender')
  speculate(toReport, 'prefetch')

  // Eased wheel scrolling on desktop
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
  if (window.Lenis && window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
    window.projectPageScroll = new Lenis({ autoRaf: true, smoothWheel: true, lerp: .1, wheelMultiplier: 1 })
    // A glide still in progress would cancel the native smooth scroll to an in-page anchor
    document.addEventListener('click', event => {
      if (event.target.closest('a[href^="#"]')) window.projectPageScroll.reset()
    })
  }
})()
