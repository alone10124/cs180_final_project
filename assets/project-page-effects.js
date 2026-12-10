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
