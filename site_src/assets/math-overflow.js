/* Presentation only: retain the original math and table text. */
(() => {
  const regions = new Map();
  function keepTableTails() {
    document.querySelectorAll('main table:not(.attn-grid) td, main table:not(.attn-grid) th').forEach(cell => {
      if (cell.querySelector('.table-keep')) return;
      const nodes = [...cell.childNodes];
      let end = nodes.length - 1;
      while (end >= 0 && nodes[end].nodeType === 3 && /^[\s）)。，、,；;]*$/.test(nodes[end].textContent)) end--;
      if (end < 0 || !nodes[end].matches?.('span.math.inline')) return;
      let start = end;
      while (start >= 2 && nodes[start - 1].nodeType === 3 && /^[\s、，,]+$/.test(nodes[start - 1].textContent) && nodes[start - 2].matches?.('span.math.inline')) start -= 2;
      // A short word preceding a list of symbols belongs with that list.
      let first = nodes[start];
      if (start > 0 && nodes[start - 1].nodeType === 3) {
        const text = nodes[start - 1];
        const match = text.textContent.match(/([\p{Script=Han}A-Za-z0-9]{2,8}[、，,]\s*)$/u);
        if (match) first = text.splitText(text.textContent.length - match[0].length);
      }
      const span = document.createElement('span');
      span.className = 'table-keep';
      cell.insertBefore(span, first);
      while (span.nextSibling) span.append(span.nextSibling);
    });
  }
  function enhance() {
    keepTableTails();
    document.querySelectorAll('main .katex-display, main mjx-container[display="true"]').forEach(region => {
      if (regions.has(region)) return;
      const shell = document.createElement('div');
      shell.className = 'math-scroll-shell';
      region.before(shell); shell.append(region);
      const controls = document.createElement('div'); controls.className = 'math-scroll-controls';
      controls.hidden = true;
      const left = document.createElement('button'); left.type = 'button'; left.textContent = '←'; left.setAttribute('aria-label', '向左滚动公式');
      const label = document.createElement('span'); label.textContent = '左右滚动查看完整公式';
      const right = document.createElement('button'); right.type = 'button'; right.textContent = '→'; right.setAttribute('aria-label', '向右滚动公式');
      controls.append(left, label, right); shell.append(controls);
      function update() {
        const wide = region.scrollWidth > region.clientWidth + 2;
        controls.hidden = !wide;
        if (wide) { region.tabIndex = 0; region.setAttribute('aria-label', '公式，可横向滚动'); }
        else { region.removeAttribute('tabindex'); region.removeAttribute('aria-label'); }
        left.disabled = region.scrollLeft <= 1;
        right.disabled = region.scrollLeft >= region.scrollWidth - region.clientWidth - 1;
      }
      [left, right].forEach((button, i) => button.addEventListener('click', () => region.scrollBy({left: (i ? 1 : -1) * region.clientWidth * .8, behavior: 'auto'})));
      region.addEventListener('scroll', update, {passive: true});
      regions.set(region, update); new ResizeObserver(update).observe(region); update();
    });
    regions.forEach(update => update());
  }
  let pending = false;
  function schedule() { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; enhance(); }); } }
  window.t2tMathOverflow = {enhance};
  function start() {
    enhance(); document.fonts.ready.then(schedule);
    new MutationObserver(schedule).observe(document.querySelector('main') || document.body, {childList: true, subtree: true});
    window.addEventListener('resize', schedule); window.addEventListener('load', schedule);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
