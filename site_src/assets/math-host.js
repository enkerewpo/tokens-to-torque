(() => {
  const frame=document.querySelector('#math-preview-frame');
  const candidate=document.querySelector('#math-candidate');
  const choice=document.querySelector('#math-theme');
  function sync() {
    const theme=choice.value === 'auto' ? (document.body.classList.contains('quarto-dark') ? 'dark' : 'light') : choice.value;
    frame.contentWindow?.postMessage({type:'math-theme',theme},location.origin);
  }
  candidate.addEventListener('change',()=>{ frame.src=`assets/math-${candidate.value}.html`; });
  choice.addEventListener('change',sync);
  frame.addEventListener('load',sync);
  new MutationObserver(sync).observe(document.body,{attributes:true,attributeFilter:['class']});
  addEventListener('message',e=>{
    if (e.origin!==location.origin || e.source!==frame.contentWindow) return;
    if (e.data?.type==='math-height') frame.style.height=`${Math.min(12000,Math.max(400,e.data.height+24))}px`;
    if (e.data?.type==='math-ready') { window.mathBenchmark=e.data.benchmark; sync(); }
  });
})();
