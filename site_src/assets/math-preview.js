/* Each specimen owns one renderer and one font in a separate browsing context. */
(() => {
  'use strict';
  const spec = window.mathSpecimen;
  const began = performance.now();
  const benchmark = window.mathBenchmark = {
    renderer: spec.renderer, ready: false, status: 'loading', errors: [],
    startedAt: began, timeOrigin: performance.timeOrigin, sampleCount: 8,
    versions: {mathjax: spec.mathjaxVersion, katex: spec.katexVersion}
  };
  const cdn = 'https://cdn.jsdelivr.net/npm/';
  const theme = value => {
    const selected = value === 'auto' || !value
      ? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light') : value;
    document.documentElement.dataset.theme = selected;
  };
  theme(new URLSearchParams(location.search).get('theme'));
  addEventListener('message', e => {
    if (e.origin === location.origin && e.data?.type === 'math-theme') theme(e.data.theme);
  });
  const height = () => {
    if (parent !== window) parent.postMessage({type:'math-height', height:document.documentElement.scrollHeight}, location.origin);
  };
  const resourceError = e => {
    const target = e.target;
    if (target?.src || target?.href) benchmark.errors.push(`Failed resource: ${target.src || target.href}`);
    else if (e.message) benchmark.errors.push(e.message);
  };
  addEventListener('error', resourceError, true);
  addEventListener('unhandledrejection', e => benchmark.errors.push(String(e.reason)));
  function load(url, css=false) {
    return new Promise((resolve,reject) => {
      const node = document.createElement(css ? 'link' : 'script');
      if (css) { node.rel='stylesheet'; node.href=url; }
      else { node.src=url; node.async=true; }
      node.onload=resolve;
      node.onerror=() => reject(new Error(`Failed to load ${url}`));
      document.head.appendChild(node);
    });
  }
  async function render() {
    const nodes = [...document.querySelectorAll('.math-sample')];
    const tex = nodes.map(n => n.textContent);
    if (spec.renderer === 'katex') {
      const base = `${cdn}katex@${spec.katexVersion}/dist/`;
      await Promise.all([load(`${base}katex.min.css`,true),load(`${base}katex.min.js`)]);
      benchmark.engineLoadedMs=performance.now()-began;
      nodes.forEach((node,i) => window.katex.render(tex[i],node,{
        displayMode:node.dataset.display === 'true', throwOnError:true, strict:'ignore', output:'htmlAndMathml'
      }));
    } else {
      window.MathJax = {
        ...spec.mathjaxConfig,
        startup:{typeset:false},
        options:{enableMenu:false}
      };
      await load(`${cdn}mathjax@${spec.mathjaxVersion}/tex-chtml-nofont.js`);
      await MathJax.startup.promise;
      benchmark.engineLoadedMs=performance.now()-began;
      for (let i=0;i<nodes.length;i++) {
        const result=await MathJax.tex2chtmlPromise(tex[i],{display:nodes[i].dataset.display === 'true'});
        nodes[i].replaceChildren(result);
      }
      // Manual conversions return nodes; the document must publish the CHTML
      // layout rules and font-face declarations after those nodes are inserted.
      MathJax.startup.document.updateDocument();
      if (!document.querySelector('#MJX-CHTML-styles')) throw Error('MathJax CHTML stylesheet is missing');
      if (document.querySelector('mjx-merror,[data-mjx-error]')) throw Error('MathJax reported a TeX error');
    }
    benchmark.typesetMs=performance.now()-began;
    // Style/layout discovers the glyph fonts. Waiting on fonts.ready before
    // layout can resolve before any of those font requests have started.
    document.body.getBoundingClientRect();
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    await document.fonts.ready;
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    await document.fonts.ready;
    benchmark.readyMs=performance.now()-began;
    benchmark.navigationToReadyMs=performance.now();
    benchmark.resources = performance.getEntriesByType('resource')
      .filter(r=>/\/(mathjax@|katex@|@mathjax\/)/.test(r.name))
      .map(r=>({url:r.name,transferSize:r.transferSize,encodedBodySize:r.encodedBodySize,
        decodedBodySize:r.decodedBodySize,duration:r.duration,initiatorType:r.initiatorType}));
    benchmark.mathTransferBytes=benchmark.resources.reduce((total,r)=>total+r.transferSize,0);
    benchmark.mathEncodedBytes=benchmark.resources.reduce((total,r)=>total+r.encodedBodySize,0);
    benchmark.mathRequestCount=benchmark.resources.length;
    benchmark.renderedCount=nodes.filter(node => node.querySelector('.katex,mjx-container')).length;
    benchmark.ready=benchmark.renderedCount === nodes.length && benchmark.errors.length === 0;
    benchmark.status=benchmark.ready ? 'ready' : 'error';
    document.querySelector('#math-status').textContent=`${benchmark.renderedCount} 组公式已排版 · ${Math.round(benchmark.readyMs)} ms（当前设备与缓存）`;
    document.documentElement.dataset.mathReady=String(benchmark.ready);
    dispatchEvent(new CustomEvent('math-ready',{detail:benchmark}));
    if (parent!==window) parent.postMessage({type:'math-ready',benchmark},location.origin);
    height();
  }
  render().catch(error => {
    benchmark.errors.push(String(error)); benchmark.status='error';
    document.querySelector('#math-status').textContent='数学排版加载失败，请检查网络或浏览器控制台。';
    console.error(error); height();
  });
  addEventListener('resize',height);
})();
