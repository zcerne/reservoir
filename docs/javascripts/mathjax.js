// MathJax 3 (SVG output: no web-font downloads) for pymdownx.arithmatex generic mode
window.MathJax = {
  tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]], processEscapes: true, processEnvironments: true },
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" }
};
if (typeof document$ !== "undefined") {
  document$.subscribe(() => {
    if (!window.MathJax || !MathJax.typesetPromise) return;
    MathJax.typesetClear(); MathJax.texReset(); MathJax.typesetPromise();
  });
}
