(function () {
  "use strict";

  function reveal() {
    var els = document.querySelectorAll(".reveal");
    if (!("IntersectionObserver" in window)) {
      [].forEach.call(els, function (e) { e.classList.add("in"); });
      return;
    }
    var io = new IntersectionObserver(function (rows) {
      rows.forEach(function (r) { if (r.isIntersecting) { r.target.classList.add("in"); io.unobserve(r.target); } });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
    [].forEach.call(els, function (e) { io.observe(e); });
  }

  function nav() {
    var links = [].slice.call(document.querySelectorAll(".navlink"));
    var secs = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
    function mark() {
      var y = window.scrollY + 120, best = 0;
      secs.forEach(function (s, i) { if (s && s.offsetTop <= y) best = i; });
      links.forEach(function (a, i) { a.classList.toggle("active", i === best); });
    }
    window.addEventListener("scroll", mark, { passive: true });
    mark();
  }

  function tables() {
    [].forEach.call(document.querySelectorAll("table[data-sortable]"), function (tb) {
      var body = tb.tBodies[0];
      var heads = [].slice.call(tb.tHead.rows[0].cells);
      var lower = (tb.getAttribute("data-lower") || "").split(",").map(Number);

      function bars() {
        heads.forEach(function (h, c) {
          if (c === 0) return;
          var cells = [].slice.call(body.rows).map(function (r) { return r.cells[c]; });
          var vals = cells.map(function (d) { return parseFloat(d.getAttribute("data-v")); });
          var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
          cells.forEach(function (d, i) {
            var bar = d.querySelector(".cellbar");
            var f = hi === lo ? 1 : (vals[i] - lo) / (hi - lo);
            if (lower.indexOf(c) >= 0) f = 1 - f;
            bar.style.width = (8 + 92 * f).toFixed(1) + "%";
          });
        });
      }

      heads.forEach(function (h, c) {
        h.classList.add("sortable");
        h.addEventListener("click", function () {
          var desc = !h.classList.contains("desc");
          heads.forEach(function (o) { o.classList.remove("asc", "desc"); });
          h.classList.add(desc ? "desc" : "asc");
          var rows = [].slice.call(body.rows);
          rows.sort(function (a, b) {
            var x = a.cells[c], y = b.cells[c];
            if (c === 0) return (desc ? -1 : 1) * x.textContent.localeCompare(y.textContent);
            return (desc ? -1 : 1) * (parseFloat(y.getAttribute("data-v")) - parseFloat(x.getAttribute("data-v")));
          });
          rows.forEach(function (r) { body.appendChild(r); });
        });
      });

      [].forEach.call(body.querySelectorAll("td"), function (d) {
        if (d.cellIndex === 0) return;
        d.setAttribute("data-v", parseFloat(d.textContent));
        var b = document.createElement("span");
        b.className = "cellbar";
        b.style.width = "0%";
        d.appendChild(b);
      });
      if ("IntersectionObserver" in window) {
        new IntersectionObserver(function (rows, o) {
          rows.forEach(function (r) { if (r.isIntersecting) { bars(); o.disconnect(); } });
        }, { threshold: 0.15 }).observe(tb);
      } else { bars(); }
    });
  }

  var MODES = [
    { label: "Surface normals", base: "ss_n", top: "opda_n" },
    { label: "Rendering", base: "ss", top: "opda" }
  ];

  function viewer(data) {
    var root = document.getElementById("viewer");
    if (!root || !data.length) return;
    var set = 0, item = 0, mode = 0, split = 50;

    var dtabs = root.querySelector("#dtabs"),
        ftabs = root.querySelector("#ftabs"),
        thumbs = root.querySelector("#thumbs"),
        stage = root.querySelector("#stage"),
        base = root.querySelector("#base"),
        top = root.querySelector("#top"),
        meta = root.querySelector("#meta");

    function tab(text, parent, pick) {
      var b = document.createElement("button");
      b.className = "tab";
      b.textContent = text;
      b.onclick = pick;
      parent.appendChild(b);
    }

    data.forEach(function (d, i) { tab(d.label, dtabs, function () { set = i; item = 0; sync(); }); });
    MODES.forEach(function (m, i) { tab(m.label, ftabs, function () { mode = i; sync(); }); });

    function sync() {
      var d = data[set], it = d.items[item], m = MODES[mode];
      base.src = it[m.base];
      top.src = it[m.top];
      meta.innerHTML = d.label + ", evaluation view " + (item + 1) + " of " + d.items.length +
                       ". Mean F score at 25 mm over three seeds: SparseSurf <b>" + d.f.ss +
                       "</b>, OPDA <b>" + d.f.opda + "</b>";
      [].forEach.call(dtabs.children, function (b, i) { b.classList.toggle("active", i === set); });
      [].forEach.call(ftabs.children, function (b, i) { b.classList.toggle("active", i === mode); });
      thumbs.innerHTML = "";
      d.items.forEach(function (x, i) {
        var b = document.createElement("button");
        b.className = i === item ? "active" : "";
        b.innerHTML = '<img src="' + x.thumb + '" alt="photograph of evaluation view ' + (i + 1) + '">';
        b.onclick = function () { item = i; sync(); };
        thumbs.appendChild(b);
      });
    }

    function drag(e) {
      var r = stage.getBoundingClientRect();
      var x = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
      split = Math.max(0, Math.min(100, (x / r.width) * 100));
      stage.style.setProperty("--split", split + "%");
    }
    var down = false;
    stage.addEventListener("mousedown", function (e) { down = true; drag(e); e.preventDefault(); });
    window.addEventListener("mousemove", function (e) { if (down) drag(e); });
    window.addEventListener("mouseup", function () { down = false; });
    stage.addEventListener("touchstart", function (e) { down = true; drag(e); }, { passive: true });
    stage.addEventListener("touchmove", function (e) { if (down) drag(e); }, { passive: true });
    stage.addEventListener("touchend", function () { down = false; });

    sync();
  }

  document.addEventListener("DOMContentLoaded", function () {
    reveal(); nav(); tables();
    fetch("assets/views/manifest.json")
      .then(function (r) { return r.json(); })
      .then(viewer)
      .catch(function () {
        var r = document.getElementById("viewer");
        if (r) r.innerHTML = '<p class="note">The interactive viewer requires a web server.</p>';
      });
  });
})();
