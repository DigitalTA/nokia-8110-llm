(function () {
  "use strict";

  var PROMPTS = [
    "A little girl named",
    "One day a little girl",
    "A boy found",
    "I went to the store and"
  ];

  var EOS = 50256;

  var MAXNEW = 45;
  var MAXPROMPT = 180;
  var MAXLINES = 14;

  var state = {
    ready: false,
    busy: false,
    selected: 0,
    prompt: "",
    generated: []
  };

  var output = null;
  var status = null;
  var buttons = null;
  var model = null;

  function $(id) {
    return document.getElementById(id);
  }

  function setStatus(text) {
    if (status) status.textContent = text;
  }

  function render(text) {
    var lines = String(text).split("\n");
    if (lines.length > MAXLINES) lines = lines.slice(lines.length - MAXLINES);
    if (output) output.textContent = lines.join("\n");
  }

  function updateSelection() {
    if (!buttons) return;
    for (var i = 0; i < buttons.length; i++) {
      if (i === state.selected) buttons[i].className = "btn sel";
      else buttons[i].className = "btn";
    }
  }

  function clearOutput() {
    if (!state.ready) {
      setStatus("still loading...");
      return;
    }
    state.prompt = "";
    state.generated = [];
    render("Ready. Press 1-4 or Enter.");
    setStatus("cleared");
  }

  function fail(msg) {
    state.ready = false;
    state.busy = false;
    setStatus("error: " + msg);
  }

  function loadURL(url, responseType, ok, bad) {
    var xhr = new XMLHttpRequest();
    xhr.open("GET", url, true);
    if (responseType) xhr.responseType = responseType;
    xhr.onprogress = function (e) {
      if (e.lengthComputable && e.total > 0) {
        setStatus("loading " + Math.round((e.loaded / e.total) * 100) + "%");
      }
    };
    xhr.onload = function () {
      if (xhr.status >= 200 && xhr.status < 300) ok(xhr.response);
      else bad("HTTP " + xhr.status);
    };
    xhr.onerror = function () { bad("network error"); };
    xhr.send();
  }

  function loadTokenizer() {
    loadURL(
      "vocab.json",
      "text",
      function (text) {
        var vocab;
        try {
          vocab = JSON.parse(text);
        } catch (e) {
          fail("vocab JSON");
          return;
        }
        loadURL(
          "merges.txt",
          "text",
          function (merges) {
            try {
              GPT2BPE.load(vocab, merges);
            } catch (e) {
              fail("tokenizer: " + e.message);
              return;
            }
            state.ready = true;
            setStatus("ready · v2 · 1-4");
            updateSelection();
          },
          function (msg) { fail("merges: " + msg); }
        );
      },
      function (msg) { fail("vocab: " + msg); }
    );
  }

  function initModel() {
    loadURL(
      "model.bin",
      "arraybuffer",
      function (buf) {
        try {
          model = LLM.load(buf);
        } catch (e) {
          fail("model: " + e.message);
          return;
        }
        loadTokenizer();
      },
      function (msg) { fail("model download: " + msg); }
    );
  }

  function generate(index) {
    if (!state.ready || state.busy) return;

    state.busy = true;
    state.selected = index;
    updateSelection();
    state.prompt = PROMPTS[index];
    state.generated = [];

    var ids;
    try {
      ids = GPT2BPE.encode(state.prompt);
    } catch (e) {
      state.busy = false;
      setStatus("error: tokenizer");
      return;
    }

    if (ids.length > MAXPROMPT) ids = ids.slice(ids.length - MAXPROMPT);

    try {
      model.reset();
      var next = -1;
      for (var i = 0; i < ids.length; i++) next = model.step(ids[i]);

      render(state.prompt);
      setStatus("thinking 0/" + MAXNEW);

      var g = 0;
      function tick() {
        if (!state.busy) return;
        if (next < 0 || next === EOS || g >= MAXNEW) {
          state.busy = false;
          setStatus("done · " + g + " tokens");
          return;
        }

        state.generated.push(next);
        g++;
        render(state.prompt + "\n" + GPT2BPE.decode(state.generated));
        setStatus("thinking " + g + "/" + MAXNEW);

        next = model.step(next);
        setTimeout(tick, 0);
      }
      setTimeout(tick, 0);
    } catch (e) {
      state.busy = false;
      setStatus("error: " + (e && e.message ? e.message : e));
    }
  }

  function keyName(e) {
    var k = e.key;
    if (k === "Left") k = "ArrowLeft";
    else if (k === "Right") k = "ArrowRight";
    else if (k === "Up") k = "ArrowUp";
    else if (k === "Down") k = "ArrowDown";
    if (k) return k;
    var code = e.keyCode;
    if (!code) return "";
    if (code >= 48 && code <= 57) return String.fromCharCode(code);
    if (code === 13) return "Enter";
    if (code === 32) return " ";
    if (code === 38) return "ArrowUp";
    if (code === 40) return "ArrowDown";
    if (code === 37) return "ArrowLeft";
    if (code === 39) return "ArrowRight";
    if (code === 27) return "Escape";
    if (code === 67 || code === 99) return "c";
    return "";
  }

  function onKeyDown(e) {
    if (e.__tinyHandled) return;
    e.__tinyHandled = true;
    var k = keyName(e);
    if (!state.ready) return;

    if (state.busy) {
      if (k === "Escape") {
        state.busy = false;
        setStatus("stopped");
      }
      return;
    }

    if (k === "1" || k === "2" || k === "3" || k === "4") {
      generate(parseInt(k, 10) - 1);
      e.preventDefault();
      return;
    }
    if (k === "Enter" || k === " ") {
      generate(state.selected);
      e.preventDefault();
      return;
    }
    if (k === "ArrowUp" || k === "ArrowDown" || k === "ArrowLeft" || k === "ArrowRight") {
      console.log("Tiny nav", k, "from", state.selected);
      var row = Math.floor(state.selected / 2);
      var col = state.selected % 2;
      var dr = k === "ArrowUp" ? -1 : (k === "ArrowDown" ? 1 : 0);
      var dc = k === "ArrowLeft" ? -1 : (k === "ArrowRight" ? 1 : 0);
      row = (row + dr + 2) % 2;
      col = (col + dc + 2) % 2;
      state.selected = row * 2 + col;
      updateSelection();
      e.preventDefault();
      return;
    }
    if (k === "Escape" || k === "c" || k === "C") {
      clearOutput();
      e.preventDefault();
    }
  }

  function init() {
    output = $("output");
    status = $("status");
    buttons = document.querySelectorAll(".btn");

    for (var i = 0; i < buttons.length; i++) {
      (function (idx) {
        buttons[idx].addEventListener("click", function () {
          generate(idx);
        });
      })(i);
    }

    document.addEventListener("keydown", onKeyDown, false);
    if (document.body) document.body.addEventListener("keydown", onKeyDown, false);
    updateSelection();
    setStatus("loading model...");
    initModel();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, false);
  } else {
    init();
  }
})();