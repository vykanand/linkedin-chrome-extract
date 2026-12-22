// harvest.js — shared page-harvesting logic (loaded as a content script BEFORE
// content.js, and callable from the popup via chrome.scripting.executeScript).
//
// Exposes window.__domScraperHarvest():
//   1. scrolls the page (window + inner scroll containers + scrollIntoView on
//      lazy placeholders) so LinkedIn's deferred sections mount;
//   2. best-effort opens the "Contact info" overlay so email/phone enter the DOM;
//   3. harvests a CLEAN, compact HTML snapshot: the live page is cloned and all
//      non-content noise is stripped (scripts/styles/SVG/base64 images/comments,
//      plus verbose class/style/data-* attributes). The live page is never
//      mutated, and nothing text- or contact-bearing is removed.
//   4. returns { html, diag } — `html` is what gets sent to the server and
//      dumped, so both are small and free of the ~2MB of script/style noise.

(function () {
  "use strict";

  // Elements that never carry extractable content (scripts hold LinkedIn's
  // huge __como_rehydration__ JSON blob; styles/SVG/base64 are pure weight).
  var NOISE_SELECTOR = [
    "script", "style", "noscript", "svg", "link", "meta", "template",
    "iframe", "canvas", "picture", "source", "track", "object", "embed",
  ].join(",");

  // Attributes that are pure noise for a semantic extractor. We keep the ones
  // that carry meaning: href, aria-*, alt, title, id, src (non-base64).
  function isNoiseAttribute(name) {
    return name === "class" || name === "style" || name.indexOf("data-") === 0;
  }

  function removeComments(root) {
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_COMMENT, null);
    var doomed = [];
    while (walker.nextNode()) doomed.push(walker.currentNode);
    for (var i = 0; i < doomed.length; i++) doomed[i].remove();
  }

  // Clone the live DOM and strip everything that isn't content. Returns a
  // compact HTML string. Falls back to the raw snapshot if cloning fails.
  function harvestCleanHtml() {
    var clone;
    try {
      clone = document.cloneNode(true);
    } catch (e) {
      return document.documentElement.outerHTML;
    }

    // 1) Drop noise elements.
    clone.querySelectorAll(NOISE_SELECTOR).forEach(function (el) {
      el.remove();
    });

    // 2) Drop comments.
    removeComments(clone);

    // 3) Drop base64 / data-URI images (keep alt text for context).
    clone.querySelectorAll("img").forEach(function (img) {
      var src = img.getAttribute("src") || "";
      if (src.indexOf("data:") === 0) {
        img.removeAttribute("src");
        img.removeAttribute("srcset");
      }
    });

    // 4) Strip verbose/noise attributes from every element.
    clone.querySelectorAll("*").forEach(function (el) {
      if (!el.attributes) return;
      var attrs = Array.prototype.slice.call(el.attributes);
      for (var i = 0; i < attrs.length; i++) {
        if (isNoiseAttribute(attrs[i].name)) el.removeAttribute(attrs[i].name);
      }
    });

    return "<!DOCTYPE html>\n" + clone.documentElement.outerHTML;
  }

  window.__domScraperHarvest = async function domScraperHarvest() {
    var sleep = function (ms) {
      return new Promise(function (r) {
        setTimeout(r, ms);
      });
    };
    var raf = function () {
      return new Promise(function (r) {
        requestAnimationFrame(function () {
          r();
        });
      });
    };

    var diag = {
      contactModalOpened: false,
      sectionsFound: [],
      scrollPasses: 0,
      lazyPlaceholdersMounted: 0,
      sectionWaitRounds: 0,
      rawBytes: 0,
      cleanBytes: 0,
      cleaned: false,
    };

    // ---- Phase 1: scroll to mount lazy sections (clean page, modal later). --
    var prevBehavior = document.documentElement.style.scrollBehavior;
    document.documentElement.style.scrollBehavior = "auto";

    // Inner scrollable containers. getComputedStyle is expensive (forces
    // layout), so this scan runs ONCE PER PASS — never per scroll step.
    var findScrollables = function () {
      var out = [];
      var els = document.querySelectorAll("div, main, section, ul");
      for (var i = 0; i < els.length; i++) {
        var el = els[i];
        var s;
        try {
          s = getComputedStyle(el);
        } catch (e) {
          continue;
        }
        if (
          (s.overflowY === "auto" || s.overflowY === "scroll") &&
          el.scrollHeight > el.clientHeight + 200
        ) {
          out.push(el);
        }
      }
      return out;
    };

    var innerScroll = [];
    var scrollToY = function (y) {
      var root = document.scrollingElement || document.documentElement;
      if (root) root.scrollTop = y;
      window.scrollTo(0, y);
      for (var i = 0; i < innerScroll.length; i++) {
        try {
          innerScroll[i].scrollTop = y;
        } catch (e) {}
      }
      // Nudge virtualization libraries that listen for scroll events.
      window.dispatchEvent(new Event("scroll"));
    };

    var pageHeight = function () {
      return Math.max(
        document.body ? document.body.scrollHeight : 0,
        document.documentElement ? document.documentElement.scrollHeight : 0
      );
    };

    // LinkedIn mounts Experience/Education/Skills via IntersectionObserver as
    // they enter the viewport. Strategy: sweep DOWN slowly (each section
    // lingers long enough to mount), pause at the bottom, sweep back UP (a
    // second chance for top-anchored observers), force-mount any lazy
    // placeholders, then VERIFY the key sections actually rendered — and retry
    // once if the page is still growing. This is what makes lazy items land in
    // the capture instead of being skipped.
    var KEY_SECTIONS = ["experience", "education", "skills"];
    var ALL_SECTIONS = [
      "about", "experience", "education", "skills", "recommendations", "activity",
    ];

    var findRenderedSections = function () {
      var found = [];
      try {
        var heads = document.querySelectorAll("h1, h2, h3");
        for (var h = 0; h < heads.length; h++) {
          var t = (heads[h].textContent || "").trim().toLowerCase();
          if (ALL_SECTIONS.indexOf(t) !== -1 && found.indexOf(t) === -1) {
            found.push(t);
          }
        }
      } catch (e) {}
      return found;
    };

    // LinkedIn defers below-fold profile cards onto lazy anchor placeholders.
    // Across current builds those anchors are identified by componentkey/id
    // patterns ("profile_top_card_experience_lazy_anchor_<user>",
    // "profileCardsExperienceOnly<user>", "…EducationDetailsSection…"); older
    // builds used [data-lazy-mount-id]. All shapes are covered here so the
    // anchors actually get scrolled into view and mounted.
    var LAZY_ANCHOR_SELECTOR = [
      "[data-lazy-mount-id]",
      "[componentkey*='lazy_anchor']",
      "[id*='lazy_anchor']",
      "[id^='profileCards']",
      "[id*='ExperienceDetails']",
      "[id*='EducationDetails']",
      "[id*='SkillsDetails']",
    ].join(",");

    var mountPlaceholders = async function () {
      for (var round = 0; round < 2; round++) {
        var placeholders = Array.prototype.slice.call(
          document.querySelectorAll(LAZY_ANCHOR_SELECTOR)
        );
        if (!placeholders.length) return;
        for (var p = 0; p < placeholders.length; p++) {
          try {
            placeholders[p].scrollIntoView({ block: "center", behavior: "auto" });
            await raf();
            await sleep(150);
            diag.lazyPlaceholdersMounted++;
          } catch (e) {}
        }
        await sleep(350);
        // Stop early once every key section has rendered.
        if (findRenderedSections().length >= KEY_SECTIONS.length) return;
      }
    };

    // The lazy anchor owning a specific section (Experience/Education/…).
    // Matched by section name inside componentkey/id, restricted to elements
    // that are actually lazy placeholders or deferred-card shells — never
    // random content that merely mentions the word. Uses targeted substring
    // selectors (never a full-document attribute scan: LinkedIn's DOM has
    // tens of thousands of componentkey/id elements and scanning them all
    // per wait round freezes the page).
    var findSectionAnchor = function (name) {
      var low = name.toLowerCase();
      var cap = name.charAt(0).toUpperCase() + name.slice(1);
      var sels = [
        "[componentkey*='" + low + "']",
        "[id*='" + low + "']",
        "[componentkey*='" + cap + "']",
        "[id*='" + cap + "']",
      ];
      var checked = [];
      for (var s = 0; s < sels.length; s++) {
        var els;
        try {
          els = document.querySelectorAll(sels[s]);
        } catch (e) {
          continue;
        }
        for (var i = 0; i < els.length; i++) {
          var el = els[i];
          if (checked.indexOf(el) !== -1) continue;
          checked.push(el);
          var key = (
            (el.getAttribute("componentkey") || "") + " " + (el.id || "")
          ).toLowerCase();
          if (key.indexOf(low) === -1) continue;
          if (
            key.indexOf("lazy") !== -1 ||
            key.indexOf("profilecards") !== -1 ||
            key.indexOf("detail") !== -1
          ) {
            return el;
          }
        }
      }
      return null;
    };

    // Bounded wait: keep nudging each missing section's anchor into view
    // until it renders (or the deadline passes). LinkedIn mounts some
    // sections only after their anchor has been visible for a beat, which a
    // single fast sweep can miss.
    var waitForSections = async function (names, maxMs) {
      var deadline = Date.now() + maxMs;
      var found = findRenderedSections();
      while (Date.now() < deadline) {
        var missing = names.filter(function (n) {
          return found.indexOf(n) === -1;
        });
        if (!missing.length) return found;
        diag.sectionWaitRounds = (diag.sectionWaitRounds || 0) + 1;
        for (var i = 0; i < missing.length; i++) {
          var anchor = findSectionAnchor(missing[i]);
          try {
            if (anchor) {
              anchor.scrollIntoView({ block: "center", behavior: "auto" });
            } else {
              scrollToY(pageHeight()); // no anchor found: sweep the bottom
            }
          } catch (e) {}
        }
        await sleep(600);
        found = findRenderedSections();
      }
      return found;
    };

    var scrollSweep = async function () {
      innerScroll = findScrollables();
      var step = Math.max(300, Math.round((window.innerHeight || 800) * 0.6));
      var total = pageHeight();
      for (var y = 0; y <= total; y += step) {
        scrollToY(y);
        await raf();
        await sleep(200); // slow down-sweep: let observers fire per section
      }
      scrollToY(total);
      await sleep(700); // pause at the bottom so the final section mounts
      total = pageHeight();
      for (var y2 = total; y2 >= 0; y2 -= step) {
        scrollToY(y2);
        await raf();
        await sleep(80); // faster up-sweep (second chance)
      }
    };

    var heightBefore = pageHeight();
    diag.scrollPasses = 1;
    await scrollSweep();
    await mountPlaceholders();
    var found = findRenderedSections();
    diag.sectionsFound = found;

    // If key sections are still missing, nudge their lazy anchors directly
    // (bounded ~6s) instead of blindly re-sweeping: this is what actually
    // mounts Experience/Education/Skills when the first sweep raced past
    // their empty placeholder shells.
    var missing = KEY_SECTIONS.filter(function (s) {
      return found.indexOf(s) === -1;
    });
    if (missing.length > 0) {
      diag.scrollPasses = 2;
      found = await waitForSections(missing, 6000);
      diag.sectionsFound = found;
      // Last resort: a full second sweep if the page is still growing and
      // sections remain unmounted (more content may keep mounting).
      missing = KEY_SECTIONS.filter(function (s) {
        return found.indexOf(s) === -1;
      });
      if (missing.length > 0 && pageHeight() > heightBefore) {
        diag.scrollPasses = 3;
        await scrollSweep();
        await mountPlaceholders();
        found = await waitForSections(missing, 4000);
        diag.sectionsFound = found;
      }
    }

    // Let freshly-mounted sections finish hydrating: LinkedIn mounts an
    // section's heading and first lines, then fills company-name/location
    // sub-elements a beat later. A short settle keeps half-hydrated entries
    // (e.g. a title with no company) out of the capture.
    if (found.length > 0) {
      await sleep(1200);
      await raf();
    }

    // ---- Phase 2: contact-info modal (after scrolling so it can't block). ---
    try {
      var candidates = Array.prototype.slice.call(
        document.querySelectorAll("a, button")
      );
      var btn = candidates.find(function (el) {
        var label = (
          el.getAttribute("aria-label") ||
          el.textContent ||
          ""
        )
          .trim()
          .toLowerCase();
        return label === "contact info" || label.indexOf("contact info") !== -1;
      });
      if (btn) {
        btn.click();
        await sleep(1800); // wait for the modal's async content
        diag.contactModalOpened = true;
      }
    } catch (e) {}

    // ---- Phase 3: final section report (post-modal). -----------------------
    var finalSections = findRenderedSections();
    for (var fs = 0; fs < finalSections.length; fs++) {
      if (diag.sectionsFound.indexOf(finalSections[fs]) === -1) {
        diag.sectionsFound.push(finalSections[fs]);
      }
    }

    // ---- Phase 4: clean harvest (clone + strip noise). ----------------------
    diag.rawBytes = document.documentElement.outerHTML.length;
    var html;
    try {
      html = harvestCleanHtml();
      diag.cleaned = true;
    } catch (e) {
      html = document.documentElement.outerHTML; // fallback: raw snapshot
    }
    diag.cleanBytes = html.length;

    // Restore scroll position + behavior for the user.
    document.documentElement.style.scrollBehavior = prevBehavior;
    scrollToY(0);

    return { html: html, diag: diag };
  };
})();