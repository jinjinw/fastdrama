"use strict";

(() => {
  const videos = [...document.querySelectorAll("video")];
  const comparisons = [...document.querySelectorAll("video[data-arm]")];
  const hero = document.querySelector("#hero-video");
  const heroSound = document.querySelector("#hero-sound");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let groupPlayback = false;
  let heroStarted = false;

  const walkthrough = document.getElementById("walkthrough-video");
  const walkthroughPlayer = walkthrough.closest(".walkthrough-player");
  const walkthroughSource = walkthrough.querySelector("source");
  const wideSrc = walkthroughSource.getAttribute("src");
  const widePoster = walkthrough.getAttribute("poster");
  const portraitViewport = window.matchMedia("(max-width: 600px) and (orientation: portrait)");
  const updateWalkthroughFraming = () => {
    if (!walkthrough.paused || walkthrough.played.length) return;
    const portrait = portraitViewport.matches;
    const src = portrait ? walkthrough.dataset.portraitSrc : wideSrc;
    if (!src || src === walkthroughSource.getAttribute("src")) return;
    const poster = portrait ? walkthrough.dataset.portraitPoster : widePoster;
    walkthroughSource.src = src;
    walkthrough.poster = poster;
    walkthroughPlayer.querySelector(".film-play img").src = poster;
    walkthroughPlayer.classList.toggle("is-portrait", portrait);
    walkthrough.load();
  };
  updateWalkthroughFraming();
  portraitViewport.addEventListener("change", updateWalkthroughFraming);

  document.addEventListener("play", (event) => {
    if (!(event.target instanceof HTMLVideoElement)) return;
    const playButton = event.target.closest('.film-player')?.querySelector('[data-play-film]');
    if (playButton) { playButton.hidden = true; playButton.disabled = false; }
    videos.forEach((video) => {
      if (video !== event.target && !(groupPlayback && comparisons.includes(video) && comparisons.includes(event.target))) video.pause();
    });
  }, true);

  document.querySelectorAll('[data-play-film]').forEach((button) => {
    button.addEventListener('click', async () => {
      const video = button.closest('.film-player').querySelector('video');
      button.disabled = true;
      button.querySelector('.play-label').textContent = 'Loading film…';
      try {
        await video.play();
        button.hidden = true;
      } catch {
        button.hidden = false;
        button.querySelector('.play-label').textContent = 'Could not play · Try again';
      } finally { button.disabled = false; }
    });
  });

  const updateHeroSound = () => {
    heroSound.textContent = hero.muted || hero.volume === 0 ? "Tap for sound" : "Mute";
  };
  hero.addEventListener("play", () => { heroStarted = true; });
  hero.addEventListener("volumechange", updateHeroSound);
  heroSound.addEventListener("click", () => {
    const enable = hero.muted || hero.volume === 0;
    hero.muted = !enable;
    if (enable) {
      if (hero.volume === 0) hero.volume = 1;
      hero.play().catch(() => {});
    }
  });
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) {
      hero.pause();
    } else if (entry.intersectionRatio >= 0.15 && !heroStarted &&
      !reducedMotion.matches && !document.hidden && videos.every((video) => video.paused)) {
      hero.play().catch(() => {});
    }
  }, { threshold: [0, 0.15] }).observe(hero);
  window.addEventListener("hashchange", () => {
    if (window.location.hash !== "#how-to-use") walkthrough.pause();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { groupPlayback = false; videos.forEach((video) => video.pause()); }
  });
  updateHeroSound();
  heroSound.hidden = false;

  const viewport = document.querySelector(".showcase-viewport");
  const cards = [...document.querySelectorAll(".showcase-card")];
  const previous = document.querySelector("#gallery-prev");
  const next = document.querySelector("#gallery-next");
  const count = document.querySelector("#gallery-count");
  const updateGallery = () => {
    const bounds = viewport.getBoundingClientRect();
    const showing = cards.map((card, index) => ({ index, rect: card.getBoundingClientRect() })).filter(({ rect }) => rect.right > bounds.left + 20 && rect.left < bounds.right - 20);
    const first = (showing[0]?.index ?? 0) + 1;
    const last = (showing.at(-1)?.index ?? 0) + 1;
    count.textContent = `${first === last ? first : `${first}–${last}`} / ${cards.length}`;
    previous.disabled = viewport.scrollLeft < 4;
    next.disabled = viewport.scrollLeft + viewport.clientWidth >= viewport.scrollWidth - 4;
  };
  let galleryFrame;
  viewport.addEventListener("scroll", () => {
    if (galleryFrame) return;
    galleryFrame = requestAnimationFrame(() => { galleryFrame = null; updateGallery(); });
  }, { passive: true });
  window.addEventListener("resize", updateGallery);
  const moveGallery = (direction) => {
    const card = cards[0];
    if (card) viewport.scrollBy({ left: direction * (card.getBoundingClientRect().width + 24), behavior: reducedMotion.matches ? "instant" : "smooth" });
  };
  previous.addEventListener("click", () => moveGallery(-1));
  next.addEventListener("click", () => moveGallery(1));
  updateGallery();

  const methodTabs = [...document.querySelectorAll('.method-tabs [role="tab"]')];
  const selectMethod = (selected) => {
    methodTabs.forEach((tab) => {
      const active = tab === selected;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      document.getElementById(tab.getAttribute("aria-controls")).hidden = !active;
    });
  };
  methodTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectMethod(tab));
    tab.addEventListener("keydown", (event) => {
      let nextIndex;
      if (event.key === "ArrowRight") nextIndex = (index + 1) % methodTabs.length;
      else if (event.key === "ArrowLeft") nextIndex = (index - 1 + methodTabs.length) % methodTabs.length;
      else if (event.key === "Home") nextIndex = 0;
      else if (event.key === "End") nextIndex = methodTabs.length - 1;
      else return;
      event.preventDefault();
      selectMethod(methodTabs[nextIndex]);
      methodTabs[nextIndex].focus();
    });
  });

  const status = document.querySelector("#comparison-status");
  const audio = document.querySelector("#comparison-audio");
  const updateAudio = () => comparisons.forEach((video) => { video.muted = video.dataset.arm !== audio.value; });
  audio.addEventListener("change", updateAudio);
  updateAudio();
  document.querySelectorAll("[data-comparison]").forEach((button) => button.addEventListener("click", () => {
    groupPlayback = false;
    comparisons.forEach((video) => {
      video.pause();
      video.querySelector("source").src = `assets/comparisons/deployment21/${video.dataset.arm}-${button.dataset.comparison}.mp4`;
      video.load();
    });
    document.querySelectorAll("[data-comparison]").forEach((item) => {
      item.classList.toggle("active", item === button);
      item.setAttribute("aria-pressed", String(item === button));
    });
    status.textContent = button.dataset.comparison === "full" ? "Complete, independently generated films. Their introductions and durations differ, so matching moments need not align." : "Matched shot videos start together for inspection. Only the selected audio track plays; independently generated motion can differ.";
  }));
  const metadataReady = (video) => new Promise((resolve, reject) => {
    if (video.readyState >= 1) { resolve(); return; }
    const cleanup = () => { clearTimeout(timer); video.removeEventListener("loadedmetadata", loaded); video.removeEventListener("error", failed); };
    const loaded = () => { cleanup(); resolve(); };
    const failed = () => { cleanup(); reject(new Error("Video unavailable")); };
    const timer = setTimeout(failed, 20000);
    video.addEventListener("loadedmetadata", loaded, { once: true });
    video.addEventListener("error", failed, { once: true });
    video.load();
  });
  document.querySelector("#comparison-play").addEventListener("click", async () => {
    const button = document.querySelector("#comparison-play");
    button.disabled = true;
    status.textContent = "Loading the three videos…";
    groupPlayback = true;
    videos.filter((video) => !comparisons.includes(video)).forEach((video) => video.pause());
    try {
      await Promise.all(comparisons.map(metadataReady));
      comparisons.forEach((video) => { video.currentTime = 0; });
      updateAudio();
      const results = await Promise.allSettled(comparisons.map((video) => video.play()));
      status.textContent = results.some((result) => result.status === "rejected") ? "Your browser could not start every video. Use the individual video controls to play." : "Playing together. Only the selected audio track is audible. Independent films may have different timing.";
    } catch {
      comparisons.forEach((video) => video.pause());
      groupPlayback = false;
      status.textContent = "A video could not be loaded. Try its individual player or reload the page.";
    } finally { button.disabled = false; }
  });
  document.querySelector("#comparison-pause").addEventListener("click", () => {
    groupPlayback = false;
    comparisons.forEach((video) => video.pause());
    status.textContent = "All comparison videos paused.";
  });

  const dialog = document.querySelector("#figure-dialog");
  document.querySelectorAll("[data-figure]").forEach((button) => button.addEventListener("click", () => {
    const figureImage = document.querySelector("#figure-image");
    figureImage.src = button.dataset.figure;
    figureImage.alt = button.querySelector("img").alt;
    document.querySelector("#figure-caption").textContent = button.dataset.caption;
    document.querySelector("#figure-original").href = button.dataset.figure;
    dialog.showModal();
    document.body.style.overflow = "hidden";
  }));
  document.querySelector("#figure-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
  dialog.addEventListener("close", () => { document.body.style.overflow = ""; });

  document.querySelector("#copy-citation").addEventListener("click", async () => {
    const citation = document.querySelector("#bibtex");
    try {
      await navigator.clipboard.writeText(citation.textContent);
      document.querySelector("#copy-status").textContent = "BibTeX copied.";
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(citation);
      selection.removeAllRanges();
      selection.addRange(range);
      document.querySelector("#copy-status").textContent = "Citation selected. Press Ctrl+C or Command+C to copy.";
    }
  });
})();
