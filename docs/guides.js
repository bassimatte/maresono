// Only one listening example at a time, even when switching with the keyboard.
const clips = document.querySelectorAll('audio');
for (const clip of clips) {
  clip.addEventListener('play', () => {
    for (const other of clips) {
      if (other !== clip) other.pause();
    }
  });
}

// Use the player's existing Umami site and privacy settings for guide page views.
if (location.hostname === 'bassimatte.github.io' && location.pathname.startsWith('/maresono/')) {
  const script = document.createElement('script');
  script.src = 'https://cloud.umami.is/script.js';
  script.dataset.websiteId = 'b2300e0b-bc69-49d7-ad05-06f980b5ed38';
  script.dataset.domains = 'bassimatte.github.io';
  script.dataset.tag = 'maresono';
  script.dataset.excludeSearch = 'true';
  script.dataset.excludeHash = 'true';
  script.dataset.doNotTrack = 'true';
  document.head.appendChild(script);
}
