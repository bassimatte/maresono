# MARESONO — The Sound of the Sea

**A free ocean wave generator for your browser. Listen without a repeating loop or export a fresh stereo WAV from 5 minutes to 2 hours. No account or installation required.**

Maresono creates continuously evolving ocean soundscapes from the spectral character of real handcrafted ocean drums. It synthesizes new waves instead of replaying a fixed recording.

[**Play Maresono online**](https://bassimatte.github.io/maresono/) · [**Explore more instruments**](https://bassimatte.github.io/) · [**Sound work on Freesound**](https://freesound.org/people/bassimat/)

[![Maresono playing Onda Lunga, with moving waves and four sound worlds](screenshots/maresono-readme.jpg)](https://bassimatte.github.io/maresono/)

## Explore sound

- **Four sound worlds:** Calma for gentle shore lapping, Onda Lunga for long swells, Profondo for deep rumble and Tempesta for storm surf.
- **Living water textures:** natural swells, receding wash, subtle stereo motion and changing intensity.
- **Continuous browser synthesis:** listen for as long as you like, without a repeating audio loop.
- **Export and reuse:** render a new stereo WAV soundscape, from five minutes to two hours.

## Start here

1. Open the [web instrument](https://bassimatte.github.io/maresono/). No installation required.
2. Choose a sound world, such as **Onda Lunga**.
3. Press **Play**, adjust intensity and volume, or open **Export** to save a WAV.

## Listening and export guides

- [Ocean sounds for sleep](https://bassimatte.github.io/maresono/ocean-sounds-for-sleep/) — compare short Calma and Onda Lunga examples and open the player with the same settings.
- [Download ocean sounds as WAV](https://bassimatte.github.io/maresono/download-ocean-sounds/) — choose a duration, check storage and export a new 44.1 kHz, 16-bit stereo take.

## Documentation

- [Technical reference](documentation/Maresono_Technical_Reference.md): Browser synthesis, local Python setup, spectral learning and model training, export workflow and Freesound release rendering.

## License

Matteo Bassi's original software code is licensed under the [Bassimat Software License v1.1](LICENSE). It permits free personal and professional use, modification for your own use, non-commercial sharing under the stated conditions, and commercial use of your own original creative output. Commercial redistribution or incorporation of the covered software into a commercial software product or service requires prior written permission. Existing rights and separately licensed components are unaffected.

This license does not change rights in source recordings, trained models or separately licensed assets. The release recordings already published under CC0 retain those terms.

Created by [Matteo Bassi](https://bassimatte.github.io/) · [Freesound](https://freesound.org/people/bassimat/)

See [model and recording scope](MODEL-RIGHTS.md) for the four sound worlds.

## Listening guides and FAQs

- [Maresono · Browser](https://bassimatte.github.io/guides/maresono/)

## Umami reporting changes

Use `maresono_listening_reached_30s`, `maresono_listening_reached_2m` and `maresono_listening_reached_5m` for listening by preset. Include older `maresono_listening_reached` events filtered to the matching duration for historical comparisons. Each uninterrupted playback retains its own milestones.

`maresono_portfolio_opened` still counts both links in About. Its constant placement field has been removed. Run `node --test test_umami_payloads.mjs` for offline checks.

## Production error reports

The official GitHub Pages player sends errors and feedback to the dedicated
`maresono` Sentry project. Earlier reports remain in `campana`.
Filter by `instrument:maresono` or release `maresono@<commit>`. The Pages build
supplies the commit. Clear the public browser DSN in
`docs/error-tracking-config.json` and publish to disable reporting.

Uncaught errors, rejected promises and playback or export failures are
limited to 12 automatic reports per page load. Only known categories, app
code locations and release metadata are included. No raw messages, media,
user settings, tracing or session replay. Do Not Track and Global Privacy
Control disable reporting. If Sentry loads, About Maresono (the info button) offers
**Report a problem** for optional written feedback.

To exercise the real SDK without submitting issues, install Playwright for
Python and Chromium, then run the following from the repository root.

```sh
curl -fsSLo /tmp/sentry-9.47.0.js https://browser.sentry-cdn.com/9.47.0/bundle.min.js
python test_error_tracking_browser.py /tmp/sentry-9.47.0.js
```

## Bassimat Monitor

The public player sends playback and export events to Umami and Bassimat Monitor. Bassimat Monitor on Cloudflare groups events with a random ID that changes on reload. It records load time, error category and code location, app version, country, browser, device type and referral category. It receives no audio, files, raw error messages or report text. Do Not Track and Global Privacy Control disable tracking.

The player forwards allowlisted events independently of the Umami queue. The tracker uses an integrity pin and the first seven characters of the deployed revision. When updating the tracker, review the new hash before publication. Sentry continues to handle manual problem reports separately.
