import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


CANONICAL_URL = "https://bassimatte.github.io/maresono/"
EXPECTED_TITLE = "Maresono — Free Ocean Wave Generator with WAV Export"


class SeoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.static_html = Path("engine/static/index.html").read_text(encoding="utf-8")
        cls.docs_html = Path("docs/index.html").read_text(encoding="utf-8")

    def test_search_metadata_is_complete(self):
        for html in (self.static_html, self.docs_html):
            self.assertIn(f"<title>{EXPECTED_TITLE}</title>", html)
            self.assertRegex(
                html,
                r'<meta name="description" content="[^\"]{70,160}" />',
            )
            self.assertIn('<meta name="robots" content="index, follow" />', html)
            self.assertIn(f'<link rel="canonical" href="{CANONICAL_URL}" />', html)

    def test_social_metadata_matches_the_canonical_page(self):
        for html in (self.static_html, self.docs_html):
            self.assertIn('<meta property="og:type" content="website" />', html)
            self.assertIn(f'<meta property="og:url" content="{CANONICAL_URL}" />', html)
            self.assertIn(f'<meta property="og:title" content="{EXPECTED_TITLE}" />', html)
            self.assertIn('<meta name="twitter:card" content="summary_large_image" />', html)
            self.assertIn(f'<meta property="og:image" content="{CANONICAL_URL}maresono.jpg"', html)
            self.assertIn(
                f'<meta name="twitter:title" content="{EXPECTED_TITLE}" />', html
            )

    def test_web_application_structured_data_is_valid_and_honest(self):
        match = re.search(
            r'<script type="application/ld\+json">\s*(.*?)\s*</script>',
            self.docs_html,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        data = json.loads(match.group(1))

        self.assertEqual(data["@context"], "https://schema.org")
        self.assertEqual(data["@type"], "WebApplication")
        self.assertEqual(data["name"], "Maresono")
        self.assertEqual(data["url"], CANONICAL_URL)
        self.assertTrue(data["isAccessibleForFree"])
        self.assertEqual(data["offers"]["price"], "0")
        self.assertNotIn("aggregateRating", data)
        self.assertNotIn("review", data)
        self.assertTrue(any("WAV" in feature for feature in data["featureList"]))
        self.assertEqual(data["image"], CANONICAL_URL + "maresono.jpg")
        self.assertIn(match.group(1), self.static_html)

    def test_product_description_is_visible(self):
        self.assertRegex(self.docs_html, r'<p class="product-intro">[^<]*free ocean wave generator[^<]*WAV')
        self.assertRegex(self.static_html, r'<p class="product-intro">[^<]*generative synthesizer for ocean waves')

    def test_faq_and_guides_are_readable_without_javascript(self):
        self.assertIn("<h3>Frequently asked questions</h3>", self.docs_html)
        self.assertGreaterEqual(self.docs_html.count("<summary>"), 6)
        self.assertIn("Export creates a new take", self.docs_html)
        self.assertIn("MODEL-RIGHTS.md", self.docs_html)
        for slug in ("download-ocean-sounds", "ocean-sounds-for-sleep"):
            self.assertIn(f'href="./{slug}/"', self.docs_html)
            path = Path("docs") / slug
            html = (path / "index.html").read_text(encoding="utf-8")
            canonical = f"{CANONICAL_URL}{slug}/"
            self.assertIn(f'<link rel="canonical" href="{canonical}">', html)
            self.assertIn(f'<meta property="og:url" content="{canonical}">', html)
            self.assertIn('href="../"', html)
            article = json.loads(re.search(
                r'<script type="application/ld\+json">(.*?)</script>', html, re.DOTALL
            ).group(1))
            self.assertEqual(article["url"], canonical)
            self.assertEqual(article["about"]["url"], CANONICAL_URL)
            self.assertIn(f'<h1>{article["headline"]}</h1>', html)
            for asset in re.findall(r'(?:src|href)="(\.{1,2}/[^"#]+)"', html):
                self.assertTrue((path / asset).exists(), asset)
            if slug == "ocean-sounds-for-sleep":
                self.assertEqual(html.count("<audio controls"), 2)
                self.assertNotIn("autoplay", html)
                self.assertIn('href="../#calma"', html)
            else:
                self.assertIn('href="../#export"', html)
                for seconds in re.findall(r'data-duration="(\d+)"', self.docs_html):
                    self.assertIn(f"<td>{int(seconds) // 60} minutes</td>", html)
        self.assertTrue(Path("docs/maresono.jpg").is_file())

    def test_sitemap_covers_published_pages(self):
        listed = [loc.text for loc in ET.parse("docs/sitemap.xml").iterfind(".//{*}loc")]
        published = [CANONICAL_URL + path.relative_to("docs").as_posix().removesuffix("index.html")
                     for path in Path("docs").rglob("index.html")]
        self.assertCountEqual(listed, published)

    def test_guides_reuse_the_player_analytics_site_and_privacy_controls(self):
        script = Path("docs/guides.js").read_text()
        site_id = re.search(r"MARESONO_UMAMI_WEBSITE_ID = '([^']+)'", self.docs_html)[1]
        self.assertIn(site_id, script)
        self.assertIn("location.hostname === 'bassimatte.github.io'", script)
        self.assertIn("location.pathname.startsWith('/maresono/')", script)
        for key in ("excludeSearch", "excludeHash", "doNotTrack"):
            self.assertIn(f"script.dataset.{key} = 'true'", script)

    def test_about_maresono_is_visible_and_structured(self):
        for html in (self.static_html, self.docs_html):
            self.assertIn(
                '<section class="about-maresono" aria-labelledby="about-maresono-title">',
                html,
            )
            self.assertIn(
                '<h2 id="about-maresono-title">A sea that never repeats itself.</h2>',
                html,
            )
            for heading in (
                "What Maresono creates",
                "How it works",
                "What you can use it for" if html == self.static_html else "Frequently asked questions",
            ):
                self.assertIn(f"<h3>{heading}</h3>", html)
            self.assertIn("generative synthesizer for ocean waves", html)
            self.assertIn("Bassimat Software License", html)
            self.assertNotIn("open-source", html)
            self.assertIn("Calma", html)
            self.assertIn("Onda Lunga", html)
            self.assertIn("Profondo", html)
            self.assertIn("Tempesta", html)

    def test_favicon_is_deployed_with_both_frontends(self):
        static_favicon = Path("engine/static/favicon.svg")
        docs_favicon = Path("docs/favicon.svg")

        self.assertEqual(
            static_favicon.read_text(encoding="utf-8"),
            docs_favicon.read_text(encoding="utf-8"),
        )
        self.assertIn('href="./favicon.svg"', self.static_html)
        self.assertIn('@app.get("/favicon.svg", include_in_schema=False)', Path(
            "engine/web_server.py"
        ).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
