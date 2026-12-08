"""3D pictures and the larger picture limit: a picture may load a page library the device
declared (three.js here) when it is open full screen; in the gallery it is a still its own page took of
itself, or a drawn tile, never a live WebGL scene. Pictures may be 24,000 characters;
skills keep 16,000."""

import base64
import json
import tempfile
import unittest
from unittest import mock

from jsonschema import ValidationError

from assistant_server.planner.actions import CATALOG
from assistant_server.planner.contract import turn_notes
from assistant_server.skills import pages
from assistant_server.skills.edits import check_edits, EditRefused
from assistant_server.skills.pages import (
    check_html,
    HTML_LIMIT,
    page,
    PageLibrary,
    PICTURE_HTML_LIMIT,
    POSTER,
    POSTER_LIMIT,
    POSTER_PREFIX,
    shell,
    SNAPSHOT,
)
from assistant_server.skills.pictures import (
    CUBE,
    gallery_page,
    gallery_pages,
    HILLS,
    miniature,
    packet_bytes,
    PACKET_LIMIT,
    PACKET_SPARE,
    picture_fits,
)
from assistant_server.skills.store import SkillStore

# The library a device declares (DeviceSession's page_libraries=).
THREE = PageLibrary(
    "three.js",
    "https://device.example/three.min.js",
    'A skill or picture screen can draw in 3D: put <script src="https://device.example/three.min.js">'
    "</script> before its own script.",
)
TAG = '<script src="%s"></script>' % THREE.url
PLANET = (
    TAG + "<style>canvas{display:block}</style><script>"
    "var r=new THREE.WebGLRenderer();r.setPixelRatio(1);r.setSize(innerWidth,innerHeight);"
    "document.body.appendChild(r.domElement);var s=new THREE.Scene(),c=new THREE.PerspectiveCamera"
    "(50,innerWidth/innerHeight,.1,100);c.position.z=5;var m=new THREE.Mesh(new THREE.IcosahedronGeometry"
    "(1.5,1),new THREE.MeshNormalMaterial());s.add(m);r.setAnimationLoop(function(){m.rotation.y+=.01;"
    "r.render(s,c)});</script>"
)
SUN = "<style>.s{animation:t 2s infinite}@keyframes t{to{opacity:.4}}</style><div class=s>sun</div>"


def jpeg(width=240, height=116, body=b"\x00" * 64):
    """A minimal JPEG as far as the store reads one: start, a frame header with its size,
    some bytes, end."""
    frame = (
        b"\xff\xc0\x00\x11\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + b"\x01\x22\x00" * 3
    )
    return (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + frame + body + b"\xff\xd9"
    )


def slots(action, arguments):
    """The arguments as a plan writes them: every slot, null when it is not used."""
    schema = CATALOG.set_of(action).actions[action]["arguments_schema"]
    return {**{key: None for key in schema.get("required", [])}, "expected_revision": 0, **arguments}


def uri(raw, prefix=POSTER_PREFIX):
    return prefix + base64.b64encode(raw).decode()


class Case(unittest.TestCase):
    def setUp(self):
        declared = mock.patch.dict(pages.LIBRARIES, {THREE.name: THREE}, clear=True)
        declared.start()
        self.addCleanup(declared.stop)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.now = [1000.0]
        self.store = SkillStore(self.folder.name, clock=self.clock)

    def clock(self):
        self.now[0] += 1
        return self.now[0]

    def act(self, action, **arguments):
        store = self.store
        arguments = slots(action, arguments)
        arguments["expected_revision"] = store.revision()
        return store.apply(action, arguments, "%s-%d" % (action, store.revision()))

    def picture(self, name="Planet", html=PLANET):
        return self.act("picture.draft", name=name, html=html)

    def saved(self, name="Planet", html=PLANET):
        self.picture(name, html)
        self.act("picture.save")
        self.store.close()

    def gallery(self):
        return self.act("picture.gallery")["page"]


class FullScreenTests(Case):
    def test_a_3d_picture_is_accepted_as_a_draft_and_saved(self):
        screen = self.picture()
        self.assertTrue(screen["draft"])
        page = screen["page"]
        self.assertIn(TAG, page)
        self.assertIn("script-src 'unsafe-inline' %s; img-src" % THREE.url, page)
        self.assertIn("PICTURE IN PROGRESS", page)
        # The host's own wrapper runs before the picture's code, in the head.
        self.assertLess(page.index(SNAPSHOT), page.index("<body>"))
        self.act("picture.save")
        screen = self.act("picture.open", name="Planet")
        self.assertIn(TAG, screen["page"])
        self.assertIn(SNAPSHOT, screen["page"])
        self.assertIn("{_gallery:'grid'}", screen["page"])

    def test_only_a_3d_picture_takes_a_still(self):
        self.assertNotIn(SNAPSHOT, self.picture("Meadow", SUN)["page"])
        self.assertNotIn("<!--HEAD-->", self.store.screen()["page"])
        skill_page = page(PLANET)
        self.assertNotIn(SNAPSHOT, skill_page)
        self.assertEqual(skill_page, shell().replace("<!--HEAD-->", "").replace("<!--SCREEN-->", PLANET))

    def test_the_snapshot_reads_the_canvas_after_a_frame_and_posts_a_small_jpeg(self):
        script = SNAPSHOT
        self.assertIn("requestAnimationFrame", script)
        self.assertNotIn("preserveDrawingBuffer", script)
        self.assertIn("'image/jpeg'", script)
        self.assertIn("u.length<=%d" % POSTER_LIMIT, script)
        self.assertIn("AssistantBridge.post(JSON.stringify({_poster:u}))", script)
        self.assertNotIn("<!--", script)
        # The device's bridge takes 4000 characters a post (SkillPanel.MAX_DATA).
        self.assertLessEqual(len(json.dumps({POSTER: "x" * POSTER_LIMIT})), 4000)


class LibraryTests(Case):
    def test_the_planner_reads_the_note_on_a_skill_turn_of_a_device_that_serves_it(self):
        self.assertIn(THREE.note, turn_notes({"_page_libraries": True}))
        self.assertNotIn(THREE.note, turn_notes({}))

    def test_only_the_declared_tag_loads(self):
        check_html(TAG + "<p>a planet</p>")
        for other in (
            '<script src="https://device.example/other.js"></script>',
            '<script src="https://device.example/three.min.js" async></script>',
            '<img src="https://device.example/three.min.js">',
        ):
            with self.assertRaisesRegex(ValueError, "external"):
                check_html(other + "<p>a planet</p>")

    def test_without_a_declared_library_no_external_script(self):
        with mock.patch.dict(pages.LIBRARIES, clear=True):
            with self.assertRaisesRegex(ValueError, "external"):
                check_html(TAG + "<p>a planet</p>")
            self.assertIn("script-src 'unsafe-inline'; img-src data:", shell())
            self.assertEqual(turn_notes({"_page_libraries": True}), [])

    def test_a_name_is_declared_once(self):
        pages.declare_libraries(THREE, {"name": "three.js", "url": THREE.url, "note": THREE.note})
        with self.assertRaisesRegex(ValueError, "differently"):
            pages.declare_libraries(THREE._replace(url="https://device.example/three.js"))
        with self.assertRaisesRegex(ValueError, "http"):
            pages.declare_libraries(PageLibrary("bad", "three.min.js", ""))


class GalleryTests(Case):
    def test_a_3d_picture_is_never_a_live_frame_in_the_gallery(self):
        self.saved("Meadow", SUN)
        self.saved("Planet")
        page = self.gallery()
        self.assertEqual(page.count("<iframe "), 1, "only the 2D picture is live")
        self.assertNotIn("three.min.js", page)
        self.assertNotIn("THREE", page)
        self.assertIn(CUBE, page, "no still yet: the drawn cube")
        self.assertIn('<i class="d">3D</i>', page)
        self.assertIn(">Planet</div>", page)
        self.assertIn("img-src data:;", page)
        # Touching it opens the picture, where the scene runs.
        screen = self.store.navigate("Gallery", {"_gallery": "open", "name": "Planet"})
        self.assertIn(TAG, screen["page"])

    def test_a_still_from_the_page_is_kept_and_shown(self):
        self.saved()
        self.act("picture.open", name="Planet")
        image = uri(jpeg())
        revision = self.store.revision()
        self.assertTrue(self.store.poster("Planet", image))
        self.assertEqual(self.store.revision(), revision, "a plan being made is not made stale")
        self.assertFalse(self.store.poster("Planet", uri(jpeg(body=b"\x01" * 64))), "the first one stays")
        again = SkillStore(self.folder.name)
        self.assertEqual(again.pictures["planet"]["poster"]["image"], image)
        self.assertEqual(again.pictures["planet"]["data"] if "data" in again.pictures["planet"] else {}, {})
        page = self.gallery()
        self.assertIn('<img src="%s" alt="">' % image, page)
        self.assertNotIn(CUBE, page)
        self.assertEqual(page.count("<iframe "), 0)

    def test_a_still_arrives_as_a_tap_and_never_becomes_data(self):
        self.saved()
        self.act("picture.open", name="Planet")
        image = uri(jpeg())
        self.assertIsNone(self.store.navigate("Planet", {POSTER: image}))
        self.store.tap("Planet", {POSTER: image})
        picture = self.store.pictures["planet"]
        self.assertEqual(picture["poster"]["image"], image)
        self.assertNotIn(POSTER, json.dumps(picture.get("data") or {}))
        self.assertNotIn(image, self.store.screen()["page"], "the full screen stays the same text")

    def test_a_drafts_still_goes_with_it_and_a_change_needs_a_new_one(self):
        self.picture()
        first = uri(jpeg())
        self.assertTrue(self.store.poster("Planet", first))
        self.act("picture.save")
        self.assertIn(first, self.gallery())
        self.act("picture.open", name="Planet")
        self.act("picture.draft", name="Planet", edits=[{"find": "1.5,1", "replace": "1.2,0"}])
        self.act("picture.save")
        page = self.gallery()
        self.assertNotIn(first, page, "taken of the picture as it was")
        self.assertIn(CUBE, page)
        self.act("picture.open", name="Planet")
        second = uri(jpeg(body=b"\x02" * 64))
        self.assertTrue(self.store.poster("Planet", second))
        self.assertIn(second, self.gallery())

    def test_the_planner_never_sees_a_still(self):
        self.picture()
        self.store.poster("Planet", uri(jpeg()))
        view, _ = self.store.context("Make it blue.")
        self.assertNotIn("poster", json.dumps(view))
        self.assertNotIn(POSTER_PREFIX, json.dumps(view))

    def test_an_oversized_or_malformed_still_is_refused(self):
        self.saved()
        self.act("picture.open", name="Planet")
        long = uri(jpeg(body=b"\x00" * 3000))
        self.assertGreater(len(long), POSTER_LIMIT)
        for image in (
            long,
            uri(jpeg(), "data:image/png;base64,"),
            POSTER_PREFIX + "not base64!",
            uri(b"GIF89a" + b"\x00" * 40),
            uri(jpeg()[:-2]),
            uri(jpeg(width=640, height=400)),
            uri(jpeg(width=0)),
            None,
            {"image": "x"},
        ):
            with self.assertRaises(ValueError):
                self.store.poster("Planet", image)
            with self.assertRaises(ValueError):
                self.store.tap("Planet", {POSTER: image})
        self.assertNotIn("poster", self.store.pictures["planet"])
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.store.poster("Meadow", uri(jpeg()))

    def test_a_still_only_for_a_3d_picture_on_screen(self):
        image = uri(jpeg())
        self.saved("Meadow", SUN)
        self.act("picture.open", name="Meadow")
        with self.assertRaisesRegex(ValueError, "3D"):
            self.store.poster("Meadow", image)
        self.store.close()
        with self.assertRaises(ValueError):
            self.store.poster("Meadow", image)
        self.act(
            "skill.draft",
            name="Spinner",
            description="A spinning cube",
            triggers=["spinner"],
            instructions="A spinning cube to look at. Nothing to change.",
            html=PLANET,
            data="{}",
            interactive=False,
        )
        with self.assertRaisesRegex(ValueError, "No picture"):
            self.store.poster("Spinner", image)
        self.assertNotIn(SNAPSHOT, self.store.screen()["page"], "a skill's page takes no still")


class LimitTests(Case):
    def big(self, size, unit='<p class="a" title="x">&amp;\'</p>\n'):
        html = "<style>p{color:red}</style>"
        html += unit * ((size - len(html)) // len(unit))
        return html + "x" * (size - len(html))

    def test_pictures_may_be_24000_characters_and_skills_keep_16000(self):
        self.assertEqual((HTML_LIMIT, PICTURE_HTML_LIMIT), (16000, 24000))
        picture = self.big(24000)
        self.assertEqual(len(picture), 24000)
        screen = self.picture("Wall", picture)
        self.assertEqual(screen["name"], "Wall")
        self.assertLessEqual(packet_bytes(screen), PACKET_LIMIT - PACKET_SPARE)
        with self.assertRaisesRegex(ValueError, "24000"):
            check_html(self.big(24001), PICTURE_HTML_LIMIT)
        with self.assertRaises(ValidationError):
            self.picture("Wall 2", self.big(24001))
        with self.assertRaises(ValidationError):
            CATALOG.validate_action(
                "picture.draft", slots("picture.draft", {"name": "Wall 3", "html": self.big(24001)})
            )
        CATALOG.validate_action("picture.draft", slots("picture.draft", {"name": "Wall 3", "html": picture}))
        skill = {
            "name": "Chart",
            "description": "A chart",
            "triggers": ["chart"],
            "instructions": "A chart of things. Nothing to change.",
            "data": "{}",
            "interactive": False,
            "expected_revision": 0,
        }
        skill = slots("skill.draft", skill)
        CATALOG.validate_action("skill.draft", {**skill, "html": self.big(16000)})
        for html in (self.big(16001), picture):
            with self.assertRaises(ValidationError):
                CATALOG.validate_action("skill.draft", {**skill, "html": html})
            with self.assertRaisesRegex(ValueError, "16000"):
                check_html(html)
            with self.assertRaisesRegex(ValueError, "16000"):
                page(html)

    def test_edits_follow_the_limit_of_their_kind(self):
        self.picture("Wall", self.big(16500))
        self.act(
            "picture.draft", name="Wall", edits=[{"find": "</style>", "replace": "</style>" + "y" * 7000}]
        )
        self.assertEqual(len(self.store.session["draft"]["html"]), 23500)
        with self.assertRaisesRegex(EditRefused, "24000"):
            self.act(
                "picture.draft", name="Wall", edits=[{"find": "</style>", "replace": "</style>" + "z" * 501}]
            )
        self.assertEqual(len(self.store.session["draft"]["html"]), 23500, "a refused edit changes nothing")
        view = {"draft": {"html": self.big(15990)}}
        grow = [{"find": "</style>", "replace": "</style>" + "y" * 50}]
        check_edits([{"action": "picture.draft", "arguments": {"name": "Wall", "edits": grow}}], view)
        with self.assertRaisesRegex(EditRefused, "16000"):
            check_edits([{"action": "skill.draft", "arguments": {"name": "Wall", "edits": grow}}], view)

    def test_a_full_screen_that_would_not_fit_a_packet_is_refused(self):
        # Escapes make the page longer on the wire than in characters: each newline and
        # quote takes two, so this page and a full screen state do not fit together.
        html = "<p>" + '"\n' * 11980 + "</p>"
        self.assertLessEqual(len(html), 24000)
        self.picture("Quotes", html)
        self.act("picture.save")
        self.assertIsNotNone(picture_fits(self.store.pictures["quotes"]))
        with self.assertRaisesRegex(ValueError, "too large"):
            self.store.tap("Quotes", state=[[1, 2]] * 2600, has_state=True)
        self.assertNotIn("state", self.store.pictures["quotes"])
        self.store.tap("Quotes", state=[[1, 2]] * 20, has_state=True)
        self.assertLessEqual(packet_bytes(self.store.screen()), PACKET_LIMIT - PACKET_SPARE)

    def test_gallery_pages_of_24000_character_pictures_fit_the_packet(self):
        units = (
            '<circle class="a" cx="10" cy="20" r="5" fill="#123456"/>\n',
            "<p>&amp; it's</p>",
            "<i>'</i>",
            "abcdefghij",
        )
        names = []
        for number in range(12):
            name = "Wall %d" % number
            names.append(name)
            self.saved(name, self.big(24000 - 37 * number, units[number % len(units)]))
        self.saved("Planet")
        pages = gallery_pages(self.store._gallery())
        self.assertEqual(sum(len(tiles) for tiles in pages), 13)
        self.assertGreater(max(len(tiles) for tiles in pages), 1, "large pictures still share a page")
        self.act("picture.gallery")
        for index in range(len(pages)):
            screen = self.store.navigate("Gallery", {"_gallery": "page", "page": index})
            self.assertLessEqual(packet_bytes(screen), PACKET_LIMIT - PACKET_SPARE)
            self.assertIn("%d / %d" % (index + 1, len(pages)), screen["page"])
        self.assertTrue(any("<iframe " in miniature(p) for p in self.store.pictures.values()))

    def test_a_2d_picture_too_large_for_a_page_is_drawn_not_blank(self):
        html = "<p>" + "'<" * 11990 + "</p>"
        tile = miniature({"name": "Ticks", "html": html})
        self.assertNotIn("<iframe ", tile)
        self.assertIn(HILLS, tile)
        self.assertIn(">Ticks</div>", tile)

    def test_the_largest_gallery_page_fits_the_packet(self):
        # Tiles that fill the budget exactly as gallery_pages counts them, with the
        # longest names, the arrows and the page number.
        name = "N" * 40
        filler = "abcdefghij" * 2350
        pictures = [{"name": name + str(i), "html": filler[: 23500 - 9 * i]} for i in range(3)]
        pages = gallery_pages(pictures * 3)
        for index in range(len(pages)):
            drawn, _ = gallery_page(pictures * 3, index)
            screen = {
                "status": "open",
                "revision": 10**9,
                "name": "Gallery",
                "page": drawn,
                "data": {},
                "badge": "",
            }
            self.assertLessEqual(packet_bytes(screen), PACKET_LIMIT - PACKET_SPARE)


if __name__ == "__main__":
    unittest.main()
