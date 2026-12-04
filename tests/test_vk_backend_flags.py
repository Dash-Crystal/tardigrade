"""Static checks for the Vulkan-backend integration flags (no torch/GPU).

The renderer parses argv at import, so these read the stage sources with
`ast` -- the same approach render_config.renderer_defaults takes.
"""
import ast
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = os.path.join(ROOT, "src", "counter_strike_render", "stages")


def _src(name):
    with open(os.path.join(STAGES, name)) as fh:
        return fh.read()


def _flags(tree):
    out = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and getattr(node.func, "attr", None) == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant)):
            d = {}
            for k in node.keywords:
                if k.arg in ("default", "choices", "action"):
                    try:
                        d[k.arg] = ast.literal_eval(k.value)
                    except ValueError:
                        d[k.arg] = "<computed>"
            out[node.args[0].value] = d
    return out


class VkBackendFlags(unittest.TestCase):
    def setUp(self):
        self.tree = ast.parse(_src("00_imports.py"))
        self.flags = _flags(self.tree)

    def test_flags_and_defaults(self):
        f = self.flags
        self.assertEqual(f["--backend"]["default"], "torch")
        self.assertEqual(tuple(f["--backend"]["choices"]),
                         ("torch", "vulkan"))
        self.assertEqual(f["--vk-check"]["action"], "store_true")
        self.assertEqual(f["--encoder"]["default"], "libx264")
        self.assertEqual(tuple(f["--encoder"]["choices"]),
                         ("libx264", "h264_nvenc", "hevc_nvenc"))
        self.assertIsNone(f["--aov-dump"]["default"])
        self.assertIsNone(f["--aov-frames"]["default"])

    def _encoder_argv(self, encoder):
        fn = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_encoder_argv")
        ns = {"args": type("A", (), {"encoder": encoder})()}
        exec(compile(ast.Module([fn], []), "00_imports.py", "exec"), ns)
        return ns["_encoder_argv"]

    def test_libx264_argv_is_passed_through_unchanged(self):
        enc = self._encoder_argv("libx264")
        x = ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
        self.assertEqual(enc(x), x)
        self.assertEqual(enc([]), [])

    def test_nvenc_argv(self):
        for e in ("h264_nvenc", "hevc_nvenc"):
            a = self._encoder_argv(e)(["-c:v", "libx264"])
            self.assertEqual(a[:2], ["-c:v", e])
            self.assertIn("-cq", a)
            self.assertNotIn("libx264", a)

    def test_both_ffmpeg_sites_use_encoder_argv(self):
        s = _src("90_selftestsb.py")
        self.assertEqual(s.count("_encoder_argv("), 2)
        self.assertIn('*_encoder_argv(["-c:v", "libx264", "-preset", "fast",',
                      s)
        self.assertIn("*_encoder_argv([])", s)

    def test_order_places_vk_backend_between_render_window_and_batch(self):
        with open(os.path.join(STAGES, "ORDER")) as fh:
            order = [l.strip() for l in fh if l.strip()]
        i = order.index("81_vk_backend.py")
        self.assertLess(order.index("80_render_window.py"), i)
        self.assertLess(i, order.index("90_selftestsb.py"))
        s = _src("90_selftestsb.py")
        self.assertEqual(s.count("RENDER_WINDOW("), 2)

    def test_aov_sites_are_gated(self):
        # every _aov* call in the hot path has an enclosing `if AOV_ON...:`
        # among its ANCESTORS (any depth: nested ifs/fors inside the gated
        # block are fine), without crossing a function boundary, so the
        # default path pays one bool test per site. AST-based: indentation
        # walking was fooled by multi-line expressions and nested ifs.
        import ast

        def gated(node, parents):
            p = parents.get(node)
            while p is not None and not isinstance(
                    p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                if (isinstance(p, ast.If)
                        and ast.unparse(p.test).startswith("AOV_ON")):
                    return True
                p = parents.get(p)
            return False

        n = 0
        for name in ("80_render_window.py", "40_post_chain.py",
                     "17_part.py", "50_lighting_csm.py"):
            tree = ast.parse(_src(name))
            parents = {c: p for p in ast.walk(tree)
                       for c in ast.iter_child_nodes(p)}
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id.startswith("_aov")):
                    self.assertTrue(gated(node, parents),
                                    f"{name}:{node.lineno} not under "
                                    f"`if AOV_ON:`")
                    n += 1
        self.assertGreater(n, 30)

    def test_export_refuses_on_warmup_oom_before_writing(self):
        # A warm-up OOM used to be printed and skipped, writing a bundle
        # without the state the warm-up builds (AOPROXY_SET, _WATER_NOISE,
        # pm_script). The handler must refuse (SystemExit), and the warm-up
        # must run before the BundleWriter exists, so nothing is written.
        import ast
        tree = ast.parse(_src("82_vk_export.py"))
        run = next(n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == "_xb_run")
        handlers = [h for t in ast.walk(run) if isinstance(t, ast.Try)
                    for h in t.handlers
                    if h.type is not None and "OutOfMemoryError" in ast.unparse(h.type)]
        self.assertTrue(handlers, "no OutOfMemoryError handler in _xb_run")
        for h in handlers:
            raises = [n for n in ast.walk(h) if isinstance(n, ast.Raise)]
            self.assertTrue(raises and all("SystemExit" in ast.unparse(r.exc)
                                           for r in raises),
                            "warm-up OOM must raise SystemExit (refuse)")
        src = ast.unparse(run)
        self.assertLess(src.index("RENDER_WINDOW("), src.index("BundleWriter("),
                        "warm-up must run before the bundle writer is created")


if __name__ == "__main__":
    unittest.main()
