import copy
import json
import math
import pickle
from array import array
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from django.contrib.auth.models import User
from django.core.cache import cache
from django.test import TestCase

from PlanetaryOrbitSimulator import views as sim_views
from PlanetaryOrbitSimulator.models import StoredSimulation, UserProfile
from PlanetaryOrbitSimulator.simulation import (
    AU_METERS,
    G,
    MASS,
    MAX_ROLLBACK_SNAPSHOTS,
    NAME,
    NUMPY_BODY_THRESHOLD,
    POS,
    RADIUS,
    REF,
    SECONDS_PER_DAY,
    SOLAR_MASS,
    SYSTEM_TEMPLATES,
    TRAIL_TIER_CAPACITY,
    TRAIL_TIER_STRIDES,
    TRAIL_TIER_TRIM_MARGIN,
    VEL,
    CollisionResolver,
    NBodyIntegrator,
    OrbitHistory,
    OrbitRenderer,
    OrbitTrailExtractor,
    PlanetarySimulationEngine,
    countTierAppends,
    getAvailableTemplates,
    getTemplateConfig,
    makeBody,
)


class PhysicsEngineTests(TestCase):
    def test_collision_prepass_does_not_double_step_surviving_bodies(self):
        engine = PlanetarySimulationEngine()
        engine.secondsPerSimulationTick = 100
        engine.ticksPerStorageUpdate = 10
        engine.ticksPerPageUpdate = 10
        engine.listOfBodies = [
            makeBody((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), 1e10, 1.0, "white", "A"),
            makeBody((1e9, 0.0, 0.0), (0.0, 0.0, 0.0), 1e10, 1000.0, "white", "B"),
            makeBody((1e9 + 500.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e10, 1000.0, "white", "C"),
        ]
        engine.resetHistory()
        engine.simulationTime = 1  # non-filter tick

        engine.tickSimulation()

        self.assertEqual(len(engine.listOfBodies), 2)
        self.assertAlmostEqual(engine.listOfBodies[0][POS][0], 1000.0, delta=1e-3)

    def test_partial_storage_interval_does_not_double_apply_weak_pair_gravity(self):
        def make_weak_pair_engine():
            eng = PlanetarySimulationEngine()
            eng.secondsPerSimulationTick = 60
            eng.ticksPerStorageUpdate = 10
            eng.ticksPerPageUpdate = 5
            eng.listOfBodies = [
                makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 1.0, "yellow", "A"),
                makeBody((1e11, 0.0, 0.0), (0.0, 100.0, 0.0), 1.0, 1.0, "blue", "B"),
            ]
            eng.resetHistory()
            return eng

        single_call = make_weak_pair_engine()
        single_call.runSimulation(10)

        split_calls = make_weak_pair_engine()
        split_calls.runSimulation(5)
        split_calls.runSimulation(10)

        for i in range(2):
            for k in range(3):
                self.assertAlmostEqual(
                    split_calls.listOfBodies[i][POS][k],
                    single_call.listOfBodies[i][POS][k],
                    places=12,
                )
                self.assertAlmostEqual(
                    split_calls.listOfBodies[i][VEL][k],
                    single_call.listOfBodies[i][VEL][k],
                    places=12,
                )

    def test_numpy_matches_scalar_integrator_and_madmans_halo(self):
        eng_np = PlanetarySimulationEngine()
        eng_np.loadTemplates(0)
        eng_np.ticksPerStorageUpdate = 1  # Exact all-pairs comparison on scalar too
        extra = [
            makeBody(
                (b[POS][0] + 5e12, b[POS][1], b[POS][2]),
                b[VEL],
                b[2],
                b[3],
                "white",
                f"{b[NAME]} Copy",
            )
            for b in eng_np.listOfBodies
        ]
        eng_np.listOfBodies.extend(extra)
        eng_np.resetHistory()
        self.assertGreaterEqual(len(eng_np.listOfBodies), NUMPY_BODY_THRESHOLD)

        eng_scalar = copy.deepcopy(eng_np)
        eng_np.runSimulation(200)
        eng_scalar.simulationTime = NBodyIntegrator().stepScalar(
            eng_scalar.listOfBodies,
            0,
            200,
            eng_scalar.secondsPerSimulationTick,
            eng_scalar.ticksPerStorageUpdate,
            onSample=eng_scalar.history.recordSampleCoords,
            resolveCollisions=eng_scalar._resolveCollisions,
        )

        max_diff = max(
            abs(eng_np.listOfBodies[i][POS][k] - eng_scalar.listOfBodies[i][POS][k])
            for i in range(len(eng_np.listOfBodies))
            for k in range(3)
        )
        self.assertLess(max_diff, 1e-4)

        halo = PlanetarySimulationEngine()
        halo.loadTemplates(5)
        self.assertEqual(len(halo.listOfBodies), 32)
        for idx, body in enumerate(halo.listOfBodies):
            ref = body[REF]
            self.assertTrue(ref == -1 or (0 <= ref < idx), f"Invalid ref on {idx}: {ref}")

        halo.runSimulation(halo.ticksPerPageUpdate)
        self.assertEqual(len(halo.listOfBodies), 32)
        self.assertEqual(halo.simulationTime, halo.ticksPerPageUpdate)

    def test_non_positive_set_ticks_terminates_immediately(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(0)
        engine.runSimulation(0)
        self.assertEqual(engine.simulationTime, 0)
        engine.runSimulation(-50)
        self.assertEqual(engine.simulationTime, 0)

    def test_tail_aligned_relative_trail_for_newly_added_body(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(0)
        engine.runSimulation(engine.ticksPerPageUpdate)

        earth = engine.listOfBodies[3]
        engine.addBody(
            makeBody(
                (earth[POS][0] + 7.5e8, earth[POS][1], 0.0),
                (earth[VEL][0], earth[VEL][1] + 730.0, 0.0),
                1e20,
                1e6,
                "white",
                "NewMoon",
                ref=3,
            )
        )

        engine.runSimulation(engine.simulationTime + 720 * 3)
        self.assertEqual(len(engine.listOfBodies), 7)
        earth_x = engine.listOfBodies[3][POS][0] / AU_METERS
        earth_y = engine.listOfBodies[3][POS][1] / AU_METERS
        px, py = OrbitTrailExtractor().extractTrail(
            engine.history,
            engine.history.bodies[6],
            engine.listOfBodies[6][POS][0] / AU_METERS,
            engine.listOfBodies[6][POS][1] / AU_METERS,
            refHist=engine.history.bodies[3],
            refCurrentX=earth_x,
            refCurrentY=earth_y,
            refIdx=3,
        )
        dists = np.hypot(px - earth_x, py - earth_y)
        self.assertLess(float(dists.max()), 0.01)

    def test_history_capped_at_tier_capacity(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(4)
        for _ in range(TRAIL_TIER_CAPACITY + TRAIL_TIER_TRIM_MARGIN + 200):
            engine.updateStoredPath()
        tiers = engine.history.bodies[0]["tiers"]
        self.assertEqual(len(tiers), len(TRAIL_TIER_STRIDES))
        for xs, ys in tiers:
            self.assertLessEqual(len(xs), TRAIL_TIER_CAPACITY + TRAIL_TIER_TRIM_MARGIN)
            self.assertEqual(len(xs), len(ys))

    def test_3d_z_rollback_and_sub_storage_interval_rollback(self):
        engine = PlanetarySimulationEngine()
        engine.secondsPerSimulationTick = 60
        engine.ticksPerStorageUpdate = 10
        engine.ticksPerPageUpdate = 3
        engine.listOfBodies = [
            makeBody((1e10, 2e10, 3e9), (100.0, -50.0, 25.0), 1e20, 1e6, "white", "ZBody")
        ]
        engine.resetHistory()

        engine.runSimulation(3)
        self.assertEqual(engine.simulationTime, 3)
        self.assertAlmostEqual(engine.listOfBodies[0][POS][2], 3e9 + 4500.0)
        self.assertEqual(engine.history.sampleCount, 1)

        # One rollback restores exact pre-step 3D state and rewinds all tiers in one call
        engine.rollbackSimulation()
        self.assertEqual(engine.simulationTime, 0)
        self.assertEqual(engine.history.sampleCount, 0)
        self.assertEqual(len(engine.history.bodies[0]["tiers"][0][0]), 0)
        self.assertAlmostEqual(engine.listOfBodies[0][POS][0], 1e10)
        self.assertAlmostEqual(engine.listOfBodies[0][POS][1], 2e10)
        self.assertAlmostEqual(engine.listOfBodies[0][POS][2], 3e9)
        self.assertAlmostEqual(engine.listOfBodies[0][VEL][0], 100.0)
        self.assertAlmostEqual(engine.listOfBodies[0][VEL][1], -50.0)
        self.assertAlmostEqual(engine.listOfBodies[0][VEL][2], 25.0)

    def test_madmans_halo_full_orbits_and_monotonic_growth(self):
        # Fast multi-timescale system spanning 1.04-day and ~9,100-day orbits
        synth = PlanetarySimulationEngine()
        m_star = SOLAR_MASS * 1.320313
        r_inner = 3.3e9
        r_outer = 1.40e12
        v_inner = math.sqrt(G * m_star / r_inner)
        v_outer = math.sqrt(G * m_star / r_outer)
        synth.listOfBodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), m_star, 7e7, "white", "Star"),
            makeBody((-r_inner, 0.0, 0.0), (0.0, v_inner, 0.0), 1e24, 1e6, "brown", "Inner", ref=0),
            makeBody((r_outer, 0.0, 0.0), (0.0, v_outer, 0.0), 1e24, 1e6, "blue", "Outer", ref=0),
        ]
        synth.secondsPerSimulationTick = 3600
        synth.ticksPerStorageUpdate = 2
        synth.ticksPerPageUpdate = 24 * 30
        synth.simulationSize = 11
        synth.resetHistory()

        extractor = OrbitTrailExtractor()
        ticks_per_day = SECONDS_PER_DAY // synth.secondsPerSimulationTick
        outer_sweeps = []
        for days in (500, 1500, 3000, 6000, 9500):
            synth.runSimulation(days * ticks_per_day)

            inner_px, inner_py = extractor.extractTrail(
                synth.history,
                synth.history.bodies[1],
                synth.listOfBodies[1][POS][0] / AU_METERS,
                synth.listOfBodies[1][POS][1] / AU_METERS,
                refHist=synth.history.bodies[0],
                refCurrentX=synth.listOfBodies[0][POS][0] / AU_METERS,
                refCurrentY=synth.listOfBodies[0][POS][1] / AU_METERS,
                refIdx=0,
            )
            inner_cum, _ = extractor.cumulativeBackwardAngles(inner_px, inner_py)
            self.assertGreater(math.degrees(float(inner_cum[-1])), 359.5)

            outer_px, outer_py = extractor.extractTrail(
                synth.history,
                synth.history.bodies[2],
                synth.listOfBodies[2][POS][0] / AU_METERS,
                synth.listOfBodies[2][POS][1] / AU_METERS,
                refHist=synth.history.bodies[0],
                refCurrentX=synth.listOfBodies[0][POS][0] / AU_METERS,
                refCurrentY=synth.listOfBodies[0][POS][1] / AU_METERS,
                refIdx=0,
            )
            outer_cum, _ = extractor.cumulativeBackwardAngles(outer_px, outer_py)
            outer_sweeps.append(math.degrees(float(outer_cum[-1])))

        for prev, nxt in zip(outer_sweeps, outer_sweeps[1:]):
            self.assertGreaterEqual(nxt, prev - 0.5)
        self.assertGreater(outer_sweeps[-1], 359.0)
        for body_hist in synth.history.bodies:
            for xs, _ in body_hist["tiers"]:
                self.assertLessEqual(len(xs), TRAIL_TIER_CAPACITY + TRAIL_TIER_TRIM_MARGIN)

        # Madman's Halo integration past the legacy 417-day cap (50 updates = 1,500 days)
        halo = PlanetarySimulationEngine()
        halo.loadTemplates(5)
        for _ in range(50):
            halo.runSimulation(halo.simulationTime + halo.ticksPerPageUpdate)

        def sweep_deg(idx):
            b = halo.listOfBodies[idx]
            ref = halo.getBodyReference(idx)
            rcx = halo.listOfBodies[ref][POS][0] / AU_METERS if ref != -1 else 0.0
            rcy = halo.listOfBodies[ref][POS][1] / AU_METERS if ref != -1 else 0.0
            px, py = extractor.extractTrail(
                halo.history,
                halo.history.bodies[idx],
                b[POS][0] / AU_METERS,
                b[POS][1] / AU_METERS,
                refHist=halo.history.bodies[ref] if ref != -1 else None,
                refCurrentX=rcx,
                refCurrentY=rcy,
                refIdx=ref,
            )
            cum, _ = extractor.cumulativeBackwardAngles(px - rcx, py - rcy)
            return math.degrees(float(cum[-1]))

        self.assertGreater(sweep_deg(3), 359.0)   # Planet 3 (T ~ 1,382d)
        self.assertGreater(sweep_deg(7), 359.0)   # Madman's Halo (T ~ 1,436d)
        self.assertGreater(sweep_deg(9), 200.0)   # Planet 5 (was capped at ~68 deg)
        self.assertGreater(sweep_deg(16), 100.0)  # Planet 7 (was capped at ~31 deg)
        self.assertGreater(sweep_deg(24), 55.0)   # Planet 9 (was capped at ~18 deg)
        self.assertTrue(halo.renderGraphBytes("black", "white").startswith(b"\x89PNG\r\n\x1a\n"))

    def test_multi_tier_rollback_synchronization(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(4)
        engine.listOfBodies[0][VEL] = [100.0, -200.0, 50.0]
        engine.ticksPerStorageUpdate = 1
        engine.ticksPerPageUpdate = 20
        engine.resetHistory()

        for step in range(1, 4):
            engine.runSimulation(step * 20)

        self.assertEqual(engine.simulationTime, 60)
        self.assertEqual(engine.history.sampleCount, 60)
        for tier_idx, stride in enumerate(TRAIL_TIER_STRIDES):
            self.assertEqual(
                len(engine.history.bodies[0]["tiers"][tier_idx][0]),
                countTierAppends(0, 60, stride),
            )

        for expected_t in (40, 20):
            engine.rollbackSimulation()
            self.assertEqual(engine.simulationTime, expected_t)
            self.assertEqual(engine.history.sampleCount, expected_t)
            dt = engine.secondsPerSimulationTick * expected_t
            self.assertAlmostEqual(engine.listOfBodies[0][POS][0], 100.0 * dt)
            self.assertAlmostEqual(engine.listOfBodies[0][POS][1], -200.0 * dt)
            self.assertAlmostEqual(engine.listOfBodies[0][POS][2], 50.0 * dt)
            for tier_idx, stride in enumerate(TRAIL_TIER_STRIDES):
                self.assertEqual(
                    len(engine.history.bodies[0]["tiers"][tier_idx][0]),
                    countTierAppends(0, expected_t, stride),
                )

    def test_tail_aligned_relative_trail_across_coarse_tiers(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(0)
        # Advance past Tier 0 capacity (650 storage samples)
        engine.runSimulation(650 * engine.ticksPerStorageUpdate)

        earth = engine.listOfBodies[3]
        engine.addBody(
            makeBody(
                (earth[POS][0] + 7.5e8, earth[POS][1], 0.0),
                (earth[VEL][0], earth[VEL][1] + 730.0, 0.0),
                1e20,
                1e6,
                "white",
                "OuterTierMoon",
                ref=3,
            )
        )
        # Advance another 650 samples so the new moon exceeds Tier 0 and extracts via Tier 1
        engine.runSimulation(engine.simulationTime + 650 * engine.ticksPerStorageUpdate)
        self.assertEqual(len(engine.listOfBodies), 7)

        earth_x = engine.listOfBodies[3][POS][0] / AU_METERS
        earth_y = engine.listOfBodies[3][POS][1] / AU_METERS
        px, py = OrbitTrailExtractor().extractTrail(
            engine.history,
            engine.history.bodies[6],
            engine.listOfBodies[6][POS][0] / AU_METERS,
            engine.listOfBodies[6][POS][1] / AU_METERS,
            refHist=engine.history.bodies[3],
            refCurrentX=earth_x,
            refCurrentY=earth_y,
            refIdx=3,
        )
        dists = np.hypot(px - earth_x, py - earth_y)
        self.assertLess(float(dists.max()), 0.01)

    def test_render_graph_bytes_concurrent_threads(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(0)
        engine.runSimulation(engine.ticksPerPageUpdate)

        def render_once(_):
            return engine.renderGraphBytes("black", "white")

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(render_once, range(4)))

        for png in results:
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))


class ViewAndSecurityTests(TestCase):
    def setUp(self):
        cache.clear()
        self.username = "astronomy_user"
        self.password = "Str0ngPass!2026"
        self.user = User.objects.create_user(username=self.username, password=self.password)
        self.client.force_login(self.user)

    def tearDown(self):
        cache.clear()

    def test_register_validation_and_login_feedback(self):
        self.client.logout()

        # Login failure shows error message
        bad_login = self.client.post("/login/", {"username": self.username, "password": "wrong"})
        self.assertEqual(bad_login.status_code, 200)
        self.assertContains(bad_login, "Invalid username or password.")

        # Duplicate username
        dup = self.client.post(
            "/register/",
            {"username": self.username, "password": self.password, "passwordRepeated": self.password},
        )
        self.assertEqual(dup.status_code, 200)
        self.assertContains(dup, "Username already exists.")

        # Mismatched passwords
        mismatch = self.client.post(
            "/register/",
            {"username": "new_user", "password": self.password, "passwordRepeated": "OtherPass!99"},
        )
        self.assertEqual(mismatch.status_code, 200)
        self.assertContains(mismatch, "Passwords do not match.")

        # Weak password
        weak = self.client.post(
            "/register/",
            {"username": "new_user", "password": "123", "passwordRepeated": "123"},
        )
        self.assertEqual(weak.status_code, 200)
        self.assertTrue(weak.context["registerForm"].errors)

        # Valid registration redirects to /
        ok = self.client.post(
            "/register/",
            {"username": "valid_new_user", "password": self.password, "passwordRepeated": self.password},
        )
        self.assertRedirects(ok, "/")
        self.assertTrue(User.objects.filter(username="valid_new_user").exists())

    def test_mutating_endpoints_reject_get_with_405(self):
        self.client.get("/create/0/")
        for url in ("/update/0/", "/focus/", "/zoom/", "/runForm/", "/editForm/0/", "/save/"):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 405, f"Expected 405 for GET {url}")

    def test_run_form_rejects_invalid_time_per_update(self):
        self.client.get("/create/0/")
        for payload in (
            {"simulationTimePerUpdate": -1},
            {"simulationTimePerUpdate": 0},
            {"simulationTimePerUpdate": 1e-5},
        ):
            resp = self.client.post("/runForm/", payload)
            self.assertEqual(resp.status_code, 400)

    def test_edit_form_validation_and_preserves_empty_name(self):
        self.client.get("/create/0/")
        bad_colour = self.client.post("/editForm/0/", {"bodyColour": "not_a_real_colour"})
        self.assertEqual(bad_colour.status_code, 400)

        preserve_name = self.client.post("/editForm/0/", {"bodyName": "", "bodyMass": 2e30})
        self.assertEqual(preserve_name.status_code, 200)
        self.assertNotIn("simulationEngine", self.client.session)
        engine = sim_views._getCachedEngine(self.user)
        self.assertEqual(engine.listOfBodies[0][NAME], "The Sun")
        self.assertEqual(engine.listOfBodies[0][2], 2e30)

    def test_db_persistence_lifecycle_and_focus_roundtrip(self):
        self.client.get("/create/0/")
        self.assertEqual(StoredSimulation.objects.count(), 0)

        self.client.get("/run/1/")
        self.assertEqual(StoredSimulation.objects.count(), 1)
        sim = StoredSimulation.objects.first()
        self.assertEqual(sim.focusBody, -1)

        # GET /edit/0/ must not overwrite focusBody in DB
        self.client.get("/edit/0/")
        sim.refresh_from_db()
        self.assertEqual(sim.focusBody, -1)

        # POST /update/0/ advances session engine without writing SQLite
        resp_tick = self.client.post("/update/0/")
        self.assertEqual(resp_tick.status_code, 200)
        sim.refresh_from_db()
        self.assertEqual(sim.simulationTime, 0)

        # Change focus and explicitly save
        focus_resp = self.client.post("/focus/", {"focusBody": 3})
        self.assertEqual(focus_resp.status_code, 200)
        sim.refresh_from_db()
        self.assertEqual(sim.focusBody, 3)

        resp_save = self.client.post("/save/")
        self.assertEqual(resp_save.status_code, 200)
        sim.refresh_from_db()
        self.assertGreater(sim.simulationTime, 0)
        self.assertEqual(sim.focusBody, 3)
        saved_focus = sim.focusBody

        # Clear cached engine and reload from DB
        cache.delete(sim_views._engineCacheKey(self.user))
        cache.delete(sim_views._historyCacheKey(self.user))
        self.client.get("/load/0/")
        reloaded = sim_views._getCachedEngine(self.user)
        self.assertEqual(reloaded.focusBody, saved_focus)

    def test_sim_image_endpoint_and_headers(self):
        self.client.get("/create/0/")
        resp = self.client.get("/sim-image/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["Content-Type"], "image/png")
        self.assertIn("no-store", resp["Cache-Control"])
        self.assertIn("X-Simulation-Size", resp)
        self.assertEqual(float(resp["X-Simulation-Size"]), sim_views._getCachedEngine(self.user).simulationSize)
        self.assertTrue(resp.content.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_settings_post_and_get(self):
        resp_get = self.client.get("/settings/")
        self.assertEqual(resp_get.status_code, 200)
        self.assertEqual(UserProfile.objects.get(user=self.user).backgroundStylePreference, "black")

        resp_post = self.client.post("/settings/", {"styleIndex": 1})
        self.assertRedirects(resp_post, "/settings/")
        profile = UserProfile.objects.get(user=self.user)
        self.assertEqual(profile.backgroundStylePreference, "white")
        self.assertEqual(profile.axisStylePreference, "black")

    def test_run_without_active_session_redirects_to_create(self):
        resp = self.client.get("/run/1/")
        self.assertRedirects(resp, "/create/")
        self.assertEqual(StoredSimulation.objects.count(), 0)

    def test_add_new_body_via_edit_form(self):
        self.client.get("/create/0/")
        resp = self.client.post(
            "/editForm/6/",
            {
                "bodyName": "Comet X",
                "bodyMass": 1e15,
                "bodyRadius": 10,
                "bodyColour": "cyan",
                "bodyReference": 0,
                "bodyXPosition": 1.5,
                "bodyYPosition": 0.0,
                "bodyXSpeed": 0.0,
                "bodyYSpeed": 25.0,
            },
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["numBodies"], 7)
        self.assertEqual(payload["focusBodyName"], "Comet X")
        engine = sim_views._getCachedEngine(self.user)
        self.assertEqual(len(engine.history.bodies), 7)
        self.assertEqual(len(engine.history.bodies[6]["tiers"]), len(TRAIL_TIER_STRIDES))

    def test_get_available_templates_filtering(self):
        standard = getAvailableTemplates(includeExperimental=False)
        self.assertEqual(len(standard), 5)
        self.assertNotIn(5, [t["id"] for t in standard])
        self.assertNotIn("Madman's Halo System", [t["name"] for t in standard])
        self.assertTrue(all(not t["experimental"] for t in standard))

        all_templates = getAvailableTemplates(includeExperimental=True)
        self.assertEqual(len(all_templates), 6)
        experimental_ids = [t["id"] for t in all_templates if t["experimental"]]
        self.assertEqual(experimental_ids, [5])
        halo_tpl = next(t for t in all_templates if t["id"] == 5)
        self.assertEqual(halo_tpl["name"], "Madman's Halo System")

    def test_experimental_templates_setting_and_create_page(self):
        admin_username = "admin_user"
        admin_user = User.objects.create_user(
            username=admin_username,
            password=self.password,
            is_staff=True,
            is_superuser=False,
        )
        self.client.force_login(admin_user)

        # Default state for admin: disabled, hidden from /create/, /create/5/ redirects to /create/
        settings_get = self.client.get("/settings/")
        self.assertEqual(settings_get.status_code, 200)
        self.assertContains(settings_get, "Experimental Templates: Disabled")
        self.assertNotContains(settings_get, "Experimental templates disabled for non-administrators")
        profile = UserProfile.objects.get(user=admin_user)
        self.assertFalse(profile.showExperimentalTemplates)

        create_default = self.client.get("/create/")
        self.assertEqual(create_default.status_code, 200)
        self.assertEqual(len(create_default.context["templatesList"]), 5)
        self.assertNotContains(create_default, "Madman&#x27;s Halo System")

        blocked_create = self.client.get("/create/5/")
        self.assertRedirects(blocked_create, "/create/")

        # Enable experimental templates without altering style preferences
        enable_resp = self.client.post("/settings/", {"showExperimentalTemplates": "1"})
        self.assertRedirects(enable_resp, "/settings/")
        profile.refresh_from_db()
        self.assertTrue(profile.showExperimentalTemplates)
        self.assertEqual(profile.backgroundStylePreference, "black")
        self.assertEqual(profile.axisStylePreference, "white")
        self.assertTrue(self.client.session["showExperimentalTemplates"])

        settings_enabled = self.client.get("/settings/")
        self.assertContains(settings_enabled, "Experimental Templates: Enabled")

        create_enabled = self.client.get("/create/")
        self.assertEqual(create_enabled.status_code, 200)
        self.assertEqual(len(create_enabled.context["templatesList"]), 6)
        self.assertContains(create_enabled, "Madman&#x27;s Halo System")
        self.assertContains(create_enabled, "(Experimental)")

        halo_resp = self.client.get("/create/5/")
        self.assertEqual(halo_resp.status_code, 200)
        self.assertEqual(len(sim_views._getCachedEngine(admin_user).listOfBodies), 32)

        # Updating style or sending invalid value preserves showExperimentalTemplates
        self.client.post("/settings/", {"styleIndex": 1})
        profile.refresh_from_db()
        self.assertEqual(profile.backgroundStylePreference, "white")
        self.assertTrue(profile.showExperimentalTemplates)

        self.client.post("/settings/", {"showExperimentalTemplates": "invalid"})
        profile.refresh_from_db()
        self.assertTrue(profile.showExperimentalTemplates)

        # Persists across logout and re-login
        self.client.logout()
        login_resp = self.client.post(
            "/login/",
            {"username": admin_username, "password": self.password},
        )
        self.assertRedirects(login_resp, "/")
        self.assertTrue(self.client.session["showExperimentalTemplates"])
        relogin_halo = self.client.get("/create/5/")
        self.assertEqual(relogin_halo.status_code, 200)

        # Revoking admin privileges hides experimental templates and disables the settings button immediately
        admin_user.is_staff = False
        admin_user.is_superuser = False
        admin_user.save(update_fields=["is_staff", "is_superuser"])
        revoked_settings = self.client.get("/settings/")
        self.assertEqual(revoked_settings.status_code, 200)
        self.assertContains(revoked_settings, "Experimental templates disabled for non-administrators")
        self.assertFalse(revoked_settings.context["showExperimentalTemplates"])
        self.assertRedirects(self.client.get("/create/5/"), "/create/")

        # Restoring superuser access restores admin experimental template controls
        admin_user.is_superuser = True
        admin_user.save(update_fields=["is_superuser"])
        restored_settings = self.client.get("/settings/")
        self.assertContains(restored_settings, "Experimental Templates: Disabled")
        enable_again = self.client.post("/settings/", {"showExperimentalTemplates": "1"})
        self.assertRedirects(enable_again, "/settings/")
        self.assertEqual(self.client.get("/create/5/").status_code, 200)

        # Disabling hides Madman's Halo System and blocks /create/5/ again
        disable_resp = self.client.post("/settings/", {"showExperimentalTemplates": "0"})
        self.assertRedirects(disable_resp, "/settings/")
        profile.refresh_from_db()
        self.assertFalse(profile.showExperimentalTemplates)
        self.assertFalse(self.client.session["showExperimentalTemplates"])

        create_disabled = self.client.get("/create/")
        self.assertEqual(len(create_disabled.context["templatesList"]), 5)
        self.assertNotContains(create_disabled, "Madman&#x27;s Halo System")
        self.assertRedirects(self.client.get("/create/5/"), "/create/")

    def test_experimental_templates_disabled_for_non_admin(self):
        self.assertFalse(self.user.is_staff)
        self.assertFalse(self.user.is_superuser)

        settings_get = self.client.get("/settings/")
        self.assertEqual(settings_get.status_code, 200)
        self.assertContains(
            settings_get,
            '<button type="button" class="choice-item" disabled aria-disabled="true">',
        )
        self.assertContains(settings_get, "Experimental templates disabled for non-administrators")
        self.assertNotContains(settings_get, "Experimental Templates: Disabled")
        self.assertNotContains(settings_get, "Experimental Templates: Enabled")

        create_default = self.client.get("/create/")
        self.assertEqual(create_default.status_code, 200)
        self.assertEqual(len(create_default.context["templatesList"]), 5)
        self.assertNotContains(create_default, "Madman&#x27;s Halo System")
        self.assertRedirects(self.client.get("/create/5/"), "/create/")

        # Crafted POST cannot enable experimental templates for a non-admin
        crafted_post = self.client.post("/settings/", {"showExperimentalTemplates": "1"})
        self.assertRedirects(crafted_post, "/settings/")
        profile = UserProfile.objects.get(user=self.user)
        self.assertFalse(profile.showExperimentalTemplates)
        self.assertFalse(self.client.session["showExperimentalTemplates"])
        self.assertRedirects(self.client.get("/create/5/"), "/create/")

        # Style updates still work when showExperimentalTemplates=1 is included
        style_post = self.client.post(
            "/settings/",
            {"styleIndex": 1, "showExperimentalTemplates": "1"},
        )
        self.assertRedirects(style_post, "/settings/")
        profile.refresh_from_db()
        self.assertEqual(profile.backgroundStylePreference, "white")
        self.assertEqual(profile.axisStylePreference, "black")
        self.assertFalse(profile.showExperimentalTemplates)
        self.assertFalse(self.client.session["showExperimentalTemplates"])

        # Even if DB flag and session flag are forced True, non-admins remain blocked
        profile.showExperimentalTemplates = True
        profile.save(update_fields=["showExperimentalTemplates"])
        session = self.client.session
        session["showExperimentalTemplates"] = True
        session.save()

        forced_settings = self.client.get("/settings/")
        self.assertFalse(forced_settings.context["showExperimentalTemplates"])
        self.assertContains(forced_settings, "Experimental templates disabled for non-administrators")
        forced_create = self.client.get("/create/")
        self.assertEqual(len(forced_create.context["templatesList"]), 5)
        self.assertNotContains(forced_create, "Madman&#x27;s Halo System")
        self.assertRedirects(self.client.get("/create/5/"), "/create/")

    def test_load_page_empty_state_when_no_saved_simulations(self):
        self.assertEqual(StoredSimulation.objects.filter(user=self.user).count(), 0)

        load_resp = self.client.get("/load/")
        self.assertEqual(load_resp.status_code, 200)
        self.assertFalse(load_resp.context["hasSimulations"])
        self.assertEqual(load_resp.context["allSimulations"], [])
        self.assertTrue(
            all(field.disabled for field in load_resp.context["infoForm"].fields.values())
        )
        self.assertContains(load_resp, "No simulations found")
        self.assertContains(load_resp, "No simulations found.")
        self.assertContains(
            load_resp,
            '<button type="button" class="choice-item" disabled aria-disabled="true">',
        )
        self.assertContains(
            load_resp,
            '<input type="submit" value="Confirm Changes" disabled aria-disabled="true">',
        )
        self.assertContains(
            load_resp,
            '<button type="button" class="nav-btn" disabled aria-disabled="true">',
        )
        self.assertContains(load_resp, "Return to Main Menu")
        self.assertContains(load_resp, "Simulation Display Size: &mdash;")
        self.assertNotContains(load_resp, 'src="/sim-image/"')
        self.assertNotContains(load_resp, 'id="simImageFrame"')
        self.assertNotContains(load_resp, 'initSimZoom({')
        self.assertNotContains(load_resp, 'bindAjaxForm("#infoForm"')

        # Out-of-range load index with no saved simulations redirects cleanly to /load/
        self.assertRedirects(self.client.get("/load/2/"), "/load/")

        # Visiting /load/ with 0 saved simulations clears any stale unsaved /create/ cache
        self.client.get("/create/")
        self.assertEqual(self.client.get("/sim-image/").status_code, 200)
        cleared_load = self.client.get("/load/")
        self.assertEqual(cleared_load.status_code, 200)
        self.assertNotIn("selectedSimulationId", self.client.session)
        self.assertEqual(self.client.get("/sim-image/").status_code, 404)
        self.assertEqual(
            self.client.post("/runForm/", {"simulationName": "Should Fail"}).status_code,
            400,
        )

        # Once a simulation is saved, /load/ renders normally with enabled controls
        self.client.get("/create/")
        save_resp = self.client.post("/save/")
        self.assertEqual(save_resp.status_code, 200)
        populated_load = self.client.get("/load/")
        self.assertEqual(populated_load.status_code, 200)
        self.assertTrue(populated_load.context["hasSimulations"])
        self.assertEqual(len(populated_load.context["allSimulations"]), 1)
        self.assertTrue(
            all(not field.disabled for field in populated_load.context["infoForm"].fields.values())
        )
        self.assertContains(populated_load, 'src="/sim-image/"')
        self.assertContains(populated_load, 'bindAjaxForm("#infoForm"')
        load_metrics = sim_views._getDisplayMetrics(sim_views._getCachedEngine(self.user))
        self.assertContains(populated_load, 'id="displaySizeBox"')
        self.assertContains(
            populated_load,
            f"Simulation Display Size: {load_metrics['simulationSizeKM']}km / {load_metrics['simulationSizeAU']}AU",
        )

    def test_focus_endpoint_and_run_page_immediate_focus_controls(self):
        self.client.get("/create/0/")
        run_resp = self.client.get("/run/1/")
        self.assertEqual(run_resp.status_code, 200)
        self.assertNotContains(run_resp, 'id="focusButton"')
        self.assertNotContains(run_resp, "Focus Next Body")
        self.assertContains(run_resp, 'id="id_focusedBody"')
        self.assertContains(run_resp, '$("#id_focusedBody").on("change"')
        html = run_resp.content.decode()
        form_end = html.index("</form>")
        focus_select_pos = html.index('id="id_focusedBody"')
        self.assertGreater(focus_select_pos, form_end)

        sim = StoredSimulation.objects.first()
        original_body_points = sim.bodyPoints

        # Selecting a valid body updates focus immediately and persists metadata to DB
        earth_resp = self.client.post("/focus/", {"focusBody": 3})
        self.assertEqual(earth_resp.status_code, 200)
        earth_payload = earth_resp.json()
        self.assertEqual(earth_payload["focusBody"], 3)
        self.assertEqual(earth_payload["focusBodyName"], "The Earth")
        self.assertTrue(any(choice[0] == 3 and choice[1] == "The Earth" for choice in earth_payload["focusChoices"]))
        sim.refresh_from_db()
        self.assertEqual(sim.focusBody, 3)
        self.assertEqual(sim.bodyPoints, original_body_points)

        # Confirm Changes (/runForm/) must not alter focusBody even if focusedBody is posted
        form_resp = self.client.post("/runForm/", {"simulationName": "Updated", "focusedBody": 2})
        self.assertEqual(form_resp.status_code, 200)
        engine = sim_views._getCachedEngine(self.user)
        self.assertEqual(engine.simulationName, "Updated")
        self.assertEqual(engine.focusBody, 3)

        # Invalid or out-of-range focusBody payloads return 400 with current focus state and do not mutate engine
        for bad_payload in ({}, {"focusBody": "abc"}, {"focusBody": -2}, {"focusBody": 99}):
            bad_resp = self.client.post("/focus/", bad_payload)
            self.assertEqual(bad_resp.status_code, 400)
            bad_json = bad_resp.json()
            self.assertEqual(bad_json["focusBody"], 3)
            self.assertEqual(bad_json["focusBodyName"], "The Earth")
            self.assertIn("focusChoices", bad_json)
            self.assertEqual(sim_views._getCachedEngine(self.user).focusBody, 3)

        # Resetting focus to -1 ("None") works cleanly
        none_resp = self.client.post("/focus/", {"focusBody": -1})
        self.assertEqual(none_resp.status_code, 200)
        none_payload = none_resp.json()
        self.assertEqual(none_payload["focusBody"], -1)
        self.assertEqual(none_payload["focusBodyName"], "None")
        sim.refresh_from_db()
        self.assertEqual(sim.focusBody, -1)

    def test_zoom_endpoint_cache_only_and_run_page_wheel_zoom(self):
        # /create/ renders zoom viewer and /zoom/ stays cache-only without creating a DB row
        create_resp = self.client.get("/create/0/")
        self.assertEqual(create_resp.status_code, 200)
        create_metrics = sim_views._getDisplayMetrics(sim_views._getCachedEngine(self.user))
        expected_create_size = (
            f"Simulation Display Size: {create_metrics['simulationSizeKM']}km / {create_metrics['simulationSizeAU']}AU"
        )
        for token in ('id="simImageFrame"', 'id="simZoomViewport"', 'id="simZoomCanvas"', 'background-color: black;', 'initSimZoom({', 'id="displaySizeBox"', expected_create_size):
            self.assertContains(create_resp, token)
        for removed in ('id_simulationSize', 'name="simulationSize"', 'View Window Size'):
            self.assertNotContains(create_resp, removed)
        create_zoom = self.client.post("/zoom/", {"simulationSize": 1.25})
        self.assertEqual(create_zoom.status_code, 200)
        self.assertEqual(sim_views._getCachedEngine(self.user).simulationSize, 1.25)
        self.assertEqual(StoredSimulation.objects.count(), 0)

        run_resp = self.client.get("/run/1/")
        self.assertEqual(run_resp.status_code, 200)
        self.assertContains(run_resp, 'addEventListener("wheel"')
        self.assertContains(run_resp, 'url: "/zoom/"')

        for page_url in ("/run/1/", "/load/", "/edit/0/"):
            page_resp = self.client.get(page_url)
            self.assertEqual(page_resp.status_code, 200)
            page_metrics = sim_views._getDisplayMetrics(sim_views._getCachedEngine(self.user))
            expected_page_size = (
                f"Simulation Display Size: {page_metrics['simulationSizeKM']}km / {page_metrics['simulationSizeAU']}AU"
            )
            for token in ('id="simImageFrame"', 'id="simZoomViewport"', 'id="simZoomCanvas"', 'background-color: black;', 'initSimZoom({', 'id="displaySizeBox"', expected_page_size):
                self.assertContains(page_resp, token)
            if page_url in ("/run/1/", "/load/"):
                for removed in ('id_simulationSize', 'name="simulationSize"', 'View Window Size'):
                    self.assertNotContains(page_resp, removed)

        # Transparent Background style renders transparent zoom viewport background across all four pages
        self.client.post("/settings/", {"styleIndex": 2})
        for page_url in ("/create/", "/load/", "/edit/0/", "/run/1/"):
            transparent_resp = self.client.get(page_url)
            self.assertEqual(transparent_resp.status_code, 200)
            self.assertContains(transparent_resp, 'background-color: transparent;')
        self.client.post("/settings/", {"styleIndex": 0})

        # /load/0/ and /edit/0/ /zoom/ calls update cache only without mutating SQLite
        sim = StoredSimulation.objects.first()
        original_size = sim.simulationSize
        self.client.get("/load/0/")
        self.assertEqual(self.client.post("/zoom/", {"simulationSize": 1.5}).status_code, 200)
        self.assertEqual(sim_views._getCachedEngine(self.user).simulationSize, 1.5)
        sim.refresh_from_db()
        self.assertEqual(sim.simulationSize, original_size)

        self.client.get("/edit/0/")
        self.assertEqual(self.client.post("/zoom/", {"simulationSize": 1.75}).status_code, 200)
        self.assertEqual(sim_views._getCachedEngine(self.user).simulationSize, 1.75)
        sim.refresh_from_db()
        self.assertEqual(sim.simulationSize, original_size)

        # Re-open /load/0/ and /run/1/ so active engine resets to saved simulation
        self.client.get("/load/0/")
        self.client.get("/run/1/")
        original_image = cache.get(sim_views._imageCacheKey(self.user))

        history_key = sim_views._historyCacheKey(self.user)
        sentinel_hist = cache.get(history_key)
        sentinel_hist._marker = "untouched"
        cache.set(history_key, sentinel_hist, timeout=3600)

        zoom_resp = self.client.post("/zoom/", {"simulationSize": 0.75})
        self.assertEqual(zoom_resp.status_code, 200)
        zoom_payload = zoom_resp.json()
        self.assertEqual(zoom_payload["simulationSize"], 0.75)
        self.assertEqual(zoom_payload["simulationSizeAU"], 0.75)
        self.assertIn("simulationSizeKM", zoom_payload)

        cached_engine = sim_views._getCachedEngine(self.user)
        self.assertEqual(cached_engine.simulationSize, 0.75)
        self.assertNotEqual(cache.get(sim_views._imageCacheKey(self.user)), original_image)
        self.assertEqual(getattr(cache.get(history_key), "_marker", None), "untouched")

        img_resp = self.client.get("/sim-image/")
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp["X-Simulation-Size"], "0.75")

        # Scrolling updates cache only; DB remains unchanged until explicit save
        sim.refresh_from_db()
        self.assertEqual(sim.simulationSize, original_size)

        save_resp = self.client.post("/save/")
        self.assertEqual(save_resp.status_code, 200)
        sim.refresh_from_db()
        self.assertEqual(sim.simulationSize, 0.75)

        # Invalid and out-of-bounds payloads return 400 with current simulationSize and do not mutate cached engine
        for bad_payload in (
            {},
            {"simulationSize": "abc"},
            {"simulationSize": 0},
            {"simulationSize": -2},
            {"simulationSize": 1e-7},
            {"simulationSize": 1e10},
            {"simulationSize": "nan"},
            {"simulationSize": "inf"},
        ):
            bad_resp = self.client.post("/zoom/", bad_payload)
            self.assertEqual(bad_resp.status_code, 400)
            self.assertEqual(bad_resp.json()["simulationSize"], 0.75)
            self.assertEqual(sim_views._getCachedEngine(self.user).simulationSize, 0.75)

        # Minimum boundary 1e-6 is accepted
        min_resp = self.client.post("/zoom/", {"simulationSize": 1e-6})
        self.assertEqual(min_resp.status_code, 200)
        self.assertEqual(min_resp.json()["simulationSize"], 1e-6)

        # /runForm/ ignores simulationSize, excludes size fields from JSON, and does not re-render cached image
        image_key = sim_views._imageCacheKey(self.user)
        cache.set(image_key, b"sentinel-image", timeout=3600)
        form_resp = self.client.post("/runForm/", {"simulationName": "Zoom Safe", "simulationSize": 2.25})
        self.assertEqual(form_resp.status_code, 200)
        form_payload = form_resp.json()
        self.assertEqual(form_payload["simulationName"], "Zoom Safe")
        self.assertIn("daysPerTick", form_payload)
        for key in ("simulationSize", "simulationSizeAU", "simulationSizeKM"):
            self.assertNotIn(key, form_payload)
        self.assertEqual(sim_views._getCachedEngine(self.user).simulationSize, 1e-6)
        self.assertEqual(cache.get(image_key), b"sentinel-image")

        # POST /zoom/ with no active simulation returns 400
        cache.delete_many([
            sim_views._engineCacheKey(self.user),
            sim_views._historyCacheKey(self.user),
            sim_views._imageCacheKey(self.user),
            sim_views._imageSizeCacheKey(self.user),
        ])
        session = self.client.session
        session.pop("selectedSimulationId", None)
        session.save()
        no_sim_resp = self.client.post("/zoom/", {"simulationSize": 1.0})
        self.assertEqual(no_sim_resp.status_code, 400)


class OrbitHistoryTests(TestCase):
    def test_non_dict_fallback_reset_and_body_alignment(self):
        history = OrbitHistory(data=[], numBodies=2)
        self.assertEqual(history.sampleCount, 0)
        self.assertEqual(len(history.bodies), 2)

        history.recordSampleCoords([1.0, 2.0], [3.0, 4.0])
        history.pushSnapshot(10, [makeBody((AU_METERS, 0, 0), (0, 0, 0), 1.0, 1.0, "white", "A"),
                                  makeBody((2 * AU_METERS, 0, 0), (0, 0, 0), 1.0, 1.0, "white", "B")])
        self.assertEqual(len(history.snapshots), 1)

        history.addBody()
        self.assertEqual(len(history.bodies), 3)
        self.assertEqual(history.bodies[2]["startSample"], 1)
        self.assertEqual(len(history.snapshots), 0)

        history.removeBody(1)
        self.assertEqual(len(history.bodies), 2)

        history.reset(1)
        self.assertEqual(history.sampleCount, 0)
        self.assertEqual(len(history.bodies), 1)

    def test_snapshot_cap_and_rollback_edge_cases(self):
        bodies = [makeBody((10.0, 20.0, 30.0), (1.0, 2.0, 3.0), 1e10, 1.0, "white", "A")]
        history = OrbitHistory(numBodies=1)
        self.assertIsNone(history.rollback(bodies))

        for t in range(MAX_ROLLBACK_SNAPSHOTS + 25):
            history.pushSnapshot(t, bodies)
        self.assertEqual(len(history.snapshots), MAX_ROLLBACK_SNAPSHOTS)
        self.assertEqual(history.snapshots[0]["time"], 25)

        # Mismatched body count snapshot is skipped cleanly
        history.reset(1)
        history.pushSnapshot(5, bodies)
        self.assertIsNone(history.rollback(bodies + [makeBody((0, 0, 0), (0, 0, 0), 1.0, 1.0, "white", "B")]))


class CollisionResolverTests(TestCase):
    def test_merge_pair_conserves_mass_momentum_volume_and_remaps_refs(self):
        resolver = CollisionResolver()
        bodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e20, 3.0, "yellow", "Star", ref=-1),
            makeBody((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), 1.0, 3.0, "grey", "Small", ref=0),
            makeBody((5.0, 0.0, 0.0), (-5.0, 0.0, 0.0), 3.0, 4.0, "blue", "Large", ref=0),
            makeBody((1e9, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 1.0, "red", "OrbitingMerged", ref=2),
            makeBody((2e9, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 1.0, "green", "OrbitingLater", ref=5),
            makeBody((3e9, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 1.0, "white", "Target", ref=-1),
        ]
        keptIdx, removedIdx, mergedName = resolver.mergePair(bodies, 2, 1)
        self.assertEqual((keptIdx, removedIdx, mergedName), (1, 1, "Large"))
        self.assertEqual(len(bodies), 5)

        merged = bodies[1]
        self.assertEqual(merged[MASS], 4.0)
        self.assertAlmostEqual(merged[POS][0], (1.0 * 0.0 + 3.0 * 5.0) / 4.0)
        self.assertAlmostEqual(merged[VEL][0], (1.0 * 10.0 + 3.0 * -5.0) / 4.0)
        self.assertAlmostEqual(merged[RADIUS], (3.0 ** 3 + 4.0 ** 3) ** (1 / 3))
        self.assertEqual(merged[REF], 0)
        # Body previously referencing merged index 2 now references survivor index 1
        self.assertEqual(bodies[2][REF], 1)
        # Body previously referencing index 5 shifts down to 4
        self.assertEqual(bodies[3][REF], 4)

    def test_resolve_all_chains_overlapping_bodies_and_invokes_callback(self):
        resolver = CollisionResolver()
        bodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 10.0, "white", "A"),
            makeBody((5.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 10.0, "white", "B"),
            makeBody((8.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 10.0, "white", "C"),
        ]
        events = []
        merged = resolver.resolveAll(bodies, onMerge=lambda k, r, n: events.append((k, r, n)))
        self.assertTrue(merged)
        self.assertEqual(len(bodies), 1)
        self.assertEqual(len(events), 2)


class NBodyIntegratorTests(TestCase):
    def test_numpy_falls_back_to_scalar_when_collisions_drop_below_threshold(self):
        resolver = CollisionResolver()
        integrator = NBodyIntegrator()
        # Start with NUMPY_BODY_THRESHOLD bodies, two of which overlap
        bodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e10, 100.0, "white", "B0"),
            makeBody((10.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e10, 100.0, "white", "B1"),
        ] + [
            makeBody((1e9 * (i + 1), 0.0, 0.0), (0.0, 10.0, 0.0), 1e10, 1.0, "white", f"B{i + 2}")
            for i in range(NUMPY_BODY_THRESHOLD - 2)
        ]
        self.assertEqual(len(bodies), NUMPY_BODY_THRESHOLD)

        history = OrbitHistory(numBodies=len(bodies))

        def onMerge(keptIdx, removedIdx, _name):
            history.removeBody(removedIdx)

        finalTime = integrator.advance(
            bodies,
            startTime=0,
            targetTicks=5,
            dt=10.0,
            storageInterval=1,
            onSample=history.recordSampleCoords,
            onSampleArray=history.recordPositionsFromArray,
            resolveCollisions=lambda: resolver.resolveAll(bodies, onMerge=onMerge),
        )
        self.assertEqual(finalTime, 5)
        self.assertEqual(len(bodies), NUMPY_BODY_THRESHOLD - 1)
        self.assertEqual(history.sampleCount, 5)


class OrbitTrailExtractorTests(TestCase):
    def test_visibility_culling_smoothing_and_single_rev_trim(self):
        extractor = OrbitTrailExtractor()
        # Sub-pixel trail is culled
        dx_tiny = np.array([0.0, 1e-6, 2e-6])
        dy_tiny = np.array([0.0, 1e-6, 0.0])
        self.assertFalse(extractor.isTrailVisible(dx_tiny, dy_tiny, 0.0, 0.0, (-1, 1, -1, 1), pixelSizeAU=0.01))

        # Off-viewport trail is culled
        dx_far = np.array([10.0, 11.0])
        dy_far = np.array([10.0, 11.0])
        self.assertFalse(extractor.isTrailVisible(dx_far, dy_far, 0.0, 0.0, (-1, 1, -1, 1), pixelSizeAU=0.01))

        # Full circular orbit > 2*pi gets trimmed back to ~2*pi
        angles = np.linspace(0.0, 3.0 * np.pi, 40)
        dx = np.cos(angles)
        dy = np.sin(angles)
        cumTheta, hits = extractor.cumulativeBackwardAngles(dx, dy)
        self.assertGreater(hits.size, 0)
        tx, ty = extractor.trimToSingleRevolution(dx, dy, cumTheta, int(hits[0]))
        trimmedCum, _ = extractor.cumulativeBackwardAngles(tx, ty)
        self.assertAlmostEqual(float(trimmedCum[-1]), 2.0 * np.pi, delta=0.1)

        # Catmull-Rom smoothing upsamples sparse arc
        sx, sy = extractor.smoothOrbitPoints(dx[:6], dy[:6], targetPoints=40)
        self.assertGreater(sx.size, 6)
        self.assertEqual(sx.size, sy.size)


class OrbitRendererTests(TestCase):
    def test_render_graph_bytes_does_not_mutate_inputs(self):
        renderer = OrbitRenderer()
        viewBounds, pixelSizeAU = renderer.getViewMetrics(2.0, [0.5, -0.5])
        self.assertEqual(viewBounds, (-1.5, 2.5, -2.5, 1.5))
        self.assertGreater(pixelSizeAU, 0.0)

        bodies = [makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), SOLAR_MASS, 7e8, "yellow", "Sun")]
        history = OrbitHistory(numBodies=1)
        history.recordPositionsFromBodies(bodies)

        png = renderer.renderGraphBytes(
            bodies,
            history,
            simulationSize=2.0,
            focusPoint=[0.0, 0.0],
            getBodyReference=lambda _idx: -1,
        )
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))


class EngineSerializationTests(TestCase):
    def test_pickle_deepcopy_and_legacy_shim_compatibility(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(0)
        engine.runSimulation(engine.ticksPerPageUpdate)
        engine.focusBody = 3
        engine.updateFocusPoint()

        restored_pickle = pickle.loads(pickle.dumps(engine))
        self.assertEqual(restored_pickle.simulationTime, engine.simulationTime)
        self.assertEqual(restored_pickle.focusBody, 3)
        self.assertEqual(restored_pickle.focusBodyName, "The Earth")
        self.assertEqual(restored_pickle.bodyPoints["sampleCount"], engine.bodyPoints["sampleCount"])

        restored_copy = copy.deepcopy(engine)
        restored_copy.runSimulation(restored_copy.simulationTime + restored_copy.ticksPerPageUpdate)
        self.assertGreater(restored_copy.simulationTime, engine.simulationTime)

        # bodyPoints setter preserves StoredSimulation-style raw dict assignment
        clone = PlanetarySimulationEngine()
        clone.listOfBodies = copy.deepcopy(engine.listOfBodies)
        clone.bodyPoints = copy.deepcopy(engine.bodyPoints)
        self.assertIsInstance(clone.history, OrbitHistory)
        self.assertEqual(clone.history.sampleCount, engine.history.sampleCount)


class PlanFixesRegressionTests(TestCase):
    def test_higher_index_dominant_merge_preserves_focus_ref_and_trail(self):
        engine = PlanetarySimulationEngine()
        engine.secondsPerSimulationTick = 60
        engine.ticksPerStorageUpdate = 1
        engine.ticksPerPageUpdate = 1
        engine.listOfBodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1e20, 1e6, "grey", "Small", -1),
            makeBody((1e5, 0.0, 0.0), (0.0, 0.0, 0.0), 1e30, 1e6, "yellow", "Big", -1),
            makeBody((1e10, 0.0, 0.0), (0.0, 1000.0, 0.0), 1e20, 1e5, "white", "MoonOfBig", 1),
        ]
        engine.resetHistory()
        engine.history.recordSampleCoords([99.0, 1.0, 2.0], [99.0, 3.0, 4.0])
        engine.focusBody = 1
        engine.updateFocusPoint()

        engine.runSimulation(1)

        self.assertEqual([b[NAME] for b in engine.listOfBodies], ["Big", "MoonOfBig"])
        self.assertEqual(engine.focusBody, 0)
        self.assertEqual(engine.focusBodyName, "Big")
        self.assertEqual(engine.listOfBodies[1][REF], 0)
        self.assertEqual(engine.history.bodies[0]["tiers"][0][0][0], 1.0)
        self.assertEqual(engine.history.bodies[0]["tiers"][0][1][0], 3.0)

    def test_merge_focus_shifts_intermediate_and_follows_absorbed_body(self):
        # Unrelated focused body between removed index 0 and dominant index 2 shifts down
        engine = PlanetarySimulationEngine()
        engine.listOfBodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 10.0, "grey", "Small"),
            makeBody((1e9, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 1.0, "blue", "Watcher"),
            makeBody((5.0, 0.0, 0.0), (0.0, 0.0, 0.0), 100.0, 10.0, "yellow", "Big"),
        ]
        engine.resetHistory()
        engine.focusBody = 1
        engine.updateFocusPoint()
        engine.mergeCollidingBodies(0, 2)
        self.assertEqual(engine.focusBody, 0)
        self.assertEqual(engine.focusBodyName, "Watcher")

        # Focus on absorbed body follows survivor and updates focusBodyName to mergedName
        engine2 = PlanetarySimulationEngine()
        engine2.listOfBodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 10.0, "grey", "Small"),
            makeBody((5.0, 0.0, 0.0), (0.0, 0.0, 0.0), 100.0, 10.0, "yellow", "Big"),
        ]
        engine2.resetHistory()
        engine2.focusBody = 0
        engine2.updateFocusPoint()
        engine2.mergeCollidingBodies(0, 1)
        self.assertEqual(engine2.focusBody, 0)
        self.assertEqual(engine2.focusBodyName, "Big")

    def test_merge_pair_equal_mass_tie_keeps_lower_index_regardless_of_arg_order(self):
        resolver = CollisionResolver()
        bodies_ab = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 5.0, "red", "First"),
            makeBody((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 5.0, "blue", "Second"),
        ]
        bodies_ba = copy.deepcopy(bodies_ab)

        res_ab = resolver.mergePair(bodies_ab, 0, 1)
        res_ba = resolver.mergePair(bodies_ba, 1, 0)
        self.assertEqual(res_ab, (0, 1, "First"))
        self.assertEqual(res_ba, (0, 1, "First"))

    def test_resolve_all_cascades_backward_into_earlier_bodies(self):
        resolver = CollisionResolver()
        # Body 0 does not overlap 1 or 2 initially, but 1+2 grow in radius enough to overlap 0
        bodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 10.0, "white", "B0"),
            makeBody((21.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 10.0, "white", "B1"),
            makeBody((22.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, 10.0, "white", "B2"),
        ]
        merged = resolver.resolveAll(bodies)
        self.assertTrue(merged)
        self.assertEqual(len(bodies), 1)
        self.assertAlmostEqual(bodies[0][MASS], 30.0)

    def test_run_simulation_and_advance_reject_none_target_ticks(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(4)
        with self.assertRaises(TypeError):
            engine.runSimulation()
        with self.assertRaises(ValueError):
            engine.runSimulation(None)
        with self.assertRaises(ValueError):
            NBodyIntegrator().advance(engine.listOfBodies, 0, None, 60, 10)

    def test_tick_simulation_advances_time_and_records_at_storage_interval(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(4)
        engine.ticksPerStorageUpdate = 2
        engine.tickSimulation()
        self.assertEqual(engine.simulationTime, 1)
        self.assertEqual(engine.history.sampleCount, 1)
        engine.tickSimulation()
        self.assertEqual(engine.simulationTime, 2)
        self.assertEqual(engine.history.sampleCount, 1)
        engine.tickSimulation()
        self.assertEqual(engine.simulationTime, 3)
        self.assertEqual(engine.history.sampleCount, 2)

    def test_template_validation_and_all_templates_load(self):
        with self.assertRaises(ValueError):
            getTemplateConfig(999)

        for tpl in getAvailableTemplates(includeExperimental=True):
            cfg = getTemplateConfig(tpl["id"])
            self.assertGreaterEqual(cfg["ticksPerStorageUpdate"], 1)
            self.assertGreaterEqual(cfg["ticksPerPageUpdate"], 1)
            for idx, body in enumerate(cfg["bodies"]):
                ref = body[REF]
                self.assertTrue(ref == -1 or (0 <= ref < len(cfg["bodies"]) and ref != idx))

    def test_madmans_halo_template_zero_net_momentum_boost(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(5)
        bodies = engine.listOfBodies
        total_mass = math.fsum(b[MASS] for b in bodies)
        initial_com_pos = [
            math.fsum(b[MASS] * b[POS][axis] for b in bodies) / total_mass
            for axis in range(3)
        ]
        initial_com_vel = [
            math.fsum(b[MASS] * b[VEL][axis] for b in bodies) / total_mass
            for axis in range(3)
        ]
        for axis in range(3):
            self.assertLess(abs(initial_com_vel[axis]), 1e-10)

        self.assertAlmostEqual(bodies[0][VEL][0], 57.719018, places=5)
        self.assertAlmostEqual(bodies[0][VEL][1], -10.864695, places=5)
        self.assertAlmostEqual(bodies[0][VEL][2], 0.0, places=9)

        raw_bodies = SYSTEM_TEMPLATES[5]["bodies"]
        star_vel = bodies[0][VEL]
        raw_star_vel = raw_bodies[0].vel
        for idx, (body, raw_body) in enumerate(zip(bodies, raw_bodies)):
            for axis in range(3):
                rel_vel = body[VEL][axis] - star_vel[axis]
                raw_rel_vel = raw_body.vel[axis] - raw_star_vel[axis]
                self.assertAlmostEqual(rel_vel, raw_rel_vel, places=9, msg=f"Body {idx} axis {axis}")

        engine.runSimulation(engine.ticksPerPageUpdate)
        post_bodies = engine.listOfBodies
        post_mass = math.fsum(b[MASS] for b in post_bodies)
        post_com_pos = [
            math.fsum(b[MASS] * b[POS][axis] for b in post_bodies) / post_mass
            for axis in range(3)
        ]
        post_com_vel = [
            math.fsum(b[MASS] * b[VEL][axis] for b in post_bodies) / post_mass
            for axis in range(3)
        ]
        for axis in range(3):
            self.assertLess(abs(post_com_vel[axis]), 1e-9)
            self.assertLess(abs(post_com_pos[axis] - initial_com_pos[axis]), 1e-3)

        self.assertEqual(getTemplateConfig(0)["bodies"][0][VEL], [0, 0, 0])

    def test_load_templates_resets_time_and_focus_state(self):
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(0)
        engine.runSimulation(engine.ticksPerPageUpdate)
        engine.focusBody = 3
        engine.updateFocusPoint()
        self.assertGreater(engine.simulationTime, 0)
        self.assertEqual(engine.focusBody, 3)

        engine.loadTemplates(4)
        self.assertEqual(engine.simulationTime, 0)
        self.assertEqual(engine.focusBody, -1)
        self.assertEqual(engine.focusBodyName, "None")
        self.assertEqual(engine.focusPoint, [0, 0])

    def test_v3_persistence_roundtrip_is_exact_and_compact(self):
        empty = PlanetarySimulationEngine()
        empty.loadTemplates(4)
        empty_persisted = empty.bodyPoints
        self.assertEqual(empty_persisted["version"], 3)
        self.assertEqual(empty_persisted["blob"], "")

        halo = PlanetarySimulationEngine()
        halo.loadTemplates(5)
        for _ in range(10):
            halo.runSimulation(halo.simulationTime + halo.ticksPerPageUpdate)

        persisted = halo.bodyPoints
        self.assertEqual(persisted["version"], 3)
        v3_json = json.dumps(persisted)
        v2_like = {
            "version": 2,
            "sampleCount": halo.history.sampleCount,
            "strides": list(halo.history.strides),
            "bodies": [
                {"startSample": b["startSample"], "tiers": [[list(t[0]), list(t[1])] for t in b["tiers"]]}
                for b in halo.history.bodies
            ],
            "snapshots": halo.history.snapshots,
        }
        v2_json = json.dumps(v2_like)
        self.assertLess(len(v3_json), 0.55 * len(v2_json))

        clone = PlanetarySimulationEngine()
        clone.listOfBodies = copy.deepcopy(halo.listOfBodies)
        clone.bodyPoints = json.loads(v3_json)
        self.assertEqual(clone.history.sampleCount, halo.history.sampleCount)
        self.assertEqual(clone.history.snapshots, halo.history.snapshots)
        for orig_b, dec_b in zip(halo.history.bodies, clone.history.bodies):
            self.assertEqual(dec_b["startSample"], orig_b["startSample"])
            for (ox, oy), (dx, dy) in zip(orig_b["tiers"], dec_b["tiers"]):
                self.assertIsInstance(dx, array)
                self.assertEqual(list(dx), list(ox))
                self.assertEqual(list(dy), list(oy))

    def test_session_decoupled_split_cache_and_metadata_only_db_save(self):
        cache.clear()
        self.addCleanup(cache.clear)
        user = User.objects.create_user(username="e1_cache_user", password="Str0ngPass!2026")
        self.client.force_login(user)

        self.client.get("/create/0/")
        self.assertNotIn("simulationEngine", self.client.session)
        self.client.get("/run/1/")
        self.assertEqual(StoredSimulation.objects.count(), 1)
        sim = StoredSimulation.objects.first()

        # Advance one update so bodyPoints has trail data, then save
        self.client.post("/update/0/")
        self.client.post("/save/")
        sim.refresh_from_db()
        original_body_points = sim.bodyPoints
        original_size = sim.simulationSize

        # Put a marker on cached history; metadata-only ops must not overwrite sim_history
        history_key = sim_views._historyCacheKey(user)
        sentinel_hist = cache.get(history_key)
        sentinel_hist._marker = "untouched"
        cache.set(history_key, sentinel_hist, timeout=3600)

        focus_resp = self.client.post("/focus/", {"focusBody": 3})
        self.assertEqual(focus_resp.status_code, 200)
        self.assertEqual(focus_resp.json()["focusBody"], 3)
        self.assertEqual(getattr(cache.get(history_key), "_marker", None), "untouched")
        sim.refresh_from_db()
        self.assertEqual(sim.focusBody, 3)
        self.assertEqual(sim.bodyPoints, original_body_points)

        run_form_resp = self.client.post(
            "/runForm/",
            {"simulationName": "Renamed Sim", "simulationSize": 4.5, "simulationTimePerUpdate": 5},
        )
        self.assertEqual(run_form_resp.status_code, 200)
        self.assertEqual(getattr(cache.get(history_key), "_marker", None), "untouched")
        self.assertNotIn("simulationEngine", self.client.session)

        # DB metadata updated without rewriting bodyPoints or mutating simulationSize
        sim.refresh_from_db()
        self.assertEqual(sim.name, "Renamed Sim")
        self.assertEqual(sim.simulationSize, original_size)
        expected_ticks = max(1, round(round(5 * SECONDS_PER_DAY) / sim.secondsPerSimulationTick))
        self.assertEqual(sim.ticksPerPageUpdate, expected_ticks)
        self.assertEqual(sim.bodyPoints, original_body_points)

    def test_history_validation_legacy_v2_and_malformed_inputs(self):
        # Legacy v2 plain-list dict loads cleanly into array('d') buffers
        v2_data = {
            "version": 2,
            "sampleCount": 1,
            "strides": list(TRAIL_TIER_STRIDES),
            "bodies": [{"startSample": 0, "tiers": [[[1.25], [2.5]]] + [[[], []] for _ in TRAIL_TIER_STRIDES[1:]]}],
            "snapshots": [],
        }
        hist_v2 = OrbitHistory.fromData(v2_data, numBodies=1)
        self.assertEqual(hist_v2.sampleCount, 1)
        self.assertIsInstance(hist_v2.bodies[0]["tiers"][0][0], array)
        self.assertEqual(list(hist_v2.bodies[0]["tiers"][0][0]), [1.25])

        # Expected defaults reset silently without warnings
        with self.assertNoLogs("PlanetaryOrbitSimulator.simulation.history", level="WARNING"):
            self.assertEqual(len(OrbitHistory.fromData(None, numBodies=2).bodies), 2)
            self.assertEqual(len(OrbitHistory.fromData([], numBodies=2).bodies), 2)

        # Malformed payloads reset cleanly and log warnings
        bad_payloads = [
            "not-a-dict",
            {"version": 99, "sampleCount": 0, "strides": list(TRAIL_TIER_STRIDES), "bodies": []},
            {"version": 2, "sampleCount": 0, "strides": None, "bodies": []},
            {"version": 2, "sampleCount": 0, "strides": 123, "bodies": []},
            {"version": 2, "sampleCount": 0, "strides": [1, 2], "bodies": []},
            {"version": 2, "sampleCount": 0, "strides": list(TRAIL_TIER_STRIDES), "bodies": []},  # count != 2
            {
                "version": 3,
                "sampleCount": 1,
                "strides": list(TRAIL_TIER_STRIDES),
                "dtype": "<f8",
                "encoding": "shuffle-zlib-b64",
                "bodies": [{"startSample": 0, "tierLens": [1] * len(TRAIL_TIER_STRIDES)}] * 2,
                "blob": "!!!corrupt!!!",
                "snapshots": [],
            },
            {
                "version": 3,
                "sampleCount": 1,
                "strides": list(TRAIL_TIER_STRIDES),
                "dtype": "<f8",
                "encoding": "shuffle-zlib-b64",
                "bodies": [{"startSample": 0, "tierLens": [5] + [0] * (len(TRAIL_TIER_STRIDES) - 1)}] * 2,
                "blob": "",  # truncated / missing bytes
                "snapshots": [],
            },
        ]
        for bad in bad_payloads:
            with self.assertLogs("PlanetaryOrbitSimulator.simulation.history", level="WARNING"):
                recovered = OrbitHistory.fromData(bad, numBodies=2)
            self.assertEqual(recovered.sampleCount, 0)
            self.assertEqual(len(recovered.bodies), 2)

        # addBody uses self.strides rather than global TRAIL_TIER_STRIDES
        custom_hist = OrbitHistory(numBodies=0)
        custom_hist.data["strides"] = [1, 4]
        custom_hist.addBody()
        self.assertEqual(len(custom_hist.bodies[0]["tiers"]), 2)

    def test_renderer_logs_warning_on_mismatched_history_count(self):
        renderer = OrbitRenderer()
        bodies = [
            makeBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), SOLAR_MASS, 7e8, "yellow", "Sun"),
            makeBody((AU_METERS, 0.0, 0.0), (0.0, 3e4, 0.0), 6e24, 6e6, "blue", "Earth"),
        ]
        history = OrbitHistory(numBodies=1)  # Deliberately mismatched
        with self.assertLogs("PlanetaryOrbitSimulator.simulation.renderer", level="WARNING") as cm:
            png = renderer.renderGraphBytes(bodies, history, 2.0, [0.0, 0.0], lambda _i: -1)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(any("mismatched history" in msg for msg in cm.output))
