import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.goalkeeper_counterfactual import (
    ACTIONS, Ball, Config, Draws, Player, State, evaluate, simulate,
)
from src.goalkeeper_tracking_pilot import (
    FPS, HIST_POINTS, NOMINAL_ATTACKER, OBS_DT, SCENE_NOISE, STRESS_ATTACKER, TAUS,
    AttackerModel, ConstantVelocity, Path2D, RidgeForecaster, Scene, branch_outcomes,
    condition_mask, encode_batch, encode_history, extract_windows, family_bootstrap,
    forecast_paths, make_scene, observed_attacker, parse_dfl_positions, plan_action,
    planner_draws, simulate_run, training_mask, ttb_action, ttb_margin,
)


def straight_run(speed=6.0, heading=0.0, start=(0.0, 0.0)):
    """Raw 25 Hz run: 6 s history at 5 Hz and 4 s future at 25 Hz."""
    direction = np.array((math.cos(heading), math.sin(heading)))
    hist_t = np.arange(-30, 1) * OBS_DT
    fut_t = np.arange(0, 101) / FPS
    hist = np.asarray(start) + np.outer(hist_t, direction) * speed
    future = np.asarray(start) + np.outer(fut_t, direction) * speed
    return hist, future


def scene_from_run(seed=3, **kwargs):
    hist, future = straight_run(**kwargs)
    scene = make_scene(hist, future, np.random.default_rng(seed), "s", "fam", "M00", 7)
    assert scene is not None
    return scene


class TrackingPilotTests(unittest.TestCase):
    def test_scripted_run_matches_pr_simulator_when_pursuing_from_start(self):
        state = State(Ball((25.0, 3.0), (-9.0, -1.0)), Player((20.0, 8.0), 6.0),
                      Player((5.0, 0.0), 6.5))
        config = Config(dt=0.02, attacker_avoidance=0.7)
        draws = Draws((0.3, -0.2), 0.4)
        path = Path2D(np.array([state.attacker.position] * 2), 1.0)
        model = AttackerModel(reaction_radius=math.inf, avoidance=0.7)
        for action in ACTIONS:
            ours = simulate_run(state.ball.position, state.ball.velocity, state.keeper.position,
                                state.keeper.speed, path, state.attacker.speed, model, config,
                                action, draws)
            theirs = simulate(state, config, action, draws)
            self.assertEqual(len(ours), len(theirs))
            for a, b in zip(ours, theirs):
                self.assertAlmostEqual(a.time, b.time, places=12)
                for name in ("ball", "attacker", "keeper"):
                    np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-9)
            self.assertEqual(evaluate(ours, config), evaluate(theirs, config))

    def test_branches_share_start_and_draws(self):
        scene = scene_from_run()
        first = branch_outcomes(scene, NOMINAL_ATTACKER, 0.02)
        again = branch_outcomes(scene, NOMINAL_ATTACKER, 0.02)
        self.assertEqual(first, again)
        draws = scene.draws(SCENE_NOISE)
        path = scene.true_path()
        starts = {simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos, scene.keeper_speed,
                               path, scene.pursuit_nominal, NOMINAL_ATTACKER, Config(),
                               action, draws)[0] for action in ACTIONS}
        self.assertEqual(len(starts), 1)

    def test_future_mutation_cannot_change_policy_inputs(self):
        scene = scene_from_run(speed=7.0, heading=0.4)
        model = RidgeForecaster(1.0)
        rng = np.random.default_rng(0)
        hists = rng.normal(size=(64, HIST_POINTS, 2)).cumsum(axis=1)
        masks = np.stack([training_mask(rng) for _ in range(64)])
        futures = hists[:, -1:, :] + rng.normal(size=(64, len(TAUS), 2))
        features, *_, targets = encode_batch(hists, masks, futures)
        model.fit(features, targets)
        mask = condition_mask("tail_0p4")
        before = self._decisions(scene, model, mask)
        scene.future = scene.future + 25.0
        scene.t_meet = 0.1
        after = self._decisions(scene, model, mask)
        self.assertEqual(before, after)

    def _decisions(self, scene, model, mask):
        _, _, _, pursuit = observed_attacker(scene, mask)
        forecast = forecast_paths(model, scene.hist[None], mask[None])[0]
        margin, claim_x = ttb_margin(scene, mask)
        draws = planner_draws(scene.scene_id, 4)
        return (plan_action(scene, forecast, pursuit, draws),
                ttb_action(margin, claim_x, scene.keeper_pos[0], 0.5),
                tuple(np.round(forecast.ravel(), 12)))

    def test_planner_draws_are_shared_and_separate_from_realized_draws(self):
        scene = scene_from_run()
        self.assertEqual(planner_draws(scene.scene_id), planner_draws(scene.scene_id))
        self.assertNotIn(scene.draws(SCENE_NOISE), planner_draws(scene.scene_id))
        self.assertNotEqual(planner_draws("a"), planner_draws("b"))

    def test_hidden_points_do_not_affect_features_and_frame_is_rigid(self):
        rng = np.random.default_rng(5)
        hist = rng.normal(size=(HIST_POINTS, 2)).cumsum(axis=0) * 2
        mask = condition_mask("mid_reacq")
        f1 = encode_history(hist, mask)[0]
        altered = hist.copy()
        altered[~mask] += 100.0
        np.testing.assert_array_equal(f1, encode_history(altered, mask)[0])
        angle = 1.1
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        moved = hist @ rotation.T + np.array((30.0, -5.0))
        np.testing.assert_allclose(f1, encode_history(moved, mask)[0], atol=1e-9)
        path = forecast_paths(ConstantVelocity(), hist[None], mask[None])[0]
        moved_path = forecast_paths(ConstantVelocity(), moved[None], mask[None])[0]
        np.testing.assert_allclose(path @ rotation.T + np.array((30.0, -5.0)), moved_path, atol=1e-9)

    def test_units_axes_and_constant_velocity(self):
        hist, future = straight_run(speed=5.0, heading=0.0)
        path = Path2D(future + np.array((50.0, 0.0)), 1.0 / FPS)
        self.assertAlmostEqual(path.at(1.0)[0], 55.0)
        self.assertAlmostEqual(path.at(0.02)[0], 50.1)
        self.assertEqual(TAUS[5], 1.0)
        mask = condition_mask("tail_1p0")
        cv = forecast_paths(ConstantVelocity(), hist[None], mask[None])[0]
        np.testing.assert_allclose(cv, future[::5], atol=1e-9)

    def test_illegal_actions_are_rejected(self):
        scene = scene_from_run()
        path = scene.true_path()
        with self.assertRaises(ValueError):
            simulate_run(scene.ball_pos, scene.ball_vel, (0.5, 0.0), 6.0, path, 6.0,
                         NOMINAL_ATTACKER, Config(), "retreat")
        with self.assertRaises(ValueError):
            simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos, 6.0, path, 6.0,
                         NOMINAL_ATTACKER, Config(), "dive")

    def test_dt_refinement_converges_on_a_head_on_scene(self):
        # Grazing pursuit contacts can flip with dt (measured in the run); a
        # head-on ball must not, and every dt must land exactly on 0.5 s.
        # Analytic contact: keeper at x=6 (+/-1 m in 0.5 s), ball from x=20 at
        # -10 m/s, keeper pursuit 6 m/s, radius 0.6 m.
        expected = {"hold": 1.025, "forward": 0.9625, "retreat": 1.0875}
        path = Path2D(np.array([(30.0, 10.0), (30.0, 10.0)]), 1.0)
        for dt in (0.04, 0.03, 0.02, 0.01, 0.005, 0.0025):
            config = Config(dt=dt, contact_radius=0.6)
            for action in ACTIONS:
                trajectory = simulate_run((20.0, 0.0), (-10.0, 0.0), (6.0, 0.0), 6.0, path, 6.0,
                                          NOMINAL_ATTACKER, config, action)
                self.assertIn(0.5, [round(s.time, 12) for s in trajectory])
                outcome = evaluate(trajectory, config)
                self.assertEqual(outcome.kind, "keeper_interception")
                self.assertAlmostEqual(outcome.time, expected[action], places=6)

    def test_stress_attacker_follows_run_until_reaction(self):
        scene = scene_from_run(seed=4)
        path = scene.true_path()
        hold = simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos, scene.keeper_speed,
                            path, 6.0, AttackerModel(1e-9, 1.0), Config(), "forward")
        self.assertAlmostEqual(hold[5].attacker[0], path.at(hold[5].time)[0])

    def test_parser_windows_require_contiguous_live_frames(self):
        frames = range(10000, 10400)
        ball = "".join(f'<Frame N="{n}" X="0" Y="0" BallStatus="1"/>' for n in frames)
        player = "".join(f'<Frame N="{n}" X="{(n - 10000) * 0.2:.2f}" Y="1.0"/>'
                         for n in frames if n != 10300)
        xml = ('<?xml version="1.0"?><PutDataRequest><Positions>'
               f'<FrameSet GameSection="firstHalf" TeamId="BALL" PersonId="B">{ball}</FrameSet>'
               f'<FrameSet GameSection="firstHalf" TeamId="DFL-CLU-1" PersonId="P">{player}</FrameSet>'
               '<FrameSet GameSection="firstHalf" TeamId="referee" PersonId="R">'
               '<Frame N="10000" X="0" Y="0"/></FrameSet></Positions></PutDataRequest>')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "positions.xml"
            path.write_text(xml, encoding="utf-8")
            sections = parse_dfl_positions(path)
        self.assertEqual([p[0] for p in sections["firstHalf"]["players"]], ["P"])
        windows = extract_windows(sections, "M00", stride_frames=1, min_speed=4.0)
        cutoffs = windows["meta"][:, 2]
        self.assertTrue(len(cutoffs) > 0)
        self.assertTrue(np.all((cutoffs + 100 < 10300) | (cutoffs - 150 > 10300)))
        np.testing.assert_allclose(windows["hist"][0, -1, 0] - windows["hist"][0, -2, 0], 1.0, atol=1e-5)

    def test_family_bootstrap_is_paired_by_family(self):
        result = family_bootstrap(np.array([1, 0, 0, 0, -1, 0]), list("aabbcc"), n_boot=500)
        self.assertAlmostEqual(result["estimate_per_100"], 0.0)
        self.assertEqual(result["families"], 3)
        self.assertLessEqual(result["ci95_per_100"][0], 0.0)
        self.assertGreaterEqual(result["ci95_per_100"][1], 0.0)


if __name__ == "__main__":
    unittest.main()
